"""
CrazyFlowVecEnv — SB3 VecEnv using Sim(n_worlds=N, device="cuda")
==================================================================
Runs N parallel UAV simulations in a single JAX GPU call.

Architecture:
  - ONE crazyflow.Sim with n_worlds=n_envs manages all physics
  - Per-env Python state (hover counts, goal positions, etc.) lives in
    numpy arrays indexed by env index
  - Scenario-specific obs/reward/done logic lives in subclass overrides

Usage:
    from crazyflow_envs.static_waypoint import StaticWaypointVecEnv
    env = StaticWaypointVecEnv(n_envs=64)
    obs = env.reset()                          # (64, obs_dim)
    obs, rews, dones, infos = env.step(acts)   # acts shape (64, 4)
    env.close()
"""

import numpy as np

from .v6_actuation import v6_thrust_band
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv


class CrazyFlowVecEnv(VecEnv):
    """SB3-compatible VecEnv wrapping a shared crazyflow.Sim(n_worlds=n_envs).

    Subclasses implement the scenario-specific abstract methods below.
    The base class handles all SB3 protocol bookkeeping.

    Simulation parameters (can be overridden as class attributes):
      SIM_FREQ   : int   = 480  — physics frequency (Hz), an exact multiple of CTRL_FREQ
      CTRL_FREQ  : int   = 30   — control frequency (Hz)
      EPISODE_LEN_SEC : float = 20.0 — max episode length in seconds
    """

    # Simulation parameters — override in subclass if needed
    # 480, not 500. The control period is `sim_freq // ctrl_freq` physics steps, and 500 // 30 = 16
    # gives 0.0320 s -- a 31.25 Hz task clock running 4.17% FAST against 30 Hz physics, so every
    # "20 s" episode was 19.2 s of simulated flight for the whole reported campaign. 480 // 30 = 16
    # divides exactly. _assert_rate below makes a future mismatch fail rather than drift.
    SIM_FREQ = 480
    CTRL_FREQ = 30
    EPISODE_LEN_SEC = 20.0

    # Default initial drone position (can be overridden)
    INITIAL_POS = np.array([0.0, 0.0, 0.5], dtype=np.float32)

    # Action remapping: normalized [-1,1] -> physical attitude control
    # v6: filled in from the live plant in __init__ (see _set_v6_band). These class-level values
    # are placeholders only. They used to be the live band -- and this path's ceiling was 0.6 N
    # (T/W 1.41 on cf21B_500) while base_env.py's was 0.8 N (T/W 1.88), so the two CrazyFlow code
    # paths flew different envelopes on the same airframe.
    _ACT_LOW  = np.array([0.0, -0.5, -0.5, -0.5], dtype=np.float32)
    _ACT_HIGH = np.array([0.0,  0.5,  0.5,  0.5], dtype=np.float32)

    def __init__(self, env_class, n_envs: int = 64):
        """
        Parameters
        ----------
        env_class : type
            A CrazyFlowBaseEnv subclass — used ONLY to read its observation
            and action spaces (no instance is created).
        n_envs : int
            Number of parallel worlds.
        """
        self.n_envs = n_envs
        self._env_class = env_class

        # Derive sim timing from class attributes
        if self.SIM_FREQ % self.CTRL_FREQ:
            raise ValueError(
                f"SIM_FREQ={self.SIM_FREQ} is not an integer multiple of CTRL_FREQ="
                f"{self.CTRL_FREQ}; the task clock would not run at the nominal rate."
            )
        self._steps_per_ctrl = self.SIM_FREQ // self.CTRL_FREQ
        self._max_episode_steps = int(self.EPISODE_LEN_SEC * self.CTRL_FREQ)

        # Per-env step counters
        self._step_counts = np.zeros(n_envs, dtype=np.int32)

        # Pending actions set by step_async()
        self._pending_actions: np.ndarray | None = None

        # Build the shared GPU simulator
        self._build_sim()

        # v6 collective band, read off the plant this instance actually built -- not a class
        # constant, which is how this path and base_env.py came to disagree by 0.2 N.
        _t_lo, _t_hi = v6_thrust_band(self._sim)
        self._ACT_LOW = np.array([_t_lo, *self._ACT_LOW[1:]], dtype=np.float32)
        self._ACT_HIGH = np.array([_t_hi, *self._ACT_HIGH[1:]], dtype=np.float32)

        # Spaces
        obs_space = self._observation_space()
        act_space = spaces.Box(
            low=-np.ones(4, dtype=np.float32),
            high=np.ones(4, dtype=np.float32),
            dtype=np.float32,
        )

        # SB3 VecEnv.__init__ requires (num_envs, observation_space, action_space)
        super().__init__(n_envs, obs_space, act_space)

    # ------------------------------------------------------------------
    # Sim construction
    # ------------------------------------------------------------------

    def _build_sim(self):
        """Create the shared Sim instance with n_worlds=n_envs on GPU."""
        from crazyflow import Sim
        from crazyflow.control import Control
        import jax.numpy as jnp

        self._sim = Sim(
            n_worlds=self.n_envs,
            drone="cf21B_500",
            n_drones=1,
            control=Control.attitude,
            freq=self.SIM_FREQ,
            # crazyflow 0.3.x's attitude controller is tuned for its 500 Hz inner loop; at 30 Hz it
            # overshoots and diverges (0.3 rad step -> 0.77 rad at 1 s). Commands still change at CTRL_FREQ:
            # the env holds each setpoint for SIM_FREQ//CTRL_FREQ physics steps.
            attitude_freq=self.SIM_FREQ,
            device="cuda",
        )

        # Set initial positions for all worlds
        pos = jnp.tile(
            jnp.array(self.INITIAL_POS, dtype=jnp.float32).reshape(1, 1, 3),
            (self.n_envs, 1, 1),
        )
        new_states = self._sim.data.states.replace(pos=pos)
        self._sim.data = self._sim.data.replace(states=new_states)
        self._sim.build_default_data()

    # ------------------------------------------------------------------
    # State extraction helpers
    # ------------------------------------------------------------------

    def _get_states_all(self):
        """Return pos, rpy, vel, ang_vel each as (n_envs, 3) numpy arrays."""
        from scipy.spatial.transform import Rotation

        pos     = np.array(self._sim.data.states.pos[:, 0, :],     dtype=np.float32)
        quat    = np.array(self._sim.data.states.quat[:, 0, :],    dtype=np.float32)
        vel     = np.array(self._sim.data.states.vel[:, 0, :],     dtype=np.float32)
        ang_vel = np.array(self._sim.data.states.ang_vel[:, 0, :], dtype=np.float32)

        # scipy Rotation expects (x, y, z, w) — crazyflow stores that order
        rpy = Rotation.from_quat(quat).as_euler("xyz").astype(np.float32)

        return pos, rpy, vel, ang_vel

    # ------------------------------------------------------------------
    # Partial reset (for auto-reset of done envs)
    # ------------------------------------------------------------------

    def _reset_env_indices(self, indices: np.ndarray):
        """Reset specific world indices in the Sim by patching JAX state."""
        import jax.numpy as jnp

        if len(indices) == 0:
            return

        pos     = np.array(self._sim.data.states.pos)
        vel     = np.array(self._sim.data.states.vel)
        quat    = np.array(self._sim.data.states.quat)
        ang_vel = np.array(self._sim.data.states.ang_vel)

        # Reset to initial state
        pos[indices, 0]     = self.INITIAL_POS
        vel[indices]        = 0.0
        ang_vel[indices]    = 0.0
        quat[indices, 0]    = [0.0, 0.0, 0.0, 1.0]  # identity (x,y,z,w)

        new_states = self._sim.data.states.replace(
            pos=jnp.array(pos),
            vel=jnp.array(vel),
            quat=jnp.array(quat),
            ang_vel=jnp.array(ang_vel),
        )
        self._sim.data = self._sim.data.replace(states=new_states)

        # Let the scenario re-initialize per-env state for those indices
        self._on_reset_indices(indices)

    # ------------------------------------------------------------------
    # Out-of-bounds check (shared across all scenarios)
    # ------------------------------------------------------------------

    def _compute_oob_all(self, pos: np.ndarray, rpy: np.ndarray) -> np.ndarray:
        """Return bool array (n_envs,) — True if env is out of bounds."""
        # v6 (2026-09-13): combined tilt, matching every other termination path in the tree.
        # The rest of this predicate is deliberately left hard-coded. The obvious tidy -- read
        # self.XY_BOUND / Z_MIN / Z_MAX -- CANNOT be done here: not one of the ten vec classes
        # defines them, CrazyFlowVecEnv included, so it would raise AttributeError the first time
        # anyone ran this path and would turn a silent divergence into a crash. That the vectorised
        # arena (8.0 / 0.02 / 5.0) matches NO scenario's scalar arena -- every one sets Z_MIN 0.05,
        # and XY_BOUND is 6.0 on S3/S4/S6/S7 and 7.0 on S8 -- is recorded as its own finding rather
        # than fixed in passing. Nothing measured under v6 uses this path.
        oob = (
            (np.abs(pos[:, 0]) > 8.0)
            | (np.abs(pos[:, 1]) > 8.0)
            | (pos[:, 2] < 0.02)
            | (pos[:, 2] > 5.0)
            | (np.sqrt(rpy[:, 0] ** 2 + rpy[:, 1] ** 2) > 1.2)
        )
        return oob

    # ------------------------------------------------------------------
    # SB3 VecEnv interface
    # ------------------------------------------------------------------

    def _init_rotors_at_hover(self):
        """Start the rotors at the speed whose thrust balances weight.

        crazyflow 0.3.x integrates rotor dynamics and resets rotor speed to zero, so a freshly
        reset drone free-falls for roughly 0.4 s while the rotors spin up. The benchmark spawns
        the drone at rest in hover (the 0.0.2 plant applied the commanded thrust instantly), so
        the reset puts every rotor at the hover speed solved from the model's own thrust map.
        """
        import numpy as np
        import jax.numpy as jnp
        d = self._sim.data
        s = d.states
        if not hasattr(s, "rotor_vel"):
            return
        p = d.params
        mass = float(np.asarray(p.mass).ravel()[0])
        g = abs(float(np.asarray(p.gravity_vec).ravel()[2]))
        c = np.asarray(p.rpm2thrust).ravel()          # per-rotor thrust = c0 + c1 r + c2 r^2
        target = mass * g / s.rotor_vel.shape[-1]
        a, b, c0 = float(c[2]), float(c[1]), float(c[0]) - target
        r = (-b + np.sqrt(b * b - 4.0 * a * c0)) / (2.0 * a)
        self._sim.data = d.replace(states=s.replace(rotor_vel=jnp.full_like(s.rotor_vel, r)))

    def reset(self) -> np.ndarray:
        """Reset all worlds and return initial observations."""
        self._sim.reset()
        self._init_rotors_at_hover()
        self._step_counts[:] = 0
        self._on_reset_all()
        pos, rpy, vel, ang_vel = self._get_states_all()
        obs = self._compute_obs_all(pos, rpy, vel, ang_vel)
        return np.nan_to_num(obs.astype(np.float32), nan=0.0, posinf=10.0, neginf=-10.0)

    def step_async(self, actions: np.ndarray) -> None:
        """Store actions for step_wait(). Shape: (n_envs, 4)."""
        self._pending_actions = np.array(actions, dtype=np.float32)

    def step_wait(self):
        """Execute the stored actions on all worlds, return SB3 step tuple."""
        import jax.numpy as jnp

        actions = self._pending_actions  # (n_envs, 4)

        # Remap normalized actions [-1,1] to physical attitude control range
        clipped  = np.clip(actions, -1.0, 1.0)
        phys     = self._ACT_LOW + (clipped + 1.0) * 0.5 * (self._ACT_HIGH - self._ACT_LOW)

        ctrl = jnp.array(phys, dtype=jnp.float32).reshape(self.n_envs, 1, 4)
        # crazyflow 0.3.x attitude layout is [roll, pitch, yaw, thrust]; the envs emit the 0.0.2 layout [thrust, roll, pitch, yaw]
        ctrl = ctrl[..., [1, 2, 3, 0]]
        self._sim.attitude_control(ctrl)
        self._sim.step(n_steps=self._steps_per_ctrl)
        self._step_counts += 1

        pos, rpy, vel, ang_vel = self._get_states_all()

        # Allow subclasses to update per-step dynamics (e.g. moving targets/obstacles)
        # BEFORE reward and terminated are computed (so they use fresh positions).
        self._update_dynamics(pos, rpy, vel, ang_vel)

        rewards    = self._compute_reward_all(pos, rpy, vel, ang_vel)
        terminated = self._compute_terminated_all(pos, rpy, vel, ang_vel)
        timeout    = self._step_counts >= self._max_episode_steps
        oob        = self._compute_oob_all(pos, rpy)
        dones      = terminated | timeout | oob

        # Auto-reset done envs so the next observation is from the new episode
        done_indices = np.where(dones)[0]
        if len(done_indices) > 0:
            self._reset_env_indices(done_indices)
            self._step_counts[done_indices] = 0
            # Refresh state after reset so the returned obs is valid
            pos, rpy, vel, ang_vel = self._get_states_all()

        obs = self._compute_obs_all(pos, rpy, vel, ang_vel)
        obs = np.nan_to_num(obs.astype(np.float32), nan=0.0, posinf=10.0, neginf=-10.0)

        infos = [
            {"TimeLimit.truncated": bool(timeout[i])}
            for i in range(self.n_envs)
        ]

        return obs, rewards.astype(np.float32), dones, infos

    def _update_dynamics(
        self,
        pos: np.ndarray,
        rpy: np.ndarray,
        vel: np.ndarray,
        ang_vel: np.ndarray,
    ) -> None:
        """Hook called between physics step and reward/obs computation.

        Override in scenarios with moving targets or dynamic obstacles
        (e.g. DynamicPursuitVecEnv, Figure8VecEnv) to update per-env state
        that affects both reward and observation.
        Default: no-op.
        """
        pass

    # ------------------------------------------------------------------
    # SB3 VecEnv stubs (required by interface, minimally implemented)
    # ------------------------------------------------------------------

    def close(self):
        pass

    def seed(self, seed=None):
        return [seed] * self.n_envs

    def get_attr(self, attr_name, indices=None):
        if indices is None:
            indices = range(self.n_envs)
        return [getattr(self, attr_name, None) for _ in indices]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        if indices is None:
            indices = range(self.n_envs)
        fn = getattr(self, method_name, None)
        if fn is not None:
            return [fn(*method_args, **method_kwargs) for _ in indices]
        return [None for _ in indices]

    def env_is_wrapped(self, wrapper_class, indices=None):
        if indices is None:
            indices = range(self.n_envs)
        return [False for _ in indices]

    def get_images(self):
        return [None] * self.n_envs

    # ------------------------------------------------------------------
    # Abstract — implemented by each scenario's VecEnv subclass
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        """Return the observation space."""
        raise NotImplementedError

    def _compute_obs_all(
        self,
        pos: np.ndarray,
        rpy: np.ndarray,
        vel: np.ndarray,
        ang_vel: np.ndarray,
    ) -> np.ndarray:
        """Return observations of shape (n_envs, obs_dim)."""
        raise NotImplementedError

    def _compute_reward_all(
        self,
        pos: np.ndarray,
        rpy: np.ndarray,
        vel: np.ndarray,
        ang_vel: np.ndarray,
    ) -> np.ndarray:
        """Return rewards of shape (n_envs,).
        May update mutable per-env state as a side effect."""
        raise NotImplementedError

    def _compute_terminated_all(
        self,
        pos: np.ndarray,
        rpy: np.ndarray,
        vel: np.ndarray,
        ang_vel: np.ndarray,
    ) -> np.ndarray:
        """Return bool array of shape (n_envs,) — True on task success/failure."""
        raise NotImplementedError

    def _on_reset_all(self):
        """Initialize per-env state for ALL envs (called on full reset)."""
        raise NotImplementedError

    def _on_reset_indices(self, indices: np.ndarray):
        """Re-initialize per-env state for specific env indices (auto-reset)."""
        raise NotImplementedError
