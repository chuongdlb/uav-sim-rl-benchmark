"""
CrazyFlow Base Environment
===========================
Gymnasium wrapper around crazyflow.Sim for single-drone RL.

CrazyFlow uses JAX + MuJoCo-MJX to simulate a Crazyflie 2.x drone.
This base class handles:
  - Creating and managing a crazyflow.Sim instance
  - Mapping gymnasium step/reset to the Sim API
  - Extracting drone state (pos, vel, quat, rpy, ang_vel)
  - Attitude control action interface (collective thrust, roll, pitch, yaw)
  - Converting JAX arrays to numpy for SB3 compatibility
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import jax.numpy as jnp
from scipy.spatial.transform import Rotation

from .v6_actuation import v6_thrust_band


class CrazyFlowBaseEnv(gym.Env):
    """Base Gymnasium environment wrapping crazyflow.Sim.

    Subclasses must implement:
      - _compute_obs() -> np.ndarray
      - _compute_reward() -> float
      - _compute_terminated() -> bool
      - _compute_truncated() -> bool
      - _compute_info() -> dict
      - _observation_space() -> spaces.Space
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    # Simulation parameters
    # 480, not 500. The control period is `sim_freq // ctrl_freq` physics steps, and 500 // 30 = 16
    # gives 0.0320 s -- a 31.25 Hz task clock running 4.17% FAST against 30 Hz physics, so every
    # "20 s" episode was 19.2 s of simulated flight for the whole reported campaign. 480 // 30 = 16
    # divides exactly. _assert_rate below makes a future mismatch fail rather than drift.
    SIM_FREQ = 480          # CrazyFlow physics frequency (Hz)
    CTRL_FREQ = 30          # Control frequency (Hz) -- matched to gym-pybullet-drones & IsaacLab
    EPISODE_LEN_SEC = 20    # Default episode length in seconds

    # Environment boundaries
    XY_BOUND = 8.0
    Z_MIN = 0.02
    Z_MAX = 5.0
    MAX_TILT = 1.2          # ~70 degrees

    def __init__(
        self,
        render_mode: str | None = None,
        sim_freq: int = 480,
        ctrl_freq: int = 30,
        episode_len_sec: float = 20.0,
        initial_pos: np.ndarray | None = None,
    ):
        super().__init__()

        self.render_mode = render_mode
        self.SIM_FREQ = sim_freq
        self.CTRL_FREQ = ctrl_freq
        self.EPISODE_LEN_SEC = episode_len_sec
        if sim_freq % ctrl_freq:
            raise ValueError(
                f"sim_freq={sim_freq} is not an integer multiple of ctrl_freq={ctrl_freq}: the "
                f"control period would be {sim_freq // ctrl_freq}/{sim_freq} s "
                f"= {sim_freq / (sim_freq // ctrl_freq):.4f} Hz, not {ctrl_freq} Hz. Every "
                f"episode-length and target-motion term in the scenarios assumes the nominal rate."
            )
        self._steps_per_ctrl = sim_freq // ctrl_freq
        self._max_episode_steps = int(episode_len_sec * ctrl_freq)
        self._initial_pos = initial_pos if initial_pos is not None else np.array([0.0, 0.0, 0.5])

        # Build the CrazyFlow simulator
        self._build_sim()

        # Step counter
        self.step_count = 0

        # Observation and action spaces (set by subclass)
        self.observation_space = self._observation_space()

        # Action space: normalized [-1, 1] for SB3 compatibility.
        # Internally remapped to attitude control [thrust, roll, pitch, yaw].
        #   thrust: [-1,1] -> [0.0, 0.8]
        #   roll/pitch/yaw: [-1,1] -> [-0.5, 0.5]
        # v6: the collective band comes from the plant, and is symmetric about hover so that the
        # normalised action 0.0 is exact hover -- the old [0, cap] map put hover at a = +0.079.
        # Attitude setpoint bounds are unchanged and remain OUR choice, not the library's.
        _t_lo, _t_hi = v6_thrust_band(self._sim)
        self._act_low = np.array([_t_lo, -0.5, -0.5, -0.5], dtype=np.float32)
        self._act_high = np.array([_t_hi, 0.5, 0.5, 0.5], dtype=np.float32)
        self.action_space = spaces.Box(
            low=-np.ones(4, dtype=np.float32),
            high=np.ones(4, dtype=np.float32),
            dtype=np.float32,
        )

    def _build_sim(self):
        """Create the CrazyFlow Sim instance."""
        from crazyflow import Sim
        from crazyflow.control import Control

        self._sim = Sim(
            n_worlds=1,
            drone="cf21B_500",
            n_drones=1,
            control=Control.attitude,
            freq=self.SIM_FREQ,
            # crazyflow 0.3.x's attitude controller is tuned for its 500 Hz inner loop; at 30 Hz it
            # overshoots and diverges (0.3 rad step -> 0.77 rad at 1 s). Commands still change at CTRL_FREQ:
            # the env holds each setpoint for SIM_FREQ//CTRL_FREQ physics steps.
            attitude_freq=self.SIM_FREQ,
            device="cpu",
        )

        # Set initial position
        pos = jnp.array(self._initial_pos, dtype=jnp.float32).reshape(1, 1, 3)
        new_states = self._sim.data.states.replace(pos=pos)
        self._sim.data = self._sim.data.replace(states=new_states)
        self._sim.build_default_data()

    # ------------------------------------------------------------------
    # State extraction helpers
    # ------------------------------------------------------------------

    def _get_pos(self) -> np.ndarray:
        """Return drone position as (3,) numpy array."""
        return np.array(self._sim.data.states.pos[0, 0], dtype=np.float64)

    def _get_vel(self) -> np.ndarray:
        """Return drone velocity as (3,) numpy array."""
        return np.array(self._sim.data.states.vel[0, 0], dtype=np.float64)

    def _get_quat(self) -> np.ndarray:
        """Return drone quaternion (x, y, z, w) as (4,) numpy array."""
        return np.array(self._sim.data.states.quat[0, 0], dtype=np.float64)

    def _get_rpy(self) -> np.ndarray:
        """Return drone roll-pitch-yaw as (3,) numpy array."""
        quat = self._get_quat()
        return Rotation.from_quat(quat).as_euler("xyz")

    def _get_ang_vel(self) -> np.ndarray:
        """Return drone angular velocity as (3,) numpy array."""
        return np.array(self._sim.data.states.ang_vel[0, 0], dtype=np.float64)

    def _get_full_state(self) -> dict:
        """Return a dict with all state components."""
        return {
            "pos": self._get_pos(),
            "vel": self._get_vel(),
            "quat": self._get_quat(),
            "rpy": self._get_rpy(),
            "ang_vel": self._get_ang_vel(),
        }

    # ------------------------------------------------------------------
    # Gymnasium interface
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
        # A harness that re-stamps the spawn into the sim's default data (spawn jitter) snapshots
        # whatever state the sim holds at that moment on 0.3.x, so reset() would restore the previous
        # episode's velocity and attitude. Restore rest explicitly: the spawn position the harness set,
        # zero linear and angular velocity, identity attitude.
        pos = jnp.asarray(np.asarray(self._initial_pos, dtype=np.float32).reshape(1, 1, 3)) if getattr(self, "_initial_pos", None) is not None else s.pos
        quat = jnp.zeros_like(s.quat).at[..., -1].set(1.0)
        s = s.replace(pos=jnp.broadcast_to(pos, s.pos.shape), vel=jnp.zeros_like(s.vel),
                      ang_vel=jnp.zeros_like(s.ang_vel), quat=quat)
        p = d.params
        mass = float(np.asarray(p.mass).ravel()[0])
        g = abs(float(np.asarray(p.gravity_vec).ravel()[2]))
        c = np.asarray(p.rpm2thrust).ravel()          # per-rotor thrust = c0 + c1 r + c2 r^2
        target = mass * g / s.rotor_vel.shape[-1]
        a, b, c0 = float(c[2]), float(c[1]), float(c[0]) - target
        r = (-b + np.sqrt(b * b - 4.0 * a * c0)) / (2.0 * a)
        self._sim.data = d.replace(states=s.replace(rotor_vel=jnp.full_like(s.rotor_vel, r)))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._sim.reset()
        self._init_rotors_at_hover()
        self.step_count = 0
        self._on_reset()
        obs = self._compute_obs()
        info = self._compute_info()
        return obs, info

    def step(self, action):
        # Clip normalized action to [-1, 1]
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # Remap from [-1, 1] to physical control range
        phys_action = self._act_low + (action + 1.0) * 0.5 * (self._act_high - self._act_low)

        # Convert to JAX and apply attitude control
        ctrl = jnp.array(phys_action, dtype=jnp.float32).reshape(1, 1, 4)
        # crazyflow 0.3.x attitude layout is [roll, pitch, yaw, thrust]; the envs emit the 0.0.2 layout [thrust, roll, pitch, yaw]
        ctrl = ctrl[..., [1, 2, 3, 0]]
        self._sim.attitude_control(ctrl)
        self._sim.step(n_steps=self._steps_per_ctrl)

        self.step_count += 1

        obs = self._compute_obs()
        reward = self._compute_reward()
        terminated = self._compute_terminated()
        truncated = self._compute_truncated()
        info = self._compute_info()

        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode is None:
            return None
        return self._sim.render(mode=self.render_mode)

    def close(self):
        self._sim.close()

    # ------------------------------------------------------------------
    # Default boundary-based truncation (shared across scenarios)
    # ------------------------------------------------------------------

    def _out_of_bounds(self) -> bool:
        """Check whether drone has left the allowed volume."""
        pos = self._get_pos()
        rpy = self._get_rpy()
        if abs(pos[0]) > self.XY_BOUND or abs(pos[1]) > self.XY_BOUND:
            return True
        if pos[2] < self.Z_MIN or pos[2] > self.Z_MAX:
            return True
        # Combined tilt, not per-axis: |roll| and |pitch| each under 1.2 still permits a
        # 1.70 rad diagonal tilt, which is past inverted and is not what the other
        # stacks mean by the same number.
        if float(np.sqrt(rpy[0] ** 2 + rpy[1] ** 2)) > self.MAX_TILT:
            return True
        return False

    def _time_limit_reached(self) -> bool:
        return self.step_count >= self._max_episode_steps

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------

    def _on_reset(self):
        """Called after sim.reset(), before computing the first observation."""
        pass

    # ------------------------------------------------------------------
    # Abstract methods (must be overridden)
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        raise NotImplementedError

    def _compute_obs(self) -> np.ndarray:
        raise NotImplementedError

    def _compute_reward(self) -> float:
        raise NotImplementedError

    def _compute_terminated(self) -> bool:
        raise NotImplementedError

    def _compute_truncated(self) -> bool:
        raise NotImplementedError

    def _compute_info(self) -> dict:
        return {}
