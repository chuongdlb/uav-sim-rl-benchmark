"""
ProjectAirSim Base Environment (v6 contract)
============================================
Gymnasium base for single-drone RL on ProjectAirSim, with the hub-facing surface of
crazyflow_envs.base_env.CrazyFlowBaseEnv (same state accessors, hooks, bounds and tilt rule), so the
S1-S3 scenario classes are the deployed v6 CrazyFlow classes with only the base swapped.

Plant: airframe.py (reference airframe, rotors, clock) and v6_actuation.py (mode-scaled band).
Actions are four rotor commands, as on gym-pybullet-drones and Flightmare, not CrazyFlow's
attitude setpoint.

Reset (A1 Q3, the auditor's replacement). ProjectAirSim keeps each rotor's first-order filter across a
teleport and has no per-episode rotor reset. The filter is FirstOrderFilter<float>: a hover settle
FREEZES a few ULP from 0.5 at a history-dependent value instead of decaying, so the next episode would
depend on the last one. The reset therefore (1) commands zero thrust for ZERO_CHUNKS x ZERO_CHUNK
physics steps, teleporting back to the spawn between chunks to bound the free fall, which drives every
filter below ~8e-16; the first hover update 0.5(1-alpha) lies 9.3e-10 from the nearest float32 rounding
midpoint, so no residual history can flip its cast (the auditor, A3 verdict item 1 as corrected); (2) commands hover for HOVER_SETTLE physics steps, from which every history
rounds to one float state; (3) teleports to the spawn at rest, identity attitude, zero twist and zero
accels (the integrator averages the previous step's acceleration, fast_physics.cpp:496-547).
"""
import os

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import airframe
from .rotations import euler_xyz
from .v6_actuation import v6_pas_signal


class PasBaseEnv(gym.Env):
    """Subclasses implement _observation_space, _compute_obs, _compute_reward, _compute_terminated,
    _compute_truncated, _compute_info and _on_reset, exactly as on CrazyFlowBaseEnv."""

    metadata = {"render_modes": []}

    SIM_FREQ = airframe.PHYS_HZ
    CTRL_FREQ = airframe.CTRL_HZ
    EPISODE_LEN_SEC = 20

    XY_BOUND = 8.0
    Z_MIN = 0.02
    Z_MAX = 5.0
    MAX_TILT = 1.2

    ZERO_CHUNKS = 2                             # zero-thrust phase: 2 x 270 = 540 physics steps
    ZERO_CHUNK = 270
    HOVER_SETTLE = 300                          # hover phase >= 300 physics steps
    HOVER_SIGNAL = 0.5                          # v6_pas_signal(0) for every rotor

    def __init__(self, render_mode=None, episode_len_sec=None, initial_pos=None, client=None):
        super().__init__()
        self.render_mode = render_mode
        if episode_len_sec is not None:
            self.EPISODE_LEN_SEC = episode_len_sec
        self._steps_per_ctrl = airframe.STEPS_PER_CTRL
        self._max_episode_steps = int(self.EPISODE_LEN_SEC * self.CTRL_FREQ)
        self._initial_pos = (np.asarray(initial_pos, dtype=np.float64) if initial_pos is not None
                             else np.array([0.0, 0.0, airframe.SPAWN_Z]))
        self._lock_fd = None
        if client is None:
            from .client_shim import PasClient
            from .server_pool import claim_port
            services, topics, self._lock_fd = claim_port()
            cfg_dir = os.path.join(os.environ["PAS_LOCK_DIR"], f"sim_config_{services}")
            client = PasClient(services, topics, cfg_dir)
            client.connect()
        self.client = client
        self._kin = None
        self.step_count = 0
        self.observation_space = self._observation_space()
        self.action_space = spaces.Box(low=-np.ones(4, dtype=np.float32),
                                       high=np.ones(4, dtype=np.float32), dtype=np.float32)

    # ------------------------------------------------------------------ state accessors (cf API)
    def _read(self):
        self._kin = self.client.kinematics()

    def _get_pos(self):
        return np.array(self._kin["pos"], dtype=np.float64)

    def _get_vel(self):
        return np.array(self._kin["vel"], dtype=np.float64)

    def _get_quat(self):
        """(x, y, z, w), hub frame."""
        return np.array(self._kin["quat_xyzw"], dtype=np.float64)

    def _get_rpy(self):
        return euler_xyz(self._get_quat())

    def _get_ang_vel(self):
        return np.array(self._kin["ang_vel"], dtype=np.float64)

    def _get_full_state(self):
        return {"pos": self._get_pos(), "vel": self._get_vel(), "quat": self._get_quat(),
                "rpy": self._get_rpy(), "ang_vel": self._get_ang_vel()}

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.client.set_signals(np.zeros(4))
        for _ in range(self.ZERO_CHUNKS):
            self.client.teleport(self._initial_pos)
            self.client.advance(self.ZERO_CHUNK)
        self.client.set_signals(np.full(4, self.HOVER_SIGNAL))
        self.client.teleport(self._initial_pos)
        self.client.advance(self.HOVER_SETTLE)
        self.client.teleport(self._initial_pos)
        self._read()
        self.step_count = 0
        self._on_reset()
        return self._compute_obs(), self._compute_info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.client.set_signals(v6_pas_signal(action))
        self.client.advance(self._steps_per_ctrl)
        self._read()
        self.step_count += 1
        obs = self._compute_obs()
        reward = self._compute_reward()
        terminated = self._compute_terminated()
        truncated = self._compute_truncated()
        info = self._compute_info()
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        return None

    def close(self):
        try:
            if self.client is not None:
                self.client.close()
        finally:
            self.client = None
            if self._lock_fd is not None:
                os.close(self._lock_fd)
                self._lock_fd = None

    # ------------------------------------------------------------------ shared truncation (cf rule)
    def _out_of_bounds(self):
        pos = self._get_pos()
        rpy = self._get_rpy()
        if abs(pos[0]) > self.XY_BOUND or abs(pos[1]) > self.XY_BOUND:
            return True
        if pos[2] < self.Z_MIN or pos[2] > self.Z_MAX:
            return True
        # combined tilt, as on every v6 stack
        if float(np.sqrt(rpy[0] ** 2 + rpy[1] ** 2)) > self.MAX_TILT:
            return True
        return False

    def _time_limit_reached(self):
        return self.step_count >= self._max_episode_steps

    # ------------------------------------------------------------------ hooks
    def _on_reset(self):
        pass

    def _observation_space(self):
        raise NotImplementedError

    def _compute_obs(self):
        raise NotImplementedError

    def _compute_reward(self):
        raise NotImplementedError

    def _compute_terminated(self):
        raise NotImplementedError

    def _compute_truncated(self):
        raise NotImplementedError

    def _compute_info(self):
        return {}
