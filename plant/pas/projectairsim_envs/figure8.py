"""
[ProjectAirSim] Generated from the deployed v6 crazyflow_envs/figure8.py (md5 e834dbc30056ddb7882098729e73aa37,
host_A ~/uav_v6/crazyflow_envs) with only the base class swapped to PasBaseEnv and the CrazyFlow
VecEnv section dropped. Scenario geometry, observation, termination and truncation are
CrazyFlow's; the reward actually trained on is the hub's HarmonizedReward.

Figure-8 Trajectory Tracking Environment (CrazyFlow)
=====================================================
The drone must follow a time-parameterized Lissajous figure-8 curve
in the X-Y plane at a constant height.

Observation (19 dims):
  pos (3) + rpy (3) + vel (3) + ang_vel (3) +
  relative_to_target (3) + target_vel (3) + distance (1)

Reward:
  - Position tracking error (exponential)
  - Velocity alignment toward target
  - Stability penalty (tilt + angular velocity)
  - Time penalty
  - Completion bonus near end of episode

Matches the logic of DRL-Drones/envs/Figure8PPOAviary.py.
"""

import math
import numpy as np
from gymnasium import spaces

from .base_env import PasBaseEnv


class Figure8Env(PasBaseEnv):
    """Follow a horizontal figure-8 trajectory."""

    EPISODE_LEN_SEC = 20.0

    # Trajectory parameters
    AMP_X = 2.0
    AMP_Y = 1.5
    HEIGHT = 1.0

    # Reward scales (from DRL-Drones Figure8PPOAviary)
    POS_SCALE = 4.0
    VEL_ALIGN_SCALE = 1.5
    STABILITY_SCALE = 0.5
    COLLISION_PENALTY = -25.0
    TIME_PENALTY = -0.005
    COMPLETION_BONUS = 50.0

    # Boundaries
    XY_BOUND = 6.0
    Z_MIN = 0.05
    Z_MAX = 4.0

    def __init__(self, **kwargs):
        kwargs.setdefault("episode_len_sec", self.EPISODE_LEN_SEC)
        super().__init__(**kwargs)
        self._omega = 2.0 * math.pi / self.EPISODE_LEN_SEC
        self._tracking_error_integral = 0.0

    # ------------------------------------------------------------------
    # Trajectory
    # ------------------------------------------------------------------

    def _figure8_target(self, t_sec: float):
        """Return (target_pos, target_vel) at time t."""
        w = self._omega
        x = self.AMP_X * math.sin(w * t_sec)
        y = self.AMP_Y * math.sin(2.0 * w * t_sec)
        z = self.HEIGHT

        vx = self.AMP_X * w * math.cos(w * t_sec)
        vy = self.AMP_Y * 2.0 * w * math.cos(2.0 * w * t_sec)
        vz = 0.0

        return np.array([x, y, z]), np.array([vx, vy, vz])

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        # 3+3+3+3 + 3 rel + 3 target_vel + 1 dist = 19
        return spaces.Box(low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _compute_obs(self) -> np.ndarray:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()

        t_sec = self.step_count / self.CTRL_FREQ
        target_pos, target_vel = self._figure8_target(t_sec)
        rel = target_pos - pos
        dist = np.array([np.linalg.norm(rel)])

        obs = np.concatenate([pos, rpy, vel, ang_vel, rel, target_vel, dist]).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        pos = self._get_pos()
        vel = self._get_vel()
        rpy = self._get_rpy()
        ang_vel = self._get_ang_vel()

        t_sec = self.step_count / self.CTRL_FREQ
        target_pos, target_vel = self._figure8_target(t_sec)

        # Position error
        pos_err = np.linalg.norm(pos - target_pos)
        pos_reward = max(0.0, 1.0 - pos_err / self.POS_SCALE) * 2.0

        # Velocity alignment
        vel_mag = np.linalg.norm(vel)
        vel_reward = 0.0
        rel = target_pos - pos
        rel_norm = np.linalg.norm(rel)
        if vel_mag > 1e-6 and rel_norm > 1e-6:
            vel_dir = vel / vel_mag
            rel_dir = rel / rel_norm
            align = np.dot(vel_dir, rel_dir)
            vel_reward = max(-1.0, align) * self.VEL_ALIGN_SCALE

        # Stability
        stability = -(abs(rpy[0]) + abs(rpy[1])) * self.STABILITY_SCALE - 0.05 * np.linalg.norm(ang_vel)

        # Time penalty
        time_pen = self.TIME_PENALTY

        # Tracking error integral (not used for termination, just tracking)
        self._tracking_error_integral += pos_err / max(1, self.CTRL_FREQ)

        # Completion bonus near end of episode
        completion = 0.0
        if t_sec > (self.EPISODE_LEN_SEC - 1.0) and pos_err < 0.4:
            completion = self.COMPLETION_BONUS * 0.2

        reward = pos_reward + vel_reward + stability + time_pen + completion
        reward = float(np.clip(reward, -100.0, 200.0))
        if np.isnan(reward) or np.isinf(reward):
            return -10.0
        return reward

    # ------------------------------------------------------------------
    # Termination / Truncation
    # ------------------------------------------------------------------

    def _compute_terminated(self) -> bool:
        return False  # No early termination for trajectory tracking

    def _compute_truncated(self) -> bool:
        pos = self._get_pos()
        rpy = self._get_rpy()

        # Spatial bounds
        if abs(pos[0]) > self.XY_BOUND or abs(pos[1]) > self.XY_BOUND:
            return True
        if pos[2] < self.Z_MIN or pos[2] > self.Z_MAX:
            return True
        # Orientation bounds
        # Combined tilt, not per-axis: |roll| and |pitch| each under 1.2 still permits a
        # 1.70 rad diagonal tilt, which is past inverted and is not what the other
        # stacks mean by the same number.
        if float(np.sqrt(rpy[0] ** 2 + rpy[1] ** 2)) > self.MAX_TILT:
            return True
        # Time limit
        if self._time_limit_reached():
            return True
        return False

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def _compute_info(self) -> dict:
        pos = self._get_pos()
        t_sec = self.step_count / self.CTRL_FREQ
        target_pos, _ = self._figure8_target(t_sec)
        return {
            "tracking_error": float(np.linalg.norm(pos - target_pos)),
            "time": float(t_sec),
        }

    # ------------------------------------------------------------------

    def _on_reset(self):
        self._tracking_error_integral = 0.0
