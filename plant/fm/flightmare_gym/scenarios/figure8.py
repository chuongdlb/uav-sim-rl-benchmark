"""Figure-8 trajectory tracking scenario for Flightmare.

The drone must follow a Lissajous figure-8 curve:
    x = 2.0 * sin(w*t)
    y = 1.5 * sin(2*w*t)
    z = 1.0
with w = 2*pi/20 (one complete loop over the 20 s episode).

Reward follows the DRL-Drones Figure8PPOAviary: position tracking +
velocity alignment + stability penalties.

Observation (16D):
    base_obs (12D from flightgym):
        pos[3], euler_zyx[3], vel[3], ang_vel[3]
    scenario extensions (4D):
        relative_to_target[3], normalised_distance
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from flightmare_gym.base_wrapper import FlightmareEnv


class Figure8Env(FlightmareEnv):
    """Track a horizontal figure-8 Lissajous trajectory."""

    # Trajectory parameters
    AMP_X = 2.0
    AMP_Y = 1.5
    HEIGHT = 1.0
    EPISODE_LEN_SEC = 20.0
    OMEGA = 2.0 * math.pi / EPISODE_LEN_SEC

    # Reward scales (from DRL-Drones Figure8Aviary)
    POS_SCALE = 4.0
    VEL_ALIGN_SCALE = 1.5
    STABILITY_SCALE = 0.5
    COLLISION_PENALTY = -25.0
    TIME_PENALTY = -0.005
    COMPLETION_BONUS = 50.0

    # Boundaries (wide for Flightmare spawn range)
    XY_BOUND = 12.0
    Z_MIN = 0.05
    Z_MAX = 15.0


    _SCENARIO_OBS_DIM = 4

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        total_obs = self._obs_dim + self._SCENARIO_OBS_DIM
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(total_obs,), dtype=np.float32,
        )

        self._step_count = 0
        self._tracking_error_integral = 0.0

    # ------------------------------------------------------------------
    # trajectory
    # ------------------------------------------------------------------

    def _figure8_target(self, t: float):
        """Return (target_pos, target_vel) at time *t* seconds."""
        x = self.AMP_X * math.sin(self.OMEGA * t)
        y = self.AMP_Y * math.sin(2.0 * self.OMEGA * t)
        z = self.HEIGHT

        vx = self.AMP_X * self.OMEGA * math.cos(self.OMEGA * t)
        vy = self.AMP_Y * 2.0 * self.OMEGA * math.cos(2.0 * self.OMEGA * t)
        vz = 0.0

        return (np.array([x, y, z], dtype=np.float32),
                np.array([vx, vy, vz], dtype=np.float32))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _euler_to_rpy(self, euler_zyx: np.ndarray) -> np.ndarray:
        return np.array([euler_zyx[2], euler_zyx[1], euler_zyx[0]],
                        dtype=np.float32)

    def _extend_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        pos = raw_obs[0:3]
        t = self._step_count * self.SIM_DT
        target_pos, _ = self._figure8_target(t)
        rel = target_pos - pos
        dist = float(np.linalg.norm(rel))
        norm_dist = min(dist / self.XY_BOUND, 1.0)

        rel_clipped = np.clip(rel / self.XY_BOUND, -1.0, 1.0)
        extra = np.array([rel_clipped[0], rel_clipped[1], rel_clipped[2],
                          norm_dist], dtype=np.float32)
        return np.concatenate([raw_obs, extra])

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        raw_obs, info = super().reset(seed=seed, options=options)
        self._step_count = 0
        self._tracking_error_integral = 0.0
        return self._extend_obs(raw_obs), info

    def step(
        self, action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw_obs, _base_rew, base_term, _, info = super().step(action)
        self._step_count += 1

        pos = raw_obs[0:3]
        euler_zyx = raw_obs[3:6]
        vel = raw_obs[6:9]
        ang_vel = raw_obs[9:12]
        rpy = self._euler_to_rpy(euler_zyx)

        nan_state = bool(np.any(np.isnan(raw_obs))
                         or np.any(np.isinf(raw_obs)))
        if nan_state:
            return (self._extend_obs(raw_obs),
                    float(self.COLLISION_PENALTY), True, False,
                    {**info, "reason": "nan_state"})

        t = self._step_count * self.SIM_DT
        target_pos, target_vel = self._figure8_target(t)

        # ---- reward (mirrors DRL-Drones Figure8Aviary) ----
        pos_err = float(np.linalg.norm(pos - target_pos))
        pos_reward = max(0.0, 1.0 - pos_err / self.POS_SCALE) * 2.0

        # velocity alignment
        vel_mag = float(np.linalg.norm(vel))
        vel_reward = 0.0
        rel = target_pos - pos
        rel_norm = float(np.linalg.norm(rel))
        if vel_mag > 1e-6 and rel_norm > 1e-6:
            vel_dir = vel / vel_mag
            rel_dir = rel / rel_norm
            align = float(np.dot(vel_dir, rel_dir))
            vel_reward = max(-1.0, align) * self.VEL_ALIGN_SCALE

        # stability (use angular velocity as proxy; Flightmare euler is
        # Eigen ZYX convention, not standard small-angle RPY)
        ang_vel_norm = float(np.linalg.norm(ang_vel))
        stability = -ang_vel_norm * self.STABILITY_SCALE * 0.2

        # time penalty
        time_pen = self.TIME_PENALTY

        # tracking error integral (informational)
        self._tracking_error_integral += pos_err * self.SIM_DT

        # completion bonus near end
        completion = 0.0
        if t > (self.EPISODE_LEN_SEC - 1.0) and pos_err < 0.4:
            completion = self.COMPLETION_BONUS * 0.2

        reward = float(pos_reward + vel_reward + stability
                       + time_pen + completion)
        reward = float(np.clip(reward, -100.0, 200.0))
        if np.isnan(reward) or np.isinf(reward):
            reward = -10.0

        # ---- termination / truncation ----
        terminated = False
        truncated = False

        oob = (abs(pos[0]) > self.XY_BOUND
               or abs(pos[1]) > self.XY_BOUND
               or pos[2] < self.Z_MIN or pos[2] > self.Z_MAX
               or self.tilt_from_obs(raw_obs) > self.MAX_TILT)

        if oob or base_term:
            reward = float(self.COLLISION_PENALTY)
            terminated = True
            info["reason"] = "crash"

        if t >= self.EPISODE_LEN_SEC:
            truncated = True
            info["reason"] = "timeout"

        obs = self._extend_obs(raw_obs)
        info["tracking_error"] = pos_err
        info["time"] = t
        return obs, reward, terminated, truncated, info
