"""Random Waypoint scenario for Flightmare.

Each episode randomises the target waypoint within configurable bounds
(X [1,5], Y [1,5], Z [1,3.5]).  Reward structure mirrors the DRL-Drones
RandomWaypointPPO_env: distance shaping + approach alignment + hover
bonus + crash penalty.  Episode timeout 20 s.

Observation (19D):
    base_obs (12D from flightgym):
        pos[3], euler_zyx[3], vel[3], ang_vel[3]
    scenario extensions (7D):
        relative_pos[3], distance, in_radius, hover_progress,
        time_remaining
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from flightmare_gym.base_wrapper import FlightmareEnv


class RandomWaypointEnv(FlightmareEnv):
    """Fly to a per-episode random waypoint and hover."""

    # --- Waypoint randomisation bounds ---
    WP_X_RANGE = (1.0, 5.0)
    WP_Y_RANGE = (1.0, 5.0)
    WP_Z_RANGE = (1.0, 3.5)

    WAYPOINT_RADIUS = 0.5
    REQUIRED_HOVER_TIME = 1.5     # slightly harder than static
    EPISODE_LEN_SEC = 20.0

    # Reward weights (from DRL-Drones RandomWaypointAviary)
    DISTANCE_REWARD_WEIGHT = 10.0
    HOVER_REWARD_WEIGHT = 5.0
    STABILITY_REWARD_WEIGHT = 2.0
    ALIVE_REWARD = 0.3
    APPROACH_REWARD_WEIGHT = 3.0
    VELOCITY_PENALTY_WEIGHT = 1.5
    WAYPOINT_REACH_BONUS = 15.0
    MISSION_COMPLETE_BONUS = 100.0
    CRASH_PENALTY = -50.0

    # Boundaries (wide for Flightmare spawn range)
    XY_BOUND = 12.0
    Z_MIN = 0.05
    Z_MAX = 15.0
    DESIRED_VELOCITY = 1.2


    _SCENARIO_OBS_DIM = 7

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        total_obs = self._obs_dim + self._SCENARIO_OBS_DIM
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(total_obs,), dtype=np.float32,
        )

        self._target = self._sample_target()
        self._step_count = 0
        self._prev_distance = 10.0
        self._best_distance = 10.0
        self._hover_steps = 0
        self._reached_waypoint = False
        self._first_reach = False

    # ------------------------------------------------------------------
    def _sample_target(self) -> np.ndarray:
        rng = self.np_random if hasattr(self, "np_random") and self.np_random is not None else np.random
        x = rng.uniform(*self.WP_X_RANGE)
        y = rng.uniform(*self.WP_Y_RANGE)
        z = rng.uniform(*self.WP_Z_RANGE)
        return np.array([x, y, z], dtype=np.float32)

    def _euler_to_rpy(self, euler_zyx: np.ndarray) -> np.ndarray:
        return np.array([euler_zyx[2], euler_zyx[1], euler_zyx[0]],
                        dtype=np.float32)

    def _extend_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        pos = raw_obs[0:3]
        rel = self._target - pos
        dist = float(np.linalg.norm(rel))
        in_radius = 1.0 if dist <= self.WAYPOINT_RADIUS else 0.0
        hover_prog = min(self._hover_steps * self.SIM_DT
                         / self.REQUIRED_HOVER_TIME, 1.0)
        time_remaining = max(0.0,
            self.EPISODE_LEN_SEC - self._step_count * self.SIM_DT
        ) / self.EPISODE_LEN_SEC

        extra = np.array([rel[0], rel[1], rel[2],
                          dist, in_radius, hover_prog,
                          time_remaining], dtype=np.float32)
        return np.concatenate([raw_obs, extra])

    # ------------------------------------------------------------------
    def reset(
        self, *, seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        raw_obs, info = super().reset(seed=seed, options=options)
        self._target = self._sample_target()
        self._step_count = 0
        self._prev_distance = float(
            np.linalg.norm(raw_obs[0:3] - self._target))
        self._best_distance = self._prev_distance
        self._hover_steps = 0
        self._reached_waypoint = False
        self._first_reach = False
        info["target"] = self._target.copy()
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

        dist = float(np.linalg.norm(pos - self._target))
        vel_mag = float(np.linalg.norm(vel))
        ang_vel_mag = float(np.linalg.norm(ang_vel))
        # Stability proxy from angular velocity (Flightmare euler is
        # Eigen ZYX convention, not standard small-angle RPY)
        tilt = min(ang_vel_mag / 5.0, 1.0)

        nan_state = bool(np.any(np.isnan(raw_obs))
                         or np.any(np.isinf(raw_obs)))

        reward = 0.0

        if nan_state:
            return (self._extend_obs(raw_obs), -10.0, True, False,
                    {**info, "reason": "nan_state"})

        # 1. alive
        reward += self.ALIVE_REWARD

        # 2. distance shaping
        dist_improve = self._prev_distance - dist
        reward += dist_improve * self.DISTANCE_REWARD_WEIGHT
        self._prev_distance = dist
        self._best_distance = min(self._best_distance, dist)
        reward += 2.0 * np.exp(-dist)

        # 3. approach alignment
        if vel_mag > 0.1 and dist > 1e-6:
            dir_to_wp = (self._target - pos) / dist
            vel_dir = vel / vel_mag
            alignment = float(np.dot(dir_to_wp, vel_dir))
            reward += alignment * self.APPROACH_REWARD_WEIGHT

        # 4. velocity control
        if vel_mag > self.DESIRED_VELOCITY:
            reward -= (vel_mag - self.DESIRED_VELOCITY) \
                      * self.VELOCITY_PENALTY_WEIGHT

        # 5. stability
        stability = (1.0 - min(tilt / 0.5, 1.0)) \
                    * self.STABILITY_REWARD_WEIGHT
        reward += stability
        if ang_vel_mag > 1.5:
            reward -= (ang_vel_mag - 1.5) * 1.0

        # 6. waypoint / hover
        in_radius = dist <= self.WAYPOINT_RADIUS
        if in_radius:
            self._reached_waypoint = True
            if not self._first_reach:
                self._first_reach = True
                reward += self.WAYPOINT_REACH_BONUS
            is_hovering = (vel_mag < 0.4 and ang_vel_mag < 0.8
                           and tilt < 0.3)
            if is_hovering:
                self._hover_steps += 1
                reward += self.HOVER_REWARD_WEIGHT
            else:
                self._hover_steps = max(0, self._hover_steps - 1)
        else:
            self._hover_steps = 0

        # ---- termination / truncation ----
        terminated = False
        truncated = False

        if (self._hover_steps * self.SIM_DT) >= self.REQUIRED_HOVER_TIME:
            reward += self.MISSION_COMPLETE_BONUS
            terminated = True
            info["reason"] = "mission_complete"

        oob = (abs(pos[0]) > self.XY_BOUND
               or abs(pos[1]) > self.XY_BOUND
               or pos[2] < self.Z_MIN or pos[2] > self.Z_MAX
               or self.tilt_from_obs(raw_obs) > self.MAX_TILT)

        if oob or base_term:
            reward += self.CRASH_PENALTY
            terminated = True
            info["reason"] = "crash"

        if self._step_count * self.SIM_DT >= self.EPISODE_LEN_SEC:
            truncated = True
            info["reason"] = "timeout"

        reward = float(np.clip(reward, -100.0, 200.0))
        obs = self._extend_obs(raw_obs)
        info["distance"] = dist
        info["hover_time"] = self._hover_steps * self.SIM_DT
        info["target"] = self._target.copy()
        return obs, reward, terminated, truncated, info
