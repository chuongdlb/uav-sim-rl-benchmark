"""Static Waypoint scenario for Flightmare.

The drone must fly to a fixed waypoint [4.0, 4.5, 3.0] and hover within
0.5 m for 1.0 s. Reward follows the DRL-Drones WaypointHoverPPO_env
structure: distance shaping (exponential decay) + hover bonus + crash
penalty. Episode timeout is 20 s.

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


class StaticWaypointEnv(FlightmareEnv):
    """Fly to a fixed waypoint and hover."""

    # --- Task constants (matching DRL-Drones WaypointHoverAviary) ---
    TARGET = np.array([4.0, 4.5, 3.0], dtype=np.float32)
    WAYPOINT_RADIUS = 0.5          # metres
    REQUIRED_HOVER_TIME = 1.0      # seconds
    EPISODE_LEN_SEC = 20.0         # seconds

    # Reward weights
    DISTANCE_REWARD_WEIGHT = 15.0
    HOVER_REWARD_WEIGHT = 8.0
    STABILITY_REWARD_WEIGHT = 2.0
    ALIVE_REWARD = 0.5
    VELOCITY_PENALTY_WEIGHT = 2.0
    WAYPOINT_REACH_BONUS = 20.0
    MISSION_COMPLETE_BONUS = 100.0
    CRASH_PENALTY = -30.0

    # Boundary / safety
    # NOTE: Flightmare spawns drones at z~4-6 m with non-trivial euler
    # angles (Eigen ZYX convention). Bounds are set wide to accommodate.
    XY_BOUND = 12.0
    Z_MIN = 0.05
    Z_MAX = 15.0
    DESIRED_VELOCITY = 0.8


    # Extended obs dim: 12 (base) + 7 (scenario) = 19
    _SCENARIO_OBS_DIM = 7

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Override observation space
        total_obs = self._obs_dim + self._SCENARIO_OBS_DIM
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(total_obs,), dtype=np.float32,
        )

        # Episode bookkeeping (set properly in reset)
        self._step_count = 0
        self._prev_distance = 10.0
        self._best_distance = 10.0
        self._hover_steps = 0
        self._reached_waypoint = False
        self._first_reach = False

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _euler_to_rpy(self, euler_zyx: np.ndarray) -> np.ndarray:
        """Convert Flightmare's ZYX euler (yaw, pitch, roll) to RPY."""
        return np.array([euler_zyx[2], euler_zyx[1], euler_zyx[0]],
                        dtype=np.float32)

    def _extend_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        """Append scenario features to the 12D base observation."""
        pos = raw_obs[0:3]
        rel = self.TARGET - pos
        dist = float(np.linalg.norm(rel))
        in_radius = 1.0 if dist <= self.WAYPOINT_RADIUS else 0.0
        hover_prog = min(self._hover_steps * self.SIM_DT
                         / self.REQUIRED_HOVER_TIME, 1.0)
        time_left = max(0.0, self.EPISODE_LEN_SEC
                        - self._step_count * self.SIM_DT)
        time_remaining = time_left / self.EPISODE_LEN_SEC

        extra = np.array([rel[0], rel[1], rel[2],
                          dist, in_radius, hover_prog,
                          time_remaining],
                         dtype=np.float32)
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
        self._prev_distance = float(np.linalg.norm(raw_obs[0:3] - self.TARGET))
        self._best_distance = self._prev_distance
        self._hover_steps = 0
        self._reached_waypoint = False
        self._first_reach = False
        return self._extend_obs(raw_obs), info

    def step(
        self, action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw_obs, _base_reward, base_term, _, info = super().step(action)
        self._step_count += 1

        # -- extract kinematic state --
        pos = raw_obs[0:3]
        euler_zyx = raw_obs[3:6]
        vel = raw_obs[6:9]
        ang_vel = raw_obs[9:12]
        rpy = self._euler_to_rpy(euler_zyx)

        dist = float(np.linalg.norm(pos - self.TARGET))
        vel_mag = float(np.linalg.norm(vel))
        ang_vel_mag = float(np.linalg.norm(ang_vel))
        # NOTE: Flightmare euler_zyx uses Eigen convention with large
        # angle ranges. We use angular velocity as the stability proxy
        # instead of raw euler-derived tilt.
        tilt = min(ang_vel_mag / 5.0, 1.0)  # normalised stability proxy

        # ---- safety checks ----
        nan_state = bool(np.any(np.isnan(raw_obs))
                         or np.any(np.isinf(raw_obs)))

        # ---- reward computation (mirrors DRL-Drones) ----
        reward = 0.0

        if nan_state:
            reward = -10.0
            return (self._extend_obs(raw_obs), reward, True, False,
                    {**info, "reason": "nan_state"})

        # 1. alive
        reward += self.ALIVE_REWARD

        # 2. distance shaping
        dist_improve = self._prev_distance - dist
        reward += dist_improve * self.DISTANCE_REWARD_WEIGHT
        self._prev_distance = dist
        self._best_distance = min(self._best_distance, dist)

        # exponential proximity bonus
        reward += 2.0 * np.exp(-dist)

        # 3. velocity control
        if vel_mag > self.DESIRED_VELOCITY:
            reward -= (vel_mag - self.DESIRED_VELOCITY) \
                      * self.VELOCITY_PENALTY_WEIGHT
        if 0.3 < vel_mag < self.DESIRED_VELOCITY + 0.2:
            reward += 1.0

        # 4. stability
        stability = (1.0 - min(tilt / 0.5, 1.0)) * self.STABILITY_REWARD_WEIGHT
        reward += stability
        if ang_vel_mag > 1.5:
            reward -= (ang_vel_mag - 1.5) * 1.0

        # 5. waypoint / hover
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

        # mission complete
        if (self._hover_steps * self.SIM_DT) >= self.REQUIRED_HOVER_TIME:
            reward += self.MISSION_COMPLETE_BONUS
            terminated = True
            info["reason"] = "mission_complete"

        # crash / out of bounds
        oob = (abs(pos[0]) > self.XY_BOUND
               or abs(pos[1]) > self.XY_BOUND
               or pos[2] < self.Z_MIN or pos[2] > self.Z_MAX
               or self.tilt_from_obs(raw_obs) > self.MAX_TILT)

        if oob or base_term:
            reward += self.CRASH_PENALTY
            terminated = True
            info["reason"] = "crash"

        # timeout
        if self._step_count * self.SIM_DT >= self.EPISODE_LEN_SEC:
            truncated = True
            info["reason"] = "timeout"

        reward = float(np.clip(reward, -100.0, 200.0))
        obs = self._extend_obs(raw_obs)
        info["distance"] = dist
        info["hover_time"] = self._hover_steps * self.SIM_DT
        return obs, reward, terminated, truncated, info
