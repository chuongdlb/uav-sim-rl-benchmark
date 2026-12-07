"""
[ProjectAirSim] Generated from the deployed v6 crazyflow_envs/static_waypoint.py (md5 115e3a4dd30008cb9ea58ee891470db5,
host_A ~/uav_v6/crazyflow_envs) with only the base class swapped to PasBaseEnv and the CrazyFlow
VecEnv section dropped. Scenario geometry, observation, termination and truncation are
CrazyFlow's; the reward actually trained on is the hub's HarmonizedReward.

Static Waypoint Environment (CrazyFlow)
========================================
Drone must fly to a fixed waypoint and hover stably.

Observation (16 dims):
  pos (3) + rpy (3) + vel (3) + ang_vel (3) + relative_pos_to_target (3) + distance (1)

Reward:
  - Distance improvement shaping
  - Proximity bonus (exponential)
  - Stability reward (low tilt)
  - Velocity penalty (too fast)
  - Hover reward when inside waypoint radius
  - One-time waypoint-reach bonus
  - Mission complete bonus for sustained hover

Matches the logic of DRL-Drones/envs/WaypointHoverPPO_env.py.
"""

import numpy as np
from gymnasium import spaces

from .base_env import PasBaseEnv


class StaticWaypointEnv(PasBaseEnv):
    """Fly to a fixed waypoint and hover."""

    # Target waypoint
    TARGET_WAYPOINT = np.array([4.0, 4.5, 3.0])
    WAYPOINT_RADIUS = 0.5  # metres

    # Hover
    REQUIRED_HOVER_TIME = 1.0  # seconds (matched to gym-pybullet-drones, was 1.5)
    MAX_HOVER_VELOCITY = 0.4
    MAX_HOVER_ANG_VEL = 0.8

    # Reward weights (matching DRL-Drones WaypointHoverPPO)
    DISTANCE_REWARD_WEIGHT = 15.0
    HOVER_REWARD_WEIGHT = 8.0
    STABILITY_REWARD_WEIGHT = 2.0
    ALIVE_REWARD = 0.5
    VELOCITY_PENALTY_WEIGHT = 2.0
    WAYPOINT_REACH_BONUS = 20.0
    MISSION_COMPLETE_BONUS = 100.0
    CRASH_PENALTY = -30.0
    DESIRED_VELOCITY = 0.8

    # Boundaries
    XY_BOUND = 8.0
    Z_MIN = 0.05
    Z_MAX = 5.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Tracking state
        self.prev_distance = 10.0
        self.best_distance = 10.0
        self.hover_counter = 0
        self.reached_waypoint = False
        self.first_reach = False
        self._required_hover_steps = int(self.REQUIRED_HOVER_TIME * self.CTRL_FREQ)

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        # 3 pos + 3 rpy + 3 vel + 3 ang_vel + 3 rel_pos + 1 dist = 16
        return spaces.Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _compute_obs(self) -> np.ndarray:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()
        rel = self.TARGET_WAYPOINT - pos
        dist = np.array([np.linalg.norm(rel)])
        obs = np.concatenate([pos, rpy, vel, ang_vel, rel, dist]).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()

        distance = np.linalg.norm(pos - self.TARGET_WAYPOINT)
        vel_mag = np.linalg.norm(vel)
        ang_vel_mag = np.linalg.norm(ang_vel)
        tilt = np.sqrt(rpy[0] ** 2 + rpy[1] ** 2)

        reward = 0.0

        # 1. Alive reward
        reward += self.ALIVE_REWARD

        # 2. Distance improvement (shaped reward)
        distance_improvement = self.prev_distance - distance
        reward += distance_improvement * self.DISTANCE_REWARD_WEIGHT
        self.prev_distance = distance
        self.best_distance = min(self.best_distance, distance)

        # 3. Proximity bonus (exponential)
        reward += 2.0 * np.exp(-distance)

        # 4. Velocity penalty
        if vel_mag > self.DESIRED_VELOCITY:
            reward -= (vel_mag - self.DESIRED_VELOCITY) * self.VELOCITY_PENALTY_WEIGHT
        if 0.3 < vel_mag < self.DESIRED_VELOCITY + 0.2:
            reward += 1.0

        # 5. Stability reward
        stability = (1.0 - min(tilt / 0.5, 1.0)) * self.STABILITY_REWARD_WEIGHT
        reward += stability
        if ang_vel_mag > 1.5:
            reward -= (ang_vel_mag - 1.5) * 1.0

        # 6. Waypoint / hover rewards
        in_radius = distance <= self.WAYPOINT_RADIUS
        if in_radius:
            self.reached_waypoint = True
            if not self.first_reach:
                self.first_reach = True
                reward += self.WAYPOINT_REACH_BONUS

            is_hovering = (
                vel_mag < self.MAX_HOVER_VELOCITY
                and ang_vel_mag < self.MAX_HOVER_ANG_VEL
                and tilt < 0.3
            )
            if is_hovering:
                self.hover_counter += 1
                reward += self.HOVER_REWARD_WEIGHT
            else:
                self.hover_counter = max(0, self.hover_counter - 1)

            if self.hover_counter >= self._required_hover_steps:
                reward += self.MISSION_COMPLETE_BONUS
        else:
            self.hover_counter = max(0, self.hover_counter - 2)

        return float(np.clip(reward, -100.0, 200.0))

    # ------------------------------------------------------------------
    # Termination / Truncation
    # ------------------------------------------------------------------

    def _compute_terminated(self) -> bool:
        # Mission success
        if self.hover_counter >= self._required_hover_steps:
            return True
        return False

    def _compute_truncated(self) -> bool:
        if self._out_of_bounds():
            return True
        if self._time_limit_reached():
            return True
        return False

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def _compute_info(self) -> dict:
        pos = self._get_pos()
        return {
            "distance": float(np.linalg.norm(pos - self.TARGET_WAYPOINT)),
            "reached_waypoint": self.reached_waypoint,
            "hover_progress": self.hover_counter / max(1, self._required_hover_steps),
        }

    # ------------------------------------------------------------------
    # Reset hook
    # ------------------------------------------------------------------

    def _on_reset(self):
        self.prev_distance = float(np.linalg.norm(self._initial_pos - self.TARGET_WAYPOINT))
        self.best_distance = self.prev_distance
        self.hover_counter = 0
        self.reached_waypoint = False
        self.first_reach = False
