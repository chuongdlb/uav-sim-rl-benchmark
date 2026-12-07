"""
Random Waypoint Environment (CrazyFlow)
========================================
Each episode, a waypoint is randomly sampled within configurable bounds.
The drone must fly to the waypoint and hover stably.

Observation (16 dims):
  pos (3) + rpy (3) + vel (3) + ang_vel (3) + relative_pos (3) + distance (1)

Reward:
  - Distance improvement shaping
  - Proximity bonus
  - Approach reward (velocity alignment toward target)
  - Velocity control penalty
  - Stability reward
  - Hover reward inside radius
  - One-time waypoint-reach bonus
  - Mission complete bonus for sustained hover

Matches the logic of DRL-Drones/envs/RandomWaypointPPO_env.py.
"""

import numpy as np
from gymnasium import spaces

from .base_env import CrazyFlowBaseEnv


class RandomWaypointEnv(CrazyFlowBaseEnv):
    """Fly to a randomly sampled waypoint and hover."""

    # Waypoint sampling ranges
    WP_X_MIN, WP_X_MAX = 1.0, 5.0
    WP_Y_MIN, WP_Y_MAX = 1.0, 5.0
    WP_Z_MIN, WP_Z_MAX = 1.0, 3.5
    WAYPOINT_RADIUS = 0.5

    # Hover
    REQUIRED_HOVER_TIME = 1.5  # S2 uses 1.5s (harder than S1's 1.0s) -- matches gym-pybullet
    MAX_HOVER_VELOCITY = 0.4
    MAX_HOVER_ANG_VEL = 0.8

    # Reward weights (from DRL-Drones RandomWaypointPPO)
    DISTANCE_REWARD_WEIGHT = 10.0
    HOVER_REWARD_WEIGHT = 5.0
    STABILITY_REWARD_WEIGHT = 2.0
    ALIVE_REWARD = 0.3
    APPROACH_REWARD_WEIGHT = 3.0
    VELOCITY_PENALTY_WEIGHT = 1.5
    WAYPOINT_REACH_BONUS = 15.0
    MISSION_COMPLETE_BONUS = 100.0
    CRASH_PENALTY = -50.0
    DESIRED_VELOCITY = 1.2

    # Boundaries
    XY_BOUND = 8.0
    Z_MIN = 0.05
    Z_MAX = 5.0

    def __init__(self, **kwargs):
        self._target_waypoint = np.array([3.0, 3.0, 2.0])  # placeholder
        super().__init__(**kwargs)
        # Tracking state
        self.prev_distance = 10.0
        self.best_distance = 10.0
        self.hover_counter = 0
        self.reached_waypoint = False
        self.first_reach = False
        self._required_hover_steps = int(self.REQUIRED_HOVER_TIME * self.CTRL_FREQ)

    # ------------------------------------------------------------------

    def _generate_random_waypoint(self) -> np.ndarray:
        rng = self.np_random if hasattr(self, "np_random") and self.np_random is not None else np.random.default_rng()
        x = rng.uniform(self.WP_X_MIN, self.WP_X_MAX)
        y = rng.uniform(self.WP_Y_MIN, self.WP_Y_MAX)
        z = rng.uniform(self.WP_Z_MIN, self.WP_Z_MAX)
        return np.array([x, y, z], dtype=np.float64)

    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        return spaces.Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32)

    def _compute_obs(self) -> np.ndarray:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()
        rel = self._target_waypoint - pos
        dist = np.array([np.linalg.norm(rel)])
        obs = np.concatenate([pos, rpy, vel, ang_vel, rel, dist]).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()

        target = self._target_waypoint
        distance = np.linalg.norm(pos - target)
        vel_mag = np.linalg.norm(vel)
        ang_vel_mag = np.linalg.norm(ang_vel)
        tilt = np.sqrt(rpy[0] ** 2 + rpy[1] ** 2)

        reward = 0.0

        # 1. Alive
        reward += self.ALIVE_REWARD

        # 2. Distance improvement
        dist_improve = self.prev_distance - distance
        reward += dist_improve * self.DISTANCE_REWARD_WEIGHT
        self.prev_distance = distance
        self.best_distance = min(self.best_distance, distance)

        # 3. Proximity bonus
        reward += 2.0 * np.exp(-distance)

        # 4. Approach reward (velocity alignment)
        if vel_mag > 0.1:
            direction = (target - pos) / (distance + 1e-6)
            vel_dir = vel / (vel_mag + 1e-6)
            alignment = np.dot(direction, vel_dir)
            reward += alignment * self.APPROACH_REWARD_WEIGHT

        # 5. Velocity penalty
        if vel_mag > self.DESIRED_VELOCITY:
            reward -= (vel_mag - self.DESIRED_VELOCITY) * self.VELOCITY_PENALTY_WEIGHT

        # 6. Stability
        stability = (1.0 - min(tilt / 0.5, 1.0)) * self.STABILITY_REWARD_WEIGHT
        reward += stability
        if ang_vel_mag > 1.5:
            reward -= (ang_vel_mag - 1.5) * 1.0

        # 7. Waypoint / hover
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

    def _compute_terminated(self) -> bool:
        return self.hover_counter >= self._required_hover_steps

    def _compute_truncated(self) -> bool:
        return self._out_of_bounds() or self._time_limit_reached()

    def _compute_info(self) -> dict:
        pos = self._get_pos()
        return {
            "distance": float(np.linalg.norm(pos - self._target_waypoint)),
            "target_waypoint": self._target_waypoint.copy(),
            "reached_waypoint": self.reached_waypoint,
            "hover_progress": self.hover_counter / max(1, self._required_hover_steps),
        }

    # ------------------------------------------------------------------

    def _on_reset(self):
        self._target_waypoint = self._generate_random_waypoint()
        self.prev_distance = float(np.linalg.norm(self._initial_pos - self._target_waypoint))
        self.best_distance = self.prev_distance
        self.hover_counter = 0
        self.reached_waypoint = False
        self.first_reach = False


# ---------------------------------------------------------------------------
# Vectorized VecEnv
# ---------------------------------------------------------------------------

from .vec_env import CrazyFlowVecEnv  # noqa: E402


class RandomWaypointVecEnv(CrazyFlowVecEnv):
    """Vectorized RandomWaypointEnv — each env gets an independent random goal."""

    EPISODE_LEN_SEC = 20.0

    # Waypoint sampling ranges (same as scalar env)
    WP_X_MIN, WP_X_MAX = 1.0, 5.0
    WP_Y_MIN, WP_Y_MAX = 1.0, 5.0
    WP_Z_MIN, WP_Z_MAX = 1.0, 3.5
    _WAYPOINT_RADIUS    = 0.5
    _REQUIRED_HOVER_STEPS = int(1.5 * 30)  # 1.5 s * 30 Hz
    _INIT_POS = np.array([0.0, 0.0, 0.5], dtype=np.float32)

    def __init__(self, n_envs: int = 64):
        self._rng = np.random.default_rng(seed=0)
        # Per-env state
        self._goals          = self._sample_goals(n_envs)  # (n, 3)
        self._hover_counts   = np.zeros(n_envs, dtype=np.int32)
        self._prev_distances = np.linalg.norm(
            self._INIT_POS - self._goals, axis=1
        ).astype(np.float32)
        self._first_reach    = np.zeros(n_envs, dtype=bool)
        super().__init__(RandomWaypointEnv, n_envs)

    def _sample_goals(self, n: int) -> np.ndarray:
        x = self._rng.uniform(self.WP_X_MIN, self.WP_X_MAX, size=n)
        y = self._rng.uniform(self.WP_Y_MIN, self.WP_Y_MAX, size=n)
        z = self._rng.uniform(self.WP_Z_MIN, self.WP_Z_MAX, size=n)
        return np.stack([x, y, z], axis=1).astype(np.float32)

    def _observation_space(self):
        return spaces.Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32)

    def _compute_obs_all(self, pos, rpy, vel, ang_vel):
        rel  = self._goals - pos                                   # (n, 3)
        dist = np.linalg.norm(rel, axis=1, keepdims=True)         # (n, 1)
        obs  = np.concatenate([pos, rpy, vel, ang_vel, rel, dist], axis=1)
        return obs.astype(np.float32)

    def _compute_reward_all(self, pos, rpy, vel, ang_vel):
        vel_mag     = np.linalg.norm(vel, axis=1)
        ang_vel_mag = np.linalg.norm(ang_vel, axis=1)
        tilt        = np.sqrt(rpy[:, 0]**2 + rpy[:, 1]**2)
        distance    = np.linalg.norm(pos - self._goals, axis=1)

        reward = np.zeros(self.n_envs, dtype=np.float32)

        # 1. Alive
        reward += 0.3

        # 2. Distance improvement
        dist_improve = self._prev_distances - distance
        reward += dist_improve * 10.0
        self._prev_distances = distance.copy()

        # 3. Proximity bonus
        reward += 2.0 * np.exp(-distance)

        # 4. Approach reward (velocity alignment)
        # Vectorized: dot(direction, vel_dir) for all envs
        rel    = self._goals - pos
        rel_n  = rel / (distance[:, None] + 1e-6)
        vel_n  = vel / (vel_mag[:, None] + 1e-6)
        align  = np.sum(rel_n * vel_n, axis=1)
        reward += np.where(vel_mag > 0.1, align * 3.0, 0.0)

        # 5. Velocity penalty
        DESIRED_VELOCITY = 1.2
        reward -= np.where(
            vel_mag > DESIRED_VELOCITY,
            (vel_mag - DESIRED_VELOCITY) * 1.5,
            0.0,
        )

        # 6. Stability
        stability = (1.0 - np.minimum(tilt / 0.5, 1.0)) * 2.0
        reward += stability
        reward -= np.where(ang_vel_mag > 1.5, ang_vel_mag - 1.5, 0.0)

        # 7. Waypoint / hover
        in_radius = distance <= self._WAYPOINT_RADIUS

        first_reach_now = in_radius & ~self._first_reach
        self._first_reach |= first_reach_now
        reward += first_reach_now.astype(np.float32) * 15.0

        is_hovering = (
            in_radius
            & (vel_mag < 0.4)
            & (ang_vel_mag < 0.8)
            & (tilt < 0.3)
        )
        self._hover_counts = np.where(
            is_hovering,
            self._hover_counts + 1,
            np.maximum(0, self._hover_counts - 1),
        )
        self._hover_counts = np.where(
            ~in_radius,
            np.maximum(0, self._hover_counts - 1),
            self._hover_counts,
        )
        reward += is_hovering.astype(np.float32) * 5.0

        complete = self._hover_counts >= self._REQUIRED_HOVER_STEPS
        reward += complete.astype(np.float32) * 100.0

        return np.clip(reward, -100.0, 200.0).astype(np.float32)

    def _compute_terminated_all(self, pos, rpy, vel, ang_vel):
        return self._hover_counts >= self._REQUIRED_HOVER_STEPS

    def _on_reset_all(self):
        self._goals          = self._sample_goals(self.n_envs)
        self._hover_counts[:]   = 0
        self._prev_distances[:] = np.linalg.norm(
            self._INIT_POS - self._goals, axis=1
        ).astype(np.float32)
        self._first_reach[:]    = False

    def _on_reset_indices(self, indices):
        new_goals = self._sample_goals(len(indices))
        self._goals[indices]          = new_goals
        self._hover_counts[indices]   = 0
        self._prev_distances[indices] = np.linalg.norm(
            self._INIT_POS - new_goals, axis=1
        ).astype(np.float32)
        self._first_reach[indices]    = False
