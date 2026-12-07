"""
[ProjectAirSim] Generated from the deployed v6 crazyflow_envs/obstacle_nav.py (md5 bb06a4b3e3516f443a911f13e8802cf0,
host_A ~/uav_v6/crazyflow_envs) with only the base class swapped to PasBaseEnv and the CrazyFlow
VecEnv section dropped. Scenario geometry, observation, termination and truncation are
CrazyFlow's; the reward actually trained on is the hub's HarmonizedReward.

Obstacle Navigation Environment (CrazyFlow) — Scenario S5
===========================================================
The drone must reach goal [4.0, 4.5, 3.0] while avoiding 10 randomly-placed
cylindrical obstacles (radius 0.3–0.6 m, treated as infinite vertical pillars).

Observation (40D):
  KIN(12):        pos(3) + rpy(3) + vel(3) + ang_vel(3)
  goal_rel(3):    normalized goal relative position
  goal_dist(1):   normalized distance to goal
  obstacle_sensor(20): top-5 closest obstacles, each [rel_x, rel_y, rel_z, dist] = 4D -> 5x4=20D
  flight_state(4): [near_obs_flag, near_goal_flag, speed_norm, min_dist_norm]

Reward (single-env ObstacleNavEnv — unchanged):
  - Distance improvement shaping  (pursuit_weight=10)
  - Near-obstacle penalty          (-2 per step when within 0.5 m of any obstacle)
  - Goal bonus                     (+100 on arrival)
  - Collision penalty              (-50 on cylinder hit, terminates)
  - Alive reward                   (+0.05 per step)
  - Time penalty                   (-0.02 per step)

Reward (VecEnv ObstacleNavVecEnv — redesigned 2026-04-16):
  Based on IsaacLab S5 batch2 reward redesign (233 → 291).
  Key change: soften collision model (no termination on collision).
  - Distance improvement shaping    (scale=10, kept)
  - Near-obstacle penalty           (-1.0 per step, reduced from -2.0)
  - Collision penalty               (-10.0, continues episode; was -50 + terminate)
  - Goal bonus                      (+100 on arrival, kept)
  - Velocity-toward-goal bonus      (+2.0 when alignment > 0.3)
  - Clearance bonus                 (+0.5 when min_dist > 1.0m and making progress)
  - Proximity bonus                 (+3.0 when < 2.0m from goal)
  - Alive reward                    (+0.05 per step, kept)
  - Time penalty                    (-0.02 per step, kept)
"""

import numpy as np
from gymnasium import spaces

from .base_env import PasBaseEnv


class ObstacleNavEnv(PasBaseEnv):
    """Navigate to goal while avoiding 10 static cylindrical obstacles."""

    EPISODE_LEN_SEC = 30.0

    # Goal
    GOAL = np.array([4.0, 4.5, 3.0])
    GOAL_RADIUS = 0.3        # metres — success threshold
    REQUIRED_HOVER_STEPS = 30  # ~1 s at 30 Hz

    # Obstacles
    N_OBS = 10
    OBS_RADIUS_MIN = 0.3
    OBS_RADIUS_MAX = 0.6
    OBS_XY_RANGE = (-3.0, 3.0)   # random placement

    # Observation normalization scales
    DIST_SCALE = 10.0      # metres
    VEL_SCALE = 3.0        # m/s
    ANG_SCALE = np.pi      # rad/s (for rpy), also used for ang_vel

    # Reward coefficients
    DIST_REWARD_SCALE = 10.0
    NEAR_OBS_PENALTY = -2.0      # per step when drone is within 0.5 m of obstacle surface
    NEAR_THRESHOLD = 0.5         # metres from cylinder surface
    GOAL_BONUS = 100.0
    COLLISION_PENALTY = -50.0
    ALIVE_REWARD = 0.05
    TIME_PENALTY = -0.02

    # Boundaries
    XY_BOUND = 8.0
    Z_MIN = 0.05
    Z_MAX = 5.0
    MAX_TILT = 1.2

    # Number of obstacles to include in observation
    N_OBS_IN_SENSOR = 5

    def __init__(self, **kwargs):
        kwargs.setdefault("episode_len_sec", self.EPISODE_LEN_SEC)
        super().__init__(**kwargs)
        # Obstacle state (randomized on reset)
        self._obs_positions = np.zeros((self.N_OBS, 3), dtype=np.float64)
        self._obs_radii = np.full(self.N_OBS, 0.4, dtype=np.float64)
        # Tracking
        self.prev_goal_dist = float(np.linalg.norm(self._initial_pos - self.GOAL))
        self.hover_steps = 0
        self._collision_occurred = False
        self._goal_reached = False

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        # 12 + 3 + 1 + 20 + 4 = 40
        return spaces.Box(low=-np.inf, high=np.inf, shape=(40,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Obstacle helpers
    # ------------------------------------------------------------------

    def _randomize_obstacles(self):
        """Place obstacles randomly, ensuring none block the start or goal."""
        # self.np_random, not a fresh generator: CrazyFlowBaseEnv.reset does forward its
        # seed to gymnasium, and a bare reset() leaves that stream advancing rather than
        # re-seeding it, so the whole episode sequence replays from the one seed the
        # harness passes at build time. default_rng(seed=None) drew fresh OS entropy on
        # every reset, which is why two runs of the same eval disagreed on this scenario.
        rng = self.np_random
        positions = []
        radii = []
        attempts = 0
        while len(positions) < self.N_OBS and attempts < 500:
            attempts += 1
            x = rng.uniform(*self.OBS_XY_RANGE)
            y = rng.uniform(*self.OBS_XY_RANGE)
            r = rng.uniform(self.OBS_RADIUS_MIN, self.OBS_RADIUS_MAX)
            center = np.array([x, y, 0.75])  # mid-height of 1.5 m pillar
            # Reject if too close to start or goal
            dist_start = np.linalg.norm(center[:2] - self._initial_pos[:2])
            dist_goal = np.linalg.norm(center[:2] - self.GOAL[:2])
            if dist_start < 0.8 or dist_goal < 0.8:
                continue
            positions.append(center)
            radii.append(r)
        # Pad with far-away obstacles if we couldn't place all
        while len(positions) < self.N_OBS:
            positions.append(np.array([100.0, 100.0, 0.75]))
            radii.append(0.3)
        self._obs_positions = np.array(positions, dtype=np.float64)
        self._obs_radii = np.array(radii, dtype=np.float64)

    def _obs_xy_dist(self, pos: np.ndarray) -> np.ndarray:
        """Return horizontal (XY-plane) distance from drone to each obstacle surface."""
        dxy = np.linalg.norm(self._obs_positions[:, :2] - pos[:2], axis=1)
        return dxy - self._obs_radii  # positive = clearance, negative = inside

    def _min_obstacle_dist(self, pos: np.ndarray) -> float:
        return float(np.min(self._obs_xy_dist(pos)))

    def _is_collision(self, pos: np.ndarray) -> bool:
        return self._min_obstacle_dist(pos) < 0.0

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _compute_obs(self) -> np.ndarray:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()

        # --- KIN (12) ---
        kin = np.concatenate([pos, rpy, vel, ang_vel])

        # --- goal_rel (3) + goal_dist (1) ---
        goal_rel = self.GOAL - pos
        goal_dist = np.linalg.norm(goal_rel)
        goal_rel_norm = goal_rel / (goal_dist + 1e-6)
        goal_dist_norm = np.clip(goal_dist / self.DIST_SCALE, 0.0, 1.0)

        # --- obstacle_sensor (20): top-5 by XY distance ---
        dists_xy = self._obs_xy_dist(pos)  # (N_OBS,)
        # Use raw XY horizontal distance for sorting (closest first)
        sort_idx = np.argsort(dists_xy)[:self.N_OBS_IN_SENSOR]
        obs_feats = []
        for i in sort_idx:
            rel = self._obs_positions[i] - pos
            dist3d = np.linalg.norm(rel)
            rel_norm = rel / (dist3d + 1e-6)
            dist_norm = np.clip(dist3d / self.DIST_SCALE, 0.0, 1.0)
            obs_feats.extend([rel_norm[0], rel_norm[1], rel_norm[2], dist_norm])
        # Pad if fewer than N_OBS_IN_SENSOR obstacles
        while len(obs_feats) < self.N_OBS_IN_SENSOR * 4:
            obs_feats.extend([0.0, 0.0, 0.0, 1.0])
        obstacle_sensor = np.array(obs_feats[:self.N_OBS_IN_SENSOR * 4], dtype=np.float64)

        # --- flight_state (4) ---
        min_dist = max(self._min_obstacle_dist(pos), 0.0)
        near_obs_flag = float(min_dist < self.NEAR_THRESHOLD)
        near_goal_flag = float(goal_dist < 0.5)
        speed_norm = np.clip(np.linalg.norm(vel) / self.VEL_SCALE, 0.0, 1.0)
        min_dist_norm = np.clip(min_dist / 2.0, 0.0, 1.0)
        flight_state = np.array([near_obs_flag, near_goal_flag, speed_norm, min_dist_norm])

        obs = np.concatenate([kin, goal_rel_norm, [goal_dist_norm], obstacle_sensor, flight_state])
        assert obs.shape == (40,), f"Expected 40D obs, got {obs.shape[0]}D"
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        pos = self._get_pos()
        vel = self._get_vel()

        reward = 0.0

        goal_dist = float(np.linalg.norm(pos - self.GOAL))

        # 1. Distance improvement shaping
        dist_improvement = self.prev_goal_dist - goal_dist
        reward += float(np.clip(dist_improvement * self.DIST_REWARD_SCALE, -30.0, 30.0))
        self.prev_goal_dist = goal_dist

        # 2. Near-obstacle penalty
        min_dist = self._min_obstacle_dist(pos)
        if min_dist < self.NEAR_THRESHOLD:
            reward += self.NEAR_OBS_PENALTY

        # 3. Goal bonus
        if goal_dist < self.GOAL_RADIUS:
            self.hover_steps += 1
            if self.hover_steps == 1:
                reward += self.GOAL_BONUS
                self._goal_reached = True
        else:
            self.hover_steps = max(0, self.hover_steps - 1)

        # 4. Collision penalty
        if self._is_collision(pos):
            reward += self.COLLISION_PENALTY
            self._collision_occurred = True

        # 5. Alive + time
        reward += self.ALIVE_REWARD
        reward += self.TIME_PENALTY

        return float(np.clip(reward, -200.0, 500.0))

    # ------------------------------------------------------------------
    # Termination / Truncation
    # ------------------------------------------------------------------

    def _compute_terminated(self) -> bool:
        if self._collision_occurred:
            return True
        if self.hover_steps >= self.REQUIRED_HOVER_STEPS:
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
            "goal_dist": float(np.linalg.norm(pos - self.GOAL)),
            "min_obs_dist": float(self._min_obstacle_dist(pos)),
            "collision": self._collision_occurred,
            "goal_reached": self._goal_reached,
            "hover_steps": self.hover_steps,
        }

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _on_reset(self):
        self._randomize_obstacles()
        self.prev_goal_dist = float(np.linalg.norm(self._initial_pos - self.GOAL))
        self.hover_steps = 0
        self._collision_occurred = False
        self._goal_reached = False
