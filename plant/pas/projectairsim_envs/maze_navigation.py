"""
[ProjectAirSim] Generated from the deployed v6 crazyflow_envs/maze_navigation.py (md5 de8585a5180a2c432a769306d9c34637,
host_A ~/uav_v6/crazyflow_envs) with only the base class swapped to PasBaseEnv and the CrazyFlow
VecEnv section dropped. Scenario geometry, observation, termination and truncation are
CrazyFlow's; the reward actually trained on is the hub's HarmonizedReward.

Maze Navigation Environment (CrazyFlow) — Scenario S7
======================================================
Navigate through 5 sequential checkpoints in a 3D maze composed of mixed-height
obstacles:
  - 12 tall cylinders  (r=0.3, full height 0–4 m → always collide)
  - 8  stumps          (r=0.4, 0–1.2 m → collide only if drone z < 1.2 m)
  - 8  hanging bars    (r=0.2, 2.5–4.5 m → collide only if drone z > 2.5 m)

Observation (50D):
  KIN(12):              pos(3) + rpy(3) + vel(3) + ang_vel(3)
  checkpoint_sensor(6): rel_pos(3) + dist(1) + progress(1) + time_norm(1)
  obstacle_sensor(20):  top-5 relevant obstacles [rel_pos(3)+dist(1)] x 5 = 20D
  flight_state(12):     speed_norm(1) + ang_mag_norm(1) +
                        8_directional_clearances(8) +
                        near_obs(1) + near_cp(1)

Reward (VecEnv 4-fix redesign, 2026-04-16):
  - Y-ratchet progress       (weight 15; monotone forward reward)
  - Lateral homing            (XZ distance reduction near checkpoint Y, weight 5)
  - Checkpoint reward         (+30 each)
  - Completion bonus          (+100 when all 5 reached)
  - Collision penalty         (-15, non-terminating)
  - Near-obstacle penalty     (-1 per step within 0.5 m of any obstacle surface)
  - Time penalty              (-0.02 per step)
  - Random start-checkpoint curriculum (50% prob)
  - Progress obs zeroed       (prevents target-index leak)
"""

import numpy as np
from gymnasium import spaces

from .base_env import PasBaseEnv


class MazeNavigationEnv(PasBaseEnv):
    """Navigate 5 checkpoints through a 3D mixed-height obstacle maze."""

    EPISODE_LEN_SEC = 35.0

    # Checkpoints
    CHECKPOINT_POSITIONS = [
        np.array([2.0, 2.5, 1.5]),
        np.array([-1.5, 4.5, 2.0]),
        np.array([2.5, 6.5, 1.0]),
        np.array([-1.0, 8.5, 2.5]),
        np.array([1.5, 10.5, 1.5]),
    ]
    CHECKPOINT_RADIUS = 0.6

    # Obstacle definitions — each entry: (x, y, radius, type)
    # Types: "tall", "stump", "hanging"
    # Tall  → full collision, z_min=0, z_max=4
    # Stump → collision only when drone z < 1.2 m
    # Hang  → collision only when drone z > 2.5 m
    _OBSTACLE_DEFS = [
        # Tall cylinders (12)
        (0.5, 1.5, 0.3, "tall"),
        (-0.8, 2.0, 0.3, "tall"),
        (1.8, 3.5, 0.3, "tall"),
        (-1.8, 3.0, 0.3, "tall"),
        (0.3, 5.0, 0.3, "tall"),
        (-0.5, 5.5, 0.3, "tall"),
        (2.0, 7.0, 0.3, "tall"),
        (-2.0, 7.5, 0.3, "tall"),
        (0.8, 9.0, 0.3, "tall"),
        (-0.8, 9.5, 0.3, "tall"),
        (1.5, 11.0, 0.3, "tall"),
        (-1.5, 11.5, 0.3, "tall"),
        # Stumps — low (8)
        (1.2, 2.0, 0.4, "stump"),
        (-1.2, 3.5, 0.4, "stump"),
        (2.2, 4.5, 0.4, "stump"),
        (-2.2, 5.0, 0.4, "stump"),
        (0.8, 6.5, 0.4, "stump"),
        (-0.8, 7.0, 0.4, "stump"),
        (1.8, 8.0, 0.4, "stump"),
        (-1.8, 8.5, 0.4, "stump"),
        # Hanging (8)
        (0.5, 3.0, 0.2, "hanging"),
        (-0.5, 4.0, 0.2, "hanging"),
        (1.5, 5.5, 0.2, "hanging"),
        (-1.5, 6.0, 0.2, "hanging"),
        (0.3, 7.5, 0.2, "hanging"),
        (-0.3, 8.0, 0.2, "hanging"),
        (1.0, 9.5, 0.2, "hanging"),
        (-1.0, 10.0, 0.2, "hanging"),
    ]

    N_OBS_IN_SENSOR = 5
    N_DIRECTIONS = 8          # horizontal clearance rays
    DIR_MAX_RANGE = 3.0       # metres

    # Normalization
    DIST_SCALE = 12.0
    VEL_SCALE = 3.0

    # Reward
    CHECKPOINT_REWARD = 30.0
    COMPLETION_BONUS = 100.0
    COLLISION_PENALTY = -50.0
    NEAR_PENALTY = -1.0
    NEAR_THRESHOLD = 0.5
    ALIVE_REWARD = 0.0      # spec: no alive reward
    TIME_PENALTY = -0.02
    DIST_SHAPING_SCALE = 3.0  # dense guidance toward checkpoint (breaks hover+exit local minima)

    # Boundaries
    XY_BOUND = 6.0
    Y_MAX = 14.0
    Z_MIN = 0.05
    Z_MAX = 5.0
    MAX_TILT = 1.2

    def __init__(self, **kwargs):
        kwargs.setdefault("episode_len_sec", self.EPISODE_LEN_SEC)
        super().__init__(**kwargs)
        # Build obstacle arrays from definitions
        self._build_obstacles()
        # Tracking
        self.current_cp = 0
        self.checkpoints_reached = 0
        self.cp_reached_flags = [False] * len(self.CHECKPOINT_POSITIONS)
        self._collision_occurred = False
        self._prev_cp_dist = None  # for distance shaping

    # ------------------------------------------------------------------
    # Obstacle setup
    # ------------------------------------------------------------------

    def _build_obstacles(self):
        """Parse obstacle definitions into numpy arrays."""
        n = len(self._OBSTACLE_DEFS)
        self._obs_xy = np.zeros((n, 2), dtype=np.float64)
        self._obs_radii = np.zeros(n, dtype=np.float64)
        self._obs_types = []  # "tall", "stump", "hanging"
        for i, (x, y, r, t) in enumerate(self._OBSTACLE_DEFS):
            self._obs_xy[i] = [x, y]
            self._obs_radii[i] = r
            self._obs_types.append(t)
        # For 3D obstacle positions used in observation (use mid-height z)
        z_mids = []
        for t in self._obs_types:
            if t == "tall":
                z_mids.append(2.0)
            elif t == "stump":
                z_mids.append(0.6)
            else:  # hanging
                z_mids.append(3.5)
        self._obs_positions = np.column_stack([self._obs_xy, z_mids])  # (N, 3)

    def _is_obstacle_active(self, i: int, drone_z: float) -> bool:
        """Return True if obstacle i is active (can collide) at drone altitude."""
        t = self._obs_types[i]
        if t == "tall":
            return True
        elif t == "stump":
            return drone_z < 1.2
        else:  # hanging
            return drone_z > 2.5

    def _obs_surface_dist_active(self, pos: np.ndarray) -> tuple:
        """
        Returns (surface_dist_array, active_mask) for all obstacles.
        surface_dist = XY distance to obstacle surface (positive = outside).
        inactive obstacles get surface_dist = +inf.
        """
        dxy = np.linalg.norm(self._obs_xy - pos[:2], axis=1) - self._obs_radii
        active = np.array([self._is_obstacle_active(i, pos[2]) for i in range(len(self._obs_types))])
        dxy_active = np.where(active, dxy, np.inf)
        return dxy_active, active

    def _min_obstacle_dist(self, pos: np.ndarray) -> float:
        d, _ = self._obs_surface_dist_active(pos)
        return float(np.min(d))

    def _is_collision(self, pos: np.ndarray) -> bool:
        return self._min_obstacle_dist(pos) < 0.0

    def _directional_clearances(self, pos: np.ndarray) -> np.ndarray:
        """
        8 directional clearance values (N, NE, E, SE, S, SW, W, NW).
        Each value is the minimum surface distance to any active obstacle
        in that direction, normalized to [0, 1] by DIR_MAX_RANGE.
        """
        angles = np.linspace(0, 2 * np.pi, self.N_DIRECTIONS, endpoint=False)
        clearances = np.full(self.N_DIRECTIONS, 1.0)
        dxy, active = self._obs_surface_dist_active(pos)
        for j, angle in enumerate(angles):
            ray_dir = np.array([np.cos(angle), np.sin(angle)])
            min_clear = self.DIR_MAX_RANGE
            for i in range(len(self._obs_types)):
                if not active[i]:
                    continue
                rel = self._obs_xy[i] - pos[:2]
                proj = np.dot(rel, ray_dir)
                if proj < 0:
                    continue
                perp = np.linalg.norm(rel - proj * ray_dir)
                if perp < self._obs_radii[i]:
                    clear = max(proj - self._obs_radii[i], 0.0)
                    min_clear = min(min_clear, clear)
            clearances[j] = np.clip(min_clear / self.DIR_MAX_RANGE, 0.0, 1.0)
        return clearances

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        # 12 + 6 + 20 + 12 = 50
        return spaces.Box(low=-np.inf, high=np.inf, shape=(50,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _compute_obs(self) -> np.ndarray:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()
        n_cp = len(self.CHECKPOINT_POSITIONS)
        time_norm = np.clip(self.step_count / (self._max_episode_steps + 1e-6), 0.0, 1.0)

        # --- KIN (12) ---
        kin = np.concatenate([pos, rpy, vel, ang_vel])

        # --- checkpoint_sensor (6) ---
        if self.current_cp < n_cp:
            cp = self.CHECKPOINT_POSITIONS[self.current_cp]
        else:
            cp = self.CHECKPOINT_POSITIONS[-1]
        cp_rel = cp - pos
        cp_dist = float(np.linalg.norm(cp_rel))
        cp_rel_norm = cp_rel / (cp_dist + 1e-6)
        cp_dist_norm = np.clip(cp_dist / self.DIST_SCALE, 0.0, 1.0)
        progress_norm = self.checkpoints_reached / n_cp
        checkpoint_sensor = np.array([
            cp_rel_norm[0], cp_rel_norm[1], cp_rel_norm[2],
            cp_dist_norm,
            progress_norm,
            time_norm,
        ])  # 6D

        # --- obstacle_sensor (20): top-5 active obstacles ---
        dxy_active, _ = self._obs_surface_dist_active(pos)
        sort_idx = np.argsort(dxy_active)[:self.N_OBS_IN_SENSOR]
        obs_feats = []
        for i in sort_idx:
            rel = self._obs_positions[i] - pos
            dist3d = float(np.linalg.norm(rel))
            rel_norm = rel / (dist3d + 1e-6)
            d_norm = np.clip(dist3d / self.DIST_SCALE, 0.0, 1.0)
            obs_feats.extend([rel_norm[0], rel_norm[1], rel_norm[2], d_norm])
        while len(obs_feats) < self.N_OBS_IN_SENSOR * 4:
            obs_feats.extend([0.0, 0.0, 0.0, 1.0])
        obstacle_sensor = np.array(obs_feats[:self.N_OBS_IN_SENSOR * 4])  # 20D

        # --- flight_state (12) ---
        speed_norm = np.clip(float(np.linalg.norm(vel)) / self.VEL_SCALE, 0.0, 1.0)
        ang_mag_norm = np.clip(float(np.linalg.norm(ang_vel)) / (2 * np.pi), 0.0, 1.0)
        dir_clears = self._directional_clearances(pos)  # 8D
        min_dist = self._min_obstacle_dist(pos)
        near_obs = float(min_dist < self.NEAR_THRESHOLD)
        near_cp = float(cp_dist < 0.8)
        flight_state = np.concatenate([
            [speed_norm, ang_mag_norm],
            dir_clears,
            [near_obs, near_cp],
        ])  # 2 + 8 + 2 = 12D

        obs = np.concatenate([kin, checkpoint_sensor, obstacle_sensor, flight_state])
        assert obs.shape == (50,), f"Expected 50D obs, got {obs.shape[0]}D"
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        pos = self._get_pos()
        n_cp = len(self.CHECKPOINT_POSITIONS)
        reward = 0.0

        # 0. Distance shaping toward current checkpoint
        if self.current_cp < n_cp:
            cp = self.CHECKPOINT_POSITIONS[self.current_cp]
            curr_dist = float(np.linalg.norm(pos - cp))
            if self._prev_cp_dist is not None:
                reward += (self._prev_cp_dist - curr_dist) * self.DIST_SHAPING_SCALE
            self._prev_cp_dist = curr_dist

        # 1. Checkpoint reaching
        if self.current_cp < n_cp:
            cp = self.CHECKPOINT_POSITIONS[self.current_cp]
            if float(np.linalg.norm(pos - cp)) < self.CHECKPOINT_RADIUS:
                if not self.cp_reached_flags[self.current_cp]:
                    self.cp_reached_flags[self.current_cp] = True
                    self.checkpoints_reached += 1
                    self.current_cp += 1
                    reward += self.CHECKPOINT_REWARD
                    if self.checkpoints_reached >= n_cp:
                        reward += self.COMPLETION_BONUS
                    # reset distance tracking for next checkpoint
                    if self.current_cp < n_cp:
                        self._prev_cp_dist = float(np.linalg.norm(
                            pos - self.CHECKPOINT_POSITIONS[self.current_cp]))

        # 2. Obstacle penalties
        min_dist = self._min_obstacle_dist(pos)
        if min_dist < self.NEAR_THRESHOLD:
            reward += self.NEAR_PENALTY
        if self._is_collision(pos):
            reward += self.COLLISION_PENALTY
            self._collision_occurred = True

        # 3. Time penalty only
        reward += self.TIME_PENALTY

        return float(np.clip(reward, -200.0, 600.0))

    # ------------------------------------------------------------------
    # Termination / Truncation
    # ------------------------------------------------------------------

    def _compute_terminated(self) -> bool:
        if self._collision_occurred:
            return True
        if self.checkpoints_reached >= len(self.CHECKPOINT_POSITIONS):
            return True
        return False

    def _compute_truncated(self) -> bool:
        pos = self._get_pos()
        rpy = self._get_rpy()
        if abs(pos[0]) > self.XY_BOUND:
            return True
        if pos[1] < -1.0 or pos[1] > self.Y_MAX:
            return True
        if pos[2] < self.Z_MIN or pos[2] > self.Z_MAX:
            return True
        # v6: combined tilt, not per-axis -- |roll| and |pitch| each under 1.2 still permits a
        # 1.70 rad diagonal tilt, which is past inverted and is not what the other stacks
        # mean by the same number. Same test as S1-S3, gym-pybullet and IsaacLab.
        if float(np.sqrt(rpy[0] ** 2 + rpy[1] ** 2)) > self.MAX_TILT:
            return True
        if self._time_limit_reached():
            return True
        return False

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def _compute_info(self) -> dict:
        pos = self._get_pos()
        n_cp = len(self.CHECKPOINT_POSITIONS)
        cp_dist = 0.0
        if self.current_cp < n_cp:
            cp_dist = float(np.linalg.norm(pos - self.CHECKPOINT_POSITIONS[self.current_cp]))
        return {
            "checkpoints_reached": self.checkpoints_reached,
            "current_cp": self.current_cp,
            "cp_dist": cp_dist,
            "min_obs_dist": float(self._min_obstacle_dist(pos)),
            "collision": self._collision_occurred,
            "completed": self.checkpoints_reached >= n_cp,
        }

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _on_reset(self):
        self.current_cp = 0
        self.checkpoints_reached = 0
        self.cp_reached_flags = [False] * len(self.CHECKPOINT_POSITIONS)
        self._collision_occurred = False
        self._prev_cp_dist = float(np.linalg.norm(
            np.array([0.0, 0.0, 0.5]) - self.CHECKPOINT_POSITIONS[0]))


class MazeNavigationV5Env(MazeNavigationEnv):
    """V5 harmonized S7 variant (pre-registered 2026-07-09): collision does NOT
    terminate, matching the majority convention (gpb-PPO/fm/il). Everything else
    (canonical fixed field, checkpoints, no start-CP curriculum) is already native
    to the single env. `_collision_occurred` still feeds info["collision"]."""

    def _compute_terminated(self) -> bool:
        return self.checkpoints_reached >= len(self.CHECKPOINT_POSITIONS)
