"""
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

from .base_env import CrazyFlowBaseEnv


class MazeNavigationEnv(CrazyFlowBaseEnv):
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


# ---------------------------------------------------------------------------
# Vectorized VecEnv
# ---------------------------------------------------------------------------

from .vec_env import CrazyFlowVecEnv  # noqa: E402


class MazeNavigationVecEnv(CrazyFlowVecEnv):
    """Vectorized MazeNavigationEnv — 4-fix reward redesign (2026-04-16).

    Fixes applied (mirroring S6 pattern but adapted for zigzag checkpoints):
      1. Y-ratchet progress replaces distance-improvement shaping
      2. Softer collision model (penalty only, non-terminating)
      3. Random start-checkpoint curriculum
      4. Progress observation zeroed to remove target-index leak
    """

    EPISODE_LEN_SEC = 35.0

    _CHECKPOINT_POSITIONS = np.array([
        [2.0, 2.5, 1.5],
        [-1.5, 4.5, 2.0],
        [2.5, 6.5, 1.0],
        [-1.0, 8.5, 2.5],
        [1.5, 10.5, 1.5],
    ], dtype=np.float32)
    _N_CP            = 5
    _CP_RADIUS       = 0.6
    _NEAR_THRESHOLD  = 0.5
    _DIST_SCALE      = 12.0
    _N_OBS_IN_SENSOR = 5
    _N_DIRECTIONS    = 8
    _DIR_MAX_RANGE   = 3.0
    _INIT_POS = np.array([0.0, 0.0, 0.5], dtype=np.float32)

    # 4-fix reward constants
    _PROGRESS_WEIGHT = 15.0          # lower than S6's 20 — maze requires lateral movement
    _RANDOM_START_CP_PROB = 0.5

    # Obstacle arrays built once at class level (shared, read-only)
    _OBSTACLE_DEFS = [
        # Tall cylinders (12): z_mid=2.0, type=0
        (0.5, 1.5, 0.3, 0), (-0.8, 2.0, 0.3, 0), (1.8, 3.5, 0.3, 0),
        (-1.8, 3.0, 0.3, 0), (0.3, 5.0, 0.3, 0), (-0.5, 5.5, 0.3, 0),
        (2.0, 7.0, 0.3, 0), (-2.0, 7.5, 0.3, 0), (0.8, 9.0, 0.3, 0),
        (-0.8, 9.5, 0.3, 0), (1.5, 11.0, 0.3, 0), (-1.5, 11.5, 0.3, 0),
        # Stumps (8): z_mid=0.6, type=1 — active when drone_z < 1.2
        (1.2, 2.0, 0.4, 1), (-1.2, 3.5, 0.4, 1), (2.2, 4.5, 0.4, 1),
        (-2.2, 5.0, 0.4, 1), (0.8, 6.5, 0.4, 1), (-0.8, 7.0, 0.4, 1),
        (1.8, 8.0, 0.4, 1), (-1.8, 8.5, 0.4, 1),
        # Hanging (8): z_mid=3.5, type=2 — active when drone_z > 2.5
        (0.5, 3.0, 0.2, 2), (-0.5, 4.0, 0.2, 2), (1.5, 5.5, 0.2, 2),
        (-1.5, 6.0, 0.2, 2), (0.3, 7.5, 0.2, 2), (-0.3, 8.0, 0.2, 2),
        (1.0, 9.5, 0.2, 2), (-1.0, 10.0, 0.2, 2),
    ]

    def __init__(self, n_envs: int = 64):
        self._rng = np.random.default_rng(seed=42)

        # Build shared obstacle arrays (done once per instance, but arrays are read-only)
        n_obs = len(self._OBSTACLE_DEFS)
        obs_xy    = np.zeros((n_obs, 2), dtype=np.float32)
        obs_radii = np.zeros(n_obs, dtype=np.float32)
        obs_types = np.zeros(n_obs, dtype=np.int32)  # 0=tall,1=stump,2=hanging
        z_mids    = np.zeros(n_obs, dtype=np.float32)
        for i, (x, y, r, t) in enumerate(self._OBSTACLE_DEFS):
            obs_xy[i]    = [x, y]
            obs_radii[i] = r
            obs_types[i] = t
            z_mids[i]    = [2.0, 0.6, 3.5][t]
        obs_positions = np.column_stack([obs_xy, z_mids])
        self._obs_xy        = obs_xy
        self._obs_radii_arr = obs_radii
        self._obs_types_arr = obs_types
        self._obs_positions = obs_positions.astype(np.float32)  # (n_obs, 3)
        self._n_obs         = n_obs

        # Per-env checkpoint tracking
        self._current_cp         = np.zeros(n_envs, dtype=np.int32)
        self._checkpoints_reached = np.zeros(n_envs, dtype=np.int32)
        self._cp_flags           = np.zeros((n_envs, self._N_CP), dtype=bool)
        self._collision          = np.zeros(n_envs, dtype=bool)

        # Fix 1: Y-ratchet + lateral homing tracking arrays
        self._max_y_reached = np.zeros(n_envs, dtype=np.float32)
        self._prev_pos      = np.tile(self._INIT_POS, (n_envs, 1)).astype(np.float32)
        # XZ distance to current checkpoint (for lateral homing reward)
        init_cp = self._CHECKPOINT_POSITIONS[0]
        init_xz_dist = float(np.sqrt((self._INIT_POS[0] - init_cp[0])**2
                                      + (self._INIT_POS[2] - init_cp[2])**2))
        self._prev_xz_dist = np.full(n_envs, init_xz_dist, dtype=np.float32)

        super().__init__(MazeNavigationEnv, n_envs)

    def _active_mask_all(self, pos: np.ndarray) -> np.ndarray:
        """Return active mask (n_envs, n_obs) based on drone altitude."""
        drone_z = pos[:, 2]                                  # (n,)
        # tall always active
        tall_mask    = (self._obs_types_arr == 0)[None, :]   # (1, n_obs)
        stump_mask   = ((self._obs_types_arr == 1)[None, :]  # (1, n_obs)
                        & (drone_z < 1.2)[:, None])          # (n, 1)
        hanging_mask = ((self._obs_types_arr == 2)[None, :]
                        & (drone_z > 2.5)[:, None])
        return tall_mask | stump_mask | hanging_mask          # (n, n_obs)

    def _obs_surface_dists_all(self, pos: np.ndarray) -> np.ndarray:
        """XY surface distances masked by activity. (n, n_obs). Inactive → +inf."""
        dxy    = np.linalg.norm(pos[:, None, :2] - self._obs_xy[None, :, :], axis=2)  # (n, n_obs)
        dxy   -= self._obs_radii_arr[None, :]
        active = self._active_mask_all(pos)
        return np.where(active, dxy, np.inf)

    def _observation_space(self):
        # 12 + 6 + 20 + 12 = 50
        return spaces.Box(low=-np.inf, high=np.inf, shape=(50,), dtype=np.float32)

    def _compute_obs_all(self, pos, rpy, vel, ang_vel):
        n = self.n_envs
        DS = self._DIST_SCALE
        time_norm = np.clip(self._step_counts / (self._max_episode_steps + 1e-6), 0.0, 1.0)

        # KIN (12)
        kin = np.concatenate([pos, rpy, vel, ang_vel], axis=1)

        # Checkpoint sensor (6)
        cp_idx   = np.minimum(self._current_cp, self._N_CP - 1)
        cp_pos   = self._CHECKPOINT_POSITIONS[cp_idx]      # (n, 3)
        cp_rel   = cp_pos - pos
        cp_dist  = np.linalg.norm(cp_rel, axis=1)
        cp_rel_n = cp_rel / (cp_dist[:, None] + 1e-6)
        cp_dist_n = np.clip(cp_dist / DS, 0.0, 1.0)
        # Fix 4: zero out progress to remove target-index leak (obs dim preserved)
        prog_n   = np.zeros(n, dtype=np.float32)
        checkpoint_sensor = np.concatenate([
            cp_rel_n,
            cp_dist_n[:, None],
            prog_n[:, None],
            time_norm[:, None].astype(np.float32),
        ], axis=1)  # (n, 6)

        # Obstacle sensor (20): top-5 active
        surf_dists = self._obs_surface_dists_all(pos)       # (n, n_obs)
        sort_idx   = np.argsort(surf_dists, axis=1)[:, :self._N_OBS_IN_SENSOR]
        obs_feats = np.zeros((n, self._N_OBS_IN_SENSOR * 4), dtype=np.float32)
        for k in range(self._N_OBS_IN_SENSOR):
            obs_i  = sort_idx[:, k]
            rel_3d = self._obs_positions[obs_i] - pos
            dist3d  = np.linalg.norm(rel_3d, axis=1, keepdims=True)
            rel_n   = rel_3d / (dist3d + 1e-6)
            dist_n  = np.clip(dist3d / DS, 0.0, 1.0)
            obs_feats[:, k*4:(k+1)*4] = np.concatenate([rel_n, dist_n], axis=1)

        # Flight state (12): speed + ang_mag + 8 clearances + near_obs + near_cp
        speed_n   = np.clip(np.linalg.norm(vel, axis=1) / 3.0, 0.0, 1.0)
        ang_mag_n = np.clip(np.linalg.norm(ang_vel, axis=1) / (2 * np.pi), 0.0, 1.0)
        # Directional clearances — use simple 8-direction per-env loop
        clearances = self._directional_clearances_all(pos)  # (n, 8)
        min_dist   = np.nanmin(np.where(surf_dists == np.inf, np.nan, surf_dists), axis=1)
        min_dist   = np.where(np.isnan(min_dist), self._DIR_MAX_RANGE, min_dist)
        near_obs   = (min_dist < self._NEAR_THRESHOLD).astype(np.float32)
        near_cp    = (cp_dist < 0.8).astype(np.float32)
        flight_state = np.concatenate([
            speed_n[:, None], ang_mag_n[:, None],
            clearances,
            near_obs[:, None], near_cp[:, None],
        ], axis=1)  # (n, 12)

        obs = np.concatenate([kin, checkpoint_sensor, obs_feats, flight_state], axis=1)
        return obs.astype(np.float32)

    def _directional_clearances_all(self, pos: np.ndarray) -> np.ndarray:
        """8-directional clearances (n, 8) — loops over envs for complex geometry."""
        n = self.n_envs
        angles   = np.linspace(0, 2 * np.pi, self._N_DIRECTIONS, endpoint=False)
        ray_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (8, 2)
        active   = self._active_mask_all(pos)   # (n, n_obs)
        result   = np.full((n, self._N_DIRECTIONS), 1.0, dtype=np.float32)
        for j in range(self._N_DIRECTIONS):
            ray_dir = ray_dirs[j]  # (2,)
            for i in range(self._n_obs):
                # Only envs where obstacle i is active
                env_active = active[:, i]  # (n,)
                rel_xy     = self._obs_xy[i] - pos[:, :2]             # (n, 2)
                proj       = np.dot(rel_xy, ray_dir)                   # (n,)
                perp       = np.linalg.norm(
                    rel_xy - proj[:, None] * ray_dir, axis=1
                )                                                       # (n,)
                hits = env_active & (proj > 0) & (perp < self._obs_radii_arr[i])
                clear = np.where(hits, np.maximum(proj - self._obs_radii_arr[i], 0.0),
                                 self._DIR_MAX_RANGE)
                result[:, j] = np.minimum(
                    result[:, j],
                    np.clip(clear / self._DIR_MAX_RANGE, 0.0, 1.0),
                )
        return result

    def _compute_reward_all(self, pos, rpy, vel, ang_vel):
        n = self.n_envs
        reward = np.zeros(n, dtype=np.float32)

        active = self._current_cp < self._N_CP

        # Fix 1: Y-ratchet progress (replaces distance-improvement shaping)
        delta_y = np.maximum(pos[:, 1] - self._max_y_reached, 0.0)
        reward += np.where(active, self._PROGRESS_WEIGHT * delta_y, 0.0).astype(np.float32)
        self._max_y_reached = np.maximum(self._max_y_reached, pos[:, 1]).astype(np.float32)

        # Fix 1 (cont.): Lateral homing when near checkpoint Y
        # S7 checkpoints zigzag in X, so pure Y-ratchet is insufficient.
        cp_idx = np.minimum(self._current_cp, self._N_CP - 1)
        cp_pos = self._CHECKPOINT_POSITIONS[cp_idx]                     # (n, 3)
        near_cp_y = np.abs(pos[:, 1] - cp_pos[:, 1]) < 1.5
        xz_dist = np.sqrt((pos[:, 0] - cp_pos[:, 0])**2
                          + (pos[:, 2] - cp_pos[:, 2])**2)
        xz_improve = self._prev_xz_dist - xz_dist
        reward += np.where(active & near_cp_y,
                           np.clip(xz_improve * 5.0, -5.0, 5.0), 0.0).astype(np.float32)
        self._prev_xz_dist = xz_dist.astype(np.float32)

        # Checkpoint reaching
        for cp_i in range(self._N_CP):
            cp_pos_i = self._CHECKPOINT_POSITIONS[cp_i]
            not_reached = ~self._cp_flags[:, cp_i]
            at_cp = not_reached & (np.linalg.norm(pos - cp_pos_i, axis=1) < self._CP_RADIUS)
            at_cp &= (self._current_cp == cp_i)
            self._cp_flags[:, cp_i] |= at_cp
            self._checkpoints_reached += at_cp.astype(np.int32)
            self._current_cp = np.where(at_cp, self._current_cp + 1, self._current_cp)
            reward += at_cp.astype(np.float32) * 30.0
            all_done = at_cp & (self._checkpoints_reached >= self._N_CP)
            reward += all_done.astype(np.float32) * 100.0
            # Reset XZ distance tracking for envs that just reached a checkpoint
            if np.any(at_cp):
                new_cp_idx = np.minimum(self._current_cp, self._N_CP - 1)
                new_cp_pos = self._CHECKPOINT_POSITIONS[new_cp_idx]
                new_xz = np.sqrt((pos[:, 0] - new_cp_pos[:, 0])**2
                                 + (pos[:, 2] - new_cp_pos[:, 2])**2)
                self._prev_xz_dist = np.where(at_cp, new_xz,
                                               self._prev_xz_dist).astype(np.float32)

        # Update _prev_pos AFTER consuming it
        self._prev_pos = pos.astype(np.float32).copy()

        # Fix 2: Softer collision model — penalty only, non-terminating
        surf_dists = self._obs_surface_dists_all(pos)
        min_dist   = np.nanmin(np.where(surf_dists == np.inf, np.nan, surf_dists), axis=1)
        min_dist   = np.where(np.isnan(min_dist), self._DIR_MAX_RANGE, min_dist)
        reward    -= (min_dist < self._NEAR_THRESHOLD).astype(np.float32) * 1.0
        collision  = min_dist < 0.0
        reward    -= collision.astype(np.float32) * 15.0   # was -50
        self._collision |= collision                        # track but don't terminate

        # Time penalty only (alive = 0.0)
        reward += -0.02

        return np.clip(reward, -200.0, 600.0).astype(np.float32)

    def _compute_terminated_all(self, pos, rpy, vel, ang_vel):
        # Fix 2: collision no longer terminates — only all checkpoints reached
        return self._checkpoints_reached >= self._N_CP

    def _compute_oob_all(self, pos, rpy):
        oob = (
            (np.abs(pos[:, 0]) > 6.0)
            | (pos[:, 1] < -1.0)
            | (pos[:, 1] > 14.0)
            | (pos[:, 2] < 0.05)
            | (pos[:, 2] > 5.0)
            | (np.abs(rpy[:, 0]) > 1.2)
            | (np.abs(rpy[:, 1]) > 1.2)
        )
        return oob

    # ------------------------------------------------------------------
    # Fix 3: Random start-checkpoint curriculum
    # ------------------------------------------------------------------

    def _sample_start_cp(self, n):
        """Curriculum: with prob _RANDOM_START_CP_PROB, start at a random checkpoint."""
        rand_mask = self._rng.random(n) < self._RANDOM_START_CP_PROB
        sc = np.zeros(n, dtype=np.int32)
        if rand_mask.any():
            sc[rand_mask] = self._rng.integers(0, self._N_CP, size=int(rand_mask.sum()))
        return sc

    def _apply_start_cp(self, indices, start_cp):
        """Write curriculum state for the given env indices."""
        self._current_cp[indices] = start_cp
        self._checkpoints_reached[indices] = start_cp
        # Mark checkpoints 0..start_cp-1 as already reached
        flags = np.arange(self._N_CP)[None, :] < start_cp[:, None]
        self._cp_flags[indices] = flags
        # Spawn position: near previous checkpoint or origin
        spawn_y = np.where(
            start_cp > 0,
            self._CHECKPOINT_POSITIONS[np.maximum(start_cp - 1, 0), 1] + 0.3,
            0.0,
        ).astype(np.float32)
        spawn_x = np.where(
            start_cp > 0,
            self._CHECKPOINT_POSITIONS[np.maximum(start_cp - 1, 0), 0],
            0.0,
        ).astype(np.float32)
        spawn_z = np.where(
            start_cp > 0,
            self._CHECKPOINT_POSITIONS[np.maximum(start_cp - 1, 0), 2],
            np.float32(0.5),
        ).astype(np.float32)
        self._max_y_reached[indices] = spawn_y
        spawn_pos = np.stack([spawn_x, spawn_y, spawn_z], axis=1)
        self._prev_pos[indices] = spawn_pos
        # Initialize XZ distance tracking from spawn position to target checkpoint
        target_cp_idx = np.minimum(start_cp, self._N_CP - 1)
        target_cp_pos = self._CHECKPOINT_POSITIONS[target_cp_idx]
        xz_dist = np.sqrt((spawn_x - target_cp_pos[:, 0])**2
                          + (spawn_z - target_cp_pos[:, 2])**2)
        self._prev_xz_dist[indices] = xz_dist.astype(np.float32)

    def _on_reset_all(self):
        indices = np.arange(self.n_envs)
        self._collision[:]      = False
        start_cp = self._sample_start_cp(self.n_envs)
        self._apply_start_cp(indices, start_cp)

    def _on_reset_indices(self, indices):
        self._collision[indices] = False
        start_cp = self._sample_start_cp(len(indices))
        self._apply_start_cp(indices, start_cp)
