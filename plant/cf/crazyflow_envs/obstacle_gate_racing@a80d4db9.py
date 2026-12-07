"""
Obstacle Gate Racing Environment (CrazyFlow) — Scenario S6
============================================================
The drone must pass through 4 sequential gates while avoiding 15 static
cylindrical obstacles scattered in the flight path.

Observation (48D):
  KIN(12):          pos(3) + rpy(3) + vel(3) + ang_vel(3)
  gate_sensor(22):
    current_gate(13): rel_pos(3) + dist(1) + dir(3) + vel_align(1) + pass_zone(3) + size(2)
    next_gate(7):     rel_pos(3) + dist(1) + dir(3)
    progress(2):      [progress_norm(1) + time_norm(1)]
  obstacle_sensor(14):
    top-3 obstacles: [rel_pos(3) + dist(1)] x 3 = 12D
    summary(2):      [min_dist(1) + near_flag(1)]

Total: 12 + 22 + 14 = 48D

Reward:
  - Distance improvement to current gate     (scale 5)
  - Velocity alignment toward gate           (scale 2)
  - Gate pass reward                         (+50)
  - Sequential bonus                         (+30)
  - Completion bonus                         (+200)
  - Collision penalty                        (-50)
  - Near-obstacle penalty                    (-1 per step within 0.4 m of surface)
  - Time penalty                             (-0.02 per step)
"""

import numpy as np
from gymnasium import spaces

from .base_env import CrazyFlowBaseEnv


class ObstacleGateRacingEnv(CrazyFlowBaseEnv):
    """Pass 4 gates in sequence while avoiding 15 static cylindrical obstacles."""

    EPISODE_LEN_SEC = 30.0

    # Gates (same positions as S4)
    GATE_POSITIONS = [
        np.array([1.2, 1.0, 0.5]),
        np.array([-1.5, 3.2, 0.5]),
        np.array([1.8, 5.8, 0.5]),
        np.array([-2.0, 8.5, 0.5]),
    ]
    GATE_PASS_RADIUS = 0.6
    GATE_WIDTH = 1.2
    GATE_DEPTH = 0.5

    # Obstacles
    N_OBS = 15
    OBS_RADIUS_MIN = 0.2
    OBS_RADIUS_MAX = 0.4
    OBS_XY_RANGE = (-4.0, 4.0)

    # Sensor: top-3 obstacles in obs
    N_OBS_IN_SENSOR = 3

    # Normalization
    DIST_SCALE = 12.0
    VEL_SCALE = 3.0
    TIME_SCALE_MAX = 30.0

    # Reward coefficients
    DIST_REWARD_SCALE = 5.0
    VEL_ALIGN_SCALE = 2.0
    GATE_PASS_REWARD = 50.0
    SEQUENTIAL_BONUS = 30.0
    COMPLETION_BONUS = 200.0
    COLLISION_PENALTY = -50.0
    NEAR_OBS_PENALTY = -1.0
    NEAR_THRESHOLD = 0.4    # m from obstacle surface
    TIME_PENALTY = -0.02
    ALIVE_REWARD = 0.05

    # Boundaries
    XY_BOUND = 6.0
    Y_MAX = 12.0
    Z_MIN = 0.05
    Z_MAX = 3.0
    MAX_TILT = 1.2

    def __init__(self, **kwargs):
        kwargs.setdefault("episode_len_sec", self.EPISODE_LEN_SEC)
        super().__init__(**kwargs)
        self.gate_positions = [p.copy() for p in self.GATE_POSITIONS]
        self.current_gate = 0
        self.gates_passed = 0
        self.gates_passed_flags = [False] * len(self.gate_positions)
        self.prev_gate_dist = 10.0
        self._obs_positions = np.zeros((self.N_OBS, 3), dtype=np.float64)
        self._obs_radii = np.full(self.N_OBS, 0.3, dtype=np.float64)
        self._collision_occurred = False

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        # 12 + 22 + 14 = 48
        return spaces.Box(low=-np.inf, high=np.inf, shape=(48,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Obstacle helpers
    # ------------------------------------------------------------------

    def _randomize_obstacles(self):
        """Scatter obstacles avoiding start, goal, and gate positions."""
        # self.np_random, not a fresh generator: CrazyFlowBaseEnv.reset does forward its
        # seed to gymnasium, and a bare reset() leaves that stream advancing rather than
        # re-seeding it, so the whole episode sequence replays from the one seed the
        # harness passes at build time. default_rng(seed=None) drew fresh OS entropy on
        # every reset, which is why two runs of the same eval disagreed on this scenario.
        rng = self.np_random
        forbidden = [self._initial_pos] + self.gate_positions
        positions = []
        radii = []
        attempts = 0
        while len(positions) < self.N_OBS and attempts < 1000:
            attempts += 1
            x = rng.uniform(*self.OBS_XY_RANGE)
            y = rng.uniform(-1.0, 10.0)
            r = rng.uniform(self.OBS_RADIUS_MIN, self.OBS_RADIUS_MAX)
            center = np.array([x, y, 0.5])
            too_close = any(np.linalg.norm(center[:2] - f[:2]) < 1.0 for f in forbidden)
            if too_close:
                continue
            positions.append(center)
            radii.append(r)
        while len(positions) < self.N_OBS:
            positions.append(np.array([100.0, 100.0, 0.5]))
            radii.append(0.2)
        self._obs_positions = np.array(positions, dtype=np.float64)
        self._obs_radii = np.array(radii, dtype=np.float64)

    def _obs_surface_dist(self, pos: np.ndarray) -> np.ndarray:
        """XY surface distance to each obstacle (positive = outside, negative = inside)."""
        dxy = np.linalg.norm(self._obs_positions[:, :2] - pos[:2], axis=1)
        return dxy - self._obs_radii

    def _min_obstacle_dist(self, pos: np.ndarray) -> float:
        return float(np.min(self._obs_surface_dist(pos)))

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

        n_gates = len(self.gate_positions)
        time_norm = np.clip(self.step_count / (self._max_episode_steps + 1e-6), 0.0, 1.0)

        # --- KIN (12) ---
        kin = np.concatenate([pos, rpy, vel, ang_vel])

        # --- current gate (13) ---
        if self.current_gate < n_gates:
            cur_gate = self.gate_positions[self.current_gate]
        else:
            cur_gate = self.gate_positions[-1]

        cur_rel = cur_gate - pos
        cur_dist = np.linalg.norm(cur_rel)
        cur_dir = cur_rel / (cur_dist + 1e-6)
        vel_mag = np.linalg.norm(vel)
        vel_align = float(np.dot(cur_dir, vel / (vel_mag + 1e-6))) if vel_mag > 1e-6 else 0.0
        pass_zone = np.array([0.0, 0.0, 0.0])  # relative offset within gate (zero-centred)
        gate_size = np.array([self.GATE_WIDTH / 2.0, self.GATE_DEPTH / 2.0])  # normalized half-sizes
        cur_dist_norm = np.clip(cur_dist / self.DIST_SCALE, 0.0, 1.0)
        current_gate_feat = np.concatenate([
            cur_rel / (self.DIST_SCALE + 1e-6),   # rel_pos(3) normalized
            [cur_dist_norm],                         # dist(1)
            cur_dir,                                 # dir(3)
            [vel_align],                             # vel_align(1)
            pass_zone,                               # pass_zone(3)
            gate_size,                               # size(2)
        ])  # 13D

        # --- next gate (7) ---
        next_idx = min(self.current_gate + 1, n_gates - 1)
        nxt_gate = self.gate_positions[next_idx]
        nxt_rel = nxt_gate - pos
        nxt_dist = np.linalg.norm(nxt_rel)
        nxt_dir = nxt_rel / (nxt_dist + 1e-6)
        nxt_dist_norm = np.clip(nxt_dist / self.DIST_SCALE, 0.0, 1.0)
        next_gate_feat = np.concatenate([
            nxt_rel / (self.DIST_SCALE + 1e-6),   # rel_pos(3)
            [nxt_dist_norm],                         # dist(1)
            nxt_dir,                                 # dir(3)
        ])  # 7D

        # --- progress (2) ---
        progress_norm = self.gates_passed / n_gates
        gate_progress = np.array([progress_norm, time_norm])  # 2D

        # gate_sensor total: 13 + 7 + 2 = 22D
        gate_sensor = np.concatenate([current_gate_feat, next_gate_feat, gate_progress])

        # --- obstacle_sensor (14): top-3 + summary ---
        surf_dists = self._obs_surface_dist(pos)
        sort_idx = np.argsort(surf_dists)[:self.N_OBS_IN_SENSOR]
        obs_feats = []
        for i in sort_idx:
            rel = self._obs_positions[i] - pos
            dist3d = np.linalg.norm(rel)
            rel_norm = rel / (dist3d + 1e-6)
            d_norm = np.clip(dist3d / self.DIST_SCALE, 0.0, 1.0)
            obs_feats.extend([rel_norm[0], rel_norm[1], rel_norm[2], d_norm])
        while len(obs_feats) < self.N_OBS_IN_SENSOR * 4:
            obs_feats.extend([0.0, 0.0, 0.0, 1.0])
        min_dist = max(self._min_obstacle_dist(pos), 0.0)
        near_flag = float(min_dist < self.NEAR_THRESHOLD)
        min_dist_norm = np.clip(min_dist / 2.0, 0.0, 1.0)
        obstacle_sensor = np.concatenate([
            obs_feats[:self.N_OBS_IN_SENSOR * 4],  # 12D
            [min_dist_norm, near_flag],             # 2D
        ])  # 14D

        obs = np.concatenate([kin, gate_sensor, obstacle_sensor])
        assert obs.shape == (48,), f"Expected 48D obs, got {obs.shape[0]}D"
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    # ------------------------------------------------------------------
    # Gate passing
    # ------------------------------------------------------------------

    # Gate window (metres): the same 1.2 x 1.2 m opening as S4 and as gym-pybullet/Flightmare;
    # thickness follows GATE_DEPTH (0.5 m).
    GATE_WIDTH_HALF = 0.6
    GATE_HEIGHT_HALF = 0.6
    GATE_THICKNESS_HALF = 0.25

    def _check_gate_passing(self, pos: np.ndarray):
        """Return gate index if just passed, else None.

        Was a 0.6 m sphere on any unpassed gate until 2026-09-03 -- see GateRacingEnv for why
        that made the gate bankable without passage. Directional Y-plane crossing inside the
        opening, as in the vectorised env, gym-pybullet-PPO and Flightmare. Called once per
        step from _compute_reward(); keeps its own previous position.
        """
        prev = getattr(self, "_prev_pos", None)
        passed = None
        if prev is not None:
            half_t = self.GATE_THICKNESS_HALF
            for i, gate_pos in enumerate(self.gate_positions):
                if self.gates_passed_flags[i]:
                    continue
                prev_y, curr_y = float(prev[1]), float(pos[1])
                plane_crossed = (prev_y < gate_pos[1] - half_t) and (curr_y >= gate_pos[1] + half_t)
                slow_cross = (prev_y < gate_pos[1]) and (curr_y >= gate_pos[1])
                x_in = abs(pos[0] - gate_pos[0]) < self.GATE_WIDTH_HALF
                z_in = abs(pos[2] - gate_pos[2]) < self.GATE_HEIGHT_HALF
                if (plane_crossed or slow_cross) and x_in and z_in:
                    self.gates_passed_flags[i] = True
                    passed = i
                    break
        self._prev_pos = np.asarray(pos, dtype=np.float64).copy()
        return passed

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        pos = self._get_pos()
        vel = self._get_vel()
        rpy = self._get_rpy()

        n_gates = len(self.gate_positions)
        reward = 0.0

        # 1. Distance to current gate
        if self.current_gate < n_gates:
            target = self.gate_positions[self.current_gate]
            dist = float(np.clip(np.linalg.norm(pos - target), 0.1, 20.0))
            dist_improve = float(np.clip(self.prev_gate_dist - dist, -3.0, 3.0))
            reward += dist_improve * self.DIST_REWARD_SCALE
            self.prev_gate_dist = dist

            # 2. Velocity alignment
            vel_mag = float(np.linalg.norm(vel))
            if vel_mag > 0.1 and dist > 0.1:
                direction = (target - pos) / dist
                align = float(np.clip(np.dot(direction, vel / vel_mag), -1.0, 1.0))
                reward += align * self.VEL_ALIGN_SCALE

        # 3. Gate passing
        gate_idx = self._check_gate_passing(pos)
        if gate_idx is not None:
            reward += self.GATE_PASS_REWARD
            if gate_idx == self.current_gate:
                reward += self.SEQUENTIAL_BONUS
                self.current_gate += 1
                self.gates_passed += 1
                if self.current_gate < n_gates:
                    self.prev_gate_dist = float(np.linalg.norm(pos - self.gate_positions[self.current_gate]))
                if gate_idx == n_gates - 1:
                    reward += self.COMPLETION_BONUS

        # 4. Obstacle penalties
        min_dist = self._min_obstacle_dist(pos)
        if min_dist < self.NEAR_THRESHOLD:
            reward += self.NEAR_OBS_PENALTY
        if self._is_collision(pos):
            reward += self.COLLISION_PENALTY
            self._collision_occurred = True

        # 5. Time + alive
        reward += self.TIME_PENALTY
        reward += self.ALIVE_REWARD

        return float(np.clip(reward, -200.0, 600.0))

    # ------------------------------------------------------------------
    # Termination / Truncation
    # ------------------------------------------------------------------

    def _compute_terminated(self) -> bool:
        if self._collision_occurred:
            return True
        if self.gates_passed >= len(self.gate_positions):
            return True
        return False

    def _compute_truncated(self) -> bool:
        pos = self._get_pos()
        rpy = self._get_rpy()
        if abs(pos[0]) > self.XY_BOUND:
            return True
        if pos[1] < -2.0 or pos[1] > self.Y_MAX:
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
        n_gates = len(self.gate_positions)
        gate_dist = 0.0
        if self.current_gate < n_gates:
            gate_dist = float(np.linalg.norm(pos - self.gate_positions[self.current_gate]))
        return {
            "gates_passed": self.gates_passed,
            "current_gate": self.current_gate,
            "gate_dist": gate_dist,
            "min_obs_dist": float(self._min_obstacle_dist(pos)),
            "collision": self._collision_occurred,
            "completed": self.gates_passed >= n_gates,
        }

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _on_reset(self):
        self.gate_positions = [p.copy() for p in self.GATE_POSITIONS]
        self.current_gate = 0
        self.gates_passed = 0
        self.gates_passed_flags = [False] * len(self.gate_positions)
        self._prev_pos = None            # no crossing can be asserted on the first step
        self.prev_gate_dist = float(np.linalg.norm(self._initial_pos - self.gate_positions[0]))
        self._randomize_obstacles()
        self._collision_occurred = False


# ---------------------------------------------------------------------------
# Vectorized VecEnv
# ---------------------------------------------------------------------------

from .vec_env import CrazyFlowVecEnv  # noqa: E402


class ObstacleGateRacingVecEnv(CrazyFlowVecEnv):
    """Vectorized ObstacleGateRacingEnv — per-env random obstacles + gate progress."""

    EPISODE_LEN_SEC = 30.0

    _GATE_POSITIONS = np.array([
        [1.2, 1.0, 0.5],
        [-1.5, 3.2, 0.5],
        [1.8, 5.8, 0.5],
        [-2.0, 8.5, 0.5],
    ], dtype=np.float32)
    _N_GATES = 4
    _GATE_PASS_RADIUS = 0.6
    _N_OBS = 15
    _OBS_RADIUS_MIN = 0.2
    _OBS_RADIUS_MAX = 0.4
    _N_OBS_IN_SENSOR = 3
    _NEAR_THRESHOLD  = 0.4
    _DIST_SCALE = 12.0
    _INIT_POS = np.array([0.0, 0.0, 0.5], dtype=np.float32)

    _PROGRESS_WEIGHT = 20.0
    _RANDOM_START_GATE_PROB = 0.5
    _GATE_THICKNESS = 0.5

    def __init__(self, n_envs: int = 64):
        self._rng = np.random.default_rng(seed=2)
        # Per-env gate state
        self._current_gate   = np.zeros(n_envs, dtype=np.int32)
        self._gates_passed   = np.zeros(n_envs, dtype=np.int32)
        self._episode_start_gate = np.zeros(n_envs, dtype=np.int32)
        self._gate_flags     = np.zeros((n_envs, self._N_GATES), dtype=bool)
        self._prev_gate_dist = np.full(
            n_envs,
            np.linalg.norm(self._INIT_POS - self._GATE_POSITIONS[0]),
            dtype=np.float32,
        )
        # Progress ratchet: monotone max-y per episode (redesigned 2026-04-15)
        self._max_y_reached = np.zeros(n_envs, dtype=np.float32)
        # Plane-crossing detection: previous-step position
        self._prev_pos = np.tile(self._INIT_POS, (n_envs, 1)).astype(np.float32)
        # Per-env obstacles
        self._obs_positions  = np.zeros((n_envs, self._N_OBS, 3), dtype=np.float32)
        self._obs_radii      = np.full((n_envs, self._N_OBS), 0.3, dtype=np.float32)
        self._collision      = np.zeros(n_envs, dtype=bool)
        super().__init__(ObstacleGateRacingEnv, n_envs)

    def _randomize_obstacles_for_indices(self, indices):
        forbidden_positions = [self._INIT_POS] + [self._GATE_POSITIONS[i] for i in range(self._N_GATES)]
        for idx in indices:
            positions = []
            radii = []
            attempts = 0
            while len(positions) < self._N_OBS and attempts < 1000:
                attempts += 1
                x = self._rng.uniform(-4.0, 4.0)
                y = self._rng.uniform(-1.0, 10.0)
                r = self._rng.uniform(self._OBS_RADIUS_MIN, self._OBS_RADIUS_MAX)
                center = np.array([x, y, 0.5], dtype=np.float32)
                too_close = any(np.linalg.norm(center[:2] - f[:2]) < 1.0 for f in forbidden_positions)
                if too_close:
                    continue
                positions.append(center)
                radii.append(r)
            while len(positions) < self._N_OBS:
                positions.append(np.array([100.0, 100.0, 0.5], dtype=np.float32))
                radii.append(0.2)
            self._obs_positions[idx] = np.array(positions, dtype=np.float32)
            self._obs_radii[idx]     = np.array(radii, dtype=np.float32)

    def _obs_surface_dists_all(self, pos: np.ndarray) -> np.ndarray:
        """XY surface distances (n, N_OBS)."""
        dxy = np.linalg.norm(
            self._obs_positions[:, :, :2] - pos[:, None, :2], axis=2
        )
        return dxy - self._obs_radii

    def _observation_space(self):
        # 12 + 22 + 14 = 48
        return spaces.Box(low=-np.inf, high=np.inf, shape=(48,), dtype=np.float32)

    def _compute_obs_all(self, pos, rpy, vel, ang_vel):
        n = self.n_envs
        DS = self._DIST_SCALE
        time_norm = np.clip(self._step_counts / (self._max_episode_steps + 1e-6), 0.0, 1.0)

        # KIN (12)
        kin = np.concatenate([pos, rpy, vel, ang_vel], axis=1)

        # Current gate (13)
        cur_idx    = np.minimum(self._current_gate, self._N_GATES - 1)
        cur_target = self._GATE_POSITIONS[cur_idx]                  # (n, 3)
        cur_rel    = cur_target - pos
        cur_dist   = np.linalg.norm(cur_rel, axis=1)
        cur_dir    = cur_rel / (cur_dist[:, None] + 1e-6)
        vel_mag    = np.linalg.norm(vel, axis=1)
        vel_align  = np.sum(cur_dir * vel / (vel_mag[:, None] + 1e-6), axis=1)
        cur_dist_n = np.clip(cur_dist / DS, 0.0, 1.0)
        GATE_WIDTH_HALF = 0.6
        GATE_DEPTH_HALF = 0.25
        pass_zone  = np.zeros((n, 3), dtype=np.float32)
        gate_size  = np.full((n, 2), [GATE_WIDTH_HALF, GATE_DEPTH_HALF], dtype=np.float32)
        current_gate_feat = np.concatenate([
            cur_rel / (DS + 1e-6),
            cur_dist_n[:, None],
            cur_dir,
            vel_align[:, None],
            pass_zone,
            gate_size,
        ], axis=1)  # (n, 13)

        # Next gate (7)
        next_idx    = np.minimum(self._current_gate + 1, self._N_GATES - 1)
        nxt_target  = self._GATE_POSITIONS[next_idx]
        nxt_rel     = nxt_target - pos
        nxt_dist    = np.linalg.norm(nxt_rel, axis=1)
        nxt_dir     = nxt_rel / (nxt_dist[:, None] + 1e-6)
        nxt_dist_n  = np.clip(nxt_dist / DS, 0.0, 1.0)
        next_gate_feat = np.concatenate([
            nxt_rel / (DS + 1e-6),
            nxt_dist_n[:, None],
            nxt_dir,
        ], axis=1)  # (n, 7)

        # Progress (2) — progress_norm zeroed (2026-04-15): it equals
        # current_gate/N_GATES and acts as a target-gate-index leak, enabling
        # the hover-at-first-gate local optimum. Obs dim preserved.
        progress_norm = np.zeros(n, dtype=np.float32)
        gate_progress = np.stack([progress_norm, time_norm.astype(np.float32)], axis=1)

        gate_sensor = np.concatenate([current_gate_feat, next_gate_feat, gate_progress], axis=1)

        # Obstacle sensor (14): top-3 + summary
        surf_dists = self._obs_surface_dists_all(pos)   # (n, N_OBS)
        sort_idx   = np.argsort(surf_dists, axis=1)[:, :self._N_OBS_IN_SENSOR]

        obs_feats = np.zeros((n, self._N_OBS_IN_SENSOR * 4), dtype=np.float32)
        for k in range(self._N_OBS_IN_SENSOR):
            env_idx  = np.arange(n)
            obs_i    = sort_idx[:, k]
            rel_3d   = self._obs_positions[env_idx, obs_i] - pos
            dist3d   = np.linalg.norm(rel_3d, axis=1, keepdims=True)
            rel_n    = rel_3d / (dist3d + 1e-6)
            dist_n   = np.clip(dist3d / DS, 0.0, 1.0)
            obs_feats[:, k*4:(k+1)*4] = np.concatenate([rel_n, dist_n], axis=1)

        min_dist_raw = np.min(surf_dists, axis=1)  # (n,)
        min_dist_pos = np.maximum(min_dist_raw, 0.0)
        min_dist_n   = np.clip(min_dist_pos / 2.0, 0.0, 1.0)
        near_flag    = (min_dist_raw < self._NEAR_THRESHOLD).astype(np.float32)
        obs_summary  = np.stack([min_dist_n, near_flag], axis=1)

        obstacle_sensor = np.concatenate([obs_feats, obs_summary], axis=1)

        obs = np.concatenate([kin, gate_sensor, obstacle_sensor], axis=1)
        return obs.astype(np.float32)

    def _compute_reward_all(self, pos, rpy, vel, ang_vel):
        n = self.n_envs
        reward = np.zeros(n, dtype=np.float32)

        active = self._current_gate < self._N_GATES

        # 1. Monotone forward-progress ratchet (replaces dist_improve + vel_align
        #    shaping that produced a hover-at-first-gate local optimum, 2026-04-15)
        delta_y = np.maximum(pos[:, 1] - self._max_y_reached, 0.0)
        reward += np.where(active, self._PROGRESS_WEIGHT * delta_y, 0.0).astype(np.float32)
        self._max_y_reached = np.maximum(self._max_y_reached, pos[:, 1]).astype(np.float32)

        # 2. Gate passing via Y-plane crossing with X/Z-in-opening check.
        half_t = self._GATE_THICKNESS / 2.0
        GATE_WIDTH_HALF = 0.6
        GATE_HEIGHT_HALF = 0.6
        for gate_i in range(self._N_GATES):
            gate_pos   = self._GATE_POSITIONS[gate_i]
            not_passed = ~self._gate_flags[:, gate_i]
            prev_y     = self._prev_pos[:, 1]
            curr_y     = pos[:, 1]
            plane_crossed = (prev_y < gate_pos[1] - half_t) & (curr_y >= gate_pos[1] + half_t)
            slow_cross    = (prev_y < gate_pos[1]) & (curr_y >= gate_pos[1])
            y_crossed     = plane_crossed | slow_cross
            x_in = np.abs(pos[:, 0] - gate_pos[0]) < GATE_WIDTH_HALF
            z_in = np.abs(pos[:, 2] - gate_pos[2]) < GATE_HEIGHT_HALF
            just_passed = not_passed & y_crossed & x_in & z_in
            self._gate_flags[:, gate_i] |= just_passed
            reward += just_passed.astype(np.float32) * 50.0
            is_seq = just_passed & (self._current_gate == gate_i)
            reward += is_seq.astype(np.float32) * 30.0
            self._current_gate = np.where(is_seq, self._current_gate + 1, self._current_gate)
            self._gates_passed = np.where(is_seq, self._gates_passed + 1, self._gates_passed)
            is_last = just_passed & (gate_i == self._N_GATES - 1)
            reward += is_last.astype(np.float32) * 200.0

        # Update _prev_pos AFTER consuming it in the gate check.
        self._prev_pos = pos.astype(np.float32).copy()

        # 3. Obstacle penalties
        surf_dists = self._obs_surface_dists_all(pos)
        min_dist   = np.min(surf_dists, axis=1)
        reward    -= (min_dist < self._NEAR_THRESHOLD).astype(np.float32) * 1.0
        collision  = min_dist < 0.0
        reward    -= collision.astype(np.float32) * 50.0
        self._collision |= collision

        # 4. Time + alive
        reward += 0.05 - 0.02

        return np.clip(reward, -200.0, 600.0).astype(np.float32)

    def _compute_terminated_all(self, pos, rpy, vel, ang_vel):
        return self._collision | (self._gates_passed >= self._N_GATES)

    def _compute_oob_all(self, pos, rpy):
        oob = (
            (np.abs(pos[:, 0]) > 6.0)
            | (pos[:, 1] < -2.0)
            | (pos[:, 1] > 12.0)
            | (pos[:, 2] < 0.05)
            | (pos[:, 2] > 3.0)
            | (np.abs(rpy[:, 0]) > 1.2)
            | (np.abs(rpy[:, 1]) > 1.2)
        )
        return oob

    def _sample_start_gate(self, n: int) -> np.ndarray:
        """Curriculum: with prob RANDOM_START_GATE_PROB, start at a random gate.

        When start_gate > 0, earlier gates are marked already-passed and the
        drone spawns just behind the previous gate.
        """
        rand_mask = self._rng.random(n) < self._RANDOM_START_GATE_PROB
        sg = np.zeros(n, dtype=np.int32)
        if rand_mask.any():
            sg[rand_mask] = self._rng.integers(0, self._N_GATES, size=int(rand_mask.sum()))
        return sg

    def _apply_start_gate(self, indices, start_gate):
        """Write curriculum state for the given env indices."""
        self._current_gate[indices] = start_gate
        self._gates_passed[indices] = start_gate
        self._episode_start_gate[indices] = start_gate
        # Mark gates before start_gate as already passed.
        flags = np.arange(self._N_GATES)[None, :] < start_gate[:, None]
        self._gate_flags[indices] = flags
        # Spawn y: 0 for gate-0 start, else just behind the previous gate.
        spawn_y = np.where(
            start_gate > 0,
            self._GATE_POSITIONS[np.maximum(start_gate - 1, 0), 1] + 0.3,
            0.0,
        ).astype(np.float32)
        # Init progress-ratchet + plane-crossing state from spawn.
        self._max_y_reached[indices] = spawn_y
        spawn_pos = np.stack([
            np.zeros_like(spawn_y),
            spawn_y,
            np.full_like(spawn_y, 0.5, dtype=np.float32),
        ], axis=1)
        self._prev_pos[indices] = spawn_pos

    def _on_reset_all(self):
        indices = np.arange(self.n_envs)
        self._randomize_obstacles_for_indices(indices)
        self._collision[:]      = False
        self._prev_gate_dist[:] = np.linalg.norm(self._INIT_POS - self._GATE_POSITIONS[0])
        start_gate = self._sample_start_gate(self.n_envs)
        self._apply_start_gate(indices, start_gate)

    def _on_reset_indices(self, indices):
        self._randomize_obstacles_for_indices(indices)
        self._collision[indices]      = False
        self._prev_gate_dist[indices] = np.linalg.norm(self._INIT_POS - self._GATE_POSITIONS[0])
        start_gate = self._sample_start_gate(len(indices))
        self._apply_start_gate(indices, start_gate)
