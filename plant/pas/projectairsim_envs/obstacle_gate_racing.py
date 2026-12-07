"""
[ProjectAirSim] Generated from the deployed v6 crazyflow_envs/obstacle_gate_racing.py (md5 0606fdb5fa5f09cc7c5786b28a099d2f,
host_A ~/uav_v6/crazyflow_envs) with only the base class swapped to PasBaseEnv and the CrazyFlow
VecEnv section dropped. Scenario geometry, observation, termination and truncation are
CrazyFlow's; the reward actually trained on is the hub's HarmonizedReward.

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

from .base_env import PasBaseEnv


class ObstacleGateRacingEnv(PasBaseEnv):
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
