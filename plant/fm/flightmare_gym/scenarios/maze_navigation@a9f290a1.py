"""S7 — 3-D Maze Navigation scenario for Flightmare.

The drone must navigate through 5 sequential checkpoints in a 3-D
environment containing three types of obstacles:
    - 12 tall columns   (r=0.3 m, infinite height — always collide)
    - 8  low stumps     (r=0.4 m, only collide when z < 1.2 m)
    - 8  hanging bars   (r=0.2 m, only collide when z > 2.5 m)

Observation (50D):
    base_obs (12D):         pos[3], euler_zyx[3], vel[3], ang_vel[3]
    checkpoint_sensor (6D):
        rel_pos[3]   normalised (goal - pos) / 10
        dist(1)      / 10
        progress(1)  checkpoints_reached / NUM_CHECKPOINTS
        time_norm(1) remaining time / total
    obstacle_sensor (20D):  top-5 by dist, [rel(3)+dist(1)] × 5 = 20
    flight_state (12D):
        speed_norm(1)       ||vel|| / 3
        ang_mag_norm(1)     ||ang_vel|| / 5
        8_dir_clearances(8) min distance to any obstacle surface in 8
                            horizontal directions (45° increments), / 5
        near_obs(1)         1 if any obstacle surface < 0.6 m
        near_cp(1)          1 if checkpoint < 0.7 m

Reward:
    checkpoint   +30 each (upon entry into checkpoint_radius = 0.6 m)
    completion   +100 (all 5 reached)
    collision    −50 + terminated
    near_penalty applied per step when obstacle surface < 0.5 m
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from flightmare_gym.base_wrapper import FlightmareEnv


class MazeNavigationEnv(FlightmareEnv):
    """Navigate through 5 checkpoints in a 3-D obstacle maze."""

    # ------------------------------------------------------------------ #
    # Constants                                                            #
    # ------------------------------------------------------------------ #

    CHECKPOINTS = [
        np.array([ 2.0,  2.5, 1.5], dtype=np.float32),
        np.array([-1.5,  4.5, 2.0], dtype=np.float32),
        np.array([ 2.5,  6.5, 1.0], dtype=np.float32),
        np.array([-1.0,  8.5, 2.5], dtype=np.float32),
        np.array([ 1.5, 10.5, 1.5], dtype=np.float32),
    ]
    NUM_CHECKPOINTS = 5
    CHECKPOINT_RADIUS = 0.6

    # obstacle counts
    N_TALL    = 12   # r=0.30, infinite z collide
    N_STUMPS  = 8    # r=0.40, collide only z < 1.2
    N_HANGING = 8    # r=0.20, collide only z > 2.5
    NUM_OBSTACLES = N_TALL + N_STUMPS + N_HANGING  # 28

    STUMP_Z_THRESH   = 1.2
    HANGING_Z_THRESH = 2.5

    EPISODE_LEN_SEC = 35.0

    # arena
    XY_BOUND = 10.0
    Y_MIN = -3.0
    Y_MAX = 15.0
    Z_MIN = 0.05
    Z_MAX = 12.0

    # 4-fix reward redesign
    CHECKPOINT_REWARD = 30.0
    COMPLETION_BONUS = 100.0
    PROGRESS_WEIGHT = 15.0
    LATERAL_HOMING_WEIGHT = 5.0
    LATERAL_HOMING_Y_BAND = 1.5
    COLLISION_PENALTY = -15.0
    NEAR_PENALTY = -1.0
    NEAR_DIST = 0.5
    TIME_PENALTY = -0.02
    RANDOM_START_CP_PROB = 0.5

    # 8 horizontal directions at 45° increments
    _DIR_ANGLES = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    _DIR_VECS = np.stack(
        [np.cos(_DIR_ANGLES), np.sin(_DIR_ANGLES), np.zeros(8)], axis=1
    ).astype(np.float32)  # (8, 3)

    _BASE_OBS_DIM = 12
    _SCENARIO_OBS_DIM = 38    # 6+20+12
    _TOTAL_OBS_DIM = _BASE_OBS_DIM + _SCENARIO_OBS_DIM  # 50

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self._TOTAL_OBS_DIM,), dtype=np.float32,
        )

        self._step_count: int = 0
        self._current_checkpoint: int = 0
        self._checkpoints_reached: int = 0
        self._cp_reached_flags: list[bool] = [False] * self.NUM_CHECKPOINTS
        self._max_y_reached: float = 0.0
        self._prev_pos = np.zeros(3, dtype=np.float32)
        self._prev_xz_dist: float = 0.0
        self._episode_start_cp: int = 0

        # obstacle arrays: positions (28,3), radii (28,), types
        self._obs_positions = np.zeros((self.NUM_OBSTACLES, 3), dtype=np.float32)
        self._obs_radii = np.zeros(self.NUM_OBSTACLES, dtype=np.float32)
        # type: 0=tall, 1=stump, 2=hanging
        self._obs_types = np.zeros(self.NUM_OBSTACLES, dtype=np.int32)

    # ------------------------------------------------------------------ #
    # Obstacle helpers                                                     #
    # ------------------------------------------------------------------ #

    def _reset_obstacles(self, rng: np.random.Generator) -> None:
        positions: list[list[float]] = []
        radii: list[float] = []
        types: list[int] = []

        # tall columns — spread along entire path
        for i in range(self.N_TALL):
            y = rng.uniform(-1.0, 12.0)
            x = rng.uniform(-4.0, 4.0)
            positions.append([float(x), float(y), 2.0])
            radii.append(0.3)
            types.append(0)

        # low stumps — z effective only below 1.2 m, centred low
        for _ in range(self.N_STUMPS):
            y = rng.uniform(-1.0, 12.0)
            x = rng.uniform(-4.0, 4.0)
            positions.append([float(x), float(y), 0.6])
            radii.append(0.4)
            types.append(1)

        # hanging bars — z effective only above 2.5 m
        for _ in range(self.N_HANGING):
            y = rng.uniform(-1.0, 12.0)
            x = rng.uniform(-4.0, 4.0)
            positions.append([float(x), float(y), 3.5])
            radii.append(0.2)
            types.append(2)

        self._obs_positions = np.array(positions, dtype=np.float32)
        self._obs_radii = np.array(radii, dtype=np.float32)
        self._obs_types = np.array(types, dtype=np.int32)

    def _is_collision(self, pos: np.ndarray) -> bool:
        """Check type-aware 3D collision for the drone at pos."""
        rel_xy = self._obs_positions[:, :2] - pos[:2]
        xy_dist = np.linalg.norm(rel_xy, axis=1)
        in_radius = xy_dist < self._obs_radii

        tall_hit = in_radius & (self._obs_types == 0)
        stump_hit = in_radius & (self._obs_types == 1) & (pos[2] < self.STUMP_Z_THRESH)
        hanging_hit = in_radius & (self._obs_types == 2) & (pos[2] > self.HANGING_Z_THRESH)

        return bool(np.any(tall_hit) or np.any(stump_hit) or np.any(hanging_hit))

    def _min_surface_dist(self, pos: np.ndarray) -> float:
        """Minimum distance to any obstacle surface, type-aware."""
        rel_xy = self._obs_positions[:, :2] - pos[:2]
        xy_dist = np.linalg.norm(rel_xy, axis=1) - self._obs_radii

        # for stumps, only relevant if z < stump_thresh
        stump_mask = (self._obs_types == 1) & (pos[2] >= self.STUMP_Z_THRESH)
        hanging_mask = (self._obs_types == 2) & (pos[2] <= self.HANGING_Z_THRESH)
        irrelevant = stump_mask | hanging_mask
        xy_dist_filtered = np.where(irrelevant, 100.0, xy_dist)

        return float(np.min(xy_dist_filtered))

    def _directional_clearances(self, pos: np.ndarray) -> np.ndarray:
        """8-D directional clearances in horizontal plane, each /5."""
        # rel vectors from pos to each obstacle
        rel = self._obs_positions - pos  # (28, 3)
        clearances = np.full(8, 5.0, dtype=np.float32)  # default 5m

        for k, d in enumerate(self._DIR_VECS):
            # project rel onto direction vector
            proj = rel @ d  # (28,)
            # only consider obstacles in forward half
            front_mask = proj > 0
            if not np.any(front_mask):
                clearances[k] = 5.0
                continue
            # perpendicular distance to obstacle centre line
            perp = rel[front_mask] - proj[front_mask, None] * d  # (M,3)
            perp_dist = np.linalg.norm(perp, axis=1)             # (M,)
            # obstacle surface distance along the ray
            r = self._obs_radii[front_mask]
            # obstacles that intersect the ray: perp_dist < radius
            intersect = perp_dist < r
            if np.any(intersect):
                # distance to entry point = proj - sqrt(r^2 - perp^2)
                proj_f = proj[front_mask][intersect]
                r_f = r[intersect]
                perp_f = perp_dist[intersect]
                entry = proj_f - np.sqrt(np.maximum(r_f ** 2 - perp_f ** 2, 0.0))
                clearances[k] = float(np.min(np.maximum(entry, 0.0)))
            else:
                clearances[k] = 5.0

        return np.clip(clearances / 5.0, 0.0, 1.0)

    def _obstacle_sensor(self, pos: np.ndarray) -> np.ndarray:
        """20-D sensor: top-5 [rel(3)+dist(1)] normalised."""
        rel = self._obs_positions - pos
        dists = np.linalg.norm(rel, axis=1)
        top5_idx = np.argsort(dists)[:5]
        feats: list[float] = []
        for i in top5_idx:
            r = rel[i] / 10.0
            d = dists[i] / 10.0
            feats.extend([r[0], r[1], r[2], d])
        return np.array(feats, dtype=np.float32)  # 20D

    # ------------------------------------------------------------------ #
    # Obs extension                                                        #
    # ------------------------------------------------------------------ #

    def _extend_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        pos = raw_obs[0:3]
        vel = raw_obs[6:9]
        ang_vel = raw_obs[9:12]

        # checkpoint sensor (6D)
        if self._current_checkpoint < self.NUM_CHECKPOINTS:
            cp = self.CHECKPOINTS[self._current_checkpoint]
        else:
            cp = self.CHECKPOINTS[-1]
        cp_rel = (cp - pos) / 10.0
        cp_dist = float(np.linalg.norm(cp - pos)) / 10.0
        progress = 0.0  # zeroed: obs leak — reward signal
        time_norm = max(
            0.0, self.EPISODE_LEN_SEC - self._step_count * self.SIM_DT
        ) / self.EPISODE_LEN_SEC
        cp_sensor = np.array(
            [cp_rel[0], cp_rel[1], cp_rel[2], cp_dist, progress, time_norm],
            dtype=np.float32,
        )  # 6D

        # obstacle sensor (20D)
        obs_s = self._obstacle_sensor(pos)

        # flight state (12D)
        speed_norm = np.clip(float(np.linalg.norm(vel)) / 3.0, 0.0, 2.0)
        ang_mag = np.clip(float(np.linalg.norm(ang_vel)) / 5.0, 0.0, 2.0)
        clearances = self._directional_clearances(pos)  # 8D
        min_dist = self._min_surface_dist(pos)
        near_obs = 1.0 if min_dist < 0.6 else 0.0
        near_cp = 1.0 if float(np.linalg.norm(cp - pos)) < 0.7 else 0.0
        flight_state = np.array(
            [speed_norm, ang_mag] + list(clearances) + [near_obs, near_cp],
            dtype=np.float32,
        )  # 12D

        extra = np.concatenate([cp_sensor, obs_s, flight_state])  # 38D
        full = np.concatenate([raw_obs, extra])
        return np.nan_to_num(full, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Gymnasium API                                                        #
    # ------------------------------------------------------------------ #

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        raw_obs, info = super().reset(seed=seed, options=options)
        # v6 fm S5/S6 keep-out 2026-09-25: the collision latch is per-EPISODE, so it is cleared here. Without the clear it
        # would report a contact from a previous episode.
        self._collided = False

        rng = np.random.default_rng(seed)
        self._reset_obstacles(rng)

        self._step_count = 0
        self._cp_reached_flags = [False] * self.NUM_CHECKPOINTS

        # Fix 3: Random start-checkpoint curriculum
        if rng.random() < self.RANDOM_START_CP_PROB:
            start_cp = int(rng.integers(0, self.NUM_CHECKPOINTS))
        else:
            start_cp = 0

        self._current_checkpoint = start_cp
        self._checkpoints_reached = start_cp
        self._episode_start_cp = start_cp
        for i in range(start_cp):
            self._cp_reached_flags[i] = True

        # Spawn position state
        if start_cp > 0:
            prev_cp = self.CHECKPOINTS[start_cp - 1]
            spawn_pos = np.array([prev_cp[0], prev_cp[1] + 0.3, prev_cp[2]],
                                 dtype=np.float32)
        else:
            spawn_pos = raw_obs[0:3].copy()

        self._max_y_reached = float(spawn_pos[1])
        self._prev_pos = spawn_pos.copy()

        # Init XZ distance to target checkpoint
        target_cp = self.CHECKPOINTS[min(start_cp, self.NUM_CHECKPOINTS - 1)]
        self._prev_xz_dist = float(np.sqrt(
            (spawn_pos[0] - target_cp[0])**2 + (spawn_pos[2] - target_cp[2])**2))

        return self._extend_obs(raw_obs), info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw_obs, _base_rew, base_term, _, info = super().step(action)
        self._step_count += 1

        if np.any(np.isnan(raw_obs)):
            return (
                self._extend_obs(np.nan_to_num(raw_obs)),
                -5.0, True, False,
                {**info, "reason": "nan_state"},
            )

        pos = raw_obs[0:3]

        min_dist = self._min_surface_dist(pos)
        collision = self._is_collision(pos) or base_term
        # v6 fm S5/S6 keep-out 2026-09-25: LATCH the collision and publish it. ablation_eval.is_collision reads
        # info["collision"], which fm never set -- the penalty was live and the scorer blind. It reads
        # only the LAST step's info, and here a collision does NOT terminate, so an unlatched flag
        # would read False on every episode that touched a pillar and flew on.
        self._collided = bool(getattr(self, "_collided", False) or collision)
        info["collision"] = self._collided

        # ---- reward (4-fix) ----
        reward = 0.0
        active = self._current_checkpoint < self.NUM_CHECKPOINTS

        # Fix 1: Y-ratchet progress
        if active:
            delta_y = max(float(pos[1]) - self._max_y_reached, 0.0)
            reward += self.PROGRESS_WEIGHT * delta_y
        self._max_y_reached = max(self._max_y_reached, float(pos[1]))

        # Fix 1 (cont.): Lateral homing when near checkpoint Y
        cp_idx = min(self._current_checkpoint, self.NUM_CHECKPOINTS - 1)
        cp = self.CHECKPOINTS[cp_idx]
        if active and abs(pos[1] - cp[1]) < self.LATERAL_HOMING_Y_BAND:
            xz_dist = float(np.sqrt((pos[0] - cp[0])**2 + (pos[2] - cp[2])**2))
            xz_improve = self._prev_xz_dist - xz_dist
            reward += np.clip(xz_improve * self.LATERAL_HOMING_WEIGHT, -5.0, 5.0)
            self._prev_xz_dist = xz_dist

        # Checkpoint reaching
        if active:
            cp_dist = float(np.linalg.norm(cp - pos))
            if cp_dist < self.CHECKPOINT_RADIUS and not self._cp_reached_flags[self._current_checkpoint]:
                self._cp_reached_flags[self._current_checkpoint] = True
                reward += self.CHECKPOINT_REWARD
                self._checkpoints_reached += 1
                self._current_checkpoint += 1
                if self._checkpoints_reached == self.NUM_CHECKPOINTS:
                    reward += self.COMPLETION_BONUS
                else:
                    # Reset XZ tracking for next checkpoint
                    next_cp = self.CHECKPOINTS[min(self._current_checkpoint,
                                                    self.NUM_CHECKPOINTS - 1)]
                    self._prev_xz_dist = float(np.sqrt(
                        (pos[0] - next_cp[0])**2 + (pos[2] - next_cp[2])**2))

        self._prev_pos = pos.copy()

        # Fix 2: Soft collision — penalty only, non-terminating
        if min_dist < self.NEAR_DIST:
            reward += self.NEAR_PENALTY
        if collision:
            reward += self.COLLISION_PENALTY

        # Time penalty
        reward += self.TIME_PENALTY

        reward = float(np.clip(reward, -200.0, 600.0))

        # ---- termination (4-fix: collision no longer terminates) ----
        terminated = False
        truncated = False

        oob = (
            abs(pos[0]) > self.XY_BOUND
            or pos[1] < self.Y_MIN or pos[1] > self.Y_MAX
            or pos[2] < self.Z_MIN or pos[2] > self.Z_MAX
            or self.tilt_from_obs(raw_obs) > self.MAX_TILT
        )
        if oob:
            terminated = True
            info["reason"] = "oob"

        if self._checkpoints_reached >= self.NUM_CHECKPOINTS:
            terminated = True
            info["reason"] = "all_checkpoints"

        if self._step_count * self.SIM_DT >= self.EPISODE_LEN_SEC:
            truncated = True
            info["reason"] = info.get("reason", "timeout")

        obs = self._extend_obs(raw_obs)
        info.update(
            checkpoints_reached=self._checkpoints_reached,
            current_checkpoint=self._current_checkpoint,
            min_obs_dist=min_dist,
        )
        return obs, reward, terminated, truncated, info


class MazeNavigationV5Env(MazeNavigationEnv):
    """V5 harmonized S7 variant (pre-registered 2026-07-09): canonical FIXED obstacle
    field (== crazyflow_envs.maze_navigation._OBSTACLE_DEFS) instead of the native
    per-episode randomization, and start-CP curriculum OFF. Collision already
    non-terminating natively. z-mids keep fm's convention (tall 2.0/stump 0.6/hang 3.5);
    solidity semantics are the type masks (tall always, stump z<1.2, hanging z>2.5)."""

    RANDOM_START_CP_PROB = 0.0

    _CANON_XYRT = [
        # (x, y, r, type) -- type: 0 tall, 1 stump, 2 hanging
        (0.5, 1.5, 0.3, 0), (-0.8, 2.0, 0.3, 0), (1.8, 3.5, 0.3, 0), (-1.8, 3.0, 0.3, 0),
        (0.3, 5.0, 0.3, 0), (-0.5, 5.5, 0.3, 0), (2.0, 7.0, 0.3, 0), (-2.0, 7.5, 0.3, 0),
        (0.8, 9.0, 0.3, 0), (-0.8, 9.5, 0.3, 0), (1.5, 11.0, 0.3, 0), (-1.5, 11.5, 0.3, 0),
        (1.2, 2.0, 0.4, 1), (-1.2, 3.5, 0.4, 1), (2.2, 4.5, 0.4, 1), (-2.2, 5.0, 0.4, 1),
        (0.8, 6.5, 0.4, 1), (-0.8, 7.0, 0.4, 1), (1.8, 8.0, 0.4, 1), (-1.8, 8.5, 0.4, 1),
        (0.5, 3.0, 0.2, 2), (-0.5, 4.0, 0.2, 2), (1.5, 5.5, 0.2, 2), (-1.5, 6.0, 0.2, 2),
        (0.3, 7.5, 0.2, 2), (-0.3, 8.0, 0.2, 2), (1.0, 9.5, 0.2, 2), (-1.0, 10.0, 0.2, 2),
    ]
    _Z_MID = {0: 2.0, 1: 0.6, 2: 3.5}

    def _reset_obstacles(self, rng) -> None:
        pos, radii, types = [], [], []
        for x, y, r, t in self._CANON_XYRT:
            pos.append([float(x), float(y), self._Z_MID[t]])
            radii.append(r)
            types.append(t)
        self._obs_positions = np.array(pos, dtype=np.float32)
        self._obs_radii = np.array(radii, dtype=np.float32)
        self._obs_types = np.array(types, dtype=np.int32)
