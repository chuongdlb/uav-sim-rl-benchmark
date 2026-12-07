"""S6 — Obstacle Gate Racing scenario for Flightmare.

The drone must pass 4 gates in sequence while avoiding 15 static
cylindrical obstacles scattered along the gate path.

Observation (48D):
    base_obs (12D):       pos[3], euler_zyx[3], vel[3], ang_vel[3]
    gate_sensor (22D):
        current_gate (13D):
            rel[3]         normalised relative position to current gate
            dist(1)        distance, /10
            dir[3]         unit vector from drone to gate
            vel_align(1)   dot(vel_norm, dir_to_gate)
            pass_zone[3]   drone position relative to gate in local frame
            size[2]        [gate_width, gate_depth] / 2.0 (normalised)
        next_gate (7D):
            rel[3]         relative position to next gate / 10
            dist(1)        distance / 10
            dir[3]         unit direction
        meta (2D):
            progress(1)    gates_passed / NUM_GATES
            time(1)        remaining time fraction
    obstacle_sensor (14D):
        top-3 obstacles by dist: [rel(3) + dist(1)] × 3 = 12D
        min_dist(1)        / 10
        near_flag(1)       1 if min_dist < 0.8 m

Reward:
    gate_pass     +50
    sequential    +30 (in-order bonus)
    completion    +200
    collision     −50 + terminated
    near penalty  applied per step when too close to obstacle
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from flightmare_gym.base_wrapper import FlightmareEnv


class ObstacleGateRacingEnv(FlightmareEnv):
    """Race through 4 gates while avoiding 15 static obstacles."""

    # ------------------------------------------------------------------ #
    # Constants                                                            #
    # ------------------------------------------------------------------ #

    GATE_POSITIONS = [
        np.array([1.2,  1.0, 0.5], dtype=np.float32),
        np.array([-1.5, 3.2, 0.5], dtype=np.float32),
        np.array([1.8,  5.8, 0.5], dtype=np.float32),
        np.array([-2.0, 8.5, 0.5], dtype=np.float32),
    ]
    NUM_GATES = 4
    GATE_PASS_RADIUS = 0.6
    GATE_WIDTH = 1.2
    GATE_DEPTH = 0.5

    NUM_OBSTACLES = 15
    OBS_RADIUS_RANGE = (0.2, 0.4)

    EPISODE_LEN_SEC = 30.0

    # arena
    XY_BOUND = 12.0
    Y_MIN = -5.0
    Y_MAX = 15.0
    Z_MIN = 0.05
    Z_MAX = 12.0

    # reward
    GATE_PASS_REWARD = 50.0
    SEQUENTIAL_BONUS = 30.0
    COMPLETION_BONUS = 200.0
    PROGRESS_WEIGHT = 20.0     # monotone Y-ratchet reward (replaces dense distance+vel shaping)
    RANDOM_START_GATE_PROB = 0.5  # curriculum: 50% of resets start at a random gate
    NEAR_PENALTY = -1.0
    NEAR_DIST = 0.6
    CRASH_PENALTY = -50.0
    TIME_PENALTY = -0.01
    ALIVE_REWARD = 0.05

    _BASE_OBS_DIM = 12
    _SCENARIO_OBS_DIM = 36     # 22 + 14
    _TOTAL_OBS_DIM = _BASE_OBS_DIM + _SCENARIO_OBS_DIM  # 48

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self._TOTAL_OBS_DIM,), dtype=np.float32,
        )

        self._step_count: int = 0
        self._current_gate: int = 0
        self._gates_passed: int = 0
        self._episode_start_gate: int = 0        # curriculum bookkeeping for gates_completed
        self._gates_passed_flags: list[bool] = [False] * self.NUM_GATES
        self._prev_pos = np.zeros(3, dtype=np.float32)
        self._max_y_reached: float = 0.0         # monotone forward-progress ratchet
        self._prev_dist_to_gate: float = 10.0

        self._obs_positions = np.zeros((self.NUM_OBSTACLES, 3), dtype=np.float32)
        self._obs_radii = np.zeros(self.NUM_OBSTACLES, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Obstacle helpers                                                     #
    # ------------------------------------------------------------------ #

    def _reset_obstacles(self, rng: np.random.Generator) -> None:
        """Scatter obstacles along the gate path, keeping clear of the start and every gate.

        v6 fm S5/S6 keep-out 2026-09-25. The old loop offset each obstacle from a gate by up to +-2 m in x and +-1.5 m in y
        with NO rejection, so a cylinder could sit on a gate or on the spawn. cf rejects within 1.0 m
        of the start and every gate (obstacle_gate_racing.py:110-136) and gym-pybullet enforces the
        same (ObstacleGateRacingV5_env.py:75-82). Same convention, same 1.0 m, same padding. The
        placement stays gate-relative so the course keeps its shape; only rejection is added.
        """
        # The spawn is a constant, not an attribute (the C++ reset places it); GATE_POSITIONS is a
        # real class attribute and is read directly, with no fallback.
        forbidden = [np.asarray((0.0, 0.0), dtype=np.float64)]
        forbidden += [np.asarray(g[:2], dtype=np.float64) for g in self.GATE_POSITIONS]
        lo, hi = self.OBS_RADIUS_RANGE
        positions, radii, tries = [], [], 0
        while len(positions) < self.NUM_OBSTACLES and tries < 1000:
            tries += 1
            gate_idx = len(positions) % self.NUM_GATES
            g = self.GATE_POSITIONS[gate_idx]
            x = float(np.clip(g[0] + rng.uniform(-2.0, 2.0), -4.0, 4.0))
            y = float(np.clip(g[1] + rng.uniform(-1.5, 1.5), -2.0, 11.0))
            c = np.array([x, y], dtype=np.float64)
            if any(np.linalg.norm(c - f) < 1.0 for f in forbidden):
                continue
            positions.append([x, y, 2.0])
            radii.append(float(rng.uniform(lo, hi)))
        while len(positions) < self.NUM_OBSTACLES:      # cf-style far-away padding
            positions.append([100.0, 100.0, 2.0])
            radii.append(float(lo))
        self._obs_positions = np.array(positions, dtype=np.float32)
        self._obs_radii = np.array(radii, dtype=np.float32)

    def _obstacle_sensor(self, pos: np.ndarray) -> np.ndarray:
        """14-D obstacle sensor: top-3 [rel+dist] + min_dist + near_flag."""
        rel = self._obs_positions - pos
        dists = np.linalg.norm(rel, axis=1)
        top3_idx = np.argsort(dists)[:3]
        feats: list[float] = []
        for i in top3_idx:
            r = rel[i] / 10.0
            d = dists[i] / 10.0
            feats.extend([r[0], r[1], r[2], d])
        min_dist = float(dists.min())
        near_flag = 1.0 if min_dist < 0.8 else 0.0
        feats.extend([min_dist / 10.0, near_flag])
        return np.array(feats, dtype=np.float32)  # 14D

    def _min_obstacle_dist(self, pos: np.ndarray) -> float:
        """Min distance to any obstacle surface (2-D cylinder in XY)."""
        rel_xy = self._obs_positions[:, :2] - pos[:2]
        dists = np.linalg.norm(rel_xy, axis=1) - self._obs_radii
        return float(np.min(dists))

    # ------------------------------------------------------------------ #
    # Gate helpers                                                         #
    # ------------------------------------------------------------------ #

    def _check_gate_pass(self, pos: np.ndarray) -> Optional[int]:
        if self._current_gate >= self.NUM_GATES:
            return None
        gate_pos = self.GATE_POSITIONS[self._current_gate]
        if self._gates_passed_flags[self._current_gate]:
            return None
        dist = float(np.linalg.norm(pos - gate_pos))
        if dist > self.GATE_PASS_RADIUS:
            return None
        prev_y_rel = self._prev_pos[1] - gate_pos[1]
        curr_y_rel = pos[1] - gate_pos[1]
        crossed = (prev_y_rel * curr_y_rel <= 0.0) or abs(curr_y_rel) < 0.15
        if crossed:
            self._gates_passed_flags[self._current_gate] = True
            return self._current_gate
        return None

    # ------------------------------------------------------------------ #
    # Obs extension                                                        #
    # ------------------------------------------------------------------ #

    def _gate_sensor(self, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        """22-D gate sensor."""
        # current gate
        if self._current_gate < self.NUM_GATES:
            g_pos = self.GATE_POSITIONS[self._current_gate]
        else:
            g_pos = self.GATE_POSITIONS[-1]

        rel = g_pos - pos
        dist = float(np.linalg.norm(rel))
        dir_to_gate = rel / (dist + 1e-6)

        vel_mag = float(np.linalg.norm(vel))
        vel_align = float(np.dot(vel / (vel_mag + 1e-6), dir_to_gate)) if vel_mag > 1e-6 else 0.0

        # pass zone: offset of drone from gate in gate-local frame
        pass_zone = (pos - g_pos) / (self.GATE_PASS_RADIUS + 1e-6)
        size = np.array([self.GATE_WIDTH / 2.0, self.GATE_DEPTH / 2.0], dtype=np.float32)

        current = np.array([
            rel[0] / 10.0, rel[1] / 10.0, rel[2] / 10.0,  # 3
            dist / 10.0,                                     # 1
            dir_to_gate[0], dir_to_gate[1], dir_to_gate[2], # 3
            vel_align,                                       # 1
            np.clip(pass_zone[0], -2.0, 2.0),
            np.clip(pass_zone[1], -2.0, 2.0),
            np.clip(pass_zone[2], -2.0, 2.0),               # 3
            size[0], size[1],                                # 2
        ], dtype=np.float32)                                 # 13D

        # next gate
        next_idx = min(self._current_gate + 1, self.NUM_GATES - 1)
        ng_pos = self.GATE_POSITIONS[next_idx]
        ng_rel = ng_pos - pos
        ng_dist = float(np.linalg.norm(ng_rel))
        ng_dir = ng_rel / (ng_dist + 1e-6)
        nxt = np.array([
            ng_rel[0] / 10.0, ng_rel[1] / 10.0, ng_rel[2] / 10.0,  # 3
            ng_dist / 10.0,                                           # 1
            ng_dir[0], ng_dir[1], ng_dir[2],                          # 3
        ], dtype=np.float32)                                           # 7D

        # meta — progress/gate-index obs leak removed (hover-at-gate-0 local attractor)
        progress = 0.0
        time_rem = max(0.0, self.EPISODE_LEN_SEC - self._step_count * self.SIM_DT) / self.EPISODE_LEN_SEC
        meta = np.array([progress, time_rem], dtype=np.float32)  # 2D

        return np.concatenate([current, nxt, meta])  # 22D

    def _extend_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        pos = raw_obs[0:3]
        vel = raw_obs[6:9]

        gate_s = self._gate_sensor(pos, vel)     # 22D
        obs_s = self._obstacle_sensor(pos)       # 14D

        extra = np.concatenate([gate_s, obs_s])  # 36D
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

        # v6 fm S5/S6 keep-out 2026-09-25: keep the generator ON THE INSTANCE. reset() is called BARE for all 100 eval
        # episodes, so default_rng(seed=None) drew fresh OS entropy every episode and no seed could
        # reproduce the field -- the defect cf (obstacle_nav.py:111-117) and gym-pybullet
        # (ObstacleNavigationV5_env.py reset) already fixed. Re-seed only when a seed is passed;
        # otherwise let the stream advance, so a whole episode sequence replays from the build seed.
        if seed is not None or getattr(self, "_field_rng", None) is None:
            self._field_rng = np.random.default_rng(seed)
        rng = self._field_rng
        self._reset_obstacles(rng)

        self._step_count = 0
        # Curriculum: with RANDOM_START_GATE_PROB, begin episode already past
        # earlier gates. Drone still physically spawns at origin (Flightmare base),
        # but earlier gates are marked passed so the agent practises flying
        # between later gate pairs. Evaluation uses info["gates_completed"].
        if rng.random() < self.RANDOM_START_GATE_PROB:
            start_gate = int(rng.integers(0, self.NUM_GATES))
        else:
            start_gate = 0

        self._current_gate = start_gate
        self._gates_passed = start_gate
        self._episode_start_gate = start_gate
        self._gates_passed_flags = [i < start_gate for i in range(self.NUM_GATES)]
        self._prev_pos = raw_obs[0:3].copy()
        if start_gate > 0:
            self._max_y_reached = float(self.GATE_POSITIONS[start_gate - 1][1])
        else:
            self._max_y_reached = float(raw_obs[1])
        tgt_gate = self.GATE_POSITIONS[min(start_gate, self.NUM_GATES - 1)]
        self._prev_dist_to_gate = float(np.linalg.norm(raw_obs[0:3] - tgt_gate))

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
        vel = raw_obs[6:9]

        min_obs_dist = self._min_obstacle_dist(pos)

        reward = 0.0

        # 1. Monotone Y-progress ratchet (replaces dense distance+velocity shaping).
        if self._current_gate < self.NUM_GATES:
            delta_y = max(float(pos[1]) - self._max_y_reached, 0.0)
            reward += delta_y * self.PROGRESS_WEIGHT
            if pos[1] > self._max_y_reached:
                self._max_y_reached = float(pos[1])

            gate_pos = self.GATE_POSITIONS[self._current_gate]
            dist = float(np.linalg.norm(pos - gate_pos))
            self._prev_dist_to_gate = dist

        # 2. gate passing
        passed_idx = self._check_gate_pass(pos)
        if passed_idx is not None:
            reward += self.GATE_PASS_REWARD
            if passed_idx == self._current_gate:
                reward += self.SEQUENTIAL_BONUS
                self._current_gate += 1
                self._gates_passed += 1
                if self._current_gate < self.NUM_GATES:
                    self._prev_dist_to_gate = float(
                        np.linalg.norm(pos - self.GATE_POSITIONS[self._current_gate])
                    )
                if passed_idx == self.NUM_GATES - 1:
                    reward += self.COMPLETION_BONUS

        # 3. near-obstacle penalty
        if min_obs_dist < self.NEAR_DIST:
            reward += self.NEAR_PENALTY

        # 4. small time + alive
        reward += self.TIME_PENALTY + self.ALIVE_REWARD

        reward = float(np.clip(reward, -100.0, 350.0))

        # ---- termination ----
        terminated = False
        truncated = False

        oob = (
            abs(pos[0]) > self.XY_BOUND
            or pos[1] < self.Y_MIN or pos[1] > self.Y_MAX
            or pos[2] < self.Z_MIN or pos[2] > self.Z_MAX
            or self.tilt_from_obs(raw_obs) > self.MAX_TILT
        )
        collision = min_obs_dist < 0.0 or base_term
        # v6 fm S5/S6 keep-out 2026-09-25: LATCH the collision and publish it. ablation_eval.is_collision reads
        # info["collision"], which fm never set -- the penalty was live and the scorer blind. It reads
        # only the LAST step's info, and here a collision does NOT terminate, so an unlatched flag
        # would read False on every episode that touched a pillar and flew on.
        self._collided = bool(getattr(self, "_collided", False) or collision)
        info["collision"] = self._collided

        if oob or collision:
            reward += self.CRASH_PENALTY
            terminated = True
            info["reason"] = "crash"

        if self._gates_passed >= self.NUM_GATES:
            terminated = True
            info["reason"] = "all_gates_passed"

        if self._step_count * self.SIM_DT >= self.EPISODE_LEN_SEC:
            truncated = True
            info["reason"] = info.get("reason", "timeout")

        self._prev_pos = pos.copy()
        obs = self._extend_obs(raw_obs)
        info.update(
            gates_passed=self._gates_passed,
            episode_start_gate=self._episode_start_gate,
            gates_completed=self._gates_passed - self._episode_start_gate,
            current_gate=self._current_gate,
            min_obs_dist=min_obs_dist,
        )
        return obs, reward, terminated, truncated, info
