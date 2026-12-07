"""
Gate Racing Environment (CrazyFlow)
=====================================
The drone must fly through 4 gates sequentially (Gate 1 -> 2 -> 3 -> 4).

Observation (22 dims):
  pos (3) + rpy (3) + vel (3) + ang_vel (3) +
  rel_to_gate (3) + dist_to_gate (1) + gate_index_norm (1) +
  gates_progress (1) + direction_to_gate (3) + vel_alignment (1)
  (gate_index_norm and gates_progress zeroed to avoid gate-state leak)

VecEnv reward (4-fix redesign, 2026-04-16):
  - Y-ratchet progress (monotone max-y, weight 20)
  - Plane-crossing gate detection (replaces radius-based)
  - Gate pass (+50) + sequential bonus (+30) + completion (+200)
  - Alive (+0.05) + time penalty (-0.02)
  - Random start-gate curriculum (50% prob)

Single-env reward (unchanged, original gym-pybullet parity):
  - Distance improvement, proximity, velocity alignment
  - Gate pass + sequential + completion
  - Height maintenance, stability penalties
  - Time penalty
"""

import numpy as np
from gymnasium import spaces

from .base_env import CrazyFlowBaseEnv


class GateRacingEnv(CrazyFlowBaseEnv):
    """Fly through 4 gates sequentially."""

    EPISODE_LEN_SEC = 20.0

    # Gate positions (same as gym-pybullet)
    GATE_POSITIONS = [
        np.array([1.2, 1.0, 0.5]),
        np.array([-1.5, 3.2, 0.5]),
        np.array([1.8, 5.8, 0.5]),
        np.array([-2.0, 8.5, 0.5]),
    ]
    GATE_PASS_RADIUS = 0.6  # distance within which gate counts as passed

    # Reward scales (from gym-pybullet GateRacingPPO)
    DISTANCE_REWARD_SCALE = 5.0
    PROXIMITY_BONUS_SCALE = 3.0
    VELOCITY_ALIGNMENT_SCALE = 2.0
    GATE_PASS_REWARD = 50.0
    SEQUENTIAL_BONUS = 30.0
    COMPLETION_BONUS = 200.0
    HEIGHT_REWARD_SCALE = 1.5
    STABILITY_REWARD_SCALE = 1.0
    CRASH_PENALTY = -50.0
    WRONG_ORDER_PENALTY = -10.0
    TIME_PENALTY = -0.02
    TILT_PENALTY_WEIGHT = 1.0
    ALIVE_REWARD = 0.1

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
        self.current_target_gate = 0
        self.gates_passed = 0
        self.gates_passed_flags = [False] * len(self.gate_positions)
        self.prev_distance_to_gate = 10.0

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        # 3+3+3+3 + 3 rel + 1 dist + 1 gate_idx + 1 progress + 3 dir + 1 align = 22
        return spaces.Box(low=-np.inf, high=np.inf, shape=(22,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _compute_obs(self) -> np.ndarray:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()

        n_gates = len(self.gate_positions)

        if self.current_target_gate < n_gates:
            target = self.gate_positions[self.current_target_gate]
        else:
            target = self.gate_positions[-1]

        rel = target - pos
        dist = np.linalg.norm(rel)
        direction = rel / (dist + 1e-6)

        vel_mag = np.linalg.norm(vel)
        if vel_mag > 1e-6:
            vel_dir = vel / vel_mag
            alignment = np.dot(direction, vel_dir)
        else:
            alignment = 0.0

        gate_idx_norm = self.current_target_gate / max(1, n_gates - 1)
        progress = self.gates_passed / n_gates

        obs = np.concatenate([
            pos, rpy, vel, ang_vel,
            rel,
            [dist],
            [gate_idx_norm],
            [progress],
            direction,
            [alignment],
        ]).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    # ------------------------------------------------------------------
    # Gate passing
    # ------------------------------------------------------------------

    # Gate window (metres), the same opening gym-pybullet-PPO and Flightmare use: a gate is
    # passed by crossing its Y plane in the +y direction while inside the 1.2 x 1.2 m opening.
    GATE_WIDTH_HALF = 0.6
    GATE_HEIGHT_HALF = 0.6
    GATE_THICKNESS_HALF = 0.2

    def _check_gate_passing(self, pos: np.ndarray) -> int | None:
        """Return the index of a gate that was just passed, or None.

        Until 2026-09-03 this was a 0.6 m sphere test on any unpassed gate. That sphere
        strictly contains the harmonized reward's 0.5 m proximity band, so a policy hovering
        at the gate centre banked the gate without ever flying through it, and the 0.5 m Reach
        predicate could not fire before the gate was consumed. The plane-crossing rule below is
        the one cf's own vectorised env, gym-pybullet-PPO and Flightmare already implement.
        Called once per step from _compute_reward(); it keeps its own previous position.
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
        ang_vel = self._get_ang_vel()

        n_gates = len(self.gate_positions)
        reward = 0.0

        # 1. Distance to current gate
        if self.current_target_gate < n_gates:
            target = self.gate_positions[self.current_target_gate]
            distance = np.clip(np.linalg.norm(pos - target), 0.1, 20.0)

            dist_improve = self.prev_distance_to_gate - distance
            dist_improve = np.clip(dist_improve, -3.0, 3.0)
            reward += dist_improve * self.DISTANCE_REWARD_SCALE

            if distance < 2.0:
                reward += (2.0 - distance) * self.PROXIMITY_BONUS_SCALE

            self.prev_distance_to_gate = distance

            # 2. Velocity alignment
            vel_mag = np.linalg.norm(vel)
            if vel_mag > 0.1 and distance > 0.1:
                direction = (target - pos) / distance
                vel_dir = vel / vel_mag
                alignment = np.clip(np.dot(direction, vel_dir), -1.0, 1.0)
                if alignment > 0.5:
                    reward += alignment * self.VELOCITY_ALIGNMENT_SCALE * 1.5
                else:
                    reward += alignment * self.VELOCITY_ALIGNMENT_SCALE

            # 3. Forward progress (Y-axis)
            gate_y = target[1]
            if pos[1] > gate_y - 1.5:
                reward += min((pos[1] - (gate_y - 1.5)) * 0.5, 2.0)

        # 4. Gate passing check
        gate_idx = self._check_gate_passing(pos)
        if gate_idx is not None:
            reward += self.GATE_PASS_REWARD
            if gate_idx == self.current_target_gate:
                reward += self.SEQUENTIAL_BONUS
                self.current_target_gate += 1
                self.gates_passed += 1
                if self.current_target_gate < n_gates:
                    next_t = self.gate_positions[self.current_target_gate]
                    self.prev_distance_to_gate = np.linalg.norm(pos - next_t)
                if gate_idx == n_gates - 1:
                    reward += self.COMPLETION_BONUS
            else:
                reward += self.WRONG_ORDER_PENALTY

        # 5. Height maintenance
        target_h = 0.5
        h_diff = abs(pos[2] - target_h)
        if h_diff < 0.3:
            reward += (0.3 - h_diff) * self.HEIGHT_REWARD_SCALE
        elif h_diff > 0.5:
            reward -= h_diff * 0.5

        # 6. Stability
        tilt_pen = -(abs(rpy[0]) + abs(rpy[1])) * self.TILT_PENALTY_WEIGHT
        reward += tilt_pen
        ang_vel_mag = np.linalg.norm(ang_vel)
        reward -= np.clip(ang_vel_mag, 0, 5.0) * 0.15

        # 7. Alive + time penalty
        reward += self.ALIVE_REWARD
        reward += self.TIME_PENALTY

        return float(np.clip(reward, -100.0, 500.0))

    # ------------------------------------------------------------------
    # Termination / Truncation
    # ------------------------------------------------------------------

    def _compute_terminated(self) -> bool:
        # All gates passed
        return self.gates_passed >= len(self.gate_positions)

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
        if self.current_target_gate < n_gates:
            dist = float(np.linalg.norm(pos - self.gate_positions[self.current_target_gate]))
        else:
            dist = 0.0
        return {
            "gates_passed": self.gates_passed,
            "current_target_gate": self.current_target_gate,
            "distance_to_gate": dist,
            "completed": self.gates_passed >= n_gates,
        }

    # ------------------------------------------------------------------

    def _on_reset(self):
        self.current_target_gate = 0
        self.gates_passed = 0
        self.gates_passed_flags = [False] * len(self.gate_positions)
        self._prev_pos = None            # no crossing can be asserted on the first step
        if len(self.gate_positions) > 0:
            self.prev_distance_to_gate = float(
                np.linalg.norm(self._initial_pos - self.gate_positions[0])
            )
        else:
            self.prev_distance_to_gate = 10.0


# ---------------------------------------------------------------------------
# Vectorized VecEnv
# ---------------------------------------------------------------------------

from .vec_env import CrazyFlowVecEnv  # noqa: E402


class GateRacingVecEnv(CrazyFlowVecEnv):
    """Vectorized GateRacingEnv — 4-fix reward redesign (2026-04-16).

    Fixes applied (matching S6 ObstacleGateRacingVecEnv pattern):
      1. Y-ratchet progress replaces distance-improvement shaping
      2. Plane-crossing gate detection replaces radius-based
      3. Random start-gate curriculum (50% probability)
      4. Gate-index and progress obs zeroed to remove state leak
    """

    EPISODE_LEN_SEC = 20.0

    _GATE_POSITIONS = np.array([
        [1.2, 1.0, 0.5],
        [-1.5, 3.2, 0.5],
        [1.8, 5.8, 0.5],
        [-2.0, 8.5, 0.5],
    ], dtype=np.float32)
    _N_GATES = 4
    _INIT_POS = np.array([0.0, 0.0, 0.5], dtype=np.float32)

    # Gate geometry for plane-crossing detection
    _GATE_THICKNESS = 0.4
    _GATE_WIDTH_HALF = 0.6
    _GATE_HEIGHT_HALF = 0.6

    # Reward weights
    _PROGRESS_WEIGHT = 20.0

    # Curriculum
    _RANDOM_START_GATE_PROB = 0.5

    def __init__(self, n_envs: int = 64):
        self._rng = np.random.default_rng(seed=42)
        # Per-env gate state
        self._current_gate       = np.zeros(n_envs, dtype=np.int32)
        self._gates_passed       = np.zeros(n_envs, dtype=np.int32)
        self._episode_start_gate = np.zeros(n_envs, dtype=np.int32)
        self._gate_flags         = np.zeros((n_envs, self._N_GATES), dtype=bool)
        # Progress ratchet: monotone max-y per episode
        self._max_y_reached = np.zeros(n_envs, dtype=np.float32)
        # Plane-crossing detection: previous-step position
        self._prev_pos = np.tile(self._INIT_POS, (n_envs, 1)).astype(np.float32)
        # Collision tracking (S4 has no obstacles, but kept for pattern consistency)
        self._collision = np.zeros(n_envs, dtype=bool)
        super().__init__(GateRacingEnv, n_envs)

    def _observation_space(self):
        # 3+3+3+3 + 3 rel + 1 dist + 1 gate_idx + 1 progress + 3 dir + 1 align = 22
        return spaces.Box(low=-np.inf, high=np.inf, shape=(22,), dtype=np.float32)

    def _current_targets(self) -> np.ndarray:
        """Return the current target gate position for each env. (n, 3)"""
        idx = np.minimum(self._current_gate, self._N_GATES - 1)
        return self._GATE_POSITIONS[idx]  # (n, 3)

    # ------------------------------------------------------------------
    # Observations — Fix 4: zero out gate_idx_norm and progress
    # ------------------------------------------------------------------

    def _compute_obs_all(self, pos, rpy, vel, ang_vel):
        target = self._current_targets()         # (n, 3)
        rel    = target - pos                    # (n, 3)
        dist   = np.linalg.norm(rel, axis=1)    # (n,)
        direction = rel / (dist[:, None] + 1e-6)

        vel_mag = np.linalg.norm(vel, axis=1)
        vel_dir = vel / (vel_mag[:, None] + 1e-6)
        alignment = np.sum(direction * vel_dir, axis=1)  # (n,)

        # Fix 4: zero both gate_idx_norm and progress to remove gate-state leak.
        # Obs shape preserved at 22D.
        n = self.n_envs
        gate_idx_norm = np.zeros(n, dtype=np.float32)
        progress      = np.zeros(n, dtype=np.float32)

        obs = np.concatenate([
            pos, rpy, vel, ang_vel,
            rel,
            dist[:, None],
            gate_idx_norm[:, None],
            progress[:, None],
            direction,
            alignment[:, None],
        ], axis=1).astype(np.float32)
        return obs

    # ------------------------------------------------------------------
    # Reward — Fixes 1 & 2
    # ------------------------------------------------------------------

    def _compute_reward_all(self, pos, rpy, vel, ang_vel):
        n = self.n_envs
        reward = np.zeros(n, dtype=np.float32)

        active = self._current_gate < self._N_GATES

        # Fix 1: Monotone Y-ratchet progress (replaces distance-improvement,
        # proximity, velocity alignment, and forward-progress shaping)
        delta_y = np.maximum(pos[:, 1] - self._max_y_reached, 0.0)
        reward += np.where(active, self._PROGRESS_WEIGHT * delta_y, 0.0).astype(np.float32)
        self._max_y_reached = np.maximum(self._max_y_reached, pos[:, 1]).astype(np.float32)

        # Fix 2: Gate passing via Y-plane crossing with X/Z-in-opening check
        half_t = self._GATE_THICKNESS / 2.0
        for gate_i in range(self._N_GATES):
            gate_pos   = self._GATE_POSITIONS[gate_i]
            not_passed = ~self._gate_flags[:, gate_i]
            prev_y     = self._prev_pos[:, 1]
            curr_y     = pos[:, 1]
            plane_crossed = (prev_y < gate_pos[1] - half_t) & (curr_y >= gate_pos[1] + half_t)
            slow_cross    = (prev_y < gate_pos[1]) & (curr_y >= gate_pos[1])
            y_crossed     = plane_crossed | slow_cross
            x_in = np.abs(pos[:, 0] - gate_pos[0]) < self._GATE_WIDTH_HALF
            z_in = np.abs(pos[:, 2] - gate_pos[2]) < self._GATE_HEIGHT_HALF
            just_passed = not_passed & y_crossed & x_in & z_in
            self._gate_flags[:, gate_i] |= just_passed
            reward += just_passed.astype(np.float32) * 50.0   # GATE_PASS_REWARD
            is_seq = just_passed & (self._current_gate == gate_i)
            reward += is_seq.astype(np.float32) * 30.0        # SEQUENTIAL_BONUS
            self._current_gate = np.where(is_seq, self._current_gate + 1, self._current_gate)
            self._gates_passed = np.where(is_seq, self._gates_passed + 1, self._gates_passed)
            is_last = just_passed & (gate_i == self._N_GATES - 1)
            reward += is_last.astype(np.float32) * 200.0      # COMPLETION_BONUS

        # Update _prev_pos AFTER consuming it in the gate check.
        self._prev_pos = pos.astype(np.float32).copy()

        # Alive + time penalty
        reward += 0.05 - 0.02

        return np.clip(reward, -100.0, 500.0).astype(np.float32)

    def _compute_terminated_all(self, pos, rpy, vel, ang_vel):
        return self._gates_passed >= self._N_GATES

    def _compute_oob_all(self, pos, rpy):
        """Gate racing has different bounds (Y range -2..12, Z max 3)."""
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

    # ------------------------------------------------------------------
    # Fix 3: Random start-gate curriculum
    # ------------------------------------------------------------------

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
        self._collision[:] = False
        start_gate = self._sample_start_gate(self.n_envs)
        self._apply_start_gate(indices, start_gate)

    def _on_reset_indices(self, indices):
        self._collision[indices] = False
        start_gate = self._sample_start_gate(len(indices))
        self._apply_start_gate(indices, start_gate)
