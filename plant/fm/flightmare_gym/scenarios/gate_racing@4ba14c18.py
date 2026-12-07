"""Gate Racing scenario for Flightmare.

The drone must fly through 4 gates sequentially:
    Gate 1: [1.2, 1.0, 0.5]
    Gate 2: [-1.5, 3.2, 0.5]
    Gate 3: [1.8, 5.8, 0.5]
    Gate 4: [-2.0, 8.5, 0.5]

A gate is "passed" when the drone is within 0.6 m of the gate centre and
has crossed the gate plane.

Reward follows DRL-Drones GateRacingPPO_env: distance to next gate +
gate_pass_bonus (50) + completion (200).

Observation (24D):
    base_obs (12D from flightgym):
        pos[3], euler_zyx[3], vel[3], ang_vel[3]
    scenario extensions (12D):
        rel_to_gate[3], distance, gate_index_norm, gates_passed_norm,
        rel_to_next_gate[3], vel_alignment, time_remaining
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from flightmare_gym.base_wrapper import FlightmareEnv


class GateRacingEnv(FlightmareEnv):
    """Fly through 4 gates sequentially."""

    GATE_POSITIONS = [
        np.array([1.2, 1.0, 0.5], dtype=np.float32),
        np.array([-1.5, 3.2, 0.5], dtype=np.float32),
        np.array([1.8, 5.8, 0.5], dtype=np.float32),
        np.array([-2.0, 8.5, 0.5], dtype=np.float32),
    ]
    NUM_GATES = len(GATE_POSITIONS)
    GATE_PASS_RADIUS = 0.6        # metres from centre
    EPISODE_LEN_SEC = 20.0

    # 4-fix reward redesign
    PROGRESS_WEIGHT = 20.0
    GATE_PASS_REWARD = 50.0
    SEQUENTIAL_BONUS = 30.0
    COMPLETION_BONUS = 200.0
    TIME_PENALTY = -0.02
    ALIVE_REWARD = 0.05
    GATE_THICKNESS_HALF = 0.2
    GATE_WIDTH_HALF = 0.6
    GATE_HEIGHT_HALF = 0.6
    RANDOM_START_GATE_PROB = 0.5

    # Boundaries (wide for Flightmare spawn range)
    XY_BOUND = 12.0
    Y_MIN = -5.0
    Y_MAX = 15.0
    Z_MIN = 0.05
    Z_MAX = 15.0


    _SCENARIO_OBS_DIM = 12

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        total_obs = self._obs_dim + self._SCENARIO_OBS_DIM
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(total_obs,), dtype=np.float32,
        )

        self._step_count = 0
        self._current_gate = 0
        self._gates_passed = 0
        self._gates_passed_flags = [False] * self.NUM_GATES
        self._prev_pos = np.zeros(3, dtype=np.float32)
        self._max_y_reached = 0.0
        self._episode_start_gate = 0

    # ------------------------------------------------------------------
    # gate detection
    # ------------------------------------------------------------------

    def _check_gates_plane_crossing(self, pos: np.ndarray):
        """Fix 2: Y-plane crossing gate detection for all gates.

        Checks each unpassed gate. Returns list of (gate_idx, is_sequential).
        """
        results = []
        half_t = self.GATE_THICKNESS_HALF
        for gate_i in range(self.NUM_GATES):
            if self._gates_passed_flags[gate_i]:
                continue
            gate_pos = self.GATE_POSITIONS[gate_i]
            prev_y = self._prev_pos[1]
            curr_y = pos[1]
            plane_crossed = (prev_y < gate_pos[1] - half_t) and (curr_y >= gate_pos[1] + half_t)
            slow_cross = (prev_y < gate_pos[1]) and (curr_y >= gate_pos[1])
            y_crossed = plane_crossed or slow_cross
            x_in = abs(pos[0] - gate_pos[0]) < self.GATE_WIDTH_HALF
            z_in = abs(pos[2] - gate_pos[2]) < self.GATE_HEIGHT_HALF
            if y_crossed and x_in and z_in:
                self._gates_passed_flags[gate_i] = True
                is_seq = (gate_i == self._current_gate)
                results.append((gate_i, is_seq))
        return results

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _euler_to_rpy(self, euler_zyx: np.ndarray) -> np.ndarray:
        return np.array([euler_zyx[2], euler_zyx[1], euler_zyx[0]],
                        dtype=np.float32)

    def _extend_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        pos = raw_obs[0:3]
        vel = raw_obs[6:9]

        # current gate info
        if self._current_gate < self.NUM_GATES:
            gate_pos = self.GATE_POSITIONS[self._current_gate]
        else:
            gate_pos = self.GATE_POSITIONS[-1]
        rel = gate_pos - pos
        dist = float(np.linalg.norm(rel))

        # Zeroed: obs leak — reward signals
        gate_idx_norm = 0.0
        gates_passed_norm = 0.0

        # next gate info
        next_idx = min(self._current_gate + 1, self.NUM_GATES - 1)
        next_gate = self.GATE_POSITIONS[next_idx]
        rel_next = next_gate - pos

        # velocity alignment with direction to current gate
        vel_mag = float(np.linalg.norm(vel))
        if vel_mag > 1e-6 and dist > 1e-6:
            vel_align = float(np.dot(vel / vel_mag, rel / dist))
        else:
            vel_align = 0.0

        time_remaining = max(0.0,
            self.EPISODE_LEN_SEC - self._step_count * self.SIM_DT
        ) / self.EPISODE_LEN_SEC

        extra = np.array([
            rel[0], rel[1], rel[2],
            dist,
            gate_idx_norm,
            gates_passed_norm,
            rel_next[0], rel_next[1], rel_next[2],
            vel_align,
            time_remaining,
            0.0,  # padding to keep 12D
        ], dtype=np.float32)
        return np.concatenate([raw_obs, extra])

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        raw_obs, info = super().reset(seed=seed, options=options)
        self._step_count = 0
        self._gates_passed_flags = [False] * self.NUM_GATES

        # Fix 3: Random start-gate curriculum
        rng = np.random.default_rng(seed)
        if rng.random() < self.RANDOM_START_GATE_PROB:
            start_gate = int(rng.integers(0, self.NUM_GATES))
        else:
            start_gate = 0

        self._current_gate = start_gate
        self._gates_passed = start_gate
        self._episode_start_gate = start_gate
        for i in range(start_gate):
            self._gates_passed_flags[i] = True

        # Spawn Y: 0 for gate-0 start, else just behind previous gate
        if start_gate > 0:
            spawn_y = float(self.GATE_POSITIONS[start_gate - 1][1]) + 0.3
        else:
            spawn_y = 0.0
        self._max_y_reached = spawn_y
        self._prev_pos = np.array([0.0, spawn_y, 0.5], dtype=np.float32)

        return self._extend_obs(raw_obs), info

    def step(
        self, action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw_obs, _base_rew, base_term, _, info = super().step(action)
        self._step_count += 1

        pos = raw_obs[0:3]

        nan_state = bool(np.any(np.isnan(raw_obs))
                         or np.any(np.isinf(raw_obs)))
        if nan_state:
            self._prev_pos = pos.copy()
            return (self._extend_obs(raw_obs), -5.0, True, False,
                    {**info, "reason": "nan_state"})

        reward = 0.0
        active = self._current_gate < self.NUM_GATES

        # Fix 1: Monotone Y-ratchet progress
        if active:
            delta_y = max(float(pos[1]) - self._max_y_reached, 0.0)
            reward += self.PROGRESS_WEIGHT * delta_y
        self._max_y_reached = max(self._max_y_reached, float(pos[1]))

        # Fix 2: Gate passing via Y-plane crossing
        gate_results = self._check_gates_plane_crossing(pos)
        for gate_i, is_seq in gate_results:
            reward += self.GATE_PASS_REWARD
            if is_seq:
                reward += self.SEQUENTIAL_BONUS
                self._current_gate += 1
                self._gates_passed += 1
                if gate_i == self.NUM_GATES - 1:
                    reward += self.COMPLETION_BONUS

        # Alive + time
        reward += self.ALIVE_REWARD + self.TIME_PENALTY

        reward = float(np.clip(reward, -100.0, 500.0))

        # ---- termination (no crash penalty — collision doesn't terminate) ----
        terminated = False
        truncated = False

        oob = (abs(pos[0]) > self.XY_BOUND
               or pos[1] < self.Y_MIN or pos[1] > self.Y_MAX
               or pos[2] < self.Z_MIN or pos[2] > self.Z_MAX
               or self.tilt_from_obs(raw_obs) > self.MAX_TILT)
        if oob:
            terminated = True
            info["reason"] = "oob"

        if self._gates_passed >= self.NUM_GATES:
            terminated = True
            info["reason"] = "all_gates_passed"

        if self._step_count * self.SIM_DT >= self.EPISODE_LEN_SEC:
            truncated = True
            info["reason"] = "timeout"

        self._prev_pos = pos.copy()
        obs = self._extend_obs(raw_obs)
        info["gates_passed"] = self._gates_passed
        info["current_gate"] = self._current_gate
        return obs, reward, terminated, truncated, info
