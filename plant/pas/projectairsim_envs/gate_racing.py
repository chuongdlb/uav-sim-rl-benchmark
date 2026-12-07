"""
[ProjectAirSim] Generated from the deployed v6 crazyflow_envs/gate_racing.py (md5 c2ffcdb08e39546dc81881cc81985cf5,
host_A ~/uav_v6/crazyflow_envs) with only the base class swapped to PasBaseEnv and the CrazyFlow
VecEnv section dropped. Scenario geometry, observation, termination and truncation are
CrazyFlow's; the reward actually trained on is the hub's HarmonizedReward.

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

from .base_env import PasBaseEnv


class GateRacingEnv(PasBaseEnv):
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
