"""S8 — Dynamic Pursuit scenario for Flightmare.

The drone must catch a moving target while avoiding 10 dynamic
obstacles. The target moves at 0.3–0.8 m/s and changes direction
every 3–8 s, bouncing off ±5 m XY walls. Moving obstacles follow
oscillating or circular patterns updated deterministically from
the step count.

Observation (55D):
    base_obs (12D):
        pos[3], euler_zyx[3], vel[3], ang_vel[3]
    target_sensor (8D):
        rel_pos[3]   (target_pos - drone_pos) / 10
        dist(1)      / 10
        target_vel[3] / 3
        bearing(1)   atan2 normalised by π
    predicted_pos (3D):
        (target_pos + target_vel * 1.0 - drone_pos) / 10
    moving_obs_sensor (20D):
        top-5 obstacles by dist, [rel(3)+dist(1)] × 5 = 20D
    danger (6D):
        exp(−dist * 2.0) for the 6 nearest obstacles
    flight_state (6D):
        catch_prog(1)    consecutive_catch_steps / CATCH_TIME_SEC
        near_obs(1)      1 if any obstacle < 0.6 m
        speed_norm(1)    ||vel|| / 3
        tgt_dist_norm(1) dist_to_target / 10
        vel_align_tgt(1) dot(vel_norm, dir_to_target)
        ang_mag_norm(1)  ||ang_vel|| / 5

Reward:
    pursuit shaping  (prev_dist − curr_dist) × 8.0
    catch bonus      +200 after CATCH_STEPS consecutive steps within 0.5 m
    near penalty     −1/step when any obstacle < 0.5 m
    collision        −50 + terminated
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from flightmare_gym.base_wrapper import FlightmareEnv


class DynamicPursuitEnv(FlightmareEnv):
    """Chase a moving target while avoiding 10 dynamic obstacles."""

    # ------------------------------------------------------------------ #
    # Constants                                                            #
    # ------------------------------------------------------------------ #

    TARGET_SPEED_RANGE = (0.3, 0.8)
    TARGET_WALL = 5.0
    TARGET_CHANGE_PERIOD_RANGE = (3.0, 8.0)    # seconds

    CATCH_RADIUS = 0.5
    CATCH_TIME_SEC = 1.0                        # was 50 steps, i.e. 1 s at the old 50 Hz

    NUM_OBS_OSC = 5    # oscillating obstacles
    NUM_OBS_CIRC = 5   # circular-path obstacles
    NUM_OBSTACLES = NUM_OBS_OSC + NUM_OBS_CIRC  # 10

    EPISODE_LEN_SEC = 40.0

    # arena
    XY_BOUND = 8.0
    Z_MIN = 0.05
    Z_MAX = 12.0

    # reward
    PURSUIT_SCALE = 8.0
    CATCH_BONUS = 200.0
    NEAR_PENALTY = -1.0
    NEAR_DIST = 0.5
    CRASH_PENALTY = -50.0
    ALIVE_REWARD = 0.02

    _BASE_OBS_DIM = 12
    _SCENARIO_OBS_DIM = 43    # 8+3+20+6+6
    _TOTAL_OBS_DIM = _BASE_OBS_DIM + _SCENARIO_OBS_DIM  # 55

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self._TOTAL_OBS_DIM,), dtype=np.float32,
        )

        self._catch_steps: int = int(round(self.CATCH_TIME_SEC / self.SIM_DT))

        self._step_count: int = 0
        self._consecutive_catch: int = 0
        self._catch_done: bool = False

        # target state
        self._target_pos = np.zeros(3, dtype=np.float32)
        self._target_vel = np.zeros(3, dtype=np.float32)
        self._target_speed: float = 0.5
        self._target_next_change: float = 5.0   # sim time of next dir change

        # obstacle parameters (set in reset)
        # oscillating: base_pos (5,3), axis (5,3), amplitude (5,), freq (5,)
        self._osc_base = np.zeros((self.NUM_OBS_OSC, 3), dtype=np.float32)
        self._osc_axis = np.zeros((self.NUM_OBS_OSC, 3), dtype=np.float32)
        self._osc_amp = np.zeros(self.NUM_OBS_OSC, dtype=np.float32)
        self._osc_freq = np.zeros(self.NUM_OBS_OSC, dtype=np.float32)
        self._osc_phase = np.zeros(self.NUM_OBS_OSC, dtype=np.float32)

        # circular: centre (5,3), radius (5,), angular_freq (5,), phase (5,)
        self._circ_centre = np.zeros((self.NUM_OBS_CIRC, 3), dtype=np.float32)
        self._circ_radius = np.zeros(self.NUM_OBS_CIRC, dtype=np.float32)
        self._circ_omega = np.zeros(self.NUM_OBS_CIRC, dtype=np.float32)
        self._circ_phase = np.zeros(self.NUM_OBS_CIRC, dtype=np.float32)

        self._obs_radii = np.full(self.NUM_OBSTACLES, 0.3, dtype=np.float32)
        self._prev_target_dist: float = 10.0

    # ------------------------------------------------------------------ #
    # Target motion                                                        #
    # ------------------------------------------------------------------ #

    def _reset_target(self, rng: np.random.Generator) -> None:
        self._target_pos = rng.uniform(-3.0, 3.0, 3).astype(np.float32)
        self._target_pos[2] = rng.uniform(1.0, 3.0)
        speed = rng.uniform(*self.TARGET_SPEED_RANGE)
        self._target_speed = float(speed)
        # random direction in XY plane
        angle = rng.uniform(0, 2 * np.pi)
        self._target_vel = np.array(
            [np.cos(angle) * speed, np.sin(angle) * speed, 0.0],
            dtype=np.float32,
        )
        self._target_next_change = rng.uniform(*self.TARGET_CHANGE_PERIOD_RANGE)

    def _update_target(self, rng: Optional[np.random.Generator] = None) -> None:
        """Advance target position for one SIM_DT step."""
        t = self._step_count * self.SIM_DT
        self._target_pos += self._target_vel * self.SIM_DT

        # bounce off walls
        for i in range(2):  # XY only
            if self._target_pos[i] > self.TARGET_WALL:
                self._target_pos[i] = self.TARGET_WALL
                self._target_vel[i] *= -1.0
            elif self._target_pos[i] < -self.TARGET_WALL:
                self._target_pos[i] = -self.TARGET_WALL
                self._target_vel[i] *= -1.0

        # direction change
        if t >= self._target_next_change:
            # deterministic pseudo-random change using step count as seed
            seed_val = int(self._step_count * 1000) % (2**31 - 1)
            local_rng = np.random.default_rng(seed_val)
            angle = local_rng.uniform(0, 2 * np.pi)
            self._target_vel = np.array(
                [np.cos(angle) * self._target_speed,
                 np.sin(angle) * self._target_speed,
                 0.0],
                dtype=np.float32,
            )
            period = local_rng.uniform(*self.TARGET_CHANGE_PERIOD_RANGE)
            self._target_next_change = t + period

    # ------------------------------------------------------------------ #
    # Moving obstacle positions                                            #
    # ------------------------------------------------------------------ #

    def _reset_obstacles(self, rng: np.random.Generator) -> None:
        # oscillating
        self._osc_base = rng.uniform(-4.0, 4.0, (self.NUM_OBS_OSC, 3)).astype(np.float32)
        self._osc_base[:, 2] = rng.uniform(1.0, 3.0, self.NUM_OBS_OSC)
        # oscillation axis: random XY unit vector
        angles = rng.uniform(0, 2 * np.pi, self.NUM_OBS_OSC)
        self._osc_axis = np.column_stack([
            np.cos(angles), np.sin(angles), np.zeros(self.NUM_OBS_OSC)
        ]).astype(np.float32)
        self._osc_amp = rng.uniform(0.5, 2.0, self.NUM_OBS_OSC).astype(np.float32)
        self._osc_freq = rng.uniform(0.3, 1.0, self.NUM_OBS_OSC).astype(np.float32)
        self._osc_phase = rng.uniform(0, 2 * np.pi, self.NUM_OBS_OSC).astype(np.float32)

        # circular
        self._circ_centre = rng.uniform(-3.0, 3.0, (self.NUM_OBS_CIRC, 3)).astype(np.float32)
        self._circ_centre[:, 2] = rng.uniform(1.0, 3.0, self.NUM_OBS_CIRC)
        self._circ_radius = rng.uniform(0.8, 2.5, self.NUM_OBS_CIRC).astype(np.float32)
        self._circ_omega = rng.uniform(0.4, 1.2, self.NUM_OBS_CIRC).astype(np.float32)
        self._circ_phase = rng.uniform(0, 2 * np.pi, self.NUM_OBS_CIRC).astype(np.float32)

    def _obstacle_positions(self) -> np.ndarray:
        """Compute current obstacle positions from step count (deterministic)."""
        t = self._step_count * self.SIM_DT

        # oscillating positions
        phase_osc = self._osc_phase + 2 * np.pi * self._osc_freq * t
        offsets = (self._osc_amp[:, None] * np.sin(phase_osc[:, None])
                   * self._osc_axis)  # (5, 3)
        osc_pos = self._osc_base + offsets  # (5, 3)

        # circular positions
        angles = self._circ_phase + self._circ_omega * t
        circ_pos = self._circ_centre.copy()
        circ_pos[:, 0] += self._circ_radius * np.cos(angles)
        circ_pos[:, 1] += self._circ_radius * np.sin(angles)

        return np.vstack([osc_pos, circ_pos]).astype(np.float32)  # (10, 3)

    # ------------------------------------------------------------------ #
    # Sensor helpers                                                       #
    # ------------------------------------------------------------------ #

    def _moving_obs_sensor(self, pos: np.ndarray,
                           obs_positions: np.ndarray) -> np.ndarray:
        """20-D moving obstacle sensor: top-5 [rel(3)+dist(1)]."""
        rel = obs_positions - pos
        dists = np.linalg.norm(rel, axis=1)
        top5_idx = np.argsort(dists)[:5]
        feats: list[float] = []
        for i in top5_idx:
            r = rel[i] / 10.0
            d = dists[i] / 10.0
            feats.extend([r[0], r[1], r[2], d])
        return np.array(feats, dtype=np.float32)  # 20D

    def _danger_sensor(self, dists_sorted: np.ndarray) -> np.ndarray:
        """6-D: exp(-dist * 2) for 6 nearest obstacles."""
        top6 = dists_sorted[:6]
        return np.exp(-top6 * 2.0).astype(np.float32)  # 6D

    def _min_obs_dist(self, pos: np.ndarray, obs_positions: np.ndarray) -> float:
        """Min euclidean distance to any obstacle surface."""
        dists = np.linalg.norm(obs_positions - pos, axis=1) - self._obs_radii
        return float(np.min(dists))

    # ------------------------------------------------------------------ #
    # Obs extension                                                        #
    # ------------------------------------------------------------------ #

    def _extend_obs(self, raw_obs: np.ndarray,
                    obs_positions: Optional[np.ndarray] = None) -> np.ndarray:
        pos = raw_obs[0:3]
        vel = raw_obs[6:9]
        ang_vel = raw_obs[9:12]

        if obs_positions is None:
            obs_positions = self._obstacle_positions()

        # target sensor (8D)
        tgt_rel = (self._target_pos - pos) / 10.0
        tgt_dist = float(np.linalg.norm(self._target_pos - pos))
        tgt_vel_norm = self._target_vel / 3.0
        bearing = float(np.arctan2(
            self._target_pos[1] - pos[1],
            self._target_pos[0] - pos[0]
        ) / np.pi)
        target_sensor = np.array(
            [tgt_rel[0], tgt_rel[1], tgt_rel[2], tgt_dist / 10.0,
             tgt_vel_norm[0], tgt_vel_norm[1], tgt_vel_norm[2], bearing],
            dtype=np.float32,
        )  # 8D

        # predicted pos (3D): (target_pos + target_vel*1.0 - drone_pos) / 10
        predicted = (self._target_pos + self._target_vel * 1.0 - pos) / 10.0
        predicted_sensor = predicted.astype(np.float32)  # 3D

        # moving obs sensor (20D)
        obs_s = self._moving_obs_sensor(pos, obs_positions)

        # danger (6D)
        dists_all = np.sort(np.linalg.norm(obs_positions - pos, axis=1))
        danger = self._danger_sensor(dists_all)

        # flight state (6D)
        catch_prog = np.clip(self._consecutive_catch / self._catch_steps, 0.0, 1.0)
        min_d = float(np.min(np.linalg.norm(obs_positions - pos, axis=1) - self._obs_radii))
        near_obs = 1.0 if min_d < 0.6 else 0.0
        speed_norm = np.clip(float(np.linalg.norm(vel)) / 3.0, 0.0, 2.0)
        tgt_dist_norm = np.clip(tgt_dist / 10.0, 0.0, 1.0)
        vel_mag = float(np.linalg.norm(vel))
        if vel_mag > 1e-6 and tgt_dist > 1e-6:
            dir_tgt = (self._target_pos - pos) / tgt_dist
            vel_align_tgt = float(np.clip(np.dot(vel / vel_mag, dir_tgt), -1.0, 1.0))
        else:
            vel_align_tgt = 0.0
        ang_mag = np.clip(float(np.linalg.norm(ang_vel)) / 5.0, 0.0, 2.0)
        flight_state = np.array(
            [catch_prog, near_obs, speed_norm, tgt_dist_norm, vel_align_tgt, ang_mag],
            dtype=np.float32,
        )  # 6D

        extra = np.concatenate([
            target_sensor,    # 8
            predicted_sensor, # 3
            obs_s,            # 20
            danger,           # 6
            flight_state,     # 6
        ])                    # 43D total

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

        # v6 (2026-09-28): the generator lives on the instance and is re-seeded only when a seed is
        # actually passed -- the same fix E1 applied to S5/S6 (obstacle_nav.py:198-200). The harness
        # seeds once at build time and then calls reset() bare for every episode, so
        # `np.random.default_rng(seed)` here drew fresh OS entropy for the target AND the obstacle
        # field on every episode; fm S8 was the one scenario whose re-scores were not field-identical.
        if seed is not None or getattr(self, "_field_rng", None) is None:
            self._field_rng = np.random.default_rng(seed)
        rng = self._field_rng
        self._reset_target(rng)
        self._reset_obstacles(rng)

        self._step_count = 0
        self._consecutive_catch = 0
        self._catch_done = False
        self._prev_target_dist = float(np.linalg.norm(self._target_pos - raw_obs[0:3]))

        obs_positions = self._obstacle_positions()
        return self._extend_obs(raw_obs, obs_positions), info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw_obs, _base_rew, base_term, _, info = super().step(action)
        self._step_count += 1

        # advance target
        self._update_target()

        if np.any(np.isnan(raw_obs)):
            return (
                self._extend_obs(np.nan_to_num(raw_obs)),
                -5.0, True, False,
                {**info, "reason": "nan_state"},
            )

        pos = raw_obs[0:3]
        vel = raw_obs[6:9]

        obs_positions = self._obstacle_positions()
        min_obs_dist = self._min_obs_dist(pos, obs_positions)
        tgt_dist = float(np.linalg.norm(self._target_pos - pos))

        # ---- reward ----
        reward = 0.0

        # 1. pursuit shaping
        dist_delta = self._prev_target_dist - tgt_dist
        reward += np.clip(dist_delta, -5.0, 5.0) * self.PURSUIT_SCALE
        self._prev_target_dist = tgt_dist

        # 2. catch counter
        if tgt_dist < self.CATCH_RADIUS:
            self._consecutive_catch += 1
            reward += 1.0  # per-step reward for being close
            if self._consecutive_catch >= self._catch_steps and not self._catch_done:
                self._catch_done = True
                reward += self.CATCH_BONUS
        else:
            self._consecutive_catch = 0

        # 3. near-obstacle penalty
        if min_obs_dist < self.NEAR_DIST:
            reward += self.NEAR_PENALTY

        # 4. alive
        reward += self.ALIVE_REWARD

        reward = float(np.clip(reward, -100.0, 300.0))

        # ---- termination ----
        terminated = False
        truncated = False

        oob = (
            abs(pos[0]) > self.XY_BOUND
            or abs(pos[1]) > self.XY_BOUND
            or pos[2] < self.Z_MIN
            or pos[2] > self.Z_MAX
            or self.tilt_from_obs(raw_obs) > self.MAX_TILT
        )
        collision = min_obs_dist < 0.0 or base_term

        if oob or collision:
            reward += self.CRASH_PENALTY
            terminated = True
            info["reason"] = "crash"

        if self._catch_done:
            terminated = True
            info["reason"] = "caught"

        if self._step_count * self.SIM_DT >= self.EPISODE_LEN_SEC:
            truncated = True
            info["reason"] = info.get("reason", "timeout")

        obs = self._extend_obs(raw_obs, obs_positions)
        info.update(
            target_dist=tgt_dist,
            min_obs_dist=min_obs_dist,
            consecutive_catch=self._consecutive_catch,
        )
        return obs, reward, terminated, truncated, info
