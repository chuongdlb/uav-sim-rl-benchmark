"""S5 — Obstacle Navigation scenario for Flightmare.

The drone must reach a fixed goal [4.0, 4.5, 3.0] while avoiding 10
static cylindrical obstacles scattered in the arena.

Observation (40D):
    base_obs (12D):  pos[3], euler_zyx[3], vel[3], ang_vel[3]
    goal_rel (3D):   (goal - pos) normalised by 10.0
    goal_dist (1D):  ||goal - pos|| / 10.0
    obstacle_sensor (20D): top-5 obstacles by distance,
                           [rel_x, rel_y, rel_z, dist] / 10.0 × 5 = 20
    flight_state (4D):
        near_obs    — 1 if any obstacle < 0.8 m
        near_goal   — 1 if goal < 0.5 m
        speed_norm  — ||vel|| / 3.0
        min_dist_norm — min dist to any obstacle / 10.0

Reward:
    distance shaping  (prev_dist − curr_dist) × 5.0
    goal bonus        +100 on reaching goal (dist < 0.3 m, 50-step hover)
    near penalty      −2 per step when closest obstacle < 0.5 m
    collision         −50 + terminated
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from flightmare_gym.base_wrapper import FlightmareEnv


class ObstacleNavEnv(FlightmareEnv):
    """Fly to goal while avoiding 10 static cylindrical obstacles."""

    # ------------------------------------------------------------------ #
    # Constants                                                            #
    # ------------------------------------------------------------------ #

    GOAL = np.array([4.0, 4.5, 3.0], dtype=np.float32)
    GOAL_RADIUS = 0.3
    HOVER_TIME_REQUIRED_SEC = 1.0    # was 50 steps, i.e. 1 s at the old 50 Hz

    NUM_OBSTACLES = 10
    OBS_RADIUS_RANGE = (0.3, 0.6)    # metres, sampled uniformly

    EPISODE_LEN_SEC = 30.0

    # arena bounds (Flightmare spawns near z=5 m)
    XY_BOUND = 8.0
    Z_MIN = 0.05
    Z_MAX = 12.0

    # reward (4-fix redesign)
    DIST_SCALE = 10.0
    GOAL_BONUS = 100.0
    NEAR_PENALTY = -1.0
    NEAR_DIST = 0.5
    COLLISION_PENALTY = -10.0
    VEL_TOWARD_GOAL_SCALE = 2.0
    CLEARANCE_BONUS = 0.5
    PROXIMITY_GOAL_SCALE = 3.0
    ALIVE_REWARD = 0.05
    TIME_PENALTY = -0.02

    _BASE_OBS_DIM = 12
    _SCENARIO_OBS_DIM = 28           # 3+1+20+4
    _TOTAL_OBS_DIM = _BASE_OBS_DIM + _SCENARIO_OBS_DIM  # 40

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self._TOTAL_OBS_DIM,), dtype=np.float32,
        )

        self._hover_steps_required: int = int(round(self.HOVER_TIME_REQUIRED_SEC / self.SIM_DT))

        self._step_count: int = 0
        self._hover_count: int = 0
        self._goal_reached: bool = False

        # obstacle state: positions (N,3) and radii (N,)
        self._obs_positions = np.zeros((self.NUM_OBSTACLES, 3), dtype=np.float32)
        self._obs_radii = np.zeros(self.NUM_OBSTACLES, dtype=np.float32)

        self._prev_goal_dist: float = 10.0

    # ------------------------------------------------------------------ #
    # Obstacle helpers                                                     #
    # ------------------------------------------------------------------ #

    def _reset_obstacles(self, rng: np.random.Generator) -> None:
        """Randomise obstacle positions each episode, with a start/goal keep-out.

        v6 fm S5/S6 keep-out 2026-09-25. This used to sample U(-3, 3)^2 with NO rejection, so a cylinder could land on the
        spawn or the goal: the null policy sat at a mean minimum clearance of 0.094 m and both
        algorithms learned to end the episode in 8-13 steps, because hovering inside the -2/step
        clearance band scored -377 against about 0 for leaving. cf rejects within 0.8 m of start and
        goal (obstacle_nav.py:117-133) and gym-pybullet enforces the same (ObstacleNavigationV5_env.py
        CLEAR_MARGIN 0.8); Flightmare did not. Same convention here, same 0.8 m, same far-away padding.
        """
        # self.GOAL directly, and NO getattr fallback: there is no GOAL_POSITION on this class, so a
        # hasattr branch would silently supply a literal. If GOAL ever disappears this should raise.
        start_xy = np.asarray((0.0, 0.0), dtype=np.float64)
        goal_xy = np.asarray(self.GOAL[:2], dtype=np.float64)
        radii_lo, radii_hi = self.OBS_RADIUS_RANGE
        pts, radii, tries = [], [], 0
        while len(pts) < self.NUM_OBSTACLES and tries < 500:
            tries += 1
            p_xy = rng.uniform(-3.0, 3.0, 2)
            if np.linalg.norm(p_xy - start_xy) < 0.8:
                continue
            if np.linalg.norm(p_xy - goal_xy) < 0.8:
                continue
            pts.append([float(p_xy[0]), float(p_xy[1]), 2.0])
            radii.append(float(rng.uniform(radii_lo, radii_hi)))
        while len(pts) < self.NUM_OBSTACLES:      # cf-style far-away padding
            pts.append([100.0, 100.0, 2.0])
            radii.append(float(radii_lo))
        self._obs_positions = np.array(pts, dtype=np.float32)
        self._obs_radii = np.array(radii, dtype=np.float32)

    def _obstacle_sensor(self, pos: np.ndarray) -> np.ndarray:
        """Return 20-D obstacle sensor: top-5 by dist, [rx,ry,rz,d] each."""
        rel = self._obs_positions - pos  # (N, 3)
        dists = np.linalg.norm(rel, axis=1)  # (N,)
        top5_idx = np.argsort(dists)[:5]
        feats = []
        for i in top5_idx:
            r = rel[i] / 10.0
            d = dists[i] / 10.0
            feats.extend([r[0], r[1], r[2], d])
        return np.array(feats, dtype=np.float32)  # 20D

    def _min_obstacle_dist(self, pos: np.ndarray) -> float:
        """Minimum distance from drone to any obstacle surface."""
        rel = self._obs_positions - pos
        dists = np.linalg.norm(rel[:, :2], axis=1) - self._obs_radii  # XY only (infinite cylinder)
        return float(np.min(dists))

    # ------------------------------------------------------------------ #
    # Obs extension                                                        #
    # ------------------------------------------------------------------ #

    def _extend_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        pos = raw_obs[0:3]
        vel = raw_obs[6:9]

        goal_rel = (self.GOAL - pos) / 10.0
        goal_dist = float(np.linalg.norm(self.GOAL - pos)) / 10.0

        obs_sensor = self._obstacle_sensor(pos)

        min_dist = self._min_obstacle_dist(pos)
        speed_norm = float(np.linalg.norm(vel)) / 3.0
        near_obs = 1.0 if min_dist < 0.8 else 0.0
        near_goal = 1.0 if float(np.linalg.norm(self.GOAL - pos)) < 0.5 else 0.0

        flight_state = np.array(
            [near_obs, near_goal, np.clip(speed_norm, 0.0, 2.0),
             np.clip(min_dist / 10.0, 0.0, 1.0)],
            dtype=np.float32,
        )

        extra = np.concatenate([
            goal_rel.astype(np.float32),
            [goal_dist],
            obs_sensor,
            flight_state,
        ])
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
        self._hover_count = 0
        self._goal_reached = False
        self._prev_goal_dist = float(np.linalg.norm(self.GOAL - raw_obs[0:3]))

        return self._extend_obs(raw_obs), info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw_obs, _base_rew, base_term, _, info = super().step(action)
        self._step_count += 1

        # NaN guard
        if np.any(np.isnan(raw_obs)):
            return (
                self._extend_obs(np.nan_to_num(raw_obs)),
                -5.0, True, False,
                {**info, "reason": "nan_state"},
            )

        pos = raw_obs[0:3]
        vel = raw_obs[6:9]

        goal_dist = float(np.linalg.norm(self.GOAL - pos))
        min_obs_dist = self._min_obstacle_dist(pos)

        # ---- reward (4-fix) ----
        reward = 0.0

        # 1. Distance improvement (primary dense signal, scale=10)
        dist_delta = self._prev_goal_dist - goal_dist
        reward += np.clip(dist_delta, -5.0, 5.0) * self.DIST_SCALE
        self._prev_goal_dist = goal_dist

        # 2. Near-obstacle penalty (flat -1.0)
        if min_obs_dist < self.NEAR_DIST:
            reward += self.NEAR_PENALTY

        # 3. Goal bonus (+100 on first arrival via hover)
        if goal_dist < self.GOAL_RADIUS:
            self._hover_count += 1
            reward += 2.0  # per-step hover reward
            if self._hover_count >= self._hover_steps_required and not self._goal_reached:
                self._goal_reached = True
                reward += self.GOAL_BONUS
        else:
            self._hover_count = 0

        # 4. Collision penalty (softened: -10, NO termination)
        collision = min_obs_dist < 0.0 or base_term
        # v6 fm S5/S6 keep-out 2026-09-25: LATCH the collision and publish it. ablation_eval.is_collision reads
        # info["collision"], which fm never set -- the penalty was live and the scorer blind. It reads
        # only the LAST step's info, and here a collision does NOT terminate, so an unlatched flag
        # would read False on every episode that touched a pillar and flew on.
        self._collided = bool(getattr(self, "_collided", False) or collision)
        info["collision"] = self._collided
        if collision:
            reward += self.COLLISION_PENALTY

        # 5. Velocity-toward-goal bonus
        vmag = float(np.linalg.norm(vel))
        if vmag > 0.1 and goal_dist > 0.1:
            goal_dir = (self.GOAL - pos) / goal_dist
            vel_dir = vel / vmag
            vel_align = float(np.dot(goal_dir, vel_dir))
            if vel_align > 0.3:
                reward += vel_align * self.VEL_TOWARD_GOAL_SCALE

        # 6. Clearance bonus (safe corridors while progressing)
        if min_obs_dist > 1.0 and dist_delta > 0:
            reward += self.CLEARANCE_BONUS

        # 7. Proximity bonus (ramp when close to goal)
        if goal_dist < 2.0:
            reward += (2.0 - goal_dist) * self.PROXIMITY_GOAL_SCALE

        # 8. Alive + time
        reward += self.ALIVE_REWARD + self.TIME_PENALTY

        reward = float(np.clip(reward, -200.0, 500.0))

        # ---- termination (4-fix: collision no longer terminates) ----
        terminated = False
        truncated = False

        oob = (
            abs(pos[0]) > self.XY_BOUND
            or abs(pos[1]) > self.XY_BOUND
            or pos[2] < self.Z_MIN
            or pos[2] > self.Z_MAX
            or self.tilt_from_obs(raw_obs) > self.MAX_TILT
        )

        if oob:
            terminated = True
            info["reason"] = "oob"

        if self._goal_reached:
            terminated = True
            info["reason"] = "goal_reached"

        if self._step_count * self.SIM_DT >= self.EPISODE_LEN_SEC:
            truncated = True
            info["reason"] = info.get("reason", "timeout")

        obs = self._extend_obs(raw_obs)
        info.update(
            goal_dist=goal_dist,
            min_obs_dist=min_obs_dist,
            hover_count=self._hover_count,
        )
        return obs, reward, terminated, truncated, info
