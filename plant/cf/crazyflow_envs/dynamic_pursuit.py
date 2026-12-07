"""
Dynamic Pursuit Environment (CrazyFlow) — Scenario S8
======================================================
Chase a moving target while avoiding 10 dynamic obstacles.

Target behaviour:
  - Moves at 0.3–0.8 m/s
  - Changes direction every 3–8 s (random interval)
  - Bounces off walls at XY = ±5 m

Dynamic obstacles (10 total):
  - 5 oscillating: center + amp * sin(freq * t + phase)
  - 5 circular:    center + r * [cos(w*t + phi), sin(w*t + phi), 0]

Obstacle-field randomization (harmonization fix, 2026-07-12):
  Originally the entire obstacle field was two hardcoded class constants
  (_OSC_DEFS / _CIRC_DEFS): every episode of every seed traced the identical
  10 trajectories, so a policy could memorize the field. Flightmare and
  IsaacLab re-draw obstacle centres AND motion parameters every episode —
  CrazyFlow's fixed field was an unharmonized confound in the S8 cross-sim
  comparison. Both the scalar env and the VecEnv now re-sample the full
  field per episode from the env's seeded RNG, mirroring Flightmare's
  _reset_obstacles() ranges (flightmare_gym/scenarios/dynamic_pursuit.py):
    oscillators: base xy ~ U(-4,4)^2, z ~ U(1,3), planar oscillation axis
                 (random XY unit vector, z-amplitude 0), amplitude ~
                 U(0.5,2.0), frequency ~ U(0.3,1.0) Hz (stored as rad/s =
                 2*pi*Hz because the update rule here is sin(freq*t+phase)
                 while fm uses sin(2*pi*freq*t + phase)), phase ~ U(0,2pi)
    orbiters:    centre xy ~ U(-3,3)^2, z ~ U(1,3), radius ~ U(0.8,2.5),
                 omega ~ U(0.4,1.2) rad/s, phase ~ U(0,2pi)
  The pre-fix fixed layout is retained (renamed *_FIXED_LEGACY) purely as
  documentation of what the original results were trained against.

Observation (55D):
  KIN(12):               pos(3) + rpy(3) + vel(3) + ang_vel(3)
  target_sensor(8):      rel_pos(3) + dist(1) + target_vel(3) + bearing(1)
  predicted_pos(3):      (target_pos + target_vel*1.0 - drone_pos) normalized
  moving_obs_sensor(20): top-5 obstacles [rel_pos(3)+dist(1)] x 5 = 20D
  danger(6):             6 nearest obstacle threat = exp(-dist * 2.0)
  flight_state(6):       catch_progress(1) + near_obs(1) + speed_norm(1) +
                         tgt_dist_norm(1) + vel_align_tgt(1) + ang_mag_norm(1)

Reward:
  - Pursuit shaping: distance improvement × 10
  - Velocity alignment toward target × 1.5
  - Catch bonus: +200 when target held within 0.5 m for 30 steps
  - Collision penalty: -50 (terminates)
  - Near-obstacle penalty: -1 per step within 0.4 m of obstacle surface
  - Alive: +0.05/step
  - Time penalty: -0.02/step
"""

import numpy as np
from gymnasium import spaces

from .base_env import CrazyFlowBaseEnv


# ---------------------------------------------------------------------------
# Per-episode obstacle-field sampling (mirrors Flightmare _reset_obstacles)
# ---------------------------------------------------------------------------

def _sample_osc_defs(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample (n, 8) oscillator rows (cx, cy, cz, ax, ay, az, freq, phase).

    Ranges mirror flightmare_gym/scenarios/dynamic_pursuit.py::_reset_obstacles.
    Oscillation is planar (az = 0), matching fm. freq is stored in rad/s
    (= 2*pi * fm's Hz value) because _update_dynamic_obstacles computes
    sin(freq * t + phase) whereas fm computes sin(2*pi*freq*t + phase).
    """
    cx = rng.uniform(-4.0, 4.0, n)
    cy = rng.uniform(-4.0, 4.0, n)
    cz = rng.uniform(1.0, 3.0, n)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)   # random XY oscillation axis
    amp = rng.uniform(0.5, 2.0, n)
    ax = amp * np.cos(theta)
    ay = amp * np.sin(theta)
    az = np.zeros(n)                           # planar, matching fm
    freq = 2.0 * np.pi * rng.uniform(0.3, 1.0, n)   # fm Hz -> rad/s
    phase = rng.uniform(0.0, 2.0 * np.pi, n)
    return np.stack([cx, cy, cz, ax, ay, az, freq, phase], axis=1)


def _sample_circ_defs(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample (n, 6) orbiter rows (cx, cy, cz, r, omega, phi).

    Ranges mirror flightmare_gym/scenarios/dynamic_pursuit.py::_reset_obstacles
    (fm's angle update is phase + omega*t, same convention as here).
    """
    cx = rng.uniform(-3.0, 3.0, n)
    cy = rng.uniform(-3.0, 3.0, n)
    cz = rng.uniform(1.0, 3.0, n)
    r = rng.uniform(0.8, 2.5, n)
    omega = rng.uniform(0.4, 1.2, n)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    return np.stack([cx, cy, cz, r, omega, phi], axis=1)


class DynamicPursuitEnv(CrazyFlowBaseEnv):
    """Chase a moving target while avoiding 10 dynamic obstacles."""

    EPISODE_LEN_SEC = 40.0

    # Target parameters
    TARGET_SPEED_MIN = 0.3
    TARGET_SPEED_MAX = 0.8
    TARGET_XY_BOUND = 5.0
    DIR_CHANGE_MIN_SEC = 3.0
    DIR_CHANGE_MAX_SEC = 8.0

    # Catch criteria
    CATCH_RADIUS = 0.5
    CATCH_STEPS_REQUIRED = 30

    # Number of dynamic obstacles of each motion type
    N_OSC = 5
    N_CIRC = 5

    # PRE-FIX FIXED LAYOUT — documentation only, no longer consumed.
    # Until 2026-07-12 these class constants WERE the obstacle field: every
    # episode traced these identical 10 trajectories (see module docstring).
    # The live field is self._osc_defs / self._circ_defs, re-sampled per
    # episode in _on_reset() via _sample_osc_defs / _sample_circ_defs.
    # Oscillating 5: (cx, cy, cz, ax, ay, az, freq, phase)
    _OSC_DEFS_FIXED_LEGACY = [
        (2.0, 2.0, 1.0, 1.5, 0.0, 0.0, 0.8, 0.0),
        (-2.0, 3.0, 1.5, 0.0, 1.2, 0.0, 0.6, 1.0),
        (0.0, -2.0, 1.2, 1.0, 0.5, 0.0, 1.0, 2.0),
        (3.0, -1.0, 0.8, 0.0, 1.0, 0.3, 0.7, 0.5),
        (-1.0, 4.0, 1.8, 0.8, 0.0, 0.2, 0.9, 1.5),
    ]
    # Circular 5: (cx, cy, cz, r, omega, phi)
    _CIRC_DEFS_FIXED_LEGACY = [
        (1.0, 1.0, 1.0, 1.5, 0.5, 0.0),
        (-1.5, -1.5, 1.5, 1.2, -0.4, 1.0),
        (2.5, 2.5, 0.8, 1.8, 0.6, 2.0),
        (-3.0, 1.0, 1.2, 1.0, 0.8, 0.5),
        (0.0, 3.5, 2.0, 1.4, -0.7, 1.5),
    ]
    OBS_RADIUS = 0.3   # collision radius for all moving obstacles

    N_OBS_IN_SENSOR = 5
    N_DANGER = 6

    # Normalization
    DIST_SCALE = 10.0
    VEL_SCALE = 3.0

    # Reward
    PURSUIT_WEIGHT = 10.0
    VEL_ALIGN_WEIGHT = 1.5
    CATCH_BONUS = 200.0
    COLLISION_PENALTY = -50.0
    NEAR_PENALTY = -1.0
    NEAR_THRESHOLD = 0.4
    ALIVE_REWARD = 0.05
    TIME_PENALTY = -0.02

    # Boundaries
    XY_BOUND = 7.0
    Z_MIN = 0.05
    Z_MAX = 5.0
    MAX_TILT = 1.2

    def __init__(self, **kwargs):
        kwargs.setdefault("episode_len_sec", self.EPISODE_LEN_SEC)
        super().__init__(**kwargs)
        # Target state
        self._target_pos = np.array([2.0, 0.0, 1.5], dtype=np.float64)
        self._target_vel = np.zeros(3, dtype=np.float64)
        self._target_speed = 0.5
        self._dir_change_steps = 0
        self._dir_change_interval = int(5.0 * self.CTRL_FREQ)
        # Obstacle current positions (updated each step)
        self._dyn_obs_positions = np.zeros((10, 3), dtype=np.float64)
        # Live obstacle field — re-sampled per episode in _on_reset().
        # Seeded with the legacy fixed layout only so the attributes exist
        # before the first reset(); every reset overwrites them.
        self._osc_defs = np.array(self._OSC_DEFS_FIXED_LEGACY, dtype=np.float64)
        self._circ_defs = np.array(self._CIRC_DEFS_FIXED_LEGACY, dtype=np.float64)
        # Tracking
        self.catch_steps = 0
        self._collision_occurred = False
        self._caught = False
        self.prev_tgt_dist = 5.0

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------

    def _observation_space(self) -> spaces.Space:
        # 12 + 8 + 3 + 20 + 6 + 6 = 55
        return spaces.Box(low=-np.inf, high=np.inf, shape=(55,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Dynamic obstacle positions
    # ------------------------------------------------------------------

    def _update_dynamic_obstacles(self, t: float):
        """Recompute all 10 obstacle positions at simulation time t."""
        for i, (cx, cy, cz, ax, ay, az, freq, phase) in enumerate(self._osc_defs):
            s = np.sin(freq * t + phase)
            self._dyn_obs_positions[i] = [cx + ax * s, cy + ay * s, cz + az * s]
        n_osc = len(self._osc_defs)
        for j, (cx, cy, cz, r, omega, phi) in enumerate(self._circ_defs):
            angle = omega * t + phi
            self._dyn_obs_positions[n_osc + j] = [cx + r * np.cos(angle),
                                                   cy + r * np.sin(angle),
                                                   cz]

    def _obs_surface_dists(self, pos: np.ndarray) -> np.ndarray:
        """Euclidean distance from drone to each moving obstacle surface."""
        d3d = np.linalg.norm(self._dyn_obs_positions - pos, axis=1)
        return d3d - self.OBS_RADIUS

    def _min_obstacle_dist(self, pos: np.ndarray) -> float:
        return float(np.min(self._obs_surface_dists(pos)))

    def _is_collision(self, pos: np.ndarray) -> bool:
        return self._min_obstacle_dist(pos) < 0.0

    # ------------------------------------------------------------------
    # Target update
    # ------------------------------------------------------------------

    def _update_target(self):
        """Advance target position by one control step, including bounces."""
        dt = 1.0 / self.CTRL_FREQ
        self._dir_change_steps -= 1
        if self._dir_change_steps <= 0:
            # New random direction. self.np_random (not the global np.random) so the
            # pursued target's whole trajectory replays from the seed passed to reset() --
            # the obstacle field below already draws from it, and the target is the larger
            # source of episode-to-episode variation of the two.
            angle = self.np_random.uniform(0, 2 * np.pi)
            self._target_speed = self.np_random.uniform(self.TARGET_SPEED_MIN, self.TARGET_SPEED_MAX)
            self._target_vel = np.array([
                np.cos(angle) * self._target_speed,
                np.sin(angle) * self._target_speed,
                0.0,
            ])
            interval_sec = self.np_random.uniform(self.DIR_CHANGE_MIN_SEC, self.DIR_CHANGE_MAX_SEC)
            self._dir_change_steps = int(interval_sec * self.CTRL_FREQ)
        # Move
        self._target_pos = self._target_pos + self._target_vel * dt
        # Bounce off XY walls
        for ax in range(2):
            if self._target_pos[ax] > self.TARGET_XY_BOUND:
                self._target_pos[ax] = self.TARGET_XY_BOUND
                self._target_vel[ax] *= -1
            elif self._target_pos[ax] < -self.TARGET_XY_BOUND:
                self._target_pos[ax] = -self.TARGET_XY_BOUND
                self._target_vel[ax] *= -1
        # Keep Z fixed
        self._target_pos[2] = np.clip(self._target_pos[2], 0.3, 3.0)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _compute_obs(self) -> np.ndarray:
        pos = self._get_pos()
        rpy = self._get_rpy()
        vel = self._get_vel()
        ang_vel = self._get_ang_vel()
        t = self.step_count / float(self.CTRL_FREQ)

        # Update dynamics
        self._update_dynamic_obstacles(t)
        self._update_target()

        # --- KIN (12) ---
        kin = np.concatenate([pos, rpy, vel, ang_vel])

        # --- target_sensor (8) ---
        tgt_rel = self._target_pos - pos
        tgt_dist = float(np.linalg.norm(tgt_rel))
        tgt_rel_norm = tgt_rel / (tgt_dist + 1e-6)
        tgt_dist_norm = np.clip(tgt_dist / self.DIST_SCALE, 0.0, 1.0)
        tgt_vel_norm = self._target_vel / (self.VEL_SCALE + 1e-6)
        # Bearing: angle between drone forward (+Y) projection and target direction in XY
        bearing_raw = float(np.arctan2(tgt_rel[1], tgt_rel[0]))
        bearing_norm = bearing_raw / np.pi  # normalize to [-1, 1]
        target_sensor = np.concatenate([
            tgt_rel_norm,        # (3)
            [tgt_dist_norm],     # (1)
            tgt_vel_norm,        # (3)
            [bearing_norm],      # (1)
        ])  # 8D

        # --- predicted_pos (3) ---
        predicted = (self._target_pos + self._target_vel * 1.0) - pos
        pred_dist = float(np.linalg.norm(predicted))
        predicted_norm = predicted / (pred_dist + 1e-6)  # 3D

        # --- moving_obs_sensor (20): top-5 by distance ---
        surf_dists = self._obs_surface_dists(pos)
        sort_idx = np.argsort(surf_dists)[:self.N_OBS_IN_SENSOR]
        obs_feats = []
        for i in sort_idx:
            rel = self._dyn_obs_positions[i] - pos
            d3d = float(np.linalg.norm(rel))
            rel_n = rel / (d3d + 1e-6)
            d_n = np.clip(d3d / self.DIST_SCALE, 0.0, 1.0)
            obs_feats.extend([rel_n[0], rel_n[1], rel_n[2], d_n])
        while len(obs_feats) < self.N_OBS_IN_SENSOR * 4:
            obs_feats.extend([0.0, 0.0, 0.0, 1.0])
        moving_obs_sensor = np.array(obs_feats[:self.N_OBS_IN_SENSOR * 4])  # 20D

        # --- danger (6): 6 nearest threat = exp(-dist * 2.0) ---
        nearest6 = np.sort(surf_dists)[:self.N_DANGER]
        # Pad with large dist if fewer than 6 obstacles
        if len(nearest6) < self.N_DANGER:
            nearest6 = np.concatenate([nearest6, np.full(self.N_DANGER - len(nearest6), 10.0)])
        danger = np.exp(-np.clip(nearest6, 0.0, 10.0) * 2.0)  # 6D

        # --- flight_state (6) ---
        vel_mag = float(np.linalg.norm(vel))
        ang_mag = float(np.linalg.norm(ang_vel))
        catch_progress = np.clip(self.catch_steps / self.CATCH_STEPS_REQUIRED, 0.0, 1.0)
        min_obs_dist = self._min_obstacle_dist(pos)
        near_obs = float(min_obs_dist < self.NEAR_THRESHOLD)
        speed_norm = np.clip(vel_mag / self.VEL_SCALE, 0.0, 1.0)
        tgt_dist_n = np.clip(tgt_dist / self.DIST_SCALE, 0.0, 1.0)
        vel_align_tgt = float(np.dot(tgt_rel_norm, vel / (vel_mag + 1e-6))) if vel_mag > 1e-6 else 0.0
        ang_mag_norm = np.clip(ang_mag / (2 * np.pi), 0.0, 1.0)
        flight_state = np.array([
            catch_progress,
            near_obs,
            speed_norm,
            tgt_dist_n,
            vel_align_tgt,
            ang_mag_norm,
        ])  # 6D

        obs = np.concatenate([kin, target_sensor, predicted_norm, moving_obs_sensor, danger, flight_state])
        assert obs.shape == (55,), f"Expected 55D obs, got {obs.shape[0]}D"
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        pos = self._get_pos()
        vel = self._get_vel()

        reward = 0.0

        # 1. Distance improvement to target (pursuit shaping)
        tgt_rel = self._target_pos - pos
        tgt_dist = float(np.linalg.norm(tgt_rel))
        dist_improvement = self.prev_tgt_dist - tgt_dist
        reward += float(np.clip(dist_improvement * self.PURSUIT_WEIGHT, -30.0, 30.0))
        self.prev_tgt_dist = tgt_dist

        # 2. Velocity alignment toward target
        vel_mag = float(np.linalg.norm(vel))
        if vel_mag > 0.1 and tgt_dist > 0.1:
            tgt_dir = tgt_rel / tgt_dist
            vel_dir = vel / vel_mag
            align = float(np.clip(np.dot(tgt_dir, vel_dir), -1.0, 1.0))
            reward += align * self.VEL_ALIGN_WEIGHT

        # 3. Catch bonus
        if tgt_dist < self.CATCH_RADIUS:
            self.catch_steps += 1
            if self.catch_steps >= self.CATCH_STEPS_REQUIRED:
                reward += self.CATCH_BONUS
                self._caught = True
        else:
            self.catch_steps = max(0, self.catch_steps - 1)

        # 4. Obstacle penalties
        min_dist = self._min_obstacle_dist(pos)
        if min_dist < self.NEAR_THRESHOLD:
            reward += self.NEAR_PENALTY
        if self._is_collision(pos):
            reward += self.COLLISION_PENALTY
            self._collision_occurred = True

        # 5. Alive + time
        reward += self.ALIVE_REWARD
        reward += self.TIME_PENALTY

        return float(np.clip(reward, -200.0, 600.0))

    # ------------------------------------------------------------------
    # Termination / Truncation
    # ------------------------------------------------------------------

    def _compute_terminated(self) -> bool:
        if self._collision_occurred:
            return True
        if self._caught:
            return True
        return False

    def _compute_truncated(self) -> bool:
        if self._out_of_bounds():
            return True
        if self._time_limit_reached():
            return True
        return False

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def _compute_info(self) -> dict:
        pos = self._get_pos()
        tgt_dist = float(np.linalg.norm(self._target_pos - pos))
        return {
            "target_dist": tgt_dist,
            "catch_steps": self.catch_steps,
            "catch_progress": self.catch_steps / max(1, self.CATCH_STEPS_REQUIRED),
            "min_obs_dist": float(self._min_obstacle_dist(pos)),
            "collision": self._collision_occurred,
            "caught": self._caught,
        }

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _on_reset(self):
        # Randomize target start position (seeded generator -- see _update_target)
        self._target_pos = np.array([
            self.np_random.uniform(-3.0, 3.0),
            self.np_random.uniform(-3.0, 3.0),
            self.np_random.uniform(0.5, 2.5),
        ], dtype=np.float64)
        # Randomize initial velocity direction
        angle = self.np_random.uniform(0, 2 * np.pi)
        self._target_speed = self.np_random.uniform(self.TARGET_SPEED_MIN, self.TARGET_SPEED_MAX)
        self._target_vel = np.array([
            np.cos(angle) * self._target_speed,
            np.sin(angle) * self._target_speed,
            0.0,
        ], dtype=np.float64)
        interval_sec = self.np_random.uniform(self.DIR_CHANGE_MIN_SEC, self.DIR_CHANGE_MAX_SEC)
        self._dir_change_steps = int(interval_sec * self.CTRL_FREQ)
        # Re-sample the entire obstacle field per episode (fm-mirrored ranges;
        # see module docstring). Uses the env's seeded RNG (gym.Env.np_random,
        # seeded by reset(seed=...)) so the field is seed-reproducible.
        self._osc_defs = _sample_osc_defs(self.np_random, self.N_OSC)
        self._circ_defs = _sample_circ_defs(self.np_random, self.N_CIRC)
        # Initialize dynamic obstacles at t=0
        self._update_dynamic_obstacles(0.0)
        # Tracking
        self.catch_steps = 0
        self._collision_occurred = False
        self._caught = False
        self.prev_tgt_dist = float(np.linalg.norm(self._target_pos - self._initial_pos))


# ---------------------------------------------------------------------------
# Vectorized VecEnv
# ---------------------------------------------------------------------------

from .vec_env import CrazyFlowVecEnv  # noqa: E402


class DynamicPursuitVecEnv(CrazyFlowVecEnv):
    """Vectorized DynamicPursuitEnv — per-env targets AND per-env randomized obstacles.

    Until 2026-07-12 all envs shared the single fixed obstacle field
    (_OSC_DEFS_FIXED_LEGACY / _CIRC_DEFS_FIXED_LEGACY on the scalar class),
    identical in every episode — the memorization confound described in the
    module docstring. Each env now carries its own obstacle field, re-sampled
    from self._rng on every (auto-)reset with the fm-mirrored ranges of
    _sample_osc_defs / _sample_circ_defs."""

    EPISODE_LEN_SEC = 40.0

    TARGET_SPEED_MIN   = 0.3
    TARGET_SPEED_MAX   = 0.8
    TARGET_XY_BOUND    = 5.0
    DIR_CHANGE_MIN_SEC = 3.0
    DIR_CHANGE_MAX_SEC = 8.0
    CATCH_RADIUS       = 0.5
    CATCH_STEPS_REQUIRED = 30
    OBS_RADIUS         = 0.3
    N_OBS_IN_SENSOR    = 5
    N_DANGER           = 6
    DIST_SCALE         = 10.0
    VEL_SCALE          = 3.0
    _INIT_POS = np.array([0.0, 0.0, 0.5], dtype=np.float32)

    # Pre-fix fixed obstacle field: see DynamicPursuitEnv._OSC_DEFS_FIXED_LEGACY
    # / _CIRC_DEFS_FIXED_LEGACY. The live per-env field is self._osc_defs
    # (n_envs, 5, 8) / self._circ_defs (n_envs, 5, 6), re-sampled per episode.
    _N_OSC  = 5
    _N_CIRC = 5
    _N_DYN_OBS = 10  # 5 osc + 5 circ

    def __init__(self, n_envs: int = 64):
        self._rng = np.random.default_rng(seed=3)
        # Per-env target state
        self._target_pos         = np.zeros((n_envs, 3), dtype=np.float32)
        self._target_vel         = np.zeros((n_envs, 3), dtype=np.float32)
        self._target_speeds      = np.full(n_envs, 0.5, dtype=np.float32)
        self._dir_change_steps   = np.zeros(n_envs, dtype=np.int32)
        self._dir_change_interval = np.zeros(n_envs, dtype=np.int32)
        # Per-env obstacle positions shape (n_envs, N_DYN_OBS, 3) — updated per step
        self._dyn_obs_positions  = np.zeros((n_envs, self._N_DYN_OBS, 3), dtype=np.float32)
        # Per-env obstacle field parameters — re-sampled on every (auto-)reset
        self._osc_defs           = np.zeros((n_envs, self._N_OSC, 8), dtype=np.float64)
        self._circ_defs          = np.zeros((n_envs, self._N_CIRC, 6), dtype=np.float64)
        # Per-env tracking
        self._catch_steps        = np.zeros(n_envs, dtype=np.int32)
        self._collision          = np.zeros(n_envs, dtype=bool)
        self._caught             = np.zeros(n_envs, dtype=bool)
        self._prev_tgt_dist      = np.full(n_envs, 5.0, dtype=np.float32)
        # Per-env continuous time (seconds, incremented by 1/CTRL_FREQ per step)
        self._env_times          = np.zeros(n_envs, dtype=np.float32)
        super().__init__(DynamicPursuitEnv, n_envs)

    def _update_dynamic_obstacles_all(self):
        """Vectorized update of obstacle positions for all envs using per-env time.

        Reads the per-env obstacle field (self._osc_defs / self._circ_defs)
        re-sampled at each reset — not the legacy shared constants."""
        t = self._env_times[:, None].astype(np.float64)  # (n, 1)

        # Oscillating obstacles (n, 5, 8): (cx, cy, cz, ax, ay, az, freq, phase)
        o = self._osc_defs
        s = np.sin(o[:, :, 6] * t + o[:, :, 7])  # (n, 5)
        self._dyn_obs_positions[:, :self._N_OSC, 0] = o[:, :, 0] + o[:, :, 3] * s
        self._dyn_obs_positions[:, :self._N_OSC, 1] = o[:, :, 1] + o[:, :, 4] * s
        self._dyn_obs_positions[:, :self._N_OSC, 2] = o[:, :, 2] + o[:, :, 5] * s

        # Circular obstacles (n, 5, 6): (cx, cy, cz, r, omega, phi)
        c = self._circ_defs
        angle = c[:, :, 4] * t + c[:, :, 5]  # (n, 5)
        self._dyn_obs_positions[:, self._N_OSC:, 0] = c[:, :, 0] + c[:, :, 3] * np.cos(angle)
        self._dyn_obs_positions[:, self._N_OSC:, 1] = c[:, :, 1] + c[:, :, 3] * np.sin(angle)
        self._dyn_obs_positions[:, self._N_OSC:, 2] = c[:, :, 2]

    def _resample_obstacles_for_indices(self, indices):
        """Re-draw the full obstacle field for the given env indices.

        fm-mirrored ranges (see _sample_osc_defs / _sample_circ_defs); uses
        the env's seeded generator self._rng, same convention as the target
        randomization, so fields are seed-reproducible and differ per episode."""
        m = len(indices)
        self._osc_defs[indices] = _sample_osc_defs(
            self._rng, m * self._N_OSC).reshape(m, self._N_OSC, 8)
        self._circ_defs[indices] = _sample_circ_defs(
            self._rng, m * self._N_CIRC).reshape(m, self._N_CIRC, 6)

    def _update_targets_all(self):
        """Advance target position for each env by dt=1/CTRL_FREQ."""
        dt = 1.0 / self.CTRL_FREQ
        # Decrement direction change counters
        self._dir_change_steps -= 1
        change_mask = self._dir_change_steps <= 0

        if np.any(change_mask):
            n_change = np.sum(change_mask)
            angles   = self._rng.uniform(0, 2 * np.pi, size=n_change).astype(np.float32)
            speeds   = self._rng.uniform(
                self.TARGET_SPEED_MIN, self.TARGET_SPEED_MAX, size=n_change
            ).astype(np.float32)
            intervals = self._rng.uniform(
                self.DIR_CHANGE_MIN_SEC, self.DIR_CHANGE_MAX_SEC, size=n_change
            )
            self._target_speeds[change_mask]       = speeds
            self._target_vel[change_mask, 0]        = np.cos(angles) * speeds
            self._target_vel[change_mask, 1]        = np.sin(angles) * speeds
            self._target_vel[change_mask, 2]        = 0.0
            self._dir_change_steps[change_mask]     = (intervals * self.CTRL_FREQ).astype(np.int32)

        # Advance positions
        self._target_pos += self._target_vel * dt

        # Bounce off XY walls
        for ax in range(2):
            over  = self._target_pos[:, ax] >  self.TARGET_XY_BOUND
            under = self._target_pos[:, ax] < -self.TARGET_XY_BOUND
            self._target_pos[:, ax]  = np.clip(
                self._target_pos[:, ax], -self.TARGET_XY_BOUND, self.TARGET_XY_BOUND
            )
            self._target_vel[:, ax] *= np.where(over | under, -1.0, 1.0)

        # Keep Z fixed
        self._target_pos[:, 2] = np.clip(self._target_pos[:, 2], 0.3, 3.0)

    def _obs_surface_dists_all(self, pos: np.ndarray) -> np.ndarray:
        """(n, N_DYN_OBS): Euclidean distance from drone to each obstacle surface."""
        # pos: (n, 3), dyn_obs: (n, N_DYN_OBS, 3)
        d3d = np.linalg.norm(
            self._dyn_obs_positions - pos[:, None, :], axis=2
        )  # (n, N_DYN_OBS)
        return d3d - self.OBS_RADIUS

    def _observation_space(self):
        # 12 + 8 + 3 + 20 + 6 + 6 = 55
        return spaces.Box(low=-np.inf, high=np.inf, shape=(55,), dtype=np.float32)

    def _update_dynamics(self, pos, rpy, vel, ang_vel):
        """Update targets and obstacles BEFORE reward/obs computation (per-step hook)."""
        self._env_times += 1.0 / self.CTRL_FREQ
        self._update_dynamic_obstacles_all()
        self._update_targets_all()

    def _compute_obs_all(self, pos, rpy, vel, ang_vel):
        n  = self.n_envs
        DS = self.DIST_SCALE
        VS = self.VEL_SCALE

        # Dynamics already updated by _update_dynamics() hook in step_wait()
        # KIN (12)
        kin = np.concatenate([pos, rpy, vel, ang_vel], axis=1)

        # target_sensor (8)
        tgt_rel  = self._target_pos - pos                                   # (n, 3)
        tgt_dist = np.linalg.norm(tgt_rel, axis=1)                         # (n,)
        tgt_rel_n = tgt_rel / (tgt_dist[:, None] + 1e-6)
        tgt_dist_n = np.clip(tgt_dist / DS, 0.0, 1.0)
        tgt_vel_n  = self._target_vel / (VS + 1e-6)
        bearing    = np.arctan2(tgt_rel[:, 1], tgt_rel[:, 0]) / np.pi
        target_sensor = np.concatenate([
            tgt_rel_n,
            tgt_dist_n[:, None],
            tgt_vel_n,
            bearing[:, None],
        ], axis=1)  # (n, 8)

        # predicted_pos (3)
        predicted  = (self._target_pos + self._target_vel * 1.0) - pos
        pred_dist  = np.linalg.norm(predicted, axis=1, keepdims=True)
        predicted_n = predicted / (pred_dist + 1e-6)  # (n, 3)

        # moving_obs_sensor (20): top-5
        surf_dists = self._obs_surface_dists_all(pos)     # (n, N_DYN_OBS)
        sort_idx   = np.argsort(surf_dists, axis=1)[:, :self.N_OBS_IN_SENSOR]
        obs_feats  = np.zeros((n, self.N_OBS_IN_SENSOR * 4), dtype=np.float32)
        for k in range(self.N_OBS_IN_SENSOR):
            env_idx = np.arange(n)
            obs_i   = sort_idx[:, k]
            rel_3d  = self._dyn_obs_positions[env_idx, obs_i] - pos
            dist3d  = np.linalg.norm(rel_3d, axis=1, keepdims=True)
            rel_n   = rel_3d / (dist3d + 1e-6)
            dist_n  = np.clip(dist3d / DS, 0.0, 1.0)
            obs_feats[:, k*4:(k+1)*4] = np.concatenate([rel_n, dist_n], axis=1)

        # danger (6): 6 nearest threat = exp(-surf_dist * 2)
        nearest6 = np.sort(surf_dists, axis=1)[:, :self.N_DANGER]
        danger   = np.exp(-np.clip(nearest6, 0.0, 10.0) * 2.0)  # (n, 6)

        # flight_state (6)
        vel_mag     = np.linalg.norm(vel, axis=1)
        ang_mag     = np.linalg.norm(ang_vel, axis=1)
        catch_prog  = np.clip(self._catch_steps / self.CATCH_STEPS_REQUIRED, 0.0, 1.0)
        min_obs_dist = np.min(surf_dists, axis=1)
        near_obs    = (min_obs_dist < 0.4).astype(np.float32)
        speed_n     = np.clip(vel_mag / VS, 0.0, 1.0)
        tgt_dist_n2 = np.clip(tgt_dist / DS, 0.0, 1.0)
        vel_dir     = vel / (vel_mag[:, None] + 1e-6)
        vel_align_tgt = np.sum(tgt_rel_n * vel_dir, axis=1)
        ang_mag_n   = np.clip(ang_mag / (2 * np.pi), 0.0, 1.0)
        flight_state = np.stack([
            catch_prog, near_obs, speed_n, tgt_dist_n2, vel_align_tgt, ang_mag_n
        ], axis=1)  # (n, 6)

        obs = np.concatenate([kin, target_sensor, predicted_n, obs_feats, danger, flight_state], axis=1)
        return obs.astype(np.float32)

    def _compute_reward_all(self, pos, rpy, vel, ang_vel):
        n = self.n_envs
        reward = np.zeros(n, dtype=np.float32)

        # 1. Distance improvement to target
        tgt_rel  = self._target_pos - pos
        tgt_dist = np.linalg.norm(tgt_rel, axis=1)
        dist_imp = np.clip((self._prev_tgt_dist - tgt_dist) * 10.0, -30.0, 30.0)
        reward  += dist_imp
        self._prev_tgt_dist = tgt_dist.copy()

        # 2. Velocity alignment toward target
        vel_mag   = np.linalg.norm(vel, axis=1)
        tgt_dir   = tgt_rel / (tgt_dist[:, None] + 1e-6)
        vel_dir   = vel / (vel_mag[:, None] + 1e-6)
        align     = np.clip(np.sum(tgt_dir * vel_dir, axis=1), -1.0, 1.0)
        reward   += np.where((vel_mag > 0.1) & (tgt_dist > 0.1), align * 1.5, 0.0)

        # 3. Catch bonus
        at_target = tgt_dist < self.CATCH_RADIUS
        self._catch_steps = np.where(
            at_target, self._catch_steps + 1, np.maximum(0, self._catch_steps - 1)
        )
        caught_now = at_target & ~self._caught & (self._catch_steps >= self.CATCH_STEPS_REQUIRED)
        self._caught |= caught_now
        reward += caught_now.astype(np.float32) * 200.0

        # 4. Obstacle penalties
        surf_dists = self._obs_surface_dists_all(pos)
        min_dist   = np.min(surf_dists, axis=1)
        reward    -= (min_dist < 0.4).astype(np.float32) * 1.0
        collision  = min_dist < 0.0
        reward    -= collision.astype(np.float32) * 50.0
        self._collision |= collision

        # 5. Alive + time
        reward += 0.05 - 0.02

        return np.clip(reward, -200.0, 600.0).astype(np.float32)

    def _compute_terminated_all(self, pos, rpy, vel, ang_vel):
        return self._collision | self._caught

    def _initialize_targets_for_indices(self, indices):
        """Randomize target start state for specific env indices."""
        n = len(indices)
        tx = self._rng.uniform(-3.0, 3.0, size=n).astype(np.float32)
        ty = self._rng.uniform(-3.0, 3.0, size=n).astype(np.float32)
        tz = self._rng.uniform(0.5, 2.5, size=n).astype(np.float32)
        self._target_pos[indices] = np.stack([tx, ty, tz], axis=1)

        angles  = self._rng.uniform(0, 2 * np.pi, size=n).astype(np.float32)
        speeds  = self._rng.uniform(
            self.TARGET_SPEED_MIN, self.TARGET_SPEED_MAX, size=n
        ).astype(np.float32)
        self._target_speeds[indices]   = speeds
        self._target_vel[indices, 0]   = np.cos(angles) * speeds
        self._target_vel[indices, 1]   = np.sin(angles) * speeds
        self._target_vel[indices, 2]   = 0.0
        intervals = self._rng.uniform(
            self.DIR_CHANGE_MIN_SEC, self.DIR_CHANGE_MAX_SEC, size=n
        )
        self._dir_change_steps[indices] = (intervals * self.CTRL_FREQ).astype(np.int32)

    def _on_reset_all(self):
        indices = np.arange(self.n_envs)
        self._initialize_targets_for_indices(indices)
        self._resample_obstacles_for_indices(indices)
        self._env_times[:]    = 0.0
        self._update_dynamic_obstacles_all()
        self._catch_steps[:]  = 0
        self._collision[:]    = False
        self._caught[:]       = False
        self._prev_tgt_dist[:] = np.linalg.norm(
            self._target_pos - self._INIT_POS, axis=1
        ).astype(np.float32)

    def _on_reset_indices(self, indices):
        self._initialize_targets_for_indices(indices)
        self._resample_obstacles_for_indices(indices)
        self._env_times[indices]      = 0.0
        # Recompute positions so the first post-reset observation reflects the
        # NEW field at t=0 (idempotent for non-reset envs at their current t).
        self._update_dynamic_obstacles_all()
        self._catch_steps[indices]    = 0
        self._collision[indices]      = False
        self._caught[indices]         = False
        self._prev_tgt_dist[indices]  = np.linalg.norm(
            self._target_pos[indices] - self._INIT_POS, axis=1
        ).astype(np.float32)
