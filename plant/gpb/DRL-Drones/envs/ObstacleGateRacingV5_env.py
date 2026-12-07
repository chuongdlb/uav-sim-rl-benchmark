"""Canonical-geometry Obstacle Gate Racing variants for the v5-extension campaign (S6).

Convergence edits (majority / minimal-edit; gpb is the pre-registered S6 outlier —
cf/fm/IsaacLab-ext already share the S4 zigzag layout):

  1. Gates -> S4 zigzag [1.2,1,0.5] / [-1.5,3.2,0.5] / [1.8,5.8,0.5] / [-2.0,8.5,0.5]
     (native gpb used its own wide corridor at z=0.35).
  2. Gate opening half-width 0.50 -> 0.60 and z-band [0.10,0.60] -> [0.10,1.10]
     (~= gate z 0.5 +- 0.6, the cf/fm/il convention).
  3. Start [0,0,0.35] -> [0,0,0.5] (matches gate altitude, cf/il convention).
  4. 15 fixed r=0.08 cylinders -> 15 cylinders randomized PER EPISODE in cf's
     region x ~ U(-4,4), y ~ U(-1,10), with cf's >=1.0 m centre rejection around
     start and every gate. (fm clusters obstacles near gates, il-ext samples
     [-3,5]^2 -- placement region is a documented residual, as in S5.)
  5. OBSTACLE_RADIUS 0.08 -> 0.3 (canonical midpoint of cf/fm/il's U(0.2,0.4);
     kept scalar so gpb's native 15-D obstacle sensor stays self-consistent --
     per-obstacle random radii are a documented residual, S5 precedent).
  6. OBSTACLE_HEIGHT 2.0 -> 6.0: effectively infinite for the z<=3.0 envelope
     (cf/fm/il use infinite-cylinder XY collision semantics; S5 precedent).
  7. RANDOM_START_GATE_PROB 0.5 -> 0.0: no start-gate curriculum in the
     harmonized campaign (curriculum is a proven artifact source, gpb-S1).

Reward constants are inherited but irrelevant: the campaign wraps these envs in
HarmonizedReward, which replaces the returned reward entirely.
Native files untouched (they back the native RQ1/RQ2 matrix)."""
import numpy as np

from envs.ObstacleGateRacingPPO_env import ObstacleGateRacingAviary
from envs.ObstacleGateRacingTD3_env import ObstacleGateRacingTD3Aviary


class _CanonicalObstacleGateMixin:
    GATE_POSITIONS = [
        np.array([1.2, 1.0, 0.5]),
        np.array([-1.5, 3.2, 0.5]),
        np.array([1.8, 5.8, 0.5]),
        np.array([-2.0, 8.5, 0.5]),
    ]
    GATE_OPENING_HALF_WIDTH = 0.60
    GATE_OPENING_Z_MIN = 0.10
    GATE_OPENING_Z_MAX = 1.10
    RANDOM_START_GATE_PROB = 0.0

    OBSTACLE_RADIUS = 0.3
    OBSTACLE_HEIGHT = 6.0
    NUM_OBSTACLES = 15
    OBS_X_RANGE = (-4.0, 4.0)
    OBS_Y_RANGE = (-1.0, 10.0)
    CLEAR_MARGIN = 1.0      # centre rejection radius around start + gates (cf convention)

    def __init__(self, *args, **kwargs):
        if kwargs.get("initial_xyzs") is None:
            kwargs["initial_xyzs"] = np.array([[0.0, 0.0, 0.5]])
        super().__init__(*args, **kwargs)

    def reset(self, seed=None, options=None):
        # BaseAviary.reset() accepts a seed and drops it on the floor -- its body carries a
        # literal "TODO : initialize random number generator with seed" -- so the field
        # sampled below came from OS entropy and NO seed could reproduce it. Keep the
        # generator on the instance: re-seed only when a seed is actually passed, otherwise
        # let it advance, so a whole episode sequence replays from the one seed the harness
        # supplies at build time (ablation_eval calls reset() bare for all 100 episodes).
        if seed is not None or getattr(self, "_field_rng", None) is None:
            self._field_rng = np.random.default_rng(seed)
        return super().reset(seed=seed, options=options)

    def _addObstacles(self):
        # BaseAviary calls this on every reset (p.resetSimulation rebuilds the world),
        # so re-sampling here randomizes the field per episode (cf/fm majority
        # behaviour). The native creation loop then builds the bodies from
        # self.obstacle_positions with the class-attr radius/height above.
        rng = getattr(self, "_field_rng", None)
        if rng is None:      # _addObstacles also runs from __init__, before any reset()
            rng = self._field_rng = np.random.default_rng()
        keep_clear = [np.array([0.0, 0.0])] + [np.asarray(g[:2], dtype=np.float64)
                                               for g in self.GATE_POSITIONS]
        pts, tries = [], 0
        while len(pts) < self.NUM_OBSTACLES and tries < 1000:
            tries += 1
            p_xy = np.array([rng.uniform(*self.OBS_X_RANGE), rng.uniform(*self.OBS_Y_RANGE)])
            if any(np.linalg.norm(p_xy - kc) < self.CLEAR_MARGIN for kc in keep_clear):
                continue
            pts.append(np.array([p_xy[0], p_xy[1], 0.0]))
        while len(pts) < self.NUM_OBSTACLES:     # cf-style far-away padding
            pts.append(np.array([100.0, 100.0, 0.0]))
        self.obstacle_positions = pts
        super()._addObstacles()


class ObstacleGateRacingV5Aviary(_CanonicalObstacleGateMixin, ObstacleGateRacingAviary):
    """S6 canonical-geometry variant of the PPO observation env."""


class ObstacleGateRacingV5TD3Aviary(_CanonicalObstacleGateMixin, ObstacleGateRacingTD3Aviary):
    """S6 canonical-geometry variant of the TD3 observation env."""
