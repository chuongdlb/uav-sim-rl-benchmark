"""Canonical-geometry Obstacle Navigation variants for the v5-extension campaign (S5).

Convergence edits (majority / minimal-edit; gpb is the pre-registered S5 outlier):

  1. Goal [8,8,1] -> [4.0,4.5,3.0] (canonical, matches cf/fm/IsaacLab).
  2. 22 fixed cylinders -> 10 cylinders randomized PER EPISODE in the cf/fm majority
     region xy ~ U(-3,3)^2, with cf's >=0.8 m centre rejection around start and goal.
     (IsaacLab places its 10 in [0.8,7.5]^2 -- placement region is a documented
     residual; the pre-registered canonical fixes only goal + obstacle count.)
  3. OBSTACLE_RADIUS 0.18 -> 0.45 (canonical midpoint of cf/fm/il's U(0.3,0.6);
     kept scalar so gpb's native 40-D obstacle sensor stays self-consistent --
     per-obstacle random radii are a documented residual).
  4. OBSTACLE_HEIGHT 2.5 -> 6.0: effectively infinite for the flight envelope.
     cf/fm/il all use infinite-cylinder XY collision/clearance semantics; with the
     new z=3 goal, native 2.5 m cylinders would allow a legitimate overfly strategy
     the other three sims forbid -- converging the termination semantics.
  5. Z_MAX 3.0 -> 5.0 (cf's ceiling). REQUIRED BY (1): the canonical goal is at
     z=3.0 and the native ceiling was also 3.0, with truncation on pos[2] > Z_MAX
     (ObstacleNavigationPPO_env:391, TD3:375). The goal therefore sat exactly on the
     out-of-bounds plane -- the agent had to arrive at z=3.0 without ever crossing
     it, and any overshoot ended the episode (and drew the -30 terminal penalty at
     d>0.5). cf allows z<=5.0 and fm z<=12.0, so gpb alone was solving a strictly
     harder task. Adopt cf's 5.0 (the tightest of the three; conservative for gpb).
  6. START_POSITION [0,0,1.0] -> [0,0,0.5] (cf/fm/il majority). The mixin harmonized
     the goal but inherited gpb's native spawn, leaving d0 = 6.344 m against the
     6.519 m the other three measure -- i.e. the dnorm denominator, the one quantity
     the harmonized reward exists to equalize, differed by simulator.

Native files untouched (they back the native RQ1/RQ2 matrix)."""
import numpy as np

from envs.ObstacleNavigationPPO_env import ObstacleNavigationAviary
from envs.ObstacleNavigationTD3_env import ObstacleNavigationTD3Aviary


class _CanonicalObstacleNavMixin:
    START_POSITION = np.array([0.0, 0.0, 0.5])
    TARGET_POSITION = np.array([4.0, 4.5, 3.0])
    Z_MIN, Z_MAX = 0.1, 5.0     # native ceiling was 3.0 -- i.e. the goal's own altitude
    NUM_OBSTACLES = 10
    OBSTACLE_RADIUS = 0.45
    OBSTACLE_HEIGHT = 6.0
    OBS_XY_RANGE = (-3.0, 3.0)
    CLEAR_MARGIN = 0.8      # centre rejection radius around start/goal (cf convention)
    # The native env ends the episode at dist <= GOAL_RADIUS (goal_reached -> terminated). At
    # the native 0.8 m that is OUTSIDE the harmonized 0.5 m Reach predicate, so gym-pybullet's
    # S5 Reach was zero by construction (min_dist_overall 0.794 on every reported seed;
    #). 0.3 m is the S5 goal region the
    # other three stacks use (cf/fm hover accrual, il hover counter). Decided 2026-09-03.
    GOAL_RADIUS = 0.3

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
        start_xy = np.asarray(self.START_POSITION[:2], dtype=np.float64)
        goal_xy = np.asarray(self.TARGET_POSITION[:2], dtype=np.float64)
        pts, tries = [], 0
        while len(pts) < self.NUM_OBSTACLES and tries < 500:
            tries += 1
            p_xy = rng.uniform(self.OBS_XY_RANGE[0], self.OBS_XY_RANGE[1], 2)
            if np.linalg.norm(p_xy - start_xy) < self.CLEAR_MARGIN:
                continue
            if np.linalg.norm(p_xy - goal_xy) < self.CLEAR_MARGIN:
                continue
            pts.append(np.array([p_xy[0], p_xy[1], 0.0]))
        while len(pts) < self.NUM_OBSTACLES:     # cf-style far-away padding
            pts.append(np.array([100.0, 100.0, 0.0]))
        self.obstacle_positions = pts
        super()._addObstacles()


class ObstacleNavigationV5Aviary(_CanonicalObstacleNavMixin, ObstacleNavigationAviary):
    """S5 canonical-geometry variant of the PPO observation env."""


# --- v6 unification 2026-09-22: S5 has ONE env ------------------------------------------------
# `ObstacleNavigationV5TD3Aviary` IS `ObstacleNavigationV5Aviary`. The class statement that stood here subclassed
# `ObstacleNavigationTD3Aviary`, whose `_computeTerminated` returns `goal_reached or self.collided`
# where the PPO base ends only on goal arrival ("4-fix: collision no longer terminates"). SB3
# bootstraps V(s) through a truncation and not through a termination, so the two algorithms were
# optimising different objectives on identical geometry -- and since the episode ended at the same
# step either way, nothing in episode length or success rate could show it.
#
# The canonical geometry mixin was already on both classes, so this alias swaps only the BASE. It
# also drops the flat `(4,)` action override (-> `BaseRLAviary`'s `(1, 4)`; cosmetic at the plant,
# `v6_actuation.py:31` reshapes, but the SB3 side is settled by smoke, not by that measurement).
#
# !! ANYTHING THAT IMPORTS `ObstacleNavigationV5TD3Aviary` NOW GETS THE PPO-BASED CLASS. It does not fail -- it succeeds and
#    builds a PPO env under a TD3 name. The harness's GPB_CLASSES still names both, and both now
#    resolve to one class object: identity lives here, not in that mapping.
#
# The original module is beside this one as `ObstacleNavigationV5_env.py.bak_preunify_s5`.
ObstacleNavigationV5TD3Aviary = ObstacleNavigationV5Aviary
