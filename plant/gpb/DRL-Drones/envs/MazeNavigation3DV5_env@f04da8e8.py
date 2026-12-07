"""Canonical-geometry V5 subclasses for the S7 maze-navigation ablation cells.

gpb is the S7 structural outlier (own checkpoint set ending at [6,6,1.5], own obstacle
layout/radii, arena y<=8). These subclasses converge it to the canonical maze shared by
cf/fm/il (pre-registered 2026-07-09, docs/specs/2026-07-09-s7-wave-design.md):

- Checkpoints -> the cf/fm/il zigzag (5 CPs, final [1.5, 10.5, 1.5]); spawn stays [0,0,0.5];
  d0 = 3.354 m fixed (dnorm).
- Obstacles -> cf's FIXED `_OBSTACLE_DEFS` layout: 12 tall r=0.3, 8 stumps r=0.4,
  8 hanging r=0.2. PyBullet realization of the canonical half-infinite z-bands within
  the z<=5 arena: tall z[0,5], stump z[0,1.2], hanging z[2.5,5].
- Bounds widened to cf's (x in [-6,6], y in [-1,14], z in [0.1,5]).
- Start-CP curriculum OFF (RANDOM_START_CP_PROB=0 -- curriculum is a proven artifact source).
- TD3 variant additionally drops collision termination (majority convention: gpb-PPO/fm/il
  do not terminate on contact; native rewards are replaced by the wrapper anyway).
- Exposes `_obs_xy` (28,2), `_obs_radii` (28,), `_obs_types` (28, int 0=tall/1=stump/2=hanging)
  for the harmonized 3D clearance term in ablation_train.min_clearance.

Native files untouched.
"""
import numpy as np

from envs.MazeNavigation3DPPO_env import MazeNavigation3DAviary
from envs.MazeNavigation3DTD3_env import MazeNavigation3DTD3Aviary

# Canonical fixed maze == crazyflow_envs/maze_navigation.py `_OBSTACLE_DEFS` (x, y) per type.
_CANON_TALL_XY = [
    (0.5, 1.5), (-0.8, 2.0), (1.8, 3.5), (-1.8, 3.0), (0.3, 5.0), (-0.5, 5.5),
    (2.0, 7.0), (-2.0, 7.5), (0.8, 9.0), (-0.8, 9.5), (1.5, 11.0), (-1.5, 11.5),
]
_CANON_STUMP_XY = [
    (1.2, 2.0), (-1.2, 3.5), (2.2, 4.5), (-2.2, 5.0),
    (0.8, 6.5), (-0.8, 7.0), (1.8, 8.0), (-1.8, 8.5),
]
_CANON_HANG_XY = [
    (0.5, 3.0), (-0.5, 4.0), (1.5, 5.5), (-1.5, 6.0),
    (0.3, 7.5), (-0.3, 8.0), (1.0, 9.5), (-1.0, 10.0),
]


class _CanonicalMazeMixin:
    # Canonical checkpoints (cf/fm/il shared design).
    CHECKPOINTS = [
        np.array([2.0, 2.5, 1.5]),
        np.array([-1.5, 4.5, 2.0]),
        np.array([2.5, 6.5, 1.0]),
        np.array([-1.0, 8.5, 2.5]),
        np.array([1.5, 10.5, 1.5]),
    ]
    NUM_CHECKPOINTS = 5
    CHECKPOINT_RADIUS = 0.6
    TARGET_POSITION = np.array([1.5, 10.5, 1.5])

    # Canonical obstacle field (fixed; pybullet cylinders realize the z-bands).
    TALL_COLUMN_POSITIONS = [[x, y, 0.0] for x, y in _CANON_TALL_XY]
    TALL_COLUMN_HEIGHT = 5.0
    TALL_COLUMN_RADIUS = 0.3
    LOW_STUMP_POSITIONS = [[x, y, 0.0] for x, y in _CANON_STUMP_XY]
    LOW_STUMP_HEIGHT = 1.2
    LOW_STUMP_RADIUS = 0.4
    HANGING_BAR_POSITIONS = [[x, y, 2.5] for x, y in _CANON_HANG_XY]
    HANGING_BAR_HEIGHT = 2.5
    HANGING_BAR_RADIUS = 0.2

    # Curriculum OFF; bounds -> cf's arena.
    RANDOM_START_CP_PROB = 0.0
    X_MIN, X_MAX = -6.0, 6.0
    Y_MIN, Y_MAX = -1.0, 14.0
    Z_MIN, Z_MAX = 0.1, 5.0

    def _install_canon_arrays(self):
        xy = _CANON_TALL_XY + _CANON_STUMP_XY + _CANON_HANG_XY
        self._obs_xy = np.asarray(xy, dtype=np.float64)
        self._obs_radii = np.asarray(
            [self.TALL_COLUMN_RADIUS] * 12 + [self.LOW_STUMP_RADIUS] * 8
            + [self.HANGING_BAR_RADIUS] * 8, dtype=np.float64)
        self._obs_types = np.asarray([0] * 12 + [1] * 8 + [2] * 8, dtype=np.int32)


class MazeNavigation3DV5Aviary(_CanonicalMazeMixin, MazeNavigation3DAviary):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._install_canon_arrays()


# --- v6 unification 2026-09-25: S7 has ONE env ------------------------------------------------
# `MazeNavigation3DV5TD3Aviary` IS `MazeNavigation3DV5Aviary`. The class statement that stood here subclassed
# `MazeNavigation3DTD3Aviary` and overrode `_computeTerminated` to add a tilt TERMINATION
# (2026-09-13). The PPO base TRUNCATES on tilt instead (MazeNavigation3DPPO_env.py:729), and SB3
# bootstraps V(s) through a truncation and not through a termination -- so the episode ended at the
# same step either way and only the value target differed, which is why episode length could never
# show it.
#
# That override had ALREADY harmonised collision-terminate away: it does not call super(), so the TD3
# base's `self.collided` branch never ran. The ONLY thing this alias changes is tilt,
# TERMINATION -> TRUNCATION. It also resolves the 1-channel obs difference and the divergent
# native-reward constants by construction, since the TD3 base stops being loaded.
#
# !! ANYTHING THAT IMPORTS `MazeNavigation3DV5TD3Aviary` NOW GETS THE PPO-BASED CLASS. It does not fail -- it succeeds and
#    builds a PPO env under a TD3 name. The harness's GPB_CLASSES still names both, and both now
#    resolve to one class object: identity lives here, not in that mapping.
#
# The original module is beside this one as `MazeNavigation3DV5_env.py.bak_preunify_s7`.
MazeNavigation3DV5TD3Aviary = MazeNavigation3DV5Aviary
