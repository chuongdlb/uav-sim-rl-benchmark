"""v6 unification, 2026-09-20: S2 has ONE env, and this is not it.

`RandomWaypointTD3Aviary` is now `RandomWaypointAviary` from `RandomWaypointPPO_env.py`. The class that used to live here carried a different
guard envelope, different kill semantics and (on S3) a different observation encoding from the PPO
class of the same scenario, so the two algorithms of one cell were not trained on one environment
(gates.md DEFECT 2026-09-19 (2) and (3); the unification is the 2026-09-20 entry).

The name is kept because the harness's GPB_CLASSES maps it, and that mapping is DUPLICATED across at
least four harnesses (`ablation_train.py`, `_s4cap`, `_s6fix`, `_s7cap`), which v5 also loads. Editing
them would change what a v5 run builds, and missing one would be silent. Retiring the class here keeps
the change inside the tree `UAV_ROOT` selects, and covers every harness at once.

!! ANYTHING THAT IMPORTS `RandomWaypointTD3Aviary` FROM HERE NOW GETS THE PPO CLASS. It does not fail -- it succeeds and
   quietly builds a PPO env under a TD3 name. The legacy standalone scripts under `DRL-Drones/train/`
   and `DRL-Drones/test/` (six of them, outside the campaign path) are in exactly that position and
   were deliberately left alone. If you are reading this because a "TD3" env behaved like PPO: that is
   this file, and it is intended.

The original file is beside this one as `RandomWaypointTD3_env.py.bak_preunify`.
"""
try:
    from .RandomWaypointPPO_env import RandomWaypointAviary
except ImportError:                      # envs/ is also imported as a top-level package
    from RandomWaypointPPO_env import RandomWaypointAviary

RandomWaypointTD3Aviary = RandomWaypointAviary

__all__ = ["RandomWaypointTD3Aviary"]
