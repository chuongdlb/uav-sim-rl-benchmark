"""v6 unification, 2026-09-21: S4 has ONE env, and this is not it.

`GateRacingTD3Aviary` is now `GateRacingAviary` from `GateRacingPPO_env.py`. The class that used to live here ran its control loop
at **48 Hz** where every other gym-pybullet env runs at 30, terminated on tilt where the PPO class
truncates, and advertised a flat `(4,)` action space where the PPO class advertises `(1, 4)`
(gates.md DEFECT 2026-09-19 (3); the unification is the 2026-09-21 entry).

The PPO file was deliberately NOT edited, so S4 PPO keeps its contract hash and its folded rows stay
valid. The name is kept because the harness's GPB_CLASSES maps it, and that mapping is duplicated
across at least four harnesses which v5 also loads — editing them would change what a v5 run builds.

!! ANYTHING THAT IMPORTS `GateRacingTD3Aviary` FROM HERE NOW GETS THE PPO CLASS: 30 Hz control, a tilt TRUNCATION,
   and a `(1, 4)` action space. It does not fail -- it succeeds and builds a PPO env under a TD3 name.
   `make_gate_racing_td3_env` is deliberately NOT re-exported, so the legacy trainer
   `train/racing/GateRacingTD3_train.py` fails loudly at import instead of quietly training something
   other than what its name says.

The original file is beside this one as `GateRacingTD3_env.py.bak_preunify_s4`.
"""
try:
    from .GateRacingPPO_env import GateRacingAviary
except ImportError:                      # envs/ is also imported as a top-level package
    from GateRacingPPO_env import GateRacingAviary

GateRacingTD3Aviary = GateRacingAviary

__all__ = ["GateRacingTD3Aviary"]
