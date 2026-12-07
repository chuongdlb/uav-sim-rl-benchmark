"""Guard: the released gym-pybullet envs must realize the unified action scale k=0.15.

Referee round-5 issue #3: the reported gym-pybullet numbers came from a de-confound
retrain at a common action scale k=0.15 (RPM = HOVER_RPM * (1 + k*action)), but the
released env sources had drifted to stale pre-de-confound constants (S1 PPO 0.08, S1/S2
TD3 0.20, S3 TD3 0.10) so the repo could not reproduce the claimed scale. This test pins
every gym-pybullet S1/S2/S3 x PPO/TD3 env to k=0.15 by inspecting the source directly, so
the constant cannot silently regress again. It is a static check (no PyBullet/GPU needed).
"""
import re
import pathlib

import pytest


def _repo_root() -> pathlib.Path:
    # Walk up to the .git marker -- never count directories (repo invariant).
    for parent in pathlib.Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError("repo root (.git marker) not found")


# env file -> (scenario, algo). All must realize k=0.15.
GPB_CELLS = {
    "WaypointHoverPPO_env.py":  ("S1", "PPO"),
    "WaypointHoverTD3_env.py":  ("S1", "TD3"),
    "RandomWaypointPPO_env.py": ("S2", "PPO"),
    "RandomWaypointTD3_env.py": ("S2", "TD3"),
    "Figure8PPOAviary.py":      ("S3", "PPO"),
    "Figure8TD3Aviary.py":      ("S3", "TD3"),
}

EXPECTED_K = 0.15

# Matches HOVER_RPM * (1 + <k> * action) with 1, 1.0, spacing variations.
_SCALE_RE = re.compile(
    r"HOVER_RPM\s*\*\s*\(\s*1(?:\.0)?\s*\+\s*([0-9]*\.?[0-9]+)\s*\*\s*action"
)


@pytest.mark.parametrize("fname", sorted(GPB_CELLS))
def test_gpb_env_uses_unified_action_scale(fname):
    envs_dir = _repo_root() / "gym-pybullet" / "envs"
    src = (envs_dir / fname).read_text()
    ks = [float(m) for m in _SCALE_RE.findall(src)]
    scenario, algo = GPB_CELLS[fname]
    assert ks, (
        f"{fname} ({scenario} {algo}): no 'HOVER_RPM * (1 + k*action)' mapping found "
        f"-- the released env must expose the k=0.15 RPM interface"
    )
    off = [k for k in ks if abs(k - EXPECTED_K) > 1e-9]
    assert not off, (
        f"{fname} ({scenario} {algo}): action scale {off} != {EXPECTED_K} "
        f"(stale pre-de-confound constant; the reported numbers used k=0.15)"
    )
