"""harness/pas/port_from_cf.py: the rule that makes a projectairsim_envs scenario out of the DEPLOYED v6 cf file.

The rule is validated against the three scenarios that were admitted by hand (S1-S3): it must reproduce each of
them byte for byte, so it is a statement of what was already audited, not a new idea. Every later scenario is
then "the rule applied to the deployed file", and `check` says so mechanically.
"""
import hashlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest


def _repo_root():
    for d in Path(__file__).resolve().parents:
        if (d / ".git").exists() or ((d / "projectairsim_envs").is_dir() and (d / "harness" / "cpu").is_dir()):
            return d
    raise RuntimeError("repo root not found above " + __file__)


ROOT = _repo_root()
TOOL = ROOT / "harness" / "pas" / "port_from_cf.py"
SRC = ROOT / "analysis" / "inputs" / "pas" / "cf_sources"
ENVS = ROOT / "projectairsim_envs"

spec = importlib.util.spec_from_file_location("port_from_cf", TOOL)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

# md5 of the deployed file each scenario was made from (host_A ~/uav_v6/crazyflow_envs). Literals, so a reader
# compares them with `md5sum` on host_A; they are never recomputed from the files under test.
DEPLOYED_MD5 = {
    "static_waypoint": "115e3a4dd30008cb9ea58ee891470db5",
    "random_waypoint": "a93b1812f2ee40d1e3c826f0b70e4ba3",
    "figure8": "e834dbc30056ddb7882098729e73aa37",
    "obstacle_nav": "bb06a4b3e3516f443a911f13e8802cf0",
    "gate_racing": "c2ffcdb08e39546dc81881cc81985cf5",
    "obstacle_gate_racing": "0606fdb5fa5f09cc7c5786b28a099d2f",
    "dynamic_pursuit": "ab1da3d086e75efa9a86dbaed4dd06c8",
    "maze_navigation": "de8585a5180a2c432a769306d9c34637",
}


@pytest.mark.parametrize("name", sorted(DEPLOYED_MD5))
def test_the_recorded_source_is_the_deployed_file(name):
    data = (SRC / f"{name}.py").read_bytes()
    assert hashlib.md5(data).hexdigest() == DEPLOYED_MD5[name]


@pytest.mark.parametrize("name", sorted(DEPLOYED_MD5))
def test_the_scenario_is_exactly_the_rule_applied_to_its_source(name):
    ok, msg = P.check(str(ENVS / f"{name}.py"), str(SRC / f"{name}.py"))
    assert ok, msg
    head = (ENVS / f"{name}.py").read_text().split("\n", 6)[1]
    assert re.search(rf"crazyflow_envs/{name}\.py \(md5 {DEPLOYED_MD5[name]},", head)


def test_the_rule_reproduces_the_three_scenarios_admitted_by_hand():
    """S1-S3 were ported by hand before this tool existed; the rule giving their bytes back is the evidence that
    the rule is the audited transformation."""
    for name in ("static_waypoint", "random_waypoint", "figure8"):
        assert P.port((SRC / f"{name}.py").read_text(), f"{name}.py") == (ENVS / f"{name}.py").read_text()


# ---------------------------------------------------------------- the rule refuses what it cannot port safely
MINI = '''"""
Mini scenario.
"""

import numpy as np

from .base_env import CrazyFlowBaseEnv


class MiniEnv(CrazyFlowBaseEnv):
    X = 1


# ---------------------------------------------------------------------------
# Vectorized VecEnv
# ---------------------------------------------------------------------------

from .vec_env import CrazyFlowVecEnv  # noqa: E402


class MiniVecEnv(CrazyFlowVecEnv):
    Y = 2
'''


def test_mini_port_shape():
    out = P.port(MINI, "mini.py")
    assert out.startswith('"""\n[ProjectAirSim] Generated from the deployed v6 crazyflow_envs/mini.py (md5 ')
    assert "from .base_env import PasBaseEnv\n" in out and "class MiniEnv(PasBaseEnv):" in out
    assert out.endswith("    X = 1\n") and "MiniVecEnv" not in out and "vec_env" not in out


@pytest.mark.parametrize("mutant,why", [
    (lambda s: s.replace("# Vectorized VecEnv", "# Vectorised"), "no VecEnv section"),
    (lambda s: s.replace("from .base_env import CrazyFlowBaseEnv\n", ""), "no base import"),
    (lambda s: s.replace("(CrazyFlowBaseEnv)", "(object)"), "no scalar class on the cf base"),
    (lambda s: s + "\n\ndef _helper():\n    return 1\n", "module-level helper after the VecEnv marker"),
    (lambda s: s + "\nCONST = 3\n", "module-level constant after the VecEnv marker"),
    (lambda s: s.replace("from .base_env import CrazyFlowBaseEnv\n",
                         "from .base_env import CrazyFlowBaseEnv\nfrom .base_env import CrazyFlowBaseEnv\n"),
     "two base imports"),
    (lambda s: "x = 1\n" + s, "no module docstring first"),
])
def test_the_rule_refuses(mutant, why):
    with pytest.raises(P.PortError):
        P.port(mutant(MINI), "mini.py")


def test_a_cf_reference_left_in_the_scalar_part_is_refused():
    bad = MINI.replace("    X = 1\n", "    X = 1\n    BASE = CrazyFlowBaseEnv\n")
    with pytest.raises(P.PortError):
        P.port(bad, "mini.py")


def test_a_comment_or_docstring_naming_the_cf_base_is_prose_not_a_reference():
    ok = MINI.replace("    X = 1\n", "    X = 1\n    # CrazyFlowBaseEnv.reset forwards its seed (deployed comment)\n")
    assert "CrazyFlowBaseEnv.reset" in P.port(ok, "mini.py")


def test_a_refused_write_leaves_no_file(tmp_path):
    src = tmp_path / "bad.py"
    src.write_text(MINI.replace("# Vectorized VecEnv", "# Vectorised"))
    out = tmp_path / "out.py"
    r = subprocess.run([sys.executable, str(TOOL), "write", str(src), str(out)], capture_output=True, text=True)
    assert r.returncode != 0 and not out.exists()


# ---------------------------------------------------------------- check() catches a drifted scenario
@pytest.mark.parametrize("name,old,new", [
    ("obstacle_nav", "MAX_TILT = 1.2", "MAX_TILT = 1.3"),
    ("obstacle_nav", "N_OBS = 10", "N_OBS = 15"),
    ("obstacle_nav", "return float(np.clip(reward, -200.0, 500.0))", "return float(np.clip(reward, -100.0, 500.0))"),
    ("static_waypoint", "WAYPOINT_RADIUS = 0.5", "WAYPOINT_RADIUS = 0.6"),
])
def test_check_catches_a_one_token_drift(tmp_path, name, old, new):
    text = (ENVS / f"{name}.py").read_text()
    assert text.count(old) == 1, (name, old)
    f = tmp_path / f"{name}.py"
    f.write_text(text.replace(old, new))
    ok, msg = P.check(str(f), str(SRC / f"{name}.py"))
    assert not ok and old in msg and new in msg


def test_check_catches_a_stale_source(tmp_path):
    """The in-repo crazyflow_envs/ is stale for S4/S6/S7; a pas file made from it must not pass against the
    deployed bytes."""
    stale = tmp_path / "static_waypoint.py"
    stale.write_text((SRC / "static_waypoint.py").read_text().replace("WAYPOINT_RADIUS = 0.5", "WAYPOINT_RADIUS = 0.6"))
    pas = tmp_path / "pas_static_waypoint.py"
    pas.write_text(P.port(stale.read_text(), "static_waypoint.py"))
    ok, msg = P.check(str(pas), str(SRC / "static_waypoint.py"))
    assert not ok


def test_cli_exit_codes(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, str(TOOL), *a], capture_output=True, text=True)
    good = run("check", str(ENVS / "obstacle_nav.py"), str(SRC / "obstacle_nav.py"))
    assert good.returncode == 0 and good.stdout.startswith("OK obstacle_nav.py") and DEPLOYED_MD5["obstacle_nav"] in good.stdout
    f = tmp_path / "x.py"
    f.write_text((ENVS / "obstacle_nav.py").read_text().replace("N_OBS = 10", "N_OBS = 11"))
    bad = run("check", str(f), str(SRC / "obstacle_nav.py"))
    assert bad.returncode == 1 and "DIFFERS" in bad.stdout
    assert run().returncode == 2
    out = tmp_path / "w.py"
    w = run("write", str(SRC / "obstacle_nav.py"), str(out))
    assert w.returncode == 0 and out.read_text() == (ENVS / "obstacle_nav.py").read_text()
