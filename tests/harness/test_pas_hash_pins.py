"""The pas contract hash, taken the way the trainer takes it, in a fresh interpreter over a copy of projectairsim_envs.

Three things are pinned:
  * S1-S3 reproduce the hashes the pilot trained and was admitted under (d01e9841..., 5623a3b9..., 87857e04...), so any
    edit to a shared plant module (base_env, client_shim, airframe, v6_actuation, rotations, server_pool) or to an S1-S3
    scenario file fails here before it silently moves nine admitted results;
  * a new scenario adds exactly one module digest: the S4-S8 hashes below were PREDICTIONS from the repo files, and the
    on-host pre-flight (host_A, 2026-10-11 07:42, pas_preflight_only.sh) printed every one of them, so they are now
    MEASURED; the validator's HASH table is pinned to them at the end of this file;
  * the course reward arm does not move a hash: the reward lives in the hub, so a scenario's plant hash is the same
    whether the run trained on dnorm/absclip or on `course` (the auditor, 2026-10-10).
"""
import json
import shutil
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
ORACLE = ROOT / "analysis" / "inputs" / "pas" / "probes" / "lockstep_oracle.py"
HUB = ROOT / "harness" / "cpu"

PILOT = {"S1": ("dnorm", "d01e984150da794f"), "S2": ("dnorm", "5623a3b987bf9a3a"), "S3": ("absclip", "87857e048e1c204f")}
PREDICTED = {"S4": ("dnorm", "be383a5f1fa8ca26", "gate_racing"), "S5": ("dnorm", "67a6a98673702599", "obstacle_nav"),
             "S6": ("dnorm", "a6baa81576c05cd0", "obstacle_gate_racing"),
             "S7": ("dnorm", "6d59fb67954f3597", "maze_navigation"), "S8": ("absclip", "d96120328824ea46", "dynamic_pursuit")}

SCRIPT = r'''
import importlib, importlib.util, json, sys
root, hub, oracle, sc, mode = sys.argv[1:6]
sys.dont_write_bytecode = True
sys.path.insert(0, hub)
sys.path.insert(0, root)
spec = importlib.util.spec_from_file_location("lockstep_oracle", oracle)
O = importlib.util.module_from_spec(spec); spec.loader.exec_module(O)
import ablation_train as at
for m in (at.PAS_MODULES[sc], "v6_actuation", "client_shim", "server_pool"):     # what the trainer imports for the stamp
    importlib.import_module("projectairsim_envs." + m)
cls = getattr(sys.modules["projectairsim_envs." + at.PAS_MODULES[sc]], at.PAS_CLASSES[sc])
at.make_env = lambda sim, scenario, algo: cls(client=O.FakeClient())
cp = {"K_P": 80.0, "F": 800.0} if mode == "course" else None
w = at.build_env("pas", sc, "ppo", mode, False, 1, 0, spawn_jitter=0.1, course_params=cp)
from contract_stamp import contract_stamp
st = contract_stamp(root)
print(json.dumps(dict(hash=st["contract_hash"], n=st["n_modules"], protocol=st["protocol"], band=st["band"],
                      data=st["n_data_files"], mods=sorted(st["modules"]), reward=w.reward_mode)))
'''


@pytest.fixture(scope="module")
def plant_copy(tmp_path_factory):
    d = tmp_path_factory.mktemp("uav_pas_copy")
    shutil.copytree(ROOT / "projectairsim_envs", d / "projectairsim_envs", ignore=shutil.ignore_patterns("__pycache__"))
    return d


def stamp(root, sc, mode):
    import os
    env = dict(os.environ, UAV_ROOT=str(root))
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(root), str(HUB), str(ORACLE), sc, mode], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("sc", sorted(PILOT))
def test_pilot_hashes_reproduce_from_the_repo(plant_copy, sc):
    mode, want = PILOT[sc]
    s = stamp(plant_copy, sc, mode)
    assert s["hash"] == want and s["n"] == 8 and s["protocol"] == "v6" and s["band"] == {"DC": 0.7992, "DD": 0.1004}
    assert s["data"] == 0


@pytest.mark.parametrize("sc", sorted(PREDICTED))
def test_new_scenario_hash_is_one_module_digest_and_the_predicted_value(plant_copy, sc):
    mode, want, module = PREDICTED[sc]
    s = stamp(plant_copy, sc, mode)
    assert s["n"] == 8 and s["hash"] == want
    scenario_modules = (".static_waypoint", ".random_waypoint", ".figure8", ".gate_racing", ".obstacle_nav", ".obstacle_gate_racing",
                        ".maze_navigation", ".dynamic_pursuit")
    assert [m for m in s["mods"] if m.endswith("." + module)] and len([m for m in s["mods"] if m.endswith(scenario_modules)]) == 1


def test_each_scenario_has_its_own_hash(plant_copy):
    hashes = {sc: stamp(plant_copy, sc, "dnorm")["hash"] for sc in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")}
    assert len(set(hashes.values())) == 8


@pytest.mark.parametrize("sc", ["S4", "S6", "S7"])
def test_the_course_reward_does_not_move_the_plant_hash(plant_copy, sc):
    a, b = stamp(plant_copy, sc, "dnorm"), stamp(plant_copy, sc, "course")
    assert b["reward"] == "course" and a["reward"] == "dnorm"
    assert a["hash"] == b["hash"] and a["mods"] == b["mods"] and a["n"] == b["n"] == 8


def test_the_validator_hash_table_holds_exactly_the_hashes_the_host_printed():
    """check_stage11_run.HASH for pas, PPO: S1-S8 are the pilot hashes and the ones the on-host pre-flight printed
    (host_A 2026-10-11 07:42). A scenario file edit that moves a hash fails the pins above; an entry changed here without the
    host having printed it fails this one."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_stage11_run_for_pins", ROOT / "analysis" / "inputs" / "probes" / "check_stage11_run.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    want = {sc: h for sc, (_, h) in PILOT.items()}
    want.update({sc: h for sc, (_, h, _) in PREDICTED.items()})
    got = {k[1]: v for k, v in C.HASH.items() if k[0] == "pas"}
    assert got == {sc: {h} for sc, h in want.items()}
    assert {k[2] for k in C.HASH if k[0] == "pas"} == {"ppo", "td3"}
    # pas TD3 (2026-10-20): the hash TD3 runs stamped is the PPO one in all 42 runs read; the table derives one from the other
    assert all(C.HASH[("pas", sc, "td3")] == C.HASH[("pas", sc, "ppo")] for sc in want)
