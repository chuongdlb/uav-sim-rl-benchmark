"""pas_admit_de.sh runs the per-scenario admission steps (d) Gate 4 and (e) the zero-action null floor. They are CHECKS (the auditor,
2026-10-11): a fresh Blocks server per step, no trainer, no checkpoint, no launcher lock. Pinned here with a stub python and a stub
taskset (no Blocks, no pas venv): what is called, with which flags, in which environment, and that every server is stopped."""
import os
import stat
import subprocess
from pathlib import Path

import pytest


def _repo_root():
    for d in Path(__file__).resolve().parents:
        if (d / ".git").exists() or ((d / "projectairsim_envs").is_dir() and (d / "harness" / "cpu").is_dir()):
            return d
    raise RuntimeError("repo root not found above " + __file__)


SCRIPT = _repo_root() / "analysis" / "inputs" / "pas" / "probes" / "pas_admit_de.sh"

STUB_PY = """#!/bin/bash
# stub for the pas venv python: logs every call with the server env it sees; `start` makes pas_env.sh; the probe and the eval write their --out
echo "PY $* [PAS_PORTS=${PAS_PORTS:-unset}]" >> "$STUB_LOG"
case "$1" in
  *stub_srv.py)
    if [ "$2" = "start" ]; then
      d=""; while [ $# -gt 0 ]; do [ "$1" = "--dir" ] && d="$2"; shift; done
      mkdir -p "$d"; echo "export PAS_PORTS=9050" > "$d/pas_env.sh"
    fi
    exit 0 ;;
esac
out=""; while [ $# -gt 0 ]; do [ "$1" = "--out" ] && out="$2"; shift; done
if [ -n "${STUB_FAIL_SURV:-}" ] && echo "$out" | grep -q gate4; then exit 1; fi
echo '{}' > "$out"
exit 0
"""
STUB_TASKSET = """#!/bin/bash
echo "TASKSET $*" >> "$STUB_LOG"
if [ "$1" = "-cp" ]; then exit 0; fi
shift 2
exec "$@"
"""


STUB_TIMEOUT = """#!/bin/bash
echo "TIMEOUT $1" >> "$STUB_LOG"
shift
exec "$@"
"""
STUB_SHA = """#!/bin/bash
exec shasum -a 256 "$@"
"""
STUB_DATE = """#!/bin/bash
case "$1" in -Is) exec /bin/date +%Y-%m-%dT%H:%M:%S%z ;; *) exec /bin/date "$@" ;; esac
"""   # the script is for Linux (host_A): GNU timeout, sha256sum and date -Is stand in on the Mac


def _stub(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _env(tmp_path, **extra):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    _stub(bindir / "taskset", STUB_TASKSET)
    _stub(bindir / "py", STUB_PY)
    _stub(bindir / "timeout", STUB_TIMEOUT)
    _stub(bindir / "sha256sum", STUB_SHA)
    _stub(bindir / "date", STUB_DATE)
    env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"], STUB_LOG=str(tmp_path / "stub.log"),
               HOME=str(tmp_path / "home"), PY=str(bindir / "py"), SRV="stub_srv.py", MSC="stub_msc", SURV="stub_surv.py",
               OUT=str(tmp_path / "out"), CPUS="8-19")
    env.update(extra)
    (tmp_path / "home" / "uav_pas").mkdir(parents=True, exist_ok=True)
    return env


def _run(env, **kw):
    return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60, **kw)


def test_the_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0


def test_a_run_for_two_scenarios_calls_exactly_the_probe_and_the_two_null_evals(tmp_path):
    r = _run(_env(tmp_path, SC="S5 S8"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().split("\n")[-1].startswith("ADMIT (d)(e) DONE S5 S8")
    calls = (tmp_path / "stub.log").read_text().strip().split("\n")
    py = [c for c in calls if c.startswith("PY ")]
    starts = [c for c in py if c.startswith("PY stub_srv.py start")]
    stops = [c for c in py if c.startswith("PY stub_srv.py stop")]
    assert len(starts) == 3 and all("--n 1 --base 9050 --cpus 8-19" in c for c in starts)       # gate 4, null S5, null S8: a fresh server each
    assert len(stops) >= 3
    probes = [c for c in py if "stub_surv.py" in c]
    assert len(probes) == 1 and "--sim pas --scenarios S5,S8 --out " + str(tmp_path / "out" / "gate4.json") in probes[0]
    evals = [c for c in py if "ablation_eval.py" in c]
    assert len(evals) == 2
    for c, sc, rm in zip(evals, ("S5", "S8"), ("dnorm", "absclip")):
        assert f"--sim pas --scenario {sc} --algo ppo --baseline zero --reward_mode {rm} --episodes 100 --seed 900 --spawn_jitter 0.1" in c
        assert "--ckpt" not in c
    # the probe and the evals ran inside the server's environment
    assert all("[PAS_PORTS=9050]" in c for c in probes + evals)
    # nothing else reached python: no trainer, no other script
    assert [c for c in py if "stub_srv.py" not in c and "stub_surv.py" not in c and "ablation_eval.py" not in c] == []
    assert not any("--timesteps" in c or "ablation_train" in c for c in calls)
    # every wrapper is pinned
    assert all(c.startswith("TASKSET -c 8-19 ") or c.startswith("TASKSET -cp 8-19 ") for c in calls if c.startswith("TASKSET"))
    out = tmp_path / "out"
    assert (out / "gate4.json").exists() and (out / "null_S5.json").exists() and (out / "null_S8.json").exists()
    prov = (out / "provenance.txt").read_text()
    assert "script_sha256 " in prov and "scenarios S5 S8" in prov and "finished " in prov
    for n in ("launcher.pgid", ".launcher.lock", "side", "pids"):
        assert not (out / n).exists()


def test_a_failing_step_is_reported_and_every_server_is_still_stopped(tmp_path):
    r = _run(_env(tmp_path, SC="S5", STUB_FAIL_SURV="1"))
    assert r.returncode == 1
    assert "gate4 rc=1" in r.stdout and "ADMIT (d)(e) FAILED S5" in r.stdout and "null_S5 rc=0" in r.stdout
    py = [c for c in (tmp_path / "stub.log").read_text().split("\n") if c.startswith("PY stub_srv.py")]
    assert len([c for c in py if " start " in c]) == 2 and len([c for c in py if " stop " in c]) >= 2


def test_cpus_touching_the_first_eight_are_refused(tmp_path):
    r = _run(_env(tmp_path, SC="S5", CPUS="0-19"))
    assert r.returncode == 1 and "REFUSE: CPUS=0-19 touches 0-7" in r.stdout
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("sc", ["S9", "s5", "S5;ls", "all"])
def test_a_scenario_outside_s1_to_s8_is_refused(tmp_path, sc):
    r = _run(_env(tmp_path, SC=sc))
    assert r.returncode == 1 and "is not S1..S8" in r.stdout


def test_existing_results_are_never_overwritten(tmp_path):
    env = _env(tmp_path, SC="S5")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "gate4.json").write_text("{}")
    r = _run(env)
    assert r.returncode == 1 and "gate4.json exists (never overwritten)" in r.stdout
    (tmp_path / "out" / "gate4.json").unlink()
    (tmp_path / "out" / "null_S5.json").write_text("{}")
    r = _run(env)
    assert r.returncode == 1 and "null_S5.json exists (never overwritten)" in r.stdout
    assert not (tmp_path / "stub.log").exists() or "start" not in (tmp_path / "stub.log").read_text()


def test_no_code_line_trains_locks_or_registers():
    code = "\n".join(l for l in SCRIPT.read_text().split("\n") if not l.lstrip().startswith("#"))
    for needle in ("--timesteps", "ablation_train.py", "xargs", "flock", "side_record", "launcher.pgid", "setsid", "nohup", "pas_pilot.sh",
                   "pas_score.sh", "PGID_DIR", "--ckpt", "ssh ", "scp "):
        assert needle not in code, needle
