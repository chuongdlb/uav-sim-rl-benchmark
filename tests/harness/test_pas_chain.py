"""harness/pas/pas_chain.sh, the pas auto-queue, driven end to end against stubs.

Every run happens in a scratch tree: a fake home (CH_HOME) under pytest's tmp_path with stub copies of pas_pilot.sh, pas_score.sh,
pas_rescore_spread.sh, the checker, the validator and the pas venv python, plus PATH stubs for taskset, setsid, flock and ss. HOME
itself is pointed at a second scratch directory, so nothing here can reach a real results tree. The helper pas_metric_spread.py and
spread_summary.py are the REAL repo files (stdlib only), so the spread gates and the D trigger are read by the audited code.
The driver under test defaults to the repo file; PAS_CHAIN_UNDER_TEST points it at a mutant for the mutation pass."""
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path

import pytest


def _repo_root():
    for d in Path(__file__).resolve().parents:
        if (d / ".git").exists() or ((d / "projectairsim_envs").is_dir() and (d / "harness" / "cpu").is_dir()):
            return d
    raise RuntimeError("repo root not found above " + __file__)


ROOT = _repo_root()
DRIVER_REPO = ROOT / "harness" / "pas" / "pas_chain.sh"
DRIVER = Path(os.environ.get("PAS_CHAIN_UNDER_TEST", str(DRIVER_REPO)))
PROBES_REPO = ROOT / "analysis" / "inputs" / "pas" / "probes"
HASH = {"S4": "be383a5f1fa8ca26", "S6": "a6baa81576c05cd0", "S8": "d96120328824ea46", "S7": "6d59fb67954f3597"}
HEADLINE = {"S4": "completion_rate", "S6": "completion_rate", "S7": "completion_rate_nocontact", "S8": "catch_success_rate"}
# the real D script's last lines for a metric with no qualifying rung (S4's real log a59eb55b178f ends with two such lines)
NOQ_S6 = ["NO QUALIFIER for completion_rate on pas_S6_ppo_s1: all 20 ladder rungs outside [20, 80]; the admission rests on the two "
          "checkpoints of pas_S6_ppo_s1 (final and best), saturated on completion_rate"]
# fake launcher pgids of the seed-1 runs made by hand (never a live group; never signalled by the cleanup)
FAKE_PG = {"S4": 9999999, "S6": 9999996, "S8": 9999998, "S7": 9999997}


def _full_payload(sc, ckpt, metrics):
    """A payload as ablation_eval.py writes it for a D ladder rung or repeat (the fields the payload gate reads)."""
    d = {"sim": "pas", "algo": "ppo", "scenario": sc, "n": 100, "episodes": 100, "eval_seed": 900, "spawn_jitter": 0.1,
         "reward_mode": "absclip" if sc == "S8" else "dnorm", "contract": {"contract_hash": HASH[sc], "protocol": "v6"},
         "ckpt": str(ckpt), "mean_ep_len": 500.0, "frac_full_horizon": 50.0}
    d.update(metrics)
    return d


def _noq(sc, metrics):
    run = "pas_%s_ppo_s1" % sc
    return ["NO QUALIFIER for %s on %s: all 20 ladder rungs outside [20, 80]; the admission rests on the two checkpoints of %s "
            "(final and best), saturated on %s" % (m, run, run, m) for m in metrics]
STAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d{4} TEST (START|END|HALT|INFO|REPORT|COMPLETE|RESUME|CLAIM|UNADMIT|VERDICT|REFUSE) \S+")

# ------------------------------------------------------------------------------------------------------------------ stubs
PILOT = r'''#!/bin/bash
set -u
MODE="${1:-run}"
C="$CH_HOME/calls.log"
if [ "$MODE" = stop_all ]; then echo "pilot stop_all OUT=$OUT" >> "$C"; echo "stop_all: no recorded server pid alive"; exit 0; fi
PG=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$PG" = "$$" ] || { echo "REFUSE: launch under setsid (pgid $PG != pid $$)"; exit 1; }
PGID_DIR="$CH_HOME/uav_pas/runs/.pgids"; mkdir -p "$PGID_DIR" "$OUT/pids" "$OUT/logs" "$OUT/servers"
echo "$$" > "$OUT/launcher.pgid"; echo "pas_pilot.sh OUT=$OUT" > "$PGID_DIR/launcher.$$"
echo "pilot run QUEUE=$(tr '\n' ' ' < "$QUEUE")OUT=$OUT ALGO=$ALGO PAR=$PAR CPUS=$CPUS STEPS=$STEPS JIT=$JIT MSC=${MSC:-} PY=${PY:-}" >> "$C"
hash_for() { local v; v=$(eval echo "\${STUB_HASH_$1:-}"); [ -n "$v" ] && { echo "$v"; return; }
  case "$1" in S4) echo be383a5f1fa8ca26 ;; S6) echo a6baa81576c05cd0 ;; S8) echo d96120328824ea46 ;; S7) echo 6d59fb67954f3597 ;; esac; }
for sc in $(cut -d'|' -f1 "$QUEUE" | sort -u); do echo "preflight pas $sc ppo: OK $(hash_for "$sc") StubEnv (4,)"; done
echo "PAS PILOT ppo: $(wc -l < "$QUEUE") runs, $STEPS steps, jitter $JIT, PAR=$PAR, CPUS=$CPUS, launcher stub, $(date)"
i=0
while IFS='|' read -r sc seed; do
  run="pas_${sc}_ppo_s${seed}"
  echo "START $run rm=x ports=$((9100 + 12 * i)).. cpus=$CPUS $(date +%H:%M)"
  [ "${STUB_PILOT_NOPID:-}" = 1 ] || echo $$ > "$OUT/pids/$run.pid"
  t=$(eval echo "\${STUB_TRAIN_S_$run:-\${STUB_TRAIN_S_$sc:-${STUB_TRAIN_S:-0.2}}}")
  sleep "$t"
  python3 "$STUBS/mkrun.py" "$OUT/$run" "$sc" "$seed"
  rm -f "$OUT/pids/$run.pid"
  if [ "${STUB_PILOT_FAIL:-}" = "$run" ]; then echo "FAIL $run rc=1 $(date +%H:%M)"; else echo "DONE $run $(date +%H:%M)"; fi
  i=$((i + 1))
done < "$QUEUE"
sleep "$(eval echo "\${STUB_PILOT_TAIL_S_$(head -1 "$QUEUE" | cut -d'|' -f1):-${STUB_PILOT_TAIL_S:-0}}")"   # per first-queued scenario
[ "${STUB_PILOT_NOCOMPLETE:-}" = 1 ] || echo "PAS PILOT ppo COMPLETE $(date)"
'''

SCORE = r'''#!/bin/bash
set -u
PG=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$PG" = "$$" ] || { echo "REFUSE: launch under setsid"; exit 1; }
PGID_DIR="$CH_HOME/uav_pas/runs/.pgids"; mkdir -p "$PGID_DIR"; echo "scorer $0" > "$PGID_DIR/scorer.$$"
OUT6="${SRC}_eval"; OUT5="${SRC}_eval_v5rule"; mkdir -p "$OUT6/attempts" "$OUT6/servers" "$OUT5"
echo "score SRC=$SRC SCEN=$SCEN SEEDS=$SEEDS HOURS=$HOURS POLL=$POLL CPUS=$CPUS ALGO=$ALGO" >> "$CH_HOME/calls.log"
[ -n "${STUB_SCORE_EXIT:-}" ] && { echo "TIMEOUT stub"; exit "$STUB_SCORE_EXIT"; }
sleep "$(eval echo "\${STUB_SCORE_SLEEP_S_${SCEN%% *}:-0}")"
while :; do
  left=0
  for sc in $SCEN; do for seed in $SEEDS; do
    run="pas_${sc}_ppo_s${seed}"; d="$SRC/$run"
    if [ -f "$d/final_model.zip" ] && [ ! -f "$d/../pids/$run.pid" ]; then
      if [ ! -f "$OUT6/$run.json" ] || grep -q '"error"' "$OUT6/$run.json"; then
        [ -f "$OUT6/$run.json" ] && mv "$OUT6/$run.json" "$OUT6/$run.json.hollow.$(date +%s)"
        echo "EVAL v6rule $run rm=x"
        if [ "${STUB_SCORE_HOLLOW:-}" = "$run" ] && [ ! -f "$OUT6/attempts/$run.h" ]; then
          touch "$OUT6/attempts/$run.h"; echo '{"error": "stub"}' > "$OUT6/$run.json"; echo "  FAIL $run v6rule rc=1"
        else
          python3 "$STUBS/mkpay.py" "$OUT6/$run.json" "$sc" "$d" final 0
          if [ "${STUB_SCORE_FAIL:-}" = "$run" ]; then echo "  FAIL $run v6rule rc=1"; else echo "  ok $run v6rule"; fi
        fi
      fi
      if [ ! -f "$OUT5/$run.json" ]; then
        echo "EVAL v5rule $run rm=x"; python3 "$STUBS/mkpay.py" "$OUT5/$run.json" "$sc" "$d" best 0; echo "  ok $run v5rule"
      fi
    fi
    [ -f "$OUT6/$run.json" ] && ! grep -q '"error"' "$OUT6/$run.json" && [ -f "$OUT5/$run.json" ] || left=$((left + 1))
  done; done
  [ "$left" -eq 0 ] && { echo "ALL SCORED $(date)"; exit 0; }
  sleep 0.1
done
'''

SPREAD = r'''#!/bin/bash
set -u
PG=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$PG" = "$$" ] || { echo "REFUSE: launch under setsid"; exit 1; }
PGID_DIR="$CH_HOME/uav_pas/runs/.pgids"; mkdir -p "$PGID_DIR"; echo "spread $0" > "$PGID_DIR/spread.$$"
mkdir -p "$OUT/servers"
echo "spread SRC=$SRC RUNS=$RUNS REPEATS=$REPEATS OUT=$OUT CPUS=$CPUS" >> "$CH_HOME/calls.log"
for run in $RUNS; do
  sc=$(echo "$run" | cut -d_ -f2)
  sleep "$(eval echo "\${STUB_SPREAD_SLEEP_S_$run:-0}")"
  for rule in final best; do for r in $(seq 1 "${STUB_SPREAD_N:-$REPEATS}"); do
    python3 "$STUBS/mkpay.py" "$OUT/$run.$rule.r$r.json" "$sc" "$SRC/$run" "$rule" "$r"
    echo "scored $run $rule r$r attempt 1 $(date +%T)"
  done; done
done
python3 "$CH_HOME/uav_pas/analysis/inputs/pas/probes/spread_summary.py" "$OUT" | tee "$OUT/spread_summary.txt"
'''

MKRUN = r'''import json, os, sys
d, sc, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
run = os.path.basename(d)
H = {"S4": "be383a5f1fa8ca26", "S6": "a6baa81576c05cd0", "S8": "d96120328824ea46", "S7": "6d59fb67954f3597"}
os.makedirs(os.path.join(d, "ckpt"), exist_ok=True); os.makedirs(os.path.join(d, "best_eval_model"), exist_ok=True)
n = int(os.environ.get("STUB_CKPT_N_" + run, "20"))
for i in range(1, n + 1):
    open(os.path.join(d, "ckpt", "rl_%d_steps.zip" % (250000 * i)), "w").close()
for f in ("final_model.zip", "best_eval_model/best_model.zip", "evaluations.npz", "pas_side_record.json"):
    open(os.path.join(d, f), "w").close()
h = os.environ.get("STUB_META_HASH_" + run, H[sc])
json.dump({"sim": "pas", "scenario": sc, "seed": seed, "timesteps": 5000000, "steps_per_s": 600.0,
           "contract": {"contract_hash": h, "protocol": "v6"}}, open(os.path.join(d, "meta.json"), "w"))
'''

MKPAY = r'''import json, os, sys
path, sc, rd, rule, idx = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
run = os.path.basename(rd)
H = {"S4": "be383a5f1fa8ca26", "S6": "a6baa81576c05cd0", "S8": "d96120328824ea46", "S7": "6d59fb67954f3597"}
vals = json.loads(os.environ.get("STUB_VALUES", "{}")).get(sc, {}).get(rule, {})
d = {"sim": "pas", "algo": "ppo", "scenario": sc, "n": 100, "episodes": 100, "eval_seed": 900, "spawn_jitter": 0.1,
     "reward_mode": "absclip" if sc == "S8" else "dnorm",
     "contract": {"contract_hash": (os.environ.get("STUB_PAY_HASH_R_" + run) if idx > 0 else None) or os.environ.get("STUB_PAY_HASH_" + run, H[sc]),
                  "protocol": "v6"},
     "ckpt": os.environ.get("STUB_PAY_CKPT_" + run) or os.path.join(rd, "final_model.zip" if rule == "final" else "best_eval_model/best_model.zip"),
     "mean_ep_len": 500.0, "frac_full_horizon": 50.0, "wall_s": 1.0 + idx}
for m in ("completion_rate", "completion_rate_nocontact", "catch_success_rate", "reach_success_rate"):
    v = vals.get(m)
    d[m] = (v[max(idx - 1, 0)] if isinstance(v, list) else v) if v is not None or m in vals else 50.0
json.dump(d, open(path, "w"))
'''

CHECKER = r'''import argparse, os
ap = argparse.ArgumentParser()
for a in ("--out", "--scenario", "--seed", "--steps", "--expect-hash"):
    ap.add_argument(a)
a = ap.parse_args()
run = "pas_%s_ppo_s%s" % (a.scenario, a.seed)
open(os.path.join(os.environ["CH_HOME"], "calls.log"), "a").write("checker %s out=%s steps=%s hash=%s\n" % (run, a.out, a.steps, a.expect_hash))
t = os.environ.get("STUB_CHECK_TOUCH", "")
if t:
    open(t, "w").close()
if os.environ.get("STUB_CHECK_MKDIR"):
    os.makedirs(os.environ["STUB_CHECK_MKDIR"], exist_ok=True)
for _p in os.environ.get("STUB_APPEND_AT_CHECK", "").split():
    open(_p, "ab").write(b"#")
print("OK     stub fact")
if os.environ.get("STUB_CHECK_STOP") == run:
    print("STOP   stub stop"); print("TRIPWIRE %s ppo s%s: STOP (1 stop, 0 report)" % (a.scenario, a.seed)); raise SystemExit(1)
if os.environ.get("STUB_CHECK_EXIT1_PASS") == run:
    print("TRIPWIRE %s ppo s%s: PASS (0 stop, 0 report)" % (a.scenario, a.seed)); raise SystemExit(1)
if os.environ.get("STUB_CHECK_REPORT") == run:
    print("REPORT stub report"); print("TRIPWIRE %s ppo s%s: PASS (0 stop, 1 report)" % (a.scenario, a.seed)); raise SystemExit(0)
print("TRIPWIRE %s ppo s%s: PASS (0 stop, 0 report)" % (a.scenario, a.seed))
'''

VALIDATOR = r'''import os, sys
args = sys.argv[1:]
runs = [x for i, x in enumerate(args) if not x.startswith("--") and (i == 0 or not args[i - 1].startswith("--eval"))]
open(os.path.join(os.environ["CH_HOME"], "calls.log"), "a").write("validator %s\n" % " ".join(args))
for _p in os.environ.get("STUB_APPEND_AT_VAL", "").split():
    open(_p, "ab").write(b"#")
for _p in os.environ.get("STUB_VAL_RM", "").split():
    if os.path.isdir(_p):
        __import__("shutil").rmtree(_p)
    elif os.path.exists(_p):
        os.remove(_p)
rc = 0
for r in runs:
    b = os.path.basename(r)
    if os.environ.get("STUB_VAL_BAD") == b:
        print("BAD  %s | stub" % b); rc = 1
    elif os.environ.get("STUB_VAL_SKIP") == b:
        pass
    else:
        print("OK  %s | 2.1 h, 600.0 st/s | final:50.0 v5:50.0 " % b)
raise SystemExit(1 if os.environ.get("STUB_VAL_EXIT1") else rc)
'''

VPY = r'''#!/bin/bash
if [ "${1:-}" = "-I" ] && [ "${2:-}" = "-" ]; then
  cat > /dev/null
  run=$(basename "$PWD")
  echo "snippet $run" >> "$CH_HOME/calls.log"
  for f in ${STUB_APPEND_AT_SNIPPET:-}; do printf '#' >> "$f"; done
  fin=True; [ "${STUB_SNIPPET_BAD:-}" = "$run" ] && fin=False
  echo "evals 333 spacing [15000] finite True"
  echo "final_model.zip 17 219017 $fin"
  echo "best_eval_model/best_model.zip 17 219017 True"
  exit 0
fi
exec python3 "$@"
'''

PATH_STUBS = {
    "taskset": '#!/bin/bash\necho "taskset $*" >> "$CH_HOME/calls.log"\ncase "$1" in -c) shift 2; exec "$@" ;; esac\nexit 0\n',
    "setsid": ('#!/bin/bash\nexec python3 -c \'import os, sys, time; time.sleep(float(os.environ.get("STUB_SETSID_DELAY_S", "0"))); '
               'os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])\' "$@"\n'),
    "flock": ('#!/usr/bin/env python3\nimport fcntl, sys\na = sys.argv[1:]\nop = fcntl.LOCK_UN if "-u" in a else fcntl.LOCK_EX\n'
              'op |= fcntl.LOCK_NB if "-n" in a else 0\nfd = int([x for x in a if not x.startswith("-")][0])\n'
              'try:\n    fcntl.flock(fd, op)\nexcept OSError:\n    sys.exit(1)\n'),
    "ss": '#!/bin/bash\ncat "${STUB_SS_FILE:-/dev/null}"\n',
}


def _proc_stat(busy=0):
    lines = ["cpu  100 0 100 1000 0 0 0 0 0 0"]
    for n in range(28):
        u = 100 + (busy if 8 <= n <= 19 else 0)
        lines.append("cpu%d %d 0 10 %d 0 0 0 0 0 0" % (n, u, 1000))
    return "\n".join(lines) + "\n"


def _w(p, text, mode=0o755):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    p.chmod(mode)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _until(cond, what, timeout=120.0):
    """Wait for a CONDITION (never a fixed sleep): a gate test that can fail on timing can also pass on timing."""
    t = time.time() + timeout
    while not cond():
        if time.time() > t:
            raise AssertionError("timed out after %.0f s waiting for %s" % (timeout, what))
        time.sleep(0.05)


def _group_gone(pg):
    try:
        os.killpg(pg, 0)
    except OSError:
        return True
    return False


class Env:
    """A scratch world: fake home and stubs. No seed-1 tree exists unless a test makes one 'by hand' (make_hand / make_s4): then the
    chain trains all four scenarios itself."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.h = tmp / "chhome"
        self.realhome = tmp / "realhome"
        self.realhome.mkdir()
        self.stubs = tmp / "stubs"
        self.bin = tmp / "bin"
        self.runs = self.h / "uav_pas" / "runs"
        (self.runs / ".pgids").mkdir(parents=True)
        tp = self.h / "uav_pas" / "harness" / "pas"
        _w(tp / "pas_pilot.sh", PILOT)
        _w(tp / "pas_score.sh", SCORE)
        _w(tp / "pas_rescore_spread.sh", SPREAD)
        pr = self.h / "uav_pas" / "analysis" / "inputs" / "pas" / "probes"
        pr.mkdir(parents=True)
        shutil.copy(PROBES_REPO / "pas_metric_spread.py", pr / "pas_metric_spread.py")
        shutil.copy(PROBES_REPO / "spread_summary.py", pr / "spread_summary.py")
        _w(self.h / "pas_tripwire_check" / "pas_tripwire_check.py", CHECKER, 0o644)
        _w(self.h / "pas_validator_s5" / "check_stage11_run.py", VALIDATOR, 0o644)
        _w(self.h / "uav_pas" / "projectairsim_envs" / "gate_racing.py", "X = 1\n", 0o644)
        _w(self.stubs / "mkrun.py", MKRUN, 0o644)
        _w(self.stubs / "mkpay.py", MKPAY, 0o644)
        _w(self.stubs / "vpy", VPY)
        for k, v in PATH_STUBS.items():
            _w(self.bin / k, v)
        _w(tmp / "stat1", _proc_stat(0), 0o644)
        self.pins = tmp / "pins.txt"
        self.write_pins()
        self.hand_procs = []

    def write_pins(self):
        rels = ["uav_pas/training/pas/pas_pilot.sh", "uav_pas/training/pas/pas_score.sh", "uav_pas/training/pas/pas_rescore_spread.sh",
                "uav_pas/analysis/inputs/pas/probes/pas_metric_spread.py", "uav_pas/analysis/inputs/pas/probes/spread_summary.py",
                "uav_pas/projectairsim_envs/gate_racing.py", "pas_tripwire_check/pas_tripwire_check.py",
                "pas_validator_s5/check_stage11_run.py"]
        self.pins.write_text("".join("%s %s\n" % (_sha(self.h / r), r) for r in rels))

    def make_s4(self, alive=False, train_s="0.2"):
        self.make_hand("S4", alive=alive, train_s=train_s)

    def make_hand(self, sc, alive=False, train_s="0.2", score=False, spread=False, values=None, verdict=True):
        """SC's seed-1 run made BY HAND before the chain starts: its run tree (finished, or a live stub launcher), and optionally its two
        score trees and its spread tree (payloads by the stub writer; spread_summary.txt by the REAL spread_summary.py). With `verdict`
        (default) the auditor's written PASS is recorded before the first run, as a fresh start requires for every hand-made seed 1."""
        proc = self._make_hand(sc, alive, train_s, score, spread, values)
        if verdict:
            p = self.run(args=("verdict", sc, "PASS"))
            assert p.returncode == 0, p.stdout
        return proc

    def _make_hand(self, sc, alive, train_s, score, spread, values):
        o = self.runs / ("pas_" + sc.lower())
        run = "pas_%s_ppo_s1" % sc
        ext = {"STUB_VALUES": json.dumps(values)} if values else {}
        if alive:
            o.mkdir(parents=True, exist_ok=True)
            q = self.tmp / ("%s.queue" % sc)
            q.write_text("%s|1\n" % sc)
            env = self.env({"QUEUE": str(q), "OUT": str(o), "ALGO": "ppo", "PAR": "1", "CPUS": "8-19", "STEPS": "5000000",
                            "JIT": "0.1", "STUB_TRAIN_S": train_s})
            proc = subprocess.Popen(["bash", str(self.h / "uav_pas/training/pas/pas_pilot.sh")], env=env,
                                    stdout=open(o / "launcher.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
            self.hand_procs.append(proc)
            if sc == "S4":
                self.s4proc = proc
            _until(lambda: (o / "launcher.pgid").exists() and (self.runs / ".pgids" / ("launcher.%d" % proc.pid)).exists()
                   and "START" in (o / "launcher.log").read_text(), "the hand-made %s launch to start" % sc)
            return proc
        (o / "pids").mkdir(parents=True, exist_ok=True)
        subprocess.run(["python3", str(self.stubs / "mkrun.py"), str(o / run), sc, "1"], check=True, env=self.env())
        (o / "launcher.log").write_text("preflight pas %s ppo: OK %s StubEnv (4,)\nPAS PILOT ppo: 1 runs\n"
                                        "START %s rm=x ports=9100.. cpus=8-19 06:02\nDONE %s 08:10\n"
                                        "PAS PILOT ppo COMPLETE Mon Oct 12 08:10:00 AM +07 2026\n" % (sc, HASH[sc], run, run))
        (o / "launcher.pgid").write_text("%d\n" % FAKE_PG[sc])
        (self.runs / ".pgids" / ("launcher.%d" % FAKE_PG[sc])).write_text("pas_pilot.sh OUT=%s\n" % o)
        if score:
            for rule, sub in (("final", "_eval"), ("best", "_eval_v5rule")):
                (self.runs / (o.name + sub)).mkdir()
                subprocess.run(["python3", str(self.stubs / "mkpay.py"), str(self.runs / (o.name + sub) / (run + ".json")), sc,
                                str(o / run), rule, "0"], check=True, env=self.env(ext))
        if spread:
            sp = self.runs / (o.name + "_spread")
            sp.mkdir()
            for rule in ("final", "best"):
                for r in range(1, 6):
                    subprocess.run(["python3", str(self.stubs / "mkpay.py"), str(sp / ("%s.%s.r%d.json" % (run, rule, r))), sc,
                                    str(o / run), rule, str(r)], check=True, env=self.env(ext))
            (sp / "spread_summary.txt").write_text(subprocess.run(["python3", str(PROBES_REPO / "spread_summary.py"), str(sp)],
                                                                  capture_output=True, text=True, check=True).stdout)
        return None

    def edit_payload(self, path, **kv):
        """Rewrite one payload with fields replaced (contract_hash goes inside `contract`)."""
        d = json.loads(Path(path).read_text())
        for k, v in kv.items():
            if k == "contract_hash":
                d["contract"]["contract_hash"] = v
            else:
                d[k] = v
        Path(path).write_text(json.dumps(d))

    def crash_helper(self, mode, how="raise RuntimeError('stub crash')"):
        """Replace the helper with one that misbehaves on `mode` (by default a Python traceback, exit 1) and runs the real one otherwise."""
        pr = self.h / "uav_pas" / "analysis" / "inputs" / "pas" / "probes"
        shutil.copy(PROBES_REPO / "pas_metric_spread.py", self.stubs / "real_helper.py")
        _w(pr / "pas_metric_spread.py", "import runpy, sys\nif sys.argv[1:2] == [%r]:\n    %s\n"
           "sys.argv[0] = %r\nrunpy.run_path(sys.argv[0], run_name='__main__')\n" % (mode, how, str(self.stubs / "real_helper.py")), 0o644)
        self.write_pins()

    def dlog(self, sc, lines, ladder=True, ladder_values=None):
        """A hand-run amendment-D log at the ONE path the chain accepts (D2), in the real layout (the helper's trigger lines, 20
        "ladder step" lines, then the given last lines), and, with `ladder`, its OUT's ladder/: one payload (+ log) per periodic
        checkpoint of the run, as pas_amendment_d.sh writes them (F3). Ladder values: headline 0.0, reach 100.0 unless given."""
        run = "pas_%s_ppo_s1" % sc
        vals = {HEADLINE[sc]: 0.0, "reach_success_rate": 100.0}
        vals.update(ladder_values or {})
        head = ["%s %s: final median 0 saturated=yes; best median 0 saturated=yes -> TRIGGERED" % (run, HEADLINE[sc]),
                "%s reach_success_rate: final median 100 saturated=yes; best median 100 saturated=yes -> TRIGGERED" % run,
                "TRIGGERED: %s reach_success_rate" % HEADLINE[sc]]
        steps = [250000 * i for i in range(1, 21)]
        head += ["ladder step %d %s %s reach %s 08:%02d:00" % (n, HEADLINE[sc], vals[HEADLINE[sc]], vals["reach_success_rate"], i)
                 for i, n in enumerate(steps)]
        f = self.runs / ("pas_%s_spread_D.log" % sc.lower())
        f.write_text("".join(l + "\n" for l in head + list(lines)))
        if ladder:
            ld = self.runs / ("pas_%s_spread_D" % sc.lower()) / "ladder"
            ld.mkdir(parents=True, exist_ok=True)
            rd = self.runs / ("pas_" + sc.lower()) / run
            for n in steps:
                v = {m: (x(n) if callable(x) else x) for m, x in vals.items()}
                (ld / ("%s.step%d.json" % (run, n))).write_text(json.dumps(_full_payload(sc, rd / "ckpt" / ("rl_%d_steps.zip" % n), v)))
                (ld / ("%s.step%d.log" % (run, n))).write_text("stub eval log\n")
        return str(f)

    def d_repeats(self, sc, step, metric, values, **spoil):
        """The fresh repeats the D script writes for a CHOSEN rung: <OUT>/<run>-step<S>.ladder.r<i>.json (+ .log), full payloads bound
        to rl_<S>_steps.zip of the run (F2); `spoil` overrides payload fields (contract_hash and protocol go inside `contract`)."""
        d = self.runs / ("pas_%s_spread_D" % sc.lower())
        d.mkdir(exist_ok=True)
        rd = self.runs / ("pas_" + sc.lower()) / ("pas_%s_ppo_s1" % sc)
        for i, v in enumerate(values, 1):
            # a real repeat payload carries every metric: the same values for all, so only the CHOSEN line binds a metric to its rung
            pay = _full_payload(sc, rd / "ckpt" / ("rl_%d_steps.zip" % step),
                                {m: v for m in ("completion_rate", "completion_rate_nocontact", "catch_success_rate", "reach_success_rate")})
            for k, x in spoil.items():
                if k in ("contract_hash", "protocol"):
                    pay["contract"][k] = x
                else:
                    pay[k] = x
            (d / ("pas_%s_ppo_s1-step%d.ladder.r%d.json" % (sc, step, i))).write_text(json.dumps(pay))
            (d / ("pas_%s_ppo_s1-step%d.ladder.r%d.log" % (sc, step, i))).write_text("stub eval log\n")

    def env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("CH_", "STUB_", "RESUME", "ACK", "DLOG"))}
        e.update({"HOME": str(self.realhome), "PATH": "%s:%s" % (self.bin, os.environ["PATH"]), "CHAIN_TEST": "1",
                  "CH_HOME": str(self.h), "CH_PINS_FILE": str(self.pins), "CH_VPY": str(self.stubs / "vpy"), "CH_PY3": "python3",
                  "CH_POLL": "0.1", "CH_IDLE_S": "0.01", "CH_PROC_STAT": str(self.tmp / "stat1"), "CH_SHORT_S": "0.05",
                  "CH_PREFLIGHT_TRIES": "1", "CH_PREFLIGHT_GAP_S": "0.05", "CH_START_WAIT_S": "60", "CH_STOP_WAIT_S": "30",
                  "CH_GS_TRIES": "400", "CH_VALPY": "python3",
                  "STUBS": str(self.stubs)})
        e.update(extra or {})
        return e

    def run(self, extra=None, args=("run",), timeout=240):
        p = subprocess.run(["bash", str(DRIVER), *args], env=self.env(extra), capture_output=True, text=True, timeout=timeout,
                           start_new_session=True)
        self.last = p
        return p

    def status(self):
        f = self.runs / "pas_chain_status.txt"
        return f.read_text().splitlines() if f.exists() else []

    def state(self):
        f = self.runs / "pas_chain" / "state"
        return f.read_text().splitlines() if f.exists() else []

    def calls(self):
        f = self.h / "calls.log"
        return f.read_text().splitlines() if f.exists() else []

    def recorded_pgids(self):
        return [int(l.split()[2]) for l in self.state() if l.startswith("PGID ") and l.split()[2].isdigit()]

    def cleanup(self):
        for g in self.recorded_pgids() + [x.pid for x in self.hand_procs]:
            if g and g < 9999990:
                try:
                    os.killpg(g, signal.SIGKILL)
                except OSError:
                    pass


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.cleanup()


def _halt(e):
    return [l for l in e.status() if " HALT " in l]


def _step_seconds(e, step):
    """Seconds from a step's START status line to its (last) HALT line, read from the stamps the driver wrote."""
    import datetime
    def t(l):
        return datetime.datetime.strptime(l.split()[0], "%Y-%m-%dT%H:%M:%S%z")
    a = [l for l in e.status() if " START %s " % step in l + " "][-1]
    b = [l for l in e.status() if " HALT %s " % step in l][-1]
    return (t(b) - t(a)).total_seconds()


def _values(sc, rule, metric, vals):
    return json.dumps({sc: {rule: {metric: vals}}})


# ------------------------------------------------------------------------------------------------------------------ static
def test_driver_parses_and_ends_with_main():
    assert subprocess.run(["bash", "-n", str(DRIVER)]).returncode == 0
    lines = [l for l in DRIVER.read_text().splitlines() if l.strip()]
    assert lines[-1] == 'main "$@"; exit $?'


# The driver's pins record the bytes deployed on host_A 2026-10-12, which the reported pas runs used. The repo copies of these
# four moved later (ba80a1a8, db7f8050, c7d21f31, 62fdd54a, c16b52e1, 73251365), so their pins are frozen here instead of
# compared with the repo bytes: re-pinning the driver to anything else fails.
DEPLOYED_SINCE_MOVED = {
    "harness/cpu/ablation_train.py": "57da71d210e33fe8734419cb7d4a4d50310f86893409f406746ca7f140c24d23",
    "harness/cpu/ablation_eval.py": "1996e23095d410bd97759dc178c8e85babf02d4644db6012d8675e7820d3f213",
    "analysis/inputs/pas/probes/pas_tripwire_check.py": "aa991e65d4948bc7bc5245aa44c4f77dd85d0008a0f7b39fb2851d6118794e13",
    "analysis/inputs/probes/check_stage11_run.py": "73194de3a6af4f6191a012bab54b494f1dd8b8f901960cf4bd0eadce1dce186c",
}


def test_pins_equal_the_repo_bytes():
    # every pinned file exists in the repo with the same sha256 (repo = host_A, read 2026-10-12); a typo or a moved file fails here.
    # The four files of DEPLOYED_SINCE_MOVED instead keep their frozen deployed pin (see the comment above it).
    text = DRIVER.read_text()
    block = text.split("pins_builtin() {", 1)[1].split("EOF\n}", 1)[0]
    pins = re.findall(r"^([0-9a-f]{64}) (\S+)$", block, re.M)
    assert len(pins) == 26
    where = {"pas_tripwire_check/pas_tripwire_check.py": "analysis/inputs/pas/probes/pas_tripwire_check.py",
             "pas_validator_s5/check_stage11_run.py": "analysis/inputs/probes/check_stage11_run.py"}
    seen = set()
    for sha, rel in pins:
        repo_rel = where.get(rel, rel[len("uav_pas/"):] if rel.startswith("uav_pas/") else None)
        assert repo_rel, rel
        seen.add(repo_rel)
        if repo_rel in DEPLOYED_SINCE_MOVED:
            assert sha == DEPLOYED_SINCE_MOVED[repo_rel], rel
        else:
            assert _sha(ROOT / repo_rel) == sha, rel
    assert set(DEPLOYED_SINCE_MOVED) <= seen, sorted(set(DEPLOYED_SINCE_MOVED) - seen)
    assert sorted(r for _, r in pins if r.startswith("uav_pas/projectairsim_envs/")) == sorted(
        "uav_pas/projectairsim_envs/" + p.name for p in (ROOT / "projectairsim_envs").glob("*.py"))


def test_hashes_limits_and_headlines_match_the_plan_sources():
    t = DRIVER.read_text()
    val = (ROOT / "analysis/inputs/probes/check_stage11_run.py").read_text()
    for sc, h in HASH.items():
        assert '%s) echo %s' % (sc, h) in t
        assert '("pas", "%s", "ppo"): {"%s"}' % (sc, h) in val
    import math
    for sc, rate in (("S4", 664.5), ("S6", 611.1), ("S8", 609.8), ("S7", 481.0)):
        lim = math.ceil(1.8 * 5e6 / rate / 3600 * 10 - 1e-9) / 10
        assert re.search(r"%s\) echo %s ;;" % (sc, lim), t), (sc, lim)
    ss = (PROBES_REPO / "spread_summary.py").read_text()
    for sc, m in HEADLINE.items():
        assert '"%s": "%s"' % (sc, m) in ss


def test_snippet_is_v6_edits_verbatim():
    plan = (ROOT / "analysis/inputs/pas/S5_SEEDS_2_5_PLAN.md").read_text()
    code = plan.split("taskset -c 8-19 nice -n 10 ~/pas/venv/bin/python -I - <<'PY'\n", 1)[1].split("  PY\n", 1)[0]
    body = "\n".join(l[2:] for l in code.splitlines())
    drv = DRIVER.read_text().split("\"$VPY\" -I - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    assert drv == body


def test_never_kills_by_name_never_deploys_never_touches_host_C_or_results():
    code = "\n".join(l for l in DRIVER.read_text().splitlines() if not l.lstrip().startswith("#"))
    for bad in ("pkill", "killall", "resultsV3", "ssh ", "scp ", "rsync", "<ip>", "rm -rf"):
        assert bad not in code, bad
    assert not re.search(r"(^|[\s;|&(])(cp|install|ln)\s", code, re.M)   # it copies nothing anywhere (no deploy)
    assert not re.search(r"kill [^\n]*\$\(pgrep", code)
    assert not re.search(r"(bash|sh)\s+\S*pas_amendment_d\.sh", code)
    assert not re.search(r"local [a-z_]+=\S*\s+[a-z_]+=\S*\$\{?[a-z_]+", code)   # the `local a=$1 b=${a}` trap (2026-10-05)


def test_production_refuses_test_overrides(tmp_path):
    e = {k: v for k, v in os.environ.items() if not k.startswith("CH_")}
    e.update({"HOME": str(tmp_path), "CH_POLL": "1"})
    p = subprocess.run(["bash", str(DRIVER), "run"], env=e, capture_output=True, text=True, timeout=30)
    assert p.returncode == 2 and "REFUSE: CH_POLL is set" in p.stdout
    assert not (tmp_path / "uav_pas").exists()


def test_test_mode_refuses_the_real_home(tmp_path):
    e = {k: v for k, v in os.environ.items() if not k.startswith("CH_")}
    e.update({"HOME": str(tmp_path), "CHAIN_TEST": "1", "CH_HOME": str(tmp_path)})
    p = subprocess.run(["bash", str(DRIVER), "run"], env=e, capture_output=True, text=True, timeout=30)
    assert p.returncode == 2 and "real home" in p.stdout


# ------------------------------------------------------------------------------------------------------------------ the whole chain
def test_happy_path_runs_everything_in_order(env):
    p = env.run()
    assert p.returncode == 0, p.stdout[-3000:]
    st = env.status()
    assert all(STAMP.match(l) for l in st), [l for l in st if not STAMP.match(l)][:3]
    assert (env.runs / "pas_chain_status.last").read_text().strip() == st[-1]
    assert " COMPLETE chain " in st[-1]
    pilots = [c for c in env.calls() if c.startswith("pilot run")]
    assert [c.split("QUEUE=")[1].split("OUT=")[0].strip() for c in pilots] == [
        "S4|1", "S6|1", "S8|1", "S7|1", "S4|2 S6|2 S8|2 S7|2", "S4|3 S6|3 S8|3 S7|3"]
    for c in pilots:
        assert "ALGO=ppo PAR=1 CPUS=8-19 STEPS=5000000 JIT=0.1" in c
    scores = [c for c in env.calls() if c.startswith("score ")]
    assert [re.search(r"SCEN=(.*) SEEDS=(\S+)", c).groups() for c in scores] == [
        ("S4", "1"), ("S6", "1"), ("S8", "1"), ("S7", "1"), ("S4 S6 S8 S7", "2"), ("S4 S6 S8 S7", "3")]
    spreads = [c for c in env.calls() if c.startswith("spread ")]
    assert [re.search(r"RUNS=(\S+)", c).group(1) for c in spreads] == ["pas_%s_ppo_s1" % s for s in ("S4", "S6", "S8", "S7")]
    assert all("REPEATS=5" in c and "CPUS=8-19" in c for c in spreads)
    checks = [c.split()[1] for c in env.calls() if c.startswith("checker ")]
    assert checks == ["pas_%s_ppo_s1" % s for s in ("S4", "S6", "S8", "S7")] + \
        ["pas_%s_ppo_s%d" % (s, k) for k in (2, 3) for s in ("S4", "S6", "S8", "S7")]
    assert all("steps=5000000" in c for c in env.calls() if c.startswith("checker "))
    for sc in ("S4", "S6", "S8", "S7"):
        assert any(l.startswith("ADMIT %s " % sc) for l in env.state())
        assert ("hash=%s" % HASH[sc]) in "\n".join(c for c in env.calls() if c.startswith("checker pas_%s" % sc))
    # every group the chain started was recorded in the state AND in the registry under the pas_pilot.sh naming
    for l in env.state():
        if l.startswith("PGID ") and l.split()[1] in ("launcher", "scorer", "spread") and "adopted" not in l:
            assert (env.runs / ".pgids" / ("%s.%s" % (l.split()[1], l.split()[2]))).exists(), l
    # the helper read the reach gate on S4 S6 S7 and not on S8; the snippet ran for all 12 runs
    sp = env.runs / "pas_chain" / "spread"
    assert sorted(p.name for p in sp.glob("*.reach.txt")) == ["S4.reach.txt", "S6.reach.txt", "S7.reach.txt"]
    assert len([c for c in env.calls() if c.startswith("snippet ")]) >= 12
    assert not list(env.runs.glob("**/resultsV3"))
    # every launch and every gate goes through `taskset -c 8-19` (the stub logs each call): one taskset line per launched script
    ts = [c for c in env.calls() if c.startswith("taskset ")]
    assert ts and all(c.startswith(("taskset -c 8-19 ", "taskset -cp 8-19 ")) for c in ts), [c for c in ts if "8-19" not in c][:3]
    def n_ts(word, exclude=None):
        return len([c for c in ts if word in c and (exclude is None or exclude not in c)])
    assert n_ts("pas_pilot.sh", "stop_all") == len(pilots) == 6
    assert n_ts("pas_score.sh") == len(scores) == 6
    assert n_ts("pas_rescore_spread.sh") == len(spreads) == 4
    assert n_ts("pas_tripwire_check.py") == len([c for c in env.calls() if c.startswith("checker ")]) == 12
    # 6 validator steps + the ADMIT recompute's validator run of each seed 1 (ruling C)
    assert n_ts("check_stage11_run.py") == len([c for c in env.calls() if c.startswith("validator ")]) == 10
    assert n_ts(" -I -") == len([c for c in env.calls() if c.startswith("snippet ")])
    # the helper: headline + reach (S4 S6 S7) or headline (S8), at the spread step AND again at the D-trigger step, plus 4 `triggers`
    assert n_ts("pas_metric_spread.py") == 2 * (2 + 2 + 1 + 2) + 4
    # the validator ran under the pinned interpreter, and its version is in the status log
    assert len([l for l in st if " INFO " in l and re.search(r"validator interpreter python3: Python 3\.\d+", l)]) == 10
    assert not any(" adopted" in l for l in env.state() if l.startswith("TREE "))   # nothing made by hand: nothing adopted


def test_s4_launch_made_by_hand_is_adopted_and_waited_for(env):
    env.make_s4(alive=True, train_s="2")                         # with its pre-run verdict (doubt 1)
    p = env.run({"CH_LIMITS": "S4=0.01"})
    assert p.returncode == 0, p.stdout[-3000:]
    assert any(l.startswith("ADMIT S4") for l in env.state())
    assert len([c for c in env.calls() if c.startswith("pilot run QUEUE=S4|1")]) == 1   # only the hand launch
    assert "adopting the S4 launch made by hand" in "\n".join(env.status())


def test_s4_adopted_run_past_its_wall_limit_is_stopped_by_pgid(env):
    env.make_s4(alive=True, train_s="300")
    pg = env.s4proc.pid
    p = env.run({"CH_LIMITS": "S4=0.0005"})
    assert p.returncode == 15, p.stdout[-2000:]
    assert not [l for l in env.status() if "needed KILL" in l]   # TERM ended it, well inside the 30 s stop wait
    _until(lambda: _group_gone(pg), "the adopted S4 group to be gone", 30)
    assert "pilot stop_all OUT=%s" % (env.runs / "pas_s4") in env.calls()
    assert not (env.runs / "pas_s4_eval").exists()


def test_s4_scored_and_spread_by_hand_are_adopted_not_rerun(env):
    env.make_hand("S4", score=True, spread=True)
    o = env.runs / "pas_s4"
    sp = env.runs / "pas_s4_spread"
    p = env.run()
    assert p.returncode == 0, p.stdout[-3000:]
    assert not [c for c in env.calls() if c.startswith(("score SRC=%s " % o, "spread SRC=%s " % o, "pilot run QUEUE=S4|1"))]
    for t in (o, env.runs / "pas_s4_eval", env.runs / "pas_s4_eval_v5rule", sp):
        assert any(l.startswith("TREE %s adopted" % t) for l in env.state()), t


# ------------------------------------------------------------------------------------------------------------------ halts
def _nothing_after(e, tree):
    assert not (e.runs / tree).exists(), tree


def test_checker_report_halts(env):
    p = env.run({"STUB_CHECK_REPORT": "pas_S6_ppo_s1"})
    assert p.returncode == 10
    h = _halt(env)
    assert len(h) == 1 and "S6.s1.check" in h[0] and "1 report" in h[0]
    _nothing_after(env, "pas_s6_eval")
    _nothing_after(env, "pas_s8")


def test_checker_stop_halts(env):
    p = env.run({"STUB_CHECK_STOP": "pas_S4_ppo_s1"})
    assert p.returncode == 10 and "S4.s1.check" in _halt(env)[0]
    _nothing_after(env, "pas_s4_eval")
    _nothing_after(env, "pas_s6")


def test_snippet_failure_halts(env):
    p = env.run({"STUB_SNIPPET_BAD": "pas_S6_ppo_s1"})
    assert p.returncode == 10 and "S6.s1." in _halt(env)[0] and "weights line" in _halt(env)[0]


def test_ckpt_count_halts(env):
    p = env.run({"STUB_CKPT_N_pas_S6_ppo_s1": "19"})
    assert p.returncode == 10 and "ckpt count 19" in _halt(env)[0]


def test_meta_hash_halts(env):
    p = env.run({"STUB_META_HASH_pas_S6_ppo_s1": "0000000000000000"})
    assert p.returncode == 10 and "meta contract_hash" in _halt(env)[0]


def test_launcher_preflight_hash_halts_and_stops(env):
    p = env.run({"STUB_HASH_S6": "ffffffffffffffff", "STUB_TRAIN_S_S6": "120"})
    assert p.returncode == 10 and "launcher pre-flight for S6" in _halt(env)[0]
    assert "pilot stop_all OUT=%s" % (env.runs / "pas_s6") in env.calls()
    assert not (env.runs / "pas_s6" / "pas_S6_ppo_s1" / "final_model.zip").exists()


def test_launcher_fail_line_halts(env):
    p = env.run({"STUB_PILOT_FAIL": "pas_S6_ppo_s1"})
    assert p.returncode == 18 and "FAIL pas_S6_ppo_s1" in _halt(env)[0]


def test_launcher_without_complete_halts(env):
    p = env.run({"STUB_PILOT_NOCOMPLETE": "1"})
    assert p.returncode == 18 and "COMPLETE" in _halt(env)[0]


def test_wall_limit_stops_the_recorded_group(env):
    # the run trains far longer than the stop wait (30 s): only a TERM can end it in time, so "no KILL" proves the TERM was sent
    p = env.run({"CH_LIMITS": "S6=0.0003", "STUB_TRAIN_S_S6": "300"})
    assert p.returncode == 15, p.stdout[-2000:]
    assert "wall limit" in _halt(env)[0]
    # it fires WITHIN the limit (0.0003 h = 1 s) plus slack, not merely before the stub ends: a limit 100 x too long would take 108 s
    assert _step_seconds(env, "S6.s1.train") <= 25, _step_seconds(env, "S6.s1.train")
    pg = [int(l.split()[2]) for l in env.state() if l.startswith("PGID launcher") and "S6.s1.train" in l][0]
    assert _group_gone(pg)   # stop_group returned only after the group was gone (TERM path)
    assert "pilot stop_all OUT=%s" % (env.runs / "pas_s6") in env.calls()
    assert not [l for l in env.status() if "needed KILL" in l]   # TERM, not the KILL fallback, ended it


def test_score_payload_hash_halts(env):
    p = env.run({"STUB_PAY_HASH_pas_S6_ppo_s1": "0123456789abcdef"})
    assert p.returncode == 10 and "contract hash" in _halt(env)[0] and "S6.s1.score" in _halt(env)[0]
    _nothing_after(env, "pas_s6_spread")


def test_payload_ckpt_mismatch_halts(env):
    p = env.run({"STUB_PAY_CKPT_pas_S8_ppo_s1": str(env.runs / "pas_s8" / "pas_S8_ppo_s1" / "ckpt" / "rl_250000_steps.zip")})
    assert p.returncode == 10 and "ckpt" in _halt(env)[0] and "S8.s1.score" in _halt(env)[0]


def test_hollow_payload_halts(env):
    p = env.run({"STUB_SCORE_HOLLOW": "pas_S6_ppo_s1"})
    assert p.returncode == 10 and "hollow" in _halt(env)[0]


def test_scorer_fail_line_halts(env):
    p = env.run({"STUB_SCORE_FAIL": "pas_S6_ppo_s1"})
    assert p.returncode == 18 and "FAIL pas_S6_ppo_s1 v6rule" in _halt(env)[0]


def test_scorer_nonzero_exit_halts(env):
    p = env.run({"STUB_SCORE_EXIT": "1"})
    assert p.returncode == 18 and "S4.s1.score" in _halt(env)[0]


def test_reach_spread_fail_is_a_stop_to_pi(env):
    v = _values("S6", "best", "reach_success_rate", [40.0, 41.0, 44.0, 40.0, 40.0])
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 11 and "STOP to the PI" in _halt(env)[0] and "S6.s1.spread" in _halt(env)[0]
    _nothing_after(env, "pas_s8")
    p = env.run({"RESUME": "1", "ACK": "S6.s1.spread", "ACK_DO": "after"})   # past a STOP to the PI: never
    assert p.returncode == 2 and "it halted 11" in p.stdout
    p = env.run({"RESUME": "1", "ACK": "S6.s1.spread", "ACK_DO": "redo"})    # and never re-run into a pass (B1)
    assert p.returncode == 2 and "it halted 11" in p.stdout
    assert not any(l.startswith("ADMIT S6") for l in env.state())


def test_headline_spread_fail_is_a_stop_to_pi(env):
    v = _values("S8", "final", "catch_success_rate", [30.0, 30.0, 30.0, 30.0, 33.5])
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 11 and "S8.s1.spread" in _halt(env)[0]


def test_spread_exactly_three_points_passes(env):
    v = _values("S6", "final", "reach_success_rate", [40.0, 43.0, 41.0, 40.0, 42.0])
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 0, p.stdout[-2000:]


def test_reach_not_gated_on_s8(env):
    v = _values("S8", "final", "reach_success_rate", [10.0, 50.0, 90.0, 10.0, 10.0])
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 0, p.stdout[-2000:]


def test_spread_incomplete_metric_halts(env):
    v = _values("S7", "final", "reach_success_rate", None)
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 12 and "INCOMPLETE" in _halt(env)[0] and "S7.s1.spread" in _halt(env)[0]


def test_missing_repeat_halts_before_the_gates(env):
    p = env.run({"STUB_SPREAD_N": "4"})
    assert p.returncode == 10 and "S4.s1.spread" in _halt(env)[0] and "r5.json" in _halt(env)[0]


def test_d_trigger_halts_and_resume_after_admits(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 2.0}}})
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 13 and "amendment D triggered for S6" in _halt(env)[0] and "completion_rate" in _halt(env)[0]
    assert not any(l.startswith("ADMIT S6") for l in env.state())
    _nothing_after(env, "pas_s8")
    p = env.run({"RESUME": "1"})
    assert p.returncode == 2 and "ACK=S6.s1.dtrigger" in p.stdout
    p = env.run({"RESUME": "1", "ACK": "S6.s1.validator", "ACK_DO": "after"})
    assert p.returncode == 2
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after"})          # no DLOG: refused
    assert p.returncode == 2 and "needs DLOG" in p.stdout
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6)})
    assert p.returncode == 0, p.stdout[-3000:]
    assert any(l.startswith("ADMIT S6") for l in env.state())
    assert any(l.startswith("ACK S6.s1.dtrigger after code=13 last=13 dlog=") for l in env.state())
    assert "S6|2" in [c for c in env.calls() if c.startswith("pilot run QUEUE=S4|2")][0]


def test_payload_gone_after_the_spread_step_halts_at_dtrigger(env):
    # a spread payload vanishes after the spread step passed (the validator stub removes it): the D-trigger step re-gates the files
    # before any ADMIT, so the payload gate halts it (10); `after` needs a D-trigger halt, so no ADMIT that way either (B1a)
    gone = env.runs / "pas_s6_spread" / "pas_S6_ppo_s1.best.r3.json"
    p = env.run({"STUB_VAL_RM": str(gone)})
    assert p.returncode == 10 and "S6.s1.dtrigger" in _halt(env)[0] and "r3.json" in _halt(env)[0]
    assert not any(l.startswith("ADMIT S6") for l in env.state())
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", [])})
    assert p.returncode == 2 and "to be a D trigger (13)" in p.stdout
    assert not any(l.startswith("ADMIT S6") for l in env.state())


def test_trigger_helper_crash_is_not_evaluable(env):
    env.crash_helper("triggers")
    p = env.run()
    assert p.returncode == 14 and "S4.s1.dtrigger" in _halt(env)[0]
    assert not any(l.startswith("ADMIT S4") for l in env.state())
    def triggers_runs():
        return len([c for c in env.calls() if c.startswith("taskset ") and "pas_metric_spread.py triggers" in c])
    n, before = triggers_runs(), env.state()
    for do in ("after", "redo"):   # a step that halted 14 can only be dropped: refused on BEHAVIOUR (M4), not only by its message
        p = env.run({"RESUME": "1", "ACK": "S4.s1.dtrigger", "ACK_DO": do})
        assert p.returncode == 2 and "it halted 14" in p.stdout
        assert env.state() == before and triggers_runs() == n          # nothing written, the helper not run again
        assert " TEST REFUSE S4.s1.dtrigger " in env.status()[-1]       # the refusal is in the status file (F8)
    assert not any(l.startswith("ADMIT S4") for l in env.state())


def test_s4_registry_not_naming_its_tree_halts(env):
    env.make_s4()
    (env.runs / ".pgids" / "launcher.9999999").write_text("pas_pilot.sh OUT=%s\n" % (env.runs / "pas_s5"))
    p = env.run()
    assert p.returncode == 10 and "S4 adoption" in _halt(env)[0]
    assert not [c for c in env.calls() if c.startswith("checker ")]


def test_d_trigger_at_the_high_end(env):
    v = json.dumps({"S4": {"final": {"reach_success_rate": 100.0}, "best": {"reach_success_rate": 95.0}}})
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 13 and "reach_success_rate" in _halt(env)[0]


def test_one_saturated_checkpoint_does_not_trigger(env):
    v = json.dumps({"S4": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 6.0}}})
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 0, p.stdout[-2000:]


def test_drop_removes_the_scenario_from_seeds_2_3(env):
    v = _values("S8", "best", "catch_success_rate", [10.0, 20.0, 10.0, 10.0, 10.0])
    assert env.run({"STUB_VALUES": v}).returncode == 11
    p = env.run({"RESUME": "1", "ACK": "S8.s1.spread", "ACK_DO": "drop"})
    assert p.returncode == 0, p.stdout[-3000:]
    q = [c.split("QUEUE=")[1].split("OUT=")[0].strip() for c in env.calls() if c.startswith("pilot run")]
    assert q[-2:] == ["S4|2 S6|2 S7|2", "S4|3 S6|3 S7|3"]
    assert not any(c.startswith("checker pas_S8_ppo_s2") for c in env.calls())


def test_validator_bad_halts(env):
    p = env.run({"STUB_VAL_BAD": "pas_S6_ppo_s1"})
    assert p.returncode == 10 and "validator" in _halt(env)[0]


def test_validator_silent_on_a_run_halts(env):
    p = env.run({"STUB_VAL_SKIP": "pas_S7_ppo_s3"})
    assert p.returncode == 10 and "pas_S7_ppo_s3" in _halt(env)[0] and "seed3.validator" in _halt(env)[0]


# ------------------------------------------------------------------------------------------------------------------ seed phase
def test_seed_phase_fail_mid_queue_stops_launcher_and_scorer(env):
    p = env.run({"STUB_PILOT_FAIL": "pas_S6_ppo_s2", "STUB_TRAIN_S_pas_S8_ppo_s2": "120"})
    assert p.returncode == 18 and "seed2.train" in _halt(env)[0]
    o = env.runs / "pas_s4s8_seed2"
    assert "pilot stop_all OUT=%s" % o in env.calls() and "pilot stop_all OUT=%s_eval" % o in env.calls()
    for g in [int(l.split()[2]) for l in env.state() if l.startswith("PGID ") and "seed2.train" in l]:
        _until(lambda: _group_gone(g), "group %d to be gone" % g, 30)
    assert not (o / "pas_S8_ppo_s2" / "final_model.zip").exists()


def test_seed_phase_checks_payloads_as_runs_finish(env):
    # S7 s3 trains for 20 s: the bad S4 s3 payload must halt the phase WHILE it trains, not at its end
    p = env.run({"STUB_PAY_HASH_pas_S4_ppo_s3": "0123456789abcdef", "STUB_TRAIN_S_pas_S7_ppo_s3": "120"})
    assert p.returncode == 10 and "seed3.train" in _halt(env)[0] and "pas_S4_ppo_s3" in _halt(env)[0]
    assert not (env.runs / "pas_s4s8_seed3" / "pas_S7_ppo_s3" / "final_model.zip").exists()


def test_seed_phase_checker_report_halts(env):
    p = env.run({"STUB_CHECK_REPORT": "pas_S8_ppo_s2"})
    assert p.returncode == 10 and "seed2.check" in _halt(env)[0]


# ------------------------------------------------------------------------------------------------------------------ pre-flight
def test_listener_on_9xxx_halts_before_the_launch(env):
    f = env.tmp / "ss.txt"
    f.write_text("LISTEN 0 4096 127.0.0.1:9136 0.0.0.0:*\n")
    p = env.run({"STUB_SS_FILE": str(f)})
    assert p.returncode == 16 and "9136" in _halt(env)[0] and "S4.s1.train" in _halt(env)[0]
    _nothing_after(env, "pas_s4")


def test_listener_outside_9xxx_is_fine(env):
    f = env.tmp / "ss.txt"
    f.write_text("LISTEN 0 4096 127.0.0.1:631 0.0.0.0:*\nLISTEN 0 4096 [::1]:10000 [::]:*\n")
    assert env.run({"STUB_SS_FILE": str(f)}).returncode == 0


def test_pin_mismatch_halts(env):
    (env.h / "uav_pas" / "projectairsim_envs" / "gate_racing.py").write_text("X = 2\n")
    p = env.run()
    assert p.returncode == 16 and "gate_racing.py" in _halt(env)[0]


def test_stale_pyc_halts(env):
    src = env.h / "uav_pas" / "projectairsim_envs" / "gate_racing.py"
    pc = src.parent / "__pycache__"
    pc.mkdir()
    st_ = src.stat()
    hdr = b"\xcb\r\r\n" + (0).to_bytes(4, "little") + ((int(st_.st_mtime) - 7) & 0xFFFFFFFF).to_bytes(4, "little") + \
        st_.st_size.to_bytes(4, "little")
    (pc / "gate_racing.cpython-312.pyc").write_bytes(hdr + b"\0" * 8)
    p = env.run()
    assert p.returncode == 16 and "stale pyc" in _halt(env)[0]


def test_current_pyc_is_fine(env):
    src = env.h / "uav_pas" / "projectairsim_envs" / "gate_racing.py"
    pc = src.parent / "__pycache__"
    pc.mkdir()
    st_ = src.stat()
    hdr = b"\xcb\r\r\n" + (0).to_bytes(4, "little") + (int(st_.st_mtime) & 0xFFFFFFFF).to_bytes(4, "little") + \
        st_.st_size.to_bytes(4, "little")
    (pc / "gate_racing.cpython-312.pyc").write_bytes(hdr + b"\0" * 8)
    assert env.run().returncode == 0


def test_probes_pycache_halts(env):
    (env.h / "uav_pas" / "analysis" / "inputs" / "pas" / "probes" / "__pycache__").mkdir()
    assert env.run().returncode == 16


def test_busy_cores_halt(env):
    _w(env.tmp / "stat2", _proc_stat(busy=500), 0o644)
    p = env.run({"CH_PROC_STAT2": str(env.tmp / "stat2")})
    assert p.returncode == 16 and "busy" in _halt(env)[0]


def test_blocks_process_halts(env):
    # the pre-flight's pgrep is host-wide: the stand-in must never outlive this test (killed by group in teardown, then reaped)
    b = subprocess.Popen(["bash", "-c", "exec -a Blocks-Linux-Shipping sleep 120"], start_new_session=True)
    env.hand_procs.append(b)
    try:
        _until(lambda: "Blocks-Linux-Shipping" in subprocess.run(["ps", "-o", "args=", "-p", str(b.pid)], capture_output=True,
                                                                 text=True).stdout, "the Blocks stand-in to show its name")
        p = env.run()
        assert p.returncode == 16 and "Blocks" in _halt(env)[0]
    finally:
        try:
            os.killpg(b.pid, signal.SIGKILL)
        except OSError:
            pass
        b.wait(timeout=30)
    assert subprocess.run(["ps", "-o", "args=", "-p", str(b.pid)], capture_output=True, text=True).stdout.strip() == ""


# ------------------------------------------------------------------------------------------------------------------ start, resume, stop
def test_existing_tree_refuses_a_fresh_start(env):
    (env.runs / "pas_s4s8_seed2").mkdir()
    p = env.run()
    assert p.returncode == 2 and "pas_s4s8_seed2 exists" in p.stdout
    assert not env.status()


def test_live_pas_group_refuses(env):
    q = env.tmp / "x"
    x = subprocess.Popen(["bash", str(env.h / "uav_pas/training/pas/pas_score.sh")],
                         env=env.env({"SRC": str(q), "SCEN": "S5", "SEEDS": "9", "HOURS": "1", "POLL": "1", "CPUS": "8-19",
                                      "ALGO": "ppo"}), start_new_session=True, stdout=subprocess.DEVNULL)
    try:
        _until(lambda: (env.runs / ".pgids" / ("scorer.%d" % x.pid)).exists(), "the foreign scorer's registry entry")
        p = env.run()
        assert p.returncode == 2 and "live pas group" in p.stdout
    finally:
        os.killpg(x.pid, signal.SIGKILL)


def test_not_a_group_leader_refuses(env):
    p = subprocess.run(["bash", str(DRIVER), "run"], env=env.env(), capture_output=True, text=True, timeout=30)
    assert p.returncode == 2 and "setsid" in p.stdout


def test_stop_file_halts_at_the_next_transition_and_resume_needs_no_ack(env):
    stopf = env.runs / "pas_chain.STOP"
    p = env.run({"STUB_CHECK_TOUCH": str(stopf)})
    assert p.returncode == 17 and "STOP file" in _halt(env)[0] and "before S4.s1.snippet" in _halt(env)[0]
    p = env.run({"RESUME": "1"})
    assert p.returncode == 2 and "STOP file" in p.stdout
    stopf.unlink()
    p = env.run({"RESUME": "1"})
    assert p.returncode == 0, p.stdout[-3000:]


def test_resume_refuses_an_unnamed_tree(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    (env.runs / "pas_s8_spread").mkdir()
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6)})
    assert p.returncode == 2 and "pas_s8_spread exists but the state names no such tree" in p.stdout


def test_second_driver_refuses(env):
    a = subprocess.Popen(["bash", str(DRIVER), "run"], env=env.env({"STUB_TRAIN_S_S6": "300"}), start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _until(lambda: (env.runs / "pas_chain" / "state").exists(), "the first driver's state")   # it holds the lock by then
        p = env.run({"RESUME": "1"})
        assert p.returncode == 2 and "another pas_chain.sh" in p.stdout
    finally:
        os.killpg(a.pid, signal.SIGTERM)
        a.wait(timeout=30)


def test_signal_writes_a_halt_line(env):
    a = subprocess.Popen(["bash", str(DRIVER), "run"], env=env.env({"STUB_TRAIN_S_S6": "300"}), start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _until(lambda: any("S6.s1.train" in l and "launcher pre-flight printed" in l for l in env.status()), "the S6 launcher's pre-flight")
    os.killpg(a.pid, signal.SIGTERM)
    assert a.wait(timeout=30) == 143
    assert "HALT signal" in env.status()[-1]
    p = env.run({"RESUME": "1"})
    assert p.returncode == 2 and "live pas group" in p.stdout   # the S6 launcher still trains in its own session


# ------------------------------------------------------------------------------------------------------------------ host_C claims
def test_claim_takes_a_run_off_the_host_A_queue(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13          # S4 admitted, S6 halted at D
    p = env.run(args=("claim", "pas_S6_ppo_s2"))
    assert p.returncode == 2 and "not chain-admitted" in p.stdout
    p = env.run(args=("claim", "pas_S4_ppo_s2"))                  # chain-admitted, but no written verdict recorded yet
    assert p.returncode == 2 and "no 'VERDICT S4 PASS'" in p.stdout
    assert env.run(args=("verdict", "S6", "PASS")).returncode == 2   # S6 is not chain-admitted: nothing to pass
    assert env.run(args=("verdict", "S4")).returncode == 2           # only the word PASS is recorded
    p = env.run(args=("verdict", "S4", "PASS"))
    assert p.returncode == 0, p.stdout
    assert any(l.startswith("VERDICT S4 PASS") for l in env.state())
    assert env.run(args=("verdict", "S4", "PASS")).returncode == 2   # once
    p = env.run(args=("claim", "pas_S4_ppo_s2"))
    assert p.returncode == 0, p.stdout
    assert env.run(args=("claim", "pas_S4_ppo_s2")).returncode == 2
    assert env.run(args=("claim", "pas_S4_ppo_s4")).returncode == 2
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6)})
    assert p.returncode == 0, p.stdout[-3000:]
    q = [c.split("QUEUE=")[1].split("OUT=")[0].strip() for c in env.calls() if c.startswith("pilot run")]
    assert q[-2:] == ["S6|2 S8|2 S7|2", "S4|3 S6|3 S8|3 S7|3"]
    assert any(l.startswith("COMPOSED seed2 host_A=S6,S8,S7 host_C=pas_S4_ppo_s2") for l in env.state())
    assert not any(c.startswith("checker pas_S4_ppo_s2") for c in env.calls())
    p = env.run(args=("claim", "pas_S7_ppo_s3"))
    assert p.returncode == 2 and "already composed" in p.stdout


def test_status_is_read_only(env):
    assert env.run({"STUB_CHECK_STOP": "pas_S4_ppo_s1"}).returncode == 10
    before = (env.runs / "pas_chain_status.txt").read_text()
    p = env.run(args=("status",))
    assert p.returncode == 0 and "pending step: S4.s1.check" in p.stdout
    assert (env.runs / "pas_chain_status.txt").read_text() == before


# ------------------------------------------------------------------------------------------------------------------ review fixes
def test_adopted_s4_that_ended_hours_ago_is_not_a_wall_limit(env):
    env.make_s4()
    t = time.time() - 5 * 3600
    os.utime(env.runs / "pas_s4" / "launcher.pgid", (t, t))
    p = env.run({"STUB_CHECK_STOP": "pas_S4_ppo_s1"})
    assert p.returncode == 10 and "S4.s1.check" in _halt(env)[0]


def test_reused_s4_pgid_is_never_signalled(env):
    env.make_s4()
    x = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (env.runs / "pas_s4" / "launcher.pgid").write_text("%d\n" % x.pid)
        (env.runs / ".pgids" / ("launcher.%d" % x.pid)).write_text("pas_pilot.sh OUT=%s\n" % (env.runs / "pas_s4"))
        p = env.run()
        assert p.returncode == 10 and "not pas_pilot.sh" in _halt(env)[0]
        os.killpg(x.pid, 0)    # still alive: not signalled
    finally:
        x.kill()


def test_live_launcher_of_another_tree_refuses(env):
    q = env.tmp / "other.queue"
    q.write_text("S5|9\n")
    o = env.tmp / "other"
    x = subprocess.Popen(["bash", str(env.h / "uav_pas/training/pas/pas_pilot.sh")],
                         env=env.env({"QUEUE": str(q), "OUT": str(o), "ALGO": "ppo", "PAR": "1", "CPUS": "8-19", "STEPS": "5000000",
                                      "JIT": "0.1", "STUB_TRAIN_S": "30"}), start_new_session=True, stdout=subprocess.DEVNULL)
    try:
        _until(lambda: (env.runs / ".pgids" / ("launcher.%d" % x.pid)).exists(), "the other launcher's registry entry")
        p = env.run()
        assert p.returncode == 2 and "live pas group" in p.stdout and str(x.pid) in p.stdout
    finally:
        os.killpg(x.pid, signal.SIGKILL)


def test_checker_nonzero_exit_halts_even_with_a_pass_line(env):
    p = env.run({"STUB_CHECK_EXIT1_PASS": "pas_S6_ppo_s1"})
    assert p.returncode == 10 and "S6.s1.check" in _halt(env)[0]


def test_validator_nonzero_exit_halts_even_with_ok_lines(env):
    p = env.run({"STUB_VAL_EXIT1": "1"})
    assert p.returncode == 10 and "S4.s1.validator" in _halt(env)[0]


def test_adopted_s4_summary_fail_is_a_stop_to_pi(env):
    env.make_hand("S4", score=True, spread=True)
    sp = env.runs / "pas_s4_spread"
    summ = json.loads(subprocess.run(["python3", str(PROBES_REPO / "spread_summary.py"), str(sp)], capture_output=True, text=True,
                                     check=True).stdout)
    summ["pas_S4_ppo_s1.final"]["ruling"] = "FAIL (headline spread > 3.0)"   # only spread_summary.txt says FAIL: gate H1 alone
    (sp / "spread_summary.txt").write_text(json.dumps(summ, indent=2))
    p = env.run()
    assert p.returncode == 11 and "S4.s1.spread" in _halt(env)[0] and "summary 1" in _halt(env)[0]


def test_missing_headline_is_incomplete_not_a_pass(env):
    # spread_summary.py reads a missing headline as 0.0 and passes; the helper (gate H2) calls it INCOMPLETE
    p = env.run({"STUB_VALUES": _values("S8", "final", "catch_success_rate", None)})
    assert p.returncode == 12 and "S8.s1.spread" in _halt(env)[0] and "summary 0" in _halt(env)[0]


def test_seed_phase_scorer_fail_mid_queue_halts(env):
    p = env.run({"STUB_SCORE_FAIL": "pas_S4_ppo_s2", "STUB_TRAIN_S_pas_S7_ppo_s2": "120"})
    assert p.returncode == 18 and "seed2.train" in _halt(env)[0] and "FAIL pas_S4_ppo_s2" in _halt(env)[0]
    assert not (env.runs / "pas_s4s8_seed2" / "pas_S7_ppo_s2" / "final_model.zip").exists()


def test_seed_phase_snippet_failure_halts_mid_queue(env):
    p = env.run({"STUB_SNIPPET_BAD": "pas_S6_ppo_s2", "STUB_TRAIN_S_pas_S7_ppo_s2": "120"})
    assert p.returncode == 10 and "seed2.train" in _halt(env)[0] and "pas_S6_ppo_s2" in _halt(env)[0], p.stdout[-3000:]
    assert not (env.runs / "pas_s4s8_seed2" / "pas_S7_ppo_s2" / "final_model.zip").exists()   # halted while S7 trained


def test_unadmit_withdraws_a_scenario_from_later_queues(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    assert env.run(args=("unadmit", "S6")).returncode == 2           # not admitted
    p = env.run(args=("unadmit", "S4"))
    assert p.returncode == 0, p.stdout
    assert env.run(args=("unadmit", "S4")).returncode == 2
    assert env.run(args=("claim", "pas_S4_ppo_s2")).returncode == 2   # an unadmitted scenario cannot go to host_C either
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6)})
    assert p.returncode == 0, p.stdout[-3000:]
    q = [c.split("QUEUE=")[1].split("OUT=")[0].strip() for c in env.calls() if c.startswith("pilot run")]
    assert q[-2:] == ["S6|2 S8|2 S7|2", "S6|3 S8|3 S7|3"]


def test_redo_reruns_a_step_that_halted_before_launching(env):
    f = env.tmp / "ss.txt"
    f.write_text("LISTEN 0 4096 127.0.0.1:9500 0.0.0.0:*\n")
    assert env.run({"STUB_SS_FILE": str(f)}).returncode == 16
    assert "S4.s1.train" in _halt(env)[0]
    p = env.run({"RESUME": "1", "ACK": "S4.s1.train", "ACK_DO": "bogus"})
    assert p.returncode == 2
    p = env.run({"RESUME": "1", "ACK": "S4.s1.train", "ACK_DO": "redo"})   # the listener is gone now
    assert p.returncode == 0, p.stdout[-3000:]
    assert len([c for c in env.calls() if c.startswith("pilot run QUEUE=S4|1 ")]) == 1


def test_production_refuses_inherited_script_overrides(tmp_path):
    e = {k: v for k, v in os.environ.items() if not k.startswith("CH_")}
    e.update({"HOME": str(tmp_path), "MSC": "/tmp/elsewhere"})
    p = subprocess.run(["bash", str(DRIVER), "run"], env=e, capture_output=True, text=True, timeout=30)
    assert p.returncode == 2 and "REFUSE: MSC is set" in p.stdout
    assert not (tmp_path / "uav_pas").exists()


def test_launched_scripts_do_not_inherit_overrides(env):
    p = env.run({"MSC": "/elsewhere/common", "PY": "/elsewhere/python", "STUB_CHECK_STOP": "pas_S6_ppo_s1"})
    assert p.returncode == 10
    runs = [c for c in env.calls() if c.startswith("pilot run")]
    assert runs and all(c.endswith("MSC= PY=") for c in runs), runs


def test_after_on_an_interrupted_dtrigger_is_refused(env):
    # a D-trigger halt, then a redo that died mid-step (a reboot): the pending dtrigger has no halt code, so no ADMIT by `after`
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    with open(env.runs / "pas_chain" / "state", "a") as f:
        f.write("ACK S6.s1.dtrigger redo code=13 @x\nBEGIN S6.s1.dtrigger @x\n")
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6)})
    assert p.returncode == 2 and "to be a D trigger (13)" in p.stdout
    assert not any(l.startswith("ADMIT S6") for l in env.state())



# ------------------------------------------------------------------------------------------------------------------ the auditor's audit (B1, M1, M2, m1-m3, 10)
def test_b1_path1_after_cannot_carry_a_spread_fail_through_a_later_preflight_halt(env):
    # the audited hole: 11, then a redo that halted 16 at the pre-flight, then `after` over 16. The WORST code (11) rules the step.
    v = _values("S6", "best", "reach_success_rate", [40.0, 41.0, 44.0, 40.0, 40.0])
    assert env.run({"STUB_VALUES": v}).returncode == 11
    with open(env.runs / "pas_chain" / "state", "a") as f:   # what the pre-fix driver allowed: redo over 11, then a 16
        f.write("ACK S6.s1.spread redo code=11 @x\nBEGIN S6.s1.spread @x\nHALT S6.s1.spread 16 @x\n")
    for do in ("after", "redo"):
        p = env.run({"RESUME": "1", "ACK": "S6.s1.spread", "ACK_DO": do})
        assert p.returncode == 2 and "it halted 11" in p.stdout, p.stdout
    p = env.run(args=("status",))
    assert "worst exit 11, latest attempt 16" in p.stdout
    assert not any(l.startswith("ADMIT S6") for l in env.state())


def test_after_and_redo_are_refused_over_incomplete(env):
    p = env.run({"STUB_VALUES": _values("S7", "final", "reach_success_rate", None)})
    assert p.returncode == 12 and "S7.s1.spread" in _halt(env)[0]
    for do in ("after", "redo"):
        p = env.run({"RESUME": "1", "ACK": "S7.s1.spread", "ACK_DO": do})
        assert p.returncode == 2 and "it halted 12" in p.stdout
    assert not any(l.startswith("ADMIT S7") for l in env.state())
    p = env.run({"RESUME": "1", "ACK": "S7.s1.spread", "ACK_DO": "drop"})   # drop is the way on
    assert p.returncode == 0, p.stdout[-3000:]
    assert not any(l.startswith("ADMIT S7") for l in env.state())


def test_b1_path2_after_past_a_preflight_halt_does_not_skip_the_spread_gates(env):
    # a listener on 9xxx halts S4's score AND its spread at the pre-flight (16); `after` over both: the validator stub passes,
    # but the D-trigger step re-gates from the files -- no payloads -- so no ADMIT (10). S4's run was made by hand (adopted), so its
    # score is the first launch; since ruling C the recompute reads the score payloads first, so the halt names them
    env.make_s4()
    f = env.tmp / "ss.txt"
    f.write_text("LISTEN 0 4096 127.0.0.1:9599 0.0.0.0:*\n")
    assert env.run({"STUB_SS_FILE": str(f)}).returncode == 16
    p = env.run({"RESUME": "1", "ACK": "S4.s1.score", "ACK_DO": "after", "STUB_SS_FILE": str(f)})
    assert p.returncode == 16 and "S4.s1.spread" in _halt(env)[-1]
    p = env.run({"RESUME": "1", "ACK": "S4.s1.spread", "ACK_DO": "after", "STUB_SS_FILE": str(f)})
    assert p.returncode == 10 and "S4.s1.dtrigger" in _halt(env)[-1] and "payloads (score)" in _halt(env)[-1], p.stdout[-2000:]
    assert not any(l.startswith("ADMIT S4") for l in env.state())


def test_b1_path2_after_past_an_interrupted_spread_regates_before_admit(env):
    # a spread that FAILS on the files, recorded as an attempt that never ended (a reboot): `after` is allowed over it, and the
    # D-trigger step finds the FAIL in the files -> 11 there, no ADMIT, and that step can now only be dropped
    v = _values("S6", "best", "reach_success_rate", [40.0, 41.0, 44.0, 40.0, 40.0])
    assert env.run({"STUB_VALUES": v}).returncode == 11
    sf = env.runs / "pas_chain" / "state"
    sf.write_text("".join(l + "\n" for l in env.state() if not l.startswith("HALT S6.s1.spread ")))
    p = env.run({"RESUME": "1", "ACK": "S6.s1.spread", "ACK_DO": "after", "STUB_VALUES": v})
    assert p.returncode == 11 and "S6.s1.dtrigger" in _halt(env)[-1] and "STOP to the PI" in _halt(env)[-1]
    assert not any(l.startswith("ADMIT S6") for l in env.state())
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "redo"})
    assert p.returncode == 2 and "it halted 11" in p.stdout


def test_after_past_a_d_trigger_needs_a_d_log_that_answers_every_trigger(env):
    v = json.dumps({"S4": {"final": {"completion_rate": 0.0, "reach_success_rate": 100.0},
                           "best": {"completion_rate": 0.0, "reach_success_rate": 100.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13       # S4's real shape: completion 0/0, reach 100/100, both triggered
    ack = {"RESUME": "1", "ACK": "S4.s1.dtrigger", "ACK_DO": "after", "STUB_VALUES": v}
    noq = _noq("S4", ("completion_rate", "reach_success_rate"))
    chosen = "CHOSEN step 750000 for completion_rate (ladder score 42.0 is reported, not a repeat)"
    for lines, why in ((noq[:1], "reach_success_rate"),                                    # one metric unanswered
                       (noq + ["STOP: the reach_success_rate repeats of step 750000 do not rule PASS"], "STOP line"),
                       ([l.replace("pas_S4_ppo_s1", "pas_S6_ppo_s1") for l in noq], "completion_rate"),   # another run's lines
                       ([chosen, noq[1]], "do not rule PASS")):                            # D1: CHOSEN, but the D died before its repeats
        p = env.run(dict(ack, DLOG=env.dlog("S4", lines)))
        assert p.returncode == 2 and why in p.stdout, (why, p.stdout)
        assert not any(l.startswith("ADMIT S4") for l in env.state())
    for vals, why in (([40.0, 41.0, 42.0], "do not rule PASS"),                           # P7: a D run that died mid-repeats
                      ([40.0, 41.0, 42.0, 40.0, 44.5], "do not rule PASS"),               # its repeats FAIL the 3.0 gate
                      ([40.0, 41.0, 42.0, 40.0, 41.0, 41.0], "do not rule PASS")):         # not exactly 5
        shutil.rmtree(env.runs / "pas_s4_spread_D", ignore_errors=True)
        env.d_repeats("S4", 750000, "completion_rate", vals)
        p = env.run(dict(ack, DLOG=env.dlog("S4", [chosen, noq[1]])))
        assert p.returncode == 2 and why in p.stdout, (vals, p.stdout)
    # D2: only the fixed path; the S6 D log never answers for S4, and a log elsewhere is refused before it is read
    other = env.tmp / "elsewhere_D.log"
    other.write_text("".join(l + "\n" for l in noq))
    for path in (str(other), env.dlog("S6", _noq("S6", ("completion_rate", "reach_success_rate")))):
        p = env.run(dict(ack, DLOG=path))
        assert p.returncode == 2 and "DLOG must be exactly %s" % (env.runs / "pas_s4_spread_D.log") in p.stdout, p.stdout
    (env.runs / "pas_s4_spread_D.log").unlink()
    p = env.run(dict(ack, DLOG=str(env.runs / "pas_s4_spread_D.log")))
    assert p.returncode == 2 and "needs DLOG" in p.stdout
    assert not any(l.startswith("ADMIT S4") for l in env.state())
    shutil.rmtree(env.runs / "pas_s4_spread_D", ignore_errors=True)
    env.d_repeats("S4", 750000, "completion_rate", [40.0, 41.0, 42.0, 40.0, 43.0])
    p = env.run(dict(ack, DLOG=env.dlog("S4", [chosen])))       # N16: completion's CHOSEN line (good repeats) never answers reach
    assert p.returncode == 2 and "'CHOSEN step <n> for reach_success_rate'" in p.stdout, p.stdout
    p = env.run(dict(ack, DLOG=env.dlog("S4", [chosen, noq[1]])))
    assert p.returncode == 0, p.stdout[-3000:]
    assert any(l.startswith("ADMIT S4") for l in env.state())
    assert any("D repeats of pas_S4_ppo_s1 step 750000 for completion_rate" in l for l in env.status())


def test_reach_only_d_log_form_is_rechecked_from_the_repeats(env):
    # only reach triggered: the D script's reach-only line "CHOSEN step <n> (first in [20, 80])" answers it, and its repeats are re-ruled
    v = json.dumps({"S4": {"final": {"reach_success_rate": 100.0}, "best": {"reach_success_rate": 100.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    line = "CHOSEN step 500000 (first in [20, 80]); ladder score reach 40.0 is reported, not a repeat"
    ack = {"RESUME": "1", "ACK": "S4.s1.dtrigger", "ACK_DO": "after", "STUB_VALUES": v, "DLOG": env.dlog("S4", [line])}
    env.d_repeats("S4", 500000, "reach_success_rate", [40.0, 41.0, 40.0, 42.0])
    p = env.run(ack)
    assert p.returncode == 2 and "do not rule PASS" in p.stdout, p.stdout
    env.d_repeats("S4", 500000, "reach_success_rate", [40.0, 41.0, 40.0, 42.0, 41.0])
    p = env.run(ack)
    assert p.returncode == 0, p.stdout[-3000:]
    assert any(l.startswith("ADMIT S4") for l in env.state())


def test_admit_past_a_d_trigger_regates_the_files(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    # the tree changed since the D-trigger halt: a repeat set aside as hollow (the helper's `triggers` still reads the ten payloads)
    (env.runs / "pas_s6_spread" / "pas_S6_ppo_s1.final.r2.json.hollow.1760000000").write_text('{"error": "x"}')
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6), "STUB_VALUES": v})
    assert p.returncode == 10 and "S6.s1.dtrigger" in _halt(env)[-1] and "hollow" in _halt(env)[-1], p.stdout[-2000:]
    assert not any(l.startswith("ADMIT S6") for l in env.state())
    assert not any(l.startswith("ACK S6.s1.dtrigger after") for l in env.state())
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6), "STUB_VALUES": v})
    assert p.returncode == 2 and "to be a D trigger (13)" in p.stdout   # its latest halt is now 10


def _signal_mid_step(env, extra, step, kind):
    a = subprocess.Popen(["bash", str(DRIVER), "run"], env=env.env(extra), start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def child():   # the launched script's pgid once it leads its own group (its registry entry is written after setsid)
        g = [int(l.split()[2]) for l in env.state() if l.startswith("PGID %s " % kind) and (" %s " % step) in l]
        return g and (env.runs / ".pgids" / ("%s.%d" % (kind, g[0]))).exists() and g[0]
    _until(child, "%s to start %s in its own session" % (step, kind))
    pg = child()
    os.killpg(a.pid, signal.SIGTERM)
    assert a.wait(timeout=60) == 143
    _until(lambda: _group_gone(pg), "the %s group to finish in its own session" % kind)


def test_redo_after_a_signal_mid_spread_regates_the_chain_made_tree(env):
    _signal_mid_step(env, {"STUB_SPREAD_SLEEP_S_pas_S6_ppo_s1": "3"}, "S6.s1.spread", "spread")
    p = env.run({"RESUME": "1"})
    assert p.returncode == 2 and "pending step S6.s1.spread" in p.stdout
    p = env.run({"RESUME": "1", "ACK": "S6.s1.spread", "ACK_DO": "redo"})
    assert p.returncode == 0, p.stdout[-3000:]
    assert len([c for c in env.calls() if c.startswith("spread SRC=%s " % (env.runs / "pas_s6"))]) == 1
    assert any("S6.s1.spread" in l and "re-gated read-only" in l for l in env.status())


def test_redo_after_a_signal_mid_score_regates_the_chain_made_tree(env):
    _signal_mid_step(env, {"STUB_SCORE_SLEEP_S_S6": "3"}, "S6.s1.score", "scorer")
    p = env.run({"RESUME": "1", "ACK": "S6.s1.score", "ACK_DO": "redo"})
    assert p.returncode == 0, p.stdout[-3000:]
    assert len([c for c in env.calls() if c.startswith("score SRC=%s " % (env.runs / "pas_s6"))]) == 1
    assert any("S6.s1.score" in l and "re-gated read-only" in l for l in env.status())


def test_regate_of_an_unfinished_chain_score_halts(env):
    # a chain-made score tree whose scorer never wrote ALL SCORED (it was killed with the driver) is not a pass on redo
    _signal_mid_step(env, {"STUB_SCORE_SLEEP_S_S6": "3"}, "S6.s1.score", "scorer")
    log = env.runs / "pas_chain" / "logs" / "pas_s6_score.log"
    log.write_text("".join(l + "\n" for l in log.read_text().splitlines() if not l.startswith("ALL SCORED")))
    p = env.run({"RESUME": "1", "ACK": "S6.s1.score", "ACK_DO": "redo"})
    assert p.returncode == 18 and "no ALL SCORED" in _halt(env)[-1]


def test_seed_snippet_step_runs_after_an_ack_past_seed_train(env):
    p = env.run({"STUB_SNIPPET_BAD": "pas_S8_ppo_s2"})
    assert p.returncode == 10 and "seed2.train" in _halt(env)[-1] and "pas_S8_ppo_s2" in _halt(env)[-1]
    p = env.run({"RESUME": "1", "ACK": "seed2.train", "ACK_DO": "after", "STUB_SNIPPET_BAD": "pas_S8_ppo_s2"})
    assert p.returncode == 10 and "seed2.snippet" in _halt(env)[-1] and "pas_S8_ppo_s2" in _halt(env)[-1], p.stdout[-2000:]


def test_foreign_leader_met_mid_watch_is_never_signalled(env):
    # the adopted S4 group's leader becomes another program while the chain watches it (a reused pgid): halt 10, never signalled
    o = env.runs / "pas_s4"
    o.mkdir()
    (o / "launcher.log").write_text("preflight pas S4 ppo: OK be383a5f1fa8ca26 GateRacingEnv (4,)\nSTART pas_S4_ppo_s1 rm=dnorm\n")
    fake = env.tmp / "fake" / "pas_pilot.sh"
    _w(fake, '#!/bin/bash\necho $$ > "$OUT/launcher.pgid"; echo "pas_pilot.sh OUT=$OUT" > "$PGID_DIR/launcher.$$"\n'
             'until grep -q "adopting the S4 launch" "$STATUS" 2>/dev/null; do sleep 0.05; done\n'
             'exec -a not_the_launcher sleep 300\n')
    assert env.run(args=("verdict", "S4", "PASS")).returncode == 0   # a seed 1 made by hand: its verdict before the first run
    x = subprocess.Popen(["bash", str(fake)], env=dict(os.environ, OUT=str(o), PGID_DIR=str(env.runs / ".pgids"),
                                                       STATUS=str(env.runs / "pas_chain_status.txt")), start_new_session=True)
    try:
        _until(lambda: (o / "launcher.pgid").exists() and (env.runs / ".pgids" / ("launcher.%d" % x.pid)).exists(), "the fake launcher")
        p = env.run()
        assert p.returncode == 10 and "S4.s1.train" in _halt(env)[0] and "not pas_pilot.sh" in _halt(env)[0], p.stdout[-2000:]
        assert any("NOT signalled" in l for l in env.status())
        assert x.poll() is None
        os.killpg(x.pid, 0)    # still alive: the chain never signalled it
    finally:
        x.kill()


def test_launcher_level_wall_limit_fires(env):
    # no run is past its own limit (no trainer pid file), but the launcher as a whole outlives the sum of limits + slack
    p = env.run({"CH_LIMITS": "S6=0.0003", "CH_SLACK_S": "1", "STUB_PILOT_NOPID": "1", "STUB_PILOT_TAIL_S_S6": "300"})
    assert p.returncode == 15 and "S6.s1.train" in _halt(env)[0] and "wall limit: launcher group" in _halt(env)[0], p.stdout[-2000:]
    assert _step_seconds(env, "S6.s1.train") <= 25, _step_seconds(env, "S6.s1.train")   # limit 1 s + slack 1 s, not 100 x that
    pg = [int(l.split()[2]) for l in env.state() if l.startswith("PGID launcher") and "S6.s1.train" in l][0]
    assert _group_gone(pg)
    assert "pilot stop_all OUT=%s" % (env.runs / "pas_s6") in env.calls()


def test_helper_fail_beside_incomplete_is_a_stop_to_pi(env):
    # the helper exits 3 when a FAIL meets an INCOMPLETE; its "-> FAIL" line makes it a STOP to the PI (11), not an INCOMPLETE (12)
    v = json.dumps({"S6": {"final": {"reach_success_rate": [40.0, 41.0, 44.0, 40.0, 40.0]}, "best": {"reach_success_rate": None}}})
    p = env.run({"STUB_VALUES": v})
    assert p.returncode == 11 and "S6.s1.spread" in _halt(env)[0] and "helper reach 1" in _halt(env)[0], p.stdout[-2000:]


def test_helper_crash_is_not_evaluable(env):
    env.crash_helper("spread")
    p = env.run()
    assert p.returncode == 14 and "S4.s1.spread" in _halt(env)[0] and "helper headline 4" in _halt(env)[0], p.stdout[-2000:]


def test_summary_gate_crash_is_not_evaluable(env):
    # spread_summary.txt whose groups are not objects: the gate's Python dies (exit 1, no VERDICT line) -> 14, never a FAIL (11)
    env.make_hand("S4", score=True, spread=True)
    sp = env.runs / "pas_s4_spread"
    (sp / "spread_summary.txt").write_text(json.dumps({"pas_S4_ppo_s1.final": 5, "pas_S4_ppo_s1.best": 5}))
    p = env.run()
    assert p.returncode == 14 and "S4.s1.spread" in _halt(env)[0] and "summary 4" in _halt(env)[0], p.stdout[-2000:]


def test_validator_runs_under_a_pinned_interpreter():
    t = DRIVER.read_text()
    assert [l for l in t.splitlines() if 'H="$HOME"' in l and 'VALPY="/usr/bin/python3"' in l]   # the production branch of configure
    assert '"$VALPY" "$VALIDATOR"' in t and '"$PY3" "$VALIDATOR"' not in t



def test_launch_waits_until_the_child_leads_its_own_group(env):
    # setsid() made 3 s late: a group read before the child leads its own group would see no such group ("gone") and halt 18;
    # the driver waits for pgid == pid first, so S6 trains and the chain reaches S6's check
    p = env.run({"STUB_SETSID_DELAY_S": "3", "STUB_CHECK_STOP": "pas_S6_ppo_s1"})
    assert p.returncode == 10 and "S6.s1.check" in _halt(env)[0], p.stdout[-2000:]



def test_regate_of_a_chain_score_tree_runs_the_payload_gate(env):
    # the scorer finished in its own session (ALL SCORED), but a payload now carries an error key: the re-gate's payload gate halts it
    _signal_mid_step(env, {"STUB_SCORE_SLEEP_S_S6": "3"}, "S6.s1.score", "scorer")
    f = env.runs / "pas_s6_eval" / "pas_S6_ppo_s1.json"
    d = json.loads(f.read_text())
    d["error"] = "stub"
    f.write_text(json.dumps(d))
    p = env.run({"RESUME": "1", "ACK": "S6.s1.score", "ACK_DO": "redo"})
    assert p.returncode == 10 and "S6.s1.score" in _halt(env)[-1] and "error key" in _halt(env)[-1], p.stdout[-2000:]



def test_helper_silent_exit_0_is_not_evaluable(env):
    # exit 0 alone is not a PASS: the helper must also print a "-> PASS" line (a helper that says nothing rules nothing)
    env.crash_helper("spread", "sys.exit(0)")
    p = env.run()
    assert p.returncode == 14 and "S4.s1.spread" in _halt(env)[0] and "helper headline 4" in _halt(env)[0], p.stdout[-2000:]


# ------------------------------------------------------------------------------------------------------------------ the auditor's rulings A, B, C
def _both_saturated(*scs):
    """Values that trigger D on both gated metrics of each SC (the real S4 and S6 shape: headline 0/0, reach 100/100)."""
    return {sc: {rule: {HEADLINE[sc]: 0.0, "reach_success_rate": 100.0} for rule in ("final", "best")} for sc in scs}


def _launched_for(env, sc):
    """Every launch the chain (or a hand stub) logged against SC's seed-1 trees."""
    o = str(env.runs / ("pas_" + sc.lower()))
    return [c for c in env.calls() if c.startswith(("score SRC=%s " % o, "spread SRC=%s " % o, "pilot run QUEUE=%s|1 " % sc))]


def test_adoption_realistic_world_s4_s6_by_hand_s8_trained_by_hand(env):
    # ruling A on the world of 2026-10-12: S4 and S6 run, scored and spread by hand (D triggered on both metrics, D logs NO QUALIFIER),
    # S8 trained by hand only, S7 not started. One path for all: adopted trees are re-gated from their files, never launched over;
    # an adopted ADMIT needs the D log (when triggered) AND `VERDICT Sx PASS`, recorded before the first run (make_hand does it, doubt 1);
    # S7, made by the chain, needs no verdict
    v = _both_saturated("S4", "S6")
    vj = json.dumps(v)
    env.make_hand("S4", score=True, spread=True, values=v)
    env.make_hand("S6", score=True, spread=True, values=v)
    env.make_hand("S8")
    p = env.run({"STUB_VALUES": vj})
    assert p.returncode == 13 and "S4.s1.dtrigger" in _halt(env)[-1], p.stdout[-3000:]
    for sc in ("S4", "S6"):
        for sub in ("", "_eval", "_eval_v5rule", "_spread"):
            t = env.runs / ("pas_%s%s" % (sc.lower(), sub))
            assert t.exists() and any(l.startswith("TREE %s adopted" % t) for l in env.state()), t
    assert any(l.startswith("TREE %s adopted" % (env.runs / "pas_s8")) for l in env.state())
    assert not any(l.startswith("TREE %s_eval adopted" % (env.runs / "pas_s8")) for l in env.state())
    dl = {sc: env.dlog(sc, _noq(sc, (HEADLINE[sc], "reach_success_rate"))) for sc in ("S4", "S6")}
    ack4 = {"RESUME": "1", "ACK": "S4.s1.dtrigger", "ACK_DO": "after", "DLOG": dl["S4"], "STUB_VALUES": vj}
    assert env.run(args=("verdict", "S7", "PASS")).returncode == 2        # S7 is neither adopted nor admitted
    p = env.run(ack4)
    assert p.returncode == 13 and "S6.s1.dtrigger" in _halt(env)[-1], p.stdout[-3000:]
    assert any(l.startswith("ADMIT S4") for l in env.state())
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": dl["S6"], "STUB_VALUES": vj})
    assert p.returncode == 0, p.stdout[-3000:]
    for sc in ("S4", "S6", "S8", "S7"):
        assert any(l.startswith("ADMIT %s" % sc) for l in env.state()), sc
    for sc in ("S4", "S6"):
        assert not _launched_for(env, sc), sc                              # never trained, scored or spread over
    s8 = _launched_for(env, "S8")
    assert len([c for c in s8 if c.startswith("score ")]) == 1 and len([c for c in s8 if c.startswith("spread ")]) == 1
    assert not [c for c in s8 if c.startswith("pilot ")]                  # S8's training was the hand launch
    assert len(_launched_for(env, "S7")) == 3                               # S7: train, score, spread by the chain
    st = "\n".join(env.status())
    for sc in ("S4", "S6"):
        assert "%s score trees existed when the chain started" % sc in st and "%s spread tree existed when the chain started" % sc in st
    assert "S8 seed 1 (made by hand, adopted)" in st
    q = [c.split("QUEUE=")[1].split("OUT=")[0].strip() for c in env.calls() if c.startswith("pilot run")]
    assert q[-2:] == ["S4|2 S6|2 S8|2 S7|2", "S4|3 S6|3 S8|3 S7|3"]


def test_adoption_hand_made_run_needs_its_verdict_before_the_first_run(env):
    # doubt 1 of the auditor's audit of 6286545: a seed-1 run made by hand is adopted only with `VERDICT Sx PASS` recorded before the first
    # run; with it, S8 (trained by hand, scored and spread by the chain, D not triggered) is ADMITted by the recompute alone
    env.make_hand("S8", verdict=False)
    p = env.run()
    assert p.returncode == 2 and "no 'VERDICT S8 PASS' was recorded before the first run" in p.stdout, p.stdout
    assert not any(l.startswith("TREE ") for l in env.state())
    assert env.run(args=("verdict", "S8", "PASS")).returncode == 0
    p = env.run()
    assert p.returncode == 0, p.stdout[-3000:]
    assert any(l.startswith("ADMIT S8") for l in env.state())
    assert len([c for c in env.calls() if c.startswith("validator ") and "pas_S8_ppo_s1" in c]) == 2   # the step + the recompute


def test_admitted_hand_run_whose_tree_went_missing_is_never_retrained(env):
    # the doubt-1 condition: an admitted S4 (its verdict recorded) whose pas_s4 is gone refuses the start; S4 is never trained again
    env.make_s4()
    shutil.rmtree(env.runs / "pas_s4")
    p = env.run()
    assert p.returncode == 2 and "adoption could not honour it" in p.stdout, p.stdout
    assert not [c for c in env.calls() if c.startswith("pilot run")]


@pytest.mark.parametrize("path", ["dtrigger", "after13"])
def test_verdict_check_still_guards_a_crafted_state(env, path):
    # the VERDICT line is recorded before the first run (fresh start), so its absence at ADMIT needs a hand-edited state: the check stays
    if path == "dtrigger":
        env.make_s4()
        assert env.run({"STUB_CHECK_STOP": "pas_S4_ppo_s1"}).returncode == 10
    else:
        v = _both_saturated("S4")
        env.make_hand("S4", score=True, spread=True, values=v)
        assert env.run({"STUB_VALUES": json.dumps(v)}).returncode == 13
    sf = env.runs / "pas_chain" / "state"
    sf.write_text("".join(l + "\n" for l in env.state() if not l.startswith("VERDICT S4")))
    if path == "dtrigger":
        p = env.run({"RESUME": "1", "ACK": "S4.s1.check", "ACK_DO": "after", "STUB_CHECK_STOP": "pas_S6_ppo_s1"})
        assert p.returncode == 10 and "S4.s1.dtrigger" in _halt(env)[-1] and "verdict S4 PASS" in _halt(env)[-1], p.stdout[-3000:]
    else:
        p = env.run({"RESUME": "1", "ACK": "S4.s1.dtrigger", "ACK_DO": "after", "STUB_VALUES": json.dumps(_both_saturated("S4")),
                     "DLOG": env.dlog("S4", _noq("S4", ("completion_rate", "reach_success_rate")))})
        assert p.returncode == 2 and "verdict S4 PASS" in p.stdout, p.stdout
    assert not any(l.startswith("ADMIT S4") for l in env.state())


def test_adoption_hand_made_s7_failing_a_gate_halts_and_is_never_rerun(env):
    v = {"S7": {"best": {"reach_success_rate": [40.0, 41.0, 44.0, 40.0, 40.0]}}}
    env.make_hand("S7", score=True, spread=True, values=v)
    p = env.run({"STUB_VALUES": json.dumps(v)})
    assert p.returncode == 11 and "S7.s1.spread" in _halt(env)[-1] and "STOP to the PI" in _halt(env)[-1], p.stdout[-3000:]
    for do in ("after", "redo"):
        p = env.run({"RESUME": "1", "ACK": "S7.s1.spread", "ACK_DO": do})
        assert p.returncode == 2 and "it halted 11" in p.stdout
    assert not _launched_for(env, "S7")
    assert not any(l.startswith("ADMIT S7") for l in env.state())


def test_adoption_vanished_adopted_tree_is_never_scored_again(env):
    # S6's score trees existed at the start (adopted) and vanish before S6's score step: the step re-gates the (missing) files and
    # halts 10; it never launches a scorer into an adopted tree's place
    env.make_hand("S6", score=True, spread=True)
    gone = "%s %s" % (env.runs / "pas_s6_eval", env.runs / "pas_s6_eval_v5rule")
    p = env.run({"STUB_VAL_RM": gone})
    assert p.returncode == 10 and "S6.s1.score" in _halt(env)[-1] and "payloads (score)" in _halt(env)[-1], p.stdout[-3000:]
    assert not _launched_for(env, "S6")


def test_adoption_tree_made_after_the_start_is_never_adopted(env):
    # a seed-1 tree that appears after the fresh start (the checker stub makes pas_s7 at S4's check) is not adopted: its step's
    # pre-flight finds it and halts 16 ("once the chain is launched, the remaining steps belong to it")
    p = env.run({"STUB_CHECK_TOUCH": str(env.runs / "pas_s7")})
    assert p.returncode == 16 and "S7.s1.train" in _halt(env)[-1] and "exists: %s" % (env.runs / "pas_s7") in _halt(env)[-1]
    assert not any(l.startswith("TREE %s adopted" % (env.runs / "pas_s7")) for l in env.state())


@pytest.mark.parametrize("trees", [["pas_s6_eval"], ["pas_s8_spread"], ["pas_s6", "pas_s6_eval"], ["pas_s7", "pas_s7_eval_v5rule"],
                                   ["pas_s4s8_seed3_eval"]])
def test_adoption_fresh_start_refuses_stray_seed1_trees(env, trees):
    for t in trees:
        (env.runs / t).mkdir()
    p = env.run()
    assert p.returncode == 2 and "REFUSE" in p.stdout and trees[-1] in p.stdout, p.stdout
    assert not env.status() and not (env.runs / "pas_chain").exists()


def test_adoption_empty_hand_tree_halts_and_is_never_trained(env):
    (env.runs / "pas_s6").mkdir()
    assert env.run(args=("verdict", "S6", "PASS")).returncode == 0   # its tree exists: a verdict may be recorded before the first run
    p = env.run()
    assert p.returncode == 10 and "S6.s1.train" in _halt(env)[-1] and "S6 adoption" in _halt(env)[-1], p.stdout[-3000:]
    assert not _launched_for(env, "S6")


def test_adoption_live_hand_launch_of_a_later_scenario_halts_the_next_launch(env):
    # S4 made by hand (ended) and S6 still training by hand: a fresh start accepts both launchers (adopted), then S4's first launch
    # (its score) meets S6's live group at the pre-flight: 16, one thing at a time on cores 8-19
    env.make_s4()
    proc = env.make_hand("S6", alive=True, train_s="300")
    p = env.run()
    assert p.returncode == 16 and "S4.s1.score" in _halt(env)[-1] and "live pas groups: %d" % proc.pid in _halt(env)[-1], p.stdout[-3000:]
    assert any(" START chain " in l and str(proc.pid) in l for l in env.status())
    os.killpg(proc.pid, 0)    # the hand launch was never signalled


@pytest.mark.parametrize("world", ["adopted", "chain"])
@pytest.mark.parametrize("form", ["set_aside", "in_place"])
def test_ruling_b_hollow_spread_repeat_is_never_chain_admitted(env, world, form):
    # ruling B: a hollow spread repeat, set aside (*.hollow.*) or not (an error key in place), is never chain-admitted; it halts (10)
    # at the spread step and at every ADMIT recompute; a hand result is adopted only through the recompute, which refuses it the same
    v = _both_saturated("S6")
    vj = json.dumps(v)
    sp = env.runs / "pas_s6_spread"

    def spoil():
        if form == "set_aside":
            (sp / "pas_S6_ppo_s1.final.r2.json.hollow.1760000000").write_text('{"error": "x"}')
        else:
            env.edit_payload(sp / "pas_S6_ppo_s1.final.r2.json", error="x")
    ack = {"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", _noq("S6", ("completion_rate",
                                                                                                         "reach_success_rate"))),
           "STUB_VALUES": vj}
    if world == "adopted":
        env.make_hand("S6", score=True, spread=True, values=v)
        spoil()
        p = env.run({"STUB_VALUES": vj})
        assert p.returncode == 10 and "S6.s1.spread" in _halt(env)[-1], p.stdout[-3000:]
        p = env.run({"RESUME": "1", "ACK": "S6.s1.spread", "ACK_DO": "after", "STUB_VALUES": vj})
        assert p.returncode == 10 and "S6.s1.dtrigger" in _halt(env)[-1], p.stdout[-3000:]
        assert not _launched_for(env, "S6")
    else:
        assert env.run({"STUB_VALUES": vj}).returncode == 13
        spoil()
        p = env.run(ack)
        if form == "in_place":   # the helper's `triggers` now reads n = 4: no trigger to answer, so `after` is refused before any gate
            assert p.returncode == 2 and "names no triggered metric" in p.stdout, p.stdout
            p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "redo", "STUB_VALUES": vj})
        assert p.returncode == 10 and "S6.s1.dtrigger" in _halt(env)[-1], p.stdout[-3000:]
    assert ("hollow" if form == "set_aside" else "error key") in _halt(env)[-1]
    p = env.run(ack)
    assert p.returncode == 2 and "to be a D trigger (13)" in p.stdout
    assert not any(l.startswith(("ADMIT S6", "ACK S6.s1.dtrigger after")) for l in env.state())


_C_CASES = [("S4", "final", {"n": 99}), ("S4", "best", {"error": "x"}), ("S4", "final", {"contract_hash": "0123456789abcdef"}),
            ("S4", "best", {"eval_seed": 901}), ("S4", "final", {"spawn_jitter": 0.2}), ("S4", "best", {"reward_mode": "absclip"}),
            ("S4", "final", {"ckpt": "best"}), ("S4", "best", {"ckpt": "final"}), ("S4", "final", {"hollow_set_aside": 1}),
            ("S8", "final", {"reward_mode": "dnorm"})]


@pytest.mark.parametrize("sc,rule,change", _C_CASES, ids=["%s-%s-%s" % (a, b, "-".join(c)) for a, b, c in _C_CASES])
def test_ruling_c_admit_regates_both_score_payloads(env, sc, rule, change):
    # ruling C, adoption path: a seed-1 score payload made by hand fails the payload gate at the score step (10); a written `after`
    # past that step does not carry it into ADMIT: the D-trigger step re-gates both payloads from the files (10 again), and the
    # VERDICT line does not change that
    env.make_hand(sc, score=True, spread=True)
    o = env.runs / ("pas_" + sc.lower())
    run = "pas_%s_ppo_s1" % sc
    pay = env.runs / (o.name + ("_eval" if rule == "final" else "_eval_v5rule")) / (run + ".json")
    if "hollow_set_aside" in change:
        Path(str(pay) + ".hollow.1760000000").write_text('{"error": "x"}')
    elif "ckpt" in change:
        env.edit_payload(pay, ckpt=str(o / run / ("final_model.zip" if change["ckpt"] == "final" else "best_eval_model/best_model.zip")))
    else:
        env.edit_payload(pay, **change)
    p = env.run()
    assert p.returncode == 10 and "%s.s1.score" % sc in _halt(env)[-1] and "payloads (score)" in _halt(env)[-1], p.stdout[-3000:]
    p = env.run({"RESUME": "1", "ACK": "%s.s1.score" % sc, "ACK_DO": "after"})
    assert p.returncode == 10 and "%s.s1.dtrigger" % sc in _halt(env)[-1] and "payloads (score)" in _halt(env)[-1], p.stdout[-3000:]
    assert not any(l.startswith("ADMIT %s" % sc) for l in env.state())
    assert not _launched_for(env, sc)


def test_ruling_c_chain_path_regates_the_score_payloads(env):
    # ruling C, a normal chain run: a score payload gone after the score step passed (the validator stub removes it) halts the
    # D-trigger step's recompute (10), not ADMIT
    pay = env.runs / "pas_s6_eval_v5rule" / "pas_S6_ppo_s1.json"
    p = env.run({"STUB_VAL_RM": str(pay)})
    assert p.returncode == 10 and "S6.s1.dtrigger" in _halt(env)[-1] and "payloads (score)" in _halt(env)[-1], p.stdout[-3000:]
    assert not any(l.startswith("ADMIT S6") for l in env.state())


def test_ruling_c_after_a_d_trigger_regates_the_score_payloads(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    env.edit_payload(env.runs / "pas_s6_eval" / "pas_S6_ppo_s1.json", n=99)
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6), "STUB_VALUES": v})
    assert p.returncode == 10 and "S6.s1.dtrigger" in _halt(env)[-1] and "payloads (score)" in _halt(env)[-1], p.stdout[-3000:]
    assert "n=99" in _halt(env)[-1]
    assert not any(l.startswith(("ADMIT S6", "ACK S6.s1.dtrigger after")) for l in env.state())


@pytest.mark.parametrize("world", ["chain", "after13", "adopted"])
def test_ruling_c_admit_reruns_the_validator(env, world):
    # ruling C: the validator's exit 0 and OK line are part of the ADMIT recompute, on the chain path, the after-13 branch and adoption
    sc = "S4" if world == "adopted" else "S6"
    bad = {"STUB_VAL_BAD": "pas_%s_ppo_s1" % sc}
    if world == "after13":
        v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
        assert env.run({"STUB_VALUES": v}).returncode == 13
        p = env.run(dict(bad, RESUME="1", ACK="S6.s1.dtrigger", ACK_DO="after", DLOG=env.dlog("S6", NOQ_S6), STUB_VALUES=v))
    else:
        if world == "adopted":
            env.make_hand("S4", score=True, spread=True)
        assert env.run(bad).returncode == 10 and "%s.s1.validator" % sc in _halt(env)[-1]
        p = env.run(dict(bad, RESUME="1", ACK="%s.s1.validator" % sc, ACK_DO="after"))
    assert p.returncode == 10 and "%s.s1.dtrigger" % sc in _halt(env)[-1] and "validator" in _halt(env)[-1], p.stdout[-3000:]
    assert (env.runs / "pas_chain" / "validator" / ("%s_s1.admit.txt" % sc)).exists()
    assert not any(l.startswith("ADMIT %s" % sc) for l in env.state())


# ------------------------------------------------------------------------------------------------------------------ claim / verdict before the first run
def test_prerun_claim_and_verdict_are_honoured_and_never_queued(env):
    # the auditor (2026-10-12): `verdict` and `claim` work BEFORE the first `run` (they create the state); the fresh start keeps their
    # lines, adoption honours the verdict, and compose never queues a claimed run on host_A
    env.make_hand("S4", score=True, spread=True, verdict=False)
    assert not (env.runs / "pas_chain").exists()
    p = env.run(args=("claim", "pas_S4_ppo_s2"))
    assert p.returncode == 2 and "no 'VERDICT S4 PASS'" in p.stdout                    # the claim still needs the written PASS
    assert env.run(args=("verdict", "S7", "PASS")).returncode == 2                      # S7 has no run made by hand
    assert env.run(args=("claim", "pas_S6_ppo_s2")).returncode == 2                     # S6 neither admitted nor made by hand
    assert env.run(args=("verdict", "S4", "PASS")).returncode == 0
    assert env.run(args=("claim", "pas_S4_ppo_s2")).returncode == 0
    assert env.run(args=("claim", "pas_S4_ppo_s3")).returncode == 0
    assert [l.split()[:2] for l in env.state()] == [["VERDICT", "S4"], ["CLAIM", "pas_S4_ppo_s2"], ["CLAIM", "pas_S4_ppo_s3"]]
    p = env.run()
    assert p.returncode == 0, p.stdout[-3000:]
    st = env.state()
    assert [l.split()[:2] for l in st[:4]] == [["VERDICT", "S4"], ["CLAIM", "pas_S4_ppo_s2"], ["CLAIM", "pas_S4_ppo_s3"],
                                               ["TREE", str(env.runs / "pas_chain")]]
    assert any(l.startswith("ADMIT S4") for l in st)                                    # adopted S4, its pre-run verdict honoured
    q = [c.split("QUEUE=")[1].split("OUT=")[0].strip() for c in env.calls() if c.startswith("pilot run")]
    assert q == ["S6|1", "S8|1", "S7|1", "S6|2 S8|2 S7|2", "S6|3 S8|3 S7|3"]
    assert any(l.startswith("COMPOSED seed2 host_A=S6,S8,S7 host_C=pas_S4_ppo_s2") for l in st)
    assert any(l.startswith("COMPOSED seed3 host_A=S6,S8,S7 host_C=pas_S4_ppo_s3") for l in st)
    assert not [c for c in env.calls() if "pas_S4_ppo_s2" in c or "pas_S4_ppo_s3" in c]  # never trained, scored, checked, validated
    assert any(" START chain " in l and "kept from before the start: 3" in l for l in env.status())


def test_prerun_line_for_a_vanished_hand_run_refuses_the_start(env):
    env.make_hand("S6")                                                                   # records its pre-run verdict
    shutil.rmtree(env.runs / "pas_s6")
    before = env.state()
    p = env.run()
    assert p.returncode == 2 and "adoption could not honour it" in p.stdout, p.stdout
    assert env.state() == before and not any(" START chain " in l for l in env.status())


def test_fresh_start_refuses_a_state_that_is_not_prerun(env):
    # a run that halted at its very first pre-flight leaves pas_chain/ with only `state` and `claims.lock`: the state's own lines
    # (TREE, BEGIN, HALT) must refuse a second fresh start, not only the extra entries a longer run leaves
    f = env.tmp / "ss.txt"
    f.write_text("LISTEN 0 4096 127.0.0.1:9500 0.0.0.0:*\n")
    assert env.run({"STUB_SS_FILE": str(f)}).returncode == 16 and "S4.s1.train" in _halt(env)[0]
    assert sorted(x.name for x in (env.runs / "pas_chain").iterdir()) == ["claims.lock", "state"]
    before = env.state()
    p = env.run()
    assert p.returncode == 2 and "pas_chain exists" in p.stdout and env.state() == before
    shutil.rmtree(env.runs / "pas_chain")
    p = env.run()                                                                       # status files of a run, without its state
    assert p.returncode == 2 and "pas_chain_status.txt exists" in p.stdout
    for f in ("pas_chain_status.txt", "pas_chain_status.last"):
        (env.runs / f).unlink()
    assert env.run({"STUB_CHECK_STOP": "pas_S4_ppo_s1"}).returncode == 10               # a run's state: only RESUME=1 may go on
    p = env.run()
    assert p.returncode == 2 and "pas_chain exists" in p.stdout
    shutil.rmtree(env.runs / "pas_chain")
    for f in ("pas_chain_status.txt", "pas_chain_status.last"):
        (env.runs / f).unlink()
    env.make_s4()                                                                       # records its pre-run verdict
    (env.runs / "pas_chain" / "queues").mkdir()                                         # anything beside the pre-run state
    p = env.run()
    assert p.returncode == 2 and "pas_chain exists" in p.stdout
    assert [l.split()[0] for l in env.state()] == ["VERDICT"]


def test_unadmit_of_a_hand_made_scenario_blocks_its_claims(env):
    # a scenario made by hand is claimable before its ADMIT (hand_made); once chain-admitted and then withdrawn (UNADMIT) it is not
    env.make_hand("S4", score=True, spread=True)                                        # records its pre-run verdict
    p = env.run({"STUB_CHECK_STOP": "pas_S6_ppo_s1"})
    assert p.returncode == 10 and "S6.s1.check" in _halt(env)[-1], p.stdout[-3000:]
    assert any(l.startswith("ADMIT S4") for l in env.state())
    assert env.run(args=("unadmit", "S4")).returncode == 0
    p = env.run(args=("claim", "pas_S4_ppo_s2"))
    assert p.returncode == 2 and "withdrawn" in p.stdout, p.stdout
    p = env.run(args=("verdict", "S4", "PASS"))
    assert p.returncode == 2 and "withdrawn" in p.stdout, p.stdout
    assert not any(l.startswith("CLAIM ") for l in env.state())


# ------------------------------------------------------------------------------------------------------------------ the auditor's audit of b2f2730 (D3, D4, 5-7)
def test_d3_operator_values_with_whitespace_or_control_characters_are_refused(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    before = env.state()
    good = env.dlog("S6", NOQ_S6)
    for extra, name in (({"DLOG": good + "\nADMIT S8"}, "DLOG"), ({"DLOG": good + " x"}, "DLOG"),
                        ({"ACK": "S6.s1.dtrigger\nADMIT S8"}, "ACK"), ({"ACK_DO": "after\t"}, "ACK_DO"), ({"RESUME": "1 "}, "RESUME"),
                        ({"ACK_DO": "after\n"}, "ACK_DO"), ({"RESUME": "1\n"}, "RESUME"),          # F5: a trailing newline
                        ({"DLOG": good + "\u00a0"}, "DLOG"), ({"DLOG": good + "\u2028"}, "DLOG")):   # F5: NBSP, U+2028 (non-ASCII)
        e = dict({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": good, "STUB_VALUES": v}, **extra)
        p = env.run(e)
        assert p.returncode == 2 and "REFUSE: %s holds a byte outside printable ASCII" % name in p.stdout, (name, repr(extra), p.stdout)
    for arg in ("pas_S4_ppo_s2\nADMIT S8", "pas_S4_ppo_s2\n", "pas_S4_ppo_s2\u00a0"):
        p = env.run(args=("claim", arg))
        assert p.returncode == 2 and "an argument holds a byte outside printable ASCII" in p.stdout, (repr(arg), p.stdout)
    assert env.state() == before and not any(l.startswith("ADMIT S8") for l in env.state())


def test_d3_compose_skips_a_dropped_scenario_even_with_an_admit_line(env):
    # P9: an ADMIT line (crafted, or written before a later halt) and a DROP: the DROP wins; S8 is never queued or claimable
    v = _values("S8", "best", "catch_success_rate", [10.0, 20.0, 10.0, 10.0, 10.0])
    assert env.run({"STUB_VALUES": v}).returncode == 11
    with open(env.runs / "pas_chain" / "state", "a") as f:
        f.write("ADMIT S8 gate 1 clean @x\nVERDICT S8 PASS @x\n")
    assert env.run({"RESUME": "1", "ACK": "S8.s1.spread", "ACK_DO": "drop", "STUB_CHECK_STOP": "pas_S6_ppo_s2"}).returncode == 10
    q = [c.split("QUEUE=")[1].split("OUT=")[0].strip() for c in env.calls() if c.startswith("pilot run")]
    assert q[-1] == "S4|2 S6|2 S7|2", q
    assert any(l.startswith("COMPOSED seed2 host_A=S4,S6,S7 ") for l in env.state())
    p = env.run(args=("claim", "pas_S8_ppo_s3"))
    assert p.returncode == 2 and "dropped (DROP)" in p.stdout, p.stdout


def test_d4_admit_after_a_gate1_ruling_never_says_clean(env):
    # a written `after` past a gate-1 halt (checker REPORT): ADMIT recomputes payloads and validator, and its line names the ruling
    p = env.run({"STUB_CHECK_REPORT": "pas_S6_ppo_s1"})
    assert p.returncode == 10 and "S6.s1.check" in _halt(env)[-1]
    p = env.run({"RESUME": "1", "ACK": "S6.s1.check", "ACK_DO": "after", "STUB_CHECK_STOP": "pas_S8_ppo_s1"})
    assert p.returncode == 10 and "S8.s1.check" in _halt(env)[-1], p.stdout[-3000:]
    a6 = [l for l in env.state() if l.startswith("ADMIT S6")]
    assert len(a6) == 1 and "gate 1 passed by ruling: S6.s1.check" in a6[0] and "clean" not in a6[0], a6
    assert any("S6 seed 1: gate 1 passed by ruling: S6.s1.check" in l for l in env.status())
    assert not any("S6 seed 1: gate 1 clean" in l for l in env.status())
    assert [l for l in env.state() if l.startswith("ADMIT S4")][0].startswith("ADMIT S4 gate 1 clean")


def test_item7_refusal_of_after_past_13_goes_to_the_status_file(env):
    # P10: `after` 13 with a spread payload deleted since: the helper names no trigger, so the D log answers nothing: refused, and the
    # refusal is in the status file, not only in the driver log; nothing else is written
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    (env.runs / "pas_s6_spread" / "pas_S6_ppo_s1.best.r3.json").unlink()
    before = env.state()
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6), "STUB_VALUES": v})
    assert p.returncode == 2 and "names no triggered metric" in p.stdout, p.stdout
    last = env.status()[-1]
    assert " TEST REFUSE S6.s1.dtrigger " in last and "names no triggered metric" in last, last
    assert env.state() == before


def test_spread_payload_hash_is_gated_too(env):
    # N1: the contract hash is checked on the ten spread repeats, not only on the two score payloads
    p = env.run({"STUB_PAY_HASH_R_pas_S6_ppo_s1": "0123456789abcdef"})
    assert p.returncode == 10 and "S6.s1.spread" in _halt(env)[-1] and "contract hash" in _halt(env)[-1], p.stdout[-2000:]


@pytest.mark.parametrize("bad", ["headline", "extra_key", "extra_repeat", "n4"])
def test_spread_summary_and_repeat_set_are_gated(env, bad):
    # N11 the summary's headline, N12 its key set, N14 an extra repeat payload in the spread tree, N13 a summary group with n != 5
    env.make_hand("S4", score=True, spread=True)
    sp = env.runs / "pas_s4_spread"
    summ = json.loads((sp / "spread_summary.txt").read_text())
    if bad == "headline":
        summ["pas_S4_ppo_s1.final"]["headline"] = "reach_success_rate"
    elif bad == "extra_key":
        summ["pas_S4_ppo_s9.final"] = dict(summ["pas_S4_ppo_s1.final"])
    elif bad == "n4":
        summ["pas_S4_ppo_s1.best"]["n"] = 4                          # the ruling still says PASS: only the n check catches it
    else:
        shutil.copy(sp / "pas_S4_ppo_s1.final.r5.json", sp / "pas_S4_ppo_s1.final.r6.json")
    (sp / "spread_summary.txt").write_text(json.dumps(summ, indent=2))
    p = env.run()
    want = {"headline": (14, "summary 4"), "extra_key": (12, "summary 3"), "extra_repeat": (10, "unexpected repeat payloads"),
            "n4": (12, "summary 3")}[bad]
    assert p.returncode == want[0] and "S4.s1.spread" in _halt(env)[-1] and want[1] in _halt(env)[-1], p.stdout[-2000:]


# ------------------------------------------------------------------------------------------------------------------ the group read's race guards (item 6)
PS_STUB = r'''#!/bin/bash
# scripted ps for ONE target pid: -o stat= / -o args= print the next line of $PS_STAT_SEQ / $PS_ARGS_SEQ (the last line repeats)
if [ -n "${PS_TARGET:-}" ] && [[ " $* " == *" -p $PS_TARGET "* ]]; then
  case " $* " in *" stat= "*) f=$PS_STAT_SEQ ;; *" args= "*) f=$PS_ARGS_SEQ ;; *) exec /bin/ps "$@" ;; esac
  n=$(cat "$f.i" 2>/dev/null || echo 1); l=$(sed -n "${n}p" "$f"); [ -z "$l" ] && l=$(tail -1 "$f"); echo $((n + 1)) > "$f.i"
  echo "$l"; exit 0
fi
exec /bin/ps "$@"
'''


def _gs(tmp, pg, fn="group_state", args="pas_pilot.sh", extra=None):
    """Call one driver function in isolation: the driver minus its last line (`main "$@"; exit $?`), sourced."""
    lib = tmp / "lib.sh"
    lines = DRIVER.read_text().splitlines(True)
    assert lines[-1].strip() == 'main "$@"; exit $?'
    lib.write_text("".join(lines[:-1]))
    e = dict(os.environ)
    e.update(extra or {})
    cmd = 'source "%s"; GS_TRIES=5; SHORT_S=0.05; %s %s %s' % (lib, fn, pg, args)
    return subprocess.run(["bash", "-c", cmd], env=e, capture_output=True, text=True, timeout=60).stdout.strip()


def _scripted_ps(tmp, target, args_seq):
    b = tmp / "psbin"
    _w(b / "ps", PS_STUB)
    (tmp / "args.seq").write_text("\n".join(args_seq) + "\n")
    (tmp / "stat.seq").write_text("Ss\n")
    for f in ("args.seq.i", "stat.seq.i"):
        if (tmp / f).exists():
            (tmp / f).unlink()
    return {"PATH": "%s:%s" % (b, os.environ["PATH"]), "PS_TARGET": str(target), "PS_ARGS_SEQ": str(tmp / "args.seq"),
            "PS_STAT_SEQ": str(tmp / "stat.seq")}


def test_group_state_zombie_leader_is_gone(tmp_path):
    # M68: the leader exited and is not reaped (a zombie) while a member lives on: that group is ending -> gone
    b = subprocess.Popen(["bash", "-c", "sleep 60 & exit 0"], start_new_session=True)
    try:
        _until(lambda: subprocess.run(["/bin/ps", "-o", "stat=", "-p", str(b.pid)], capture_output=True, text=True).stdout.strip()
               .startswith("Z"), "the leader to be a zombie", 30)
        assert _gs(tmp_path, b.pid) == "gone"
    finally:
        os.killpg(b.pid, signal.SIGKILL)
        b.wait()


def test_group_state_unlisted_leader_with_a_live_member_is_an_orphan(tmp_path):
    # M71: the leader exited and was reaped, a member of its group lives on: not gone (never stopped as ended) and not a reused pgid
    a = subprocess.Popen(["bash", "-c", "sleep 60 & exit 0"], start_new_session=True)
    a.wait()
    try:
        _until(lambda: subprocess.run(["/bin/ps", "-o", "stat=", "-p", str(a.pid)], capture_output=True, text=True).stdout.strip() == "",
               "the leader to be reaped", 30)
        assert _gs(tmp_path, a.pid) == "orphan"
        why = _gs(tmp_path, "orphan %d pas_pilot.sh" % a.pid, fn="gs_why", args="")
        assert "orphaned member" in why and "pgid reused" not in why, why
        assert "pgid reused" in _gs(tmp_path, "foreign %d pas_pilot.sh" % a.pid, fn="gs_why", args="")
    finally:
        os.killpg(a.pid, signal.SIGKILL)


def test_group_state_reads_foreign_twice_before_calling_it_foreign(tmp_path):
    # M69: one foreign-looking read (a leader mid-exec showing its old argv) followed by ours is live, never foreign
    c = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        assert _gs(tmp_path, c.pid, extra=_scripted_ps(tmp_path, c.pid, ["sleep 300", "bash /x/pas_pilot.sh"])) == "live"
        assert _gs(tmp_path, c.pid, extra=_scripted_ps(tmp_path, c.pid, ["sleep 300", "sleep 300"])) == "foreign"
    finally:
        c.kill()
        c.wait()


def test_group_state_unreadable_argv_is_read_again(tmp_path):
    # M70: an unreadable argv (macOS "(bash)", Linux "[bash]") is unsure and read again, never counted as foreign
    c = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        for unread in ("(bash)", "[bash]"):
            assert _gs(tmp_path, c.pid, extra=_scripted_ps(tmp_path, c.pid, [unread, unread, "bash /x/pas_pilot.sh"])) == "live", unread
    finally:
        c.kill()
        c.wait()


def test_adopting_an_orphaned_group_halts_and_names_it(env):
    # M71 end to end: S4's hand launcher has exited but a member of its group still runs: the adoption halts 10 (never signalled),
    # and the reason names an orphaned member of the group, not a reused pgid
    o = env.runs / "pas_s4"
    o.mkdir()
    a = subprocess.Popen(["bash", "-c", "sleep 120 & exit 0"], start_new_session=True)
    a.wait()
    env.hand_procs.append(a)
    (o / "launcher.pgid").write_text("%d\n" % a.pid)
    (env.runs / ".pgids" / ("launcher.%d" % a.pid)).write_text("pas_pilot.sh OUT=%s\n" % o)
    assert env.run(args=("verdict", "S4", "PASS")).returncode == 0
    p = env.run({"CH_GS_TRIES": "40"})
    assert p.returncode == 10 and "S4.s1.train" in _halt(env)[-1] and "orphaned member" in _halt(env)[-1], p.stdout[-2000:]
    assert "pgid reused" not in _halt(env)[-1]
    os.killpg(a.pid, 0)   # its member still runs: never signalled



# ------------------------------------------------------------------------------------------------------------------ the auditor's audit of 6286545 (F1-F10)
def _tamper_targets(env):
    pr = env.h / "uav_pas" / "analysis" / "inputs" / "pas" / "probes"
    return "%s %s" % (pr / "pas_metric_spread.py", env.h / "pas_validator_s5" / "check_stage11_run.py")


@pytest.mark.parametrize("when,halt_at", [("before", "S4.s1.check"), ("at_check", "S4.s1.snippet"), ("at_snippet", "S4.s1.score"),
                                          ("at_validator", "S4.s1.dtrigger")])
def test_f1_pinned_code_is_checked_before_every_gate(env, when, halt_at):
    # F1: a pinned file changed (one byte appended to the deployed helper and validator) halts 16 at the NEXT gate, launch or not;
    # S4 is made by hand, so none of its steps launches anything (no pre-flight) and nothing is ADMITted
    env.make_hand("S4", score=True, spread=True)
    t = _tamper_targets(env)
    extra = {}
    if when == "before":
        for f in t.split():
            open(f, "ab").write(b"#")
    else:
        extra = {{"at_check": "STUB_APPEND_AT_CHECK", "at_snippet": "STUB_APPEND_AT_SNIPPET", "at_validator": "STUB_APPEND_AT_VAL"}[when]: t}
    p = env.run(extra)
    assert p.returncode == 16 and halt_at in _halt(env)[-1] and "sha mismatch" in _halt(env)[-1], p.stdout[-3000:]
    assert not any(l.startswith("ADMIT ") for l in env.state())
    assert not [c for c in env.calls() if c.startswith("pilot run")]


def test_f1_pinned_code_is_checked_before_admit_past_a_d_trigger(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    for f in _tamper_targets(env).split():
        open(f, "ab").write(b"#")
    before = env.state()
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": env.dlog("S6", NOQ_S6), "STUB_VALUES": v})
    assert p.returncode == 2 and "sha mismatch" in p.stdout, p.stdout
    assert env.state() == before and " TEST REFUSE S6.s1.dtrigger " in env.status()[-1]


def test_f1_every_read_only_gate_calls_the_pinned_code_check():
    # the per-step behaviour is tested above where a stub can change a file between steps; this pins the rest (spread re-gates, the
    # validator step, the seed-k steps) to the same first call
    t = DRIVER.read_text()
    for fn in ("snippet() {", "run_checker() {", "run_validator() {", "spread_gates() {", "admit_gates() {", "dlog_check() {"):
        body = t.split("\n" + fn, 1)[1].split("\n}\n", 1)[0]
        assert "static_gate" in body, fn
    for fn in ("step_score1() {", "step_spread1() {"):
        body = t.split("\n" + fn, 1)[1].split("\n}\n", 1)[0]
        assert body.count("static_gate || return 16") == 1 and body.index("static_gate") < body.index("live_pas_groups"), fn
    body = t.split("\nstep_scorek() {", 1)[1].split("\n}\n", 1)[0]
    assert body.index("static_gate") < body.index("pay_check score")


def _after13_s4(env):
    v = json.dumps({"S4": {"final": {"completion_rate": 0.0, "reach_success_rate": 100.0},
                           "best": {"completion_rate": 0.0, "reach_success_rate": 100.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    chosen = "CHOSEN step 750000 for completion_rate (ladder score 42.0 is reported, not a repeat)"
    return {"RESUME": "1", "ACK": "S4.s1.dtrigger", "ACK_DO": "after", "STUB_VALUES": v,
            "DLOG": env.dlog("S4", [chosen] + _noq("S4", ("reach_success_rate",)))}


_F2 = {"hollow_set_aside": ({}, "fail the payload gate"), "n10": ({"n": 10}, "n=10"), "eval_seed1": ({"eval_seed": 1}, "eval_seed=1"),
       "jitter0": ({"spawn_jitter": 0.0}, "spawn_jitter=0.0"), "hash": ({"contract_hash": "0123456789abcdef"}, "contract hash"),
       "protocol": ({"protocol": "v5"}, "contract protocol"), "ckpt_other_tree": ({}, "ckpt"), "extra_r6": ({}, "do not rule PASS"),
       "hollow_in_place_r6": ({}, "do not rule PASS"), "second_group": ({}, "do not rule PASS")}


@pytest.mark.parametrize("spoil", sorted(_F2))
def test_f2_chosen_repeats_are_payload_gated(env, spoil):
    # F2: the 5 repeats of a CHOSEN rung are pay_checked (n, error, hash, protocol, eval seed, jitter, reward mode, ckpt bound to the
    # run's rl_<S>_steps.zip), nothing else may sit under their prefix; X02 (a hollow in place) and X03 (a second group) are refused by
    # the helper re-rule itself, before the payload gate (its message)
    ack = _after13_s4(env)
    kw, why = _F2[spoil]
    if spoil == "ckpt_other_tree":
        kw = {"ckpt": str(env.runs / "pas_s4_old" / "pas_S4_ppo_s1" / "ckpt" / "rl_750000_steps.zip")}
    env.d_repeats("S4", 750000, "completion_rate", [40.0, 41.0, 42.0, 40.0, 43.0], **kw)
    d = env.runs / "pas_s4_spread_D"
    pre = "pas_S4_ppo_s1-step750000.ladder"
    if spoil == "hollow_set_aside":
        (d / (pre + ".r3.json.hollow.1760000000")).write_text('{"error": "x"}')
    elif spoil == "extra_r6":
        shutil.copy(d / (pre + ".r5.json"), d / (pre + ".r6.json"))
    elif spoil == "hollow_in_place_r6":
        (d / (pre + ".r6.json")).write_text(json.dumps({"error": "stub", "completion_rate": 41.0}))
    elif spoil == "second_group":
        for i in range(1, 6):
            shutil.copy(d / (pre + ".r%d.json" % i), d / (pre + "X.r%d.json" % i))
    p = env.run(ack)
    assert p.returncode == 2 and why in p.stdout, (spoil, p.stdout)
    assert not any(l.startswith("ADMIT S4") for l in env.state())
    assert " TEST REFUSE S4.s1.dtrigger " in env.status()[-1]


_F3 = ["partial_form", "no_d_out", "nineteen", "inside_band", "ckpt_other_tree", "hollow_set_aside", "eval_seed", "ckpt_gone", "good"]


@pytest.mark.parametrize("case", _F3)
def test_f3_no_qualifier_is_backed_by_the_ladder_payloads(env, case):
    # F3: "NO QUALIFIER" must be the "all 20 ladder rungs" form and the D OUT's ladder must hold the run's 20 payloads, pay_checked, ckpt
    # bound to each periodic checkpoint, the metric outside [20, 80] on every rung; anything less is refused
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    lines = NOQ_S6
    if case == "partial_form":
        lines = ["NO QUALIFIER for completion_rate on pas_S6_ppo_s1: only 3 of 20 ladder rungs scored, none inside [20, 80]; the "
                 "admission rests on the two checkpoints of pas_S6_ppo_s1 (final and best), saturated on completion_rate"]
    lv = {"completion_rate": (lambda n: 50.0 if n == 1000000 else 0.0)} if case == "inside_band" else None
    dl = env.dlog("S6", lines, ladder=(case != "no_d_out"), ladder_values=lv)
    ld = env.runs / "pas_s6_spread_D" / "ladder"
    if case == "nineteen":
        (ld / "pas_S6_ppo_s1.step500000.json").unlink()
    elif case == "ckpt_other_tree":
        f = ld / "pas_S6_ppo_s1.step500000.json"
        env.edit_payload(f, ckpt=str(env.runs / "pas_s6_old" / "pas_S6_ppo_s1" / "ckpt" / "rl_500000_steps.zip"))
    elif case == "hollow_set_aside":
        (ld / "pas_S6_ppo_s1.step500000.json.hollow.1760000000").write_text('{"error": "x"}')
    elif case == "eval_seed":
        env.edit_payload(ld / "pas_S6_ppo_s1.step500000.json", eval_seed=901)
    elif case == "ckpt_gone":   # a periodic checkpoint (and its rung) gone since the snippet passed: the ladder must still be 20 of 20
        (env.runs / "pas_s6" / "pas_S6_ppo_s1" / "ckpt" / "rl_500000_steps.zip").unlink()
        for x in ("json", "log"):
            (ld / ("pas_S6_ppo_s1.step500000.%s" % x)).unlink()
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": dl, "STUB_VALUES": v,
                 "STUB_CHECK_STOP": "pas_S8_ppo_s1"})
    if case == "good":
        assert p.returncode == 10 and "S8.s1.check" in _halt(env)[-1], p.stdout[-3000:]
        assert any(l.startswith("ADMIT S6") for l in env.state())
        return
    assert p.returncode == 2, (case, p.stdout)
    assert ("no 'NO QUALIFIER for completion_rate" in p.stdout) if case == "partial_form" else ("does not back NO QUALIFIER" in p.stdout)
    assert not any(l.startswith("ADMIT S6") for l in env.state())


def test_f4_drop_refuses_claim_and_verdict(env):
    # F4: a hand-made S4 whose spread FAILs (11) is dropped: from then on `verdict` and `claim` refuse it, whatever else the state says
    v = {"S4": {"best": {"reach_success_rate": [40.0, 41.0, 44.0, 40.0, 40.0]}}}
    env.make_hand("S4", score=True, spread=True, values=v)
    assert env.run({"STUB_VALUES": json.dumps(v)}).returncode == 11
    assert env.run({"RESUME": "1", "ACK": "S4.s1.spread", "ACK_DO": "drop", "STUB_CHECK_STOP": "pas_S6_ppo_s1"}).returncode == 10
    for args in (("verdict", "S4", "PASS"), ("claim", "pas_S4_ppo_s2")):
        p = env.run(args=args)
        assert p.returncode == 2 and "dropped (DROP)" in p.stdout, (args, p.stdout)
    assert not any(l.startswith("CLAIM ") for l in env.state())
    assert any(" VERDICT S4 " in l and "refused once S4 is dropped or unadmitted" in l for l in env.status())   # the corrected text


def test_f7_x22_admit_after_a_d_trigger_names_both_rulings(env):
    # F7 and X22: past a gate-1 ruling AND a D-trigger ruling, the ADMIT line names both: never "gate 1 clean", and the D log by path+sha
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v, "STUB_CHECK_REPORT": "pas_S6_ppo_s1"}).returncode == 10
    assert env.run({"RESUME": "1", "ACK": "S6.s1.check", "ACK_DO": "after", "STUB_VALUES": v}).returncode == 13
    dl = env.dlog("S6", NOQ_S6)
    p = env.run({"RESUME": "1", "ACK": "S6.s1.dtrigger", "ACK_DO": "after", "DLOG": dl, "STUB_VALUES": v,
                 "STUB_CHECK_STOP": "pas_S8_ppo_s1"})
    assert p.returncode == 10 and "S8.s1.check" in _halt(env)[-1], p.stdout[-3000:]
    a6 = [l for l in env.state() if l.startswith("ADMIT S6")]
    assert len(a6) == 1 and "gate 1 passed by ruling: S6.s1.check" in a6[0] and "clean" not in a6[0], a6
    assert "D trigger passed by ruling: dlog=%s sha256=%s" % (dl, _sha(dl)) in a6[0], a6


@pytest.mark.parametrize("step,sc,env_halt", [("train", "S4", {"STUB_PILOT_NOCOMPLETE": "1"}),
                                              ("snippet", "S6", {"STUB_SNIPPET_BAD": "pas_S6_ppo_s1"}),
                                              ("score", "S6", {"STUB_SCORE_FAIL": "pas_S6_ppo_s1"}),
                                              ("validator", "S6", {"STUB_VAL_BAD": "pas_S6_ppo_s1"})])
def test_x18_x21_every_gate1_step_passed_by_ruling_is_named_at_admit(env, step, sc, env_halt):
    # X18-X21: an `after` past the train, snippet, score or validator step of a seed 1 is named on its ADMIT line
    p = env.run(env_halt)
    assert p.returncode in (10, 18) and "%s.s1.%s" % (sc, step) in _halt(env)[-1], p.stdout[-3000:]
    stop = "pas_S6_ppo_s1" if sc == "S4" else "pas_S8_ppo_s1"
    p = env.run({"RESUME": "1", "ACK": "%s.s1.%s" % (sc, step), "ACK_DO": "after", "STUB_CHECK_STOP": stop})
    assert p.returncode == 10, p.stdout[-3000:]
    a = [l for l in env.state() if l.startswith("ADMIT %s" % sc)]
    assert len(a) == 1 and "gate 1 passed by ruling: %s.s1.%s" % (sc, step) in a[0], a


def test_f8_a_mismatched_ack_is_refused_into_the_status_file(env):
    v = json.dumps({"S6": {"final": {"completion_rate": 0.0}, "best": {"completion_rate": 0.0}}})
    assert env.run({"STUB_VALUES": v}).returncode == 13
    before = env.state()
    p = env.run({"RESUME": "1", "ACK": "S6.s1.validator", "ACK_DO": "after"})
    assert p.returncode == 2 and "pending step S6.s1.dtrigger" in p.stdout
    assert " TEST REFUSE S6.s1.dtrigger " in env.status()[-1] and "pending step S6.s1.dtrigger" in env.status()[-1]
    assert env.state() == before


# ------------------------------------------------------------------------------------------------------------------ hand-made seed-2/3 runs (the state of 2026-10-12)
HAND_SEEDK = {"pas_s6s8s7_seed2": ("pas_S6_ppo_s2", "pas_S8_ppo_s2", "pas_S7_ppo_s2"),
              "pas_tl_s4s8": ("pas_S4_ppo_s2", "pas_S4_ppo_s3"),
              "pas_s6s8s7_seed3": ("pas_S6_ppo_s3", "pas_S8_ppo_s3", "pas_S7_ppo_s3")}


def test_hand_seedk_runs_are_claimed_before_the_first_run_and_never_composed(env):
    # every seed 1 made by hand and admitted (verdicts recorded); the seed-2 queue by hand on host_A, S4 s2/s3 on host_C (placeholders
    # on host_A), the seed-3 queue by hand: a fresh start refuses an unclaimed one, never takes it for a seed-1 tree; claimed, the chain
    # re-gates the four seed-1 trees and composes empty seed-2/3 queues: it trains, scores and spreads nothing
    for sc in ("S4", "S6", "S8", "S7"):
        env.make_hand(sc, score=True, spread=True)
    for tree, runs in HAND_SEEDK.items():
        for r in runs:
            (env.runs / tree / r).mkdir(parents=True)
    p = env.run()
    assert p.returncode == 2 and "is a seed-2 run made outside the chain and is not claimed" in p.stdout, p.stdout
    assert not any(l.startswith("TREE ") for l in env.state())
    for runs in HAND_SEEDK.values():
        for r in runs:
            assert env.run(args=("claim", r)).returncode == 0, r
    p = env.run()
    assert p.returncode == 0, p.stdout[-3000:]
    st = env.state()
    for sc in ("S4", "S6", "S8", "S7"):
        assert any(l.startswith("ADMIT %s" % sc) for l in st), sc
    assert not [c for c in env.calls() if c.startswith(("pilot run", "score ", "spread "))]
    assert any(l.startswith("COMPOSED seed2 host_A=none ") for l in st) and any(l.startswith("EMPTY seed2") for l in st)
    assert any(l.startswith("COMPOSED seed3 host_A=none ") for l in st) and any(l.startswith("EMPTY seed3") for l in st)
    assert not any(l.startswith("TREE ") and ("seed2/" in l or "pas_tl_s4s8" in l or "s6s8s7" in l) for l in st)
    assert not [c for c in env.calls() if any(r in c for runs in HAND_SEEDK.values() for r in runs)]


def test_unclaimed_hand_seedk_run_appearing_after_the_start_halts_compose(env):
    # a hand seed-2 run that appears after the fresh start (the checker stub makes it at S4's check) is never queued: compose halts 10
    d = env.runs / "pas_s6s8s7_seed2" / "pas_S6_ppo_s2"
    p = env.run({"STUB_CHECK_MKDIR": str(d)})
    assert p.returncode == 10 and "seed2.compose" in _halt(env)[-1] and str(d) in _halt(env)[-1], p.stdout[-3000:]
    assert not [c for c in env.calls() if c.startswith("pilot run QUEUE=S4|2")]
    assert not any(l.startswith("COMPOSED seed2") for l in env.state())
