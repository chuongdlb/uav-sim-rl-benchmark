#!/bin/bash
# COURSE-ARM COPY of training/pas/pas_pilot.sh, MADE by training/pas/make_course_scripts.py -- never edited by hand.
# Delta: PPO only; queue scenarios S4/S6/S7 only; reward mode course (K_P 80, F 800 on the trainer line); the pre-flight
# builds the COURSE env through the hub and checks the five magnitudes, one step with harm_course_terms and harm_T, and
# REFUSES unless the printed contract hash is the one admitted for that scenario (ALLOWED, a literal MADE from
# check_stage11_run.HASH); repin_819 also recognises this script.
# ProjectAirSim (pas) pilot launcher -- Stage-11b shape (analysis/inputs/probes/v6_stage11b.sh), pas lifecycle.
#
#   QUEUE=queue.txt [ALGO=ppo] [PAR=1] [CPUS=8-27] [OUT=~/uav_pas/runs/pas_pilot] training/pas/pas_pilot.sh
#   OUT=... training/pas/pas_pilot.sh stop_all     # stop every server block recorded under OUT, verify none lives
#   OUT=... training/pas/pas_pilot.sh repin_819    # move every live pas process of OUT to CPUs 8-19 (see below)
#   queue lines: <scenario>|<seed>, e.g. S1|1
#
# the PI 2026-10-09: SB3 backbone; pilot S1-S3 x seeds 1-3; PPO first. host_A CPUs: peer session owns 0-7 (NEVER
# used here); v6-airsim owns 8-19; 20-27 are v6-train's, lent while it runs nothing. On its 60-minute notice:
# `repin_819` re-pins every recorded server and trainer pid, with all descendants (walked by parent pid,
# never by name), to 8-19 via `taskset -a -p -c 8-19`, and writes 8-19 to $OUT/cpus so no later run starts
# on 20-27. Nothing is killed.
#
# STOP PROCEDURE: kill the launcher's process group (`kill -TERM -<pgid>`; every worker and trainer is in
# it), then `pas_pilot.sh stop_all`, which stops every server block recorded under OUT (servers run in their
# own sessions, so a group kill never reaches them) and verifies that no recorded server pid is alive.
# Workers also stop their own servers on EXIT, and on TERM/INT/HUP (trap -> exit 143 -> EXIT).
#
# What each run gets:
#   * its OWN servers: n_envs train servers + 1 eval server (PPO 4+1, TD3 1+1), started on the current CPU
#     set ($OUT/cpus), on a port block unique to the queue line (base 9100 + 12*line), stopped by recorded
#     process group -- never by name (pas_servers.py);
#   * a side record ($OUT/side/<run>.json, copied into the run dir at the end): Blocks binary + zip sha256,
#     ProjectAirSim tag and source commit, client version, server command lines, ports, CPU set, host,
#     launcher + harness sha256, python/torch/SB3/numpy/gymnasium versions (the auditor A2, A6 S3);
#   * the trainer pinned to the CPU set: `ablation_train.py --sim pas ... --device cpu --spawn_jitter 0.1`,
#     CUDA_VISIBLE_DEVICES empty; its pid in $OUT/pids/<run>.pid.
#
# PRE-FLIGHT (Stage-11b rule 1/3): for each scenario in the queue, one server is started and the exact env
# the trainer builds (ablation_train.make_env) is constructed in a child; contract_stamp() must read
# protocol v6, band DC 0.7992 / DD 0.1004, list projectairsim_envs.v6_actuation (which also proves the plant
# was loaded from under UAV_ROOT), and the action space must be Box(-1, 1, (4,)).
#
# ONE LAUNCHER PER OUT (flock on $OUT/.launcher.lock): two queues on one OUT would give one run two port
# blocks and two writers (the 2026-09-22 incident). An existing run dir without final_model.zip is REFUSED,
# never resumed or overwritten (the hub would resume, ablation_train.py:1016).
# NEVER OVERWRITE THIS FILE WHILE A LANE RUNS FROM IT (bash reads it as it executes). Deploy edits under a
# new name.
set -u
MODE="${1:-run}"
ALGO="${ALGO:-ppo}"
[ "$ALGO" = ppo ] || { echo "REFUSE: the course arm is PPO only (ALGO=$ALGO)"; exit 1; }
KP=80; FF=800                                  # fixed, not overridable: the arm is defined by these
PAR="${PAR:-1}"
STEPS="${STEPS:-5000000}"
JIT="${JIT:-0.1}"
OUT="${OUT:-$HOME/uav_pas/runs/pas_course}"
export UAV_ROOT="$HOME/uav_pas"
MSC="${MSC:-$UAV_ROOT/training/common}"
PY="${PY:-$HOME/pas/venv/bin/python}"            # overridable for the stub harness only
SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p "$OUT/logs" "$OUT/side" "$OUT/servers" "$OUT/pids"
# Process-group registry (the auditor 2026-10-10): every pas script records its own pgid here so repin_819 can move
# the WHOLE group (shells, xargs, workers, wrappers) -- walking down from servers and trainers never reaches them.
PGID_DIR="${PGID_DIR:-$HOME/uav_pas/runs/.pgids}"
mkdir -p "$PGID_DIR"
export ALGO PAR STEPS JIT OUT MSC PY SRV PGID_DIR KP FF

recorded_server_pids() {   # every pid recorded in any live servers.json under OUT
  "$PY" - "$OUT" <<'EOF'
import glob, json, os, sys
for f in glob.glob(os.path.join(sys.argv[1], "servers", "*", "servers.json")):
    for s in json.load(open(f))["servers"]:
        print(s["pid"])
EOF
}

descendants() {   # pid and all descendants, by parent pid
  local p
  echo "$1"
  for p in $(pgrep -P "$1" 2>/dev/null); do descendants "$p"; done
}

if [ "$MODE" = stop_all ]; then
  for f in "$OUT"/servers/*/servers.json; do
    [ -e "$f" ] || continue
    "$PY" "$SRV" stop --dir "$(dirname "$f")"
  done
  alive=0
  for f in "$OUT"/servers/*/servers.json.stopped.*; do
    [ -e "$f" ] || continue
    for pid in $("$PY" -c 'import json,sys;[print(s["pid"]) for s in json.load(open(sys.argv[1]))["servers"]]' "$f"); do
      [ -d "/proc/$pid" ] && { echo "ALIVE pid $pid ($f)"; alive=1; }
    done
  done
  [ $alive -eq 0 ] && echo "stop_all: no recorded server pid alive" || exit 1
  exit 0
fi

if [ "$MODE" = repin_819 ]; then
  echo "8-19" > "$OUT/cpus"
  groups=""
  for f in "$PGID_DIR"/*.*; do   # a group counts only while its LEADER (pid == pgid) still runs a pas script
    [ -e "$f" ] || continue
    g=${f##*.}
    if [ -r "/proc/$g/cmdline" ] && tr '\0' ' ' < "/proc/$g/cmdline" | grep -qE 'pas_pilot\.sh|pas_score\.sh|pas_rescore_spread\.sh|pas_pilot_course\.sh|pas_score_course\.sh'; then
      groups="$groups $g"
    else
      echo "stale registry entry $(basename "$f") (leader gone or not a pas script) -- skipped"
    fi
  done
  for g in $groups; do
    for p in $(ps -eo pid=,pgid= | awk -v g="$g" '$2 == g {print $1}'); do
      taskset -a -p -c 8-19 "$p" > /dev/null 2>&1 && echo "repinned $p (group $g)"
    done
  done
  for top in $(recorded_server_pids) $(cat "$OUT"/pids/*.pid 2>/dev/null); do
    [ -d "/proc/$top" ] || continue
    for pid in $(descendants "$top"); do taskset -a -p -c 8-19 "$pid" > /dev/null && echo "repinned $pid"; done
  done
  bad=0
  for g in $groups; do
    for p in $(ps -eo pid=,pgid= | awk -v g="$g" '$2 == g {print $1}'); do
      m=$(taskset -cp "$p" 2>/dev/null | sed 's/.*: //')
      [ -z "$m" ] || [ "$m" = "8-19" ] || { echo "NOT 8-19: pid $p group $g mask $m"; bad=1; }
    done
  done
  for top in $(recorded_server_pids) $(cat "$OUT"/pids/*.pid 2>/dev/null); do
    for pid in $(descendants "$top"); do
      m=$(taskset -cp "$pid" 2>/dev/null | sed 's/.*: //')
      [ -z "$m" ] || [ "$m" = "8-19" ] || { echo "NOT 8-19: pid $pid mask $m"; bad=1; }
    done
  done
  [ $bad -eq 0 ] && echo "repin_819: every registered group member and server/trainer descendant is on 8-19" || exit 1
  exit 0
fi

[ "$MODE" = run ] || { echo "unknown mode $MODE"; exit 2; }
QUEUE="${QUEUE:?set QUEUE -- lines of '<scenario>|<seed>'}"
[ -s "$QUEUE" ] || { echo "REFUSE: QUEUE=$QUEUE is missing or empty"; exit 1; }
for _sc in $(cut -d'|' -f1 "$QUEUE" | sort -u); do
  case "$_sc" in S4|S6|S7) ;; *) echo "REFUSE: the course arm has S4 S6 S7 only (queue has $_sc)"; exit 1 ;; esac
done
cpus_ok() { case ",$1," in *,0-*|*,[0-7],*|*,[0-7]-*) return 1 ;; esac; return 0; }
CPUS="${CPUS:-8-27}"
cpus_ok "$CPUS" || { echo "REFUSE: CPUS=$CPUS touches 0-7 (peer session)"; exit 1; }
taskset -cp "$CPUS" $$ >/dev/null   # self-pin: every wrapper (timeout, bash) this script spawns starts
                                     # inside CPUS (2026-10-10: a `timeout` outside taskset kept 0-27)
MY_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$MY_PGID" = "$$" ] || { echo "REFUSE: launch under setsid (pgid $MY_PGID != pid $$): a repin finds a script only through its own group"; exit 1; }
exec 8>"$OUT/.launcher.lock"
flock -n 8 || { echo "REFUSE: another launcher holds $OUT"; exit 1; }
echo "$CPUS" > "$OUT/cpus"
echo "$MY_PGID" > "$OUT/launcher.pgid"
echo "pas_pilot_course.sh OUT=$OUT" > "$PGID_DIR/launcher.$MY_PGID"
LAUNCHER_SHA=$(sha256sum "$0" | cut -c1-64)
export LAUNCHER_SHA
export -f cpus_ok

reward_mode_for() {   # the course arm trains every scenario on the course reward
  echo course
}
n_train_envs() { [ "$ALGO" = ppo ] && echo 4 || echo 1; }
cur_cpus() { local c; c=$(cat "$OUT/cpus" 2>/dev/null); if cpus_ok "$c"; then echo "$c"; else echo "8-19"; fi; }
export -f reward_mode_for n_train_envs cur_cpus

# --- pre-flight ---------------------------------------------------------------------------------
PRE_DIR=""
trap '[ -n "$PRE_DIR" ] && "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1' EXIT
trap 'exit 143' TERM INT HUP
for sc in $(cut -d'|' -f1 "$QUEUE" | sort -u); do
  PRE_DIR="$OUT/servers/preflight_$sc"
  "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1      # a crashed earlier invocation's servers first
  rm -rf "$PRE_DIR"
  "$PY" "$SRV" start --dir "$PRE_DIR" --n 1 --base 9090 --cpus "$(cur_cpus)" >/dev/null || { echo "REFUSE: preflight server $sc"; exit 1; }
  # shellcheck disable=SC1091
  res=$( (source "$PRE_DIR/pas_env.sh"; taskset -c "$(cur_cpus)" "$PY" - "$MSC" "$sc" "$ALGO" 2>&1 <<'EOF'
import sys
msc, sc, algo = sys.argv[1:4]
sys.path.insert(0, msc)
import numpy as np
import ablation_train as a
e = a.build_env("pas", sc, algo, "course", False, 1, 0, spawn_jitter=0.1, course_params={"K_P": 80.0, "F": 800.0})
from contract_stamp import contract_stamp
c = contract_stamp()
bad = []
if c["protocol"] != "v6": bad.append("protocol=%s" % c["protocol"])
if c["band"] != {"DC": 0.7992, "DD": 0.1004}: bad.append("band=%s" % c["band"])
s = e.action_space
if not (s.shape == (4,) and np.all(s.low == -1.0) and np.all(s.high == 1.0)): bad.append("action_space=%s" % (s,))
mods = sorted(m for m in c["modules"] if m.startswith("projectairsim_envs"))
if "projectairsim_envs.v6_actuation" not in mods: bad.append("stamp lacks v6_actuation: %s" % mods)
hr = e
while not isinstance(hr, a.HarmonizedReward): hr = hr.env
p = hr.course_params
if hr.reward_mode != "course" or (p["K_P"], p["G"], p["C"], p["c_rem"], p["F"]) != (80.0, 200.0, 500.0, 1.0, 800.0):
    bad.append("reward=%s %s" % (hr.reward_mode, p))
e.reset(seed=1)
_, _r, _t, _tr, info = e.step(np.zeros(s.shape, np.float32))
if "harm_course_terms" not in info: bad.append("no course terms in info")
ALLOWED = {'S4': ['be383a5f1fa8ca26'], 'S6': ['a6baa81576c05cd0'], 'S7': ['6d59fb67954f3597']}   # MADE from check_stage11_run.HASH[("pas", sc, "ppo")] by make_course_scripts.py, never edited by hand
if sc not in ALLOWED: bad.append("no admitted hash for pas %s ppo (the course arm has S4 S6 S7)" % sc)
elif c["contract_hash"] not in ALLOWED[sc]: bad.append("contract_hash %s is not an admitted hash for pas %s: %s" % (c["contract_hash"], sc, ALLOWED[sc]))
if info.get("harm_T") != e.unwrapped._max_episode_steps: bad.append("harm_T=%s, env horizon %s" % (info.get("harm_T"), e.unwrapped._max_episode_steps))
e.close()
print(("BAD " + "; ".join(bad)) if bad else ("OK %s %s %s T=%s K_P=%s F=%s" % (c["contract_hash"], type(e.unwrapped).__name__, s.shape, info.get("harm_T"), p["K_P"], p["F"])))
EOF
) | tail -1)
  "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null
  PRE_DIR=""
  case "$res" in
    OK*) echo "preflight pas $sc $ALGO: $res" ;;
    *)   echo "REFUSE: preflight pas $sc $ALGO: $res"; exit 1 ;;
  esac
done

side_record() {   # run sdir -> json
  "$PY" - "$1" "$2" "$MSC" <<'EOF'
import hashlib, importlib.metadata as md, json, os, platform, socket, sys, time
run, sdir, msc = sys.argv[1:4]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
home = os.path.expanduser("~")
root = os.environ["UAV_ROOT"]
rec = {"run": run, "host": socket.gethostname(), "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
       "pas_tag": "v1.0.1", "pas_source_commit": "0975545",
       "blocks_binary_sha256": sha(f"{home}/pas/blocks/Blocks/Binaries/Linux/Blocks-Linux-Shipping"),
       "blocks_zip": "Blocks-Linux-1.0.1.zip", "blocks_zip_sha256": sha(f"{home}/pas/Blocks-Linux-1.0.1.zip"),
       "versions": {"python": platform.python_version(),
                    **{p: md.version(p) for p in ("projectairsim", "torch", "stable_baselines3", "numpy",
                                                  "gymnasium")}},
       "harness_sha256": {f: sha(os.path.join(msc, f)) for f in ("ablation_train.py", "ablation_eval.py",
                                                               "contract_stamp.py")}
                         | {"pas_servers.py": sha(os.path.join(root, "training", "pas", "pas_servers.py"))},
       "launcher_sha256": os.environ["LAUNCHER_SHA"],
       "servers": json.load(open(os.path.join(sdir, "servers.json")))["servers"],
       "cpus": open(os.path.join(os.environ["OUT"], "cpus")).read().strip(),
       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
print(json.dumps(rec, indent=2))
EOF
}
export -f side_record

one() {
  IFS='|' read -r sc seed idx <<< "$1"
  run="pas_${sc}_${ALGO}_s${seed}"; d="$OUT/$run"; sdir="$OUT/servers/$run"
  [ -f "$d/final_model.zip" ] && { echo "SKIP $run (final_model.zip exists)"; return 0; }
  [ -e "$d" ] && { echo "REFUSE $run: $d exists without final_model.zip (never resumed or overwritten)"; return 1; }
  "$PY" "$SRV" stop --dir "$sdir" >/dev/null 2>&1          # a crashed earlier invocation's servers first
  rm -rf "$sdir"
  trap '"$PY" "$SRV" stop --dir "'"$sdir"'" >/dev/null 2>&1' EXIT
  trap 'exit 143' TERM INT HUP
  cpus=$(cur_cpus)
  base=$((9100 + 12 * idx))
  n=$(( $(n_train_envs) + 1 ))
  if ! "$PY" "$SRV" start --dir "$sdir" --n "$n" --base "$base" --cpus "$cpus" > "$OUT/logs/$run.servers.log" 2>&1; then
    echo "FAIL $run: servers did not start"; return 1
  fi
  side_record "$run" "$sdir" > "$OUT/side/$run.json"
  rm=$(reward_mode_for "$sc")
  echo "START $run rm=$rm ports=$base.. cpus=$cpus $(date +%H:%M)"
  # shellcheck disable=SC1091
  ( source "$sdir/pas_env.sh"
    echo "$BASHPID" > "$OUT/pids/$run.pid"
    exec taskset -c "$cpus" "$PY" "$MSC/ablation_train.py" --sim pas --scenario "$sc" --algo "$ALGO" \
      --seed "$seed" --timesteps "$STEPS" --reward_mode "$rm" --course_K_P "$KP" --course_F "$FF" --device cpu --spawn_jitter "$JIT" \
      --out "$d" ) > "$OUT/logs/$run.log" 2>&1 < /dev/null
  rc=$?
  rm -f "$OUT/pids/$run.pid"
  [ -d "$d" ] && cp "$OUT/side/$run.json" "$d/pas_side_record.json"
  if [ $rc -eq 0 ] && [ -f "$d/final_model.zip" ]; then echo "DONE $run $(date +%H:%M)"; else echo "FAIL $run rc=$rc $(date +%H:%M)"; fi
}
export -f one

echo "PAS COURSE $ALGO (K_P $KP, F $FF): $(wc -l < "$QUEUE") runs, $STEPS steps, jitter $JIT, PAR=$PAR, CPUS=$CPUS, launcher ${LAUNCHER_SHA:0:12}, $(date)"
awk '{printf "%s|%d\n", $0, NR-1}' "$QUEUE" | xargs -I{} -P "$PAR" bash -c 'one "$@"' _ {}
echo "PAS COURSE $ALGO COMPLETE $(date)"
