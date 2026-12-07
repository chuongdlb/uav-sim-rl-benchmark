#!/bin/bash
# TASK-ARM COPY of training/pas/pas_pilot_td3.sh, MADE by training/pas/make_task_scripts.py -- never edited by hand.
# Delta: queue scenarios S5/S7/S8 only; reward mode task (constants fixed in the hub); the pre-flight builds the TASK env through the hub and REFUSES unless the
# printed contract hash is the one admitted for that scenario (ALLOWED, a literal MADE from check_stage11_run.HASH). TD3 only, OUT required, CPUS required.
# pas_pilot_td3.sh -- MADE by analysis/inputs/pas/probes/make_pilot_td3.py from the deployed training/pas/pas_pilot.sh
# (sha256 8ff8f45c947ce1db26b3d3bc3d3017869fe10f5fbb8d3bdcebf9785416a011e4), never edited by hand. Differences, all refusals: ALGO=td3 only; OUT required (no default tree);
# CPUS required and inside this host's lane (host_A 16-27, host_C 8-23), no fallback to 8-19; no repin_819 mode.
# Everything else is the audited launcher, line for line. Usage:
#   QUEUE=queue.txt OUT=<dir> CPUS=20-27 [ALGO=td3] [PAR=4] [STEPS=5000000] [JIT=0.1] setsid ... training/pas/pas_pilot_td3.sh
#   OUT=<dir> training/pas/pas_pilot_td3.sh stop_all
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
ALGO="${ALGO:-td3}"
[ "$MODE" != run ] || [ "$ALGO" = td3 ] || { echo "REFUSE: pas_pilot_td3.sh runs ALGO=td3 only (got ALGO=$ALGO)"; exit 1; }
PAR="${PAR:-1}"
STEPS="${STEPS:-5000000}"
JIT="${JIT:-0.1}"
OUT="${OUT:?set OUT: the TD3 launcher has no default tree (the default pilot tree holds the PPO results)}"
export UAV_ROOT="$HOME/uav_pas"
MSC="${MSC:-$UAV_ROOT/training/common}"
PY="${PY:-$HOME/pas/venv/bin/python}"            # overridable for the stub harness only
SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"

PAS_PORT_BASE="${PAS_PORT_BASE:-}"
if [ "${MODE:-run}" = run ] && [ -z "$PAS_PORT_BASE" ]; then echo "REFUSE: set PAS_PORT_BASE: the port range of this lane, disjoint from every other pas script (trial: TD3 10300, PPO 10400)"; exit 1; fi   # run mode only: stop_all needs none
PRE_BASE=$((${PAS_PORT_BASE:-0} - 10))
verify_server_ports() {   # B1 (launch audit): every services port of servers.json must be listened on by a process of the RECORDED server group, not by another server
  python3 - "$1" <<'PYV'
import json, os, re, subprocess, sys
rec = json.load(open(os.path.join(sys.argv[1], "servers.json")))["servers"]
bad = []
for sv in rec:
    out = subprocess.run(["ss", "-Hltnp", "sport = :%d" % sv["services"]], capture_output=True, text=True).stdout
    pids = [int(x) for x in re.findall(r"pid=(\d+)", out)]
    if not pids:
        bad.append("port %d: nobody visible listens (or not ours)" % sv["services"])
    for pid in pids:
        try:
            g = os.getpgid(pid)
        except ProcessLookupError:
            continue
        if g != sv["pgid"]:
            bad.append("port %d is listened on by pid %d (group %d), not by the recorded server group %d" % (sv["services"], pid, g, sv["pgid"]))
if bad:
    print("PORT OWNERSHIP FAILED: " + "; ".join(bad))
    sys.exit(1)
PYV
}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p "$OUT/logs" "$OUT/side" "$OUT/servers" "$OUT/pids"
# Process-group registry (the auditor 2026-10-10): every pas script records its own pgid here so repin_819 can move
# the WHOLE group (shells, xargs, workers, wrappers) -- walking down from servers and trainers never reaches them.
PGID_DIR="${PGID_DIR:?set PGID_DIR: the task arm writes nothing under ~/uav_pas/runs}"
mkdir -p "$PGID_DIR"
export ALGO PAR STEPS JIT OUT MSC PY SRV PGID_DIR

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
  echo "REFUSE: repin_819 does not exist in the TD3 launcher (it moves processes onto CPUs 8-19, which are vision lane C on host_A)"
  exit 2
fi

[ "$MODE" = run ] || { echo "unknown mode $MODE"; exit 2; }
QUEUE="${QUEUE:?set QUEUE -- lines of '<scenario>|<seed>'}"
[ -s "$QUEUE" ] || { echo "REFUSE: QUEUE=$QUEUE is missing or empty"; exit 1; }
for _sc in $(cut -d'|' -f1 "$QUEUE" | sort -u); do
  case "$_sc" in S5|S7|S8) ;; *) echo "REFUSE: the task arm has S5 S7 S8 only (queue has $_sc)"; exit 1 ;; esac
done
# TD3 lane rule (the auditor Q5, 2026-10-13): CPUS is REQUIRED and every CPU in it must lie inside this host's AirSim lane.
# host_A: 16-27 (0-15 are the vision lanes B and C: never AirSim). host_C: 8-23 (24 vCPUs). Any other host: refused.
cpus_range() { case "$(hostname -s)" in host_A) echo "16 27" ;; host_C) echo "8 23" ;; *) return 1 ;; esac; }
cpus_ok() {   # a list such as 20-27 or 16-19,24: digits, commas and ranges only; each CPU inside the host's lane
  local lo_ok hi_ok tok lo hi r
  r=$(cpus_range) || return 1
  lo_ok=${r% *}; hi_ok=${r#* }
  [ -n "$1" ] || return 1
  case "$1" in *[!0-9,-]*) return 1 ;; esac
  case "$1" in ,*|*,|*,,*) return 1 ;; esac                      # no empty pieces: ",", ",20", "20-27,", "20,,21"
  for tok in $(echo "$1" | tr ',' ' '); do
    case "$tok" in *-*) lo=${tok%-*}; hi=${tok#*-} ;; *) lo=$tok; hi=$tok ;; esac
    case "$lo$hi" in ""|*[!0-9]*) return 1 ;; esac
    [ "$lo" -le "$hi" ] && [ "$lo" -ge "$lo_ok" ] && [ "$hi" -le "$hi_ok" ] || return 1
  done
  return 0
}
CPUS="${CPUS:-}"
cpus_ok "$CPUS" || { echo "REFUSE: CPUS='$CPUS' is unset or outside this host's AirSim lane ($(cpus_range 2>/dev/null || echo 'unknown host'): host_A 16-27, host_C 8-23; the TD3 launcher has no default)"; exit 1; }
taskset -cp "$CPUS" $$ >/dev/null || { echo "REFUSE: could not self-pin to CPUS=$CPUS"; exit 1; }   # self-pin: every wrapper (timeout, bash) this script spawns starts
                                     # inside CPUS (2026-10-10: a `timeout` outside taskset kept 0-27)
MY_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$MY_PGID" = "$$" ] || { echo "REFUSE: launch under setsid (pgid $MY_PGID != pid $$): a repin finds a script only through its own group"; exit 1; }
exec 8>"$OUT/.launcher.lock"
flock -n 8 || { echo "REFUSE: another launcher holds $OUT"; exit 1; }
echo "$CPUS" > "$OUT/cpus"
echo "$MY_PGID" > "$OUT/launcher.pgid"
echo "pas_pilot_task_td3.sh OUT=$OUT" > "$PGID_DIR/launcher.$MY_PGID"
LAUNCHER_SHA=$(sha256sum "$0" | cut -c1-64)
export LAUNCHER_SHA
export -f cpus_range cpus_ok

reward_mode_for() {   # the task arm trains every scenario on the task reward (constants fixed in the hub)
  echo task
}
n_train_envs() { [ "$ALGO" = ppo ] && echo 4 || echo 1; }
cur_cpus() { local c; c=$(cat "$OUT/cpus" 2>/dev/null); if cpus_ok "$c"; then echo "$c"; else return 1; fi; }   # NO fallback
export -f reward_mode_for n_train_envs cur_cpus verify_server_ports

# --- pre-flight ---------------------------------------------------------------------------------
PRE_DIR=""
trap '[ -n "$PRE_DIR" ] && "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1' EXIT
trap 'exit 143' TERM INT HUP
for sc in $(cut -d'|' -f1 "$QUEUE" | sort -u); do
  PRE_DIR="$OUT/servers/preflight_$sc"
  "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1      # a crashed earlier invocation's servers first
  rm -rf "$PRE_DIR"
  "$PY" "$SRV" start --dir "$PRE_DIR" --n 1 --base "$PRE_BASE" --cpus "$(cur_cpus)" >/dev/null || { echo "REFUSE: preflight server $sc"; exit 1; }
  verify_server_ports "$PRE_DIR" || { "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1; echo "REFUSE: preflight server ports are not owned by the recorded servers"; exit 1; }
  # shellcheck disable=SC1091
  res=$( (source "$PRE_DIR/pas_env.sh"; taskset -c "$(cur_cpus)" "$PY" - "$MSC" "$sc" "$ALGO" 2>&1 <<'EOF'
import sys
msc, sc, algo = sys.argv[1:4]
sys.path.insert(0, msc)
import numpy as np
import ablation_train as a
e = a.build_env("pas", sc, algo, "task", False, 1, 0, spawn_jitter=0.1)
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
if hr.reward_mode != "task" or (p["K_P"], p["G"], p["C"], p["c_rem"], p["F"]) != (80.0, 200.0, 500.0, 1.0, 800.0):
    bad.append("reward=%s %s" % (hr.reward_mode, p))
if sc == "S8" and not a.task_s8_counter_applied(e.unwrapped, "pas"): bad.append("S8 catch-counter fix not applied")
e.reset(seed=1)
_, _r, _t, _tr, info = e.step(np.zeros(s.shape, np.float32))
if "harm_course_terms" not in info: bad.append("no per-step terms in info")
ALLOWED = {'S5': ['67a6a98673702599'], 'S7': ['6d59fb67954f3597'], 'S8': ['d96120328824ea46']}   # MADE from check_stage11_run.HASH[("pas", sc, "td3")] by make_task_scripts.py, never edited by hand
if sc not in ALLOWED: bad.append("no admitted hash for pas %s td3 (the task arm has S5 S7 S8)" % sc)
elif c["contract_hash"] not in ALLOWED[sc]: bad.append("contract_hash %s is not an admitted hash for pas %s: %s" % (c["contract_hash"], sc, ALLOWED[sc]))
if info.get("harm_T") != e.unwrapped._max_episode_steps: bad.append("harm_T=%s, env horizon %s" % (info.get("harm_T"), e.unwrapped._max_episode_steps))
e.close()
print(("BAD " + "; ".join(bad)) if bad else ("OK %s %s %s T=%s task K_P=%s G=%s C=%s c_rem=%s F=%s" % (c["contract_hash"], type(e.unwrapped).__name__, s.shape, info.get("harm_T"), p["K_P"], p["G"], p["C"], p["c_rem"], p["F"])))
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
  cpus=$(cur_cpus) || { echo "FAIL $run: $OUT/cpus is unreadable or outside this host's lane (the TD3 launcher has no fallback)"; return 1; }
  base=$((PAS_PORT_BASE + 12 * idx))
  n=$(( $(n_train_envs) + 1 ))
  if ! "$PY" "$SRV" start --dir "$sdir" --n "$n" --base "$base" --cpus "$cpus" > "$OUT/logs/$run.servers.log" 2>&1 || ! verify_server_ports "$sdir" >> "$OUT/logs/$run.servers.log" 2>&1; then
    echo "FAIL $run: servers did not start"; return 1
  fi
  side_record "$run" "$sdir" > "$OUT/side/$run.json"
  rm=$(reward_mode_for "$sc")
  echo "START $run rm=$rm ports=$base.. cpus=$cpus $(date +%H:%M)"
  # shellcheck disable=SC1091
  ( source "$sdir/pas_env.sh"
    echo "$BASHPID" > "$OUT/pids/$run.pid"
    exec taskset -c "$cpus" "$PY" "$MSC/ablation_train.py" --sim pas --scenario "$sc" --algo "$ALGO" \
      --seed "$seed" --timesteps "$STEPS" --reward_mode "$rm" --device cpu --spawn_jitter "$JIT" \
      --out "$d" ) > "$OUT/logs/$run.log" 2>&1 < /dev/null
  rc=$?
  rm -f "$OUT/pids/$run.pid"
  [ -d "$d" ] && cp "$OUT/side/$run.json" "$d/pas_side_record.json"
  if [ $rc -eq 0 ] && [ -f "$d/final_model.zip" ]; then echo "DONE $run $(date +%H:%M)"; else echo "FAIL $run rc=$rc $(date +%H:%M)"; fi
}
export -f one

echo "PAS TASK $ALGO (reward task, constants fixed): $(wc -l < "$QUEUE") runs, $STEPS steps, jitter $JIT, PAR=$PAR, CPUS=$CPUS, launcher ${LAUNCHER_SHA:0:12}, $(date)"
awk '{printf "%s|%d\n", $0, NR-1}' "$QUEUE" | xargs -I{} -P "$PAR" bash -c 'one "$@"' _ {}
echo "PAS TASK $ALGO COMPLETE $(date)"
