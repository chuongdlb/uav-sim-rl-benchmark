#!/bin/bash
# TASK-ARM COPY of the pas TD3 GPU-update COURSE launcher (pas_pilot_td3_course_gpu.sh, sha256 cc19486b...), MADE by training/pas/make_task_scripts.py -- never edited by hand.
# Delta: queue scenarios S5/S7/S8 (GPU-update arm cudaupd: S7 follows its own course-arm cell, S5 and S8 follow the seeds 2-5 cells pas_td3gpu_h_a2; the PI 2026-11-07 pas GPU go restarted S5 and S8 seed 1 on it); reward mode task (the constants are fixed in the hub,
# no magnitude on the trainer line); the pre-flight builds the TASK env and REFUSES unless the printed contract hash is the one admitted; PGID_DIR and MEMGATE_LOCK are required inputs inside the trial tree;
# the server start is followed by a port-ownership check. Everything else (DEVICE/GPU/PORT_BASE required, GPU pre-flight, memory gate, side record) is the audited launcher, line for line.
# pas_pilot_td3_course_gpu.sh -- MADE by analysis/inputs/pas/probes/make_pilot_td3_gpu.py from the audited training/pas/pas_pilot_td3.sh
# (sha256 b0cfda6e13ec3b44bd20ab58d162bf9ed81f35a3018ae8c179836bbf64ad962b), never edited by hand. The parent's own header follows and describes the CPU launcher; where it says
# --device cpu, CUDA_VISIBLE_DEVICES empty, base 9100, CPUS 16-27 or 8-19, the deltas here win. Deltas (G2, G4, G5, G8 refuse; G3, G6, G7, G9 change what runs or is recorded):
#   G2  DEVICE (cpu|cuda), GPU (0|1 for cuda, empty for cpu) and PORT_BASE (10900 or 11100 in the task arm) are REQUIRED in run mode, no defaults;
#       SB3's "auto" is unreachable. stop_all needs none of them.
#   G3  OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false are exported (an host_A scheduler fault: a torch import without them can narrow itself to
#       one busy CPU and starve). CUDA_VISIBLE_DEVICES stays empty for the Blocks servers and the per-scenario pre-flight; the GPU
#       pre-flight, the side record and the trainer alone get CUDA_VISIBLE_DEVICES=$GPU (one card, index 0 in the process).
#   G4  host_A lane 0-27; a CPU list reaching CPUs 0-7 (peer session's) is refused unless PEER_WINDOW=1; host_C has no GPU: DEVICE=cpu only.
#   G5  server ports from PORT_BASE (queue line i: PORT_BASE+12*i; pre-flight server PORT_BASE+90); at most 7 queue lines.
#   G6  the trainer gets --device "$DEVICE".
#   G7  the side record gains device, gpu_name, torch_cuda, nvidia_driver, launcher_name; a failed side record fails the run.
#   G8  with DEVICE=cuda a GPU pre-flight (torch sees exactly one card, and its NAME is the one the index must have on host_A: GPU 0
#       an RTX 5070 Ti, GPU 1 an RTX 5060 Ti; any other name REFUSES and is printed) runs once before the scenario pre-flights.
#   G9  the banner and the process-group registry name DEVICE, GPU, PORT_BASE and this script.
#   G10 a per-run memory gate (the auditor), ONE lock per HOST ($MEMGATE_LOCK, default $HOME/uav_pas/runs/.memgate.lock; lanes A/B/C have separate
#       OUTs and must queue behind each other): before each queued run's servers start, the worker waits until MemAvailable >= 30 GiB and
#       swap used < 4 GiB (fixed constants), polling every 60 s, logging each wait to $OUT/logs/<run>.memwait.log; after 2 h it says
#       WAITING2H once and keeps waiting (it never starts below the floor and never gives up). The worker holds the host lock through the
#       check, the server start, the side record AND the trainer start; the trainer runs in the background (it closes fd 7 first, so it never
#       inherits the lock) and the worker waits until it is visibly up: DEVICE=cuda, its pid in `nvidia-smi --query-compute-apps=pid`
#       (polled every 2 s, cap 600 s, then NOCUDA is printed and logged and the queue goes on); DEVICE=cpu, 90 s or until it dies. Then a
#       60 s settle (MEMWAIT_SETTLE) and the release; the exit code comes from `wait`. MEMINFO, MEMWAIT_POLL, MEMWAIT_SETTLE, MEMWAIT_2H_SECS,
#       MEMGATE_LOCK, NVSMI, MEMGATE_READY_POLL, MEMGATE_READY_CAP and MEMGATE_CPU_WAIT are overridable for the stub harness only.
#   G11 CUDA_DEVICE_ORDER=PCI_BUS_ID wherever CUDA_VISIBLE_DEVICES=$CVD is set (GPU pre-flight, side record, trainer): the index is the
#       nvidia-smi / PCI-bus index, not CUDA's fastest-first default. The side record's torch python runs under taskset -c "$(cur_cpus)".
#   G12 LOCKWAIT (N8): once a worker has the host lock, a wait of at least 1 s for it is printed as `LOCKWAIT <run> waited <n> s for <MEMGATE_LOCK>`
#       (n in whole seconds) and appended with a timestamp to $OUT/logs/<run>.memwait.log; a worker that got the lock at once says nothing.
# COURSE ARM (TD3), on top of the deltas above, MADE by the same file: queue scenarios S4/S6/S7 only; reward mode course (K_P 80, F 800,
# fixed, on the trainer line); the pre-flight builds the COURSE env through the hub with algo td3 and checks the five magnitudes, one step
# with harm_course_terms and harm_T, and REFUSES unless the printed contract hash is the one admitted for that scenario (ALLOWED, a literal
# MADE from check_stage11_run.HASH[("pas", sc, "ppo")]: PPO and TD3 build the same plant modules).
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
# (task arm: the five constants are fixed in the hub; there is no magnitude here)
PAR="${PAR:-1}"
STEPS="${STEPS:-5000000}"
JIT="${JIT:-0.1}"
OUT="${OUT:?set OUT: the TD3 launcher has no default tree (the default pilot tree holds the PPO results)}"
LAUNCHER_NAME=pas_pilot_task_td3_gpu.sh
DEVICE="${DEVICE:-}"; GPU="${GPU:-}"; PORT_BASE="${PORT_BASE:-}"   # run mode decides all three; stop_all needs none (set -u)
if [ "$MODE" = run ]; then
  case "$DEVICE" in
    cpu)  [ -z "$GPU" ] || { echo "REFUSE: DEVICE=cpu takes no GPU (GPU='$GPU')"; exit 1; } ;;
    cuda) case "$GPU" in 0|1) ;; *) echo "REFUSE: DEVICE=cuda needs GPU=0 or 1, the card index (GPU='$GPU')"; exit 1 ;; esac ;;
    *)    echo "REFUSE: DEVICE must be cpu or cuda, no default, never auto (DEVICE='$DEVICE')"; exit 1 ;;
  esac
  case "$PORT_BASE" in 10900|11100|12[2-9]00|13[01]00) ;; *) echo "REFUSE: PORT_BASE must be 10900 (S7 lane) or 11100 (S5/S8 lane) in the seed-1 trial, 12200 + 100k, k = 0..9 in the seeds 2-5 arm (12200, 12300 ... 13100: one block of 100 per concurrent single-run launcher): ranges that no other pas script uses (PORT_BASE='$PORT_BASE')"; exit 1 ;; esac
fi
CVD=""; [ "$DEVICE" = cuda ] && CVD="$GPU"   # what the trainer, the side record and the GPU pre-flight see as CUDA_VISIBLE_DEVICES
export UAV_ROOT="$HOME/uav_pas"
MSC="${MSC:-$UAV_ROOT/training/common}"
PY="${PY:-$HOME/pas/venv/bin/python}"            # overridable for the stub harness only
SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"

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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false CUDA_VISIBLE_DEVICES=
mkdir -p "$OUT/logs" "$OUT/side" "$OUT/servers" "$OUT/pids"
# Process-group registry (the auditor 2026-10-10): every pas script records its own pgid here so repin_819 can move
# the WHOLE group (shells, xargs, workers, wrappers) -- walking down from servers and trainers never reaches them.
PGID_DIR="${PGID_DIR:?set PGID_DIR: the task arm writes nothing under ~/uav_pas/runs}"
mkdir -p "$PGID_DIR"
export ALGO PAR STEPS JIT OUT MSC PY SRV PGID_DIR DEVICE GPU PORT_BASE CVD LAUNCHER_NAME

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
while IFS='|' read -r _sc _rest || [ -n "$_sc" ]; do   # line by line, so an empty scenario field is refused too
  case "$_sc" in S5|S7|S8) ;; *) echo "REFUSE: the GPU task launcher has S5 S7 S8 only (queue has '$_sc')"; exit 1 ;; esac
done < "$QUEUE"
nq=$(awk 'END { print NR }' "$QUEUE")
[ "$nq" -le 7 ] || { echo "REFUSE: QUEUE has $nq lines; at most 7 (each takes 12 ports from PORT_BASE, the pre-flight server sits at PORT_BASE+90)"; exit 1; }
# TD3 lane rule (the auditor Q5, 2026-10-13): CPUS is REQUIRED and every CPU in it must lie inside this host's AirSim lane.
# GPU arm: host_A 0-27 (a list reaching CPUs 0-7, peer session's, is refused unless PEER_WINDOW=1). host_C: 8-23 (24 vCPUs; no GPU, DEVICE=cpu
# only). Any other host: refused.
cpus_range() { case "$(hostname -s)" in host_A) echo "0 27" ;; host_C) echo "8 23" ;; *) return 1 ;; esac; }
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
cpus_peer() {   # true iff the list reaches CPUs 0-7: the first number of a token is its lowest CPU (10# keeps 07 and 08 decimal)
  local tok lo
  for tok in $(echo "$1" | tr ',' ' '); do
    case "$tok" in *-*) lo=${tok%-*} ;; *) lo=$tok ;; esac
    [ "$((10#${lo:-99}))" -le 7 ] && return 0
  done
  return 1
}
cpus_window_ok() {   # peer session's CPUs 0-7 are usable only inside a deliberate PEER_WINDOW=1
  ! cpus_peer "$1" || [ "${PEER_WINDOW:-}" = 1 ]
}
CPUS="${CPUS:-}"
cpus_ok "$CPUS" || { echo "REFUSE: CPUS='$CPUS' is unset or outside this host's AirSim lane ($(cpus_range 2>/dev/null || echo 'unknown host'): host_A 0-27, host_C 8-23; the TD3 launcher has no default)"; exit 1; }
cpus_window_ok "$CPUS" || { echo "REFUSE: CPUS='$CPUS' touches CPUs 0-7 (peer session's); set PEER_WINDOW=1 in the environment, deliberately, to use them"; exit 1; }
[ "$DEVICE" = cpu ] || [ "$(hostname -s)" != host_C ] || { echo "REFUSE: DEVICE=$DEVICE on host_C: host_C has no GPU, DEVICE=cpu only"; exit 1; }
taskset -cp "$CPUS" $$ >/dev/null || { echo "REFUSE: could not self-pin to CPUS=$CPUS"; exit 1; }   # self-pin: every wrapper (timeout, bash) this script spawns starts
                                     # inside CPUS (2026-10-10: a `timeout` outside taskset kept 0-27)
MY_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$MY_PGID" = "$$" ] || { echo "REFUSE: launch under setsid (pgid $MY_PGID != pid $$): a repin finds a script only through its own group"; exit 1; }
exec 8>"$OUT/.launcher.lock"
flock -n 8 || { echo "REFUSE: another launcher holds $OUT"; exit 1; }
echo "$CPUS" > "$OUT/cpus"
echo "$MY_PGID" > "$OUT/launcher.pgid"
echo "pas_pilot_task_td3_gpu.sh OUT=$OUT DEVICE=$DEVICE GPU=$GPU PORT_BASE=$PORT_BASE" > "$PGID_DIR/launcher.$MY_PGID"
LAUNCHER_SHA=$(sha256sum "$0" | cut -c1-64)
export LAUNCHER_SHA
export -f cpus_range cpus_ok cpus_peer cpus_window_ok

reward_mode_for() {   # the task arm trains every scenario on the task reward (constants fixed in the hub)
  echo task
}
n_train_envs() { [ "$ALGO" = ppo ] && echo 4 || echo 1; }
cur_cpus() { local c; c=$(cat "$OUT/cpus" 2>/dev/null); if cpus_ok "$c" && cpus_window_ok "$c"; then echo "$c"; else return 1; fi; }   # NO fallback
# G10 memory gate. MEM_FLOOR_GIB and SWAP_CAP_GIB are fixed; the other knobs are overridable for the stub harness ONLY (like PY and SRV).
MEM_FLOOR_GIB=30; SWAP_CAP_GIB=4
MEMINFO="${MEMINFO:-/proc/meminfo}"; MEMWAIT_POLL="${MEMWAIT_POLL:-60}"; MEMWAIT_SETTLE="${MEMWAIT_SETTLE:-60}"; MEMWAIT_2H_SECS="${MEMWAIT_2H_SECS:-7200}"
MEMGATE_LOCK="${MEMGATE_LOCK:?set MEMGATE_LOCK: a file inside the trial tree}"   # ONE lock per host: lanes A/B/C have separate OUTs and must queue behind each other
NVSMI="${NVSMI:-nvidia-smi}"; MEMGATE_READY_POLL="${MEMGATE_READY_POLL:-2}"; MEMGATE_READY_CAP="${MEMGATE_READY_CAP:-600}"; MEMGATE_CPU_WAIT="${MEMGATE_CPU_WAIT:-90}"
mkdir -p "$(dirname "$MEMGATE_LOCK")"
export MEM_FLOOR_GIB SWAP_CAP_GIB MEMINFO MEMWAIT_POLL MEMWAIT_SETTLE MEMWAIT_2H_SECS MEMGATE_LOCK NVSMI MEMGATE_READY_POLL MEMGATE_READY_CAP MEMGATE_CPU_WAIT
mem_gate() {   # mem_gate <run>: return only when MemAvailable >= floor AND swap used < cap; polls, logs, never gives up
  local run="$1" t0 waited warned=0 st avail swap ok msg
  case "${MEM_GATE_MODE:-builtin}" in builtin) ;; external) [ -x "${MEM_GATE_CMD:-}" ] || { echo "REFUSE: MEM_GATE_MODE=external needs an executable MEM_GATE_CMD ('${MEM_GATE_CMD:-}')"; exit 1; }; echo "$(date +%FT%T) mem_gate external: $MEM_GATE_CMD $run" >> "$OUT/logs/$run.memwait.log"; "$MEM_GATE_CMD" "$run" "${MEM_GATE_GIB:-7}" "${MEM_GATE_SERVERS:-1}" >> "$OUT/logs/$run.memwait.log" 2>&1 || { echo "REFUSE: the external memory gate refused $run"; exit 1; }; return 0 ;; *) echo "REFUSE: MEM_GATE_MODE must be builtin or external ('${MEM_GATE_MODE}')"; exit 1 ;; esac
  t0=$(date +%s)
  while :; do
    st=$(awk -v fl="$((MEM_FLOOR_GIB * 1048576))" -v cap="$((SWAP_CAP_GIB * 1048576))" '
      /^MemAvailable:/ { a = $2 } /^SwapTotal:/ { t = $2 } /^SwapFree:/ { f = $2 }
      END { u = t - f; printf "%.1f %.1f %d\n", a / 1048576, u / 1048576, (a >= fl && u < cap) ? 1 : 0 }' "$MEMINFO" 2>/dev/null) || st=""
    read -r avail swap ok <<< "$st"
    [ "${ok:-0}" = 1 ] && return 0
    waited=$(( $(date +%s) - t0 ))
    msg="WAIT $run MemAvailable ${avail:-unreadable} GiB swap ${swap:-unreadable} GiB waited $((waited / 60)) min"
    echo "$msg"; echo "$(date +%FT%T) $msg" >> "$OUT/logs/$run.memwait.log"
    if [ "$warned" = 0 ] && [ "$waited" -ge "$MEMWAIT_2H_SECS" ]; then
      warned=1; msg="WAITING2H $run MemAvailable ${avail:-unreadable} GiB swap ${swap:-unreadable} GiB waited $((waited / 60)) min (still waiting)"
      echo "$msg"; echo "$(date +%FT%T) $msg" >> "$OUT/logs/$run.memwait.log"
    fi
    sleep "$MEMWAIT_POLL"
  done
}
ready_wait() {   # ready_wait <run> <trainer pid>: the trainer is visibly up (cuda: its pid is a compute app of nvidia-smi; cpu: a fixed wait), then the settle
  local run="$1" tpid="$2" t0 msg
  t0=$(date +%s)
  while kill -0 "$tpid" 2>/dev/null; do   # a dead trainer ends the wait
    if [ "$DEVICE" = cuda ]; then
      "$NVSMI" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r' | grep -qx "$tpid" && break
      if [ $(( $(date +%s) - t0 )) -ge "$MEMGATE_READY_CAP" ]; then   # never wedge the queue on a card that does not list the trainer
        msg="NOCUDA $run trainer pid $tpid not in nvidia-smi compute-apps after $MEMGATE_READY_CAP s"
        echo "$msg"; echo "$(date +%FT%T) $msg" >> "$OUT/logs/$run.memwait.log"
        break
      fi
    else
      [ $(( $(date +%s) - t0 )) -ge "$MEMGATE_CPU_WAIT" ] && break
    fi
    sleep "$MEMGATE_READY_POLL"
  done
  sleep "$MEMWAIT_SETTLE"   # the next worker's memory check then sees this trainer
}
export -f reward_mode_for n_train_envs cur_cpus mem_gate ready_wait verify_server_ports
# G12 LOCKWAIT. now_ms: milliseconds since the epoch (GNU date; else perl; else whole seconds, which only ever makes a wait look longer by < 1 s).
now_ms() {
  local t; t=$(date +%s%3N 2>/dev/null)
  case "$t" in ''|*[!0-9]*) t=$(perl -MTime::HiRes=time -e 'printf "%d", time() * 1000' 2>/dev/null) ;; esac
  case "$t" in ''|*[!0-9]*) t=$(( $(date +%s) * 1000 )) ;; esac
  echo "$t"
}
lockwait_note() {   # lockwait_note <run> <now_ms taken before the lock request>: called once the lock is ours; a wait of at least 1 s is printed and logged
  local run="$1" ms msg
  ms=$(( $(now_ms) - $2 ))
  [ "$ms" -ge 1000 ] || return 0
  msg="LOCKWAIT $run waited $((ms / 1000)) s for $MEMGATE_LOCK"
  echo "$msg"; echo "$(date +%FT%T) $msg" >> "$OUT/logs/$run.memwait.log"
}
export -f now_ms lockwait_note

# --- pre-flight ---------------------------------------------------------------------------------
PRE_DIR=""
trap '[ -n "$PRE_DIR" ] && "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1' EXIT
trap 'exit 143' TERM INT HUP
if [ "$DEVICE" = cuda ]; then   # once, before the scenario pre-flights: torch under the trainer's environment sees exactly one card
  gres=$(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$CVD" taskset -c "$(cur_cpus)" "$PY" - 2>&1 <<'EOFG' | tail -1
import torch
n = torch.cuda.device_count()
ok = torch.cuda.is_available() and n == 1
print(("OK " + torch.cuda.get_device_name(0)) if ok else "BAD cuda_available=%s device_count=%s" % (torch.cuda.is_available(), n))
EOFG
)
  case "$gres" in
    OK\ *) case "$GPU:$gres" in   # the card NAME for the index (host_A: 0 = RTX 5070 Ti, pci 01:00.0; 1 = RTX 5060 Ti, pci 06:00.0)
               0:*"RTX 5070 Ti"*|1:*"RTX 5060 Ti"*) echo "preflight gpu $GPU: $gres" ;;
               *) echo "REFUSE: preflight gpu $GPU: the card is '${gres#OK }', expected an RTX 5070 Ti at index 0 or an RTX 5060 Ti at index 1"; exit 1 ;;
             esac ;;
    *)     echo "REFUSE: preflight gpu $GPU: $gres"; exit 1 ;;
  esac
fi
for sc in $(cut -d'|' -f1 "$QUEUE" | sort -u); do
  PRE_DIR="$OUT/servers/preflight_$sc"
  "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1      # a crashed earlier invocation's servers first
  rm -rf "$PRE_DIR"
  "$PY" "$SRV" start --dir "$PRE_DIR" --n 1 --base $((PORT_BASE + 90)) --cpus "$(cur_cpus)" >/dev/null || { echo "REFUSE: preflight server $sc"; exit 1; }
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
e.reset(seed=1)
_, _r, _t, _tr, info = e.step(np.zeros(s.shape, np.float32))
if "harm_course_terms" not in info: bad.append("no per-step terms in info")
ALLOWED = {'S5': ['67a6a98673702599'], 'S7': ['6d59fb67954f3597'], 'S8': ['d96120328824ea46']}   # MADE from check_stage11_run.HASH[("pas", sc, "td3")] by make_task_scripts.py, never edited by hand
if sc not in ALLOWED: bad.append("no admitted hash for pas %s td3 (the GPU task launcher has S5 S7 S8)" % sc)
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
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$CVD" taskset -c "$(cur_cpus)" "$PY" - "$1" "$2" "$MSC" <<'EOF'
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
import shutil, subprocess, torch
def driver():   # nvidia-smi ignores CUDA_VISIBLE_DEVICES; its first line is the driver of the first card (same driver on every card)
    if shutil.which("nvidia-smi") is None: return None
    r = subprocess.run("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1", shell=True, capture_output=True, text=True)
    return r.stdout.strip() or None
dev = os.environ["DEVICE"]
rec["device"] = dev
rec["gpu_name"] = torch.cuda.get_device_name(0) if dev == "cuda" else None
rec["torch_cuda"] = torch.version.cuda
rec["nvidia_driver"] = driver()
rec["launcher_name"] = os.environ["LAUNCHER_NAME"]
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
  lt0=$(now_ms)
  exec 7>"$MEMGATE_LOCK"; flock 7   # one worker per HOST at a time, through the check, the server start, the side record and the trainer start
  lockwait_note "$run" "$lt0"   # G12: a wait of at least 1 s for the host lock is printed and logged
  mem_gate "$run"
  cpus=$(cur_cpus) || { echo "FAIL $run: $OUT/cpus is unreadable or outside this host's lane (the TD3 launcher has no fallback)"; return 1; }
  base=$((PORT_BASE + 12 * idx))
  n=$(( $(n_train_envs) + 1 ))
  if ! "$PY" "$SRV" start --dir "$sdir" --n "$n" --base "$base" --cpus "$cpus" > "$OUT/logs/$run.servers.log" 2>&1 || ! verify_server_ports "$sdir" >> "$OUT/logs/$run.servers.log" 2>&1; then
    echo "FAIL $run: servers did not start"; return 1
  fi
  side_record "$run" "$sdir" > "$OUT/side/$run.json" || { echo "FAIL $run: side record failed (rc=$?)"; return 1; }
  rm=$(reward_mode_for "$sc")
  echo "START $run rm=$rm ports=$base.. cpus=$cpus $(date +%H:%M)"
  # shellcheck disable=SC1091
  ( source "$sdir/pas_env.sh"
    exec 7>&-   # the trainer never inherits the host lock descriptor (a stray holder would keep the lock past the worker)
    echo "$BASHPID" > "$OUT/pids/$run.pid"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$CVD"   # the trainer alone sees its card (index 0 in the process); the servers keep it empty
    exec taskset -c "$cpus" "$PY" "$MSC/ablation_train.py" --sim pas --scenario "$sc" --algo "$ALGO" \
      --seed "$seed" --timesteps "$STEPS" --reward_mode "$rm" --device "$DEVICE" --spawn_jitter "$JIT" \
      --out "$d" ) > "$OUT/logs/$run.log" 2>&1 < /dev/null &
  tpid=$!
  ready_wait "$run" "$tpid"   # visibly up (or the cap, or its death), then the settle; the host lock is still ours
  flock -u 7; exec 7>&-       # release: the next worker's check sees this trainer
  wait "$tpid"; rc=$?
  rm -f "$OUT/pids/$run.pid"
  [ -d "$d" ] && cp "$OUT/side/$run.json" "$d/pas_side_record.json"
  if [ $rc -eq 0 ] && [ -f "$d/final_model.zip" ]; then echo "DONE $run $(date +%H:%M)"; else echo "FAIL $run rc=$rc $(date +%H:%M)"; fi
}
export -f one

echo "PAS TASK TD3 (reward task, constants fixed) [pas_pilot_task_td3_gpu.sh DEVICE=$DEVICE GPU=${GPU:-none} PORT_BASE=$PORT_BASE]: $(wc -l < "$QUEUE") runs, $STEPS steps, jitter $JIT, PAR=$PAR, CPUS=$CPUS, launcher ${LAUNCHER_SHA:0:12}, $(date)"
awk '{printf "%s|%d\n", $0, NR-1}' "$QUEUE" | xargs -I{} -P "$PAR" bash -c 'one "$@"' _ {}
echo "PAS TASK TD3 COMPLETE $(date)"
