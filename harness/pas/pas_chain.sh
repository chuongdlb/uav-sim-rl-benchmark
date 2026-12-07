#!/bin/bash
# pas_chain.sh -- the pas AUTO-QUEUE ("chain") for what is left of the S4/S6/S8/S7 PPO admission work, run ON host_A.
# audited by the auditor before any use.
# the PI 2026-10-12: "auto queue evetythign left for airsim", then "Chain everything left".
#
#   setsid nohup taskset -c 8-19 bash ~/uav_pas/training/pas/pas_chain.sh run \
#       >> ~/uav_pas/runs/pas_chain_driver.log 2>&1 < /dev/null &                 # fresh start
#   RESUME=1 ACK=<pending step> ACK_DO=after|drop|redo  (same launch form)        # resume after a halt, by a written ruling
#   RESUME=1 ACK=Sx.s1.dtrigger ACK_DO=after DLOG=<the D log>  (same launch form)   # past a D trigger (13): needs the hand-run D's log
#   bash ~/uav_pas/training/pas/pas_chain.sh claim pas_S4_ppo_s2                   # take a seed-2/3 run off host_A's queue (host_C, plan 5a)
#   bash ~/uav_pas/training/pas/pas_chain.sh verdict S4 PASS                       # record the auditor's WRITTEN PASS (claims and adopted ADMITs need it)
#   (claim and verdict work before the first `run` too: they create the state, and the fresh start keeps their lines)
#   bash ~/uav_pas/training/pas/pas_chain.sh unadmit S4                            # withdraw a chain-admission (the auditor's written halt)
#   bash ~/uav_pas/training/pas/pas_chain.sh status                                # last status line + pending step (read-only)
#
# Order (host_A only, cores 8-19, CPU, PPO, PAR=1, one thing at a time):
#   seed 1 of S4, S6, S8, S7, each: train, check, snippet, score, spread (two gates), validator, D trigger; then seed 2 as ONE launch
#   (the chain-admitted scenarios queued S4 S6 S8 S7, minus host_C claims) with its scorer, then snippets, scoring, checks and
#   validator; then seed 3 the same.
# ADOPTION (the auditor ruling A, one path for every scenario): a seed-1 tree (pas_sx, _eval, _eval_v5rule, _spread) that EXISTS when a
#   fresh start begins is recorded `TREE <tree> adopted` and is never launched, trained, scored or spread over: its steps watch the hand
#   launch or re-gate the files; a tree that fails a gate halts. Its ADMIT also needs `VERDICT Sx PASS` (the verdict subcommand).
# ADMIT is computed from files (rulings A and C): the D-trigger step (and an `after` past a D trigger) re-runs the gate of both seed-1
# score payloads, the validator's OK line, the spread payload gate and every spread gate before it writes ADMIT. A step that EVER
# halted 11, 12 or 14 can only be dropped.
# It never deploys a file, never runs pas_amendment_d.sh, never connects to host_C, never writes under resultsV3, never kills by
# name or pattern (only a group it recorded, then `pas_pilot.sh stop_all`). Every transition writes one stamped status line;
# every halt writes one and exits; a halt is never retried. Exit codes: 0 complete, 2 refused to start, 10 gate, 11 spread FAIL
# (STOP to the PI), 12 spread INCOMPLETE, 13 amendment D triggered, 14 helper not evaluable, 15 wall limit, 16 pre-flight,
# 17 STOP file, 18 a launched process failed.
# The whole body is functions and `main` is called on the LAST line, so bash has parsed every line before it runs one.
set -u

SCENS="S4 S6 S8 S7"
CPUS="8-19"
SCRUB="PY MSC SRV OUT6 OUT5 PGID_DIR PYTHONPATH PYTHONHOME PYTHONSTARTUP"   # read by pas_pilot.sh / pas_score.sh / python: never inherited

hash_of()     { case "$1" in S4) echo be383a5f1fa8ca26 ;; S6) echo a6baa81576c05cd0 ;; S8) echo d96120328824ea46 ;; S7) echo 6d59fb67954f3597 ;; *) return 1 ;; esac; }
headline_of() { case "$1" in S4|S6) echo completion_rate ;; S7) echo completion_rate_nocontact ;; S8) echo catch_success_rate ;; *) return 1 ;; esac; }
reach_gated() { case "$1" in S4|S6|S7) return 0 ;; *) return 1 ;; esac; }
rm_of()       { case "$1" in S3|S8) echo absclip ;; *) echo dnorm ;; esac; }
lc()          { echo "s${1#S}"; }
limit_h_of() {   # 1.8 x 5M / the (f) steps/s on host_A at PAR=1, rounded up to 0.1 h (plan section 4 item 1)
  local v
  if [ -n "${LIMITS_OVERRIDE:-}" ]; then
    v=$(printf '%s\n' $LIMITS_OVERRIDE | sed -n "s/^$1=//p")
    [ -n "$v" ] && { echo "$v"; return 0; }
  fi
  case "$1" in S4) echo 3.8 ;; S6) echo 4.1 ;; S8) echo 4.1 ;; S7) echo 5.2 ;; *) return 1 ;; esac
}
limit_s_of() { awk -v h="$(limit_h_of "$1")" 'BEGIN{printf "%d\n", h * 3600 + 0.5}'; }

now()   { date '+%Y-%m-%dT%H:%M:%S%z'; }
epoch() { date +%s; }

pins_builtin() {   # sha256 and path under $H of every file a chain launch or gate uses (read on host_A 2026-10-12; repo = host_A)
  cat <<'EOF'
8ff8f45c947ce1db26b3d3bc3d3017869fe10f5fbb8d3bdcebf9785416a011e4 uav_pas/training/pas/pas_pilot.sh
2a69b81707705711d237f21af13b0ad4c107c3e1f3982ea85c621ddaeaa77c4b uav_pas/training/pas/pas_score.sh
c4ac1813485a2efe425be1ec21b11ffe429fbb34b2157f35cd252a4387686170 uav_pas/training/pas/pas_rescore_spread.sh
22ffdc19685599e94dbd13e4ba57f18009b0c53e8907edb041fb694e6a00b4c5 uav_pas/training/pas/pas_servers.py
57da71d210e33fe8734419cb7d4a4d50310f86893409f406746ca7f140c24d23 uav_pas/training/common/ablation_train.py
1996e23095d410bd97759dc178c8e85babf02d4644db6012d8675e7820d3f213 uav_pas/training/common/ablation_eval.py
d8ef30d9e2f56288fbe3bbca787373941232e358edb5276b28b661cd179bd7ed uav_pas/training/common/contract_stamp.py
b48cdfe28be9b9b8759f6d37ac100326199dd3d0410b769d9615e8b9935769b7 uav_pas/analysis/inputs/pas/probes/spread_summary.py
8838233d27c0964b6f6a124e65c7a636a3e5ac83f51f7cb87ba2e1c5f6ef7ecd uav_pas/analysis/inputs/pas/probes/pas_metric_spread.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 uav_pas/projectairsim_envs/__init__.py
7359bcf33545cf0952f44fee63b4002a4c2dfd835a98f642a671f84d2c89eb99 uav_pas/projectairsim_envs/airframe.py
ba1a4be894022d4972ef34ffb987a69572d5eab93126196f2a095cfc37987f8c uav_pas/projectairsim_envs/base_env.py
b9ae2282280149cbc27f4151e89af62a39cb31fb0796d66337e7e696e56a8f96 uav_pas/projectairsim_envs/client_shim.py
1023d3bba94e62264eff68dec0475581739e14d77d96a691619c3213b5d8ef1c uav_pas/projectairsim_envs/dynamic_pursuit.py
e0937159ed4dbbbdc39c97c165128c981704bc17d693326e1ac3809fd493488e uav_pas/projectairsim_envs/figure8.py
ae709961d9bd382c5864c746d1cf4398bd944b2a9a7a8c4887ebf1421fb1b627 uav_pas/projectairsim_envs/gate_racing.py
b84e9509a37e555c4aab8b94d2a7b9d38db8e214c692a379ccf073323be3018d uav_pas/projectairsim_envs/maze_navigation.py
4786fcc6fea12270ed59c238b6d94c3d086e127e5d4ed388b58ba9320d14317f uav_pas/projectairsim_envs/obstacle_gate_racing.py
26c89f817cb109c636b46c104ff392da0281cf1f5c24aa52675d26fe46449679 uav_pas/projectairsim_envs/obstacle_nav.py
67c05c67eaab8d3ec7c997e72076c4336b5f3e135dd58c984eb80af21eb295cd uav_pas/projectairsim_envs/random_waypoint.py
5d213390dce51ce42602095a0b652a0c652fb8078558cbaf1704578fac212fb1 uav_pas/projectairsim_envs/rotations.py
d5175413673b9598b9c6ae14b544921c62f1f24c1906a06f0ada7191fb31d7f4 uav_pas/projectairsim_envs/server_pool.py
659dfb0c0c53e464185dd014396d5b1a51531123cc3859d6fd6cdccc35ab02be uav_pas/projectairsim_envs/static_waypoint.py
6e8e197752ea3c08736c72d6262b3f9317126c7b52092fe971703f5b53ba1707 uav_pas/projectairsim_envs/v6_actuation.py
aa991e65d4948bc7bc5245aa44c4f77dd85d0008a0f7b39fb2851d6118794e13 pas_tripwire_check/pas_tripwire_check.py
73194de3a6af4f6191a012bab54b494f1dd8b8f901960cf4bd0eadce1dce186c pas_validator_s5/check_stage11_run.py
EOF
}

# ------------------------------------------------------------------------------------------------ configuration
configure() {   # production values only; every override needs CHAIN_TEST=1 and a home that is not the real one
  local v
  if [ "${CHAIN_TEST:-0}" = 1 ]; then
    H="${CH_HOME:-}"
    [ -n "$H" ] || { echo "REFUSE: CHAIN_TEST=1 needs CH_HOME (a scratch home)"; return 2; }
    [ "$H" != "$HOME" ] && [ "$H/uav_pas" != "$HOME/uav_pas" ] || { echo "REFUSE: CHAIN_TEST=1 with the real home"; return 2; }
    PINS_FILE="${CH_PINS_FILE:-}"
    VPY="${CH_VPY:-$H/pas/venv/bin/python}"
    PY3="${CH_PY3:-python3}"
    VALPY="${CH_VALPY:-python3}"
    GS_TRIES="${CH_GS_TRIES:-30}"
    POLL="${CH_POLL:-60}"
    IDLE_S="${CH_IDLE_S:-5}"
    PROC_STAT="${CH_PROC_STAT:-/proc/stat}"
    PROC_STAT2="${CH_PROC_STAT2:-$PROC_STAT}"
    LIMITS_OVERRIDE="${CH_LIMITS:-}"
    SLACK_S="${CH_SLACK_S:-1800}"
    PREFLIGHT_WAIT_S="${CH_PREFLIGHT_WAIT_S:-600}"
    START_WAIT_S="${CH_START_WAIT_S:-60}"
    STOP_WAIT_S="${CH_STOP_WAIT_S:-60}"
    SCORE1_LIMIT_S="${CH_SCORE1_LIMIT_S:-9000}"
    SCOREK_WAIT_S="${CH_SCOREK_WAIT_S:-3600}"
    SPREAD_LIMIT_S="${CH_SPREAD_LIMIT_S:-10800}"
    STALL_S="${CH_STALL_S:-1800}"
    PREFLIGHT_TRIES="${CH_PREFLIGHT_TRIES:-6}"
    PREFLIGHT_GAP_S="${CH_PREFLIGHT_GAP_S:-10}"
    SHORT_S="${CH_SHORT_S:-1}"
    HOSTNAME_WANT=""
    TEST_TAG="TEST "
  else
    for v in $(env | sed -n 's/^\(CH_[A-Za-z0-9_]*\)=.*/\1/p'); do
      echo "REFUSE: $v is set; overrides exist for the stub tests only (CHAIN_TEST=1)"; return 2
    done
    for v in $SCRUB; do
      [ -z "$(eval echo "\${$v:-}")" ] || { echo "REFUSE: $v is set in the environment; the launched pas scripts would honour it"; return 2; }
    done
    # the validator is pinned to /usr/bin/python3 (on host_A 2026-10-12 the `python3` of every PATH, -> python3.14, 3.14.4)
    H="$HOME"; PINS_FILE=""; VPY="$H/pas/venv/bin/python"; PY3="python3"; VALPY="/usr/bin/python3"; GS_TRIES=30; POLL=60; IDLE_S=5
    PROC_STAT=/proc/stat; PROC_STAT2=/proc/stat; LIMITS_OVERRIDE=""; SLACK_S=1800; PREFLIGHT_WAIT_S=600; START_WAIT_S=60
    STOP_WAIT_S=60; SCORE1_LIMIT_S=9000; SCOREK_WAIT_S=3600; SPREAD_LIMIT_S=10800; STALL_S=1800; PREFLIGHT_TRIES=6; PREFLIGHT_GAP_S=10; SHORT_S=1
    HOSTNAME_WANT="host_A"; TEST_TAG=""
  fi
  ROOT="$H/uav_pas"; RUNS="$ROOT/runs"; PGID_DIR="$RUNS/.pgids"
  PILOT="$ROOT/training/pas/pas_pilot.sh"; SCORE="$ROOT/training/pas/pas_score.sh"; SPREADSH="$ROOT/training/pas/pas_rescore_spread.sh"
  PROBES="$ROOT/analysis/inputs/pas/probes"; HELPER="$PROBES/pas_metric_spread.py"
  CHECKER="$H/pas_tripwire_check/pas_tripwire_check.py"; VALIDATOR="$H/pas_validator_s5/check_stage11_run.py"
  CH="$RUNS/pas_chain"; STATE="$CH/state"; STATUS="$RUNS/pas_chain_status.txt"; LAST="$RUNS/pas_chain_status.last"
  STOPF="$RUNS/pas_chain.STOP"; LOCKF="$RUNS/.pas_chain.lock"
  IDLE_MAX=25
  return 0
}

# ------------------------------------------------------------------------------------------------ records
st() {   # EVENT STEP DETAIL... -> one line stamped with `date` at write time: appended to STATUS, written whole to LAST
  local line
  line="$(now) ${TEST_TAG}$*"
  printf '%s\n' "$line" >> "$STATUS"
  printf '%s\n' "$line" > "$LAST.tmp.$$" && mv -f "$LAST.tmp.$$" "$LAST"
  printf '%s\n' "$line"
}
refuse_st() {   # STEP MSG -> a refusal to the driver log AND as a REFUSE status line (nothing else is written)
  echo "REFUSE: $2"
  st REFUSE "$1" "$2" > /dev/null
}
st_file() {   # STEP PREFIX FILE [MAX] -> each line of FILE as an INFO status line
  local step=$1
  local pre=$2
  local f=$3
  local max=${4:-40}
  local n=0 l
  [ -f "$f" ] || return 0
  while IFS= read -r l || [ -n "$l" ]; do
    n=$((n + 1)); [ "$n" -le "$max" ] || { st INFO "$step" "$pre (output truncated at $max lines; full text in $f)"; break; }
    st INFO "$step" "$pre $l"
  done < "$f"
}
state() { printf '%s @%s\n' "$*" "$(now)" >> "$STATE"; }
has_state() { awk -v a="$1" -v b="${2:-}" -v c="${3:-}" '$1 == a && (b == "" || $2 == b) && (c == "" || $3 == c) {f = 1} END {exit !f}' "$STATE"; }
step_done()  { awk -v s="$1" '($1 == "OK" || ($1 == "ACK" && $3 == "after")) && $2 == s {f = 1} END {exit !f}' "$STATE"; }
pending_step() { awk '$1 == "BEGIN" || $1 == "HALT" {p = $2} ($1 == "OK" || $1 == "ACK") && $2 == p {p = ""} END {print p}' "$STATE"; }
pending_code() {   # STEP -> the WORST halt code the step has EVER had, over every attempt: 11 > 12 > 14 > 13 > 10 > 18 > 15 > 16 > other
  awk -v s="$1" 'function rk(c) { c = c + 0; return c == 11 ? 9 : c == 12 ? 8 : c == 14 ? 7 : c == 13 ? 6 : c == 10 ? 5 : c == 18 ? 4 : c == 15 ? 3 : c == 16 ? 2 : 1 }
    $1 == "HALT" && $2 == s && (w == "" || rk($3) > rk(w)) {w = $3} END {print (w == "" ? "none" : w)}' "$STATE"
}
last_code() {   # STEP -> the halt code of its LATEST attempt; "none" when that attempt never ended (a signal, a reboot)
  awk -v s="$1" '$1 == "BEGIN" && $2 == s {c = "none"} $1 == "HALT" && $2 == s {c = $3} END {print (c == "" ? "none" : c)}' "$STATE"
}
chain_made() { awk -v p="$1" '$1 == "TREE" && $2 == p && $3 != "adopted" {f = 1} END {exit !f}' "$STATE"; }   # a tree this chain launched into
adopted_tree() { awk -v p="$1" '$1 == "TREE" && $2 == p && $3 == "adopted" {f = 1} END {exit !f}' "$STATE"; }   # it existed at the fresh start
s1_trees() { local o; o="$RUNS/pas_$(lc "$1")"; echo "$o ${o}_eval ${o}_eval_v5rule ${o}_spread"; }   # SC -> its seed-1 trees
adopted_sc() { adopted_tree "$RUNS/pas_$(lc "$1")"; }   # SC's seed-1 run was made by hand (a fresh start refuses its other trees without it)
admitted() { has_state ADMIT "$1" && ! has_state UNADMIT "$1" && ! has_state DROP "$1"; }   # a DROP or UNADMIT always wins (D3)
gate1_note() {   # SC -> "gate 1 clean", or "gate 1 passed by ruling: <steps>" when a written `after` passed a seed-1 gate-1 step of SC (D4)
  local a
  a=$(awk -v s="$1" '$1 == "ACK" && $3 == "after" && $2 ~ ("^" s "\\.s1\\.(train|check|snippet|score|validator)$") {printf "%s%s", (n++ ? "," : ""), $2}' "$STATE")
  if [ -n "$a" ]; then echo "gate 1 passed by ruling: $a"; else echo "gate 1 clean"; fi
}
started() { [ -f "$STATE" ] && awk '$1 == "TREE" {f = 1} END {exit !f}' "$STATE"; }   # a run's fresh start has written its TREE lines
hand_made() {   # SC -> its seed-1 run was made by hand: adopted at the fresh start; before the first run, its run tree exists NOW
  if started; then adopted_sc "$1"; else [ -e "$RUNS/pas_$(lc "$1")" ]; fi
}
prerun_ok() {   # $CH holds only what `claim` / `verdict` write before the first run: a state of CLAIM and VERDICT lines (or none), the lock
  [ -z "$(ls -A "$CH" 2>/dev/null | grep -vxE 'state|claims\.lock')" ] || return 1
  [ ! -e "$STATE" ] || awk '$1 != "CLAIM" && $1 != "VERDICT" {f = 1} END {exit f}' "$STATE"
}
init_state() {   # claim / verdict, also before the first run: the chain dir and its (append-only) state, created if absent
  [ -d "$RUNS" ] || { echo "REFUSE: $RUNS missing"; return 2; }
  mkdir -p "$CH" && touch "$STATE" || { echo "REFUSE: cannot create $STATE"; return 2; }
}
claimed()  { has_state CLAIM "$1"; }

# ------------------------------------------------------------------------------------------------ process helpers
alive_group() { kill -0 -- "-$1" 2>/dev/null; }
group_state() {   # PGID PATTERN -> live (the LEADER runs PATTERN) | gone (no member) | foreign (another leader) | orphan (the leader has
  local r i=1 f=0      # exited, a member of the group lives on); foreign and orphan are never signalled. An unsure or orphan read is
  case "$1" in ''|*[!0-9]*|0|1) echo foreign; return 0 ;; esac   # read again (up to GS_TRIES x SHORT_S); foreign must hold twice in a row
  while :; do
    r=$(group_state_once "$1" "$2")
    case "$r" in
      live|gone) echo "$r"; return 0 ;;
      foreign) f=$((f + 1)); [ "$f" -ge 2 ] && { echo foreign; return 0; } ;;
      *) f=0 ;;
    esac
    if [ "$i" -ge "$GS_TRIES" ]; then   # still not live or gone after GS_TRIES reads: never signalled
      if [ "$r" = orphan ]; then echo orphan; else echo foreign; fi
      return 0
    fi
    i=$((i + 1)); sleep "$SHORT_S"
  done
}
gs_why() {   # GS PGID PATTERN -> why a recorded group is not signalled (the halt reason's text)
  case "$1" in
    orphan) echo "group $2 has a live member but its leader (pid $2) has exited: an orphaned member of a group this chain started or adopted (not a reused pgid); not signalled" ;;
    *) echo "group $2 is alive but its leader is not $3 (pgid reused?); not signalled" ;;
  esac
}
group_state_once() {   # one read -> live | gone | foreign | orphan | unsure. Membership is read ONLY by kill -0 on the group: a leader mid-exec
  local s a            # is still a member, though `ps` shows it with no args for an instant (macOS, measured 2026-10-12)
  alive_group "$1" || { echo gone; return 0; }
  s=$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' ')
  case "$s" in
    Z*|X*|*E*) echo gone; return 0 ;;   # the leader has exited (zombie) or is exiting (macOS E): that group is ending
    '') echo orphan; return 0 ;;        # the leader is not listed but the group has a member: reaped this instant, or an orphan
  esac
  a=$(ps -o args= -p "$1" 2>/dev/null | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
  # no args, or a bracketed name: the leader's argv is unreadable (mid-exec; exiting on macOS reads "(bash)", Linux "[bash]")
  case "$a" in ''|'('*')'|'['*']'|*'<defunct>'*) echo unsure; return 0 ;; esac
  case "$a" in *"$2"*) echo live ;; *) echo foreign ;; esac
}
mtime() { "$PY3" -c 'import os, sys; print(int(os.path.getmtime(sys.argv[1])))' "$1" 2>/dev/null; }
bg_launch() {   # KIND LOG VAR=VAL... CMD... -> BG_PID; its own session (setsid), pinned to CPUS, pgid recorded in state + registry
  local kind=$1
  local log=$2
  local t0
  shift 2
  # shellcheck disable=SC2086
  setsid nohup taskset -c "$CPUS" env $(for v in $SCRUB; do printf -- '-u %s ' "$v"; done) "$@" >> "$log" 2>&1 < /dev/null 7>&- 8>&- &
  BG_PID=$!
  state "PGID $kind $BG_PID $CUR_STEP $log"
  st INFO "$CUR_STEP" "started $kind, pgid $BG_PID (setsid; pas_pilot.sh-style registry $PGID_DIR/$kind.$BG_PID), log $log"
  t0=$(epoch)
  # between the fork and setsid() the child still sits in OUR group: no group check may run before it leads its own
  while [ "$(ps -o pgid= -p "$BG_PID" 2>/dev/null | tr -d ' ')" != "$BG_PID" ]; do
    kill -0 "$BG_PID" 2>/dev/null || return 0
    if [ $(( $(epoch) - t0 )) -ge "$START_WAIT_S" ]; then
      st REPORT "$CUR_STEP" "$kind pid $BG_PID is not its own process-group leader after ${START_WAIT_S}s"
      return 0
    fi
    sleep "$SHORT_S"
  done
  while [ ! -e "$PGID_DIR/$kind.$BG_PID" ]; do
    alive_group "$BG_PID" || return 0     # it ended already; the caller judges it by its log
    if [ $(( $(epoch) - t0 )) -ge "$START_WAIT_S" ]; then
      echo "$kind recorded by pas_chain.sh, step $CUR_STEP" > "$PGID_DIR/$kind.$BG_PID"
      st REPORT "$CUR_STEP" "$kind pgid $BG_PID wrote no registry entry in ${START_WAIT_S}s; the chain wrote $PGID_DIR/$kind.$BG_PID"
      break
    fi
    sleep "$SHORT_S"
  done
  return 0
}
stop_group() {   # PGID PATTERN OUT -- the recorded group, only if its leader still runs PATTERN: TERM, KILL after STOP_WAIT_S; then stop_all on OUT
  local g=$1
  local pat=$2
  local out=$3
  local t0 r rc gs
  gs=$(group_state "$g" "$pat")
  st INFO "$CUR_STEP" "stopping recorded group $g ($gs, leader must run $pat), then pas_pilot.sh stop_all OUT=$out"
  if [ "$gs" = live ]; then
    kill -TERM -- "-$g" 2>/dev/null
    t0=$(epoch)
    while alive_group "$g" && [ $(( $(epoch) - t0 )) -lt "$STOP_WAIT_S" ]; do sleep "$SHORT_S"; done
    if alive_group "$g"; then kill -KILL -- "-$g" 2>/dev/null; sleep "$SHORT_S"; st REPORT "$CUR_STEP" "group $g needed KILL after ${STOP_WAIT_S}s"; fi
  elif [ "$gs" = foreign ] || [ "$gs" = orphan ]; then
    st REPORT "$CUR_STEP" "$(gs_why "$gs" "$g" "$pat"): NOT signalled"
  fi
  wait "$g" 2>/dev/null
  # shellcheck disable=SC2046
  r=$(OUT="$out" taskset -c "$CPUS" env $(for v in $SCRUB; do printf -- '-u %s ' "$v"; done) bash "$PILOT" stop_all 2>&1); rc=$?
  st INFO "$CUR_STEP" "stop_all OUT=$out rc=$rc: $(printf '%s\n' "$r" | tail -1)"
  [ "$rc" -eq 0 ] || st REPORT "$CUR_STEP" "stop_all OUT=$out did not confirm every recorded server stopped (rc=$rc)"
  [ "$gs" = live ] && alive_group "$g" && st REPORT "$CUR_STEP" "group $g still has a live member"
  return 0
}
stop_step_groups() {   # every group this step started, newest first
  local i
  for i in $STEP_GROUPS; do stop_group "$(echo "$i" | cut -d: -f1)" "$(echo "$i" | cut -d: -f2)" "$(echo "$i" | cut -d: -f3-)"; done
  STEP_GROUPS=""
}

# ------------------------------------------------------------------------------------------------ pre-flight (relaxation (b))
pins_list() { if [ -n "$PINS_FILE" ]; then cat "$PINS_FILE"; else pins_builtin; fi; }
pins_check() {
  local sha rel got bad=""
  while read -r sha rel; do
    [ -n "$sha" ] || continue
    got=$(sha256sum "$H/$rel" 2>/dev/null | cut -c1-64)
    [ "$got" = "$sha" ] || bad="$bad $rel"
  done <<EOF
$(pins_list)
EOF
  PINS_BAD="$bad"
  [ -z "$bad" ]
}
pyc_check() {   # every cached .pyc of the plant and harness must carry its source's mtime and size (the auditor's read, 2026-10-12)
  "$PY3" - "$ROOT/projectairsim_envs/__pycache__" "$ROOT/training/common/__pycache__" <<'EOF'
import glob, os, sys
bad = []
for d in sys.argv[1:]:
    for p in sorted(glob.glob(os.path.join(d, "*.cpython-*.pyc"))):
        src = os.path.join(os.path.dirname(d), os.path.basename(p).split(".")[0] + ".py")
        if not os.path.exists(src):
            continue
        with open(p, "rb") as f:
            h = f.read(16)
        st = os.stat(src)
        if len(h) < 16 or int.from_bytes(h[4:8], "little") != 0:
            bad.append(os.path.basename(p) + " (header)")
        elif (int.from_bytes(h[8:12], "little"), int.from_bytes(h[12:16], "little")) != (int(st.st_mtime) & 0xFFFFFFFF, st.st_size & 0xFFFFFFFF):
            bad.append(os.path.basename(p))
print(" ".join(bad))
sys.exit(1 if bad else 0)
EOF
}
listeners_9xxx() {
  local out
  out=$(ss -Htln 2>&1) || { echo "ss-failed"; return 0; }
  printf '%s\n' "$out" | awk '{n = split($4, a, ":"); p = a[n] + 0; if (p >= 9000 && p <= 9999) printf "%d ", p}'
}
live_pas_groups() {   # registry entries whose LEADER (pid == pgid) is alive and runs a pas script; ALLOW_PG (a list) and our own group excepted
  local f g a
  for f in "$PGID_DIR"/*.*; do
    [ -e "$f" ] || continue
    g=${f##*.}
    case "$g" in ''|*[!0-9]*) continue ;; esac
    [ "$g" = "$MYPG" ] && continue
    case " ${ALLOW_PG:-} " in *" $g "*) continue ;; esac
    a=$(ps -o args= -p "$g" 2>/dev/null) || continue
    case "$a" in *pas_pilot.sh*|*pas_score.sh*|*pas_rescore_spread.sh*|*pas_amendment_d.sh*|*pas_chain.sh*|*pas_pilot_course.sh*|*pas_score_course.sh*) printf '%s ' "$g" ;; esac
  done
}
cpu_busy() {   # mean and max busy % of cores 8-19 over IDLE_S seconds
  "$PY3" - "$PROC_STAT" "$PROC_STAT2" "$IDLE_S" <<'EOF'
import sys, time
def read(p):
    d = {}
    for line in open(p):
        f = line.split()
        if f and f[0].startswith("cpu") and f[0] != "cpu":
            v = [int(x) for x in f[1:9]]
            d[int(f[0][3:])] = (sum(v), v[3] + v[4])
    return d
a = read(sys.argv[1]); time.sleep(float(sys.argv[3])); b = read(sys.argv[2])
busy = []
for n in range(8, 20):
    if n not in a or n not in b:
        print("missing cpu%d" % n); sys.exit(2)
    dt = b[n][0] - a[n][0]; di = b[n][1] - a[n][1]
    busy.append(0.0 if dt <= 0 else 100.0 * (dt - di) / dt)
print("%.1f %.1f" % (sum(busy) / len(busy), max(busy)))
EOF
}
static_gate() {   # -> 0, or 16 with REASON: the pinned shas, the pyc headers, no probes __pycache__ (F1: every gate, launch or not, runs
  local l bad=""   # only pinned code; called first by every read-only gate: check, snippet, score/spread re-gates, validator, ADMIT, D log)
  pins_check || bad="$bad; sha mismatch or missing:$PINS_BAD"
  l=$(pyc_check) || bad="$bad; stale pyc: $l"
  [ -e "$PROBES/__pycache__" ] && bad="$bad; $PROBES/__pycache__ exists"
  [ -z "$bad" ] && return 0
  REASON="pinned code check failed before a gate${bad}"
  return 16
}
preflight() {   # TREES... that the launch will create (must be absent) -> 0, or 16 with REASON
  local bad="" dyn t l g b c mean try
  for t in "$@"; do [ -e "$t" ] && bad="$bad; exists: $t"; done
  pins_check || bad="$bad; sha mismatch or missing:$PINS_BAD"
  l=$(pyc_check) || bad="$bad; stale pyc: $l"
  [ -e "$PROBES/__pycache__" ] && bad="$bad; $PROBES/__pycache__ exists"
  # the live-state reads get PREFLIGHT_TRIES looks 10 s apart: servers of a run that has just ended take seconds to go
  try=1
  while :; do
    dyn=""
    l=$(listeners_9xxx); [ -z "$l" ] || dyn="$dyn; listeners on 9000-9999: $l"
    g=$(live_pas_groups); [ -z "$g" ] || dyn="$dyn; live pas groups: $g"
    b=$(pgrep -f '(^|/)Blocks(-Linux-Shipping|\.sh)( |$)' 2>/dev/null | tr '\n' ' '); [ -z "$b" ] || dyn="$dyn; Blocks processes: $b"
    c=$(cpu_busy) || dyn="$dyn; cpu sample failed: $c"
    mean=${c%% *}
    if [ -n "$mean" ] && awk -v m="$mean" -v x="$IDLE_MAX" 'BEGIN{exit !(m + 0 > x + 0)}'; then dyn="$dyn; cores 8-19 busy (mean max %): $c"; fi
    [ -z "$dyn" ] && break
    [ "$try" -ge "$PREFLIGHT_TRIES" ] && break
    st INFO "$CUR_STEP" "pre-flight look $try of $PREFLIGHT_TRIES not clean (${dyn#; }); looking again in ${PREFLIGHT_GAP_S} s"
    try=$((try + 1)); sleep "$PREFLIGHT_GAP_S"
  done
  bad="$bad$dyn"
  st INFO "$CUR_STEP" "pre-flight: cores 8-19 busy mean/max % $c; $(df -Pk "$RUNS" 2>/dev/null | awk 'NR==2{printf "disk free %.1f GB", $4/1048576}')"
  if [ -n "$bad" ]; then REASON="pre-flight failed${bad}"; return 16; fi
  st INFO "$CUR_STEP" "pre-flight OK: $(pins_list | grep -c .) pinned shas, pyc headers current, trees absent, 0 listeners 9000-9999, no live pas group, no Blocks"
  return 0
}

# ------------------------------------------------------------------------------------------------ read-only gates
snippet() {   # RUN_DIR SC -> the auditor's per-seed snippet (S5_SEEDS_2_5_PLAN.md section 9, verbatim) + meta/ckpt read; 0 or 10
  local d=$1
  local sc=$2
  local run f rc m
  static_gate || return 16
  run=$(basename "$d")
  mkdir -p "$CH/snippet"
  f="$CH/snippet/$run.txt"
  ( cd "$d" && taskset -c "$CPUS" nice -n 10 "$VPY" -I - <<'PY'
import numpy as np, zipfile, io, torch
e=np.load("evaluations.npz"); t=e["timesteps"]; R=e["results"]
print("evals", len(t), "spacing", sorted(set(np.diff(t).tolist())), "finite", bool(np.isfinite(R).all()))
for name in ("final_model.zip","best_eval_model/best_model.zip"):
    sd=torch.load(io.BytesIO(zipfile.ZipFile(name).read("policy.pth")), map_location="cpu", weights_only=True)
    print(name, len(sd), sum(v.numel() for v in sd.values() if torch.is_floating_point(v)), all(bool(torch.isfinite(v).all()) for v in sd.values() if torch.is_floating_point(v)))
PY
  ) > "$f" 2> "$f.stderr"
  rc=$?
  st_file "$CUR_STEP" "snippet $run:" "$f"
  st_file "$CUR_STEP" "snippet $run (stderr, not judged):" "$f.stderr" 10
  m=$("$PY3" - "$d" "$sc" "$(hash_of "$sc")" "$f" "$rc" <<'EOF'
import glob, json, os, re, sys
d, sc, want, out, rc = sys.argv[1:6]
bad = []
lines = [l.rstrip("\n") for l in open(out)]
if rc != "0":
    bad.append("snippet exit %s" % rc)
if lines[:1] != ["evals 333 spacing [15000] finite True"]:
    bad.append("evaluations line %r" % (lines[:1],))
for i, name in ((1, "final_model.zip"), (2, "best_eval_model/best_model.zip")):
    if len(lines) <= i or not re.fullmatch(re.escape(name) + r" [0-9]+ [0-9]+ True", lines[i]):
        bad.append("weights line for %s %r" % (name, lines[i] if len(lines) > i else None))
if len(lines) != 3:
    bad.append("%d output lines, want 3" % len(lines))
try:
    m = json.load(open(os.path.join(d, "meta.json")))
    c = m.get("contract") or {}
    if c.get("contract_hash") != want: bad.append("meta contract_hash %r" % c.get("contract_hash"))
    if c.get("protocol") != "v6": bad.append("meta protocol %r" % c.get("protocol"))
    if m.get("scenario") != sc: bad.append("meta scenario %r" % m.get("scenario"))
    if m.get("timesteps") != 5000000: bad.append("meta timesteps %r" % m.get("timesteps"))
except Exception as e:
    bad.append("meta.json unreadable: %s" % e)
n = len(glob.glob(os.path.join(d, "ckpt", "rl_*_steps.zip")))
if n != 20: bad.append("ckpt count %d, want 20" % n)
print("; ".join(bad) if bad else "OK ckpt 20, meta hash %s v6" % want)
sys.exit(1 if bad else 0)
EOF
)
  if [ $? -ne 0 ]; then REASON="snippet $run: $m"; return 10; fi
  st INFO "$CUR_STEP" "snippet $run: $m"
  return 0
}
pay_check() {   # KIND SC RUN_DIR A B -> every payload: no error, n 100, hash, scenario, eval seed, jitter, reward mode, ckpt, ...; 0 or 10
  # score: A B = the final and best eval dirs; spread: A = the spread dir; d: A = the D OUT, B = a CHOSEN step (its 5 repeats, F2);
  # ladder: A = the D OUT, B = the NO QUALIFIER metrics, comma-separated (the 20 ladder payloads, each metric outside [20, 80], F3)
  local m
  m=$("$PY3" - "$1" "$2" "$(hash_of "$2")" "$(rm_of "$2")" "$(headline_of "$2")" "$3" "$4" "$5" <<'EOF'
import glob, hashlib, json, math, os, re, sys
kind, sc, want, rm, head, rd, dfin, dbest = sys.argv[1:9]
run = os.path.basename(rd)
ck = {"final": os.path.realpath(os.path.join(rd, "final_model.zip")),
      "best": os.path.realpath(os.path.join(rd, "best_eval_model", "best_model.zip"))}
rung = lambda n: os.path.realpath(os.path.join(rd, "ckpt", "rl_%s_steps.zip" % n))
bad, info, noq = [], [], []
if kind == "score":
    files = [("final", os.path.join(dfin, run + ".json")), ("best", os.path.join(dbest, run + ".json"))]
    dirs = [dfin, dbest]
elif kind == "spread":
    files = [(rule, os.path.join(dfin, "%s.%s.r%d.json" % (run, rule, r))) for rule in ("final", "best") for r in range(1, 6)]
    extra = sorted(set(glob.glob(os.path.join(dfin, "*.r*.json"))) - set(p for _, p in files))
    if extra: bad.append("unexpected repeat payloads: " + " ".join(os.path.basename(p) for p in extra))
    dirs = [dfin]
elif kind == "d":   # the 5 fresh repeats of CHOSEN step dbest, written by pas_amendment_d.sh as <run>-step<S>.ladder.r<i>.json (+ .log)
    pre = "%s-step%s.ladder." % (run, dbest)
    files = [("d", os.path.join(dfin, pre + "r%d.json" % r)) for r in range(1, 6)]
    ck["d"] = rung(dbest)
    allowed = set(p for _, p in files) | set(os.path.join(dfin, pre + "r%d.log" % r) for r in range(1, 6))
    extra = sorted(set(glob.glob(os.path.join(dfin, glob.escape(pre) + "*"))) - allowed)
    if extra: bad.append("files other than r1-r5 (.json, .log) under %s*: %s" % (pre, " ".join(os.path.basename(p) for p in extra)))
    dirs = []
elif kind == "ladder":   # the ladder of the run: <D OUT>/ladder/<run>.step<N>.json (+ .log), one per periodic checkpoint
    ldir = os.path.join(dfin, "ladder")
    noq = [m for m in dbest.split(",") if m]
    steps = sorted(int(m.group(1)) for m in (re.match(r"rl_([0-9]+)_steps\.zip$", os.path.basename(p)) for p in glob.glob(os.path.join(rd, "ckpt", "rl_*_steps.zip"))) if m)
    if len(steps) != 20: bad.append("%d periodic checkpoints in %s/ckpt, want 20" % (len(steps), rd))
    files = []
    for n in steps:
        files.append(("ladder%d" % n, os.path.join(ldir, "%s.step%d.json" % (run, n))))
        ck["ladder%d" % n] = rung(n)
    allowed = set(p for _, p in files) | set(os.path.join(ldir, "%s.step%d.log" % (run, n)) for n in steps)
    extra = sorted(set(glob.glob(os.path.join(ldir, glob.escape(run) + ".step*"))) - allowed)
    if extra: bad.append("ladder files other than one .json/.log per checkpoint (hollow or extra): " + " ".join(os.path.basename(p) for p in extra))
    dirs = []
else:
    print("BAD unknown kind %s" % kind); sys.exit(1)
for dd in dirs:
    h = sorted(glob.glob(os.path.join(dd, "*.hollow.*")))
    if h: bad.append("hollow payload(s) set aside in %s: %s" % (dd, " ".join(os.path.basename(p) for p in h)))
    f = sorted(glob.glob(os.path.join(dd, "attempts", run + ".v*.failed")))
    if f: bad.append("failed attempts: " + " ".join(os.path.basename(p) for p in f))
for rule, p in files:
    try:
        raw = open(p, "rb").read(); d = json.loads(raw)
    except Exception as e:
        bad.append("%s unreadable or missing (%s)" % (os.path.basename(p), e)); continue
    if not isinstance(d, dict):
        bad.append("%s is not an object" % os.path.basename(p)); continue
    want_kv = {"sim": "pas", "algo": "ppo", "scenario": sc, "n": 100, "episodes": 100, "eval_seed": 900, "spawn_jitter": 0.1, "reward_mode": rm}
    if "error" in d: bad.append("%s carries an error key" % os.path.basename(p))
    for k, v in want_kv.items():
        if d.get(k) != v or isinstance(d.get(k), bool): bad.append("%s %s=%r want %r" % (os.path.basename(p), k, d.get(k), v))
    c = d.get("contract")
    if not isinstance(c, dict) or c.get("contract_hash") != want: bad.append("%s contract hash %r" % (os.path.basename(p), c.get("contract_hash") if isinstance(c, dict) else c))
    if kind in ("d", "ladder") and (not isinstance(c, dict) or c.get("protocol") != "v6"): bad.append("%s contract protocol %r" % (os.path.basename(p), c.get("protocol") if isinstance(c, dict) else c))
    for m in noq:
        v = d.get(m)
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)) or 20.0 <= v <= 80.0:
            bad.append("%s %s=%r is not outside [20, 80] (NO QUALIFIER)" % (os.path.basename(p), m, v))
    if not isinstance(d.get("ckpt"), str) or os.path.realpath(d["ckpt"]) != ck[rule]: bad.append("%s ckpt %r" % (os.path.basename(p), d.get("ckpt")))
    info.append("%s %s sha8 %s %s=%s reach_success_rate=%s mean_ep_len=%s frac_full_horizon=%s" % (
        rule, os.path.basename(p), hashlib.sha256(raw).hexdigest()[:8], head, d.get(head), d.get("reach_success_rate"), d.get("mean_ep_len"), d.get("frac_full_horizon")))
for i in info: print("INFO " + i)
print(("BAD " + "; ".join(bad)) if bad else "OK %d payloads" % len(files))
sys.exit(1 if bad else 0)
EOF
)
  local rc=$?
  printf '%s\n' "$m" | sed -n 's/^INFO //p' | while IFS= read -r l; do st INFO "$CUR_STEP" "payload $l"; done
  if [ $rc -ne 0 ]; then REASON="payloads ($1) $3: $(printf '%s\n' "$m" | tail -1)"; return 10; fi
  st INFO "$CUR_STEP" "payloads ($1) $(basename "$3"): $(printf '%s\n' "$m" | tail -1)"
  return 0
}
run_checker() {   # OUT SC SEED -> the read-only plumbing checker; PASS needs exit 0 AND "(0 stop, 0 report)"; 0 or 10
  local out=$1
  local sc=$2
  local seed=$3
  local f rc tl
  static_gate || return 16
  mkdir -p "$CH/check"
  f="$CH/check/pas_${sc}_ppo_s${seed}.txt"
  taskset -c "$CPUS" nice -n 10 "$VPY" "$CHECKER" --out "$out" --scenario "$sc" --seed "$seed" --steps 5000000 \
    --expect-hash "$(hash_of "$sc")" > "$f" 2>&1
  rc=$?
  tl=$(tail -1 "$f")
  st INFO "$CUR_STEP" "checker pas_${sc}_ppo_s${seed} exit $rc, output $f sha256 $(sha256sum "$f" | cut -c1-12): $tl"
  grep -E '^(STOP|REPORT) ' "$f" | while IFS= read -r l; do st INFO "$CUR_STEP" "checker: $l"; done
  if [ $rc -ne 0 ] || [ "$tl" != "TRIPWIRE $sc ppo s$seed: PASS (0 stop, 0 report)" ]; then
    REASON="checker pas_${sc}_ppo_s${seed}: exit $rc, $tl"; return 10
  fi
  return 0
}
run_validator() {   # TAG EVAL_FINAL EVAL_BEST RUN_DIR... -> exit 0 AND one OK line per run; 0 or 10
  local tag=$1
  local ef=$2
  local eb=$3
  local f rc d bad=""
  shift 3
  static_gate || return 16
  mkdir -p "$CH/validator"
  f="$CH/validator/$tag.txt"
  st INFO "$CUR_STEP" "validator interpreter $VALPY: $("$VALPY" -V 2>&1 | head -1)"
  taskset -c "$CPUS" nice -n 10 "$VALPY" "$VALIDATOR" "$@" --eval-final "$ef" --eval-best "$eb" > "$f" 2>&1
  rc=$?
  st_file "$CUR_STEP" "validator:" "$f" 20
  for d in "$@"; do grep -qE "^OK +$(basename "$d") " "$f" || bad="$bad $(basename "$d")"; done
  if [ $rc -ne 0 ] || [ -n "$bad" ]; then REASON="validator exit $rc; runs without an OK line:${bad:- none}"; return 10; fi
  return 0
}
helper_spread() {   # SC DIR METRIC TAG -> pas_metric_spread.py spread, output in $CH/spread/SC.TAG.txt; echoes 0 PASS 1 FAIL 3 INCOMPLETE 4 not evaluable
  local f rc
  mkdir -p "$CH/spread"
  f="$CH/spread/$1.$4.txt"
  taskset -c "$CPUS" "$PY3" "$HELPER" spread "$2" --metrics "$3" > "$f" 2>&1
  rc=$?
  helper_code "$rc" "$f"
}
helper_code() {   # RC FILE -> the helper's verdict read from its OUTPUT and its exit. Any "-> FAIL" line is a FAIL (1) whatever the exit
  # (the helper exits 3 when a FAIL meets an INCOMPLETE); a PASS (0) needs exit 0, a "-> PASS" line and no INCOMPLETE/UNREADABLE/
  # Traceback; exit 3 is INCOMPLETE (3); anything else -- a Python crash exits 1 with no FAIL line, a usage error 2 -- is 4
  if grep -q -- '-> FAIL' "$2"; then echo 1
  elif [ "$1" = 0 ] && grep -q -- '-> PASS' "$2" && ! grep -qE 'INCOMPLETE|UNREADABLE|Traceback' "$2"; then echo 0
  elif [ "$1" = 3 ]; then echo 3
  else echo 4; fi
}
summary_gate() {   # SC RUN SPREAD_DIR -> spread_summary.txt read for the HEADLINE; ends "VERDICT PASS|FAIL|INCOMPLETE|ERROR"; exit 0 1 3 4
  "$PY3" - "$1" "$2" "$3/spread_summary.txt" "$(headline_of "$1")" <<'EOF'
import json, sys
sc, run, p, head = sys.argv[1:5]
try:
    s = json.load(open(p))
except Exception as e:
    print("ERROR spread_summary.txt unreadable: %s" % e); print("VERDICT ERROR"); sys.exit(4)
want = {run + ".final", run + ".best"}
if set(s) != want:
    print("INCOMPLETE keys %s, want %s" % (sorted(s), sorted(want))); print("VERDICT INCOMPLETE"); sys.exit(3)
codes = set()
for k in sorted(want):
    g = s[k]
    line = "%s n=%s hollow=%s headline=%s values=%s spread=%s ruling=%s" % (k, g.get("n"), g.get("hollow"), g.get("headline"), g.get("headline_values"), g.get("headline_spread"), g.get("ruling"))
    print(line)
    if g.get("headline") != head:
        print("ERROR %s headline %r, want %r" % (k, g.get("headline"), head)); codes.add(4); continue
    if g.get("n") != 5 or str(g.get("ruling", "")).startswith("INCOMPLETE"):
        codes.add(3)
    elif g.get("ruling") == "FAIL (headline spread > 3.0)":
        codes.add(1)
    elif g.get("ruling") != "PASS (headline spread <= 3.0)":
        codes.add(4)
rc = 1 if 1 in codes else 3 if 3 in codes else 4 if 4 in codes else 0
print("VERDICT " + {0: "PASS", 1: "FAIL", 3: "INCOMPLETE"}.get(rc, "ERROR"))
sys.exit(rc)
EOF
}
summary_code() {   # RC FILE -> 0 1 3 only when the exit AND the last VERDICT line agree; anything else (a Python crash: exit 1, no VERDICT) is 4
  case "$1:$(sed -n 's/^VERDICT //p' "$2" | tail -1)" in 0:PASS) echo 0 ;; 1:FAIL) echo 1 ;; 3:INCOMPLETE) echo 3 ;; *) echo 4 ;; esac
}
spread_gates() {   # SC -> the seed-1 spread tree gated from its FILES: payload gate, H1 spread_summary.txt (headline), H2 helper (headline),
  local sc=$1      # R helper (reach_success_rate; S4 S6 S7) -> 0, or 10 payloads, 11 any FAIL, 12 any INCOMPLETE, 14 not evaluable
  local o sp run g1 g2 g3 f
  static_gate || return 16
  o="$RUNS/pas_$(lc "$sc")"; sp="${o}_spread"; run="pas_${sc}_ppo_s1"
  [ -f "$sp/spread_summary.txt" ] && st INFO "$CUR_STEP" "spread_summary.txt sha256 $(sha256sum "$sp/spread_summary.txt" | cut -c1-12)"
  pay_check spread "$sc" "$o/$run" "$sp" "$sp" || return 10
  mkdir -p "$CH/spread"
  f="$CH/spread/$sc.summary_gate.txt"
  summary_gate "$sc" "$run" "$sp" > "$f" 2>&1
  g1=$(summary_code "$?" "$f")
  st_file "$CUR_STEP" "gate headline (spread_summary.py) $g1:" "$f"
  g2=$(helper_spread "$sc" "$sp" "$(headline_of "$sc")" headline)
  st_file "$CUR_STEP" "gate headline (helper) $g2:" "$CH/spread/$sc.headline.txt"
  if reach_gated "$sc"; then
    g3=$(helper_spread "$sc" "$sp" reach_success_rate reach)
    st_file "$CUR_STEP" "gate reach_success_rate (helper) $g3:" "$CH/spread/$sc.reach.txt"
  else
    g3=0
  fi
  case " $g1 $g2 $g3 " in
    *" 1 "*) REASON="spread FAIL (max - min > 3.0) on a gated metric: STOP to the PI (gates: summary $g1, helper headline $g2, helper reach $g3)"; return 11 ;;
    *" 3 "*) REASON="spread INCOMPLETE (gates: summary $g1, helper headline $g2, helper reach $g3)"; return 12 ;;
  esac
  [ "$g1" = 0 ] && [ "$g2" = 0 ] && [ "$g3" = 0 ] || { REASON="spread gate not evaluable (gates: summary $g1, helper headline $g2, helper reach $g3)"; return 14; }
  return 0
}
# ------------------------------------------------------------------------------------------------ the watch of a running launcher
watch_launcher() {   # OUT PGID T0 "SCS" SEED -> 0 when COMPLETE with a DONE (and a passing snippet) per run, else a halt code
  local o=$1
  local pg=$2
  local t0=$3
  local scs=$4
  local seed=$5
  local log sc run pf el lim llim n newest seen="" paid="" stalled="" l gs rc
  log="$o/launcher.log"
  llim=0; n=0
  for sc in $scs; do llim=$((llim + $(limit_s_of "$sc") + SLACK_S)); n=$((n + 1)); done
  # 1. the launcher's own pre-flight must print each scenario's hash before anything trains
  while :; do
    for sc in $scs; do
      l=$(grep -E "^preflight pas $sc ppo: " "$log" 2>/dev/null | tail -1)
      [ -z "$l" ] && continue
      case "$l" in "preflight pas $sc ppo: OK $(hash_of "$sc") "*) ;;
        *) stop_step_groups; REASON="launcher pre-flight for $sc printed: $l"; return 10 ;; esac
    done
    if grep -qE '^(REFUSE|FAIL)' "$log" 2>/dev/null; then
      stop_step_groups; REASON="launcher: $(grep -E '^(REFUSE|FAIL)' "$log" | head -1)"; return 18
    fi
    l=0; for sc in $scs; do grep -qE "^preflight pas $sc ppo: OK " "$log" 2>/dev/null && l=$((l + 1)); done
    [ "$l" -eq "$n" ] && break
    gs=$(group_state "$pg" pas_pilot.sh)
    case "$gs" in
      gone) REASON="launcher group $pg ended before its pre-flight finished"; stop_step_groups; return 18 ;;
      foreign|orphan) REASON="launcher $(gs_why "$gs" "$pg" pas_pilot.sh)"; stop_step_groups; return 10 ;;
    esac
    if [ $(( $(epoch) - t0 )) -ge "$PREFLIGHT_WAIT_S" ]; then stop_step_groups; REASON="launcher pre-flight not done in ${PREFLIGHT_WAIT_S}s"; return 15; fi
    sleep "$SHORT_S"
  done
  st INFO "$CUR_STEP" "launcher pre-flight printed the expected hash for: $scs"
  # 2. training
  while :; do
    if grep -qE '^(FAIL|REFUSE|SKIP)' "$log"; then
      stop_step_groups; REASON="launcher: $(grep -E '^(FAIL|REFUSE|SKIP)' "$log" | head -1)"; return 18
    fi
    for run in $(sed -n 's/^DONE \(pas_S[0-9]_ppo_s[0-9]*\) .*/\1/p' "$log"); do
      case " $seen " in *" $run "*) continue ;; esac
      seen="$seen $run"
      st INFO "$CUR_STEP" "launcher: DONE $run"
      if [ -n "${SC_LOG:-}" ]; then snippet "$o/$run" "$(echo "$run" | cut -d_ -f2)" || { rc=$?; stop_step_groups; return "$rc"; }; fi
    done
    if [ -n "${SC_LOG:-}" ]; then   # seed phase: the scorer runs beside the launcher
      if grep -qE '^ *(FAIL|GAVE UP|REPORT:|MISSING|server start failed|SIDE RECORD FAILED)|^REFUSE|^TIMEOUT' "$SC_LOG" 2>/dev/null; then
        stop_step_groups; REASON="scorer: $(grep -E '^ *(FAIL|GAVE UP|REPORT:|MISSING|server start failed|SIDE RECORD FAILED)|^REFUSE|^TIMEOUT' "$SC_LOG" | head -1 | sed 's/^ *//')"; return 18
      fi
      gs=$(group_state "$SC_PG" pas_score.sh)
      case "$gs" in
        gone) grep -q '^ALL SCORED' "$SC_LOG" || { stop_step_groups; REASON="scorer group $SC_PG ended while the launcher trains"; return 18; } ;;
        foreign|orphan) stop_step_groups; REASON="scorer $(gs_why "$gs" "$SC_PG" pas_score.sh)"; return 10 ;;
      esac
      for run in $seen; do
        case " $paid " in *" $run "*) continue ;; esac
        grep -q "^  ok $run v6rule" "$SC_LOG" && grep -q "^  ok $run v5rule" "$SC_LOG" || continue
        paid="$paid $run"
        pay_check score "$(echo "$run" | cut -d_ -f2)" "$o/$run" "${o}_eval" "${o}_eval_v5rule" || { stop_step_groups; return 10; }
      done
    fi
    # wall limits apply only to a group that is still there and still ours (an adopted run may have ended hours ago)
    gs=$(group_state "$pg" pas_pilot.sh)
    case "$gs" in
      gone) break ;;
      foreign|orphan) stop_step_groups; REASON="launcher $(gs_why "$gs" "$pg" pas_pilot.sh)"; return 10 ;;
    esac
    for pf in "$o"/pids/*.pid; do
      [ -e "$pf" ] || continue
      run=$(basename "$pf" .pid); sc=$(echo "$run" | cut -d_ -f2)
      lim=$(limit_s_of "$sc" 2>/dev/null) || lim=0
      el=$(( $(epoch) - $(mtime "$pf" || epoch) ))
      if [ "$lim" -gt 0 ] && [ "$el" -gt "$lim" ]; then
        stop_step_groups; REASON="wall limit: $run trained ${el}s > ${lim}s ($(limit_h_of "$sc") h)"; return 15
      fi
      newest=$("$PY3" -c 'import glob, os, sys; print(int(max([os.path.getmtime(p) for p in glob.glob(sys.argv[1] + "/ckpt/*")] + [os.path.getmtime(sys.argv[2])])))' "$o/$run" "$pf" 2>/dev/null)
      if [ -n "$newest" ] && [ $(( $(epoch) - newest )) -gt "$STALL_S" ]; then
        case " $stalled " in *" $run:$newest "*) ;; *) stalled="$stalled $run:$newest"
          st REPORT "$CUR_STEP" "$run: no new periodic checkpoint for $(( $(epoch) - newest ))s (> ${STALL_S}s); not a halt, the wall limit is" ;; esac
      fi
    done
    if [ $(( $(epoch) - t0 )) -gt "$llim" ]; then stop_step_groups; REASON="wall limit: launcher group $pg ran $(( $(epoch) - t0 ))s > ${llim}s"; return 15; fi
    sleep "$POLL"
  done
  wait "$pg" 2>/dev/null
  if grep -qE '^(FAIL|REFUSE|SKIP)' "$log"; then REASON="launcher: $(grep -E '^(FAIL|REFUSE|SKIP)' "$log" | head -1)"; stop_step_groups; return 18; fi
  for run in $(sed -n 's/^DONE \(pas_S[0-9]_ppo_s[0-9]*\) .*/\1/p' "$log"); do
    case " $seen " in *" $run "*) continue ;; esac
    seen="$seen $run"
    st INFO "$CUR_STEP" "launcher: DONE $run"
    if [ -n "${SC_LOG:-}" ]; then snippet "$o/$run" "$(echo "$run" | cut -d_ -f2)" || { rc=$?; stop_step_groups; return "$rc"; }; fi
  done
  grep -q '^PAS PILOT ppo COMPLETE' "$log" || { REASON="launcher group $pg ended without 'PAS PILOT ppo COMPLETE'"; stop_step_groups; return 18; }
  for sc in $scs; do
    case " $seen " in *" pas_${sc}_ppo_s$seed "*) ;; *) REASON="launcher COMPLETE without DONE pas_${sc}_ppo_s$seed"; stop_step_groups; return 18 ;; esac
  done
  st INFO "$CUR_STEP" "launcher COMPLETE; elapsed $(( $(epoch) - t0 ))s since its start"
  return 0
}

# ------------------------------------------------------------------------------------------------ steps
step_train1() {   # SC -> seed 1 training; a run tree ADOPTED at the fresh start (made by hand) is watched, never launched (ruling A)
  local sc=$1
  local o pg t0 rc gs
  o="$RUNS/pas_$(lc "$sc")"
  STEP_GROUPS=""; SC_LOG=""; SC_PG=""
  if adopted_tree "$o"; then
    pg=$(cat "$o/launcher.pgid" 2>/dev/null)
    case "$pg" in ''|*[!0-9]*|0|1) REASON="$sc adoption: $o/launcher.pgid missing, not a number, 0 or 1"; return 10 ;; esac
    grep -qxF "pas_pilot.sh OUT=$o" "$PGID_DIR/launcher.$pg" 2>/dev/null || { REASON="$sc adoption: registry $PGID_DIR/launcher.$pg does not name OUT=$o"; return 10; }
    gs=$(group_state "$pg" pas_pilot.sh)
    case "$gs" in foreign|orphan) REASON="$sc adoption: $(gs_why "$gs" "$pg" pas_pilot.sh)"; return 10 ;; esac
    state "PGID launcher $pg $CUR_STEP adopted"
    STEP_GROUPS="$pg:pas_pilot.sh:$o"
    t0=$(mtime "$o/launcher.pgid")
    [ -n "$t0" ] || { REASON="$sc adoption: cannot read the mtime of $o/launcher.pgid"; return 10; }
    st INFO "$CUR_STEP" "adopting the $sc launch made by hand: pgid $pg, started $(date -d "@$t0" '+%Y-%m-%dT%H:%M:%S%z' 2>/dev/null || date -r "$t0" '+%Y-%m-%dT%H:%M:%S%z'), wall limit $(limit_h_of "$sc") h"
    watch_launcher "$o" "$pg" "$t0" "$sc" 1
    return $?
  fi
  preflight "$o" || return 16
  mkdir -p "$o" "$CH/queues"; state "TREE $o"
  printf '%s|1\n' "$sc" > "$CH/queues/pas_$(lc "$sc").queue"
  t0=$(epoch)
  bg_launch launcher "$o/launcher.log" QUEUE="$CH/queues/pas_$(lc "$sc").queue" OUT="$o" ALGO=ppo PAR=1 CPUS="$CPUS" \
    STEPS=5000000 JIT=0.1 bash "$PILOT"
  pg=$BG_PID; STEP_GROUPS="$pg:pas_pilot.sh:$o"
  watch_launcher "$o" "$pg" "$t0" "$sc" 1
  rc=$?
  return $rc
}
step_check1()   { run_checker "$RUNS/pas_$(lc "$1")" "$1" 1; }
step_snippet1() { snippet "$RUNS/pas_$(lc "$1")/pas_$1_ppo_s1" "$1"; }
SCORE_FAIL_RE='^ *(FAIL|GAVE UP|REPORT:|MISSING|server start failed|SIDE RECORD FAILED)'
step_score1() {   # SC -> both rules scored once by pas_score.sh. A tree ADOPTED at the fresh start (made by hand) or made by this chain
  local sc=$1     # (a TREE line; e.g. a `redo` after the driver got a signal mid-score) is RE-GATED from its files, never scored again
  local o o6 o5 pg t0 log rc g gs
  o="$RUNS/pas_$(lc "$sc")"; o6="${o}_eval"; o5="${o}_eval_v5rule"
  log="$CH/logs/pas_$(lc "$sc")_score.log"
  STEP_GROUPS=""
  if adopted_tree "$o6" || adopted_tree "$o5" || { { [ -e "$o6" ] || [ -e "$o5" ]; } && chain_made "$o6" && chain_made "$o5"; }; then
    static_gate || return 16
    g=$(live_pas_groups); [ -z "$g" ] || { REASON="$sc score trees exist but pas group(s) $g are alive: not gated mid-write"; return 16; }
    if adopted_tree "$o6" || adopted_tree "$o5"; then
      st INFO "$CUR_STEP" "$sc score trees existed when the chain started (made by hand): adopted, gated read-only from the files; nothing launched"
      pay_check score "$sc" "$o/pas_${sc}_ppo_s1" "$o6" "$o5"
      return $?
    fi
    st INFO "$CUR_STEP" "$sc score trees exist and this chain made them (TREE lines): re-gated read-only from the files and $log; nothing launched"
    grep -q '^ALL SCORED' "$log" 2>/dev/null || { REASON="re-gate: $log has no ALL SCORED line (the scorer did not finish)"; return 18; }
    pay_check score "$sc" "$o/pas_${sc}_ppo_s1" "$o6" "$o5" || return 10
    if grep -qE "$SCORE_FAIL_RE" "$log"; then REASON="scorer: $(grep -E "$SCORE_FAIL_RE" "$log" | head -1 | sed 's/^ *//')"; return 18; fi
    return 0
  fi
  preflight "$o6" "$o5" || return 16
  state "TREE $o6"; state "TREE $o5"
  mkdir -p "$CH/logs"
  t0=$(epoch)
  bg_launch scorer "$log" SRC="$o" SCEN="$sc" SEEDS=1 ALGO=ppo CPUS="$CPUS" POLL=60 HOURS=2 bash "$SCORE"
  pg=$BG_PID; STEP_GROUPS="$pg:pas_score.sh:$o6"
  while gs=$(group_state "$pg" pas_score.sh); [ "$gs" != gone ]; do
    case "$gs" in foreign|orphan) REASON="scorer $(gs_why "$gs" "$pg" pas_score.sh)"; stop_step_groups; return 10 ;; esac
    if [ $(( $(epoch) - t0 )) -gt "$SCORE1_LIMIT_S" ]; then stop_step_groups; REASON="wall limit: scorer ran > ${SCORE1_LIMIT_S}s"; return 15; fi
    sleep "$POLL"
  done
  wait "$pg"; rc=$?
  st INFO "$CUR_STEP" "scorer exit $rc: $(tail -1 "$log")"
  if [ $rc -ne 0 ] || ! grep -q '^ALL SCORED' "$log"; then
    REASON="scorer exit $rc, no ALL SCORED: $(grep -E "$SCORE_FAIL_RE|^REFUSE|^TIMEOUT" "$log" | head -1 | sed 's/^ *//')"; return 18
  fi
  # then the payload gate: a hollow payload that was set aside and re-scored halts as a payload (10), as the plan says
  pay_check score "$sc" "$o/pas_${sc}_ppo_s1" "$o6" "$o5" || return 10
  if grep -qE "$SCORE_FAIL_RE" "$log"; then
    REASON="scorer: $(grep -E "$SCORE_FAIL_RE" "$log" | head -1 | sed 's/^ *//')"; return 18
  fi
  return 0
}
step_spread1() {   # SC -> 5 repeats x 2 rules, then spread_gates. A tree ADOPTED at the fresh start (made by hand) or made by this chain
  local sc=$1      # (a TREE line; e.g. a `redo` after the driver got a signal mid-spread) is RE-GATED from its files, never spread again
  local o sp pg t0 log rc run g gs
  o="$RUNS/pas_$(lc "$sc")"; sp="${o}_spread"; run="pas_${sc}_ppo_s1"
  log="$CH/logs/pas_$(lc "$sc")_spread.log"
  STEP_GROUPS=""
  if adopted_tree "$sp" || { [ -e "$sp" ] && chain_made "$sp"; }; then
    static_gate || return 16
    g=$(live_pas_groups); [ -z "$g" ] || { REASON="$sc spread tree exists but pas group(s) $g are alive: not gated mid-write"; return 16; }
    if adopted_tree "$sp"; then
      st INFO "$CUR_STEP" "$sc spread tree existed when the chain started (made by hand): adopted, gated read-only from the files; nothing launched"
    else
      st INFO "$CUR_STEP" "$sc spread tree exists and this chain made it (TREE line): re-gated read-only from the files and $log; nothing launched"
      if grep -qE '^(REFUSE|server start failed)' "$log" 2>/dev/null; then REASON="spread script: $(grep -E '^(REFUSE|server start failed)' "$log" | head -1)"; return 18; fi
    fi
  else
    preflight "$sp" || return 16
    state "TREE $sp"
    mkdir -p "$CH/logs"
    t0=$(epoch)
    bg_launch spread "$log" SRC="$o" RUNS="$run" REPEATS=5 OUT="$sp" CPUS="$CPUS" bash "$SPREADSH"
    pg=$BG_PID; STEP_GROUPS="$pg:pas_rescore_spread.sh:$sp"
    while gs=$(group_state "$pg" pas_rescore_spread.sh); [ "$gs" != gone ]; do
      case "$gs" in foreign|orphan) REASON="spread $(gs_why "$gs" "$pg" pas_rescore_spread.sh)"; stop_step_groups; return 10 ;; esac
      if [ $(( $(epoch) - t0 )) -gt "$SPREAD_LIMIT_S" ]; then stop_step_groups; REASON="wall limit: spread ran > ${SPREAD_LIMIT_S}s"; return 15; fi
      sleep "$POLL"
    done
    wait "$pg"; rc=$?
    st INFO "$CUR_STEP" "spread script exit $rc"
    if [ $rc -ne 0 ] || grep -qE '^(REFUSE|server start failed)' "$log"; then REASON="spread script exit $rc: $(grep -E '^(REFUSE|server start failed)' "$log" | head -1)"; return 18; fi
  fi
  spread_gates "$sc"
}
step_validator1() { local o; o="$RUNS/pas_$(lc "$1")"; run_validator "$1_s1" "${o}_eval" "${o}_eval_v5rule" "$o/pas_$1_ppo_s1"; }
admit_gates() {   # SC -> what ADMIT is recomputed from, read from the FILES whatever the state says of the earlier steps (rulings A, C):
  local sc=$1     # both seed-1 score payloads (payload gate), the validator's exit 0 and OK line (run again), the spread payload gate
  local o         # and every spread gate (H1, H2, R) -> 0, or the failing gate's code (10, 11, 12, 14; 16 pinned code) with REASON
  static_gate || return 16
  o="$RUNS/pas_$(lc "$sc")"
  st INFO "$CUR_STEP" "re-running from the files before any ADMIT of $sc: both score payloads, the validator, every spread gate"
  pay_check score "$sc" "$o/pas_${sc}_ppo_s1" "${o}_eval" "${o}_eval_v5rule" || return 10
  run_validator "${sc}_s1.admit" "${o}_eval" "${o}_eval_v5rule" "$o/pas_${sc}_ppo_s1" || return 10
  spread_gates "$sc"
}
verdict_check() {   # SC -> 0 unless SC's seed-1 run was ADOPTED (made by hand) and the state has no `VERDICT SC PASS` (ruling A); else REASON, 1
  adopted_sc "$1" || return 0
  has_state VERDICT "$1" PASS && return 0
  REASON="$1 seed 1 was made by hand (adopted at the fresh start): its ADMIT also needs the auditor's written PASS, recorded by 'pas_chain.sh verdict $1 PASS'"
  return 1
}
step_dtrigger1() {   # SC -> ADMIT from the files: admit_gates (whatever the state says of the earlier steps), then the helper's `triggers`:
  local sc=$1        # any trigger = halt 13; empty set = ADMIT (relaxation (a)), for an adopted SC only with its VERDICT line (else 10)
  local sp f rc t
  sp="$RUNS/pas_$(lc "$sc")_spread"
  admit_gates "$sc"; rc=$?
  [ "$rc" -eq 0 ] || return "$rc"
  mkdir -p "$CH/spread"
  f="$CH/spread/$sc.triggers.txt"
  taskset -c "$CPUS" "$PY3" "$HELPER" triggers "$sp" "$sc" "pas_${sc}_ppo_s1" > "$f" 2>&1
  rc=$?
  st_file "$CUR_STEP" "triggers exit $rc:" "$f"
  t=$(tail -1 "$f")
  if [ $rc -ne 0 ] || ! printf '%s\n' "$t" | grep -q '^TRIGGERED:'; then REASON="pas_metric_spread.py triggers exit $rc: $t"; return 14; fi
  if [ "$t" != "TRIGGERED:" ]; then REASON="amendment D triggered for $sc ($t): halt for the auditor's written trigger reading; the chain never runs D"; return 13; fi
  verdict_check "$sc" || return 10
  state "ADMIT $sc $(gate1_note "$sc")"
  if adopted_sc "$sc"; then
    st INFO "$CUR_STEP" "$sc seed 1 (made by hand, adopted): $(gate1_note "$sc"), both score payloads, the validator and every spread gate re-run from the files exit 0, D not triggered, VERDICT $sc PASS recorded: chain-admitted"
  else
    st INFO "$CUR_STEP" "$sc seed 1: $(gate1_note "$sc"), both score payloads, the validator and every spread gate re-run from the files exit 0, D not triggered: chain-admitted (relaxation (a)); the auditor audits after the fact"
  fi
  return 0
}
dlog_check() {   # SC DLOG -> 0 when the hand-run amendment-D log, at its ONE fixed path (D2), answers EVERY metric the helper names as
  local sc=$1    # triggered now, has no STOP line, and its files back every answer (D1, F2, F3); else REASON and 1. Answers:
  local f=$2     #   "NO QUALIFIER for <m> on <run>: all 20 ladder rungs outside [20, 80]" -> the 20 ladder payloads of the run under
  local run trig m want dout steps out rc o noq=""   # <D OUT>/ladder, pay_checked, ckpt bound, <m> outside [20, 80] on every one;
  run="pas_${sc}_ppo_s1"; o="$RUNS/pas_$(lc "$sc")"   #   "CHOSEN step <n> for <m> (" (reach-only: "CHOSEN step <n> (first in [20, 80])")
  want="$o""_spread_D.log"; dout="$o""_spread_D"       #   -> its 5 repeats re-ruled by the helper (exactly 5, none hollow, PASS) and pay_checked
  static_gate || return 1
  [ -n "$f" ] || { REASON="ACK_DO=after over a D trigger (13) needs DLOG=$want (the D log of $run; its OUT is $dout)"; return 1; }
  [ "$f" = "$want" ] || { REASON="DLOG must be exactly $want (the D log of $run; its OUT is $dout); got '$f'"; return 1; }
  [ -f "$f" ] && [ -r "$f" ] || { REASON="ACK_DO=after over a D trigger (13) needs DLOG=$want, a readable file; it is not there"; return 1; }
  trig=$(taskset -c "$CPUS" "$PY3" "$HELPER" triggers "$o""_spread" "$sc" "$run" 2>/dev/null | sed -n 's/^TRIGGERED:[[:space:]]*//p' | tail -1)
  [ -n "$trig" ] || { REASON="the helper names no triggered metric for $run now: no D log can answer a trigger that is not there"; return 1; }
  if grep -qE '^[[:space:]]*STOP' "$f"; then REASON="DLOG $f has a STOP line: $(grep -E '^[[:space:]]*STOP' "$f" | head -1)"; return 1; fi
  mkdir -p "$CH/spread"
  for m in $trig; do
    if grep -qE "^NO QUALIFIER for $m on $run: all 20 ladder rungs outside \[20, 80\]" "$f"; then noq="$noq,$m"; continue; fi
    steps=$(sed -n "s/^CHOSEN step \([0-9][0-9]*\) for $m (.*/\1/p" "$f")
    if [ -z "$steps" ] && [ "$trig" = reach_success_rate ]; then steps=$(sed -n 's/^CHOSEN step \([0-9][0-9]*\) (first in \[20, 80\]).*/\1/p' "$f"); fi
    [ -n "$steps" ] || { REASON="DLOG $f has no 'NO QUALIFIER for $m on $run: all 20 ladder rungs outside [20, 80]' or 'CHOSEN step <n> for $m' line (triggered now: $trig)"; return 1; }
    [ "$(printf '%s\n' "$steps" | wc -l | tr -d ' ')" = 1 ] || { REASON="DLOG $f names more than one CHOSEN step for $m: $(echo $steps)"; return 1; }
    out="$CH/spread/$sc.D.$m.step$steps.txt"
    taskset -c "$CPUS" "$PY3" "$HELPER" spread "$dout" --metrics "$m" --prefix "$run-step$steps.ladder" > "$out" 2>&1
    rc=$?
    st_file "$CUR_STEP" "D repeats of $run step $steps for $m, re-ruled from $dout (pas_metric_spread.py spread exit $rc):" "$out"
    if [ "$(helper_code "$rc" "$out")" != 0 ] || [ "$(grep -c ': n=' "$out")" != 1 ] || ! grep -qxF "$run-step$steps.ladder: n=5 hollow=0 -> PASS" "$out"; then
      REASON="the D repeats of $run step $steps do not rule PASS from the files for $m (need exactly 5 in $dout, none hollow, spread <= 3.0; see $out)"; return 1
    fi
    pay_check d "$sc" "$o/$run" "$dout" "$steps" || { REASON="the D repeats of $run step $steps fail the payload gate: $REASON"; return 1; }
  done
  if [ -n "$noq" ]; then
    pay_check ladder "$sc" "$o/$run" "$dout" "${noq#,}" || { REASON="the D ladder of $run does not back NO QUALIFIER for ${noq#,}: $REASON"; return 1; }
  fi
  st INFO "$CUR_STEP" "DLOG $f sha256 $(sha256sum "$f" | cut -c1-12) answers every triggered metric ($trig), has no STOP line; its CHOSEN repeats and NO QUALIFIER ladder are re-gated from $dout"
  return 0
}
seed_tree() { echo "$RUNS/pas_s4s8_seed$1"; }
queued_of() { sed -n "s/^COMPOSED seed$1 host_A=\\([^ ]*\\) .*/\\1/p" "$STATE" | tail -1 | tr ',' ' ' | sed 's/^none$//'; }
step_compose() {   # K -> the seed-K queue: chain-admitted scenarios in S4 S6 S8 S7 order, minus host_C claims (under the claim lock)
  local k=$1
  local q="" tl="" sc run w
  mkdir -p "$CH/queues"
  exec 7>>"$CH/claims.lock"; flock 7
  for sc in $SCENS; do
    run="pas_${sc}_ppo_s$k"
    if ! admitted "$sc"; then st INFO "$CUR_STEP" "$sc not chain-admitted: not queued"; continue; fi
    if claimed "$run"; then tl="$tl,$run"; st INFO "$CUR_STEP" "$run claimed for host_C: not queued on host_A"; continue; fi
    w=$(hand_seedk "$k" | awk -v r="$run" '$1 == r {print $2; exit}')
    if [ -n "$w" ]; then flock -u 7; exec 7>&-; REASON="$w is a seed-$k run made outside the chain and is not claimed: not queued (claim it, or a written ruling)"; return 10; fi
    q="$q,$sc"
  done
  q=${q#,}; tl=${tl#,}
  state "COMPOSED seed$k host_A=${q:-none} host_C=${tl:-none}"
  flock -u 7; exec 7>&-
  if [ -z "$q" ]; then state "EMPTY seed$k"; st INFO "$CUR_STEP" "nothing to train on host_A for seed $k"; return 0; fi
  printf '%s\n' $(echo "$q" | tr ',' ' ') | sed "s/\$/|$k/" > "$CH/queues/seed$k.queue"
  st INFO "$CUR_STEP" "seed $k queue on host_A: $(tr '\n' ' ' < "$CH/queues/seed$k.queue")host_C: ${tl:-none}"
  return 0
}
step_traink() {   # K -> ONE launcher for the seed-K queue and ONE scorer on its tree; watched to COMPLETE
  local k=$1
  local o scs hours sc pg t0 slog
  o=$(seed_tree "$k"); scs=$(queued_of "$k")
  STEP_GROUPS=""; SC_LOG=""; SC_PG=""
  preflight "$o" "${o}_eval" "${o}_eval_v5rule" || return 16
  mkdir -p "$o" "$CH/logs"; state "TREE $o"; state "TREE ${o}_eval"; state "TREE ${o}_eval_v5rule"
  hours=2; for sc in $scs; do hours=$(awk -v a="$hours" -v b="$(limit_h_of "$sc")" 'BEGIN{printf "%d", a + b + 0.999}'); done
  t0=$(epoch)
  bg_launch launcher "$o/launcher.log" QUEUE="$CH/queues/seed$k.queue" OUT="$o" ALGO=ppo PAR=1 CPUS="$CPUS" STEPS=5000000 JIT=0.1 bash "$PILOT"
  pg=$BG_PID; STEP_GROUPS="$pg:pas_pilot.sh:$o"
  slog="$CH/logs/seed${k}_score.log"
  bg_launch scorer "$slog" SRC="$o" SCEN="$scs" SEEDS="$k" ALGO=ppo CPUS="$CPUS" POLL=300 HOURS="$hours" bash "$SCORE"
  SC_PG=$BG_PID; SC_LOG="$slog"; STEP_GROUPS="$SC_PG:pas_score.sh:${o}_eval $STEP_GROUPS"
  watch_launcher "$o" "$pg" "$t0" "$scs" "$k"
}
step_scorek() {   # K -> the scorer finishes (ALL SCORED), then every payload of the phase is gated
  local k=$1
  local o pg slog t0 sc gs
  o=$(seed_tree "$k"); slog="$CH/logs/seed${k}_score.log"
  pg=$(awk -v s="seed$k.train" '$1 == "PGID" && $2 == "scorer" && $4 == s {g = $3} END {print g}' "$STATE")
  STEP_GROUPS="${pg:+$pg:pas_score.sh:${o}_eval}"
  t0=$(epoch)
  while [ -n "$pg" ] && gs=$(group_state "$pg" pas_score.sh) && [ "$gs" != gone ]; do
    case "$gs" in foreign|orphan) REASON="scorer $(gs_why "$gs" "$pg" pas_score.sh)"; STEP_GROUPS=""; return 10 ;; esac
    if [ $(( $(epoch) - t0 )) -gt "$SCOREK_WAIT_S" ]; then stop_step_groups; REASON="wall limit: scorer still running ${SCOREK_WAIT_S}s after the launcher's COMPLETE"; return 15; fi
    sleep "$POLL"
  done
  [ -n "$pg" ] && wait "$pg" 2>/dev/null
  st INFO "$CUR_STEP" "scorer: $(tail -1 "$slog" 2>/dev/null)"
  static_gate || return 16
  for sc in $(queued_of "$k"); do pay_check score "$sc" "$o/pas_${sc}_ppo_s$k" "${o}_eval" "${o}_eval_v5rule" || return 10; done
  if ! grep -q '^ALL SCORED' "$slog" 2>/dev/null || grep -qE '^ *(FAIL|GAVE UP|REPORT:|MISSING|server start failed|SIDE RECORD FAILED)|^REFUSE|^TIMEOUT' "$slog"; then
    REASON="scorer did not end ALL SCORED cleanly: $(grep -E '^ *(FAIL|GAVE UP|REPORT:|MISSING|server start failed|SIDE RECORD FAILED)|^REFUSE|^TIMEOUT' "$slog" | head -1 | sed 's/^ *//')"; return 18
  fi
  return 0
}
step_snippetk() {   # K -> the auditor's per-seed snippet on every queued run, read from the files alone (an `after` past seedK.train cannot skip it)
  local k=$1 sc
  for sc in $(queued_of "$k"); do snippet "$(seed_tree "$k")/pas_${sc}_ppo_s$k" "$sc" || return $?; done
  return 0
}
step_checkk() { local k=$1 sc; for sc in $(queued_of "$k"); do run_checker "$(seed_tree "$k")" "$sc" "$k" || return $?; done; return 0; }
step_validatork() {
  local k=$1
  local o sc dirs=""
  o=$(seed_tree "$k")
  for sc in $(queued_of "$k"); do dirs="$dirs $o/pas_${sc}_ppo_s$k"; done
  # shellcheck disable=SC2086
  run_validator "seed$k" "${o}_eval" "${o}_eval_v5rule" $dirs
}

# ------------------------------------------------------------------------------------------------ the walk
all_steps() {
  local sc p k
  for sc in $SCENS; do for p in train check snippet score spread validator dtrigger; do echo "$sc.s1.$p"; done; done
  for k in 2 3; do for p in compose train snippet score check validator; do echo "seed$k.$p"; done; done
}
skipped() {   # STEP -> 0 if a DROP / SKIPPHASE / EMPTY in the state removes it
  local s=$1
  case "$s" in
    S?.s1.*) has_state DROP "${s%%.*}" ;;
    seed?.compose) has_state SKIPPHASE "${s%%.*}" ;;
    seed?.*) has_state SKIPPHASE "${s%%.*}" || has_state EMPTY "${s%%.*}" ;;
    *) return 1 ;;
  esac
}
run_step() {
  local s=$1
  local unit=${1%%.*}
  local p=${1##*.}
  REASON=""
  case "$s" in
    S?.s1.*) case "$p" in
        train) step_train1 "$unit" ;; check) step_check1 "$unit" ;; snippet) step_snippet1 "$unit" ;; score) step_score1 "$unit" ;;
        spread) step_spread1 "$unit" ;; validator) step_validator1 "$unit" ;; dtrigger) step_dtrigger1 "$unit" ;;
        *) REASON="unknown step"; return 2 ;; esac ;;
    seed?.*) case "$p" in
        compose) step_compose "${unit#seed}" ;; train) step_traink "${unit#seed}" ;; snippet) step_snippetk "${unit#seed}" ;;
        score) step_scorek "${unit#seed}" ;;
        check) step_checkk "${unit#seed}" ;; validator) step_validatork "${unit#seed}" ;;
        *) REASON="unknown step"; return 2 ;; esac ;;
    *) REASON="unknown step"; return 2 ;;
  esac
}
walk() {
  local s rc
  for s in $(all_steps); do
    step_done "$s" && continue
    if skipped "$s"; then
      case " ${SKIP_NOTED:-} " in *" $s "*) ;; *) SKIP_NOTED="${SKIP_NOTED:-} $s"; st INFO "$s" "skipped (a DROP, SKIPPHASE or EMPTY in $STATE)" ;; esac
      continue
    fi
    if [ -e "$STOPF" ]; then state "STOPPED before $s"; st HALT stopfile "STOP file $STOPF present before $s: exit 17 (resume: remove it, RESUME=1)"; return 17; fi
    CUR_STEP=$s
    state "BEGIN $s"
    st START "$s" ""
    run_step "$s"; rc=$?
    if [ "$rc" -eq 0 ]; then state "OK $s"; st END "$s" "rc=0"; continue; fi
    state "HALT $s $rc"
    st END "$s" "rc=$rc"
    st HALT "$s" "exit $rc: $REASON"
    return "$rc"
  done
  st COMPLETE chain "every step done or skipped; state $STATE"
  return 0
}

# ------------------------------------------------------------------------------------------------ entry points
owned_trees() {   # the trees a FRESH start must not find (a seed-1 tree that exists is ADOPTED instead, cmd_run)
  local k
  for k in 2 3; do echo "$(seed_tree "$k")"; echo "$(seed_tree "$k")_eval"; echo "$(seed_tree "$k")_eval_v5rule"; done
  echo "$CH"; echo "$STATUS"; echo "$LAST"
}
hand_seedk() {   # K -> "<run> <dir>" for every seed-K run of S4/S6/S8/S7 at $RUNS/<tree>/<run> outside the chain's own seed-K tree:
  local d          # runs made by hand on host_A (e.g. pas_s6s8s7_seed2/) or a host_C placeholder (pas_tl_s4s8/); never a seed-1 tree
  for d in "$RUNS"/*/pas_S[4678]_ppo_s"$1"; do
    [ -d "$d" ] || continue
    [ "$(dirname "$d")" = "$(seed_tree "$1")" ] && continue
    echo "$(basename "$d") $d"
  done
}
adopted_pgids() {   # the launcher pgid of every seed-1 run tree that exists (made by hand); a fresh start lets these groups be alive
  local sc g
  for sc in $SCENS; do
    [ -e "$RUNS/pas_$(lc "$sc")" ] || continue
    g=$(cat "$RUNS/pas_$(lc "$sc")/launcher.pgid" 2>/dev/null)
    case "$g" in ''|*[!0-9]*) ;; *) printf '%s ' "$g" ;; esac
  done
}
cmd_run() {
  local t g p c lastc sha sc o gates rc adopted pre k
  [ -z "$HOSTNAME_WANT" ] || [ "$(hostname -s)" = "$HOSTNAME_WANT" ] || { echo "REFUSE: this host is $(hostname -s), the chain runs on $HOSTNAME_WANT only"; return 2; }
  MYPG=$(ps -o pgid= -p $$ | tr -d ' ')
  [ "$MYPG" = "$$" ] || { echo "REFUSE: launch under setsid (pgid $MYPG != pid $$)"; return 2; }
  taskset -cp "$CPUS" $$ > /dev/null || { echo "REFUSE: could not pin to $CPUS"; return 2; }
  mkdir -p "$PGID_DIR"
  exec 8>>"$LOCKF"
  flock -n 8 || { echo "REFUSE: another pas_chain.sh holds $LOCKF"; return 2; }
  [ -e "$STOPF" ] && { echo "REFUSE: STOP file $STOPF present"; return 2; }
  if [ "${RESUME:-0}" = 1 ]; then
    [ -f "$STATE" ] || { echo "REFUSE: RESUME=1 without $STATE"; return 2; }
    # every refusal from here on is written to the status file as well as the driver log (F8); none writes the state
    for t in $(owned_trees) $(for sc in $SCENS; do s1_trees "$sc"; done); do   # adopted at the start, or made by the chain: never a stranger
      case "$t" in "$CH"|"$STATUS"|"$LAST") continue ;; esac
      [ -e "$t" ] || continue
      has_state TREE "$t" || { refuse_st chain "$t exists but the state names no such tree (it appeared after the fresh start; plan 12.4: moved aside by hand under a written ruling)"; return 2; }
    done
    ALLOW_PG=""
    g=$(live_pas_groups); [ -z "$g" ] || { refuse_st chain "live pas group(s) $g -- resume only when nothing of the chain runs"; return 2; }
    p=$(pending_step); gates=""
    if [ -n "$p" ]; then
      c=$(pending_code "$p"); lastc=$(last_code "$p")
      [ "${ACK:-}" = "$p" ] || { refuse_st "$p" "pending step $p (worst exit $c, latest attempt $lastc); resume with ACK=$p ACK_DO=after|drop|redo after a written ruling"; return 2; }
      case "${ACK_DO:-}" in after|redo)   # a step that EVER halted 11, 12 or 14 is never passed and never re-run: drop it, or a new plan
        case "$c" in 11|12|14) refuse_st "$p" "ACK_DO=$ACK_DO is not allowed on $p: it halted $c at least once (11 spread FAIL: STOP to the PI; 12 INCOMPLETE; 14 not evaluable); drop it, or a new plan"; return 2 ;; esac ;;
      esac
      case "${ACK_DO:-}" in
        after)   # go on past the step; on a D-trigger step only over a D trigger (13) with the D log, and ADMIT only if the gates pass
          case "$p" in
            S?.s1.dtrigger)
              CUR_STEP=$p   # every refusal here is written to the status file as well as the driver log (item 7)
              [ "$lastc" = 13 ] || { refuse_st "$p" "after on $p needs its latest halt to be a D trigger (13), it is $lastc: use redo"; return 2; }
              verdict_check "${p%%.*}" || { refuse_st "$p" "$REASON"; return 2; }
              dlog_check "${p%%.*}" "${DLOG:-}" || { refuse_st "$p" "$REASON"; return 2; }
              gates=1 ;;
            *) state "ACK $p after code=$c last=$lastc" ;;
          esac ;;
        drop)  case "$p" in S?.s1.*) state "ACK $p drop code=$c last=$lastc"; state "DROP ${p%%.*}" ;;
                            seed?.*) state "ACK $p drop code=$c last=$lastc"; state "SKIPPHASE ${p%%.*}" ;;
                            *) refuse_st "$p" "drop does not apply to $p"; return 2 ;; esac ;;
        redo)  state "ACK $p redo code=$c last=$lastc" ;;   # the step runs again from its start (score/spread trees are re-gated)
        *) refuse_st "$p" "ACK_DO must be after, drop or redo"; return 2 ;;
      esac
    else
      [ -z "${ACK:-}" ] || { refuse_st chain "ACK=$ACK given but no step is pending"; return 2; }
    fi
    sha=$(sha256sum "$0" | cut -c1-64)
    st RESUME chain "pid/pgid $$, pas_chain.sh sha256 $sha, ack ${ACK:-none} ${ACK_DO:-}${DLOG:+ DLOG=$DLOG}"
    if [ -n "$gates" ]; then   # ADMIT past a D trigger is computed from the files, as in the D-trigger step itself (rulings A, C)
      CUR_STEP=$p
      admit_gates "${p%%.*}"; rc=$?
      if [ "$rc" -ne 0 ]; then
        state "HALT $p $rc"; st END "$p" "rc=$rc"; st HALT "$p" "exit $rc: (ADMIT past the D trigger refused) $REASON"; return "$rc"
      fi
      sha=$(sha256sum "$DLOG" | cut -c1-64)
      state "ACK $p after code=$c last=$lastc dlog=$DLOG dlog_sha256=$sha"
      state "ADMIT ${p%%.*} $(gate1_note "${p%%.*}"); D trigger passed by ruling: dlog=$DLOG sha256=$sha"
      st INFO "$p" "${p%%.*}: D trigger passed by ruling (dlog=$DLOG sha256=$sha; its CHOSEN repeats and NO QUALIFIER ladder re-gated from the files), $(gate1_note "${p%%.*}")$(adopted_sc "${p%%.*}" && echo ", VERDICT ${p%%.*} PASS recorded"), both score payloads, the validator and every spread gate re-run from the files exit 0: chain-admitted"
    fi
  else
    for t in $(owned_trees); do   # $CH (and the status files) may hold only what claim / verdict wrote before the first run
      case "$t" in
        "$CH") prerun_ok && continue ;;
        "$STATUS"|"$LAST") prerun_ok && [ -s "$STATE" ] && continue ;;
      esac
      [ -e "$t" ] && { echo "REFUSE: $t exists (a fresh start owns it; before the first run only claim/verdict lines may be there); resume needs RESUME=1 and the state"; return 2; }
    done
    for sc in $SCENS; do   # one rule for every scenario: its score/spread trees only beside its run tree, its two score trees together
      o="$RUNS/pas_$(lc "$sc")"
      for t in "${o}_eval" "${o}_eval_v5rule" "${o}_spread"; do
        [ -e "$t" ] && [ ! -e "$o" ] && { echo "REFUSE: $t exists without $o (a seed-1 tree is adopted only beside its run tree)"; return 2; }
      done
      [ -e "${o}_eval" ] && [ ! -e "${o}_eval_v5rule" ] && { echo "REFUSE: ${o}_eval without ${o}_eval_v5rule"; return 2; }
      [ -e "${o}_eval_v5rule" ] && [ ! -e "${o}_eval" ] && { echo "REFUSE: ${o}_eval_v5rule without ${o}_eval"; return 2; }
    done
    ALLOW_PG=$(adopted_pgids)
    g=$(live_pas_groups); [ -z "$g" ] || { echo "REFUSE: live pas group(s) $g other than the launchers of the seed-1 runs made by hand"; return 2; }
    mkdir -p "$CH"
    exec 7>>"$CH/claims.lock"; flock 7   # no claim or verdict between this check and the adoption lines
    prerun_ok || { echo "REFUSE: $CH changed during the start: it holds more than claim/verdict lines"; return 2; }
    [ -e "$STATE" ] || : > "$STATE"
    for sc in $(awk '$1 == "VERDICT" {print $2} $1 == "CLAIM" {split($2, a, "_"); print a[2]}' "$STATE" | sort -u); do
      [ -e "$RUNS/pas_$(lc "$sc")" ] || { echo "REFUSE: the state has a CLAIM or VERDICT line for $sc written before the first run, but $RUNS/pas_$(lc "$sc") (its run made by hand) is gone: adoption could not honour it"; return 2; }
    done
    for sc in $SCENS; do   # doubt 1 of the auditor's audit of 6286545: a seed-1 run made by hand is adopted only with the auditor's written PASS
      [ -e "$RUNS/pas_$(lc "$sc")" ] || continue   # already recorded; with the check above, an admitted Sx whose tree went missing is never retrained
      has_state VERDICT "$sc" PASS || { echo "REFUSE: $RUNS/pas_$(lc "$sc") (seed 1 of $sc made by hand) exists but no 'VERDICT $sc PASS' was recorded before the first run: record the auditor's written PASS with 'pas_chain.sh verdict $sc PASS' first"; return 2; }
    done
    for k in 2 3; do   # a seed-2/3 run made outside the chain (by hand on host_A, or a host_C placeholder) must be claimed before the first run
      hand_seedk "$k" | while read -r t o; do claimed "$t" || { echo "REFUSE: $o is a seed-$k run made outside the chain and is not claimed: claim it ('pas_chain.sh claim $t') before the first run, so the chain never trains it again"; exit 1; }; done || return 2
    done
    pre=$(grep -c . "$STATE")
    state "TREE $CH"
    adopted=""
    for sc in $SCENS; do   # every seed-1 tree that exists NOW is adopted: gated from its files, never launched over (ruling A)
      for t in $(s1_trees "$sc"); do [ -e "$t" ] && { state "TREE $t adopted"; adopted="$adopted $(basename "$t")"; }; done
    done
    sha=$(sha256sum "$0" | cut -c1-64)
    st START chain "pid/pgid $$, pas_chain.sh sha256 $sha, host $(hostname -s), cpus $CPUS, adopted trees:${adopted:- none}, their launcher pgids (may be alive): ${ALLOW_PG:-none}, claim/verdict lines kept from before the start: $pre"
    flock -u 7; exec 7>&-
  fi
  ALLOW_PG=""
  echo "pas_chain.sh $STATE" > "$PGID_DIR/chain.$$"
  state "PGID chain $$ - -"
  walk
}
cmd_claim() {   # RUN -> CLAIM it for host_C (plan 5a): its scenario chain-admitted or made by hand, with its VERDICT line, and its seed
  local run=${1:-}   # queue not yet composed. Works before the first run too (it creates the state; the fresh start keeps it)
  local sc k
  case "$run" in pas_S[4678]_ppo_s[23]) ;; *) echo "REFUSE: claim takes pas_S{4,6,8,7}_ppo_s{2,3}"; return 2 ;; esac
  init_state || return 2
  sc=$(echo "$run" | cut -d_ -f2); k=${run##*_s}
  exec 7>>"$CH/claims.lock"; flock 7
  if has_state COMPOSED "seed$k"; then echo "REFUSE: the seed-$k queue is already composed: $run trains on host_A"; return 2; fi
  if claimed "$run"; then echo "REFUSE: $run is already claimed"; return 2; fi
  has_state UNADMIT "$sc" && { echo "REFUSE: $sc's chain-admission was withdrawn (UNADMIT)"; return 2; }
  has_state DROP "$sc" && { echo "REFUSE: $sc was dropped (DROP): a DROP always wins"; return 2; }
  admitted "$sc" || hand_made "$sc" || { echo "REFUSE: $sc is not chain-admitted (seed 1 not through the chain's gates) and its seed 1 was not made by hand"; return 2; }
  has_state VERDICT "$sc" PASS || { echo "REFUSE: no 'VERDICT $sc PASS' in the state: host_C takes a run only after the auditor's written after-the-fact PASS of $sc seed 1, recorded by 'pas_chain.sh verdict $sc PASS'"; return 2; }
  state "CLAIM $run"
  st CLAIM "$run" "taken off host_A's seed-$k queue for host_C (plan 5a); the chain will not train, score, check or validate it"
  flock -u 7; exec 7>&-
  return 0
}
cmd_verdict() {   # SC PASS -> record the auditor's WRITTEN PASS of SC's seed 1 (run by v6-airsim only after that written PASS exists); host_C
  local sc=${1:-}   # claims need it, and so does the ADMIT of a seed 1 made by hand. It changes nothing on host_A's own queues.
  local w=${2:-}
  case "$sc" in S4|S6|S8|S7) ;; *) echo "REFUSE: verdict takes S4, S6, S8 or S7, then PASS"; return 2 ;; esac
  [ "$w" = PASS ] || { echo "REFUSE: verdict records only a written PASS: pas_chain.sh verdict $sc PASS"; return 2; }
  init_state || return 2   # also before the first run: the fresh start keeps the line and adoption honours it
  exec 7>>"$CH/claims.lock"; flock 7
  # a chain-admitted SC, or one whose seed-1 run was made by hand (adopted at the fresh start; before it, its run tree exists): its
  # ADMIT needs this line (ruling A). A DROP or UNADMIT always wins (F4)
  has_state DROP "$sc" && { echo "REFUSE: $sc was dropped (DROP): a DROP always wins"; return 2; }
  has_state UNADMIT "$sc" && { echo "REFUSE: $sc's chain-admission was withdrawn (UNADMIT)"; return 2; }
  admitted "$sc" || hand_made "$sc" || { echo "REFUSE: $sc is not chain-admitted and its seed 1 was not adopted (made by hand): there is no admission for a verdict to pass"; return 2; }
  has_state VERDICT "$sc" PASS && { echo "REFUSE: VERDICT $sc PASS is already recorded"; return 2; }
  state "VERDICT $sc PASS"
  st VERDICT "$sc" "PASS recorded: the auditor's written PASS of $sc seed 1; a seed 1 made by hand is adopted only with it, and ADMITted only by the recompute from its files; a claim of $sc seeds 2-3 needs it (plan 5a), and is refused once $sc is dropped or unadmitted"
  flock -u 7; exec 7>&-
  return 0
}
cmd_unadmit() {   # SC -> withdraw a chain-admission (the auditor's written halt of relaxation (a)); seed queues composed later skip SC
  local sc=${1:-}
  case "$sc" in S4|S6|S8|S7) ;; *) echo "REFUSE: unadmit takes S4, S6, S8 or S7"; return 2 ;; esac
  [ -f "$STATE" ] || { echo "REFUSE: no chain state $STATE"; return 2; }
  exec 7>>"$CH/claims.lock"; flock 7
  admitted "$sc" || { echo "REFUSE: $sc is not chain-admitted"; return 2; }
  state "UNADMIT $sc"
  st UNADMIT "$sc" "chain-admission withdrawn; seed queues composed from now on leave $sc out (a queue already composed is NOT changed: stop it by STOP file or pgid)"
  flock -u 7; exec 7>&-
  return 0
}
cmd_status() {
  local p
  [ -f "$LAST" ] && cat "$LAST"
  [ -f "$STATE" ] && { p=$(pending_step); echo "pending step: $p"; [ -z "$p" ] || echo "worst exit $(pending_code "$p"), latest attempt $(last_code "$p")"; }
  return 0
}
on_signal() {
  state "STOPPED signal"
  st HALT signal "pas_chain.sh pid $$ received a signal during ${CUR_STEP}; exit 143. Groups it started run on in their own sessions: stop each by its recorded pgid (PGID lines of $STATE), then pas_pilot.sh stop_all"
  exit 143
}
operator_values_ok() {   # ARGS... -> every operator-supplied value (the arguments and RESUME, ACK, ACK_DO, DLOG) is printable ASCII
  (                       # without space, read byte by byte (F5): LC_ALL=C, a whitelist of 0x21-0x7E, and no command substitution
    LC_ALL=C              # (which would strip a trailing newline); in a subshell, so the locale of the driver is not changed
    for n in RESUME ACK ACK_DO DLOG; do
      eval "v=\${$n-}"
      case "$v" in *[!\!-~]*) echo "REFUSE: $n holds a byte outside printable ASCII (a space, a control character or a non-ASCII byte)"; exit 2 ;; esac
    done
    for v in "$@"; do
      case "$v" in *[!\!-~]*) echo "REFUSE: an argument holds a byte outside printable ASCII (a space, a control character or a non-ASCII byte)"; exit 2 ;; esac
    done
    exit 0
  ) || return 2
}
main() {
  local mode=${1:-run}
  CUR_STEP="-"; MYPG=""; ALLOW_PG=""; STEP_GROUPS=""; SC_LOG=""; SC_PG=""; BG_PID=""; REASON=""; PINS_BAD=""
  operator_values_ok "$@" || return 2
  configure || return 2
  case "$mode" in
    run) trap on_signal TERM INT HUP; cmd_run ;;
    claim) shift; cmd_claim "$@" ;;
    verdict) shift; cmd_verdict "$@" ;;
    unadmit) shift; cmd_unadmit "$@" ;;
    status) cmd_status ;;
    *) echo "usage: pas_chain.sh run | claim RUN | verdict SC PASS | unadmit SC | status"; return 2 ;;
  esac
}
main "$@"; exit $?
