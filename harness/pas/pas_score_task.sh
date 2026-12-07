#!/bin/bash
# TASK-ARM COPY of training/pas/pas_score.sh, MADE by training/pas/make_task_scripts.py -- never edited by hand.
# Delta: scenarios S5/S7/S8 only; every run is scored under the task reward (ablation_eval reads the reward mode and constants back from the run's meta.json);
# the same two checkpoint rules and eval side records.
# Score finished pas runs under BOTH checkpoint rules -- the v6_stage11_score.sh protocol, pas lifecycle.
#   v6 rule -> final_model.zip                         -> OUT6
#   v5 rule -> best_eval_model/best_model.zip          -> OUT5 (the EvalCallback online best, as on gpb/fm/cf)
# ablation_eval.py --sim pas, 100 episodes, seed 900, jitter 0.1, the run's own per-cell reward mode.
#
#   SRC=~/uav_pas/runs/pas_pilot SCEN="S1 S2 S3" SEEDS="1 2 3" [ALGO=ppo] [CPUS=8-19] training/pas/pas_score.sh
#
# A run is scored only once FINISHED: final_model.zip and meta.json exist AND no live trainer names it as
# --out. Each evaluation gets its OWN server (pas_servers.py, ports 9500+), started on CPUS and stopped by
# recorded process group on EXIT/TERM -- never by name. A hollow payload ({"error": ...}) is moved aside
# and re-scored. The watcher exits when every (scenario, seed) in SCEN x SEEDS is scored under both rules,
# or after HOURS. One scorer per OUT6 (flock).
set -u
SRC="$(realpath -m "${SRC:?set SRC (the run tree)}")"   # the launcher's absolute --out prefix, or training() never matches
SCEN="${SCEN:?e.g. 'S5 S7 S8'}"; SEEDS="${SEEDS:-1 2 3}"; ALGO="${ALGO:-ppo}"
for _sc in $SCEN; do case "$_sc" in S5|S7|S8) ;; *) echo "REFUSE: the task arm has S5 S7 S8 only (SCEN has $_sc)"; exit 1 ;; esac; done
OUT6="${OUT6:-${SRC}_eval}"; OUT5="${OUT5:-${SRC}_eval_v5rule}"
CPUS="${CPUS:-8-19}"; POLL="${POLL:-300}"; HOURS="${HOURS:-36}"
case ",$CPUS," in *,0-*|*,[0-7],*|*,[0-7]-*) echo "REFUSE: CPUS=$CPUS touches 0-7 (peer session)"; exit 1 ;; esac
taskset -cp "$CPUS" $$ >/dev/null   # self-pin: every wrapper (timeout, bash) this script spawns starts
                                     # inside CPUS (2026-10-10: a `timeout` outside taskset kept 0-27)
PGID_DIR="${PGID_DIR:?set PGID_DIR: the task arm writes nothing under ~/uav_pas/runs}"; mkdir -p "$PGID_DIR"   # group registry for repin_819
MY_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$MY_PGID" = "$$" ] || { echo "REFUSE: launch under setsid (pgid $MY_PGID != pid $$): a repin finds a script only through its own group"; exit 1; }
echo "scorer $0 (task)" > "$PGID_DIR/scorer.$MY_PGID"
export UAV_ROOT="$HOME/uav_pas" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
MSC="${MSC:-$UAV_ROOT/training/common}"
PY="${PY:-$HOME/pas/venv/bin/python}"
SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"

SCORE_PORT_BASE="${SCORE_PORT_BASE:?set SCORE_PORT_BASE: the port range of the scoring lane (trial: 10600)}"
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
mkdir -p "$OUT6" "$OUT5" "$OUT6/servers" "$OUT6/side" "$OUT6/attempts"
SCORER_SHA=$(sha256sum "$0" | cut -c1-64)
export SCORER_SHA CPUS
exec 8>"$OUT6/.scorer.lock"
flock -n 8 || { echo "REFUSE: another scorer holds $OUT6"; exit 1; }
SDIR="$OUT6/servers/eval"
trap '"$PY" "$SRV" stop --dir "$SDIR" >/dev/null 2>&1' EXIT
trap 'exit 143' TERM INT HUP

reward_mode_for() { echo task; }

eval_side_record() {   # payload sdir out -> json (binary identity + host at EVAL time; the auditor A7 item 1, host 2026-10-10)
  local host; host=$(hostname -s) && [ -n "$host" ] || { echo "REFUSE: hostname -s gave no host" >&2; return 1; }
  EVAL_HOST="$host" "$PY" - "$1" "$2" <<'EOF2'
import hashlib, json, os, sys, time
payload, sdir = sys.argv[1:3]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
home = os.path.expanduser("~")
try:
    pay = json.load(open(payload))
except Exception:
    pay = {}
rec = {"payload": payload, "host": os.environ["EVAL_HOST"], "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
       "pas_tag": "v1.0.1",
       "blocks_binary_sha256": sha(f"{home}/pas/blocks/Blocks/Binaries/Linux/Blocks-Linux-Shipping"),
       "servers": json.load(open(os.path.join(sdir, "servers.json")))["servers"],
       "cpus": os.environ["CPUS"], "scorer_script_sha256": os.environ["SCORER_SHA"],
       "payload_scorer": pay.get("scorer"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
print(json.dumps(rec, indent=2))
EOF2
}

good() {   # payload exists and is not a hollow error record
  [ -f "$1" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(1 if 'error' in d else 0)" "$1"
}

training() {   # is a live trainer writing this run dir?
  ps -eo args | awk -v d="$1" '{for (i = 1; i < NF; i++) if ($i == "--out" && $(i+1) == d) f = 1} END {exit !f}'
}

score() {   # score <sc> <seed> <rule>
  local sc="$1" seed="$2" rule="$3"
  local run="pas_${sc}_${ALGO}_s${seed}" d="$SRC/pas_${sc}_${ALGO}_s${seed}"
  local rm o ck
  rm=$(reward_mode_for "$sc")
  if [ "$rule" = 6 ]; then o="$OUT6/$run.json"; ck="$d/final_model.zip"
  else o="$OUT5/$run.json"; ck="$d/best_eval_model/best_model.zip"; fi
  good "$o" && return 0
  local att="$OUT6/attempts/$run.v$rule"
  [ -f "$att.failed" ] && return 1
  local n; n=$(cat "$att" 2>/dev/null || echo 0)
  if [ "$n" -ge 2 ]; then touch "$att.failed"; echo "  GAVE UP $run v${rule}rule after $n attempts"; return 1; fi
  echo $((n + 1)) > "$att"
  [ -f "$o" ] && mv "$o" "$o.hollow.$(date +%s)"
  [ -f "$ck" ] || { echo "  MISSING $ck"; return 1; }
  "$PY" "$SRV" stop --dir "$SDIR" >/dev/null 2>&1; rm -rf "$SDIR"
  exec 9>"${SLOT_LOCK:?set SLOT_LOCK: a file inside the trial tree}"; flock 9   # ONE extra pas eval server beside the pilot (shared slot)
  if [ -n "${SCORE_GATE_CMD:-}" ]; then   # seeds 2-5: external memory gate before the server start
    { [ -x "$SCORE_GATE_CMD" ] && "$SCORE_GATE_CMD" "$run.v$rule" "${SCORE_GATE_GIB:?set SCORE_GATE_GIB with SCORE_GATE_CMD}" "${SCORE_GATE_SERVERS:-1}"; } || { echo "  score gate refused $run v${rule}rule"; echo "$n" > "$att"; flock -u 9; exec 9>&-; return 1; }
  fi
  "$PY" "$SRV" start --dir "$SDIR" --n 1 --base "$SCORE_PORT_BASE" --cpus "$CPUS" >/dev/null && verify_server_ports "$SDIR" || { echo "  server start/ownership failed"; "$PY" "$SRV" stop --dir "$SDIR" >/dev/null 2>&1; flock -u 9; exec 9>&-; return 1; }
  echo "EVAL v${rule}rule $run rm=$rm $(date +%H:%M)"
  # shellcheck disable=SC1091
  ( source "$SDIR/pas_env.sh"
    exec taskset -c "$CPUS" timeout 7200 "$PY" "$MSC/ablation_eval.py" --sim pas --scenario "$sc" \
      --algo "$ALGO" --ckpt "$ck" --reward_mode "$rm" --episodes 100 --seed 900 --spawn_jitter 0.1 \
      --out "$o" ) > "${o%.json}.log" 2>&1 < /dev/null
  local rc=$?
  eval_side_record "$o" "$SDIR" > "$OUT6/side/$run.v$rule.json" \
    || { echo "  SIDE RECORD FAILED $run v${rule}rule"; rm -f "$OUT6/side/$run.v$rule.json"; }   # no file => the validator says BAD
  "$PY" "$SRV" stop --dir "$SDIR" >/dev/null 2>&1
  flock -u 9; exec 9>&-
  if good "$o"; then echo "  ok $run v${rule}rule"; else echo "  FAIL $run v${rule}rule rc=$rc"; fi
}

deadline=$(( $(date +%s) + HOURS * 3600 ))
while :; do
  left=0
  for sc in $SCEN; do for seed in $SEEDS; do
    d="$SRC/pas_${sc}_${ALGO}_s${seed}"
    if [ -f "$d/final_model.zip" ] && [ -f "$d/meta.json" ] && ! training "$d"; then
      score "$sc" "$seed" 6; score "$sc" "$seed" 5
    fi
    for r in 6 5; do [ -f "$OUT6/attempts/pas_${sc}_${ALGO}_s${seed}.v$r.failed" ] && echo "  REPORT: pas_${sc}_${ALGO}_s${seed} v${r}rule failed twice"; done
    for r in 6 5; do   # done = a good payload, or two failed attempts (reported above, never retried again)
      if [ "$r" = 6 ]; then pay="$OUT6"; else pay="$OUT5"; fi
      good "$pay/pas_${sc}_${ALGO}_s${seed}.json" || [ -f "$OUT6/attempts/pas_${sc}_${ALGO}_s${seed}.v$r.failed" ] || left=$((left + 1))
    done
  done; done
  [ "$left" -eq 0 ] && { echo "ALL SCORED $(date)"; exit 0; }
  [ "$(date +%s)" -ge "$deadline" ] && { echo "TIMEOUT with $left unscored $(date)"; exit 1; }
  sleep "$POLL"
done
