#!/bin/bash
# Pre-registered A3 decision 2 (the auditor ruling 2026-10-09): re-score spread on pilot checkpoints.
#   SRC=~/uav_pas/runs/pas_pilot RUNS="pas_S1_ppo_s1 pas_S2_ppo_s1 pas_S3_ppo_s1" REPEATS=5 \
#     OUT=~/uav_pas/runs/pas_pilot_spread training/pas/pas_rescore_spread.sh
# For every run in RUNS that is FINISHED (final_model.zip + meta.json, no live trainer with that --out), and for
# both rules (final_model.zip, best_eval_model/best_model.zip): REPEATS scores with ablation_eval.py --sim pas
# (100 episodes, seed 900, jitter 0.1, the cell's reward mode), each on its OWN fresh server (port 9600, CPUS),
# stopped by recorded pgid. Runs alongside the pilot on purpose (pilot-like load). Then spread_summary.py
# reports, per checkpoint: the headline spread (max - min over repeats) and the max spread of every numeric
# field. Admission (decided by the auditor from this output): headline spread <= ~3 points on every checkpoint.
# These payloads are a MEASUREMENT of repeatability, never the reported numbers (pas_score.sh writes those).
set -u
SRC="$(realpath -m "${SRC:?set SRC}")"
RUNS="${RUNS:?e.g. 'pas_S1_ppo_s1 pas_S2_ppo_s1 pas_S3_ppo_s1'}"
REPEATS="${REPEATS:-5}"
OUT="$(realpath -m "${OUT:-${SRC}_spread}")"
CPUS="${CPUS:-8-19}"
case ",$CPUS," in *,0-*|*,[0-7],*|*,[0-7]-*) echo "REFUSE: CPUS=$CPUS touches 0-7 (peer session)"; exit 1 ;; esac
taskset -cp "$CPUS" $$ >/dev/null   # self-pin: every wrapper (timeout, bash) this script spawns starts
                                     # inside CPUS (2026-10-10: a `timeout` outside taskset kept 0-27)
PGID_DIR="${PGID_DIR:-$HOME/uav_pas/runs/.pgids}"; mkdir -p "$PGID_DIR"   # group registry for repin_819
MY_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$MY_PGID" = "$$" ] || { echo "REFUSE: launch under setsid (pgid $MY_PGID != pid $$): a repin finds a script only through its own group"; exit 1; }
echo "spread $0" > "$PGID_DIR/spread.$MY_PGID"
export UAV_ROOT="$HOME/uav_pas" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
MSC="$UAV_ROOT/training/common"
PY="$HOME/pas/venv/bin/python"
SRV="$UAV_ROOT/training/pas/pas_servers.py"
mkdir -p "$OUT/servers"
exec 8>"$OUT/.spread.lock"
flock -n 8 || { echo "REFUSE: another spread run holds $OUT"; exit 1; }
CUR=""
trap '[ -n "$CUR" ] && "$PY" "$SRV" stop --dir "$CUR" >/dev/null 2>&1' EXIT
trap 'exit 143' TERM INT HUP
SLOT="$HOME/uav_pas/runs/.pas_eval_slot.lock"   # ONE extra pas eval server beside the pilot (shared with pas_score.sh)
good() { [ -f "$1" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(1 if 'error' in d else 0)" "$1"; }
training() { ps -eo args | awk -v d="$1" '{for (i = 1; i < NF; i++) if ($i == "--out" && $(i+1) == d) f = 1} END {exit !f}'; }
for run in $RUNS; do
  d="$SRC/$run"
  if ! { [ -f "$d/final_model.zip" ] && [ -f "$d/meta.json" ] && ! training "$d"; }; then echo "SKIP $run (not finished)"; continue; fi
  sc=$(echo "$run" | cut -d_ -f2); algo=$(echo "$run" | cut -d_ -f3)
  case "$sc" in S3|S8) rm=absclip ;; *) rm=dnorm ;; esac
  for rule in final best; do
    if [ "$rule" = final ]; then ck="$d/final_model.zip"; else ck="$d/best_eval_model/best_model.zip"; fi
    for r in $(seq 1 "$REPEATS"); do
      o="$OUT/$run.$rule.r$r.json"
      for attempt in 1 2; do                       # a hollow payload is moved aside and re-scored, max 2 attempts
        good "$o" && break
        [ -f "$o" ] && mv "$o" "$o.hollow.$(date +%s)"
        CUR="$OUT/servers/$run.$rule.r$r"
        "$PY" "$SRV" stop --dir "$CUR" >/dev/null 2>&1      # a crashed earlier invocation's server first
        exec 9>"$SLOT"; flock 9                            # blocking: one eval server at a time
        if "$PY" "$SRV" start --dir "$CUR" --n 1 --base 9600 --cpus "$CPUS" >/dev/null; then
          ( source "$CUR/pas_env.sh"
            exec taskset -c "$CPUS" timeout 7200 "$PY" "$MSC/ablation_eval.py" --sim pas --scenario "$sc" --algo "$algo" \
              --ckpt "$ck" --reward_mode "$rm" --episodes 100 --seed 900 --spawn_jitter 0.1 --out "$o" ) > "${o%.json}.log" 2>&1 < /dev/null
        else echo "server start failed $run $rule r$r"; fi
        "$PY" "$SRV" stop --dir "$CUR" >/dev/null 2>&1; CUR=""
        flock -u 9; exec 9>&-
        echo "scored $run $rule r$r attempt $attempt $(date +%T)"
      done
    done
  done
done
"$PY" "$UAV_ROOT/analysis/inputs/pas/probes/spread_summary.py" "$OUT" | tee "$OUT/spread_summary.txt"
