#!/bin/bash
# Launch the audited decision-2 spread run (pas_rescore_spread.sh) for each listed pilot run as soon as it FINISHES
# (final_model.zip + meta.json, no live trainer with that --out), one spread invocation at a time, each under its
# own setsid (the spread script refuses otherwise). Read-only except for starting that script.
#   setsid nohup env SRC=~/uav_pas/runs/pas_pilot WAIT_RUNS="pas_S2_ppo_s1 pas_S3_ppo_s1" \
#     bash training/pas/pas_spread_when_done.sh > ~/uav_pas/runs/pas_spread_when_done.log 2>&1 < /dev/null &
set -u
SRC="$(realpath -m "${SRC:?}")"; WAIT_RUNS="${WAIT_RUNS:?}"; POLL="${POLL:-300}"; HOURS="${HOURS:-30}"
CPUS="${CPUS:-8-19}"
case ",$CPUS," in *,0-*|*,[0-7],*|*,[0-7]-*) echo "REFUSE: CPUS=$CPUS touches 0-7 (peer session)"; exit 1 ;; esac
taskset -cp "$CPUS" $$ >/dev/null
R="$HOME/uav_pas/runs"
training() { ps -eo args | awk -v d="$1" '{for (i = 1; i < NF; i++) if ($i == "--out" && $(i+1) == d) f = 1} END {exit !f}'; }
deadline=$(( $(date +%s) + HOURS * 3600 ))
for run in $WAIT_RUNS; do
  d="$SRC/$run"
  until [ -f "$d/final_model.zip" ] && [ -f "$d/meta.json" ] && ! training "$d"; do
    [ "$(date +%s)" -ge "$deadline" ] && { echo "TIMEOUT waiting for $run $(date)"; exit 1; }
    sleep "$POLL"
  done
  echo "FINISHED $run $(date +%T); starting spread"
  setsid -w env SRC="$SRC" RUNS="pas_S1_ppo_s1 pas_S2_ppo_s1 pas_S3_ppo_s1" REPEATS=5 OUT="$R/pas_pilot_spread" CPUS="$CPUS" \
    bash "$HOME/uav_pas/training/pas/pas_rescore_spread.sh" > "$R/pas_pilot_spread_$run.log" 2>&1 < /dev/null
  echo "spread for $run rc=$? $(date +%T)"
done
echo "ALL DONE $(date)"
