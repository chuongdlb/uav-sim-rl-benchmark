#!/bin/bash
# Tier 1, gpb -> IsaacLab (matrix plant, rotor commands mixed): up to 15 evaluations (S1 S2 S4 x gpb seeds 1-5, those that passed step 0), 100 episodes, jitter 0.1, eval seed 900,
# two lanes (card 0, card 1) in one pool. The guard waits and never kills.
#     bash s2s_stage1.sh dry | run          (lane A | lane B is the pool's own call)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/s2s_env.sh"
MODE="${1:-dry}"
FOREIGN_OK=0

jobs_for() {   # lane -> "scenario seed" lines, alternating lanes over the seed-major list, only pairs that passed step 0
  local lane="$1" i=0 s k want; want=$([ "$lane" = A ] && echo 0 || echo 1)
  for k in $SEEDS; do for s in $SCENARIOS; do
    grep -q "^$s $k PASS" "$REC/STEP0_PASS" 2>/dev/null || continue
    [ $((i % 2)) = "$want" ] && echo "$s $k"
    i=$((i + 1))
  done; done
}

worker() {
  local lane="$1" s k n out rc
  while read -r s k; do
    n=$(run_name "$s" "$k"); out="$OUT/$n.json"
    [ -s "$out" ] && { say "[lane $lane] SKIP $n (done)"; continue; }
    wait_host "$(lane_gpu $lane)"
    say "[lane $lane] START $n"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(lane_gpu $lane) OMNI_KIT_ACCEPT_EULA=YES UAV_ROOT=$UAVROOT PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false \
      setsid -w timeout --kill-after=60 5400 taskset -c "$(lane_cpus $lane)" "$ILPY" "$HUB/eval_v6_isaac_sb3.py" --task "$(task_of $s)" --algo ppo --ckpt "$(il_donor $s)" \
      --transfer_ckpt "$(gpb_ckpt $s $k)" --transfer_python "$GPBPY" --transfer_harness "$HARNESS" --transfer_uav_root "$UAVROOT" --transfer_scenario "$s" --transfer_map "$CHANNEL_MAP" \
      --episodes 100 --seed 900 --spawn_jitter 0.1 --out "$out.tmp" > "$LOGS/$n.log" 2>&1 < /dev/null
    rc=$?
    if [ -s "$out.tmp" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(1 if d.get('error') else 0)" "$out.tmp"; then
      mv "$out.tmp" "$out"; say "[lane $lane] DONE $n rc=$rc"
    else
      say "[lane $lane] FAILED $n rc=$rc (see $LOGS/$n.log)"
    fi
  done < <(jobs_for "$lane")
}

case "$MODE" in
  dry)
    (cd "$HUB" && sha256sum -c --quiet HUB_SHA256SUMS) || { say "REFUSE: hub differs from HUB_SHA256SUMS"; exit 1; }
    for l in A B; do echo "lane $l: $(jobs_for $l | tr '\n' ';')"; done; say "DRY: nothing started" ;;
  lane) worker "${2:?lane A|B}" ;;
  run)
    (cd "$HUB" && sha256sum -c --quiet HUB_SHA256SUMS) || { say "REFUSE: hub differs from HUB_SHA256SUMS"; exit 1; }
    [ -f "$REC/STEP0_PASS" ] || { say "REFUSE: no $REC/STEP0_PASS (step 0 gates the stage)"; exit 1; }
    [ ! -e "$K/pool.pgid" ] || { say "REFUSE: $K/pool.pgid exists"; exit 1; }
    mkdir -p "$OUT" "$LOGS" "$PGD" "$REC"
    cat > "$K/pool.sh" <<EOT
#!/bin/bash
ps -o pgid= -p \$\$ | tr -d ' ' > "$K/pool.pgid.tmp" && mv "$K/pool.pgid.tmp" "$K/pool.pgid"
export S2S_HOME="$H"
bash "$HERE/s2s_stage1.sh" lane A < /dev/null &
sleep 45
bash "$HERE/s2s_stage1.sh" lane B < /dev/null &
wait
echo "POOL COMPLETE \$(date '+%F %T %z')"
EOT
    setsid nohup bash "$K/pool.sh" > "$K/pool.log" 2>&1 < /dev/null &
    sleep 3; say "pool started, pgid $(cat "$K/pool.pgid"); log $K/pool.log" ;;
  *) echo "usage: s2s_stage1.sh dry|run"; exit 2 ;;
esac
