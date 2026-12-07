#!/bin/bash
# Stage 3: IsaacLab MATRIX row (body-wrench action, exact inverse mixer, clamp fractions recorded) -> gpb (same control rate, 30 Hz): 15 evaluations (S1 S2 S4 x arm R seeds 1-5), 100 episodes, jitter 0.1, eval seed 900, CPU only: five lanes (one per seed), each a gpb evaluator
# process plus its IsaacLab policy server (il6 venv, CPU). The guard waits and never kills.     bash s2s_stage3.sh dry | run
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/s2s_env.sh"
HUB2="$K/hub3"; OUT2="$K/eval3"; LOGS2="$K/logs3"
MODE="${1:-dry}"
lane_cpus2() { echo "$(( ($1 - 1) * 5 ))-$(( ($1 - 1) * 5 + 4 ))"; }      # seed 1: 0-4, 2: 5-9, ... 5: 20-24
src_ckpt() { echo "$H/il_mu/runs/il_$1_ppo_s$2_mu/final_model.zip"; }       # the shared-recipe matrix row (arms/il_ppo_128x64_mb256_ortho): sha256 of each checked against ~/il_mu/SHA256SUMS_host_A
rm_flag() { if [ "$1" = S4 ]; then echo "--reward_mode course"; else echo "--reward_mode dnorm"; fi; }
name2() { echo "ilm_$1_ppo_s$2__gpb"; }
wait_load() { local t=0; while [ "$(awk '{print int($1)}' /proc/loadavg)" -gt "${S2S_LOAD_MAX:-26}" ]; do t=$((t + 1)); [ $((t % 20)) = 1 ] && say "WAIT load"; sleep 30; done; }
worker2() {
  local k="$1" s n out rc
  for s in $SCENARIOS; do
    grep -q "^$s $k PASS" "$REC/STEP0_3_PASS" 2>/dev/null || continue
    n=$(name2 "$s" "$k"); out="$OUT2/$n.json"
    [ -s "$out" ] && { say "[seed $k] SKIP $n (done)"; continue; }
    wait_load; say "[seed $k] START $n"
    # shellcheck disable=SC2046
    UAV_ROOT=$UAVROOT CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 setsid -w timeout --kill-after=60 5400 taskset -c "$(lane_cpus2 $k)" "$GPBPY" "$HUB2/ablation_eval.py" --sim gpb --scenario "$s" --algo ppo \
      --ckpt "$(gpb_ckpt $s $k)" $(rm_flag $s) --spawn_jitter 0.1 --episodes 100 --seed 900 --transfer_ckpt "$(src_ckpt $s $k)" --transfer_python "$ILPY" --transfer_map "$CHANNEL_MAP" \
      --out "$out.tmp" > "$LOGS2/$n.log" 2>&1 < /dev/null
    rc=$?
    if [ -s "$out.tmp" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(1 if d.get('error') else 0)" "$out.tmp"; then mv "$out.tmp" "$out"; say "[seed $k] DONE $n rc=$rc"; else say "[seed $k] FAILED $n rc=$rc (see $LOGS2/$n.log)"; fi
  done
}
case "$MODE" in
  dry) (cd "$HUB2" && sha256sum -c --quiet HUB_SHA256SUMS) || { say "REFUSE: hub2 differs"; exit 1; }
       for k in $SEEDS; do echo "seed $k cpus $(lane_cpus2 $k): $(for s in $SCENARIOS; do grep -q "^$s $k PASS" "$REC/STEP0_3_PASS" 2>/dev/null && echo -n "$s "; done)"; done; say "DRY: nothing started" ;;
  lane) worker2 "${2:?seed}" ;;
  run) (cd "$HUB2" && sha256sum -c --quiet HUB_SHA256SUMS) || { say "REFUSE: hub2 differs"; exit 1; }
       [ -f "$REC/STEP0_3_PASS" ] || { say "REFUSE: no STEP0_3_PASS"; exit 1; }
       [ ! -e "$K/pool3.pgid" ] || { say "REFUSE: pool3.pgid exists"; exit 1; }
       mkdir -p "$OUT2" "$LOGS2"
       { echo '#!/bin/bash'; echo "ps -o pgid= -p \$\$ | tr -d ' ' > \"$K/pool3.pgid.tmp\" && mv \"$K/pool3.pgid.tmp\" \"$K/pool3.pgid\""; echo "export S2S_HOME=\"$H\""
         for k in $SEEDS; do echo "bash \"$HERE/s2s_stage3.sh\" lane $k < /dev/null &"; echo "sleep 5"; done; echo wait; echo 'echo "POOL3 COMPLETE $(date "+%F %T %z")"'; } > "$K/pool3.sh"
       setsid nohup bash "$K/pool3.sh" > "$K/pool3.log" 2>&1 < /dev/null &
       sleep 3; say "pool3 started, pgid $(cat "$K/pool3.pgid"); log $K/pool3.log" ;;
esac
