#!/bin/bash
# Step 0 for gpb -> IsaacLab, S1 S2 S4 x seeds 1-5: check A (the shadow observation equals the real gpb env's along real rollouts, 0 tolerance beyond 1e-5) for every source checkpoint, on CPU
# lanes of its own. Writes $REC/STEP0_PASS ("<scenario> <seed> PASS" per pair that passed) and $REC/step0_<scenario>_s<seed>.json. The mixer probe and the channel map are in data/step0 (run once).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/s2s_env.sh"
mkdir -p "$REC" "$LOGS"; : > "$REC/STEP0_PASS.tmp"
run1() {
  local s="$1" k="$2"
  UAV_ROOT=$UAVROOT CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c "$3" "$GPBPY" "$HERE/check_a_gpb.py" --harness "$HARNESS" --scenario "$s" --ckpt "$(gpb_ckpt $s $k)" --episodes 3 \
    --out "$REC/step0_${s}_s${k}.json" > "$LOGS/step0_${s}_s${k}.log" 2>&1
  if grep -q "CHECK_A PASS" "$LOGS/step0_${s}_s${k}.log"; then echo "$s $k PASS" >> "$REC/STEP0_PASS.tmp"; say "step0 $s s$k PASS"; else say "step0 $s s$k FAIL (excluded, recorded)"; fi
}
i=0
for k in $SEEDS; do for s in $SCENARIOS; do
  run1 "$s" "$k" "$((24 + i % 4))" &
  i=$((i + 1)); [ $((i % 4)) = 0 ] && wait
done; done
wait
sort "$REC/STEP0_PASS.tmp" > "$REC/STEP0_PASS"; rm -f "$REC/STEP0_PASS.tmp"
say "STEP0: $(wc -l < "$REC/STEP0_PASS") of 15 passed"
