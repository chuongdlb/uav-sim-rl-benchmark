#!/bin/bash
# S3 stage with the 20M-budget checkpoints (every seed of gpb, fm and IsaacLab tracks the figure-8 there); pairs below. Derived from s2s_tier2.sh
# Tier 2 (every pair involving Flightmare, "rate-mismatched" by the maintainer's label; measured control rate is 30 Hz on all stacks, physics 400 Hz fm vs 240 Hz gpb/IsaacLab): one pair per call.
#   PAIR gf = gpb -> fm, il = IsaacLab arm R -> fm, fg = fm -> gpb, fi = fm -> IsaacLab (matrix plant, rotor commands mixed)
#     bash s2s_tier2.sh PAIR dry | run        (lane SEED is the pool's own call)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/s2s_env.sh"
PAIR="${1:?pair gf|il|fg|fi}"; MODE="${2:-dry}"
FMPY="$UAVROOT/fm-venv/bin/python"
SCENARIOS="S3"
case "$PAIR" in
  gi) SRC=gpb; TGT=il;  MAP="3,2,1,0"; NAME="s3_gpb2il" ;;
  fi) SRC=fm;  TGT=il;  MAP="0,3,2,1"; NAME="s3_fm2il" ;;
  gf) SRC=gpb; TGT=fm;  MAP="1,2,3,0"; NAME="s3_gpb2fm" ;;
  fg) SRC=fm;  TGT=gpb; MAP="3,0,1,2"; NAME="s3_fm2gpb" ;;
  lg) SRC=ilm; TGT=gpb; MAP="3,2,1,0"; NAME="s3_ilm2gpb" ;;
  lf) SRC=ilm; TGT=fm;  MAP="0,3,2,1"; NAME="s3_ilm2fm" ;;
  *) echo "pair? gi fi gf fg lg lf"; exit 2 ;;
esac
HUB_T=$K/$([ "$TGT" = il ] && echo hubS3il || echo hubS3)
OUT=$K/eval_$NAME${S2S_SUFFIX:-}; LOGS=$K/logs_$NAME${S2S_SUFFIX:-}; REC_P=$K/records/STEP0_$NAME
b20() { case "$1" in il) echo "$H/il_r2/s3_20m/runs/il_S3_ppo_20m_s$2/final_model.zip" ;; *) echo "$H/il_r2/s3_20m_cpu/runs/$1_S3_ppo_20m_s$2/final_model.zip" ;; esac; }
src_ckpt() { case "$SRC" in ilm) b20 il "$2" ;; *) b20 "$SRC" "$2" ;; esac; }
donor_ckpt() { b20 "$TGT" "$2"; }
src_python() { case "$SRC" in gpb) echo "$GPBPY" ;; il|ilm) echo "$ILPY" ;; fm) echo "$FMPY" ;; esac; }
rm_flag() { if [ "$TGT" = gpb ]; then echo "--reward_mode dnorm"; else echo "--reward_mode absclip"; fi; }          # each target's own S3 matrix reward (meta of its 20M runs)
fm_env() { echo "LD_LIBRARY_PATH=$UAVROOT/deps/lib FLIGHTMARE_PATH=$UAVROOT/flightmare PYTHONPATH=$UAVROOT/flightmare/flightlib/build:$UAVROOT"; }
lane_cpus_s3() { case "$1" in A) echo "0-7" ;; B) echo "8-15" ;; esac; }
cpus() { echo "$(( ($1 - 1) * 2 ))-$(( ($1 - 1) * 2 + 1 ))"; }        # P-cores 0-9 only: the E-cores 16-27 belong to the cf_motor pool
run_name() { echo "${NAME}_$1_s$2"; }
wait_load() { local t=0; while [ "$(awk '{print int($1)}' /proc/loadavg)" -gt "${S2S_LOAD_MAX:-26}" ]; do t=$((t + 1)); [ $((t % 20)) = 1 ] && say "WAIT load"; sleep 30; done; }

one() {   # scenario seed -> runs one evaluation
  local s="$1" k="$2" n out rc; n=$(run_name "$s" "$k"); out="$OUT/$n.json"
  [ -s "$out" ] && { say "[seed $k] SKIP $n"; return; }
  wait_load; say "[seed $k] START $n"
  if [ "$TGT" = il ]; then
    FOREIGN_OK=0; wait_host "$(lane_gpu $([ $((k % 2)) = 1 ] && echo A || echo B))"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(lane_gpu $([ $((k % 2)) = 1 ] && echo A || echo B)) OMNI_KIT_ACCEPT_EULA=YES UAV_ROOT=$UAVROOT PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false \
      flock "$K/card_$(lane_gpu $([ $((k % 2)) = 1 ] && echo A || echo B)).lock" setsid -w timeout --kill-after=60 5400 taskset -c "$(lane_cpus_s3 $([ $((k % 2)) = 1 ] && echo A || echo B))" "$ILPY" "$HUB_T/eval_v6_isaac_sb3.py" --task "$(task_of $s)" --algo ppo --ckpt "$(il_donor $s)" \
      --transfer_ckpt "$(src_ckpt $s $k)" --transfer_source "$SRC" --transfer_python "$(src_python)" --transfer_map "$MAP" --transfer_scenario "$s" --transfer_harness "$HARNESS" --transfer_uav_root "$UAVROOT" --episodes ${S2S_EPISODES:-100} --seed 900 --spawn_jitter 0.1 --out "$out.tmp" > "$LOGS/$n.log" 2>&1 < /dev/null
  else
    local envs="UAV_ROOT=$UAVROOT CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1" py="$GPBPY"
    [ "$TGT" = fm ] && { envs="$envs $(fm_env)"; py="$FMPY"; }
    # shellcheck disable=SC2046
    env $envs setsid -w timeout --kill-after=60 5400 taskset -c "$(cpus $k)" "$py" "$HUB_T/ablation_eval.py" --sim "$TGT" --scenario "$s" --algo ppo --ckpt "$(donor_ckpt $s $k)" $(rm_flag $s) --spawn_jitter 0.1 --episodes ${S2S_EPISODES:-100} --seed 900 \
      --transfer_ckpt "$(src_ckpt $s $k)" --transfer_source "$SRC" --transfer_python "$(src_python)" --transfer_harness "$HARNESS" --transfer_uav_root "$UAVROOT" --transfer_map "$MAP" --out "$out.tmp" > "$LOGS/$n.log" 2>&1 < /dev/null
  fi
  rc=$?
  if [ -s "$out.tmp" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(1 if d.get('error') else 0)" "$out.tmp"; then mv "$out.tmp" "$out"; say "[seed $k] DONE $n rc=$rc"; else say "[seed $k] FAILED $n rc=$rc (see $LOGS/$n.log)"; fi
}
worker() { local k="$1" s; for s in $SCENARIOS; do grep -q "^$s $k PASS" "$REC_P" 2>/dev/null && one "$s" "$k"; done; }

case "$MODE" in
  dry) (cd "$HUB_T" && sha256sum -c --quiet HUB_SHA256SUMS) || { say "REFUSE: hub differs"; exit 1; }
       for k in $SEEDS; do echo "seed $k: $(for s in $SCENARIOS; do grep -q "^$s $k PASS" "$REC_P" 2>/dev/null && echo -n "$s "; done)"; done; say "DRY $NAME: nothing started" ;;
  smoke) mkdir -p "$OUT" "$LOGS"; one "${3:?scenario}" "${4:?seed}"; python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print({k:d.get(k) for k in ('reach_success_rate','completion_rate','mean_ep_len','error')})" "$OUT/$(run_name "$3" "$4").json" ;;
  lane) worker "${3:?seed}" ;;
  run) (cd "$HUB_T" && sha256sum -c --quiet HUB_SHA256SUMS) || { say "REFUSE: hub differs"; exit 1; }
       [ -f "$REC_P" ] || { say "REFUSE: no $REC_P"; exit 1; }
       [ ! -e "$K/pool_$NAME.pgid" ] || { say "REFUSE: pool exists"; exit 1; }
       mkdir -p "$OUT" "$LOGS"
       { echo '#!/bin/bash'; echo "ps -o pgid= -p \$\$ | tr -d ' ' > \"$K/pool_$NAME.pgid.tmp\" && mv \"$K/pool_$NAME.pgid.tmp\" \"$K/pool_$NAME.pgid\""; echo "export S2S_HOME=\"$H\""
         for k in $SEEDS; do echo "bash \"$HERE/s2s_tier2.sh\" $PAIR lane $k < /dev/null &"; echo "sleep 5"; done; echo wait; echo "echo \"POOL $NAME COMPLETE \$(date '+%F %T %z')\""; } > "$K/pool_$NAME.sh"
       setsid nohup bash "$K/pool_$NAME.sh" > "$K/pool_$NAME.log" 2>&1 < /dev/null &
       sleep 3; say "pool $NAME started, pgid $(cat "$K/pool_$NAME.pgid"); log $K/pool_$NAME.log" ;;
esac
