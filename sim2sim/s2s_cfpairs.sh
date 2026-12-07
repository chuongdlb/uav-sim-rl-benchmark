#!/bin/bash
# cf_motor sim2sim pairs (PREREG Amendment 4): S1, S2, S4 (+ S3 where the 20M sources apply), seeds 1-5, one pair per call.
#   PAIR cg = cf_motor -> gpb, cf2 = cf_motor -> fm, ci = cf_motor -> IsaacLab (matrix plant, rotor commands mixed), gc = gpb -> cf_motor, fc = fm -> cf_motor, ic = IsaacLab -> cf_motor (arm R on S1 S2 S4,
#   the matrix wrench policy through the inverse mixer on S3), cc = cf_motor -> cf_motor (the same-stack replay control).
#     bash s2s_cfpairs.sh PAIR dry | run | smoke <scenario> <seed>        (lane SEED is the pool's own call)
# Control rate 30 Hz on every stack; physics rate: cf_motor 480 Hz, gpb and IsaacLab 240 Hz, fm 400 Hz: every cf_motor pair is "physics-rate-mismatched" (no re-timing).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/s2s_env.sh"
PAIR="${1:?pair}"; MODE="${2:-dry}"; ILR20=0
FMPY="$UAVROOT/fm-venv/bin/python"; CFPY="$H/uav/cf032-venv/bin/python"; CFROOT="$H/uav_cfmotor_ext"
SCENARIOS="${CFP_SCENARIOS:-S1 S2 S4 S3}"
[ "$PAIR" = mf ] || [ "$PAIR" = mc ] && SCENARIOS="${CFP_SCENARIOS:-S1 S2 S4}"
[ "$PAIR" = rg ] || [ "$PAIR" = rf ] || [ "$PAIR" = rc ] && SCENARIOS="${CFP_SCENARIOS:-S3}"
ILR20="${ILR20:-0}"
case "$PAIR" in
  cg) SRC=cf;  TGT=gpb; MAP="0,1,2,3"; NAME="cf2gpb" ;;
  cf2) SRC=cf; TGT=fm;  MAP="1,2,3,0"; NAME="cf2fm" ;;
  ci) SRC=cf;  TGT=il;  MAP="3,2,1,0"; NAME="cf2il" ;;
  gc) SRC=gpb; TGT=cf;  MAP="0,1,2,3"; NAME="gpb2cf" ;;
  fc) SRC=fm;  TGT=cf;  MAP="3,0,1,2"; NAME="fm2cf" ;;
  ic) SRC=il;  TGT=cf;  MAP="3,2,1,0"; NAME="ilr2cf" ;;
  cc) SRC=cf;  TGT=cf;  MAP="0,1,2,3"; NAME="cf2cf" ;;
  rg) SRC=il;  TGT=gpb; MAP="3,2,1,0"; NAME="ilr20_2gpb"; ILR20=1 ;;      # Amendment 6: IL-R (arm R, rotor commands) S3 at 20 M
  rf) SRC=il;  TGT=fm;  MAP="0,3,2,1"; NAME="ilr20_2fm";  ILR20=1 ;;
  rc) SRC=il;  TGT=cf;  MAP="3,2,1,0"; NAME="ilr20_2cf";  ILR20=1 ;;
  mf) SRC=ilm; TGT=fm;  MAP="0,3,2,1"; NAME="ilm2fm" ;;     # Amendment 5: the matrix wrench policies (il_mu, shared recipe) through the exact inverse mixer
  mc) SRC=ilm; TGT=cf;  MAP="3,2,1,0"; NAME="ilm2cf" ;;
  *) echo "pair? cg cf2 ci gc fc ic cc"; exit 2 ;;
esac
case "$TGT" in il) HUB_T=$K/hubCFil ;; cf) HUB_T=$K/hubCFt ;; *) HUB_T=$K/hubCFg ;; esac
OUT=$K/eval_$NAME${S2S_SUFFIX:-}; LOGS=$K/logs_$NAME${S2S_SUFFIX:-}; REC_P=$K/records/STEP0_$NAME
b20() { case "$1" in il) echo "$H/il_r2/s3_20m/runs/il_S3_ppo_20m_s$2/final_model.zip" ;; *) echo "$H/il_r2/s3_20m_cpu/runs/$1_S3_ppo_20m_s$2/final_model.zip" ;; esac; }
ck() {   # stack scenario seed
  case "$1" in
    gpb) if [ "$2" = S3 ]; then b20 gpb "$3"; elif [ "$2" = S4 ]; then echo "$H/course_arm/arm/gpb_S4_ppo_s$3/final_model.zip"; else echo "$H/v6_gpb_ppo_reunify/gpb_$2_ppo_s$3/final_model.zip"; fi ;;
    fm) if [ "$2" = S3 ]; then b20 fm "$3"; elif [ "$2" = S4 ]; then echo "$H/course_arm/arm/fm_S4_ppo_s$3/final_model.zip"; elif [ "$3" -le 3 ]; then echo "$H/v6_pilot_b/fm_$2_ppo_s$3/final_model.zip"; else echo "$H/v6_stage10/fm_$2_ppo_s$3/final_model.zip"; fi ;;
    ilm) echo "$H/il_mu/runs/il_$2_ppo_s$3_mu/final_model.zip" ;;
    il) if [ "$2" = S3 ] && [ "${ILR20:-0}" = 1 ]; then echo "${ILR20_DIR:-$H/ifc20}/runs/il_S3_ppo_s$3_r/final_model.zip"; elif [ "$2" = S3 ]; then b20 il "$3"; else echo "$H/ifc/runs/il_$2_ppo_s$3_r/final_model.zip"; fi ;;
    cf) if [ "$2" = S1 ] || [ "$2" = S2 ]; then echo "$H/cf_motor_ext/runs/cf_$2_ppo_s$3_cf_motor_host_A/final_model.zip"; else echo "$H/cf_motor/runs/cf_$2_ppo_s$3_cf_motor_host_A/final_model.zip"; fi ;;
  esac
}
src_kind() { if [ "$SRC" = ilm ]; then echo ilm; elif [ "$SRC" = il ] && [ "$1" = S3 ] && [ "${ILR20:-0}" != 1 ]; then echo ilm; else echo "$SRC"; fi; }
src_python() { case "$SRC" in gpb) echo "$GPBPY" ;; il|ilm) echo "$ILPY" ;; fm) echo "$FMPY" ;; cf) echo "$CFPY" ;; esac; }
src_root() { case "$SRC" in gpb) echo "$UAVROOT" ;; cf) echo "$CFROOT" ;; *) echo "$UAVROOT" ;; esac; }
donor() { if [ "$TGT" = il ]; then if [ "$1" = S3 ]; then b20 il "$2"; else il_donor "$1"; fi; else ck "$TGT" "$1" "$2"; fi; }
rm_flag() { case "$1" in S4) echo "--reward_mode course" ;; S3) if [ "$TGT" = gpb ]; then echo "--reward_mode dnorm"; else echo "--reward_mode absclip"; fi ;; *) echo "--reward_mode dnorm" ;; esac; }
fm_env() { echo "LD_LIBRARY_PATH=$UAVROOT/deps/lib FLIGHTMARE_PATH=$UAVROOT/flightmare PYTHONPATH=$UAVROOT/flightmare/flightlib/build:$UAVROOT"; }
cpus() { echo "$(( ($1 - 1) * 2 ))-$(( ($1 - 1) * 2 + 1 ))"; }      # P-cores 0-9
lane_cpus_cf() { case "$1" in A) echo "0-7" ;; B) echo "8-15" ;; esac; }
run_name() { echo "${NAME}_$1_s$2"; }
wait_load() { local t=0; while [ "$(awk '{print int($1)}' /proc/loadavg)" -gt "${S2S_LOAD_MAX:-26}" ]; do t=$((t + 1)); [ $((t % 20)) = 1 ] && say "WAIT load"; sleep 30; done; }

one() {
  local s="$1" k="$2" n out rc; n=$(run_name "$s" "$k"); out="$OUT/$n.json"
  [ -s "$out" ] && { say "[seed $k] SKIP $n"; return; }
  wait_load; say "[seed $k] START $n"
  local common="--transfer_ckpt $(ck $SRC $s $k) --transfer_source $(src_kind $s) --transfer_python $(src_python) --transfer_map $MAP --episodes ${S2S_EPISODES:-100} --seed 900 --spawn_jitter 0.1"
  if [ "$TGT" = il ]; then
    local lane; lane=$([ $((k % 2)) = 1 ] && echo A || echo B)
    FOREIGN_OK=0; wait_host "$(lane_gpu $lane)"
    # shellcheck disable=SC2086
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(lane_gpu $lane) OMNI_KIT_ACCEPT_EULA=YES UAV_ROOT=$UAVROOT PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false \
      flock "$K/card_$([ -n "${S2S_ONE:-}" ] && echo one || lane_gpu $lane).lock" setsid -w timeout --kill-after=60 5400 taskset -c "$(lane_cpus_cf $lane)" "$ILPY" "$HUB_T/eval_v6_isaac_sb3.py" --task "$(task_of $s)" --algo ppo --ckpt "$(donor $s $k)" \
      $common --transfer_scenario "$s" --transfer_harness "$HARNESS" --transfer_uav_root "$(src_root)" --out "$out.tmp" > "$LOGS/$n.log" 2>&1 < /dev/null
  else
    local envs py extra=""
    case "$TGT" in
      gpb) envs="UAV_ROOT=$UAVROOT CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1"; py="$GPBPY" ;;
      fm)  envs="UAV_ROOT=$UAVROOT CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $(fm_env)"; py="$FMPY" ;;
      cf)  envs="UAV_ROOT=$CFROOT CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 SCIPY_ARRAY_API=1 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false"; py="$CFPY"; extra="--physics_variant cf_motor" ;;
    esac
    # shellcheck disable=SC2086
    env $envs setsid -w timeout --kill-after=60 5400 taskset -c "$(cpus $k)" "$py" "$HUB_T/ablation_eval.py" --sim "$TGT" --scenario "$s" --algo ppo --ckpt "$(donor $s $k)" $(rm_flag $s) $extra \
      $common --transfer_harness "$HARNESS" --transfer_uav_root "$(src_root)" --out "$out.tmp" > "$LOGS/$n.log" 2>&1 < /dev/null
  fi
  rc=$?
  if [ -s "$out.tmp" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(1 if d.get('error') else 0)" "$out.tmp"; then mv "$out.tmp" "$out"; say "[seed $k] DONE $n rc=$rc"; else say "[seed $k] FAILED $n rc=$rc (see $LOGS/$n.log)"; fi
}
worker() { local k="$1" s; for s in $SCENARIOS; do grep -q "^$s $k PASS" "$REC_P" 2>/dev/null && one "$s" "$k"; done; }
case "$MODE" in
  dry) (cd "$HUB_T" && sha256sum -c --quiet HUB_SHA256SUMS) || { say "REFUSE: hub differs"; exit 1; }
       for k in $SEEDS; do echo "seed $k: $(for s in $SCENARIOS; do grep -q "^$s $k PASS" "$REC_P" 2>/dev/null && echo -n "$s "; done)"; done; say "DRY $NAME: nothing started" ;;
  smoke) mkdir -p "$OUT" "$LOGS"; one "${3:?scenario}" "${4:?seed}"; python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print({k:d.get(k) for k in ('reach_success_rate','completion_rate','track_success_rate_gated','mean_ep_len','error')})" "$OUT/$(run_name "$3" "$4").json" ;;
  lane) worker "${3:?seed}" ;;
  run) (cd "$HUB_T" && sha256sum -c --quiet HUB_SHA256SUMS) || { say "REFUSE: hub differs"; exit 1; }
       if [ "$SRC" = ilm ]; then for sc in $SCENARIOS; do for k in $SEEDS; do h=$(sha256sum "$(ck ilm $sc $k)" | cut -c1-64); grep -q "$h" "$H/il_mu/SHA256SUMS_host_A" || { say "REFUSE: il_mu $sc s$k sha256 not in SHA256SUMS_host_A"; exit 1; }; done; done; fi
       [ -f "$REC_P" ] || { say "REFUSE: no $REC_P"; exit 1; }
       [ ! -e "$K/pool_$NAME.pgid" ] || { say "REFUSE: pool exists"; exit 1; }
       mkdir -p "$OUT" "$LOGS"
       { echo '#!/bin/bash'; echo "ps -o pgid= -p \$\$ | tr -d ' ' > \"$K/pool_$NAME.pgid.tmp\" && mv \"$K/pool_$NAME.pgid.tmp\" \"$K/pool_$NAME.pgid\""; echo "export S2S_HOME=\"$H\""
         for k in $SEEDS; do echo "bash \"$HERE/s2s_cfpairs.sh\" $PAIR lane $k < /dev/null &"; echo "sleep 5"; done; echo wait; echo "echo \"POOL $NAME COMPLETE \$(date '+%F %T %z')\""; } > "$K/pool_$NAME.sh"
       setsid nohup bash "$K/pool_$NAME.sh" > "$K/pool_$NAME.log" 2>&1 < /dev/null &
       sleep 3; say "pool $NAME started, pgid $(cat "$K/pool_$NAME.pgid"); log $K/pool_$NAME.log" ;;
esac
