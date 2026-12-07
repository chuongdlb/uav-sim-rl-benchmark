#!/bin/bash
# diagnostic runs on P-cores 0-9 (two CPUs per seed); usage: diag_run.sh
H=$HOME; K=$H/s2s; UR=$H/uav_gpblin; OUT=$K/eval_diag_lin; LOGS=$K/logs_diag_lin; mkdir -p $OUT $LOGS
GPBPY=$H/uav_v6/DRL-Drones/.venv/bin/python; ILPY=$H/source/il6-venv/bin/python
for k in 1 2 3 4 5; do
  cpus="$(( (k-1)*2 ))-$(( (k-1)*2+1 ))"
  ( UAV_ROOT=$UR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c $cpus $GPBPY $K/hub2/ablation_eval.py --sim gpb --scenario S4 --algo ppo --ckpt $H/course_arm/arm/gpb_S4_ppo_s$k/final_model.zip --reward_mode course --spawn_jitter 0.1 --episodes 100 --seed 900 --transfer_ckpt $H/ifc/runs/il_S4_ppo_s${k}_r/final_model.zip --transfer_python $ILPY --transfer_map 3,2,1,0 --out $OUT/ilr2gpblin_S4_s$k.json > $LOGS/ilr2gpblin_S4_s$k.log 2>&1
    UAV_ROOT=$UR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c $cpus $GPBPY $K/hub2/ablation_eval.py --sim gpb --scenario S4 --algo ppo --ckpt $H/course_arm/arm/gpb_S4_ppo_s$k/final_model.zip --reward_mode course --spawn_jitter 0.1 --episodes 100 --seed 900 --out $OUT/gpb2gpblin_S4_s$k.json > $LOGS/gpb2gpblin_S4_s$k.log 2>&1 ) &
done
wait
echo DIAG_COMPLETE
