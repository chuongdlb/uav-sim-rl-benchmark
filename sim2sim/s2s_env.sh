# sim2sim Tier 1 (gpb -> IsaacLab matrix plant) on host_A: paths, lanes, the wait-never-kill guard. Sourced, never executed.
H="${S2S_HOME:-$HOME}"
K="$H/s2s"; HUB="$K/hub"; OUT="$K/eval"; LOGS="$K/logs"; PGD="$K/pgid"; REC="$K/records"
UAVROOT="$H/uav_v6"
GPBPY="$UAVROOT/DRL-Drones/.venv/bin/python"
ILPY="$H/source/il6-venv/bin/python"
HARNESS="$UAVROOT/experiments/multiseed_campaign"
SCENARIOS="S1 S2 S4"; SEEDS="1 2 3 4 5"
CHANNEL_MAP="3,2,1,0"         # data/step0/channel_map_gpb_to_il.json (find_channel_map on the measured mixers)
lane_gpu() { case "$1" in A) echo 0 ;; B) echo 1 ;; esac; }
lane_cpus() { case "$1" in A) echo "8-15,16-19" ;; B) echo "20-27,0-3" ;; esac; }
task_of() { case "$1" in S3) echo Isaac-Uav-S3-Figure8-v0 ;; S1) echo Isaac-Uav-S1-Waypoint-v0 ;; S2) echo Isaac-Uav-S2-RandomWaypoint-v0 ;; S4) echo Isaac-Uav-S4-GateRacing-v0 ;; esac; }
gpb_ckpt() { if [ "$1" = S4 ]; then echo "$H/course_arm/arm/gpb_S4_ppo_s$2/final_model.zip"; else echo "$H/v6_gpb_ppo_reunify/gpb_$1_ppo_s$2/final_model.zip"; fi; }
il_donor() { if [ "$1" = S4 ]; then echo "$H/il_ladder_src/course_arm/arm/il_S4_ppo_s1/final_model.zip"; else echo "$H/v6_il_ppo128/il_$1_ppo_s1/final_model.zip"; fi; }
run_name() { echo "gpb_${1}_ppo_s${2}__ilmatrix"; }
say() { echo "$(date '+%F %T %z') $*"; }
# wait (never kill) while any process uses the lane's card at the time its evaluation would start (the lane runs one evaluation at a time, so any process is foreign), or the box is busy
wait_host() {
  local gpu="$1" tries=0
  while :; do
    local foreign load
    foreign=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    load=$(awk '{print int($1)}' /proc/loadavg)
    if [ "$foreign" -eq "$FOREIGN_OK" ] && [ "$load" -le "${S2S_LOAD_MAX:-20}" ]; then return 0; fi
    tries=$((tries + 1)); [ $((tries % 20)) = 1 ] && say "WAIT card $gpu: $foreign compute processes on the box (allowed $FOREIGN_OK), load $load"
    sleep 30
  done
}
