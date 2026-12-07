#!/bin/bash
# Amendment D of the pas decision-2 admission (the auditor, pre-registered 2026-10-10; analysis/inputs/pas/spread_results/
# README.md). Used only if all admission checkpoints are saturated (headline <= 5 or >= 95).
#   setsid nohup env OUT=~/uav_pas/runs/pas_pilot_spread_D bash training/pas/pas_amendment_d.sh > LOG 2>&1 < /dev/null &
# SC (default S1, the pilot's) names the scenario of RUN; with SC unset every call below is the audited S1 call. (2026-10-11: SC added
# for the S5 admission.)
#   SC=S5 RUN=pas_S5_ppo_s1 SRC=~/uav_pas/runs/pas_s5 OUT=~/uav_pas/runs/pas_s5_spread_D bash training/pas/pas_amendment_d.sh
# GATED METRICS (the auditor ruling 2026-10-11): S1 S2 S5 reach_success_rate; S4 S6 completion_rate AND reach_success_rate; S7
# completion_rate_nocontact AND reach_success_rate; S8 catch_success_rate. S3 and anything else is REFUSED. A checkpoint is saturated on a
# metric when the MEDIAN of its 5 decision-2 repeats is <= 5 or >= 95; D triggers for a metric when BOTH checkpoints (final and best) are.
#   SPREAD=<decision-2 spread dir>   asks pas_metric_spread.py triggers which metrics triggered for RUN (REFUSE if none, or not evaluable)
#   METRICS="m1 m2"                  optional with SPREAD: it must EQUAL the triggered set (a triggered metric is never left unsearched);
#                                    without SPREAD only S1 S2 S5 may use it (their one gated metric)
# LEGACY = S1 S2 S5 with neither SPREAD nor METRICS: the audited path (reach_success_rate; spread_summary.py rules it; no helper call).
# Every other path needs SPREAD (S4 S6 S7 S8 always), the helper file deployed, and rules EVERY chosen metric, headline included, through
# pas_metric_spread.py spread (exit 1 + STOP on a FAIL or INCOMPLETE); spread_summary.txt is then informational. The ladder is scored ONCE per rung and every metric is read
# from the same payload. Each metric's first rung in [20, 80] is chosen; each distinct chosen rung gets 5 fresh repeats (one set serves
# every metric that chose it). A metric with no qualifying rung is reported as NO QUALIFIER. Reward mode: absclip on S3/S8, else dnorm.
# 1. Ladder search: the 20 periodic checkpoints of RUN (default pas_<SC>_ppo_s1) in STEP order, ONE seed-900 score each (100
#    episodes, jitter 0.1, reward mode RM), through the shared one-server eval slot; stop at the FIRST rung at which EVERY searched
#    metric has had its first value in [20, 80] (one metric: its first such rung). Every ladder score is kept and listed.
# 2. Each chosen rung gets 5 FRESH repeats after selection (the auditor: reusing the ladder score would condition one of the
#    five on landing in [20, 80]); the ladder score is reported on its own line, never as a repeat.
# 3. The 5 repeats are ruled with the same 3.0-point gate (n = 5): by spread_summary.py on the LEGACY path, by pas_metric_spread.py
#    spread for every chosen metric (headline included) otherwise.
# If no ladder checkpoint qualifies, that is reported and nothing else runs.
set -u
SRC="$(realpath -m "${SRC:-$HOME/uav_pas/runs/pas_pilot}")"
SC="${SC:-S1}"
gated_of() {   # scenario -> its gated metrics (the first is the scenario headline spread_summary.py rules on); mirrors pas_metric_spread.py GATED
  case "$1" in
    S1|S2|S5) echo "reach_success_rate" ;;
    S4|S6) echo "completion_rate reach_success_rate" ;;
    S7) echo "completion_rate_nocontact reach_success_rate" ;;
    S8) echo "catch_success_rate" ;;
    *) return 1 ;;
  esac
}
GATED=$(gated_of "$SC") || { echo "REFUSE: SC=$SC -- no audited gated-metric mapping (S1 S2 S4 S5 S6 S7 S8 only)"; exit 1; }
HEADLINE_M="${GATED%% *}"
case "$SC" in S3|S8) RM=absclip ;; *) RM=dnorm ;; esac   # the cell's reward mode, as in pas_rescore_spread.sh
RUN="${RUN:-pas_${SC}_ppo_s1}"
case "$RUN" in pas_${SC}_ppo_s[0-9]*) ;; *) echo "REFUSE: RUN=$RUN is not a $SC ppo run"; exit 1 ;; esac
ladder_list() {   # "<step> <path>" in NUMERIC step order (never sort the full path: it contains underscores)
  local f b s
  for f in "$SRC/$RUN/ckpt"/rl_*_steps.zip; do
    [ -e "$f" ] || continue
    b=${f##*/}; s=${b#rl_}; echo "${s%_steps.zip} $f"
  done | sort -n -k1,1
}
ladder_ok() {     # exactly 20 entries, strictly increasing steps
  ladder_list | awk 'BEGIN{prev=-1; n=0} {if ($1+0 <= prev) bad=1; prev=$1+0; n++} END{exit (bad || n != 20)}'
}
if [ "${1:-}" = "--list-only" ]; then ladder_list; ladder_ok && echo "LADDER OK (20, strictly increasing)" || echo "LADDER BAD"; exit 0; fi
HELPER="$HOME/uav_pas/analysis/inputs/pas/probes/pas_metric_spread.py"
LEGACY=0; case "$SC" in S1|S2|S5) [ -z "${METRICS:-}${SPREAD:-}" ] && LEGACY=1 ;; esac   # the audited 1c0a34c1 path
[ "$LEGACY" = 1 ] || [ -r "$HELPER" ] || { echo "REFUSE: $HELPER is not deployed (it rules the repeats on this path)"; exit 1; }
OUT="$(realpath -m "${OUT:?set OUT}")"
CPUS="${CPUS:-8-19}"
case ",$CPUS," in *,0-*|*,[0-7],*|*,[0-7]-*) echo "REFUSE: CPUS=$CPUS touches 0-7 (peer session)"; exit 1 ;; esac
taskset -cp "$CPUS" $$ >/dev/null
# metrics to search for; below the pin so the helper (a child) inherits CPUS; a refusal here creates no OUT and no pgid file
norm_set() {   # words -> the gated metrics among them, in gated order
  local g out=""
  for g in $GATED; do case " $1 " in *" $g "*) out="$out $g" ;; esac; done
  echo "${out# }"
}
set -f   # METRICS / the helper's TRIGGERED line are word-split below: no globbing
want="${METRICS:-}"
if [ -n "${SPREAD:-}" ]; then
  trig_out=$(python3 "$HELPER" triggers "$SPREAD" "$SC" "$RUN" 2>&1); trig_rc=$?
  echo "$trig_out"
  [ "$trig_rc" -eq 0 ] || { echo "REFUSE: pas_metric_spread.py triggers exited $trig_rc for SPREAD=$SPREAD RUN=$RUN (not evaluable)"; exit 1; }
  TRIG=$(printf '%s\n' "$trig_out" | sed -n 's/^TRIGGERED:[[:space:]]*//p' | tail -1)
  [ -n "$TRIG" ] || { echo "REFUSE: no gated metric of $SC triggered amendment D in SPREAD=$SPREAD for $RUN"; exit 1; }
  if [ -n "$want" ]; then
    for m in $want; do
      case " $GATED " in *" $m "*) ;; *) echo "REFUSE: METRICS entry $m is not a gated metric of $SC ($GATED)"; exit 1 ;; esac
    done
    [ "$(norm_set "$want")" = "$(norm_set "$TRIG")" ] || { echo "REFUSE: METRICS ($want) must equal the TRIGGERED set ($TRIG): a triggered metric is never left unsearched"; exit 1; }
  fi
  want="$TRIG"
elif [ "$LEGACY" = 1 ]; then
  want="$GATED"
else
  case "$SC" in S1|S2|S5) ;; *) echo "REFUSE: SC=$SC needs SPREAD (the decision-2 spread directory) to name the triggered metrics"; exit 1 ;; esac
  for m in $want; do
    case " $GATED " in *" $m "*) ;; *) echo "REFUSE: METRICS entry $m is not a gated metric of $SC ($GATED)"; exit 1 ;; esac
  done
fi
METRICS_L="$(norm_set "$want")"
[ -n "$METRICS_L" ] || { echo "REFUSE: no metric to search for"; exit 1; }
set +f
PGID_DIR="${PGID_DIR:-$HOME/uav_pas/runs/.pgids}"; mkdir -p "$PGID_DIR"
MY_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
[ "$MY_PGID" = "$$" ] || { echo "REFUSE: launch under setsid (pgid $MY_PGID != pid $$)"; exit 1; }
echo "amendment_d $0" > "$PGID_DIR/spread.$MY_PGID"
export UAV_ROOT="$HOME/uav_pas" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
MSC="$UAV_ROOT/training/common"; PY="$HOME/pas/venv/bin/python"; SRV="$UAV_ROOT/training/pas/pas_servers.py"
SLOT="$HOME/uav_pas/runs/.pas_eval_slot.lock"
mkdir -p "$OUT/servers" "$OUT/ladder"
exec 8>"$OUT/.d.lock"; flock -n 8 || { echo "REFUSE: another amendment-D run holds $OUT"; exit 1; }
CUR=""
trap '[ -n "$CUR" ] && "$PY" "$SRV" stop --dir "$CUR" >/dev/null 2>&1' EXIT
trap 'exit 143' TERM INT HUP
good() { [ -f "$1" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(1 if 'error' in d else 0)" "$1"; }
score() {   # ckpt out
  local ck="$1" o="$2" attempt
  for attempt in 1 2; do
    good "$o" && return 0
    [ -f "$o" ] && mv "$o" "$o.hollow.$(date +%s)"
    CUR="$OUT/servers/$(basename "${o%.json}")"
    "$PY" "$SRV" stop --dir "$CUR" >/dev/null 2>&1
    exec 9>"$SLOT"; flock 9
    if "$PY" "$SRV" start --dir "$CUR" --n 1 --base 9700 --cpus "$CPUS" >/dev/null; then
      ( source "$CUR/pas_env.sh"
        exec taskset -c "$CPUS" timeout 7200 "$PY" "$MSC/ablation_eval.py" --sim pas --scenario "$SC" --algo ppo \
          --ckpt "$ck" --reward_mode "$RM" --episodes 100 --seed 900 --spawn_jitter 0.1 --out "$o" ) > "${o%.json}.log" 2>&1 < /dev/null
    fi
    "$PY" "$SRV" stop --dir "$CUR" >/dev/null 2>&1; CUR=""
    flock -u 9; exec 9>&-
  done
  good "$o"
}
ladder_ok || { echo "REFUSE: ladder of $RUN is not 20 strictly increasing checkpoints:"; ladder_list; exit 1; }
metric_of() {   # payload metric -> its value; non-zero when missing, None, boolean or not a finite number
  python3 -c "import json,math,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2]); ok=isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v); print(v) if ok else sys.exit(1)" "$1" "$2"
}
label() { case "$1" in reach_success_rate) echo reach ;; *) echo "$1" ;; esac; }
found=""    # lines "<metric> <step> <ladder value>" for each metric's first rung in [20, 80]
have() { printf '%s' "$found" | awk -v m="$1" '$1 == m {f = 1} END {exit !f}'; }
nscored=0
while read -r step ck; do
  o="$OUT/ladder/$RUN.step$step.json"
  score "$ck" "$o" || { echo "ladder $step: no good payload after 2 attempts"; continue; }
  nscored=$((nscored + 1))
  line="ladder step $step"; rec=""
  for m in $METRICS_L; do
    h=$(metric_of "$o" "$m") || { echo "ladder $step: metric $m is missing, None or not a finite number in $o"; exit 1; }
    line="$line $(label "$m") $h"; rec="$rec$m $h"$'\n'
  done
  echo "$line $(date +%T)"
  while read -r m h; do
    [ -n "$m" ] || continue
    have "$m" && continue
    if python3 -c "import sys; h=float(sys.argv[1]); sys.exit(0 if 20.0 <= h <= 80.0 else 1)" "$h"; then found="$found$m $step $h"$'\n'; fi
  done <<< "$rec"
  all=1; for m in $METRICS_L; do have "$m" || all=0; done
  [ "$all" = 1 ] && break
done < <(ladder_list)
for m in $METRICS_L; do
  c=$(printf '%s' "$found" | awk -v m="$m" '$1 == m {print $2, $3; exit}')
  if [ -n "$c" ]; then
    if [ "$METRICS_L" = reach_success_rate ]; then
      echo "CHOSEN step ${c%% *} (first in [20, 80]); ladder score reach ${c#* } is reported, not a repeat"
    else
      echo "CHOSEN step ${c%% *} for $m (ladder score ${c#* } is reported, not a repeat)"
    fi
  elif [ "$nscored" = 20 ]; then
    echo "NO QUALIFIER for $m on $RUN: all 20 ladder rungs outside [20, 80]; the admission rests on the two checkpoints of $RUN (final and best), saturated on $m"
  else
    echo "NO QUALIFIER for $m on $RUN: only $nscored of 20 ladder rungs scored, none inside [20, 80]; the admission rests on the two checkpoints of $RUN (final and best), saturated on $m"
  fi
done
rungs=$(printf '%s' "$found" | awk '{print $2}' | sort -un)
[ -n "$rungs" ] || exit 0
nr=$(printf '%s\n' "$rungs" | wc -l | tr -d ' ')
for S in $rungs; do
  tag=""; [ "$nr" -gt 1 ] && tag=" (step $S)"
  for r in 1 2 3 4 5; do score "$SRC/$RUN/ckpt/rl_${S}_steps.zip" "$OUT/$RUN-step$S.ladder.r$r.json"; echo "repeat $r$tag $(date +%T)"; done
done
[ "$LEGACY" = 1 ] || echo "NOTE: on this path spread_summary.txt is informational (it rules the scenario headline on every rung); the ruling is metric_spread.txt and the exit status"
"$PY" "$UAV_ROOT/analysis/inputs/pas/probes/spread_summary.py" "$OUT" | tee "$OUT/spread_summary.txt"
# Off the audited path every chosen metric, headline included, is ruled by the helper (same 3.0-point gate) on the rung(s) chosen for it;
# spread_summary.py rules only the scenario headline, on every rung. The audited path (LEGACY) makes no helper call.
rc=0; first=1
for S in $rungs; do
  extra=""
  while read -r m s2 h; do
    [ -n "$m" ] && [ "$s2" = "$S" ] && { [ "$LEGACY" = 0 ] || [ "$m" != "$HEADLINE_M" ]; } && extra="$extra,$m"
  done <<< "$found"
  [ -n "$extra" ] || continue
  if [ "$first" = 1 ]; then : > "$OUT/metric_spread.txt"; first=0; fi
  python3 "$HELPER" spread "$OUT" --metrics "${extra#,}" --prefix "$RUN-step$S.ladder" | tee -a "$OUT/metric_spread.txt"
  prc=${PIPESTATUS[0]}
  [ "$prc" -eq 0 ] || { echo "STOP: the ${extra#,} repeats of step $S do not rule PASS (pas_metric_spread.py spread exited $prc: 1 = a spread above 3.0 points, 3 = incomplete or a metric missing); see $OUT/metric_spread.txt"; rc=1; }
done
exit $rc
