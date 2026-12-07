# S1 / S2 scripted reward check: pre-registration (r71 item A)

**Written 2026-11-06 by runner on branch `r71-runner`, before any run of this kit.** Requested by maintainer for r71; answers the two blind peer reviews of main @ 559b9138 (both "major revision"):
the S1/S2 harmonized reward was never checked with scripted policies, and the hold termination (an episode ends once the vehicle has held
within 0.5 m at low speed and body rate, on every stack but IsaacLab) may pay a hovering-near policy more than one that completes. This
file is append-only once the commit that adds it lands. No training, CPU only (CPUs 20-27), nothing written to the plant or to resultsV3,
no paper edit.

## 1. Question

Does the harmonized reward (Eq. 1, the matrix cell's own reward mode) pay a scripted policy that **completes** S1 / S2 more than one that
**hovers near** the goal (inside the 0.5 m Reach headline, outside the 0.3 m completion) or **does nothing**, under each stack's own native
termination? Same instrument and reading rules as the S4-S8 check (`probes/align_v6`, gates.md 9cee937), extended to the two waypoint
scenarios, on the three stacks that check used (gym-pybullet, CrazyFlow, Flightmare).

## 2. What the plant does (read from the v6 sources on host_A, 2026-11-06, before any run)

- **Reward** (`ablation_train.HarmonizedReward`, every stack): per step `-0.3 d/D + 5 clip(dn_prev - dn, +-2) - 0.3 |dz|/D - 8 tilt - 0.05 speed
  + 1 + 10 [d < 0.5] + 5 [d < 0.2]`, and `-30` when the episode ends (terminated or truncated) with `d > 0.5`; `D` = the spawn distance
  (`dnorm`, the reward mode of all six matrix cells). Note `+1` per step alive and `+10` / `+5` per step inside 0.5 / 0.2 m.
- **Native hold termination** (gpb `WaypointHoverPPO_env` / `RandomWaypointPPO_env`, cf `static_waypoint` / `random_waypoint`, fm
  `static_waypoint` / `random_waypoint`): the counter grows each step the drone is within `WAYPOINT_RADIUS` 0.5 m with speed below 0.4 m/s and
  body rate below 0.8 rad/s, and the episode ends when it reaches 1.0 s (S1) or 1.5 s (S2) of steps; it decays outside. Horizon 20 s.
  So a **near-hover at 0.4 m ends the episode through the native rule as a complete does**; the two differ in the +5 term (d < 0.2) and in how
  fast they arrive, and a policy that stays inside 0.5 m **without** satisfying the speed or body-rate test never terminates and collects
  the per-step reward to the horizon.
- **The evaluator** (`ablation_eval`): Reach = episode minimum distance < 0.5 m (the headline); completion = the longest run of steps below
  0.3 m >= 1.0 s (`HOVER_DIST`, `HOVER_HOLD_S`).
- **The matrix cells** (resultsV3 at 559b9138; `cells.json`): all six are PPO seed 1, `dnorm`, spawn jitter 0.1, Reach 100 %. The replay
  returns of three of them (mean episode length 99 to 601 steps, mean return 613 to 8,450) already show that the learned policies end their
  episodes very differently: this check measures what the reward pays, not what these policies do.

## 3. Design

Cells: gym-pybullet, CrazyFlow, Flightmare x S1 (fixed goal) and S2 (random goal), built exactly as `ablation_eval` builds them
(`ablation_train.build_env`, the matrix cell's `meta.json` flags, spawn jitter 0.1, eval seed 900, `--harness ~/uav/experiments/multiseed_campaign`,
`UAV_ROOT=~/uav_v6`, the cell's `dnorm` reward). **100 episodes per payload** at eval seed 900, so the episodes draw the goals and spawn
jitters the matrix's evaluation drew. Controllers, calibration and launch conditions are `align_v6`'s, **imported, not copied**
(`RotorGeo` for gpb and fm, `CfAtt` for cf, `RoutePilot`; `run_one.sh` as `align_v6/run_one.sh`).

| mode (tag) | role | policy |
|---|---|---|
| `null` | null | the zero action from the spawn |
| `reach`, `reach_mid`, `reach_fast` | solver | straight line to the goal, then hold at the goal until the native rule ends the episode, or to 20 s; `reach_mid` = `--L 0.95 --kp 2.3 --kd 1.75`, `reach_fast` = `--L 1.1 --kp 2.6 --kd 1.7` (align_v6's mid and FAST gains without the gate carrot) |
| `near_hover`, `near_hover_mid`, `near_hover_fast` | camp | straight line to the point 0.40 m short of the goal on the spawn-to-goal line, then hold there (`--hover_r 0.40`; refused unless 0.3 < r < 0.5) |
| `replay` | replay | the matrix cell's seed-1 final model, as context only |

No "crash early" mode: the S4-S8 check had none. The per-term decomposition of every step must reconcile with the wrapper's reward to
exactly 0.0, or the payload is VOID and excluded.

## 4. Reading rule (align_v6 rules 1-3, unchanged; `summarize_s12.py` applies `align_v6/summarize.stack_reading`)

1. **Solver validity.** The best solver variant must meet the evaluator's completion predicate (0.3 m held 1.0 s, `pred`) in at least 50
   of 100 episodes, else the cell is SOLVER-INVALID (no verdict).
2. **Structure.** The solver is the valid variant with the highest success-episode mean return. The best camp is the camp variant with the
   highest mean return. **ANTI-ALIGNED** if best camp mean - solver success mean > max(sd of the best camp, sd of the solver success
   returns). **ALIGNED** if the solver success mean exceeds every camp's and the null's mean by more than the larger of the two sds.
   Otherwise **UNRESOLVED**.
3. **Exploitation (ANTI-ALIGNED only).** replay mean / best-camp mean >= 0.85 -> ACTIVE, else LATENT.
4. **Consequence over the six cells.** Any ACTIVE: a fix is proposed (the PI decides). LATENT only: disclose. ALIGNED on every cell: keep the reward.
   Anything else: not decided by the rule; the cells are named.

**Reported beside the rule, not part of it:** per payload the undiscounted return per episode (mean, sd), episode length, Reach %, completion %,
native-termination %, terminal reasons, the per-term split; the **ratios** complete / near-hover and complete / do-nothing on mean return (for
the rule's solver on its success-episode mean, and for each solver variant on all episodes); and the **replay row** with replay / best scripted.
The replay row is context: a learned policy that lingers inside the band without ever satisfying the native hold earns per-step reward to the
horizon, which no scripted policy of this table does, and this kit does not register a scripted policy of that kind.

## 5. What this check cannot show

- It measures what the reward pays two scripted policies per stack, not what training finds; the replay row shows one learned policy.
- A near-hover that satisfies the native hold rule ends the episode like a complete; a **non-terminating hover** (inside 0.5 m but moving faster
  than 0.4 m/s or turning faster than 0.8 rad/s) is **not** among the registered policies. If the maintainer wants it, it is a separate, pre-registered addition.
- IsaacLab (no hold termination) and ProjectAirSim are not covered: the existing probe code does not support them cheaply (IsaacLab needs a GPU
  harness; ProjectAirSim needs its own server).
- Two scenarios, three stacks, one seed-900 draw of 100 episodes.

## A1. Addendum, after a 5-episode tooling smoke on gym-pybullet S1 and before any registered run (2026-11-06)

The smoke (all modes, 5 episodes, CPUs 20-21, payloads in `smoke/`, not part of any result) showed: `reach` at default gains completed in 1 of 5
episodes (it enters the 0.5 m native radius slowly and the native rule ends the episode before 1.0 s below 0.3 m has accrued), `reach_fast` in
5 of 5; and `near_hover_fast` overshot to a 0.20 m minimum distance and completed in 5 of 5, so it was not a near-hover. Two changes, both
fixed here before any registered run: (a) the `*_mid` variants are added; (b) **camp validity**: a camp variant whose completion exceeds 10 of
100 episodes is **not a camp**; it is printed, excluded from rule 2 and from the ratios' "best valid camp", and named in the report. Rules 1-4
are otherwise unchanged. The smoke also showed the gym-pybullet S1 replay policy earning a mean return of about 4,400 over about 400 steps
against 660-860 for the scripted solvers; that is the context the replay row is there to show.

## A2. Addendum: a scripted non-terminating hover (requested by the maintainer after the A result; written before any A2 run, 2026-11-06)

**Why.** The A result's replay row showed the matrix's own fm S1, fm S2 and gpb S2 policies earning 6.8 to 9.7 times the best registered scripted return by
staying inside the 0.5 m band for the whole 20 s without ever satisfying the native hold. Section 5 said no scripted policy of that kind was registered. A2 registers two.

**Policies (new camp roles; the A1 policies, payloads and reading are untouched).** Both fly the straight line of `reach` / `near_hover` to their hold point and
then hold there while **spinning in yaw at 1.5 rad/s** (`--spin_rate 1.5`), which keeps the body rate above the native hold's 0.8 rad/s limit so the hold counter never
accrues and the episode runs to the 20 s horizon; position, tilt and thrust are the unchanged controllers'. Yaw is the one degree of freedom the hold test reads and the
reward does not (the reward reads distance, altitude error, tilt and speed).
- `spin_goal` (variant i, within 0.3 m): hold point = the goal. Must sit within 0.3 m of the goal for at least 1.0 s in at least half the episodes.
- `spin_near` (variant ii, between 0.3 and 0.5 m): hold point 0.40 m short of the goal on the spawn-to-goal line, as `near_hover`. Must complete (0.3 m held 1.0 s) in at most 10 of 100 episodes.
- gym-pybullet and Flightmare: `RotorGeo` with its yaw reference advanced by the spin rate each step. CrazyFlow: `CfAtt` with its yaw setpoint advanced by the spin rate and wrapped to the action range. Tags `spin_goal` and `spin_near`, default gains (`--L 0.8 --kp 2.0 --kd 1.8`), 100 episodes, same harness, seed 900, jitter 0.1, same six cells.

**Validity (fixed now).** A spin variant counts only if the native hold ended at most 10 of 100 of its episodes (`term%` <= 10), it is not VOID, and its own placement condition above holds. A variant that is not valid is printed and excluded.

**Reading.** Rule 2 and 3 of section 4 recomputed with the valid spin variants added to the camps, as a second reading (`A2 reading`) beside the unchanged A1 reading: ANTI-ALIGNED if the best camp's mean
return minus the rule's solver success mean exceeds the larger of their sds; exploitation by the replay ratio of 0.85. Reported for each spin variant: mean return, its ratio to the rule's solver (success mean) and to doing nothing, Reach %, completion %, episode length, terminal reasons.
No other change; cf S1 stays SOLVER-INVALID and marked.
