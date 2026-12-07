# E2 pre-registration: contact under one clearance threshold, S5, S6, S7

Written Sat 2026-10-10 09:42 +0700 by v6-train, on the PI's go ("run E2 first on host_A", 2026-10-10), BEFORE any E2 rollout exists. For the auditor's audit.
Option E2 of `docs/specs/2026-10-09-simulator-scoring-design.md`. Nothing here changes a manuscript number; what goes into the paper
is the PI's decision after the gate and the analysis.

## 1. Question and the claim it can support

The stored contact fields cannot be compared across stacks: the native thresholds are 0 / 0 / 0.22 / 0.15 m (CrazyFlow, Flightmare,
gym-pybullet, IsaacLab), Flightmare folds obstacle contact into `crash`, and IsaacLab keeps no counter on S7. E2 measures ONE quantity on
all four stacks, the minimum clearance of every episode from the canonical formula (`training/common/ablation_train.py`, `min_clearance`),
and applies one threshold to it. The claim it can support is the one the spec states: **contact of policies trained under one clearance
term**. Termination on contact still differs (IsaacLab ends an S5/S6 episode at the third contact), so it is not "which simulator is safer".

## 2. Rows

The 120 finals of the E1 manifest on S5 (harmonized arm: 40) and S6 and S7 (course arm: 40 each), four stacks, PPO and TD3, five seeds. By
evaluator: cpu_harm 30, course_ppo 15, course_td3 15, course_ppo_s7nc 15, course_td3_s7nc 15 (CPU: 90, on CPUs 20-27); il_harm 10,
il_course 20 (IsaacLab: 30, GPU 1, one at a time). S8 has no clearance on any stack and is not in E2.

## 3. What is measured, and how the evaluators change

The stored payloads keep only the mean over episodes of each episode's minimum clearance, so the per-episode minima need a new rollout:
the E1 seed-900 rollout, checkpoint for checkpoint, through an E2 copy of the same evaluator. `make_e2_evaluators.py` builds the copies
from the seven pinned originals by exact-anchor insertion (it refuses a missing, duplicated or already-patched anchor) and writes
`patches.diff`; nothing is removed or reordered.

- **CPU stacks (5 evaluators, +1 line each):** `min_clearance_per_episode=[float(x) for x in ep_clears]` after `mean_min_clearance`. The
  list `ep_clears` already exists; it is built from the env's own per-step `harm_clearance`, which is the canonical formula.
- **IsaacLab (2 evaluators, +30 lines each, plus `e2_clearance.py`):** the evaluator reads no clearance today. A wrapper around the env's
  `_get_rewards` (installed before `gym.make`, outermost) calls `e2_clearance.record` after the native reward and before the reset, so
  the reading is of the state that ended the step. `record` reads state and writes two private attributes; the rollout loop keeps a per-env
  running minimum while the env is still in its first episode. `canonical_clearance` is numpy, tested against `ablation_train.min_clearance` on
  random geometry for S5, S6 and S7 (`test_e2_clearance.py`). S5/S6: XY distance to the cylinder surface. S7: the 3-D band formula
  (IsaacLab keeps each obstacle's z range, not a type label; a range starting at 2 m or more is hanging, ending at 2 m or less a stump,
  else tall: exactly the `ZB` table the evaluator itself writes for the fixed maze). IsaacLab's own S7 predicate is a different one (a
  0.5 m vertical cliff to "clear"); E2 does not use it.
- Evaluator copies live in `~/uav_e1/e2/harness/<family>/`; every other `*.py` of the original directory is a symlink, so bare sibling
  imports resolve to the very files the original run used. `PYTHONDONTWRITEBYTECODE=1`. Originals, siblings, copies and tools are hashed
  in `~/uav_e1/e2/pins_e2.json` and re-checked before every run.

## 4. The gate (per row; all must hold)

1. Every field of E1's `gate900` output for the row is reproduced bit for bit (no float tolerance, IsaacLab included: GPU 1 reproduced
   itself 6/6), `scorer` aside, which must equal the E2 copy's pinned sha256.
2. The payload adds exactly `min_clearance_per_episode` (CPU) or that plus `e2_checks` (IsaacLab), nothing else.
3. The list has one finite minimum per episode (100); on CPU its mean equals `mean_min_clearance` to 1e-9.
4. IsaacLab S5/S6: the env's own contact counter agrees with the env's own clearance in every episode (`native_contact_mismatch_episodes`
   = 0), and the canonical value equals the env's `min_clr` to 1e-4 (`env_clearance_max_abs_diff`). S7 keeps no counter: both checks null.

A row that fails is excluded from the analysis and listed. **Stop rule:** any CPU row failing 1 or 2, or any IsaacLab row failing 1, 2 or 4,
stops E2 for that family; I report the defects to the auditor and change nothing without an audited amendment. No analysis runs on a family
that has not passed in full.

## 5. Threshold rule (fixed now)

An episode is a **contact at threshold tau** iff its minimum clearance is strictly below tau. The clearance is measured from the vehicle
centre to the obstacle surface, so tau is a margin, not a body size.

- **Primary tau = 0.15 m.** The middle of the three native thresholds, and the one IsaacLab trains and terminates under.
- **Sensitivity tau = 0 m** (centre on or inside the obstacle; the native value of CrazyFlow and Flightmare) **and tau = 0.22 m** (gym-pybullet's).
- All three are computed from the same minima; none is chosen after the data.

## 6. Analysis (after the gate, own audit of `e2_analyze.py` first)

Per cell (stack, scenario, algorithm): contact rate per seed (percentage of the 100 episodes) at each tau; five-seed mean and population
std. Per scenario and algorithm: the order of the four stacks, **lower contact ahead**, by the same rule as Table 5a (exact permutation
test of the five per-seed rates, p < 0.05 and at least 10 points; layers, "none detected", dagger), at each tau. Reported statements, and
only these: (a) at tau = 0.15 which pairs are separated; (b) whether the order is the same at 0 and 0.22 (if not, "threshold-dependent"
and nothing stronger). Descriptive consistency note, not a gate: contact at the stack's own native tau against its stored
`collision_rate_explicit`. Output: a supplement table.

## 7. Operations

Slice: CPUs 20-27 at nice 10 and GPU 1 only, RAM under 12 GB, outputs under `~/uav_e1/e2gate900/`. IsaacLab rows wait for an idle GPU 1
before each eval (peer session's Kit context counts) and never share it. 60 minutes' notice to v6-airsim before the window; the launcher
refuses if a Blocks or `--sim pas` process has a CPU in 20-27. Stop only by the recorded process group (`e2_run.py stop`). Off-limits:
~/pas, ~/uav_pas, ports 8900-11000, ~/uavdt_runs, ~/uavdt_artifacts. Expected compute: CPU rows about 1.3 min each on average (E1
`gate900`), IsaacLab about 1 to 2 hours in all; sequence: audit, a four-row pilot (cpu_harm gpb_S5_ppo_s1, course_td3_s7nc cf_S7_td3_s1,
il_harm il_S5_ppo_s1, il_course il_S7_td3_s1), then the full 120.

## 8. Not tested here

Termination semantics, spawn jitter above 0.1, observation noise, other seeds (the eval seed stays 900; E1 measured the eval-seed effect
on headlines, not on contact). A contact order at tau = 0.15 says nothing about a body-size contact.
