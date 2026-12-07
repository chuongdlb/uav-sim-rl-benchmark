# TD3 S1 diagnostic: pre-registration

Written 2026-10-23 by the authors for the independent audit, on the PI's choice of a small TD3 S1 diagnostic on host_A CPUs (relayed
by the coordinator). It is registered when committed, before any diagnostic flight, training step or score. Nothing here
changes a matrix cell: the matrix's TD3 S1 rows stay as reported, and the diagnostic is reported beside them. Whether and where it
enters the paper, and the final wording, are the PI's decision; section 8 fixes the wording proposed for each outcome.

## 1. Question

The blind referee (r31, concern M3 and question 4) notes that TD3 scores 0 on S1 on all five stacks under the shared recipe while it
tracks the S3 figure-8 at 97-100 on four, and asks whether a single nearby setting recovers S1. The paper currently says "not isolated
here" (main.tex, "By algorithm"). The diagnostic asks one thing: **on one CPU stack, does changing ONE setting of the shared TD3
recipe make S1 reachable?** The three settings are those the referee names and the PI chose: the learning rate, the exploration
noise, and the -30 episode-end penalty. The fourth candidate the referee lists, the dnorm distance term, is not tested (section 9).

## 2. What the code and the matrix runs already show (read before any run)

- **The -30 fires on truncation.** `training/common/ablation_train.py`, `HarmonizedReward.step`: `if (term or trunc) and d > 0.5:
  cr -= 30.0`, as its docstring states. Pinned by `training/common/tests/test_td3_diag_switches.py`
  (`test_the_minus_30_fires_on_a_truncated_far_end_under_the_default`).
- **On CrazyFlow S1 every -30 falls at a truncation.** Read in the pinned plant (`crazyflow_envs/static_waypoint.py`, sha256
  `957aee0e...`, one of the 23 files of `plant_9f074e60.sha256`; local copy `results/v6_plant_src_20260929/uav_v6`, all 12
  CrazyFlow modules equal to the pins): `_compute_terminated` is only the mission success (the hover counter reaches 30 steps, and it
  counts only inside the 0.5 m waypoint radius, so d <= 0.5 and no -30); `_compute_truncated` is out of bounds (|x| or |y| > 8 m,
  z < 0.05 m or > 5 m, combined tilt > 1.2 rad) or the 600-step limit. The switched runs record the split (meta
  `recipe_switches.live.train_n_end_far_terminated` / `_truncated`, and `precheck/ends.txt`): recorded, not gating.
- **SB3 bootstraps through every truncation** (DummyVecEnv sets `info["TimeLimit.truncated"]` for a truncation that is not a
  termination; the replay buffer's `handle_timeout_termination` defaults to True), so on CrazyFlow a crash is a -30 followed by a
  bootstrapped value, never a terminal. **The exploration noise is added in SB3's [-1, 1] action scale and also during the
  10,000-step warm-up**; CrazyFlow's action space is Box(-1, 1)^4, so sigma is in the env's own units. The noise therefore also
  perturbs the uniform warm-up samples, and SB3 clips the sum to [-1, 1]: the clipped share of warm-up action components is about 4%
  at sigma 0.1 and about 12% at sigma 0.3 (uniform U(-1, 1) plus N(0, sigma), 4 M draws). This is part of the registered `noise0.3`
  arm, not a separate change. These are statements about SB3
  2.9.0 (supplement: the CrazyFlow interpreter's version); `td3d_sb3_facts.py` reads them off the interpreter that trains, in the
  pre-check (recorded, not gating). If any reads otherwise, the explanatory sentence of this section is corrected by amendment before
  the result is read; the arms and the rule do not change.
- **The matrix runs' failure differs by stack** (100-episode final payloads `v6_stage11_eval/*_S1_td3_s{1,2,3}.json`, seeds 1-3):
  CrazyFlow mean minimum distance 5.2-6.3 m of 6.5 m and episodes of 433-596 steps; Flightmare 6.2-6.5 m and 577-593 steps (it parks
  near the spawn); gym-pybullet 6.4-6.5 m and 8-9 steps (it ends within a third of a second). One stack cannot speak for the others.

## 3. Design

- **Stack: CrazyFlow** (crazyflow 0.3.2, `~/uav/cf032-venv`, plant contract `9f074e60cb2508ea`). Per-run cost under the shared recipe
  (matrix metas, 5 M, seeds 1-5): CrazyFlow 27.6-30.6 h (45-50 transitions/s), Flightmare 13.3-22.1 h, gym-pybullet 17.7-21.5 h;
  Table S11 medians 32.2, 20.8 and 21.5 h. CrazyFlow is the most expensive per run (about 1.5x), and every stack shows the 0. Plants:
  CrazyFlow's matrix runs carry `9f074e60cb2508ea`, the hash whose 23 files B2 pinned (`plant_9f074e60.sha256`, a byte copy of B2's)
  and rebuilt on host_A on 2026-10-22; gym-pybullet's could also be reconstructed (the live `~/uav_v6` still stamps `a002390dd695eab4`
  for gym-pybullet S1 TD3, and a pin list can be written from the matrix metas); Flightmare's TD3 S1 runs trained at
  `10c828cc17e6b9aa` while its later cells carry `4bf95cdde2d7cdc5` (its tree has moved and no pin list exists). CrazyFlow is chosen
  because (a) it is the only stack with a measured full-length bit-for-bit repeat on host_A (B2: 20 of 20 as-shipped runs repeated their
  matrix runs over 5 M); (b) it is the strongest TD3 column (S3 97.6 final / 100 best, S4 97.2 / 99.8, S2 19.0 / 28.6), so a
  non-recovery there tells the most; (c) the PI chose it. A result on CrazyFlow is read for CrazyFlow only; its attitude-level action
  interface (referee M1) is part of what is tested.
- **Arms (one change each; nothing else differs):**

  | arm | the one change | hub flag (default = the shared recipe) |
  |---|---|---|
  | `lr3e-4` | TD3 learning rate 3e-4 (shared 1e-3), actor and critic (SB3 uses one rate) | `--td3_learning_rate 3e-4` |
  | `noise0.3` | Gaussian exploration noise sigma 0.3 per action dimension (shared 0.1), SB3's [-1, 1] scale, warm-up included | `--td3_action_noise 0.3` |
  | `noterm` | the harmonized reward without the -30 at an episode end (terminated or truncated) farther than 0.5 m from the goal | `--no_terminal_penalty` |

  sigma 0.3 is three times the shared value, matching the size of the learning-rate change (3.3x) and inside the range SB3 users
  run; target-policy smoothing (0.2, clip 0.5) and the policy delay (2) are unchanged. `noterm` removes the term outright, at both
  kinds of end, as the referee and the PI name it; a truncation-only variant is not run (section 9).
- **Held fixed** (each run's meta is checked against these by `td3d_record_check.py`): S1, reward `dnorm`, training spawn jitter 0.1,
  1 env, `--device cpu`, buffer 300,000, learning_starts 10,000, batch 256, tau 0.005, gamma 0.99, train_freq 1 step, gradient_steps
  1, net 256-256-128, evaluation every 15,000 steps over 10 episodes, plant `9f074e60cb2508ea`, crazyflow 0.3.2, physics_variant
  base, interpreter `~/uav/cf032-venv/bin/python`. Seeds 1, 2, 3 (the first three of the matrix's five), each run's own seed.
- **The switches** (`training/common/ablation_train.py`, commit 2675f58d): unset, each argument of the TD3 constructor and the -30
  line is the shared recipe's own expression; tests show the default reward is bit-identical to an independent copy of the reported
  formula, that main() hands TD3 the reported arguments, and that a default run's meta keeps its exact key set (checked against the
  835be57c hub under the same stub: equal value for value, timings aside). A switched run records `recipe_switches` in meta.json:
  what it asked for and what it flew, read back off SB3's learning rate and both optimizers, the noise object, and the reward
  wrapper's flag and -30 counters. The contract stamp cannot see the hub, so the meta record (not the hash) carries the arm; every arm
  must still carry the matrix hash.
- **Scoring** (`score_td3d.sh`): `training/common/ablation_eval.py`, unchanged, 100 episodes, eval seed 900, spawn jitter 0.1, the
  harmonized dnorm reward for EVERY arm (Reach does not depend on the reward; `mean_reward` is then on the matrix's reward for all).
  Every payload must carry `completion_metric hover_0.3m_1.0s` and its `completion_rate`, which is reported beside Reach.
  Each payload is judged by `td3d_record_check.py` when written.

## 4. Budget: 1.5 M transitions (reduced from 5 M), and the evidence for it

The diagnostic trains to 1,500,000 transitions. At the shared recipe's CrazyFlow rate (43-50 transitions/s) a run takes 8.3-9.7 h,
so 5 M would cost 28-32 h per run; the twelve runs on six CPUs are two waves either way: 56-64 h at 5 M against about 17-20 h at 1.5 M.

- **What had already been scored:** the SE ladder (2026-10-21) had scored the matrix runs at 0.5/1/2/3.5 M: Reach 0 on every seed
  and point, mean minimum distance 4.2-6.5 m; no 1.5 M checkpoint had been scored (`v6_se_ladder/cf_S1_td3_s{1..5}_*.json`,
  20 payloads, 100 episodes, eval seed 900, spawn jitter 0.1; checked 2026-10-23: Reach 0.0 and completion_rate 0.0 in all 20,
  mean minimum distance 4.19-6.48 m).

The matrix runs' own evaluation curves (`data/curves_matrix.txt`, `td3d_curves.py` over the sha-verified local mirror of their
`evaluations.npz`; returns are 10-episode means under the run's training reward):

- On all five CrazyFlow seeds the best single evaluation episode of the whole 5 M run (274-314 per run) was already reached by 1.5 M;
  nothing after 1.5 M exceeded it. The mean return peaks between 60,000 and 630,000 transitions on four seeds (2.01 M on seed 1, at
  265, with 219 by 1.5 M), stands at -207 to -745 at 1.5 M and ends at -515 to -1,175.
- For scale (not a criterion): the CrazyFlow PPO S1 seeds that reach the waypoint (reported Reach 100 on seeds 1 and 3) end episodes
  at 91-102 steps (the 1 s hold ends the episode) with returns of 486-5,145, and seed 1 passed a mean of 1,000 at 330,000
  transitions; PPO's whole 5 M budget is 195,312 gradient steps, TD3's 1.5 M is 1,490,000.
- A return alone cannot prove that no episode touched the waypoint (a reach followed by a crash can score below 300), so the control
  is measured, not assumed: section 5.

What the reduced budget costs: a change that would recover S1 only after 1.5 M is read here as not recovering. The lower learning
rate is the arm most exposed (smaller steps). Every sentence in section 8 states the budget.

## 5. The rule (verbatim; `td3d_readout.py` implements it)

- **Deciding checkpoint:** `ckpt/rl_1500000_steps.zip`, in every arm and in the control. (`final_model.zip` is that checkpoint plus
  one gradient step; the matrix runs, saved every 250,000 steps, hold exactly `rl_1500000_steps.zip`, so the same file name gives the
  same position in training on both sides.)
- **Control:** the shared recipe at the same checkpoint: three fresh `ctl` runs (no switch), seeds 1-3, trained in the same pool, on
  the same tree, CPUs and interpreter as the arms (12 runs in all). The matrix runs' own ladder checkpoints
  `~/v6_stage11/cf_S1_td3_s{1,2,3}/ckpt/rl_1500000_steps.zip` are a recorded cross-check: the pre-check scores them when all three
  exist, and when this tree also repeats the matrix run (G3) their Reach is quoted beside the fresh control and drives the D stop.
- **An arm RECOVERS** iff Reach >= 50 on at least 2 of its 3 seeds at the deciding checkpoint.
- **The control ATTAINS** iff Reach >= 50 on at least 2 of its 3 seeds at the deciding checkpoint.
- **Outcome classes:** D if the control attains (nothing is then read as a recovery); otherwise A if no arm recovers, B if exactly one
  does, C if two or three do. INCOMPLETE (no reading) if any arm or the control lacks one of seeds 1-3.
- **D can stop the diagnostic before any training:** when the ladder is present and repeated (G4) and 2 or more of its seeds attain,
  the pre-check writes `PRECHECK_STOP` and the launcher refuses (not expected: section 4). Otherwise D is read from the fresh control
  after the runs.
- **Best checkpoint** (each run's EvalCallback best over the 1.5 M run, scored the same way): reported beside, never deciding; the
  matrix ladder has no best at 1.5 M.
- **Descriptive only.** Three seeds per arm: the smallest attainable two-sided exact permutation p is 0.1, so no test is run and no
  ordering is claimed. Reported with the class: per-seed Reach, `completion_rate` (`hover_0.3m_1.0s`), the mean minimum distance,
  the mean episode length, and `terminated_rate` (on CrazyFlow S1 the share of episodes that ended in the env's 1 s hold).

## 6. Pre-check (`td3d_precheck.sh`; no 1.5 M run starts without `PRECHECK_PASS`)

Gates in order; the first failure writes `PRECHECK_FAIL` and stops.

- **G0 host and tree:** CPU model i7-14700K; the granted CPU list (`TD3D_CPUS`, no default) inside 8-13 and 20-27, no duplicates,
  at least 6; every granted CPU's hyperthread siblings granted too, read from `/sys/devices/system/cpu/cpu*/topology/
  thread_siblings_list` (on host_A 8/9, 10/11 and 12/13 are pairs that share no core with 0-7 or 14-15; recorded in `topology.txt`; an
  unreadable list fails); the code tree equal to its manifest; the 23 plant files equal to the pins; no other
  `.py/.urdf/.yaml/.toml/.so` in the tree; the interpreter's crazyflow 0.3.2; the CPUs free (no other process pinned onto them, none
  >= 10% busy over 5 s; B2's `b2_host_check.py`).
- **G1 the matrix runs:** `~/v6_stage11/cf_S1_td3_s{1,2,3}`: meta.json, final and best zips and evaluations.npz equal to
  `matrix_pins.sha256` (taken from the local mirror, itself sha-checked against host_A), and each meta the shared recipe at 5 M (no
  switch, the matrix hash and tree). Whether each 1.5 M ladder checkpoint is present is recorded with its sha256.
- **G2 smoke:** `ctl` and the three arms, seed 1, 60,000 transitions each on its own CPU, each 60 k checkpoint scored for 5 episodes;
  every meta and payload passes the record check (contract `9f074e60cb2508ea`, the tree, crazyflow 0.3.2 with a clean RECORD, the
  arm's ONE change read back off the live run, ctl with no switch record), and **each arm's evaluations.npz differs from ctl's** (a
  switch that changed nothing fails here).
- **G3 repeat (recorded):** ctl's smoke `evaluations.npz` against the matrix seed-1 run's first four evaluation points (15-60 k, i.e.
  50,000 gradient updates): IDENTICAL or DIFFERENT. The control is the three fresh ctl runs either way; G3 decides only whether G4
  applies. Never fails.
- **G4 (all three ladders present and G3 IDENTICAL):** the three ladder checkpoints, scored for 100 episodes while the smokes run,
  pass the record check (the matrix meta, the ladder path, this tree, the matrix hash). Two or more at Reach >= 50 ->
  `PRECHECK_STOP`, exit 3 (outcome D). D is therefore not expected: the SE ladder scored these runs at Reach 0 on every seed at 1 M
  and at 2 M (section 4). Otherwise their Reach is recorded (`ladder_reach`) as the cross-check of the fresh control.
- Recorded, never gating: the SB3 facts, the -30 counters of the switched smokes, the smoke steps/s and the projected wall time.

## 7. Execution

- **Host:** host_A, CPUs from the grant 8-13 and 20-27 only (0-7, 14-19 and both GPUs belong to other work). There is no default list:
  the GO names `TD3D_CPUS="8 9 10 11 12 13"` (three P-cores, both hyperthreads each), because the CrazyFlow motor-level kit has run on
  20-27 since 2026-10-23 20:57. One run per CPU (`taskset`), `nice 10`; the two runs on a hyperthread pair share one physical core.
  Every python that imports numpy or torch is pinned with `taskset`, record checks on the calling worker's own CPU; only the stdlib
  occupancy check runs unpinned (pinned, it would find itself on our CPUs).
- **Environment** of every python: `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, `OMP_PROC_BIND=false`, `JAX_PLATFORMS=cpu`,
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `SCIPY_ARRAY_API=1`, `PYTHONDONTWRITEBYTECODE=1`, `UAV_ROOT=~/uav_td3diag`.
- **Occupancy guard and heat rule** (physics PREREG A2.12): the pre-check and `launch_td3d.sh run|resume` refuse if any other user
  process is pinned onto the granted CPUs or any is >= 10% busy over 5 s. Before each run it starts, a worker waits, polling every
  60 s, while the CPU package is at 96 C or above (an unreadable temperature counts as hot) or MemAvailable is under 16 GiB; it never
  kills anything.
- **Trees:** `~/uav_td3diag` (the git archive of the GO commit's `DEPLOY_FILES`, deployed with `COPYFILE_DISABLE=1 tar
  --no-mac-metadata --no-xattrs`, plus the 23 pinned plant files from `~/uav_v6`); work dir `~/td3_diag`. Run names
  `cf_S1_td3_s{seed}_{arm}_td3d`. The matrix runs `~/v6_stage11` are read only.
- **Stop** only by the recorded process group (`~/td3_diag/pool.pgid`) or session, or `STOPNEW`; never by pattern.
- **Failures:** a run that fails is restarted once from step 0 under its own name (its partial directory moved to `runs_dead_*`;
  the hub refuses to resume a switched run). A second failure of the same run stops the diagnostic and goes to the PI. No reading
  with fewer than three seeds in any arm or the control.
- **Wall time:** 8.3-9.7 h per run at the shared recipe's 43-50 transitions/s (measured unpinned under many concurrent runs). On
  hyperthread pairs with both threads busy the per-run rate may be lower; the smoke runs four of the six CPUs at once and the
  pre-check prints the projection from the slowest smoke. Twelve runs on six CPUs are two waves: about 17-20 h at the matrix rate,
  up to about 26 h if the pairs cost 30%, plus the pre-check (about 35 min) and two 100-episode scores per run inside each worker
  (about 2 min each). RSS about 2 GB per run.

## 8. What goes into the paper under each outcome (proposed; the wording goes to the PI)

The matrix is unchanged under every outcome. The sentence replaces "Why TD3 under this recipe tracks the figure-8 but reaches no
fixed waypoint is not isolated here; ..." in main.tex ("By algorithm"); the supplement gets the per-seed table (both checkpoints) and
the curves evidence of section 4. Every sentence keeps the clause it replaces, "its S1 and S2 cells are results under the shared
recipe". Register: own re-runs "repeat", never "reproduce"; numbers "reported", never "published"; never "no effect". The texts
below are `td3d_readout.TEMPLATES` verbatim (LaTeX thin spaces shown as spaces); `{...}` are counts "k of 3", X/Y/Z the arms'
phrases (`DESC`), `{x_setting}` the changed setting (`SETTING`).

- **A (no arm recovers):** "A diagnostic on CrazyFlow (TD3, S1, three seeds per change, 1.5 M transitions) changed one setting of the shared recipe at a time: the learning rate to $3\times10^{-4}$, the exploration noise to $\sigma=0.3$, or the $-30$ episode-end penalty removed. No change attained S1 (Reach at least 50) on 2 of 3 seeds ({lr}, {noise} and {noterm} of 3 respectively, against {ctl} of 3 under the shared recipe at the same budget), so these single changes did not undo CrazyFlow's S1 zero at this budget; combinations of changes, longer budgets and the other stacks were not tested. TD3 is reported as run: its S1 and S2 cells are results under the shared recipe."
- **B (exactly one, X):** "A diagnostic on CrazyFlow (TD3, S1, three seeds per change, 1.5 M transitions) changed one setting of the shared recipe at a time: the learning rate to $3\times10^{-4}$, the exploration noise to $\sigma=0.3$, or the $-30$ episode-end penalty removed. With {x_desc}, TD3 attained S1 (Reach at least 50) on {x_n} of 3 seeds, against {ctl} of 3 under the shared recipe at the same budget; with either other change it did not ({y_n} and {z_n} of 3), so on CrazyFlow a single change of its {x_setting} was enough for TD3 to attain S1 at this budget. TD3 is reported as run: its S1 and S2 cells are results under the shared recipe."
- **C (two or three):** "A diagnostic on CrazyFlow (TD3, S1, three seeds per change, 1.5 M transitions) changed one setting of the shared recipe at a time: the learning rate to $3\times10^{-4}$, the exploration noise to $\sigma=0.3$, or the $-30$ episode-end penalty removed. With {rec_list}, TD3 attained S1 (Reach at least 50) on {rec_counts} of 3 seeds respectively, against {ctl} of 3 under the shared recipe at the same budget{rest}, so on CrazyFlow a single change of several settings was enough for TD3 to attain S1 at this budget. TD3 is reported as run: its S1 and S2 cells are results under the shared recipe." ({rest} is "; with Z it did not (k of 3)" when one change did not attain.)
- **D, stopped at the pre-check:** "Under the shared recipe, CrazyFlow TD3 already attained S1 (Reach at least 50) at 1.5 M transitions on {ctl} of 3 seeds and on none at 5 M, so on CrazyFlow the S1 zero at 5 M follows an attainment at 1.5 M (none at 1 M or 2 M in the SE ladder), rather than a waypoint never reached; the single-change diagnostic was therefore not run. TD3 is reported as run: its S1 and S2 cells are results under the shared recipe."
- **D, read after the runs:** "Under the shared recipe, CrazyFlow TD3 already attained S1 (Reach at least 50) at 1.5 M transitions on {ctl} of 3 seeds and on none at 5 M, so on CrazyFlow the S1 zero at 5 M follows an attainment at 1.5 M (none at 1 M or 2 M in the SE ladder), rather than a waypoint never reached; the three single changes ({lr}, {noise} and {noterm} of 3 seeds) are reported beside it and are not read as recoveries. TD3 is reported as run: its S1 and S2 cells are results under the shared recipe."
- **Under B or C** the referee's further request (re-run the TD3 matrix under a corrected recipe, or label the TD3 rows and drop TD3
  from the aggregate orderings) is a decision for the PI and is not taken here. **Never claimed** under any outcome: that a setting
  explains the zeros on another stack, on S2, S5 or S8, or at 5 M; an ordering of the three changes; a test result.

## 9. Known limits (stated before the run)

- One stack, one scenario, three seeds, 1.5 M transitions; descriptive only.
- One change at a time: interactions (e.g. a lower learning rate WITH larger noise) are not tested; neither is the dnorm distance
  term the referee also lists, nor a truncation-only removal of the -30.
- The control is three fresh runs on this tree. The matrix ladder at 1.5 M is the same training only if this tree repeats the
  matrix runs, which G3 checks over the first 60,000 transitions (50,000 updates), not over all 1.5 M; that is why it is a recorded
  cross-check and not the control. B2 found 20 of 20 CrazyFlow PPO runs repeated bit for bit over 5 M, on E-cores; this run is on
  P-core hyperthreads, and TD3 is checked here over the smoke window only.
- Reach counts a touch of the 0.5 m sphere; it does not require the hold (reported beside as `completion_rate`, hover within 0.3 m
  for 1 s, and `terminated_rate`).
- CrazyFlow's attitude-level interface (referee M1) is part of what is tested: a recovery on CrazyFlow does not transfer by itself to
  the motor-level stacks.

## 10. Timing and what was known

Registered before any diagnostic run, smoke or score. Known when it was written: the matrix's TD3 S1 cells (0 on every stack and
seed at both checkpoint rules), their final payloads and evaluation curves (sections 2 and 4), the S1 learning-rate arm (PPO only),
B2's result (repeat of the matrix CrazyFlow PPO runs, drag lever not supported), and the referee report. Also known: the SE ladder
(2026-10-21) had scored the matrix runs at 0.5/1/2/3.5 M: Reach 0 on every seed and point, mean minimum distance 4.2-6.5 m; no
1.5 M checkpoint had been scored (section 4).

## 11. Commits

- `2675f58d`: the hub switches (`training/common/ablation_train.py`) with `training/common/tests/test_td3_diag_switches.py`.
- `bfcfe874`: the kit (this directory) and the first text of this file.
- The audit fixes and the registration are listed in section 12.

## 12. Audit, registration and the GO commit (recorded 2026-10-23, before any diagnostic run, smoke or score)

- The independent audit of `bfcfe874` returned GO-with-fixes. The fixes to the code are `c6a7c96c`: CPUs named explicitly (no
  default) and the hyperthread-topology gate (R2); the registered sentences of section 8 (R3); the control always three fresh ctl
  runs, the matrix ladder a recorded cross-check that still drives the D stop (O1); completion_rate checked and folded (O3); the
  switched-run resume refusal moved before the resume renames (O4); record checks on the calling worker's own CPU (O5). Sections 2-11
  of this file were revised in the same pass (R1: the SE ladder's 0.5/1/2/3.5 M scores, verified from its 20 payloads; R2; R3; R4:
  the stack reasons; O1; O3; the warm-up clipping note). Nothing had run when any of it was written.
- **Registration and GO:** this file is registered by the commit that adds this section 12, and **that commit is the GO commit for
  deployment** (it contains `2675f58d`, `bfcfe874` and `c6a7c96c`). A descendant may be deployed only if it changes no file in
  `DEPLOY_FILES`. The one planned descendant pins `GO_COMMIT` and `SCORER_SHA` in `build_resultsv3_arm_td3_s1_diag.py` (a file of the
  deployed directory, used only on the Mac), so it is not deployed: the GO commit is.
- From this section on, the file is append-only: a later change is a dated amendment below, and no rule above changes after any run.

## 13. Result (recorded 2026-10-24, after every run was scored; nothing above changes)

- Pool on host_A CPUs 8-13 complete 2026-10-24 14:36:33 +0700: 12 START, 12 DONE, 12 SCORED, no failure, no restart; two heat waits (96 C), each resumed within 60 s.
- Pulled to `v6_td3diag_host_A/`: 88 of 88 `SHA256SUMS_host_A` lines OK on the Mac.
- Reach at `rl_1500000` (deciding), seeds 1 / 2 / 3: control 0 / 0 / 0; lr3e-4 0 / 0 / 0; noise0.3 0 / 0 / 0; noterm 0 / 0 / 0. Best checkpoint (reported, never deciding): 0 of 3 on every arm.
- **Outcome A** (section 6): no single change attains S1 on 2 of 3 seeds. Registered sentence (section 8) as printed by `td3d_readout.py`.
- independent audit 2026-10-24: GO-with-fixes (no blocking finding; Reach and the class recomputed from the raw payloads; one change per arm read back from the metas; the control's evaluation record equals the matrix runs' first 100 evaluation points on all 3 seeds).
- The PI 2026-10-24 approved the write to `resultsV3/arms/td3_s1_diag/` and the paper wording (main text "By algorithm"; supplement Section S25).
