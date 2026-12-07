# IsaacLab PPO at native collection scale for equal wall-clock: pre-registration

**STATUS: DRAFT for the maintainer's review** (then an independent audit, then the PI's GO). Written 2026-11-23 by runner on branch `il-wallclock`
(worktree `uav-wt-ilwc`), before any run of this arm. Two measurement passes were run on host_A for the design (section 4; raw records in `design_measure/`);
they trained throw-away runs of 0.8 M and 2.6 M transitions and are not results. This file becomes the registered version when the commit that adds its
final section lands (the GO commit); from then on it is append-only. Nothing here changes a matrix cell, and nothing is written to `resultsV3/` or
`resultsV4/` by this kit (the fold is a later, separately approved step).

## 1. Question

A referee (reviewer A, r96) objects that the equal 5 M-transition budget penalises the only GPU-batched stack. IsaacLab PPO in the matrix collects 128
environments x 64 steps per rollout and takes a median **0.271 h** per run (main.tex rubric table, "median operational hours per run"); the CPU
stacks' PPO medians are gym-pybullet 1.77 h, CrazyFlow 4.46 h, Flightmare 0.726 h and ProjectAirSim 2.60 h, whose median is **2.2 h** (2.185).
**The question: given about the wall-clock of a median CPU-stack PPO run (2.2 h), at IsaacLab's native collection scale (N = 4,096 environments), under the
matrix's shared recipe otherwise unchanged, how many of S1-S8 does IsaacLab PPO attain (attained under the paper's rule: a seed at or above 50 and, on S5 and S6, a five-seed mean at least 10 points above IsaacLab's blind floor)?**
It is read beside the matrix row of IsaacLab PPO (5 M transitions, 128 environments), which stays as reported.

## 2. What the records show (read before any run)

**The matrix row of IsaacLab PPO** (`resultsV4/arms/il_ppo_128x64_mb256_ortho` for S1-S4 and S6, `resultsV4/arms/task_il_ppo_128x64_mb256_ortho` for S5, S7, S8;
final checkpoint; best checkpoint in `v5rule/per_seed.csv`), seeds 1-5, 100 episodes, eval seed 900, jitter 0.1:

| cell | reward (train and score) | headline | final, seeds 1-5 | mean | seeds >= 50 | contract hash |
|---|---|---|---|---|---|---|
| S1 | `dnorm` | reach_success_rate | 0 / 0 / 0 / 0 / 0 | 0.0 | 0 | `c333949222059afd` |
| S2 | `dnorm` | reach_success_rate | 0 / 0 / 0 / 0 / 0 | 0.0 | 0 | `c674aab2183f16ca` |
| S3 | `absclip` | track_success_rate_gated | 0 / 0 / 0 / 100 / 100 | 40.0 | 2 | `d49ef82cf8762ecf` |
| S4 | course (K_P 80, F 800) | completion_rate | 0 / 100 / 100 / 100 / 100 | 80.0 | 4 | `0b0acb1a3a5098b9` |
| S5 | task (K_P 80, G 200, C 500, c_rem 1, F 800) | task_completion_rate | 62 / 71 / 71 / 78 / 33 | 63.0 | 4 | `c3c24df176d7011d` |
| S6 | course | completion_rate | 34 / 46 / 1 / 43 / 44 | 33.6 | 0 | `010e2dd21b6d1cc7` |
| S7 | task | task_completion_rate | 0 / 0 / 0 / 0 / 0 | 0.0 | 0 | `2f3d1660a997c069` |
| S8 | task | task_completion_rate | 97 / 96 / 97 / 95 / 93 | 95.6 | 5 | `8d3ee729a7edc893` |

Attained (some seed at or above 50): S3, S4, S5, S8 (the paper's four); reliable (every seed): S8. The readout reads these rows from the files, not from this
table (`wc_readout.py --matrix-arms`); a test checks the table's numbers against `resultsV4`.

**The recipe of that row** (all rows): SB3 PPO, net [256, 256, 128], Tanh, **orthogonal initialisation on, minibatch 256**, learning rate 3e-4, gamma 0.99, GAE 0.95,
clip 0.2, entropy 0.01, value coefficient 0.5, gradient-norm clip 0.5, 10 epochs, 128 environments x 64 steps = 8,192-transition rollouts, 611 rollouts =
5,005,312 transitions, 195,520 gradient steps, 20 checkpoints, no reward or observation normalisation, spawn jitter 0.1 in training.

## 3. The arm: native N with a budget set by wall-clock

**Changed: the number of environments, 128 -> 4,096, and with it the transition budget (section 4).** Every other setting is the matrix row's. **A difference from the matrix cell is read as the joint effect of native collection scale and a 12.3 times larger budget at about equal wall-clock, with 2.6 times fewer policy updates (235 rollouts against 611); it is not attributed to N or to the budget alone.**

| flag | matrix arm | this arm |
|---|---|---|
| `--num_envs` | 128 | **4096** |
| `--timesteps` | 5000000 (611 rollouts, 5,005,312) | **61603840** (235 rollouts of 262,144) |
| `--n_steps` | 64 | 64 (unchanged) |
| `--batch_size` | 256 | 256 (unchanged) |
| `--ortho_init`, reward flags, `--spawn_jitter 0.1`, `--algo ppo`, epochs 10, all PPO constants | | unchanged |

A test compares the run command of S5, S7 and S8 with the matrix launcher's own (`arms_table.py train-argv mu S<k> <seed>`): the two differ in
`--num_envs`, `--timesteps` and `--out` only; for S1-S4 and S6 the reward flags are those of the il_mu kit's `ilmu_reward_flags` and the update flags the same two.

**Why 4,096.** It is IsaacLab's own default (`--num_envs` of the matrix trainer is 4,096; the matrix row ran 128 only to match the CPU stacks' 8,192-transition
rollout), and the largest a card holds for two lanes: a process takes about 3 GiB of card memory at 4,096 (6.1 GiB for two on one card, of 16 GiB).
Throughput hardly depends on N here (design pass 1, solo, S1 or S5: 12.1-13.4 k transitions/s at 1,024, 13.8-14.2 k at 2,048, 13.8-15.4 k at 4,096): the
update, not the collection, takes the time (below), so a larger N buys little speed and costs more per policy change; 4,096 is chosen because it is the native
scale the referee names, not because it is the fastest.

**What follows from N, and what is kept.** With 64 steps per environment the rollout grows 32-fold (262,144 transitions) and so do the gradient steps per rollout
(10 epochs x 1,024 minibatches of 256 = 10,240, against 320). The **gradient steps per transition are unchanged** (0.0391 in both: 195,520 in 5,005,312 and
2,406,400 in 61,603,840), which is what "the update recipe unchanged" can mean at a larger N. Two alternatives were considered and not taken: (a) a shorter
horizon (`--n_steps 16`) to keep the rollout size near 65,536 changes the shape the paper already studied (the 256 x 16 shape, section on the recipe study) and
the GAE horizon with it; (b) a larger minibatch (8,192, keeping 320 steps per rollout) is the script recipe's lever that the matrix found to cost the S4-S8
rows (minibatch 4,096, no orthogonal initialisation). Neither is a one-variable change of N; either is an arm of its own if the PI wants it.

**The history of 10-14 (kept out).** The IL PPO column was once trained at native scale: N = 2,048, 100 M, recipe P1 (n_steps 24, 5 epochs x 4 minibatches, ELU
heads, entropy 0, value coefficient 1, gradient-norm clip 1, reward VecNormalize, 80 checkpoints, orthogonal initialisation off). Under P1, S1, S2, S5 and S8
fell into the crash-early basin (0 on all five seeds), S3 reached one seed, S4 completed 100 on 5/5 (course reward), S6 41-48, S7 contact-free 0. That was P1,
not the shared recipe; the diagnosis then was a race between learning to fly level and the critic becoming informative (updates per transition the lead).
This arm differs from P1 in every item above (shared recipe: Tanh, orthogonal initialisation on, entropy 0.01, vf 0.5, clip 0.5, 10 epochs of minibatch 256, no
normalisation, 20 checkpoints) and keeps P1 out. **Known risk, not a gate:** at N = 4,096 the first rollout gives the critic 10,240 gradient steps at once, so
the basin of S1, S2 (and the other 0-seed cells) may appear here as under P1; the arm is not tuned and the result is reported either way.

## 4. The budget

**61,603,840 transitions per run = 235 rollouts of 262,144 (12.3 times the matrix's 5,005,312), the same for every scenario and seed** (not a time cutoff: SB3 stops at
the rollout). 235 is a multiple of 5, so the trainer's 20 checkpoints are equally spaced: `save_freq` = 752 environment steps = 3,080,192 transitions = 11.75 rollouts. They are saved mid-rollout, so a checkpoint's label overstates the updates behind it by up to one rollout, as in the matrix (1,953 steps = 30.5 rollouts).

**"About equal" means** within 15% of the median of the four CPU-stack median operational hours (2.185 h; 1.86-2.51 h), measured with two runs sharing each GPU; the comparison is operational, not a controlled throughput benchmark.

**How it was set.** Target: a run of 2.2 h (7,920 s) on the slower card. Design pass 2 (`design_measure/p2_four_lanes.txt`): four lanes at once, two per card, S5, N = 4,096,
10 rollouts each, the CPUs of `wc_env.sh`: steady-state **8,004 and 7,974 transitions/s on card 0** (RTX 5070 Ti), **7,739 and 7,710 on card 1** (RTX 5060 Ti), card
utilisation 90-93%. 61,603,840 / 7,710 = 7,990 s = **2.22 h on the slower card** (2.14 h on the faster). The scenario dependence is small: design pass 1 (solo per card,
all eight scenarios at N = 4,096, `design_measure/p1_solo_per_card.txt`) gave 13.8-15.4 k transitions/s across S1-S8 (an estimate from the first iteration of the S5 N = 1,024 run in pass 1: 65,536 transitions collected in 1.4 s of a 5.4 s iteration, so the update takes about 60 us
and the collection about 20 us per transition; at 128 environments the matrix row spends about 200 us per transition, mostly in collection, which is why the larger N
is faster per transition even though the update is the same).
The smoke (section 7) re-measures all eight scenarios under the four-lane concurrency and **refuses when the median projected run time is further than 15% from
7,920 s** (6,732-9,108 s), so the budget gives the equal wall-clock it claims, or the maintainer re-sets it before any run.

**Two lanes per card is the condition of the claim.** The GPU is the shared resource: one lane alone on a card runs at about 14.5 k transitions/s (1.8 times faster than
with two), so the same 2.2 h solo would be about 115 M transitions. The matrix runs were themselves trained in pooled lanes; the run time stated here is the
run time in the pooled condition the campaign ran in (two lanes per card, four at once). A solo-card arm (two lanes, about 115 M per run) would take about 44 h and
is not proposed.

## 5. Runs, scoring, plant

Seeds 1-5, S1-S8: **40 runs**, named `il_<S>_ppo_s<seed>_wc`, trained with the task-arm trainer and evaluator for all eight scenarios (byte copies in `hub/`:
trainer `248f0f5c`, evaluator `0d6a7976`, `il_task_arm.py` `aafa9431`, `il_course_arm.py` `9aa4d318`; the trainer and evaluator are supersets of the il_mu files,
every addition guarded by reward mode `task`, tested). **The matrix's S5, S7 and S8 cells were trained with these very files; its S1-S4 and S6 cells were trained with the il_mu (course-arm) trainer `976f16de` and evaluator `8d2cfff8`, so for those five scenarios the arm uses the superset files (guarded additions, no other difference; test `test_the_task_trainer_and_evaluator_change_nothing_for_the_non_task_rewards`), not the files that produced the cells.** Rewards per scenario: S1, S2 `dnorm`; S3 `absclip`; S4, S6 `course` (K_P 80, F 800; S6 with the trainer's
recorded 15 obstacles); S5, S7, S8 `task`. Plant `~/uav_v6`, interpreter `~/source/il6-venv` (IsaacSim 6.0.1.0, IsaacLab 6.1.14, SB3 2.9.0); the contract hash of every
meta and payload is the matrix cell's (table above), and the record checker refuses any other.
Scoring exactly as the matrix: 100 episodes, eval seed 900, spawn jitter 0.1, **final checkpoint decides**, and the best checkpoint (the 20 periodic checkpoints + final
screened by mean return, then a fresh 100-episode rollout) is reported beside. The headline per scenario is the matrix row's (table). The contact rules are the
evaluator's own, as for the matrix: S7's `task_completion_rate` counts a completion only without contact under the training latch; S6's `completion_rate` is
the course completion of the matrix. No separate clearance re-score (the E3 overlay) is part of this registration.

## 6. Readout and reading (`wc_readout.py`; nothing chooses a wording after seeing a number)

For each scenario and each rule: the five per-seed headlines of the arm beside the matrix row's, five-seed means and standard deviations, the number of seeds at or
above 50 (k/5), whether the scenario is **attained** and **reliable under the paper's rule of r97** (below), and **the paper's detection rule of the arm against the matrix cell**: two-sided
exact permutation test over the 5 + 5 scores (252 splits), DETECTED iff p < 0.05 and |difference of means| >= 10 points; the class is DETECTED_HIGHER / DETECTED_LOWER /
NOT_DETECTED / INCOMPLETE. Then the attained counts of the arm and of the matrix row. **"Attained" is the paper's rule of r97:** some seed at or above 50 and, on S5 and S6, the five-seed mean at the same checkpoint at least 10 points above IsaacLab's blind floor (S5 37, S6 20; `blind_floor.py` and `tables/pid_r2.json` are byte copies of the paper's module and record, branch `r94-edit` commit `5e304f27`; the readout refuses if the record disagrees with the printed floors); "reliable" needs every seed at or above 50 and the same condition. The count by seeds alone is printed beside, and so is the matrix row's reliable count. **NOT_DETECTED is not equality**; each scenario prints what the rule could have seen given the matrix cell.

**What the rule can see, given the matrix cell (5 seeds each side; the readout prints it per scenario):** S1, S2, S7 (all 0): HIGHER only; with 0/100 arm scores only an arm with 4 or 5 of 5 seeds at 100, with intermediate scores any arm whose seeds are above 0 on at least four of five and whose mean is at least 10 points higher (e.g. 10, 20, 30, 40, 0 against five zeros: p 0.048, +20, DETECTED with no seed at 50); S3 (0, 0, 0, 100, 100): nothing either way, at 0/100 scores and at every score of a 10-point grid (vacuous); S4 (0, 100 x 4): LOWER only (HIGHER is impossible at any scores), with 0/100 arm scores only if all five arm seeds are 0, with intermediate scores a very low arm is detected too (e.g. 0, 0, 0, 0, 99: p 0.048, -60); S5 and S6 (continuous): a shift of about 28 points either way (S5 best checkpoint 24); S8 (93-97): LOWER only (nothing above). **The attained count can therefore only gain on S1, S2, S6, S7 and only lose on S3, S4, S5, S8** (a cell the matrix attains cannot gain, one it does not cannot lose); the readout prints this line.

**Reported beside the decision (decides nothing): "N 4096 at about the matrix budget".** The second periodic checkpoint of every run (`ckpt/ppo_6160384_steps.zip`: 6,160,384 transitions, 1.23 times the matrix's 5,005,312, with 23 completed rollouts of updates against the matrix's 611 and 23 x 10,240 = 235,520 gradient steps, about 1.2 times the matrix's 195,520) is scored by the final-rule evaluation (100 episodes, eval seed 900, jitter 0.1) for all 40 runs, as a third payload `<run>.match.json`, and read beside the matrix cell by the same rule and the same attained rule. It is scored by the same scorer script after each run's other two (final, best); one 100-episode evaluation per run, about two minutes, measured in the second smoke (section 12); about 1.5 h of lane time over 40 runs, hence about 20 min of wall-clock on four lanes. The final
checkpoint decides; the best checkpoint is read by the same rule and reported. Every payload and run record passes `wc_check.py` before it is read (a seed that fails is
INCOMPLETE and named). A resumed run (section 9) is named in the readout. A registered cut (section 8) is read over its seeds against all five matrix seeds and says so, labels its attained count "three-seed, not comparable to the matrix's five-seed count", prints the matrix row's count restricted to the same seeds beside it, and uses the three-seed mean in the S5, S6 floor test on both sides.

**What is not claimed.** That equal wall-clock is the right budget (it is one of two readings of "equal"); that any difference is due to N rather than the 12.3 times larger
budget (this arm changes both, and the paper's budget study on S3 at 10-20 M speaks to the budget alone); that a scenario not attained here cannot be attained by IsaacLab
(one recipe, not tuned); that the cards are the same as the matrix row's (its cells were trained on the host_A cards recorded in each meta, this arm's lanes use both); any
statement about TD3, other stacks, libraries or recipes.

## 7. Gates (`wc_smoke.sh`, fixed before any run)

All eight scenarios are trained for 2,621,440 transitions (10 rollouts, 20 checkpoints) and scored (final, best and the checkpoint-2 reading, 5 episodes) **through the very scripts the pool uses**,
four lanes at the same time (round 1 S1-S4, round 2 S5-S8). SMOKE_PASS requires: (1) every smoke run passes `wc_check.py` (budget `smoke`) and every payload is accepted; (2) the
steady throughput is readable and the projected full-run time is within 80% of the wall limit (5 h = 18,000 s) for every scenario; (3) the median projected time is within
7,920 s +- 15%; (4) the peak GPU memory of each card stays below 14,000 MiB; (5) the four training jobs were seen running at the same time. It stamps the hub sha, N and the
budget; `wc_launch.sh` refuses when any differs. The checker is run in matrix mode in the tests: with N = 128 and 5,000,000 it accepts the real S5 task-arm records.

## 8. Lanes, hours, ETA, and the cut

Four lanes, two per card (CPUs: a P-core pair and two E-cores each, within the il_mu grant 8-27; `wc_env.sh`), one worker per lane taking the next unclaimed (scenario, seed) of the
seed-major queue (all eight scenarios of seed 1, then seed 2, ...). A run is trained (about 2.2 h) and then scored (final, best and the checkpoint-2 reading: about 10 min for the first two, measured 8.5 min on S5 in the IMU
job, plus about 2 min) before the lane takes the next. **40 runs: about 2.5 h x 40 / 4 = 24-25 h**, plus the smoke (about 25 min) and the readout. Memory per card and RAM leave room (about 3
GiB of card memory and 5.5 GiB of RAM per process).

**Approved by the PI (2026-11-23, relayed by the maintainer): all five seeds at once.** The cut below stays available. **If it is used, the seeds 1-3 cut is a progress check only (no paper text, no rubric change):** seeds 1-3 first (24 runs, about 14.5 h; `wc_launch.sh run "1 2 3"`), read as a cut (k/3), then seeds 4-5 (16 runs, about 9.5 h;
`wc_launch.sh run "4 5"`, a new pool beside the first). The queue is seed-major so the first cut is a prefix. A scenario-wise cut (drop the scenarios the matrix row already
attains at 5/5, S8) saves 5 runs, about 3 h; it is not proposed because the question is the whole row.
**Not planned, cheap if wanted:** a same-card 5 M re-run of the matrix recipe for S1-S8 (40 runs, about 0.3 h each, about 3 h on the same lanes) to put the cards beside the matrix row.

## 9. Failure and stop rules

A training that fails the record check is not re-run: the partial run is moved aside (`runs_dead_*`), `STOP_<lane>` is written, and that lane's worker ends; the other lanes go on and the
maintainer decides. The one exception is a startup hang (no first output byte after 180 s while the group's CPU ticks stay flat over 60 s): the group (and nothing else) is terminated, the empty
run moved aside and the same run started once more from step 0 under the same name. An evaluation that fails or whose payload is rejected is set aside and re-run once; a second
failure writes `STOP_<lane>`. A worker waits (never kills) while the package is at 96 C, MemAvailable is below 16 GiB, the card has a foreign compute process or less than 6 GiB
free, or anything foreign is pinned to or at least 10% busy on the lane's CPUs. Stop only on the PI's word, by `wc_stop.sh new|dry|now`, by recorded process groups, never by pattern.
Training is judged by its record whatever its exit code.

**Evaluation is judged by its payload record only as far as the exit code goes the other way:** an evaluation counts only with exit code 0 AND an accepted payload (the il_mu rule, audit N3). The evaluator ends in `os._exit(0)` after writing its payload, so a non-zero exit means it never reached its end and the payload may be hollow or partial; re-running one costs minutes, whereas a wrongly accepted payload costs a reading, so the asymmetric rule with the one re-run is kept (a training, which costs hours, is judged by its record).

**A Kit freeze after the first output byte** (the process alive, no output, CPU ticks flat; seen on this box) would, as the startup watchdog alone is built, wait the 5 h wall limit, fail, and stop that lane, the other three going on; the remaining runs then share three lanes, an ETA up to one third longer (about +8 h). **The mid-run freeze watchdog (added after the audit; `wc_run_job`, status 99):** a job whose log has not changed for 1,800 s (SB3 prints its table about every 35 s) AND whose process group's CPU ticks did not move over 60 s is a freeze: its group (and nothing else, after the leader's command line names the run) is terminated and the status is 99. **Resume (the PI, 2026-11-23: ON at launch, `WC_LAUNCH_RESUME=1`):** a training that failed after at least one periodic checkpoint (a freeze, a kill, a crash; not a startup hang, which re-runs from step 0) is relaunched ONCE in the same run directory; the trainer reloads its newest checkpoint and collects whole rollouts until the budget is reached. The run is marked (`RESUMED` file, a `RESUME` line in the pool log, the first leg's log kept as `.before_resume`) and the readout names it. What is lost: the random-number and environment states are not restored (a resumed run is not a continuation of the same random stream), and the rollout in progress at the checkpoint is dropped. The record checker accepts a resumed run only with the exact resumed record: final `num_timesteps` = the resume point + whole rollouts (between the budget and one rollout above it), `_n_updates` = (the rollouts completed before the checkpoint, ceil(done / rollout) - 1, because a checkpoint is saved while its rollout is still being collected, before that rollout's update, + those rollouts) x 10, the registered checkpoint grid, the resume point a grid point. A second failure of the same run stops the lane; so does a startup hang of the resumed leg (no third leg). Before resuming, the newest periodic checkpoint is tested (`python -m zipfile -t`): a corrupt one (a kill during the write) is moved to `ckpt_bad/` and the next newest is taken. **If the newest valid checkpoint is the budget's own (the 20th, `ppo_61603840_steps.zip`, saved before `final_model.zip`), the run is NOT resumed**, because the trainer would see that the budget is reached and silently retrain from step 0 while the run is marked RESUMED: the lane stops and the maintainer decides. **When any run is resumed, the readout also prints the final reading with those seeds excluded, marked "sensitivity, decides nothing"** (per scenario the arm over the other seeds against the matrix cell; with fewer seeds the rule may be unable to reach p < 0.05, and says so).

## 10. Files

`wc_env.sh` (the one place of paths, lanes, recipe, budget, thresholds), `wc_proofs.sh`, `wc_smoke.sh`, `wc_launch.sh`, `wc_worker.sh`, `wc_score.sh`, `wc_stop.sh`, `wc_check.py`, `wc_readout.py`,
`wc_tp.sh` and `wc_tp_report.py` (the throughput measurement), `make_hub.py` + `hub/` (byte copies, pinned), `ilmu_gpu_check.py` and `b2_host_check.py` (byte copies), `testdata/`,
`design_measure/`, `README.md`, tests `test_wc_kit.py` and `test_wc_shell.py`. Deploy: `~/ilwc/{hub,kit}` on host_A (`README.md`).

## 11. Decisions (the PI, 2026-11-23, relayed by the maintainer, after the independent audit)

Approved: host_A for about 24 h (CPUs 8-27 and both cards); the budget defined with two runs per card; N = 4,096; checkpoint-2 scoring added; all five seeds at once (no 1-3 cut); one resume after a freeze ON. **Launch only after the maintainer has checked the diff and said GO**, with the audit fixes committed, the tests and `make_hub.py --check` green, and the second smoke (below). The earlier open questions, kept for the record:


1. The condition of "2.2 h": two lanes per card (as proposed) or solo per card (about 115 M per run, about 44 h).
2. N = 4,096 (as proposed) or another native scale; the budget follows from the throughput, so a different N is a new smoke.
3. The cut of section 8 if 24 h is too long; whether host_A is free for about 24 h (CPUs 8-27 and both cards; the il_mu grant).
4. Whether the same-card 5 M re-run of section 8 joins.

## 12. Smoke on host_A (2026-11-23 13:53-14:15, before any run; the kit as committed in `fb160c43`, deployed to `~/ilwc`; records in `design_measure/smoke/`)

SMOKE_PASS. All eight scenarios trained for 2,621,440 transitions and scored (final and best, 5 episodes) through the pool's own scripts, four lanes at once: every record and
payload accepted; peak card memory 6,104 MiB (card 0) and 5,878 MiB (card 1) of 16 GiB, four jobs seen overlapping. Steady throughput and projected 61,603,840-transition run time
per scenario (lane, transitions/s, hours): S1 c0a 8,004 2.14; S2 c0b 8,066 2.12; S3 c1a 7,739 2.21; S4 c1b 7,739 2.21; S5 c0a 7,974 2.15; S6 c0b 8,035 2.13; S7 c1a 7,654 2.24; S8 c1b 7,710 2.22.
**Median 7,842 s = 2.18 h** (target 2.2 h, window 1.87-2.53 h); card 0 lanes 2.12-2.15 h, card 1 lanes 2.21-2.24 h. The eight smoke scorings (5 episodes) took 8.5 min in two batches of four; the
100-episode scoring of the real runs is longer (8.5 min per run on S5 in the IMU job) and is added to each lane's time in section 8. The smoke stays valid for the launch while the hub,
N and budget are unchanged (`wc_launch.sh` checks all three).

**Second smoke (required before the GO; not yet run).** The first smoke (above) predates three additions: the checkpoint-2 evaluation (third payload, `match`), the mid-run freeze watchdog and the resume path. Their orchestration is covered by the shell-flow tests with fakes (the freeze watchdog with a faked `ps` and `/proc`); the second smoke runs the kit on the real library once more with all of them in place (all eight scenarios, four lanes, final + best + checkpoint-2 scoring at 5 episodes) and records the evaluation time of each reading. **It also runs `wc_drill.sh` once for real:** one worker run of S1 at the smoke budget in a private work root (`smoke/drill_home/ilwc`, the real hub, kit and plant linked in; nothing of the real `runs/`, `eval/`, `claims/` or `done/` is touched), a helper stops the job's process group (SIGSTOP) after its second periodic checkpoint (what a freeze looks like to the watchdog), the watchdog (threshold 90 s in the drill) terminates the group, the worker resumes once, and the drill passes only if the pool log shows FREEZE, RESUME and DONE, the run carries its RESUMED marker and `wc_check.py` accepted the resumed record. SMOKE_PASS records the drill line. The first smoke's records stay in `design_measure/smoke/`; on host_A its directories are moved aside (`smoke_v1_fb160c43`, `logs_v1_fb160c43`), nothing deleted.

**Smoke 2, 2026-11-23 15:12-15:42 (first attempt at the second smoke; records on host_A `~/ilwc/smoke_v2_drillfail` after the move below):** the eight-scenario part PASSED (all eight records and the three payloads each accepted, projected run times 2.12-2.24 h, peaks 6,104 / 5,878 MiB, four jobs overlapped, the scoring of the 8 x 3 smoke payloads took 11 min in two batches of four); **the real-Kit drill found a bug in the checker's resumed formula and nothing else wrong**: the forced freeze (SIGSTOP of the job's group after its 2nd checkpoint) was detected after 92 s with flat ticks (status 99, the group, in state T, terminated by TERM + CONT), the worker resumed once from `ppo_262144_steps.zip`, the trainer finished the run (20 checkpoints), and the checker refused it with `_n_updates = 90, want 100`: a checkpoint at exactly one rollout is saved while that rollout is still being collected, before its update, so the updates completed before it are ceil(done / rollout) - 1, not done // rollout. Fixed (`resumed_budget`; the formula above), with tests for a checkpoint at a rollout boundary (90) and not at one (3,080,192: 235 x 10 as before). The smoke is repeated in full.

**Smoke 3 (the full repeat), 2026-11-23 15:43-16:12: SMOKE_PASS** (records in `design_measure/smoke_final/`; the checker at `5be00032`). All eight scenarios trained and scored through the pool scripts, four lanes at once: every record and all 24 payloads (final, best, checkpoint-2) accepted; projected 61,603,840-transition run time per scenario 2.14-2.25 h (S1 2.14, S2 2.14, S3 2.21, S4 2.21, S5 2.16, S6 2.14, S7 2.25, S8 2.23), **median 7,872 s = 2.19 h** (target 2.2 h); peak card memory 6,104 MiB (card 0) and 5,878 MiB (card 1); four jobs overlapped; scoring of the 24 smoke payloads 9.6 min (two batches of four, 5 episodes each). **Drill passed on the real Kit:** SIGSTOP of the S1 job's group after its 2nd checkpoint, FREEZE detected after 92 s (status 99, group terminated by TERM + CONT), one RESUME from `ppo_262144_steps.zip`, the trainer finished the run, the checker accepted the resumed record (`_n_updates` 90 = ceil(262,144 / 262,144) - 1 + 9 rollouts; final `num_timesteps` 2,621,440). Stamp: hub sha `e4cf988e...`, N 4,096, budget 61,603,840.
