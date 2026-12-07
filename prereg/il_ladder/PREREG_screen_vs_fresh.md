# PREREG: IsaacLab PPO best-checkpoint screen pick against the fresh-process pick (40 ladder runs)

Written before any screen pick was compared with a ladder argmax. Analysis only (Mac, no Kit, no GPU). Inputs: the stored screen payloads and `v6_il_ladder_eval/il_ladder_curve.tsv` (800 rows, fresh process per checkpoint). Requested by the maintainer (the PI's go, 2026-11-13).

## (a) What the screen ranks, as the code applies it

Evaluator: `eval_v6_isaac_sb3.py`. The screen block is the same text in the two copies in the repo (`il_mu/il/` sha 8d2cfff8…, and `task_reward_s578/il/` sha 0d6a7976…, the ladder's pinned original); only line numbers differ. Lines below are `task_reward_s578/il/eval_v6_isaac_sb3.py` (il_mu copy in brackets).

| item | what the code does | file:line |
|---|---|---|
| eligible checkpoints | every `*.zip` in `--ckpt_dir` (`<run>/ckpt`), sorted by step, `--screen_stride` default 1, plus `<run>/final_model.zip` appended last if it exists: 20 periodic + final = 21 candidates | 738-755 [661-678], stride default 69 |
| episodes | `--episodes` parallel environments, default 100; one rollout per candidate, deterministic; every candidate is rolled out one after another in ONE process, with no reseed between candidates | 73, 762-775 [685-697]; seed only at 213 and 354 [213, 309] |
| quantity | `mean_reward = mean(rsum)`: the reward returned by `env.step`, summed over the steps in which the environment's first episode is still active (`active` mask cleared at its first done), over the N environments | 438, 472, 495, 590 [389, 423, 441, 515] |
| criterion | `--select_by reward` (default, used by every v5rule launch: `probes/v6_il_ppo128_eval.sh:40`): `max(screened, key=lambda t: t[0])`, i.e. the largest `mean_reward` | 779 [702] |
| tie-break | none beyond `max()`: the FIRST candidate in list order wins a tie, so the earlier step wins among periodic checkpoints and `final_model.zip` (last) loses to a periodic checkpoint on an exact tie. (The headline tie-break exists only for `--select_by headline`, not used.) | 777-779 [700-702] |
| the pick | `chosen` = the winner; then ONE more rollout of `chosen` on fresh episodes gives the reported metrics (the payload's headline and `mean_reward`) | 780-784 [703-707] |
| record | `screened[*].{ckpt, mean_reward (2 dp), mean_reward_full (full precision, only in newer payloads), <headline key>}`, `screen_best_mean_reward(_full)`, `ckpt` | 788-795 |

Settings of the stored screens (from the launchers and payload fields): 100 episodes, `--seed 900`, spawn jitter 0.1, `select_by reward`.

### Is it the same quantity as the ladder's `mean_return`?

Ladder `mean_return` = the mean over 10 environments' first episodes of the summed TRAINING reward, deterministic, seed 900 + the run's seed, one fresh process per checkpoint.

| runs | screen sums | ladder sums | same quantity? |
|---|---|---|---|
| S4, S6 (course) | the course reward (`il_course_arm`, installed by the evaluator for `reward_mode course`, lines 217-230 [217-230]) | the course reward | yes (differs in episode count 100 vs 10, eval seed 900 vs 900+s, one process vs fresh processes) |
| S5, S7, S8 (task) | the task reward (`il_task_arm`, same pins) | the task reward | yes, same caveats |
| S1, S2 (training reward dnorm), S3 (absclip) | the NATIVE env reward: the evaluator never calls `install_v5` (memory note il-selection-ranks-native-reward; README of this package, "Protocol" item 4) | the harmonized dnorm / absclip reward (the ladder copy installs the trainer's `install_v5`) | **no**. The ladder records no native reward, so the screen's quantity cannot be recomputed from it. No mapping exists without a new run (not allowed). The comparison for these 15 runs is the argmax of two different rewards; it is reported, flagged `quantity=native_vs_train`, and every summary count is given for all 40 and for the 25 same-quantity runs (S4-S8) |

## (b) Definitions

- **Screen pick** = basename of the payload's `ckpt` (what the evaluator chose). **Screen value** = `screen_best_mean_reward_full` if present, else `screen_best_mean_reward`. Check: the pick must be an argmax of the payload's `screened` values (within 0.005 where only 2 dp are stored); a run that fails the check is flagged, not dropped.
- **Fresh pick** = the step with the largest ladder `mean_return` over the 20 ladder checkpoints (full precision as stored), tie to the earliest step (Python `max` on the step-ordered rows, the screen's own tie rule).
- **Agree** = the fresh pick's step equals the screen pick's step. A run whose screen pick is `final_model.zip` is not on the ladder (the ladder scores the 20 periodic checkpoints only): `agree = no`, flagged `screen_pick_on_ladder=no`; for those runs no ladder headline at the screen pick exists, so they are left out of the headline-difference statistics and counted separately.
- **Headline difference** (disagreeing runs whose screen pick is on the ladder) = ladder headline at the fresh pick − ladder headline at the screen pick, in the units the ladder records (10 episodes). Median and range reported.
- **Needs a new 100-episode evaluation.** The reported best-checkpoint value is the 100-episode re-roll of the screen pick. A disagreeing run could change it only through its fresh pick. Counted, not run, in two figures:
  - upper bound U = every disagreeing run;
  - N (evidence of a different value) = disagreeing runs for which (i) the ladder headline at the fresh pick differs from the ladder headline at the screen pick, or (ii) the screen's own recorded 100-episode headline for the fresh-pick checkpoint differs from the payload's reported headline, or (iii) the screen pick is `final_model.zip`, so that nothing on the ladder says anything about it. A disagreeing run outside N has equal headlines under (i) and (ii); that is not proof that a new evaluation would reproduce the value (10-episode headlines are coarse), and the README says so.
  Headline key per run = the ladder entry's `headline_key`; the screen's key must be the same or the run is flagged.
- **The earlier "18 of 40" figure** is recomputed exactly as it was computed: over the 40 payloads of `v6_il_ppo128_eval_v5rule`, the count with `ckpt != screened[0].ckpt` (the first-scored candidate). It is then recomputed on the 40 screen payloads that belong to the ladder's runs, and the README states what each count is and is not.

## Source of each run's screen payload (the 40 ladder runs are not all in `v6_il_ppo128_eval_v5rule`)

| runs | screen payload | note |
|---|---|---|
| S1, S2, S3 x 5 | `v6_il_ppo128_eval_v5rule/` | run dir `~/v6_il_ppo128/<run>`, same as the ladder's |
| S4, S6 x 5 | `best/` | course arm, trained on the 3090, `ckpt` path `/<home-B>/course_arm/arm/<run>` |
| S5, S7, S8 x 5 | host_A `~/s578_trial/eval_il/best` (seed 1) and `~/s578_trial/s25/eval_il/best` (seeds 2-5), copied to `v6_il_ladder_eval/screen_payloads/task_arm/` | task arm. The `v5rule` payloads of S4-S8 (harmonized-reward ppo128 runs) are other runs of the same names and are NOT used for those scenarios |

A run whose screen payload is missing or names another run directory is reported as such; none is substituted silently.
