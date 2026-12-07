# PREREG: 100-episode re-evaluation of the screen pick and the fresh-process pick, 11 IsaacLab PPO runs

Written and committed before any of the 15 evaluations is launched. GO: the PI's option 3, relayed by the maintainer (2026-11-13). Card 0 of host_A, one process at a time. Descriptive: one evaluation per checkpoint, no test, no interval.

## Runs and checkpoints

The 11 runs of `README_screen_vs_fresh.md` whose picks may give different values: S1 s1, S3 s1, S3 s2, S3 s4, S4 s3, S5 s1, S5 s3, S6 s2, S8 s1, S8 s2, S8 s4. In each: the **screen pick** (the checkpoint of the reported best value) and the **fresh pick** (the ladder argmax of `mean_return`). Both in their own fresh Kit process.

| run | screen pick | fresh pick | screen pick evaluated |
|---|---|---|---|
| il_S1_ppo_s1 | final_model | 4,999,680 | reuse (below) |
| il_S3_ppo_s1 | final_model | 3,249,792 | reuse |
| il_S3_ppo_s2 | 4,499,712 | 4,999,680 | new |
| il_S3_ppo_s4 | final_model | 4,999,680 | reuse |
| il_S4_ppo_s3 | final_model | 4,999,680 | reuse |
| il_S5_ppo_s1 | 1,499,904 | 1,749,888 | new |
| il_S5_ppo_s3 | 2,249,856 | 3,999,744 | new |
| il_S6_ppo_s2 | final_model | 4,999,680 | reuse |
| il_S8_ppo_s1 | final_model | 4,999,680 | reuse |
| il_S8_ppo_s2 | final_model | 4,999,680 | reuse |
| il_S8_ppo_s4 | 1,749,888 | 4,999,680 | new |

15 new evaluations (11 fresh picks, 4 periodic screen picks); 7 reused final-model evaluations. The plan is `pick_reeval_plan.json` (built by `build_pick_reeval_plan.py` from `screen_vs_fresh.tsv`, the inventory and the stored payloads).

## What produced the reported best value (same script, settings, headline key)

The reported best value of a run is the headline of the re-roll of the screen pick in the payload of the screen of record. Each is evaluated again with that arm's own evaluator, by its own command line:

| arms (runs) | evaluator (md5) | launcher that produced the reported payload | reported payload | headline key (the cell's `metric`) |
|---|---|---|---|---|
| ppo128 (S1, S3) | `~/uav_v6/eval_v6_isaac_sb3.py` (80d0827d) | `v6_il_ppo128_eval.sh` (rule 5: `--ckpt_dir … --select_by reward`) | `v6_il_ppo128_eval_v5rule/<run>.json`; table `resultsV3/v5rule/per_seed.csv` | S1 `reach_success_rate`, S3 `track_success_rate_gated` |
| course arm (S4, S6) | `~/course_arm/il_f800/eval_v6_isaac_sb3.py` (65289e31) with `il_course_arm.py` (0f0e6019) | `course_arm_il.sh` | `<run>.json`; table `resultsV3/arms/course_f800_ppo/v5rule/per_seed.csv` | `completion_rate` |
| task arm (S5, S8) | `~/s578_trial/il/eval_v6_isaac_sb3.py` (6b88ece0) with `il_task_arm.py` (sha256 aafa9431…) | `task_arm_il.sh` with `arms_table.py eval-argv` | host_A `~/s578_trial/eval_il/best` and `~/s578_trial/s25/eval_il/best` (copies in `v6_il_ladder_eval/screen_payloads/task_arm/`); table `v6_task_s578/index.tsv` (`best_completion`) | `task_completion_rate` (completion with no contact under the training latch: the contact rule is inside the key) |

Command of a new evaluation: `taskset -c 5 timeout 1200 ~/source/il6-venv/bin/python <evaluator> --task <task> --algo ppo --ckpt <run dir>/ckpt/ppo_<step>_steps.zip --episodes 100 --seed 900 --spawn_jitter 0.1 --out <payload>`. Environment: `OMNI_KIT_ACCEPT_EULA=YES`, `UAV_ROOT=~/uav_v6`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`, `PYTHONDONTWRITEBYTECODE=1`, one BLAS thread. The meta.json of the run (reward mode, course parameters, env overrides) is found by the evaluator by walking up from the checkpoint. A payload is accepted only if: no error record; `ckpt` is the requested file; the task, `episodes` = `n` = 100, `eval_seed` 900, `spawn_jitter` 0.1; no `screened` list; the headline key present and finite; `contract.contract_hash` equal to that of the reported payload of the run (so the plant is the same); for the task arm `il_task_arm_sha256` starting aafa9431. Before each spawn: the host checks of `il_ladder_run.py` (card 0 free of foreign contexts, no process pinned to card 0, none pinned to core 5 or its sibling). Evaluator and support files are pinned by md5; each checkpoint's sha256 must equal `stage/ckpt_manifest.tsv`.

## Reuse of a final-model evaluation (7 runs), and the skip rule

A screen pick of `final_model.zip` is not re-run when a standalone single-checkpoint final evaluation exists with exactly the settings above, the same evaluator and the same contract hash: S1 s1, S3 s1, S3 s4 (`v6_il_ppo128_eval/<run>.json`, rule 6), S4 s3, S6 s2 (`probes/course_arm/arm/eval/final/<run>.json`), S8 s1, S8 s2 (host_A `~/s578_trial/eval_il/final` and `s25/eval_il/final`, copied to `pick_reeval/reused/host_A_task_final/`). The plan builder checked, per run: ckpt `final_model.zip`, 100 episodes, seed 900, jitter 0.1, no `screened` list, equal contract hash. They are fresh-process evaluations (the evaluator's `--ckpt` mode), so for these runs reading (a) uses them.
Skip rule for the other checkpoints: a periodic checkpoint is skipped if a fresh-process 100-episode evaluation of it already exists under the same settings. I searched every payload of the Mac repo (`results/`, `docs/`) and the host_A evaluation trees (`s578_trial/{eval_il,s25/eval_il,h3_bundle}`): the only payloads naming these periodic checkpoints in these run directories are the screens that contain them (re-rolls inside a screening process: not fresh-process evaluations). Nothing is skipped.

## Readings (pre-registered)

Let value = the headline key of the run's cell, a percent at 100 episodes (a resolution of 1 point).

- **(a) Reproduce.** `Δa = value(screen pick, fresh process) − reported best value`. For final-model screen picks the fresh-process value is the reused final evaluation. Reported as a signed number per run; "reproduced" means `Δa = 0` exactly.
- **(b) Fresh pick.** `value_f = value(fresh pick, fresh process)` and `Δb = value_f − reported best value`, signed, per run.
- **(c) Cell mean.** For each affected scenario (S1, S3, S4, S5, S6, S8) the five-seed mean of (c1) the reported best values, (c2) the reported best values with the screen picks of the affected runs replaced by their fresh-process screen-pick values (the effect of re-measuring alone), (c3) the reported best values with the fresh-pick values substituted for the affected runs (c1 against c3 is the reading asked for; c2 separates re-measuring from re-picking). Seeds not in the 11 keep their reported values. Scenario cells in which no run is affected are not shown.

No test, no interval, no ranking of "better" and "worse" picks, no statement that a pick is wrong. One evaluation per checkpoint at 100 episodes has a binomial standard error of up to 5 points; five seeds make a cell mean. What the readings can show: how far the reported best values move when the same checkpoints are scored in a fresh process, and when the ladder's argmax is used in place of the screen's pick.

Known limits stated in advance: (i) the reported payloads were scored on other cards than host_A card 0 in part (the course arm on the 3090, others on their lane's card), so a nonzero `Δa` combines screen-process carry-over with a possible card effect and cannot be split here; (ii) the ladder's argmax for S1-S3 ranks the harmonized reward, the screen the native reward; (iii) the fresh pick is the argmax of a 10-episode measurement.

## Procedure

One process at a time (card 0, core 5), jobs in the order of the plan. A job with no payload and an empty log after the 1200 s timeout is a Kit startup hang: killed by process group (the child's own pgid), its log and work directory moved aside (nothing deleted), re-run once under the same name; a second failure, or any other failed payload check, stops the lane and is reported. Stale `__pycache__` of the evaluator trees (`~/uav_v6`, `~/course_arm/il_f800`, `~/s578_trial/il`) is cleared at the start. No write to `resultsV3` or `resultsV4`. The wait uses the driver's pid, not a pattern.

Outputs: payloads and logs (small JSON, committed), the same files with `SHA256SUMS` in `v6_il_ladder_eval/pick_reeval/`; a TSV `pick_reeval.tsv` (one row per run: reported best, screen pick value and Δa, fresh pick value and Δb, with the payload paths and sha256) and the cell means; both from `analyse_pick_reeval.py`.
