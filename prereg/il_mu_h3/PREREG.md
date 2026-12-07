# PREREG: H3-equivalent re-scores of the 40 IsaacLab PPO shared-recipe control finals (M1)

Written and committed before any evaluation is launched. GO: the maintainer's decisions of 2026-11-14 (run the card-0 rows when card 0 holds no foreign context; the card-1 rows stay deferred until the PI gives card 1; slim driver, no bundle). Evaluation only: no training, nothing under resultsV3, resultsV4 or any run tree.

## Why

The paper's IsaacLab PPO row becomes the shared-recipe control (minibatch 256, orthogonal init). The redraw (E1) and contact (E3) readings must cover these runs as they cover the matrix runs. Descriptive: one evaluation per row, no test, no interval.

## The 40 runs, checkpoints, payloads of record

| scenarios | run directory (host_A) | payload of record (Mac, the payload mirror) |
|---|---|---|
| S1, S2, S4 | `~/il_mu/runs/il_S<k>_ppo_s<n>_mu` | `v6_il_mu_host_A/eval_final/<run>_mu.json` |
| S3, S6 | `~/il_mu_r71/runs/il_S<k>_ppo_s<n>_mu` | `v6_il_mu_r71_host_A/eval_final/<run>_mu.json` |
| S5, S7, S8 (task reward) | `~/s578_trial/arms_il/mu/runs_il/il_S<k>_ppo_s<n>_mu` | `v6_task_arms/stage/<run>_mu/final.json` |

Checkpoint = `final_model.zip` (sha256 in `run_manifest.tsv`, taken read-only on host_A 2026-11-14; 40 of 40 present, each run keeps its 20 periodic checkpoints). Runs with the same name in other trees (`~/il_mu/runs/il_S8_*` absclip, `~/il_mu_r71/runs/il_S5_*`, `il_S7_*` dnorm/course) are other arms and are not used. Each stored payload names exactly its run's `final_model.zip` and carries the contract hash of the run's meta.json (checked by `build_plan.py`).

Record card = the run's `meta.json` `cuda_visible_devices`: card 0 (RTX 5070 Ti) for 22 runs, card 1 (RTX 5060 Ti) for 18 (S2 s1-5, S6 s1-5, S5 s1 s4, S7 s1 s2 s3, S8 s3 s4 s5). Every row runs on its record card and is never moved.

## Rows (`plan.json`, 134 jobs; built by `build_plan.py` from the manifest and the stored payloads)

| kind | rows | what |
|---|---|---|
| b0 | 40 | seed 900, final, the gate: it must reproduce the stored payload |
| s901, s902 | 40 + 40 | the same final at eval seeds 901 and 902 |
| e23 | 10 | S5 and S7 only, seed 900, the il_e23 evaluator (six per-episode lists) |
| rescore_final, rescore_best | 2 + 2 | design-completion re-score of il_S3_ppo_s4 and s5 (the seeds with a gated Track other than 0), final and best (best = the v5rule `chosen_ckpt` of `resultsV4/arms/il_ppo_128x64_mb256_ortho/v5rule/per_seed.csv`: s4 `final_model.zip`, s5 `ppo_4749696_steps.zip`) |

Card 0: 75 rows (22 b0, 22 s901, 22 s902, 5 e23, 2 + 2 re-score); card 1: 59 rows (18, 18, 18, 5 e23). This run does card 0; the 59 card-1 rows stay DEFER-CARD until the PI gives card 1.

## Evaluators (sha256 pinned; the driver refuses any other)

| arm | evaluator (host_A) | sha256 | support |
|---|---|---|---|
| S1, S2, S4 | `eval_v6_isaac_sb3.py` | `8d2cfff8…` (byte copy of the course-arm evaluator, md5 65289e31) | `il_course_arm.py` 9aa4d318 |
| S3, S6 | the same file in `~/uav_ilmu_r71/…` | `8d2cfff8…` | `il_course_arm.py` 9aa4d318 |
| S5, S7, S8 | `~/s578_trial/il/eval_v6_isaac_sb3.py` | `0d6a7976…` | `il_task_arm.py` aafa9431, `il_course_arm.py` 9aa4d318 |
| e23 rows | `~/s578_trial/h3_bundle/stage/il_e23_eval/eval_v6_isaac_sb3.py` | `a7094f18…` | its own copies of the two arm files |
| re-score rows | `~/rescore_il/eval_v6_isaac_sb3.py` | `2e129e3f…` (md5 af268058) | none |

These are the evaluators that wrote the stored payloads (S1-S4/S6: `score_ilmu.sh`, `ilmu_env.sh`; the payloads carry no path, their scorer stamp equals the sha above; S5/S7/S8: the stored payload's scorer stamp). Every payload must carry the pinned sha in its `scorer` stamp.

## Command and host rules (those of D9 of `task_reward_s578/h3/PROCEDURE.md` and of `il_pick_reeval.py`)

`env OMNI_KIT_ACCEPT_EULA=YES UAV_ROOT=~/uav_v6 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<card> PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false taskset -c <core> timeout --foreground <1800|5400> ~/source/il6-venv/bin/python <evaluator> --task <task> --algo ppo (--ckpt <final_model.zip> | --ckpt_dir <run>/ckpt --select_by reward) --episodes 100 --seed <900|901|902> --spawn_jitter 0.1 --out <out>`; no `--reward_mode`, no plant flag (the run's meta.json carries them). Card 0: core 5; card 1: core 21 (cores 0-7 and 20-27 except 3 are ours; 8-15 and card 1 are peer session's unless the PI gives them).

- One Kit process per card at a time, in plan order (b0, s901, s902, e23, re-score).
- Before every spawn: card free VRAM >= 3 GiB; NO foreign compute or graphics context on the card (the GDM greeter, type G, excepted); no IsaacLab process pinned to the card; nobody pinned to our core or its sibling; `memgate --dry` says would GRANT. While a check fails the lane WAITS (logged every 5 min, up to 6 h, STOP file ends it); foreign processes are never signalled.
- After every eval: the process group of the child is killed by its own pid (`start_new_session`), `omni.kit.telemetry` orphans of its session are reaped.
- A Kit startup hang (no payload and a log still empty after 300 s) is killed by process group and re-run once under the same name (log and work directory moved aside, nothing deleted); a second hang, or any payload that fails the acceptance checks, is a FAIL (no repair in place; 3 FAILs in a row stop the lane).
- Payload acceptance (driver): no error record; `ckpt` is the requested file (re-score best: the expected winner); task; 100 episodes; eval seed; jitter 0.1; no `screened` list except in a best re-score; contract hash equal to the run's; headline key finite; scorer sha256 equal to the pinned one; task-arm sha for S5/S7/S8; for e23 the six lists of 100.
- Outputs are never overwritten; `__pycache__` beside each evaluator is cleared before the lane starts; `__pycache__` is not written (PYTHONDONTWRITEBYTECODE).

## Pilot (two rows, then the rest without waiting)

Pilot rows (card 0): `b0__il_S3_ppo_s4` (an S1-S4/S6 row: S3 uses the il_mu_r71 evaluator and has a nonzero headline, 100) and `b0__il_S5_ppo_s2` with `e23__il_S5_ppo_s2` (an S5/S7 row including its e23). Judged on the Mac after a pull. **2/2 pass = the b0 rows are PASS or PROVENANCE-ONLY and the e23 row is PASS.** On 2/2 the remaining card-0 rows run without a further word. A b0 FAIL (a stored key not reproduced under that rule on the record card) stops the lane and is reported before any other row runs.

## Judging (Mac, `judge_il_mu_h3.py`; fixed now)

- **b0 (gate900):** `judge_h3.gate900_class` against the payload of record (E1 `compare_gate`: every stored key equal after path normalisation, `wall_s` excluded, scorer sha checked; on IsaacLab a rate, count, flag or configuration key must be exactly equal and another float within a relative 1e-6). PASS, PROVENANCE-ONLY (only the contract stamp differs) or FAIL. Reported: the number of rows whose headline equals the stored headline, the class counts, and for each row E1 `il_report` (rates exactly equal?, number of float fields that differ, worst relative difference).
- **s901, s902:** `compare_e1.compare_seed` against the run's own b0 payload (eval seed, configuration keys equal). Reported per run: `|s901 - b0|` and `|s902 - b0|` of the headline (points of 100 episodes).
- **e23:** `judge_il_e23.verdict`: every non-E23 key of the record identical, exactly the six E23 keys added, the clearance/latch checks, scorer sha = the e23 copy's.
- **Re-score:** `compare_rescore.compare('il_compl')` against the stored `eval_final` / `eval_best` payload of the run; `compare.txt` in the format `emit_v6_tables._accepted` reads (`OK   <rule> <run>:` lines, last line `il_compl: n reproduced, 0 failed, of n`); layout `rescore_il/<rule>/il_S3_ppo_s<n>.json`, stored copies in `rescore_il/stored/`.
- **Cell means:** per scenario, the mean of the five seeds' headline at stored / 900 / 901 / 902, with the number of seeds present (a scenario whose card-1 rows are deferred shows n < 5, not a five-seed mean).

No statement that a seed or a card is better; the readings say how far the headline moves with the eval seed and whether the gate reproduces on the record card.

## Pull

`v6_il_mu_h3/` on the Mac (git-ignored): `b0/ s901/ s902/ il_e23/ rescore_il/{final,best}/`, `verdicts_card<N>.jsonl`, logs, `plan.json`, `MANIFEST_sha256.txt` (sha256 of every pulled file, checked after the pull).

## Known limits

Descriptive; the S6 control rows get no 0.15 m common-rule run (the maintainer uses the PREREG_E3 section 6 equality of the stored native-clause completion on IsaacLab); GPU rollouts on a different card than the record would not be expected to reproduce, which is why each row stays on its record card; the 18 card-1 runs are not evaluated here.
