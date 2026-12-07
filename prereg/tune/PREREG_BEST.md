# S1 learning-rate arm: best-checkpoint scoring, plan

Written Sun 2026-10-11 by v6-train, for the auditor's audit. No launch, no deploy and no driver code runs before the auditor's written PASS of this plan and of the driver.
The PI's go, relayed verbatim by the auditor (12:36): "3. go ahead for learning rate test on host_A". Evaluation only: no training, no new run, nothing in the
manuscript changes. Results go to the PI as a report and nothing changes in the supplement without his word.

## 1. What is scored

The arm's 30 runs (`PREREG_TUNE.md` section 2), each once, under the checkpoint rule the reported v5rule rows use (`resultsV3/v5rule/per_seed.csv`):

| lane | runs | checkpoint rule | input |
|---|---|---|---|
| CPU (gpb, cf, fm) | 18 main (lr 1e-4 and 1e-3, seeds 1 to 3) + 3 controls (3e-4, seed 1) = 21 | the EvalCallback best (`ckpt_rule v5rule_best_eval`) | `<run>/best_eval_model/best_model.zip` |
| IsaacLab | 6 main + 3 fresh 3e-4 controls (seeds 1 to 3) = 9 | the return screen (`v5rule_screen`): 20 periodic + `final_model.zip` = 21 candidates, best by mean return, then the 100-episode rollout | `<run>/ckpt/` (the evaluator adds `<run>/final_model.zip`) |

The auditor's list reads "the 30 runs scored at final, plus the CPU 3e-4 seed-1 controls". The three CPU controls are among the 30 (21 CPU + 9 IsaacLab), so
the list is 30 runs, not 33.

### (a) Run list, best inputs, sha256 on host_A (measured 2026-10-11, read-only, `~/uav_e1/tune/runs/`)

- All 21 CPU runs have `best_eval_model/best_model.zip` (21 of 21). A missing one refuses that run; there is no fallback to `final_model.zip`.
- All 9 IsaacLab runs have exactly 20 files in `ckpt/` plus `final_model.zip`, so the screen sees 21 candidates, the number every reported IsaacLab v5rule
  payload records (`screen_n_candidates 21`). A run with any other count refuses.
- **IsaacLab has no single "best" file before scoring.** The evaluator's screen picks it, and it may pick `final_model.zip` (the reported il_S1_ppo_s1 does).
  That pick is the rule's own result, not a fallback; the payload's `ckpt` and `screened` list record it, and the report lists every winner.
- Every sha256 (21 `best_model.zip`, 189 IsaacLab candidates, the 30 final payloads, the two verdict files, `tune_report.json`) is in
  `PREREG_BEST_inputs.tsv` (243 rows; sha256 of that file is in the message that carries this plan). The CPU rows:

| run | best_model.zip sha256 (first 16) | policy.pth sha256 (first 16) |
|---|---|---|
| gpb_S1_ppo_lr3e-4_s1 (control) | febd1df61db5d691 | cea792609b2b1f59 |
| gpb_S1_ppo_lr1e-4_s1 | a3b9e9575e1da92a | faf53aa8baacc14a |
| gpb_S1_ppo_lr1e-4_s2 | 08188e2aee642eb1 | f9bd3f7973a85714 |
| gpb_S1_ppo_lr1e-4_s3 | 5339fcb074b6dd03 | 275f8b0c9cd59a0b |
| gpb_S1_ppo_lr1e-3_s1 | 81fc3378732e021f | 5fe7a24d6d29a401 |
| gpb_S1_ppo_lr1e-3_s2 | 58d95a6bf7000aad | e4a579f471277630 |
| gpb_S1_ppo_lr1e-3_s3 | 0e9903681c1bc21b | 8a00a02996b83fc3 |
| cf_S1_ppo_lr3e-4_s1 (control) | 92af66917d87022b | 114688e7298903d7 |
| cf_S1_ppo_lr1e-4_s1 | 988ae413fe65d4f2 | cde8fa6ab600b2f5 |
| cf_S1_ppo_lr1e-4_s2 | edfa96e4b573805c | 80cf0ef2d1e5de02 |
| cf_S1_ppo_lr1e-4_s3 | 0ea4eebcf8dcca7f | cea1a308be92bbf9 |
| cf_S1_ppo_lr1e-3_s1 | fb8be3d3fcf591d3 | 30551b1c888ace34 |
| cf_S1_ppo_lr1e-3_s2 | aec9df6dd0c4ab9e | 60097860df04ca2c |
| cf_S1_ppo_lr1e-3_s3 | 0fea5ae9ba35b106 | ff84fbc1bb17c089 |
| fm_S1_ppo_lr3e-4_s1 (control) | d7a54a1440dd4085 | 1ed2e111cd53dc81 |
| fm_S1_ppo_lr1e-4_s1 | 5fb073cd06dd0791 | 76ef54a09933d366 |
| fm_S1_ppo_lr1e-4_s2 | fef2f5ea66b457cb | 2240cdf299242268 |
| fm_S1_ppo_lr1e-4_s3 | 64375864fd770dfe | bbdf7ae17fb9d19e |
| fm_S1_ppo_lr1e-3_s1 | 76a8315fab17952e | b5e8a2e38151c9e9 |
| fm_S1_ppo_lr1e-3_s2 | ab1d84df7b05b2d1 | 2bdb09ffe5fca80e |
| fm_S1_ppo_lr1e-3_s3 | bf979fbda7139bf8 | e6ef2685894e54ce |

## 2. (b) Scorers, and why their settings equal the reported v5rule payloads

| lane | scorer (deployed sha256 now = the E1 pin in `~/uav_e1/pins.json`) | working dir |
|---|---|---|
| CPU | `~/uav/experiments/multiseed_campaign/ablation_eval.py` 4209f20e1cb174ba0e3155b477ed76a92a765c45be22f324120f0ef98efd7410 | that directory |
| IsaacLab | `~/rescore_il/eval_v6_isaac_sb3.py` 2e129e3fbaf98960f16335869ebdfb77537837f9dc4b409376e0fe445e3857fd | `~/rescore_il` |

Both are the evaluators the arm's 30 final payloads were scored with; the interpreters are the four pinned in `pins.json` and `R.check_pins` re-checks all of it
before the first eval. Settings, read from the stored payloads that `resultsV3/v5rule/per_seed.csv` names for the S1 PPO rows, seeds 1 to 3, all four stacks
(12 payloads, checked 2026-10-11):

- CPU (9 payloads): `eval_seed 900`, `episodes 100`, `spawn_jitter 0.1`, `reward_mode dnorm`, `train_reward_mode dnorm`; the checkpoint is `best_eval_model/best_model.zip`.
  The stored command is `v6_rescore_v5rule.sh`: `ablation_eval.py --sim --scenario --algo --ckpt <best> --reward_mode <the payload's> --episodes 100 --seed 900 --spawn_jitter 0.1 --out`.
  The driver builds the very argument list `e1_run.argv` builds for the final scoring, with `--ckpt` set to the best model; the arm used it for the 30 final payloads.
- IsaacLab (3 payloads): `eval_seed 900`, `episodes 100`, `spawn_jitter 0.1`, no `reward_mode` key (the evaluator has no such flag), `train_reward_mode dnorm`,
  `select_by reward`, `screen_n_candidates 21`. The stored command is `v6_il_ppo128_eval.sh` rule 5: `--task --algo ppo --ckpt_dir <run>/ckpt --select_by reward --episodes 100 --seed 900 --spawn_jitter 0.1 --out`.
- **The IsaacLab screen path with this very evaluator already reproduced stored v5rule payloads:** `compare.txt` ends
  "il_compl: 40 reproduced, 0 failed, of 40" (20 of them best-rule, among them the five il_S1_ppo best payloads), scorer sha 2e129e3f (`rescore_il_compl.sh`, pilot il_S1_ppo_s2 best).
- The stored reference payloads for the CPU controls are byte-equal on host_A (`~/v6_rescore_v5rule/{cf,fm}_S1_ppo_s1.json`, `~/v6_gpb_ppo_reunify_eval_v5rule/gpb_S1_ppo_s1.json`)
  and in the payload mirror (sha256 51cff3e7, 8187690d, 6ec56482).

The only differences from the final scoring are the checkpoint argument and, for IsaacLab, `--ckpt_dir ... --select_by reward` in place of `--ckpt`. The driver also sets
`PYTHONDONTWRITEBYTECODE=1` in the evaluator's environment so that scoring writes no `.pyc` beside the pinned evaluators; no other variable differs from `e1_run.env_for`.

## 3. The driver (new file, written after the PASS of this plan)

`tune_best.py`, a new file that imports `tune_run` and `e1_run` unchanged (tune_run.py acd0f1e3 and its pins are not touched, so no repin).

- `check` (no eval): the inventory of section 1 against `PREREG_BEST_inputs.tsv`; refuses on any missing best model, any candidate count other than 21, any sha difference,
  any existing `score_best/` content; runs `R.check_pins` and `check_pins_tune`.
- `score --phase ctl|cpu|il`: the three phases of section 6; writes only under `~/uav_e1/tune/score_best/`: `payloads/<run>.json`, `<run>.log`, `verdicts.jsonl`, `launcher.pgid`,
  `sha_before.txt`, `sha_after.txt`, `control_check.json`.
- `judge_best(payload, run, train_verdict, inputs)`: the flags of `judge_score` (eval_seed 900, episodes 100, spawn_jitter 0.1; `reward_mode dnorm` on the CPU lane; on the
  IsaacLab lane `train_reward_mode dnorm`, `train_reward_mode_source` = the run's own meta.json, scorer sha256[:16] = the il_harm pin), `contract_hash` = the training run's, and:
  CPU `ckpt` = the run's `best_eval_model/best_model.zip`; IsaacLab `select_by reward`, `screen_n_candidates 21`, `ckpt` one of the 21 candidates, and the `screened` list names exactly the 21 file names.
  A payload that fails is a failed verdict; nothing is re-scored without the auditor.
- Tests (TDD, written first, in `test_tune_best.py`): each refusal above; the argv for each lane (CPU = `e1_run.argv` with the best path; IsaacLab = the `--ckpt_dir --select_by reward` list);
  the output directory is new and nothing under `score/` or `runs/` is written (fake roots; no test names a real `resultsV3` or `~/uav_e1` path); phase gating (cpu and il refuse
  without a passing `control_check.json`); the before/after hash check fails on a changed byte; mutants of every guard in a scratch copy. The driver is audited on a `git archive` copy, not the live tree.

## 4. (c) Placement

- CPU stacks: `taskset -c 20-27 nice -n 10`, `--par 8` for the main phase and `--par 3` for the controls; the evaluator's own `nice -n 10` as in `run_score`. Never CPUs 0-7 (peer session, then free), never 8-19 (pas S5 trains there and its scoring and spread follow).
- IsaacLab: after the CPU phases end, one eval at a time, `CUDA_VISIBLE_DEVICES=1` from `env_for`, `R.idle_wait` before every eval (waits for an empty card, never shares), CPUs 20-27. Never GPU 0.
- RAM: the CPU phase and the IsaacLab phase run one after the other, as the 30 final payloads did; the 12 GB slice cap holds (the final scoring at `--par 8` and the IsaacLab evals fit it).
- Launch: `setsid nohup taskset -c 20-27 nice -n 10 python3 -u tune_best.py score --phase <p> --pgid-dir ~/uav_e1/tune/score_best >> ~/uav_e1/tune/score_best/lane.log 2>&1 < /dev/null &`, then `echo $!`/`ps -o pgid` and the file `launcher.pgid`;
  the group is recorded in the message to the auditor at launch. Stopped only by `python3 ~/uav_e1/tools/tune_run.py stop --pgid-dir ~/uav_e1/tune/score_best` (the recorded group), never by pattern.
- Off-limits as before: `~/pas`, `~/uav_pas`, ports 8900-11000, `~/uavdt_runs`, `~/uavdt_artifacts`, host_C.

## 5. (d) Outputs and what must stay byte-identical

Outputs: `~/uav_e1/tune/score_best/` on host_A (new, empty now), pulled afterwards to `data/score_best/` (beside `data/score/`). The driver hashes, before the first eval and after the last, and the auditor compares:

- the 30 final payloads `~/uav_e1/tune/score/*.json` (shas in `PREREG_BEST_inputs.tsv`, `final_payload` rows; they equal the repo's `data/score/*.json`, 30 of 30, checked 2026-10-11);
- `score_verdicts.jsonl` 46438dce9c9d90a5 and `train_verdicts.jsonl` (rows in the tsv); every `runs/*/final_model.zip`, `best_model.zip` and `ckpt/*` (inputs, read only);
- `tune_report.json` in the repo, sha256 7626e96de46f71a33921016dff5a35e2681d4f677d4c7c2333ea6c4888e374e1 (the pull and the report touch only `data/score_best/` and a new report file).

## 6. (f) The control check, before anything else is read

Measured already, no eval needed (2026-10-11, host_A): for each CPU stack the control's `best_model.zip` has the same `policy.pth` as the reported seed-1 `best_model.zip` (gpb cea79260, cf 114688e7, fm 1ed2e111), and the control's
`evaluations.npz` is byte-equal to the reported one, so the EvalCallback best is reproduced, not only the final. (The zip files differ in metadata, as the final models do.)

- Phase `ctl` scores the three controls (best rule) and writes `control_check.json`. For each stack the check is the pre-registered E1 comparator on the stored v5rule payload and the control's best payload:
  `compare_e1.compare_gate(stored, new)` has no defect other than `ckpt` (the control's own path, asserted to be its `best_model.zip`), or the only other difference is the contract stamp
  (`provenance_only`, which the fm control may show: stored 10c828cc, the control's training stamp 4bf95cdd). The headline `reach_success_rate` must equal the stored value (100, 100, 100) exactly.
- Phases `cpu` and `il` refuse to start unless `control_check.json` says pass for all three. If any stack fails: **STOP**, report the differing fields to the auditor and the PI, run nothing else, read nothing else.
  A failure would mean the best-rule evaluation of an identical policy is not reproduced, and no best-rule number of the arm could be trusted.

IsaacLab has no bit-equal control (GPU training); its 3e-4 reference is the three fresh runs, scored in phase `il`, with the reported v5rule rows (97, 0, 100) beside them.

## 7. (e) Pre-registered reading (written before any best payload exists)

The committed supplement paragraph (0d16392) is about the **final** checkpoint and says so. A result here is therefore a different rule, not a test of that sentence; it **cannot make the sentence false**.
It is compared as follows. A seed "attains" when Reach is at least 50 (the arm's definition, `PREREG_TUNE.md` section 6).

| cell | committed sentence (final) | agrees under the best rule if |
|---|---|---|
| gpb, cf, fm at 1e-4 | reached on every seed | 3 of 3 seeds attain (each stack, each rate) |
| gpb, cf, fm at 1e-3 | reached on every seed | 3 of 3 seeds attain |
| IsaacLab 1e-4 | 2 of 3 seeds | exactly 2 of 3 attain (which seeds is reported; final: seeds 1 and 2) |
| IsaacLab 1e-3 | none | 0 of 3 attain |
| IsaacLab fresh 3e-4 | none | 0 of 3 attain |
| CPU controls | bit-equal policy (final) | section 6 passes |

- Six CPU cells, three IsaacLab cells, and the controls: agreement is read per cell, with the per-seed Reach beside it. Any cell that does not agree is listed with its seeds; there is no pooling and no test (n = 3, smallest exact p 0.1).
- IsaacLab best-rule payloads re-roll the screen's draws; the stored IsaacLab rule-deltas carry a floor of about 3 points (gates.md). A seed whose Reach lies between 10 and 90 is flagged "intermediate"; the count still uses the 50 line.
- Known in advance, so that it is not read as a surprise: the reported cf seed 2 is 0 at final and **63** at best (`resultsV3/v5rule/per_seed.csv`), and the reported il seed 1 is 100 at final and 97 at best. Under the best rule the reported CrazyFlow 3e-4 cell attains on 3 of 3, so
  "CrazyFlow's reported seed 2 does not reach at that rate" is a statement about the final checkpoint only.
- What happens to the paper is the PI's decision after the report. If everything agrees, the report says so and the supplement stays as it is. If cells differ, the report gives the two rules side by side and says which clause would need "at the final checkpoint" to stay in; nothing is edited.

## 8. (g) Expected wall time

Measured on the arm's own final scoring and on the precedent: CPU final evals took 24 to 186 s each (fm 24 s, gpb 42 to 63 s, cf 39 to 186 s; the 21 ran in 3 min 45 s at `--par 8`); the best-rule CPU eval is the same single-checkpoint, 100-episode eval.
IsaacLab final evals took 8 to 20 s; the screen evaluates 21 candidates at 100 episodes, and the precedent best-rule evals of il_S1_ppo took under 1 min (short episodes) to 3 min (599-step episodes) each.

- Phase `ctl`: about 3 to 5 min. Phase `cpu`: about 5 to 8 min. Phase `il`: 9 evals, between 9 and 27 min. Total about 20 to 40 min of compute, plus the hash passes (about 1 min) and the pull. These are estimates from the numbers above, not a measurement; the per-eval time limits are the existing ones (CPU 16 h guard in `Context`, IsaacLab 4 h) and the report carries the measured walls.

## 9. Not done here

No training, no seeds beyond 1 to 3, no other scenario, no TD3, no change to `tune_run.py`, `tune_analyze.py`, the final payloads or the committed supplement. The report is a new file beside `REPORT_TUNE.md`.
