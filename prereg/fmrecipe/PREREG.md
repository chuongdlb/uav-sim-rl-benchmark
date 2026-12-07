# Flightmare PPO recipe probe (pre-registration)

Registered 2026-11-22, before any code of this kit runs, before the audit and before any run. The maintainer's decisions of 2026-11-22 fix the scenarios, the base and both arms (section 2); the values of the arms are the maintainer's.

Branch `fm-ppo-recipe`. Nothing here is written into `resultsV3` or `resultsV4`; folding anything into the paper waits for the PI's word.

## 1. Question

A blind reviewer noted that the paper's recipe and library levers (collection shape, minibatch) were probed on IsaacLab only, so the claim that such levers move results as far as the stacks differ rests on one stack. This probe asks the same kind of question of one inexpensive CPU-bound stack, Flightmare: do two recipe levers, changed one at a time from the matrix recipe, move Flightmare PPO scores under the paper's detection rule?

It is a probe of whether the levers move Flightmare, not a tuning study and not a comparison of effect sizes between stacks.

## 2. Design

All of it is the matrix except the one lever of each arm.

| item | value |
|---|---|
| stack, algorithm | Flightmare, SB3 PPO, device cpu, spawn jitter 0.1 |
| scenarios | **S3** (figure-8 tracking, matrix reward `absclip`, headline `track_success_rate_gated`) and **S5** (obstacle navigation, matrix task reward at its defaults K_P 80, G 200, C 500, c_rem 1, F 800, headline `task_completion_rate`) |
| seeds | 1-5, every arm |
| budget | 5,000,000 transitions |
| plant | today's, contract hash `4bf95cdde2d7cdc5` (stamped by the smoke, every run and payload must carry it); UAV_ROOT `~/uav_v6`, interpreter `~/uav/fm-venv/bin/python` |
| code | the canonical `training/common/ablation_train.py` plus one anchored change (`make_hub.py`): `--ppo_batch_size` is honoured on every path (the canonical file honours it under `--cf_vec` only), unset it is the canonical 256, and the flag's help text says so (two changed lines in all). `ablation_eval.py`, `contract_stamp.py`, `plant_library.py` byte for byte. Pinned by `hub/HUB_SHA256SUMS` |
| arm **base** | the matrix recipe, re-run on this host on today's plant: 4 worlds x 2048 steps (8,192 transitions per update), minibatch 256, 10 epochs, lr 3e-4, gamma 0.99, GAE 0.95, clip 0.2, ent 0.01, net [256, 256, 128] Tanh, no flag beyond the scenario's reward |
| arm **R1** (collection shape) | `--n_envs 16 --n_steps 512`: 16 worlds x 512 steps, the same 8,192 transitions per update and the same minibatch 256; only the worlds x length split changes |
| arm **R2** (minibatch) | `--ppo_batch_size 4096`: minibatch 4,096 (IsaacLab's script-recipe default; the shared matrix recipe uses 256 on every stack), so 2 minibatches per epoch (20 gradient steps per update) instead of 32 (320); everything else as base |
| runs | 2 scenarios x 3 arms x 5 seeds = **30** (base 10, R1 10, R2 10). Names `fm_<S>_ppo_<arm>_s<seed>_fmr` |
| scoring | the matrix protocol with the canonical `ablation_eval.py`: 100 episodes, eval seed 900, spawn jitter 0.1, the scenario's matrix reward, at `final_model.zip` (**final**, decides) and at `best_eval_model/best_model.zip` (**best**, reported) |

Why S3 and S5 (maintainer, 2026-11-22): the matrix's Flightmare PPO on S1 and S4 is 100 on all five seeds, so a lever could only show a drop and would need at least four of five seeds to flip; S3 (0 on all five seeds; the budget study shows Flightmare tracks at 10 M, so a recipe could unlock it at 5 M) and S5 (35, 63, 4, 38, 31; mean 34.2, mid-range) can move either way. The choice rests on the matrix values only, not on any result of the arms.

The matrix values are not replaced and not re-scored: they were trained at plant hashes 6ce9df35 and 10c828cc (S3) or 4bf95cdd (S5), and the base is re-run here on one host on one plant, so that the arms are compared with a base that shares their host and their plant. The matrix values are printed beside the base.

What also changes with R1 and is part of the lever: the training environment seeds are per rank (16 ranks instead of 4), and the best-model evaluation cadence is 937 x 16 = 14,992 transitions instead of 15,000 (`eval_freq = 15,000 // n_envs`). Neither is controlled. The per-rank environment seeds are seed + rank, so the streams of different seeds overlap (base already shares seed .. seed + 3 across seeds; R1 shares more); the arms differ in this by design of the lever and the overlap is not controlled either.

## 2a. Corrections before the smoke (2026-11-22, after the independent audit, before any run)

The audit of the kit (PASS with fixes) changed, and nothing else: the R2 label (4,096 is IsaacLab's script-recipe default, not its matrix value); the ETA (30-40 min per run); the smoke now refuses any plant hash other than `4bf95cdde2d7cdc5` (it had accepted any hash the three smoke runs shared); the smoke now runs the same CPU, sibling, occupancy and memory guards as the launcher; two granted CPUs that are hyperthread siblings of one core are refused; the hub sha is checked again by every job; the readout applies the record checks of section 6 to every payload and run (pins from SMOKE_PASS, HUB_SHA256SUMS, the interpreter and UAV_ROOT) and prints the floor / ceiling sentence of section 5; check rejections are logged per run; the process environment adds `SCIPY_ARRAY_API=1` and `$HOME/uav/lib` as the matrix launchers had it. No arm, scenario, seed, rule or class changed.

## 3. Host and resources

host_A (i7-14700K), the matrix's own interpreter and plant tree. One run per granted CPU (one core each, nice 10, `taskset`), none of CPUs 20-27, no hyperthread sibling of a granted CPU busy, MemAvailable >= 32 GiB at launch. The CPUs, the slot count and the ETA are written into the launch report (the matrix's fm PPO ran at about 2,000-2,900 steps/s, so about 30-40 min per run). Nothing is throttled; heat is reported, not acted on. Stop only by the recorded process group and only on the PI's word.

## 4. Smoke (the only start before the GO)

`fmr_smoke.sh`: three short runs on S5 (base, R1, R2), 16,384 transitions each (two PPO updates), on three granted CPUs. It writes `SMOKE_PASS` only if each run's meta carries its arm's n_envs / n_steps / minibatch, the task reward at its defaults, python_exe, `resumed_from` null, and all three carry one contract hash. Nothing is scored. A failed smoke stops the work.

## 5. The reading (registered here, decided at the final checkpoint)

The paper's detection rule. For each scenario and each arm in {R1, R2}: the two-sided exact permutation test over the five per-seed scores of the arm and the five of the same-host base (all 252 splits; p = the share of splits whose absolute mean difference is at least the observed one, tolerance 1e-9); **detected iff p < 0.05 and the means differ by at least 10 points**.

Classes per (scenario, arm), decided at the final checkpoint:
- `DETECTED_LOWER` / `DETECTED_HIGHER`: detected, arm below / above the base.
- `NOT_DETECTED`: not detected. This is not equality.
- `INCOMPLETE`: any of the ten payloads of the pair (five of the arm, five of the base) is missing, unreadable, rejected by the record check, or its checkpoint path or the run's own `meta.json` (`n_envs`, `n_steps`, `ppo_batch_size`, `seed`, `scenario`) names another run or another configuration than the arm's. A pair with `INCOMPLETE` is not read; there is no partial test.

The best checkpoint is read by the same rule and printed; it decides nothing. The same-host base is also compared with the matrix values by the same rule and printed (`DETECTED` there means the base does not repeat the matrix on this host and plant; the arms are still read against the base, and the matrix is not replaced). The base of a scenario is read before any arm is interpreted (readout order: table, base against matrix, arms).

Registered summary (the code prints it with counts only filled in): "The rule detects a difference from the same-host base at the final checkpoint on {k} of 4 arm-scenario pairs", followed by the four classes. Wording for the paper, if the PI folds it, follows the classes: a pair that is `DETECTED_*` reads "{arm} changes Flightmare PPO on {scenario} by {diff} points (exact permutation p {p})"; a pair that is `NOT_DETECTED` reads "no difference detected", and a pair that is `INCOMPLETE` is not mentioned.

Not claimed: that the levers move Flightmare as much as they move IsaacLab or any other stack (the effect sizes of different stacks, scenarios and levers are not compared); that a `NOT_DETECTED` pair means the lever has no effect; anything about seeds other than 1-5, other scenarios, other values of the levers or the 20 M budget. On S3 the matrix scores are 0 on all five seeds: if the same-host base is also 0 on all five, only a higher arm is detectable there (a floor), and the reading says so; the S5 base can move either way.

## 6. Record checks (nothing is skipped)

- Hub: `sha256sum -c HUB_SHA256SUMS` before every launch; `make_hub.py --check` in the tests.
- Run (`fmr_check.py meta`): sim, scenario, algo, seed, timesteps 5,000,000, n_envs, n_steps and `ppo_batch_size` of the arm, reward mode of the scenario, device cpu, spawn jitter 0.1, no resume, no recipe switch, physics variant base, `course_params` = the task defaults on S5 and none on S3, python_exe = the matrix interpreter, contract hash = the smoke's; `final_model.zip`, `best_eval_model/best_model.zip`, `evaluations.npz`.
- Payload (`fmr_check.py payload`): sim, scenario, algo, reward mode, eval seed 900, 100 episodes, jitter 0.1, ckpt path, numeric headline, contract hash, uav_root, and the scorer's sha256 = the deployed `ablation_eval.py`. A rejected payload is moved to `eval/rejected/` and the run is `SCOREFAIL`.
- A run that fails is reported to the maintainer and is not retried or resumed; a replacement is a fresh `--out` after the maintainer's word.

## 7. What the audit should look at

1. R1 = 16 x 512 and R2 = 4,096 as the maintainer's values; R1 keeps the transitions per update equal (the paper's IsaacLab pair, 128 x 64 against 256 x 16, halves the rollout as well: 8,192 against 4,096).
2. The single patch of the hub and that the unset path equals the canonical (the tests parse each arm's flags with the hub's own parser and compare the minibatch rule with the canonical's).
3. The record checks of section 6 and the INCOMPLETE rule.
4. The permutation test equals the repo's (`emit_il_upd_table.perm_test`) on the same inputs.
5. The occupancy and CPU guards (copied from the TD3 warm-up kit and the physics B2 host check).
6. Whether the S3 floor needs a sentence beyond the one in section 5.
