# S1 learning-rate arm: pre-registration

Written Sat 2026-10-10 12:55 +0700 by v6-train, on the PI's go ("go as you suggested", 2026-10-10), BEFORE any arm run exists. For the auditor's audit; no launch before it.
Nothing here changes a manuscript number; whether any of it enters the paper is the PI's decision after the readout.

## 1. Question

The benchmark fixes one learner setting for all four stacks (PPO, learning rate 3e-4) and reports S1 with a seed split on two stacks:
CrazyFlow 80 +- 40 and IsaacLab 40 +- 49 (Reach, mean +- population std over five seeds), against 100 on gym-pybullet and Flightmare. RQ3 asks which fixed
factors move a cell. This arm asks one thing of one factor: **does the S1 seed split, and the ceiling of the other two stacks, depend on the PPO
learning rate?** It is an extension of the RQ3 controls, not a retuning: one setting changes, every other one is the reported run's.

## 2. Design

PPO, scenario S1, final checkpoints, four stacks, three seeds (1, 2, 3, the first three of the reported five).

| learning rate | source | runs |
|---|---|---|
| 1e-4 | new | 4 stacks x 3 seeds = 12 |
| 3e-4 | the reported runs (seeds 1 to 3) | 0 new; scored by the same evaluator in E1 |
| 1e-3 | new | 4 stacks x 3 seeds = 12 |
| 3e-4 control | new | CPU stacks: seed 1 (3 runs); IsaacLab: seeds 1 to 3 (3 runs) |

30 runs: 21 on CPU (cf 7, gpb 7, fm 7) and 9 on IsaacLab. The control shows that the learning-rate copy of the trainer reproduces what is reported (section 5). The control runs FIRST in each CPU stack's queue. **Automatic fallback (the auditor, 10-10):** if a CPU stack's control is not byte-identical, fresh 3e-4 seeds 2 and 3 for that stack are queued at once in the same lane (+2 runs per such stack, at most +6), and that stack's 3e-4 cell becomes the three fresh runs; the reported runs are then context only. On IsaacLab the 3e-4 reference is always the three fresh runs (section 6).

## 3. What is held fixed

The training command of each reported run plus `--learning_rate`, from the launchers that produced them (`v6_pilot_b.sh` for CrazyFlow and Flightmare, the
`v6_gpb_ppo_reunify` wave for gym-pybullet, `v6_il_lane.sh` for IsaacLab) and each run's own `meta.json`: 5,000,000 transitions; reward mode `dnorm`;
training spawn jitter 0.1; CPU stacks `--device cpu`, 4 envs x 2048 steps, minibatch 256; IsaacLab 128 envs x 64 steps, minibatch 4096; network
256-256-128 tanh; n_epochs 10, gamma 0.99, GAE lambda 0.95, clip 0.2, entropy 0.01, value coefficient 0.5, gradient clip 0.5; the plant tree
(`UAV_ROOT=~/uav_v6`) and the interpreters the reported runs recorded. Seeds are the run's own seed. Nothing is tuned per stack.

## 4. The only code change

PPO's learning rate is hard-coded at 3e-4 in both trainers. `make_tune_trainers.py` builds copies of the two deployed trainers
(`~/uav/experiments/multiseed_campaign/ablation_train.py`, `~/uav_v6/train_v6_isaac_sb3.py`) by exact-anchor edits (it refuses a missing, duplicated or
already-patched anchor) and writes `tune_patches.diff`: a flag `--learning_rate` (default 3e-4), the PPO constructor reading it (TD3 untouched), and the
learning rate recorded in `meta.json` (a new key on the CPU trainer; the IsaacLab trainer's meta wrote the literal 3e-4 and now writes the flag). The
originals are not edited. The copies live in `~/uav_e1/tune/harness/<trainer>/` with every other `*.py` of the original directory symlinked, so bare sibling
imports resolve to the very files the reported runs used; originals, copies, siblings and tools are hashed in `pins_tune.json` and re-checked before each phase.

## 5. Checks (per run, then per arm)

Per run, after training (`check_run`): `final_model.zip` exists; `meta.json` carries the requested learning rate, 5,000,000 timesteps and the run's seed; no
`resumed_from`; every other `meta.json` key equals the reported run's (machine, timing, GPU name and best-eval reward aside); the contract's protocol and
band equal the reported run's; **and the plant hash is the one E1's seed-900 scoring of the reported run carries for that cell** (a recorded hash alone does not
prove the same plant; it may differ from the hash the reported run trained under for a scenario module edited since, the provenance-only difference of E1, and
the scoring payload must carry the training run's hash). A run directory with files but no `final_model.zip` is a partial run and is refused, never resumed. A
run that fails a check is excluded and listed, then re-run once from scratch in a new directory only with the auditor's agreement.

Per arm: **the control.** On the CPU stacks the 3e-4 seed-1 run must reproduce the reported seed-1 policy weights byte for byte (`policy.pth` inside the
`final_model.zip`); CPU training is deterministic on the reported path, but the reported CrazyFlow runs trained before later edits to modules its hub loads
(E1's provenance-only rows), so identity is a measurement, not an assumption. If a stack's control is not identical the fallback of section 2 applies
automatically. On IsaacLab GPU training is not bit-reproducible and differs by card (the reported runs trained on GPU 0, the arm trains on GPU 1), so the three 3e-4
runs are the IsaacLab reference and the within-arm noise reference; the reported runs are shown beside them seed by seed.

Scoring: each final model is scored at eval seed 900, 100 episodes, spawn jitter 0.1, by the pinned E1 evaluator of its row group (`cpu_harm`, `il_harm`),
whose payload must carry the training run's plant hash, its own checkpoint and the reported scoring flags.

## 6. Readout (descriptive; three seeds per cell)

With three seeds a side the smallest attainable exact permutation p is 2/20 = 0.1, so **no test-based or ordering statement is made.** Per stack and rate:
the per-seed Reach, the mean, the number of seeds that attain (Reach at least 50) and whether all three do. Then, only these: (a) on CrazyFlow and IsaacLab,
how the number of attaining seeds at 1e-4 and at 1e-3 differs from the 3e-4 reference of that stack, which is **the reported runs on a CPU stack whose control
was byte-identical and the three fresh 3e-4 runs everywhere else, always on IsaacLab** (the reported IsaacLab runs trained on another card; they are shown as
context with the seed-by-seed basin match, that is whether the fresh and the reported seed fall on the same side of 50); (b) whether gym-pybullet and Flightmare
stay at the ceiling (every seed at least 90) at both rates; (c) the control. Run-to-run noise of the IsaacLab basin is read from the fresh 3e-4 runs, not assumed.

## 7. Operations

Slice: CPUs 20-27 at nice 10; GPU 1 for IsaacLab only (idle wait before every run, never shared); outputs only under `~/uav_e1/tune`; RAM under 12 GB for the
slice, so the IsaacLab lane and the CPU lane run one after the other unless the pilot shows both fit. Sequence: audit (done for the design, 10-10); **60 minutes'
notice to v6-airsim and their repin transcript; then the pilot** (4 runs of 100k transitions, one per stack, `--pilot`) whose report to the auditor carries steps per
second, resident memory, the learning rate in each `meta.json` and the full `check_run` output against the reported meta (to show any key not foreseen); **the lanes
start only after the auditor's reply to that report**; then scoring and the readout. The lanes hold CPUs 20-27 for about 11 to 13 hours, so the pas pilot runs on 8-19 for that
time. Stop only by the recorded process group. Off-limits: ~/pas, ~/uav_pas, ports 8900-11000, ~/uavdt_runs, ~/uavdt_artifacts, and host_C (reserved for v6-airsim). Time: reported wall-clock
hours per run on host_A were gym-pybullet 1.2 to 1.7, CrazyFlow 2.9 to 4.7, Flightmare 0.5 to 1.0 and IsaacLab 0.3; on E-cores I expect about 1.5 to 2 times that, so about 8 to 10
hours for the 21 CPU runs on 8 lanes and about 3 hours for the IsaacLab runs; the pilot replaces this guess with a measurement.

## 8. Not tested here

Other scenarios, TD3 (its rate is 1e-3 and is not varied), other seeds, learning-rate schedules, other PPO settings (clip, epochs, entropy, batch), more than
three seeds per cell. A result is about S1 PPO on these four stacks, not about the learning rate in general.
