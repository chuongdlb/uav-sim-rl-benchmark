# CrazyFlow PPO on the GPU simulator for equal wall-clock: pre-registration

**STATUS: DRAFT for the maintainer's review** (then an independent audit, the smoke and the PI's GO). Written 2026-11-23 by runner on branch `cf-wallclock` (worktree `uav-wt-cfwc`), before any run
of this arm. The PI's word (relayed by the maintainer, 2026-11-23): the host_F (<ip>) trains this arm; install the CUDA venv; no separate throughput probe, the kit's own smoke measures the throughput
and sets the budget. Nothing is written to `resultsV3/` or `resultsV4/`. The sister arm for IsaacLab has the same design and the same readout rules.

## 1. Question

The referee's objection (reviewer A, r96) is that an equal 5 M-transition budget penalises GPU-batched simulators. CrazyFlow PPO in the matrix runs on the CPU (4 environments x 2,048 steps) and takes a median
**4.46 h** per run (main.tex rubric table); the median of the four CPU stacks' PPO medians is **2.2 h** (2.185). CrazyFlow also has a GPU-vectorised path (`--cf_vec`: ONE crazyflow `Sim` of N worlds on the card).
**The question: given about the wall-clock of a median CPU-stack PPO run (2.2 h, training and its in-training evaluations together), what does CrazyFlow PPO attain on S1-S8 when it collects on the GPU at 128 worlds x 64
steps with the matrix's update recipe, a budget set by the wall-clock, and the matrix's scoring (attained under the paper's rule of r97: a seed at or above 50 and, on S5 and S6, a five-seed mean at least 10 points
above CrazyFlow's blind floor, 37 and 43)?** It is read beside the matrix row of CrazyFlow PPO, which stays as reported.

## 2. What the records show (read before any run)

**The matrix row of CrazyFlow PPO** (`resultsV4/per_seed.csv`, cells `cf_S<k>_ppo`, final checkpoint; `resultsV4/v5rule/per_seed.csv`, `v5rule_best_eval`, the EvalCallback's best model), seeds 1-5, 100 episodes, eval seed 900,
jitter 0.1, trained on the CPU (`--device cpu`, JAX on the CPU):

| cell | arm / reward | headline | final, seeds 1-5 | mean | seeds >= 50 |
|---|---|---|---|---|---|
| S1 | `cpu_ppo_4x2048`, dnorm | reach_success_rate | 100 / 0 / 100 / 100 / 100 | 80.0 | 4 |
| S2 | same, dnorm | reach_success_rate | 100 / 100 / 99 / 100 / 100 | 99.8 | 5 |
| S3 | same, absclip | track_success_rate_gated | 100 x 5 | 100.0 | 5 |
| S4 | `course_f800_cpu_ppo_4x2048`, course (K_P 80, F 800) | completion_rate | 90 / 100 / 20 / 100 / 100 | 82.0 | 4 |
| S5 | `task_cpu_ppo_4x2048`, task | task_completion_rate | 53 / 54 / 39 / 50 / 59 | 51.0 | 4 |
| S6 | course | completion_rate | 48 / 45 / 41 / 52 / 47 | 46.6 | 1 |
| S7 | task | task_completion_rate | 100 / 89 / 100 / 100 / 100 | 97.8 | 5 |
| S8 | task | task_completion_rate | 93 / 95 / 92 / 94 / 93 | 93.4 | 5 |

Attained under the r97 rule: S1, S2, S3, S4, S5 (mean 51.0 = floor 37 + 14), S7, S8; **not S6** (a seed at 52 but mean 46.6 = floor 43 + 3.6). Reliable: S2, S3, S7, S8. The readout reads these rows from the files
(`cw_readout.py --matrix-dir resultsV4`), not from this table. Contract hash of the matrix plant: `9f074e60cb2508ea` (S1-S3 seeds 1-3 of the matrix carry an earlier stamp `81b0178833aa653a`; this arm's checker
requires, of every `--cf_vec` training process, the stamp `d6c3476f29fc4e9a`: the matrix plant's twelve module digests (the ones that give `9f074e60cb2508ea` on the CPU path) plus `crazyflow_envs.shared_vec_env`, which only the GPU path loads; measured on the box in the first smoke; the checker compares the twelve digests one by one. The scoring payloads, produced by the per-env CPU evaluator, carry `9f074e60cb2508ea`).

**The recipe of that row** (all rows, `ablation_train.py` md5 17ccf281): SB3 PPO, net [256, 256, 128], Tanh, SB3's default orthogonal initialisation, learning rate 3e-4, gamma 0.99, GAE 0.95, clip 0.2, entropy 0.01, value
coefficient 0.5, gradient-norm clip 0.5, **10 epochs, minibatch 256**, **4 environments x 2,048 steps = 8,192-transition rollouts**, 5 M transitions, an EvalCallback (10 fixed-spawn episodes) every 15,000 steps
that keeps the best model, 20 periodic checkpoints, spawn jitter 0.1 in training, JAX and the policy on the CPU.

## 3. The arm: GPU collection at 128 worlds x 64 steps, a budget set by the wall-clock

**Changed, together:** the collection topology (4 CPU environments x 2,048 steps -> **128 worlds x 64 steps on ONE GPU `Sim`**, the same 8,192-transition rollout), the device (policy and update on the card, JAX simulator
on the card), the **budget** (section 4) and the **evaluation cadence** (an evaluation every budget / 100 steps: **about 100 selection candidates per run instead of the matrix's 333**, 5 M / 15 k; the PI 2026-11-23). The reason is cost: the first smoke (S1 S2 S3 S4 S6, 4 lanes) measured one in-training evaluation at 14-23 s (median 17.5 s), so 333 evaluations would take 5,831 s = 74% of a 7,920 s run and leave about 6.2 M training transitions, 1.25 times the matrix's 5 M. With 100 evaluations they take about 1,750 s and the same wall-clock buys about 3.6 times the matrix's transitions. **Reading:** the final-checkpoint reading is primary; the best-checkpoint reading (selected from about 100 candidates, three times fewer than the matrix's) is secondary and is reported with that difference stated. **Kept:** the network, all PPO constants,
minibatch 256, 10 epochs (so the gradient steps per transition equal the matrix's: 32 minibatches x 10 epochs per 8,192-transition rollout, 0.039 per transition), the reward of each cell, spawn jitter 0.1, the
trainer and the evaluator (byte copies of the matrix harness, `hub/`), the scoring. **A difference from the matrix cell is read as the joint effect of the GPU collection topology (a 64-step horizon in 128 worlds instead
of a 2,048-step horizon in 4), the device (JAX and CUDA torch on the card; the cuBLAS/cuDNN patch versions differ from the matrix venv, section 11) and a larger budget at about equal wall-clock (S7 excepted, section 4); it is not attributed to any of them alone.** The 100-evaluation cadence (against the matrix's 333) affects the best reading only; the EvalCallback's in-training selection runs in the CUDA process, so the best checkpoint is selected on GPU physics (it decides nothing). The horizon matters for PPO (the GAE horizon, the number of independent trajectories per update); the
09-06 smokes found the S1 hover result to depend on it; this arm does not separate the two.

| flag | matrix cell | this arm |
|---|---|---|
| `--device` / `--cf_vec` / `--cf_sim_device` | cpu / off / (cpu) | **cuda / on / cuda** |
| `--n_envs` / `--n_steps` | 4 / 2048 | **128 / 64** |
| `--ppo_batch_size` | 256 (the hub's rule off `--cf_vec`) | 256 (explicit, equal) |
| `--timesteps` | 5,000,000 | **`CW_STEPS` = 15,073,280** (92 blocks of 163,840; section 4) |
| `--eval_freq_steps` | 15,000 (333 evaluations per 5 M) | **`CW_STEPS` / 100** (about 100 evaluations) |
| reward flags, `--spawn_jitter 0.1`, `--algo ppo`, PPO constants | | unchanged |

**The environment** (installed 2026-11-23, the PI's word): `~/cfgpu/venv` on the host_F, the 73 pins of the matrix cf venv (`~/cf032_freeze.txt`) with `torch==2.13.0+cpu` -> `torch==2.13.0+cu129`; the matrix env's `nvidia-*-cu12`
pins conflict with torch+cu129's own, so they were left to the resolver: **the only differences from the matrix freeze are torch and its nvidia dependencies** (cublas 12.9.2.10 -> 12.9.1.4, cudnn 9.25.1.1 -> 9.20.0.48,
nccl 2.31.2 -> 2.29.7, nvshmem 3.7.2 -> 3.4.5; added: cuda-bindings, cuda-pathfinder, cuda-toolkit, cufile, curand, cusparselt, nvtx, triton). JAX, crazyflow 0.3.2, SB3 2.9.0 and every other package equal the matrix pins. Checks:
`torch.cuda.is_available()`, a CUDA matmul, `jax.devices()` = CudaDevice, `SharedSimVecEnv` self-check deviation 2.8e-9. Numerical caveat: the cublas/cudnn patch versions differ from the matrix env's (the matrix ran JAX on
the CPU anyway). The evaluator runs on the CPU (`JAX_PLATFORMS=cpu`), the matrix's reporting path, so a policy trained on the GPU is scored on the matrix's simulator path.

**Scenarios and the two trainer deviations.** All eight scenarios run on `--cf_vec`. The hub trainer is the matrix trainer (sha256 `0f9575bd...`, the matrix's own harness) with **exactly two groups of edits**, applied by `make_hub.py` from anchored replacements and pinned
by sha (`make_hub.py --diff` prints them): (1) the two blanket refusals of `--reward_mode task` under `--cf_vec` are replaced by comments (their stated reason concerns the vectorised classes of `vec_env.py`, which `--cf_vec` does not use: its worlds are facades of the per-env scenario classes, so task mode reads the same per-world
attributes as on the CPU path); (2) **training spawn jitter 0.1 under `--cf_vec`**: the matrix trainer did not pass the jitter to the facade wrapper chain although `meta.json` recorded it; the arm installs `SpawnJitter` on every world through a facade-aware branch (draw at the start of a reset as on the per-env path, the world re-spawned through the coordinator at the draw)
so every episode spawns at the same draw as its per-env twin. Besides these, `meta.json` gains `wrapper_stack`, `shared_vec_env_sha256` and the S8 fp-boundary total over all worlds. The golden test `cf_vec_golden_task.py` (per-env CPU path against the shared sim, jitter 0.1, all eight scenarios with their cell rewards, scripted goal-seeking, waypoint, dithering and contact
sequences, exact flags on CPU, coverage minimums) must PASS on the box on CPU and CUDA before the marker `cf_vec_task_ok` is created there; the kit refuses S5, S7, S8 without it. **One budget `CW_STEPS` serves all eight scenarios**, set from the smoke median over all eight; S5, S7 and S8 may take longer per run than S1-S4 and S6 (their per-world task reward is more Python), so "about equal wall-clock" is calibrated on the median of
the eight scenarios, not on each run.

## 4. The budget

**Run time = training + its in-training evaluations**, because the matrix's run hours include the EvalCallback's cost (about 40% of a short-episode run in 09-06). A run of `T` transitions takes `T / tps + 100 x t_eval` seconds
(`tps` the training throughput without evaluation, `t_eval` the cost of one evaluation of 10 episodes). **`CW_STEPS` is the whole number of 20-rollout blocks (163,840 transitions; 20 equal checkpoints) that makes the MEDIAN run time over
the scenarios equal 7,920 s (2.2 h)**, the same for every scenario and seed (not a time cutoff). It is set from the smoke's measurement (section 7) under the launch's lane concurrency, never typed from a paper estimate;
the launch refuses a budget whose projected median is outside 2.2 h +- 15% (1.87-2.53 h). **"About equal" means** within 15% of the median of the four CPU-stack median operational hours (2.185 h), measured with all lanes of the
launch running on the one card; the comparison is operational, not a controlled throughput benchmark; it is a property of this host (an i7-10700K, 8 cores, slower per core than host_A's 14700K) and lane count, as the IsaacLab arm's is of
host_A's two lanes per card. The checkpoints are saved every `CW_STEPS` / 20 transitions (mid-rollout, so a checkpoint's label overstates its updates by up to one rollout, as in the matrix).
**Registered budget (the PI 2026-11-23): `CW_STEPS` = 15,073,280 transitions for every scenario and seed** (92 blocks of 163,840; three times the matrix's 5 M), the median-of-eight recommendation of the 4-lane smoke (median training 2,394 transitions/s, one evaluation 15.8 s). **S7 is slower than the others** (its per-world task reward runs over 28 obstacles in Python: 989-1,023 transitions/s against 2,000-3,600 elsewhere): at this budget an S7 run takes about 17,300-17,900 s (4.8-5.0 h), 2.2 times the equal-wall-clock target; that is accepted and disclosed, S7 is the one scenario of the arm whose wall-clock is not equal to the CPU stacks' (the other seven project 6,000-9,700 s). **The registered budget is fixed whichever lane count is chosen; the launch is on 3 lanes (the PI 2026-11-23) with the 3-lane stamp below; the 4-lane records are not stamped for launch.** The smoke acknowledges it explicitly (`CW_SLOW_OK=S7`, stamped `slow_ack` in SMOKE_PASS); any other scenario above 11,880 s (2.2 h + 50%) stops the smoke.
**Smoke at the launch's lane count (3 lanes, 2026-11-23 22:19-23:02, SMOKE_PASS):** training transitions/s and one evaluation (s): S1 2,943 / 13.4, S2 3,638 / 18.6, S3 2,815 / 14.8, S4 3,281 / 17.9, S5 2,315 / 8.1, S6 2,210 / 25.0, S7 1,023 / 26.0, S8 2,234 / 11.5; projected run time at 15,073,280 (s): S1 6,457, S2 6,004, S3 6,832, S4 6,379, S5 7,321, S6 9,322, S7 17,329, S8 7,900; **projected median 7,076 s (1.97 h, 10.7% below the 7,920 s target, inside the 15% rule)**; card peak 1,558 MiB, MemAvailable minimum 23,995 MiB. (The 3-lane median would recommend 16,056,320; the registered budget is the one above.)

## 5. Runs, scoring, plant

Seeds 1-5 x all eight scenarios: **40 runs** (one launch, no phases); named `cf_<S>_ppo_s<seed>_cw`. Harness: the matrix's own `ablation_train.py` (sha256 `0f9575bd...`; the hub's patched copy is `5b55ad56...`, pinned in `HUB_SHA256SUMS`, which every training and every scoring job re-checks, and which `ablation_eval.py` of the same hub imports), `ablation_eval.py` (`0d322bb6...`, the scorer sha every
matrix payload names), `contract_stamp.py`, `plant_library.py`, `cf_motor.py`, byte copies of host_A's `~/s578_trial/harness`. Plant `~/uav_v6` on the box (the `crazyflow_envs` and `uav_envs` `.py` trees have digests equal to host_A's:
`aa4fb8f9110a00a4`, `6654d36ede8df2b8`; the run's `meta.json` must carry contract hash `d6c3476f29fc4e9a` (the twelve matrix modules + the shared-sim module) and a passing `plant_library` stamp). Scoring exactly as the matrix: 100 episodes, eval seed 900, jitter 0.1;
**final = `final_model.zip` decides; best = `best_eval_model/best_model.zip` (the EvalCallback's selection from about 100 candidates, the matrix's best rule) and match = the 7th of the 20 periodic checkpoints (`ckpt/rl_5275648_steps.zip` at the registered grid of 753,664; the one nearest the matrix's 5 M budget) are reported beside and decide nothing.** The match reading is 'same transition budget as the matrix, GPU shape': it is scored for all 40 runs with the same evaluator and printed beside the matrix cell. Headlines as in section 2.

## 6. Readout and reading (`cw_readout.py`; nothing chooses a wording after seeing a number)

As for IsaacLab: per scenario and rule the five per-seed headlines of the arm beside the matrix row, means, k/5 at or above 50, **attained and reliable under the paper's rule of r97** (`blind_floor.py` and `tables/pid_r2.json`,
byte copies of the paper's module and record, branch `r94-edit` commit `5e304f27`; CrazyFlow floors S5 37, S6 43; the readout refuses if the record disagrees with the printed floors), the paper's detection rule of the arm
against the matrix cell (exact permutation over 5 + 5, DETECTED iff p < 0.05 and a difference of at least 10 points; **NOT_DETECTED is not equality**), what the rule could have seen given the matrix cell, and the attained counts
with the by-seeds-alone count beside. Given the matrix row, **a HIGHER detection is possible only on S5 and S6; on S1, S2, S3, S4, S7 and S8 only a drop can be detected, and the attained count can only gain on S6** (the readout prints this from the matrix row: an arm at 100 on every seed against the cell); S2, S3 and S7 sit at or near 100. The final checkpoint decides; the best and the match readings are printed in their own blocks and enter no count of the READING line. A registered cut (seeds 1-3) is a progress check only and is labelled as such (three-seed count not comparable; the matrix row restricted to the same seeds beside).
**What is not claimed:** that equal wall-clock is the right budget; that a difference is due to the GPU topology, the horizon, the device or the budget alone; anything about a different number of worlds (128 only; no sweep);
anything about TD3, other stacks or the physics of GPU against CPU JAX.

## 7. Gates (`cw_smoke.sh`, fixed before any run)

For each scenario of the phase, two short trainings through the pool's own scripts, all lanes at the same time: `a` (one in-training evaluation) and `b` (ten), 327,680 transitions (40 rollouts) each. From the two `steps_per_s` of the
trainer's meta: `t_eval = (W_b - W_a) / 9`, training time `W_a - t_eval`, `tps = T_smoke / (W_a - t_eval)` (`cw_budget.py`). The `b` runs are scored (final, best and match, 5 episodes). SMOKE_PASS requires: every record and payload accepted;
the card's peak memory below 22,528 MiB; the lowest MemAvailable at or above 6,144 MiB (about 2.5 GB per process on a 30 GB box); all lanes seen running at the same time; a positive `t_eval` for every scenario; and, when `CW_STEPS` is set,
a median projected run within 15% of 7,920 s; a scenario projected above 11,880 s fails the smoke unless named in `CW_SLOW_OK` (then stamped `slow_ack`); `cw_smoke.sh resume` re-reads the records of a finished smoke that failed such a gate without retraining. It stamps the hub sha, the number of worlds and lanes, the medians and **the recommended `CW_STEPS`**; `cw_launch.sh` refuses unless the hub, worlds and lanes equal the stamp and the
projected median of the registered `CW_STEPS` is within tolerance.

## 8. Lanes, hours, ETA

One card, `CW_NLANES` lanes (the smoke's: 3 stamped; the card is not the limit, 1.6-2.1 GB used, the 8 cores are): each lane one core (its two threads, cores 1-7 of the box; core 0 stays with the OS), JAX memory fraction `0.9 / lanes` per process,
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. A run takes 1.7-2.6 h of training and evaluations (S7 about 4.8 h) plus scoring (final, best and match, 100 episodes each on the CPU, about 15-20 min). **40 runs: about 31 h on 3 lanes (sum of the projected run times of one seed 67,544 s x 5 / 3), about 25 h on 4 lanes.** The queue is seed-major (the seeds 1-3 cut is a prefix).

## 9. Failure and stop rules

As for IsaacLab except that **there is no resume** (the cf trainer's own resume restarts its EvalCallback; not registered): a training that fails the record check is not re-run, its partial run is moved aside (`runs_dead_*`),
`STOP_<lane>` is written and that lane's worker ends; the other lanes go on and the maintainer decides; one exception: a startup hang (no first output byte after 180 s with flat CPU ticks) re-runs from step 0 once. An evaluation that fails
or whose payload is rejected is set aside and re-run once; a second failure stops the lane. **Freeze watchdog:** a job with no progress (its log and `evaluations.npz`, rewritten at every evaluation, both unchanged) for 1,800 s and flat CPU ticks
over 60 s is a freeze: its group alone is terminated (status 99) and the run fails. A worker waits (never kills) while the package is at 96 C, MemAvailable is below 6 GiB, the card has a foreign compute process or less than 3 GiB free, or anything
foreign is pinned to or busy on the lane's CPUs. Ops rules of the box: nothing deleted, other projects' processes and files untouched, kills only by recorded pgid and only on the PI's word.

## 10. Files

`cw_env.sh`, `cw_proofs.sh`, `cw_smoke.sh`, `cw_launch.sh`, `cw_worker.sh`, `cw_score.sh`, `cw_stop.sh`, `cw_check.py`, `cw_budget.py`, `cw_readout.py`, `make_hub.py` + `hub/`,
`blind_floor.py` + `tables/pid_r2.json`, `ilmu_gpu_check.py`, `b2_host_check.py` (byte copies), `testdata/` (the real cf S5 run of the matrix, the model of the records), `README.md`, tests `test_cw_kit.py` and `test_cw_shell.py`.
Deploy to `~/cfwc/{hub,kit}` on the box.

## 11. Open points

1. The patched trainer, the golden test and its exemptions (CUDA threshold straddles, nearest-obstacle slot swaps, the near-rest velocity-direction mask) go to the audit with the kit; no launch before it.
2. The lane count: 3 (stamped by the 3-lane smoke) or 4 (a stamp from a resume of the 4-lane smoke records); the budget is the same.
3. 128 worlds only (no probe): the throughput at 64 or 256 worlds is not measured.
4. The cublas/cudnn patch versions differ from the matrix env's (section 3).

## Amendment 1 (2026-11-24, before any host_A run): a second training host

The PI, 2026-11-24 about 16:20: move part of the queue from the host_F to host_A to finish sooner. Written before any host_A training, after the host_A smoke (stamp `~/cfwc/smoke/SMOKE_PASS` on host_A, `tol_waived 1`) and before reading any further result.

1. **Host.** host_A (i7-14700K; RTX 5070 Ti and RTX 5060 Ti, treated as one pool, their per-lane rates being within noise of each other), 4 lanes, 2 per card, JAX memory fraction 0.45, `XLA_PYTHON_CLIENT_PREALLOCATE=false`. The venv's freeze equals the host_F's (81 packages, empty diff); the `crazyflow_envs` and `uav_envs` digests and the hub's `HUB_SHA256SUMS` are those of the host_F; the golden suite passes 81/81 on host_A's CPU and on each card. Kit `0905b5b2` on host_A (the host_F keeps `e4ef8c5c`, unchanged while its workers run).
2. **Units.** host_A takes S7, S6, S8 and S5 at seeds 4 and 5, and S3 and S4 at seed 4, each only if still unclaimed on the host_F at GO time. They are claimed there first by `cw_split_claim.sh run` (noclobber, content `lane host_A`); a unit the host_F already started is TAKEN and stays there. Nothing on the host_F is killed, edited, moved or deleted. The other units stay on the host_F.
3. **Budget and wall-clock.** `CW_STEPS` stays 15,073,280 on both hosts: the number of transitions is the treatment, and the wall-clock only set it on the host_F. host_A projects about 1.5 to 2.2 times the host_F's rate per lane (median projected run 3,299 s against 7,920 s), so the registered ±15% wall-clock gate is waived for host_A only (`CW_TOL_WAIVE=1`, recorded in the stamp). The paper states the wall-clock from the host_F's runs.
4. **Records.** Each run carries a host-record file (the trainer is byte-pinned and its `meta.json` has no host field). The checker accepts both venvs' interpreters, the readout derives each payload's run directory from its run's interpreter and prints the TRAINING HOST of every run. The host decides nothing.
5. **Confound, stated before the result.** GPU training is not bit-reproducible across hosts. On S5 to S8 seeds 1 to 3 are trained on the host_F and seeds 4 and 5 on host_A, so host and seed group coincide within those scenarios; on S3 and S4 one seed is on host_A. The rule, the comparator and the reading of section 6 are unchanged and read all five seeds together; a per-host split is reported descriptively, without a test.
6. **Failure.** Section 9 applies on host_A. A unit claimed for host_A that host_A cannot run stays claimed on the host_F; moving its claim aside (`mv -n`, never a delete) to re-run it there needs the maintainer's word.

### Amendment 1b (2026-11-24 about 19:10, before any of these units ran)

From 18:07 the host_F's lanes wait on another project's scoring jobs on the shared card (the kit's wait-never-kill rule), so the five units still unclaimed there, S1:5, S2:4, S2:5, S3:5 and S4:5, move to host_A by the same claim mechanism (Amendment 1, item 2) and run after host_A's first ten units on the same 4 lanes. Everything else in Amendment 1 holds. The host_F keeps only the units it has already started. Host and seed group now coincide on S1 and S2 (seeds 4 and 5, or seed 5, on host_A) as well as on S3 to S8; the reading is unchanged.

### Amendment 1c (2026-11-24 about 19:25, before any of these units ran)

Amendment 1b is withdrawn. The other project left the host_F's card at 19:08 and stays on host_A's card 0, where it holds two of host_A's four lanes before each training start. The five units S1:5, S2:4, S2:5, S3:5 and S4:5 are therefore trained on the host_F after all. Their host_A claims are moved aside there (`mv -n`, not deleted), and the host_F's pool is relaunched with its own kit `e4ef8c5c` and its stamped 3 lanes. host_A keeps the ten units of Amendment 1. For the host/seed confound, Amendment 1, item 5 holds as written.
