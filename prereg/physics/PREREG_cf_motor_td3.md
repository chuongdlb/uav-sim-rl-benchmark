# PREREG: CrazyFlow TD3 commanded per rotor (cf_motor), S1-S8 x seeds 1-5

Written 2026-11-26 before any run of the 40, on the PI's word relayed by the maintainer. Companion of `PREREG_cf_motor.md` (the PPO arms) and its Amendment 2.

## 1. Question
Does the per-rotor command interface (crazyflow `Control.rotor_vel`, `training/common/cf_motor.py`; the action map is the contract's DC 0.7992 / DD 0.1004 map, thrust_i = (1 + u_i) W/4) change CrazyFlow TD3 against the matrix's own CrazyFlow TD3 cells (attitude setpoints, `physics_variant` base)?

## 2. Design: one change from the matrix cf TD3 cells
The matrix cf TD3 cells (resultsV4 `per_seed.csv`, `cf_S?_td3`, final model; arms `cpu_td3_1env`, `course_f800_cpu_td3_1env`, `task_cpu_td3_1env`) are the comparator and are NOT re-run. The 40 new runs differ from them in `--physics_variant cf_motor` and nothing else:
- trainer `training/common/ablation_train.py` of the cf_motor extension's deploy tree (sha256 2dc41526...), whose TD3 constructor equals those of the matrix harnesses (course arm `harness_td3`, `s578_trial/harness`) line for line: learning rate 1e-3, buffer 300 000, learning starts 10 000, batch 256, tau 0.005, gamma 0.99, train_freq 1 step, gradient_steps 1, Gaussian action noise 0.1, net 256-256-128; 1 env, CPU, 5 000 000 steps, spawn jitter 0.1, eval every 15 000 steps (10 episodes), best and final checkpoints;
- reward per scenario as the matrix TD3 rows: S1, S2 dnorm; S3 absclip; S4, S6 course (K_P 80, G 200, C 500, c_rem 1, F 800); S5, S7, S8 task (**S8 is task for TD3**, absclip for the PPO arm);
- interpreter `~/uav/cf032-venv` (crazyflow 0.3.2), contract 9f074e60cb2508ea, the 23 plant files pinned by `b2/plant_9f074e60.sha256`, the tree digest of the cf_motor extension (G1-G3 passed there; this tree is a copy of it plus this kit).
- Evaluation: `training/common/ablation_eval.py`, 100 episodes, eval seed 900, spawn jitter 0.1, the scenario's matrix reward, under both checkpoint rules (final decides; best reported).

## 3. Proof, printed before the runs (`cfm_td3/smoke_meta_diff.txt`)
A 16 000-step smoke of each of S1-S8 (seed 1) on host_A; its meta.json against the matrix cf TD3 seed-1 meta of the same scenario (`cfm_td3/matrix_meta/`), field by field (`meta_diff.py`). Declared differences only: `physics_variant`, the `plant_library` record (the action-interface block; absent in the older matrix metas), `contract.uav_root`, the interpreter path (S4's matrix run was on another host), `best_eval_reward`, `steps_per_s`, `wall_clock_h`, and, in the smoke, `timesteps`. Result: 0 unexpected differences on all eight scenarios; every hyper-parameter, reward, course parameter, jitter, eval frequency, contract module hash and library version field is equal. The same diff is run on every finished run's meta.json by `cfmt_record_check.py` (algo td3, n_envs 1, n_steps None, gradient_steps 1, reward per scenario, course_params, contract, plant, interface record rotor_vel).

## 4. Reading (nothing chooses a wording after a number)
`cfm_td3_stats.py`: per scenario and per rule the five per-rotor seeds against the matrix TD3 row, the rule of `physics_stats` as in `cf_motor_ext_stats.py` (two-sided exact permutation over 252 splits, detected iff p < 0.05 and |difference| >= 10 points; classes detected_up / detected_down / both_high / both_at_floor / undecided), difference = per rotor minus matrix, headline per scenario (S1 S2 reach; S3 track gated; S4 S6 completion; S5 S7 S8 task completion). Final model decides; best is reported. A class other than detected is not equality.

## 5. Runs, scoring, exclusions
40 runs, one per CPU (taskset, nice 10), longest scenarios first; each scored (final, best) as soon as it is DONE; every payload judged by the record check, a failing payload is moved aside and counted as SCOREFAIL. No run is excluded after seeing a number. A run that fails is restarted once from step 0 (second failure stops the arm and is reported). Heat and memory rules wait, never kill; STOP by the recorded pgid only. Nothing goes into resultsV3/V4; the record goes to its own directory on branch `cf-motor-td3`.

## 6. Not claimed
That any difference is caused by the interface alone beyond what the one-change design supports; anything about PPO from this arm.

## Amendment 1 (27-11-2026, before the host_C runs started): a second host for 12 unstarted runs
Decision of the PI (relayed by the maintainer). On host_A the 28 running cells are untouched; the 12 runs not yet started (S5 seeds 4-5, S3 seeds 1-5, S1 seeds 1-5) were taken out of the host_A queue (`next.idx` 28 -> 40 under `queue.lock`, pre-split `queue.txt.pre_split` kept) and are trained on host_C (24-core Xeon E5-2697A v4, VM, no temperature sensor). Nothing else of this PREREG changes: the deploy tree is the byte-identical host_A tree (`find ... | sha256sum` equal, `CFM_CODE_SHA256SUMS` and the plant pins pass), same interpreter versions (crazyflow 0.3.2, jax 0.11.1, SB3 2.9.0, torch 2.13.0+cpu, numpy 2.5.2), same recipe, 1 thread per run, `taskset`, nice 10, CPU, 5 M steps.
Declared overlay (kit files, `cfm_td3/host_C/overlay_env.diff`): run names end `_cf_motor_host_C`; the memory gate is MemAvailable >= 5846 MiB (4 GiB + the measured ~1.75 GB RSS of one run) instead of 16 GiB; the heat gate reads 0 because the VM has no coretemp. Starts are staggered 60 s so the gate sees each run's memory.
Proof: 16 000-step smoke of S1, S3, S5 (seed 1) against their host_A twins, `meta_diff` per field (`cfm_td3/host_C/smoke_meta_diff_host_C.txt`): only host-path fields (uav_root, python_exe, plant_library paths), `steps_per_s` and `wall_clock_h` differ.
Reading: CPU training repeats within a host, not across hosts; the host is recorded per run (run name suffix `host_C` / `host_A`). The 12 host_C cells are analysed with the same rule as the other 28; the readout lists the host per seed, and a cell with seeds from both hosts (S5) is marked as such. No run is dropped because of its host.
