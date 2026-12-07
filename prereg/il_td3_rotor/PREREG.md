# PREREG: IsaacLab TD3 under the per-rotor interface (arm R), S1-S8 x seeds 1-5

Written 2026-11-27 by the runner, before any run of this arm exists. Decision: the PI (relayed by the maintainer, 27-11). Nothing goes into resultsV3/V4; the record goes to `data/` on branch `il-td3-rotor`.

## 1. Question
The matrix IL TD3 row commands a body wrench `[collective, mx, my, mz]` (`uav_envs.v6_actuation.v6_wrench`). Does the same TD3 learner, on the same cells, behave differently when it commands the four rotors (the interface of `il_ppo_rotor_interface`, `il_interface.py`, DC 0.7992, DD 0.1004, mixer ARM_REF 0.05, KAPPA_REF 0.00593893393599368, sha256 10fe87f6...)?

## 2. Design: one change from the matrix IL TD3 cells
40 runs, `il_S{n}_td3_s{seed}_rotor`. Everything is the matrix cell's: trainer `train_v6_isaac_sb3.py` (sha a4b997c8..., the IL-R hub of `~/ifc20/hub`, HUB_SHA256SUMS), `--algo td3 --num_envs 64 --timesteps 5000000 --spawn_jitter 0.1`, TD3 recipe of the trainer (lr 1e-3 constant, buffer 300 000, learning_starts 10 000, batch 256, tau 0.005, gamma 0.99, NormalActionNoise 0.1, net 256-256-128, train_freq 1 step, gradient_steps = num_envs = 64), moment_scale and every env override as the matrix cell trained (the trainer applies them itself; S6 `num_obstacles 15`), reward per cell as the matrix row:

| scenario | reward (matrix IL TD3 arm) | flags |
|---|---|---|
| S1 S2 | dnorm (`il_td3_64env`) | `--reward_mode dnorm` |
| S3 | absclip (`il_td3_64env`) | `--reward_mode absclip` |
| S4 S6 | course F 800 (`course_f800_il_td3_64env`) | `--reward_mode course --course_K_P 80 --course_F 800` (G 200, C 500, c_rem 1 are the arm's defaults, recorded in meta) |
| S5 S7 S8 | task (`task_il_td3_64env`) | `--reward_mode task` |

The only added flag is `--interface rotor`. Schedules tied to the total timestep budget: none in the learner (learning rate and exploration noise are constant, learning_starts is a fixed 10 000); the only quantity that depends on `--timesteps` is the checkpoint spacing, `save_freq = timesteps // (num_envs x 80)` env steps = 62 464 transitions, 80 periodic checkpoints `td3_<k x 62464>_steps.zip` (best + final + periodic are kept; the trainer prunes only the replay-buffer snapshots, as in the matrix).

## 3. Proof, printed before the runs
16 000-step smoke of every scenario (seed 1, card 0): its meta.json against the matrix IL TD3 seed-1 meta of the same scenario, field by field (`smoke_meta_diff.py`, result `smoke_meta_diff.txt`): declared differences only (the interface block and its sha256s, trainer sha, host paths and GPU, `timesteps`, timing, and the first-step shaping diagnostics `course_/task_first_step_max_abs_shaping`, which measure the first env step under the command interface). The interface block equals the one of the IL-R PPO run `il_S3_ppo_s1_r` on every key. `if_check.py run` (this directory) passes all eight smoke runs: recipe, 6 016 gradient steps, 83 checkpoints of 192 transitions, contract hashes, pins. The same checker judges every finished run (full budget: 78 125 env steps, 5 000 000 transitions, 4 990 016 gradient steps, 80 checkpoints).

## 4. Lanes, memory, CPU
Four lanes as the IL-R PPO kit: r0a r0b on card 0, r1a r1b on card 1 (RTX 5070 Ti / 5060 Ti), one worker per lane, seed-major queue, claims by noclobber, startup-hang watchdog and freeze watchdog as the kit, heat wait at 96 C, memory floor MemAvailable 8 GiB + the measured peak of one run (the kit starts a run only above this; the first runs record the peak). A run that fails is not re-run, except one startup hang (moved aside, re-run once under the same name); any other failure writes STOP_<lane> and ends that lane. No resume (a TD3 resume does not restore the replay buffer of the straight run). CPUs: see the lane table in the launch message; host_A has no CPU that is not pinned by the cf_motor TD3 pool, so a lane either shares CPUs with pool workers (`IF_CPU_SHARE=1`, a slowdown of those workers) or waits for freed CPUs.

## 5. Scoring and reading
Each finished run is scored by the kit's `if_score.sh`, both rules, 100 episodes, eval seed 900, spawn jitter 0.1, the hub evaluator (sha 93a0fe85...): final (`final_model.zip`) and best (the 80 periodic checkpoints + final screened by mean return, then a fresh 100-episode rollout, the matrix's rule); payload grammar of `il_ppo_rotor_interface` judged by `if_check.py payload`. Reading (nothing chooses a wording after a number): per scenario, the five per-rotor seeds against the five matrix IL TD3 seeds, two-sided exact permutation over 252 splits, detected iff p < 0.05 and |difference| >= 10 points; a class other than detected is not equality. Final decides; best is reported.

## 6. Not claimed
That any difference is caused by the interface beyond what the one-change design supports; anything about PPO from this arm; any ranking of stacks.
