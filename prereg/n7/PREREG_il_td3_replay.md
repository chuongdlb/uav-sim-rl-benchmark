# PREREG: replay of two archived IsaacLab TD3 training runs (first 0.5 M transitions)

Registered 2026-11-13, before any launch, by runner on the maintainer's spec (choice "2 runs, first 0.5 M"). Draft until the maintainer's GO. The tooling is `n7_stock.py replay --upto` and `n7_td3_replay.py` (tests with fakes, a mutation pass in a scratch copy).

## Question

Does an archived IsaacLab TD3 training run repeat bit for bit when its original command is run again on the GPU that trained it? This is evidence for the Training-repeats row, TD3 half, which reads "--" today. It is a replay of two runs over their first 0.5 M transitions, not a statistical statement about TD3 on IsaacLab.

## The two runs and why

Candidates were all 15 archived IsaacLab TD3 task-reward runs of the s578 arm (S5, S7, S8 x seeds 1-5). Evidence for each, read on host_A on 2026-11-13: meta.json (card, trainer sha256, il_task_arm and il_course_arm sha256, contract hash, library versions), the sentinel and the logs (no `resume from`), the TensorBoard directory (one event file), the 80 periodic checkpoints (td3_62464 ... td3_4997120, contiguous, every 62,464 transitions), the run's log (no resume wording), the feeder's START line (core, card).

Chosen when registered: **il_S8_td3_s2** and **il_S7_td3_s2**. Replaced by Deviation 1 below: the pair that runs is **il_S8_td3_s2** (core 2) and **il_S8_td3_s3** (core 3).

| | il_S8_td3_s2 | il_S7_td3_s2 |
|---|---|---|
| record card (meta cuda_visible_devices) | 1 (RTX 5060 Ti) | 1 (RTX 5060 Ti) |
| launched | 2026-11-10 21:31:54 by the s25 feeder, `taskset -c 2 bash trial/task_trial_il.sh run`, GPU=1 | 2026-11-10 10:16:17, `taskset -c 21 bash trial/task_trial_il.sh run`, GPU=1 |
| archive | ~/s578_trial/s25/runs_il/il_S8_td3_s2 | ~/s578_trial/s25/runs_il/il_S7_td3_s2 |
| trainer | train_v6_isaac_sb3.py sha256 248f0f5c... = meta, = deployed today; IL_MD5.txt holds | same |
| il_task_arm / il_course_arm sha256 | aafa9431... / 9aa4d318... = meta = deployed | same |
| plant contract hash | 8d3ee729a7edc893 = meta = the stamp of today's evaluator payloads (IL S8 gate900, 2026-11-12) | 2f3d1660a997c069 = meta = today's stamp (IL S7 E23 payloads, 2026-11-13) |
| library versions | isaacsim 6.0.1.0, isaaclab 6.1.14, isaaclab_rl 0.5.5, torch 2.11.0(+cu130), numpy 2.3.1, stable_baselines3 2.9.0, gymnasium 1.2.1 = installed | same |
| not resumed | one tb event file, 80 contiguous checkpoints, no `resume from` in the sentinel or in the logs (the trainer truncates its sentinel at every start, so a count of START lines proves nothing and is not used) | same |
| time per checkpoint in the archive | 4.0 min (about 34 min to the 8th) | 9.4 min (about 75 min to the 8th; the original shared the host with other jobs) |

Two scenarios, different tasks and rewards (S8: dynamic pursuit; S7: maze), as registered. Reserve runs, same evidence: il_S5_td3_s4 (core 21, card 1, 9.7 min per checkpoint) and il_S8_td3_s3 (core 3; now chosen, Deviation 1). Seed-1 runs were launched by the trial's own waiter on two cores (17-18) and are not used.

## Launch rule

- The original command, unchanged, with the original 5 M budget (never `--timesteps 500000`): `taskset -c <one core> il6-venv/bin/python ~/s578_trial/il/train_v6_isaac_sb3.py --task T --algo td3 --seed S --num_envs 64 --timesteps 5000000 --reward_mode task --spawn_jitter 0.1 --out <new dir>`, cwd ~/s578_trial/trial, stdin /dev/null, stdout a log, no nice.
- Environment: OMNI_KIT_ACCEPT_EULA=YES, UAV_ROOT=~/uav_v6, CUDA_VISIBLE_DEVICES=1, CUDA_DEVICE_ORDER=PCI_BUS_ID, PYTHONDONTWRITEBYTECODE=1, OPENBLAS_NUM_THREADS=1, OMP_PROC_BIND=false, PYTHONPYCACHEPREFIX=~/s578_trial/pycache; the rest is inherited. The original launcher (`task_trial_il.sh`) also trains-then-evaluates; the replay runs only the training command it contains, the evaluations are not part of the question.
- One core, as the original: il_S8_td3_s2 on core 2 and il_S8_td3_s3 on core 3 (both are in 0-7/20-27). Card 1 only. GPU 0 and cores 8-19 are never used (peer session holds GPU 0 and cores 8-15; 16-19 are left alone, maintainer 11-13). Guards in the tool: it refuses unless CUDA_VISIBLE_DEVICES is 1 (in the child's environment and in the caller's), unless the core is in 0-7/20-27, unless a DRY_OK of the same plan exists that is at most 30 min old, if the DRY checks (re-run inside `launch`) fail now, if any IL trainer process is live (one run at a time), if the output directory exists, and if CUBLAS_WORKSPACE_CONFIG, PYTHONHASHSEED, OMP_NUM_THREADS, MKL_NUM_THREADS, NVIDIA_TF32_OVERRIDE or CUDA_LAUNCH_BLOCKING is in the child's environment (the launcher of record exports none). `watch --mode` has no default: `stop` or `hold` must be given. The child's full environment is recorded in `<run>.launch.json`.
- Launch differences from the original, listed: the original ran `taskset -c <core> bash trial/task_trial_il.sh run` started by the s25 feeder (the trainer a child of bash, in the feeder's session, the feeder's own environment inherited, its GPU/QUEUE/OUT/E variables set, stdout to the lane log); the replay is started from a shell session by the tool as the session and group leader itself after `taskset -c <core>` (no bash parent), with the launcher's exported variables only and its stdout in `~/n7/td3_replay/logs`. The environment of the original feeder-started process is not recoverable; the replay's is recorded.
- Output: ~/n7/td3_replay/<run>, new and empty; log ~/n7/td3_replay/logs/<run>.log; records `<run>.pgid`, `<run>.launch.json` (never overwritten).
- Stop: by the verified process group (leader pid = pgid, command line holds the trainer and `--out <dir>`, CUDA_VISIBLE_DEVICES=1), TERM, KILL after 30 s, when the first checkpoint at or above 500,000 transitions is fully written (a valid zip, last written 15 s ago or earlier): the 9th save, td3_562176. Time, step, checkpoint and the last TensorBoard step go to `<dir>.STOP_RECORD.json`. A run that ends before that checkpoint is a fault.

## Reading

`n7_stock.py replay --ref-dir <archive> --out-dir <replay> --upto 500000` (il6 venv python). It reads the checkpoints with a step at or below `upto` (the 8th save, 499,712, is the last) and the TensorBoard scalars at or below one bound, the replay's last logged step at or below `upto`, the same for every tag on both sides:

1. every TensorBoard scalar except time/fps is bit-equal (step and float64 bit pattern; NaN equals the same NaN, -0.0 differs from 0.0) at every step up to the bound, and every tag the archive logged at or below the bound is in the replay (a tag that stops early in the replay has its tail compared);
2. the replay has the archive's last checkpoint at or below `upto` (a shorter replay is a fault, never a success), and every checkpoint up to it is in both runs and tensor-equal in policy.pth, actor.optimizer.pth, critic.optimizer.pth and pytorch_variables.pth (serialized bytes may differ only if every tensor is bit-equal, A4.1); num_timesteps and _n_updates of the zip's `data` are equal when both have them; with `--final` (a run that reached 5 M) final_model.zip is compared the same way;
3. evaluations.npz, if either run has one (training writes none), is equal up to the bound.

Output is `replays up to <step>`, or `does not replay: <tag> first differing step N`, or `fault: <why>` (no checkpoint at or below `upto`, the replay's TensorBoard log ends before its last compared checkpoint, a file unreadable): a fault is not a reading. The tool also refuses when the archive and the replay are the same directory (realpath), when the archive is not under ~/s578_trial/runs_il or ~/s578_trial/s25/runs_il, and when the replay is not under ~/n7/td3_replay. Names and steps only, never values.

Before the reading, `n7_td3_replay.py pre` compares the replay's pre-training sentinel lines with the archive's, up to and including `model_built` (START arguments, uav_envs, il_task_arm, il_course_arm, v5_installed with the course parameters, spawn_jitter, action_space, env_wrapped, model_built): meta.json is written only after `learn()`, so it is not available at 0.5 M. A difference there stops the reading. For a run that reaches 5 M, `meta` compares the replay's meta.json with the archive's (configuration, trainer and arm sha256, GPU, libraries, the whole plant contract). The DRY computes today's plant contract with contract_stamp itself over the archive's module names under ~/uav_v6 (not borrowed from an evaluator payload) and compares its hash with the run's recorded one.

The registered reading is this one, at 0.5 M, taken when the 9th checkpoint exists. Anything longer is reported as `replays up to <step>` and is not registered.

## Paper consequence

- Both runs replay: the paper may say "IsaacLab TD3 training repeated bit for bit over the first 0.5 M transitions when two archived S8 runs were replayed on the GPU that trained them". The wording of the cell is the PI's decision.
- Either does not replay: the cell stays "--" and the result is reported to the PI as measured.
- Nothing is claimed for the other six TD3 runs, for later transitions (unless amendment 1 applies), or for another GPU.

## Amendment 1 (2026-11-13)

Only if both 0.5 M readings are "replays", each run may continue past 0.5 M up to the full 5 M without restarting: its process is not stopped at the 9th checkpoint. When this is planned, the two runs are run one after the other and each process is left going; nothing is killed at 0.5 M until the maintainer has read the comparison at the 8th checkpoint. The 0.5 M reading stays the registered one. A longer comparison is reported as `replays up to <step>` with that step, never as a replay of the whole run unless it reaches the last checkpoint and the final model (and then it is a second, unregistered reading). If the 0.5 M reading is "does not replay" or a fault, the run is stopped as above.

## Deviation 1 (2026-11-13, the maintainer, before any launch): "S7 s2 replaced by S8 s3 for time (maintainer, 11-13)"

The PI asked for speed; the maintainer chose two seeds of one scenario over two scenarios. The pair that runs is il_S8_td3_s2 (core 2) and il_S8_td3_s3 (core 3), one at a time on card 1, S8 s2 first; S8 s3 starts only after S8 s2's process has ended or been stopped on the maintainer's word. Evidence for il_S8_td3_s3 (read on host_A 2026-11-13, same checks as the table): record card 1 (RTX 5060 Ti); fed 2026-11-10 22:52:59 by the s25 feeder on core 3, GPU 1, `taskset -c 3 bash trial/task_trial_il.sh run`; archive ~/s578_trial/s25/runs_il/il_S8_td3_s3; trainer, il_task_arm and il_course_arm sha256 = meta = deployed; plant contract hash 8d3ee729a7edc893 = meta = today's stamp; libraries = installed; one tb event file, 80 contiguous checkpoints, no `resume from` in the sentinel or the logs; 5.6-6.5 min per checkpoint in the archive (about 45-50 min to the 8th save). The launch rule, the reading and the paper consequence are unchanged: the claim is about two archived IsaacLab TD3 runs of S8 (il_S8_td3_s2 and il_S8_td3_s3), nothing is claimed for other scenarios.

Launch mode (maintainer, same day): each run is watched with `watch --mode hold` (Amendment 1): no run is stopped at the 9th checkpoint, and no reading is taken, until the maintainer has the audit result of the compare tool and the launcher; the stop and the reading are then on the maintainer's word.
