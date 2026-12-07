# C1 pre-registration: do rotor-level TD3 collapses come from the truncation label? (red review N1)

Written and committed BEFORE any C1 code exists or runs, and before any control checkpoint is scored. Nothing below is changed after a result is seen.
maintainer's task of 2026-11-12; rule refined by the maintainer the same day (primary / secondary split, matched controls, reading stated in advance).

## 1. Question
Under Eq. 1 (the harmonized reward) the gym-pybullet and ProjectAirSim envs report tilt, bounds and arena kills as TRUNCATIONS (ProjectAirSim: `projectairsim_envs/figure8.py:157-171`, `_compute_terminated` is False
and every kill is in `_compute_truncated`). Stable-Baselines3 bootstraps gamma*V(s') on a truncation, and TD3's replay buffer stores `done = 0` for it (handle_timeout_termination), so a kill costs less than a
termination would, and the -30 end-far penalty (`training/common/ablation_train.py`, HarmonizedReward.step) is bootstrapped through. Every TD3 S1-S3 collapse of the matrix sits on cells with this property.
The test: re-train TD3 with only the label changed and see whether the collapse goes away.

## 2. Intervention (one flag, nothing else)
`--kill_as_termination` (default OFF; with it OFF every existing run, its command line, its meta.json and its contract stay byte-identical, proven by a test). With it ON the harmonized wrapper emits a kill that
happens before the env's own horizon T as `terminated=True, truncated=False`, using `kill_flags`, which is narrower than the task arm's `course_flags`/`task_flags`: it ONLY turns an env truncation before the env's own horizon into a termination and never touches an env termination (`course_flags` also turns an env termination at the timeout step into a truncation). A kill that coincides with the timeout step stays a truncation (one step in 600).
The reward is unchanged, the -30 stays. The code is deployed to a NEW tree, never over the matrix hub.

## 3. Runs
| cell | algo | reward mode | seeds | budget | flag |
|---|---|---|---|---|---|
| ProjectAirSim S3 (Figure-8 tracking) | TD3 | absclip | 1, 2, 3 | 1.5 M transitions | ON |
| gym-pybullet S1 (static waypoint) | TD3 | dnorm | 1, 2, 3 | 1.5 M transitions | ON |

Everything else is the matrix cell's own training command (same hyper-parameters, 1 env, gradient_steps 1, spawn jitter 0.1, same scenario constants); the launcher pins the matrix meta.json values and refuses a difference.
The pas ON runs use the CUDA-update arm (matrix pas S3 seeds 2 and 3 were that arm, `cpu_td3_1env_cudaupd`, 8.8 h and 10.2 h per 5 M); matrix pas S3 seed 1 was the CPU-update arm (`cpu_td3_1env`, 73.6 h per 5 M);
the earlier round that compared the two update paths ruled the update path out as a cause, so the control of seed 1 is comparable. gpb S1 runs on CPU (matrix: 18.6 h per 5 M, about 5.6 h per 1.5 M).

**Matched controls: no new training.** The matrix runs' own periodic checkpoints at 1.5 M, same seeds, flag OFF:
`~/v6_stage11/gpb_S1_td3_s{1,2,3}/ckpt/rl_1500000_steps.zip`; `~/uav_pas/runs/pas_tl_td3_seed1/pas_S3_td3_s1/ckpt/rl_1500000_steps.zip`, `~/uav_pas/runs/pas_td3gpu_h_a2/pas_S3_td3_s2/ckpt/rl_1500000_steps.zip`,
`~/uav_pas/runs/pas_td3gpu_h_a3/pas_S3_td3_s3/ckpt/rl_1500000_steps.zip` (all six exist). ON runs and controls are scored with the SAME evaluator and the same fields: 100 episodes, eval seed 900, spawn jitter 0.1,
the cell's own reward mode; fields `mean_ep_len`, `mean_reward`, the headline (`reach_success_rate` on gpb S1, `track_success_rate_gated` on pas S3).

## 4. Prediction
With the flag ON the collapse is escaped: the policy survives, i.e. its mean episode length at 1.5 M is above the collapse length. With the flag OFF (controls) the collapse is present at 1.5 M.

## 5. Decision rule
**Primary (decides).** For a cell, with the flag ON: mean episode length above **153 steps** at the 1.5 M checkpoint on **at least 2 of the 3 seeds**. That is the collapse escape the label hypothesis predicts.
**Control validity (a gate on the primary).** The matched controls must show the collapse: mean episode length **at most 153 steps on at least 2 of the 3 seeds**. If they do not, the test is VOID for that cell
(reported as void, not as a result in either direction).
**Secondary (reported, not deciding).**
- the return against the zero-action (hover) policy of the cell under the cell's own reward mode, and against the random policy's:

  | cell | zero-action policy | random policy | source (sha256 of the file) |
  |---|---|---|---|
  | gpb S1 (dnorm) | return 322.31 over 602 steps | -101.18 over 24.5 steps | `gpb_S1.json` (zero `aa90784e00f2fcc2ccb5...`, random `a59f2b26aa4baafa7538...`) |
  | pas S3 (absclip) | return 609.57 over 600 steps | -63.11 over 24.2 steps | `v6_pas_nulls_v2/pas_S3_{zero,random}.json` (zero `cde4a68ec93f36c643d2...`, random `01a547862dca632a4f96...`) |

  The hover is a demanding bar under Eq. 1 because the alive income pays for survival; it does not decide.
- the headline (Reach on gpb S1, gated Track on pas S3), per seed.

## 6. Reading, stated in advance
- Escape on **both** cells (primary met, controls valid on both): the label explanation is supported at this budget.
- Escape on **neither** cell (controls valid): the label explanation is refuted at this budget.
- Escape on **one** cell only: mixed, and the paper says so.
- A void cell contributes nothing; with one void cell the other cell is reported alone and the paper says so.

## 7. What is not changed after seeing data
The threshold (153), the 2-of-3 rule, the checkpoint (1.5 M, never a "best" or a later one), the evaluator, the seeds. No extra seeds, no longer budget, no re-run of a seed that did not escape. A run that crashes
for an infrastructure reason is re-run with the same seed and command and the first attempt is reported. The ON and control results are reported whatever they are.

## 8. Order of work
(1) this file committed; (2) code and tests (flag OFF byte-identical; flag ON emits terminated on a pre-horizon kill and keeps the timeout a truncation), a DRY; (3) the maintainer's audit of the plan and the code and his GO;
(4) the controls are scored first (six evaluations, no training); (5) the ON runs. Placement: gpb S1 x3 on host_B (nice 10, OMP 1, at most 3 vCPUs, /dev/shm); pas S3 x3 on the CUDA-update arm on GPU 1 with its servers on E-cores,
never cores 8-15 or GPU 0 while they are held, and sharing GPU 1 with the H3 IsaacLab lane only if memory allows.

## 9. Limits stated now
One budget (1.5 M of the matrix's 5 M), three seeds per cell, two cells; the matrix collapse is an observation at 5 M and the controls test whether it is already present at 1.5 M. The flag changes the label only: a result says
nothing about the reward shape, the TD3 hyper-parameters or the plant.

**Amendment of 2026-11-12, before any C1 code ran or any control was scored (stated limit, not a rule change).** The matrix pas S3 seeds 2 and 3 (CUDA-update arm) trained their gradient updates on card 0 (RTX 5070 Ti; PAS_TD3_ARM_README.md),
while the ON runs train on card 1 (RTX 5060 Ti). GPU training is not bit-reproducible across cards, so the control and the ON run of a seed differ by card as well as by the flag; the primary rule compares an outcome class (collapse length),
not a trajectory. The gpb S1 runs are CPU on both sides. The decision rule, threshold, seeds and checkpoint are unchanged.

**Amendment of 2026-11-12 (maintainer), before any run: gpb on host_A, and the pre-run checks.** The three gpb S1 ON runs run on host_A, the host and pybullet binary of the matrix controls, not on host_B. Pre-run checks:
paired OFF/ON rollout on the live plant; flag-OFF 30k repeat of gpb S1 seed 1 must equal the matrix run's first two evaluation points. A failure stops the test before any ON run. (The first relabelled kill comes within
the first episodes, long before any evaluation or checkpoint, so an ON run is not expected to equal its matrix run at those points; the 30k repeat is therefore run with the flag OFF: it shows that host, binary and hub
reproduce the matrix, and the paired rollout shows that the flag changes labels and nothing else.)

**Amendment of 2026-11-12 (audit F5), before any C1 run:** the matrix pas S3 seed-1 control was trained on host_C with the CPU gradient update (`cpu_td3_1env`; PAS_TD3_ARM_README), seeds 2 and 3 on host_A card 0 with the CUDA update. The gpb S1 ON runs run on host_A, the host and pybullet binary of the gpb controls (the host part is resolved by the 30k flag-OFF repeat). None of this changes what the rule concludes: it reads an outcome class.


**Amendment of 2026-11-12 (maintainer ruling after the launcher audit), before any C1 run: a void ON run, the decision in code, the control gate.** (1) A VOID ON run (zero relabels, wrong plant, an infrastructure failure that `postrun_problems` refuses) counts as NOT passing.
With no void run the cell reads PASS (mean episode length at the 1.5 M checkpoint above 153 steps on at least 2 of 3 seeds) or FAIL. With any void run the cell reads PASS only if at least 2 NON-void runs pass, and UNDECIDED otherwise: a void run never lets a cell read FAIL
on its remaining runs. (2) The control gate stays as written: the cell is VOID unless the matrix control's length at the 1.5 M checkpoint is at most 153 on at least 2 of 3 seeds (153.0 itself counts as collapsed; 153.0001 does not).
(3) Both rules are applied by `c1_runs.decide(cell, on_len, control_len, void_seeds)` (tests at the boundary: 153 against 153.0001, 2 against 1 of 3, the void cases), not by a person reading `mean_ep_len`.
The threshold, the 2-of-3 rule, the checkpoint, the evaluator and the seeds are unchanged. Also stated now: the pre-run checks are run through `c1_runs.py gate` (every check must return the literal `[]`); the paired rollout is taken with the random policy (kills)
and with the zero action (timeouts, so the live horizon is exercised), and the info values are compared bit for bit, not only the key names.

**Amendment of 2026-11-12 (maintainer ruling on audit A4), before any C1 run: infrastructure crashes (replaces the re-run sentence of section 7 where they differ).** An infrastructure crash that leaves no meta.json is re-run ONCE, with the same seed and the same command, into a new directory `<out>_r2` (the hub refuses to resume a run with the flag, and the DRY refuses an existing `--out`, so it is never the same directory). The re-run is the seed's run and enters `decide()`; the crashed attempt is reported beside it. If the re-run also crashes, or `postrun_problems` refuses either attempt, that seed is VOID and counts as not passing (the void-run amendment above applies).

**Clarification of the previous amendment (2026-11-12, maintainer, before any C1 run).** The sentence "or `postrun_problems` refuses either attempt, that seed is VOID" is replaced by: `postrun_problems` is applied to the run that enters `decide()` (the re-run when there is one, else the first run), and a seed whose entering run it refuses is VOID and counts as not passing. The re-run uses the same command as the first attempt except `--out <out>_r2`. The ON scoring line points at the `_r2` directory when it exists.

**Amendment of 2026-11-12 ~15:00 (maintainer), written AFTER the pas paired traces were seen and before any pas ON run: the pas pre-run trace rule.** The
pre-run check (i) asked the matrix-OFF and C1-OFF traces to be identical. On pas S3 with the random policy (3,000 steps, seed 7, horizon 600) they differed in
one whole episode. The maintainer then fixed the reading before the next measurement: if the matrix hub also differs from itself, the difference is pas's own
non-repeat; if not, C1 pas stops until the hub diff is read. Measured (`~/s578_trial/c1/out_pas/traces_pas{,2}/`, hub sha in each file):
- the matrix hub 57da71d2 against itself, same seed: one whole episode differs (episode 81, t 1-22); its repeat equals C1 OFF exactly ([]);
- the seed-1 control hub e9a2a673 against C1 OFF: one whole episode differs (episode 102, t 1-20); zero policy [];
- zero policy, every hub pair: []; C1 OFF against ON in label_only mode: [] on both policies.

This is the first branch. The pas trace rule, which replaces "identical" for pas only, is:
- the zero-policy traces of every matrix hub equal C1 OFF exactly;
- with the random policy, C1 OFF equals at least one matrix-hub trace exactly, and every other difference is confined to whole episodes (all steps of the episode, the same (episode, t) structure), at most one episode per 3,000-step pair, the same class the matrix hub shows against itself;
- C1 OFF against ON in label_only mode is [] on both policies.
The gpb rule is unchanged. Under this rule the pas pre-run traces pass. The pre-flight (contract 87857e048e1c204f, the controls') and the DRY gave no
problem. The three pas controls (`rl_1500000_steps.zip`, evaluator 0d322bb6) have mean episode lengths 9.0, 79.48 and 9.0, all at most 153, so the control
gate holds. The pas ON runs (GPU=1) start after the N7-FIX S8 arm leaves card 1.
