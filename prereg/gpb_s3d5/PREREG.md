# gym-pybullet S3 normalizer control: pre-registration

Written 2026-10-30 by the authors (worktree `uav-wt-gpb-s3d5`, branch `gpb-s3-d5`) for the independent audit, on the PI's
approval of 2026-10-30 (relayed by the coordinator, maintainer): "a gym-pybullet S3 PPO control with the fixed
normalizer: 5 seeds, CPU, on host_A", to launch only after the external audit session's last host_A evaluation window ends, Saturday 31 October
afternoon at the earliest. It is registered when committed, before any control run, smoke on host_A, or score. Nothing here changes a
matrix cell: the matrix's gym-pybullet S3 PPO rows stay as reported, and the control is reported beside them. Whether and where it
enters the paper, and the final wording, are the PI's decision; section 8 fixes the wording proposed for each outcome. The fold into
resultsV3 is a separate, later the PI decision.

Register throughout: numbers are "reported", our own re-runs "repeat" (never "reproduce"), never "no effect", never "outperforms".

## 1. Question

The matrix trains gym-pybullet S3 under a reward whose distance terms are divided by the start distance to the figure-8 reference
(about 0.5 m), while CrazyFlow, Flightmare, IsaacLab and ProjectAirSim divide by a fixed 5 m (main.tex L219, L312; supplement sL206;
L479 lists "the gym-pybullet S3 normalizer" among the harness choices that were not aligned and whose effect is not measured). Both
r39 referees ask for this to be closed (reviewer A F-M3: required, or gym-pybullet S3 withdrawn from the outlines and the abstract; reviewer B
O-M2: recommended, or the gym-pybullet S3 pairs dropped). The control asks one thing: **under PPO, within the matrix budget, does
giving gym-pybullet S3 the other stacks' fixed 5 m normalizer, and changing nothing else, move the gym-pybullet S3 cell or the S3
pairs that involve gym-pybullet?**

## 2. What the code and the records already show (read before any run)

- **The comparator is the matrix cell `gpb_S3_ppo`**, rows `resultsV3/per_seed.csv` (final rule) and `resultsV3/v5rule/per_seed.csv`
  (best rule), seeds 1-5, metric `track_success_rate_gated`, contract `b55af58f0f85228f`, `reward_mode` and `train_reward_mode`
  `dnorm`, arm `cpu_ppo_4x2048`, sources `v6_gpb_ppo_reunify_eval{,_v5rule}/gpb_S3_ppo_s{1..5}.json`. The runs are
  `host_A:~/v6_gpb_ppo_reunify/gpb_S3_ppo_s{1..5}` (trained 2026-09-22, the gym-pybullet PPO re-unification wave, gates.md "gym-pybullet
  PPO S1/S2/S3 re-trained on the unified plant"); their meta.json, final and best zips and evaluations.npz are mirrored at
  `v6_runs_bestfinal/host_A/v6_gpb_ppo_reunify/` and equal the host_A MANIFEST lines and, on 2026-10-30, host_A's own bytes
  (20 of 20, ssh call 1; `matrix_pins.sha256`).

  | seed | final Track | final Track ungated | final mean error (m) | final mean episode | best Track | best Track ungated |
  |---|---|---|---|---|---|---|
  | 1 | 0 | 6 | 0.742 | 155.7 | 0 | 34 |
  | 2 | 0 | 0 | 0.957 | 602.0 | 0 | 0 |
  | 3 | 0 | 0 | 2.167 | 160.2 | 0 | 4 |
  | 4 | 0 | 0 | 1.200 | 478.5 | 0 | 1 |
  | 5 | 100 | 100 | 0.076 | 602.0 | 100 | 100 |

  Cell mean 20.0 under both rules; one seed of five attains (Track >= 50), none is reliable.
- **The matrix recipe** (each matrix meta.json; the hub `training/common/ablation_train.py`): `--sim gpb --scenario S3 --algo ppo
  --seed s --timesteps 5000000 --spawn_jitter 0.1 --device cpu --reward_mode dnorm`; hub defaults n_envs 4 (DummyVecEnv), n_steps
  2048 (rollout 8,192), batch 256, 10 epochs, learning rate 3e-4, gamma 0.99, GAE 0.95, clip 0.2, entropy 0.01, value 0.5, grad norm
  0.5, net 256-256-128 Tanh, EvalCallback every 15,000 transitions over 10 episodes, about 20 checkpoints, physics base, no
  VecNormalize, no curriculum, the gym-pybullet S3 spawn pinned to (0, 0, 0.5) by `build_env`. Achieved length 5,005,312 transitions
  (611 rollouts; gates.md). Interpreter `~/uav_v6/DRL-Drones/.venv/bin/python` (Python 3.12.13; SB3 2.3.2, torch 2.12.1, numpy 1.26.4,
  pybullet 3.2.7, gymnasium 0.28.1, read on host_A 2026-10-30). The run metas carry no hub sha256 (they predate that record). The
  hub that trained them is not pinned by any record. A later hub (git `75bfca79`, `ablation_train.py` sha256 `817a5602...`, tree
  `~/uav_phys`) repeated the seed-1 run's first two evaluation points bit for bit on host_A on 2026-10-18 (physics PREREG 8a; checked
  again here against `matrix_ref.json`: identical). **The deployed hub is not that one:** it is main `7409b774`'s
  `ablation_train.py` (sha256 `e8b4ec82...`), which adds only default-off switches to `817a5602...` (`git diff 75bfca79 7409b774 --
  training/common/ablation_train.py`: cf_drag_off, cf_motor, the TD3 diagnostic). The 10-18 replay therefore covers the evaluator
  (`ablation_eval.py` sha256 `a4a3773c...` at both commits, the one deployed here) and not the deployed hub; G3 is the only
  measurement of the deployed hub against the matrix runs, and it gates (all five seeds). G5 re-scores all ten matrix checkpoints
  with the deployed evaluator before anything trains.
- **What the other four stacks use on S3, from the v6 code:** the harmonized reward with `reward_mode absclip`, in which
  `HarmonizedReward._denom()` returns `SCALE_ABS = 5.0` (`ablation_train.py` L48, L627-628) for both the distance term `d/D` and the
  altitude term `|dz|/D`; the progress term `clip(prev - d/D, -2, 2)`, the proximity bonuses on the absolute distance, tilt, speed,
  the +1 alive term and the -30 far end are the same in both modes. "absclip" clips nothing beyond that shared progress clip: it is a
  constant 5 m denominator. Every S3 row of the other stacks trained it: resultsV3 `train_reward_mode absclip` on CrazyFlow (both
  hashes), Flightmare, IsaacLab and the ProjectAirSim arms, 10 of 10 rows each, PPO and TD3; IsaacLab through its own v6 trainer,
  whose formula is the same (`train_v6_isaac_sb3.py` L161 `SCALE_ABS = 5.0`, L269 `denom = d0 if dnorm else
  SCALE_ABS`, L271 the altitude term, L293 the reward); ProjectAirSim through this hub. So "D = 5 m" in TRIAGE T4 is right, and the control's normalizer is the same
  formula as theirs, with nothing to choose.
- **On gym-pybullet S3, d0 is about 0.5 m** (the 0.5 m spawn below the (0, 0, 1) reference, moved by the 0.1 m jitter): the Mac
  probe read d0 0.406-0.607 m over 163 episodes (section 6a), so the dnorm distance gradient is about ten times the absclip one, as
  main.tex L312 says.
- **No code changes.** `--reward_mode absclip` is an existing choice of the hub's CLI and of the evaluator; the control changes one
  flag on the command line and nothing in `training/common/`. The contract stamp digests the plant modules and data files, not the
  harness, so the hash is the same for both modes: `b55af58f0f85228f` for the matrix cell (dnorm) and for the control (absclip),
  measured on the Mac on both modes (section 6a) and required on host_A by G4 for both arms.
- **Earlier, suggestive evidence (not a reading of this control):** on the v5 plant at n = 3, PPO Track 0/0/0 under both
  normalizers and TD3 100/100/100 under both (sL206; `from_host_A/runs_fix/gpb_S3_*` against `runs/deconf/gpb_S3_*`); on a retired v6
  pilot plant (`69b8c796`, `v6_pilot_eval_b`), PPO absclip seeds 1-3 scored Track 0/0/0. On an AMD host the same
  dnorm recipe drew Track 0/100/0/0/0 (`resultsV3/arms/physics_gpb_drag`, base arm): which seed tracks depends on the host, not only
  on the seed, so the control runs on the matrix's host.
- **The screen is at its edge on this row.** In the S3 PPO row, CrazyFlow and ProjectAirSim (100 on every seed) are each detected
  ahead of gym-pybullet (0/0/0/0/100) at p = 12/252 = 0.0476 under both rules; gym-pybullet is separated from neither Flightmare nor
  IsaacLab (0 on every seed; p = 1). Any change in the number of gym-pybullet seeds that track changes this pair set (section 5).

## 3. Design

| | matrix cell (comparator) | control |
|---|---|---|
| reward | harmonized, `dnorm`: D = start distance (about 0.5 m) | harmonized, `absclip`: D = 5 m |
| everything else | the recipe of section 2 | identical: same hub defaults and flags, seeds 1-5, 5,000,000 transitions, jitter 0.1, CPU |
| plant | 47 files, contract `b55af58f0f85228f` | the same 47 files (`plant_b55af58f.sha256`), contract `b55af58f0f85228f` |
| interpreter | `~/uav_v6/DRL-Drones/.venv/bin/python` | the same |
| host | host_A (i7-14700K) | host_A, CPUs named at the GO |
| scoring | ablation_eval.py, 100 episodes, eval seed 900, jitter 0.1, final and best | the same evaluator file, the same protocol |
| runs | `~/v6_gpb_ppo_reunify/gpb_S3_ppo_s{1..5}` (read only) | `~/gpb_s3d5/runs/gpb_S3_ppo_s{1..5}_d5` (fresh) |

- **Comparator design: paired against the matrix runs, not a fresh dnorm arm.** CPU training on host_A repeats bit for bit from its
  seed (main.tex L423; B2: 20 of 20 CrazyFlow PPO runs repeated their matrix runs over 5 M on host_A), so a fresh dnorm run of seed s
  on this tree would be the matrix run of seed s. The pre-check measures that for the first 30,000 transitions of all five seeds
  (G3: gating, bit for bit); beyond that it is inferred, not measured (section 9). Only the normalizer differs between the arms.
- **Scoring reward.** Each control run is scored under its own training reward (`--reward_mode absclip`), as every other S3 cell of
  the matrix was; the matrix payloads were scored under dnorm. Track, the headline, does not depend on the evaluator's reward flag
  (the reward wrapper rewrites only the scalar reward; memory reward-mode-per-cell); `mean_reward` does and is never compared across
  the arms.
- **The best rule differs by construction.** The EvalCallback best checkpoint is chosen on each run's own evaluation return, so the
  control's best checkpoint is chosen under the 5 m reward and the matrix's under the d0 reward. That is part of what "the
  normalizer" changes; the final rule decides (section 5).

## 4. Held fixed and checked

Every control meta.json is judged by `s3d5_record_check.py meta ... d5` (gating, in the worker and the fold builder): sim gpb, S3,
ppo, its seed, timesteps 5,000,000, n_envs 4, n_steps 2048, ppo_batch_size 256, reward_mode **absclip**, device cpu, obs_canon
false, gpb_fixed_target false, spawn_jitter 0.1, eval_freq_steps 15,000, physics_variant base, sim_library 2.0.0, no resume, no
recipe_switches, no course_params, python_exe the pinned interpreter, contract `b55af58f0f85228f` (protocol v6, band DC 0.7992 /
DD 0.1004, 2 modules, 11 data files) with uav_root the deploy tree, plant_library engine digest `946d7f0bffff4bd9` under the tree,
airframe mass 0.04338 and arm 0.05. Every payload by `s3d5_record_check.py payload` (gating): the run's checkpoint path for its rule,
100 episodes, eval seed 900, jitter 0.1, reward_mode absclip, track horizon 600, completion metric `track_0.4m`, scorer sha256 the
pinned `ablation_eval.py`, the same contract and plant record, the headline and its companions numbers in 0-100, no `error` key.

## 5. The rule (verbatim; `s3d5_readout.py` implements it)

For each checkpoint rule r (final: `final_model.zip`; best: `best_eval_model/best_model.zip`), with c the control's five per-seed
Track values and m the matrix cell's (0/0/0/0/100 under both rules):

- **moved_r**: the paper's detection rule (Section 4.1, `emit_v6_scoring.relation`): |mean(c) - mean(m)| >= 10 points AND the exact
  two-sided permutation p of the difference in means over the 252 splits of the ten pooled values < 0.05.
- **k_r** = seeds with Track >= 50 (k of 5); **attained_r** = k_r >= 1; **reliable_r** = k_r = 5 (the rubric's criteria).
- **pairs_r**: the detected pairs of the S3 PPO row that involve gym-pybullet, recomputed with c in place of m, the other four stacks'
  rows as reported (resultsV3 and `arms/pas_ppo`, read only), against the same set with m.
- **Outcome** (the final rule decides, as for every matrix headline):
  - **C** if moved_final.
  - **B** if not C and at least one of: moved_best; pairs_r differs from the matrix's under either rule; attained_r or reliable_r
    differs from the matrix's under either rule.
  - **A** otherwise.
  - **INCOMPLETE** (no reading) if any of the 2 x 5 control values is missing, or if the optional sixth run (section 7a) was run
    and its RESULT is not IDENTICAL.
- **What each pattern reads as** (control Track 0 or 100 per seed, the same under both rules; computed by `test_s3d5_readout.py`):

  | control seeds tracking | p (final) | outcome | why |
  |---|---|---|---|
  | 0 of 5 | 1 | B | gym-pybullet no longer attains S3 |
  | 1 of 5 (any seed) | 1 | A | same mean, same pairs, same flags |
  | 2, 3 or 4 of 5 | 1, 0.524, 0.206 | B | CrazyFlow and ProjectAirSim no longer detected ahead (4 of 5: gym-pybullet detected ahead of Flightmare and IsaacLab) |
  | 5 of 5 | 0.0476 | C | detected move; gym-pybullet reliable |

  A downward move cannot be detected against 0/0/0/0/100 (p = 1 for every pattern), and an upward one only when all five seeds track.
  Non-detection is therefore never read as equality (section 9).
- **The TD3 follow-up** (section 8a) is proposed to the PI under C, or under B when moved_best. Not part of this launch.
- **The referee's condition** (reviewer A round 2: "if gym-pybullet S3 PPO moves off 20, re-run TD3 too"), that is the control's final
  mean differs from the matrix's 20.0, is printed by the readout beside the registered trigger. It is not a trigger; section 8a says
  what happens when it holds and the trigger does not.
- **Descriptive, reported beside, never deciding:** per-seed Track ungated, mean tracking error, `frac_full_horizon`, mean episode
  length, completion rate, under both rules; the control's training curves (evaluations.npz).

## 6. Pre-check (`s3d5_precheck.sh`; no 5 M run starts without `PRECHECK_PASS`)

Gates in order; the first failure writes `PRECHECK_FAIL` and stops. About 10 minutes on 5 CPUs.

- **Before G0:** the pre-check refuses to start unless it leads its own session (it is started under `setsid`; `precheck.sid` is
  then its stop handle). A previous pre-check that did not pass is moved aside whole to `precheck_prev_<UTC>/`: its failure record
  is kept and none of its run directories is reused (the hub would resume from them).
- **G0 host and tree:** CPU model i7-14700K; the CPU list (`S3D5_CPUS`; 1-5 CPUs inside the grant 20-27, no duplicates; an empty
  list refuses) and, with `S3D5_REPEAT=1`, the sixth run's CPU, every one with its hyperthread siblings listed too (`topology.txt`);
  the CPU package temperature readable (an unreadable one would make every worker wait forever); the code tree equal to
  `S3D5_CODE_SHA256SUMS`; the 47 plant files equal to the pins; no other `.py/.urdf/.yaml/.toml/.so` in the tree; the ALLOWED-script
  pins (`S3D5_PINNED_FILES`: the sha256 of the four `training/common` files the runs execute); the interpreter's five package
  versions; the CPUs free (B2's `b2_host_check.py`: no process pinned onto them, an external audit evaluation, peer session or another lane included,
  none >= 10% busy over 5 s).
- **G1 the matrix runs:** the 20 files equal to `matrix_pins.sha256`; each meta the reported dnorm recipe at 5 M on `~/uav_v6`.
- **G2 reward probe** (`s3d5_reward_probe.py`, 3,000 steps, no training): the deployed env built twice through the hub's
  `build_env`, dnorm and absclip, same seed and actions; the two fly the same steps bit for bit; each pays Eq. 1 with its own D to
  1e-9; `harm_dnorm` is d/d0 and d/5; the rewards differ; d0 in [0.3, 0.7] m; the stamp is `b55af58f0f85228f`; the engine resolves
  inside the tree with digest `946d7f0bffff4bd9`.
- **G3 replay (gating):** the matrix recipe (dnorm) for 32,768 transitions, seeds 1-5, seed s on CPU (s-1) mod n of the list, with
  the deployed tree, hub and interpreter; each evaluations.npz equal bit for bit (values and dtypes) to the matrix run's first two
  evaluation points (15,000 and 30,000; `matrix_ref.json`), each meta the dnorm arm on this tree. Five of five, or FAIL.
- **G4 control smoke:** absclip, seed 1, 32,768 transitions; the meta is the control arm with the same contract hash; its final
  policy weights differ from the seed-1 replay's (the members of `policy.pth` in `final_model.zip` after three PPO updates, all but
  torch's per-save random `.data/serialization_id`), so the normalizer
  changed training and not only the reward scale its evaluations are reported on; its final model scored for 5 episodes passes the
  payload check. Both hashes
  (`contract_hash_dnorm`, `contract_hash_absclip`) are written into PRECHECK_PASS and must both be `b55af58f0f85228f`.
- **G5 evaluator repeat:** the deployed evaluator re-scores the ten matrix checkpoints (5 seeds x final, best; 100 episodes, eval
  seed 900, jitter 0.1, dnorm); every headline equals the reported one. Equality of six continuous fields is recorded (of 60).
- Recorded, never gating: topology, the package temperature, the replay and smoke transitions per second, the projected wall time.

### 6a. The Mac smoke (run 2026-10-30, before registration; `mac_smoke.sh`, records in `data/mac_smoke/`)

There is no SB3 or torch on the Mac, so the smoke is the G2 probe at length, on a scratch tree built like the host_A tree (the four
hub files, the kit, the 47 plant files copied from the sha-verified local snapshot of host_A `~/uav_phys`, checked against the pins),
under a Python 3.11 that loads pybullet 3.2.7, numpy 1.26.4, scipy, pillow, gymnasium 1.3.0 and transforms3d straight from the uv
cache by PYTHONPATH (nothing installed). Four probes, both modes side by side: seeds 1 and 2 at action scale 0.3 (3,000 steps each,
66 episode ends each), seed 1 at the neutral command (1,800 steps, two episodes to the 600-step limit), seed 3 at 0.05 (2,400
steps). All OK: contract `b55af58f0f85228f` and engine digest `946d7f0bffff4bd9` (the host_A replay meta's) on both modes, airframe M
0.04338, d0 0.406-0.607 m over the 163 episodes the four records hold (`d0_per_episode`; the log prints the first four of each),
Eq. 1 matched to 1e-9 at every step under both D, rewards different at every step. Three mutations of a
scratch copy were each caught: `SCALE_ABS` 0.5 (reward off Eq. 1), absclip using d0 (reward off Eq. 1, harm_dnorm wrong), one byte
appended to `Figure8PPOAviary.py` (contract `322c4b05...`).

## 7. Execution

- **Host and when:** host_A, launched through the runner after the GO, not before the external audit session's last host_A
  evaluation window ends (Saturday 31 October afternoon at the earliest).
- **CPUs:** `S3D5_CPUS`, one run per CPU (`taskset`, `nice 10`). Proposed default `20 21 22 23 24`: five E-cores, each its own
  physical core (no hyperthread sibling). The grant is 20-27 only: the IsaacLab kit holds 8-19 (audit F5). The GO names the list;
  the runner may name any 1-5 CPUs of the grant that the pre-check passed on (the launcher refuses a CPU the pre-check did not
  cover). With fewer than five CPUs the queue runs in waves. The optional sixth run takes CPU 25 (section 7a).
- **Environment** of every python: `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, `OMP_PROC_BIND=false`, `SCIPY_ARRAY_API=1`,
  `PYTHONDONTWRITEBYTECODE=1`, `UAV_ROOT=~/uav_gpbs3d5`. Record checks run pinned to the calling worker's CPU; only the stdlib
  occupancy check runs unpinned.
- **Occupancy guard and heat rule:** the pre-check and `launch_s3d5.sh run|resume` refuse if any other process is pinned onto the
  named CPUs or any is >= 10% busy over 5 s, or if MemAvailable is under 16 GiB. Before each claim a worker waits, polling every
  60 s, while the CPU package is at 96 C or above (an unreadable temperature counts as hot), MemAvailable is under 16 GiB, or
  another process is pinned onto or busy on its own CPU, so a later wave starts only on a free CPU; it never kills anything.
- **Pins:** before each claim a worker re-checks the ALLOWED-script pins; a changed `training/common` file writes `PINFAIL`, sets
  `STOPNEW` and starts nothing.
- **Trees:** `~/uav_gpbs3d5` (the git archive of the GO commit's `DEPLOY_FILES`, checked against `DEPLOY_SHA256` on the Mac and
  `S3D5_CODE_SHA256SUMS` on host_A, plus the 47 pinned plant files from `~/uav_v6`). `DEPLOY_FILES` names only what host_A executes or
  reads: the four hub files, B2's occupancy guard, the six kit scripts, the record check, the probe, the three pin and reference
  files and the two deploy manifests. This file, the RUNBOOK, the tests and the records are not deployed, so the registration note
  changes no deployed byte and the audited `DEPLOY_SHA256` stays valid at the GO commit; RUNBOOK step 1 refuses unless
  `git diff --name-only <audited> <GO>` over `DEPLOY_FILES` is empty. work dir `~/gpb_s3d5`, fresh. Both must not exist
  before the deploy. Nothing is written under `~/uav_pas/runs/pas_*`, `~/uav_v6`, `~/v6_*` or any existing run tree
  (`s3d5_paths_ok`); the matrix runs are read only.
- **Queue and stop:** claim-based (flock on `next.idx`), seed order 1-5. Stop only by the recorded process group (`~/gpb_s3d5/pool.pgid`)
  or session, or `STOPNEW`; never by pattern.
- **Failures (restart once):** a run that ends without a DONE record is moved to `runs_dead_<UTC>_a<attempt>/` and re-queued once
  from step 0 under its own name (`attempts/<run>` counts the starts; the hub is never asked to resume). A second failure of the same
  run writes `PI_<run>`, sets `STOPNEW`, and the control stops there and goes to the PI. A dead pool is resumed only through
  `launch_s3d5.sh resume-dry` and a GO on its listing, under the same two-start limit. No reading with fewer than five seeds.
- **Wall time** (the five control runs): the matrix runs took 1.19-1.66 h at 836-1,167 transitions/s (unpinned, host_A, 2026-09-22); the 2026-10-18 host_A replay
  ran its first 32,768 transitions at 477 transitions/s on CPU 22 (E-core), where short early episodes and their resets cost most.
  Per run: about 1.2-3 h; five runs on five CPUs: one wave, about 1.5-3 h wall, 6-15 CPU-h in all (TRIAGE: about 9), plus the
  pre-check (about 10 minutes) and two 100-episode scores per run inside each worker (about 1 minute each). The pre-check prints the
  projection from its slowest measured rate. RSS about 1 GB per run.

### 7a. The optional sixth run: a full-length dnorm repeat of matrix seed 5 (OFF by default; needs the PI's word)

- **What:** the matrix recipe (`--reward_mode dnorm`) for seed 5 at 5 M on the deployed tree, on its own CPU (`S3D5_REPEAT_CPU`,
  default 25), beside the five control runs, into `~/gpb_s3d5/repeat/`. Seed 5 is the matrix's only tracking seed, so a divergence
  there would move m the most. It is beyond the five runs the PI approved, so it runs only when the GO sets `S3D5_REPEAT=1`; the
  pre-check must then have covered its CPU (PRECHECK_PASS `repeat_cpu 25`), and the launcher refuses otherwise.
- **The bar:** `s3d5_record_check.py fullrepeat`: its meta is the dnorm arm at 5 M on this tree, and its `evaluations.npz` equals
  the pinned matrix run's at every one of the 333 evaluation points (timesteps, returns, episode lengths, bit for bit), and its
  final policy equals the matrix run's member by member: every member of `policy.pth` (the pickle, the 17 tensor storages, the
  format records) by name and bytes, except torch's `archive/.data/serialization_id`, a random id torch 2.12 writes on every save
  (re-check R1; on the real matrix zips the seed-1 final and best differ only in their storages and that id, and a copy of the
  seed-5 final with only the id re-written reads IDENTICAL: `data/policy_member_check.txt`). A `policy.pth` that is not a zip
  fails closed. RESULT is IDENTICAL; DIFFERENT (sound records, a different result); BADRECORD (a record failed its check, such as
  the repeat's meta, a matrix file off its pin or an unreadable policy, so no comparison was made; re-check R3); or FAILED (two
  failed starts; restart once as for the control).
- **Both cases, registered now:** IDENTICAL: the pairing with the matrix runs is measured at full length on the decisive seed, and
  the reading of section 5 stands. DIFFERENT or FAILED, or no RESULT when the repeat was enabled: the reading is INCOMPLETE, no
  sentence of section 8 is used, and the PI decides on a fresh dnorm arm (five fresh dnorm runs on this tree as m, the same rule).
  BADRECORD: also INCOMPLETE, reported on its own line, and the PI decides whether to repair the record and re-check, re-run the
  repeat, or start the fresh dnorm arm; it is not read as a failed repeat.
- **The launch must agree with the pre-check** (re-check R2): the launcher refuses, in every mode including resume, unless
  PRECHECK_PASS `repeat_cpu` agrees with the GO's `S3D5_REPEAT`: `none` with 0, the CPU with 1. A pre-checked sixth run cannot be
  dropped by a call that leaves out the prefix, and none can be added without its CPU checked.
  Without the sixth run the reading is as in section 5, and section 9 states the inference.
- **Cost:** one run, about 1.2-3 h on one E-core (the matrix seed-5 run took 1.20 h at 1,155 transitions/s unpinned), so about
  1.2-3 CPU-h. It runs beside the five control runs and adds no wall time, and about 1 GB of memory.

## 8. What goes into the paper under each outcome (proposed; the wording goes to the PI)

The matrix is unchanged under every outcome. The supplement gets the per-seed table (both rules, both arms) and section 2's
evidence; sL206's "That check was not repeated on the reported release" is replaced by the control's result. The texts below are
`s3d5_readout.TEMPLATES`, filled with numbers only.

Register (audit F1): passive voice for procedure, no parentheses outside math, "does not detect a difference" and never "finds
no difference", p printed without trailing zeros.

- **A:** "gym-pybullet S3 was re-trained under PPO with the fixed 5\,m distance normalizer of the other four stacks, with
  everything else as in the matrix, on five seeds and on the host of the matrix runs. Track at the final checkpoint was {c_final}
  against the reported {m_final}, with {k_c_final} and {k_m_final} of five seeds at or above 50, and {c_best} against {m_best} at
  the best checkpoint; the detection rule of Section~\ref{sec:results:rq1} does not detect a difference at either checkpoint, at
  $p={p_final}$ and ${p_best}$, and the S3 pairs that involve gym-pybullet and its attained and reliable status are the same under
  either normalizer. Within 5\,M transitions and at five seeds, the S3 comparisons that involve gym-pybullet therefore do not rest
  on its normalizer; this does not show that the normalizer leaves the cell unchanged. Its S3 TD3 cell was not re-run."
  Proposed edits: this sentence replaces L312's "in a check on an earlier release ... 100 under TD3"; L479's residual list says the
  S3 normalizer was measured under PPO only; the S3 pairs and outlines of Figure 2 stand.
- **B:** "... ; the detection rule of Section~\ref{sec:results:rq1} does not detect a difference at the final checkpoint, at
  $p={p_final}$, but {changed}. Since only the normalizer differs between the two sets of runs, the S3 pairs that involve
  gym-pybullet and its attained and reliable status on S3 are not read as stack outcomes. Its S3 TD3 cell was not re-run."
  {changed} lists, from the readout, each pair that appears or disappears and each attained or reliable flag that changes, merged
  where both rules agree. B is reported as a lack of robustness of these entries to the normalizer, never as an effect of the
  normalizer: with the matrix at one tracking seed of five, B is the likeliest outcome even if the normalizer does nothing (audit
  Q2), and the response letter must not paraphrase B as "the normalizer affects gym-pybullet S3".
  Proposed edits: the gym-pybullet-involving S3 pairs are marked in Figure 2 and left out of Table 3 and the selection guide;
  where the attained or reliable flag changed, the rubric shows gym-pybullet's PPO counts with and without S3; L479 says the normalizer
  was measured under PPO and changed these entries; gym-pybullet S3 is not named in the abstract (it is not now).
- **C:** "... ; the detection rule of Section~\ref{sec:results:rq1} detects the difference at the final checkpoint, at $p={p_final}$.
  Within 5\,M transitions, the gym-pybullet S3 cell therefore moves with its normalizer: the matrix keeps the reported cell, and its
  S3 pairs are reported under both normalizers and are not read as stack differences. Its S3 TD3 cell was not re-run."
  Proposed edits as under B, where the attained or reliable flag changed, and the TD3 follow-up goes to the PI (8a). Whether the
  control's cell should instead replace the matrix cell is a the PI decision; this registration proposes keeping the reported cell
  and showing both, with the replacement as the alternative, which would also need the TD3 follow-up so that gym-pybullet S3 is not
  left with a PPO cell under one normalizer and a TD3 cell under the other.
- **INCOMPLETE:** no sentence; the residual list of L479 and sL206 stay as they are, and the outcome goes to the PI (with a sixth
  run that did not repeat the matrix, together with the fresh-dnorm-arm decision of section 7a).
- **Never claimed** under any outcome: that the normalizer explains any other S3 cell, any TD3 cell, or a cell at another budget;
  that the 5 m normalizer is better or worse for gym-pybullet; a mechanism; equality.

### 8a. Conditional TD3 follow-up (NOT in this launch; a separate the PI decision)

Only if the outcome is C, or B with moved_best: gym-pybullet S3 TD3 under absclip, seeds 1-5, the matrix TD3 recipe otherwise
(contract `7ea11da53b0176fd`), against the matrix TD3 cell, about 22 h per run (Table S11 median 21.5 h), about 110 CPU-h, a day on
five CPUs. It would need its own pre-registration amendment (rule, replay gate for the TD3 runs) and the PI's word before any run.

When the referee's condition holds (the control's final mean is not 20.0) and the registered trigger does not (outcome A with a
different seed cannot, so this is B without moved_best), the TD3 follow-up still goes to the PI, as an option rather than a
proposal, and the response letter either runs it or states which condition was met and why TD3 was not re-run: gym-pybullet's only
S3 TD3 pair is gym-pybullet ahead of ProjectAirSim, which rests on ProjectAirSim's zeros, and on the v5 plant at n = 3 TD3 tracked on
every seed under both normalizers.

## 9. What the control cannot show (stated before the run)

- One stack, one scenario, PPO, five seeds, 5 M transitions. Nothing transfers to TD3, other scenarios or other budgets.
- **Low power, asymmetric.** Against 0/0/0/0/100, a downward move is never detectable and an upward one only when all five seeds
  track (p = 0.0476). Outcome A at five seeds does not show the normalizer leaves the cell unchanged.
- **Without the sixth run, the pairing is measured for the first 30,000 transitions only.** That the matrix runs are what this tree
  would train under dnorm over the full 5 M rests on CPU determinism on host_A (measured over 5 M for CrazyFlow PPO in B2, not for
  gym-pybullet). The E-cores named by default differ from the cores the matrix wave used (unpinned); G3 checks the named CPUs. The
  sixth run (section 7a) measures it at full length for seed 5 only.
- **Which seed tracks is a draw.** Each seed is a deterministic function of the seed, the host and the normalizer, so a changed
  seed is caused by the normalizer on these five seeds; it is not an estimate of how often a further seed would track.
- **The best rule selects under each arm's own reward**, and `mean_reward` is on two scales; neither is compared across the arms.
- **Only the normalizer is aligned.** The gym-pybullet S3 observation layout, its terminate-versus-truncate rules, the arena bounds
  and the other residuals of L479 stay as they are; a pair that survives is still read under them.
- The control aligns gym-pybullet to the other stacks' 5 m; it does not test whether 5 m or d0 is the better normalizer for anyone.

## 10. Timing and what was known

Registered before any control run on host_A, the host_A pre-check, or a score. Known when it was written: the matrix cell and its payloads
(section 2), the r39 referee reports and TRIAGE T4, the v5-era n = 3 control and the retired v6 pilot's absclip seeds (section 2),
the gym-pybullet drag arm on the AMD host, the Mac smoke (section 6a), and host_A's file state on 2026-10-30 (ssh call 1, `ssh_calls.log`).
Nothing about the control's own outcome was known.

## 11. Commits

- The kit: this directory (scripts, record check, probe, readout, fold builder, tests, pins, `matrix_ref.json`, the Mac smoke
  records) in one commit on branch `gpb-s3-d5`, child of main `7409b774`. No file outside this directory changes.

## 12. Audit, registration and the GO commit

- 2026-10-30: the independent audit of `ff4bf60f` returned GO-with-fixes, no blocker.
  Its fixes F1-F6 and NITs N1-N7 are applied in the child commit of `ff4bf60f` (N8, the optional dnorm re-score of the control, is
  not done, by the coordinator's decision); the sixth run of section 7a was added there, OFF by default. `MUTATION.md` records the
  audit's mutants re-run against that commit and the kit's own. Nothing had run when any of it was written.
- 2026-10-31: the re-check of `fbb7ca48` (AUDIT.md, "Re-check fbb7ca48") found R1, the policy hash read torch's random
  serialization id, a blocker for the sixth run; R2, the launch could drop a pre-checked sixth run; and R3, BADRECORD. All three
  are fixed in the child commit of `fbb7ca48`, with tests, the real-zip record `data/policy_member_check.txt` and the updated
  `MUTATION.md`. Nothing had run.
- 2026-10-31: the re-check of `902e4245` (AUDIT.md, "Re-check 902e4245") returned GO for deploy with the sixth run on. Its NITs
  N10 and N11 are test-only and in `516da0fe`; N9 is declined (`MUTATION.md`). No file of `DEPLOY_FILES` changed after `902e4245`.
- 2026-10-31 10:44 +0700, registration and GO: the PI approved the five control runs and the sixth run of section 7a
  ("yes extras but tmr", 2026-10-31), and asked for this CPU-only kit to launch first ("launch CPU-bound job first on host_A", 10:4x).
  GO: deploy this commit; audited commit `902e4245`; `S3D5_CPUS="20 21 22 23 24"`; `S3D5_REPEAT=1` with `S3D5_REPEAT_CPU=25`.
  Nothing had run.

(The commit that adds the registration note to this section is the GO commit for deployment; it changes no file of
`DEPLOY_FILES`. `GO_COMMIT` / `SCORER_SHA` in the fold builder are pinned in a later, non-deployed descendant. From the registration on, this file is append-only: a later change is a dated amendment, and no
rule above changes after any run.)

## Result (2026-10-31, appended; no rule above changed)

- Run on host_A from the GO commit `8c89395f`: pre-check PASS at 10:49:51 (G0-G5; G3 IDENTICAL 5/5; both contract hashes
  b55af58f0f85228f; evaluator repeat 10/10). The pool started at 10:52 and completed at 13:03:42 with 5 DONE and 5 SCORED, 0 FAIL
  and no PI_* file. `SHA256SUMS_host_A` has 36 lines and sha256 c3e042eb127201118240ac42a03d40fb9ed43070574bb2039290caf7dc108d0b; it
  was pulled to `v6_gpbs3d5_host_A/`, 36 of 36 OK on the Mac.
- Registered reading (fold builder, scratch only, resultsV3 untouched): **outcome A**.
  - Control Track: 0/0/0/100/0 at the final checkpoint, the same at the best checkpoint.
  - Matrix: 0/0/0/0/100 under both rules.
  - Difference +0.0, exact permutation p = 1 at both checkpoints. The gpb S3 pairs and flags are unchanged.
  - TD3 follow-up: not proposed. Referee condition "PPO moved off 20": no.
- Sixth run (section 7a): **IDENTICAL**. The full-length dnorm repeat of matrix seed 5 equals the matrix run at every evaluation
  point and in the final policy.
- Coordinator recompute from the raw payloads (`track_success_rate_gated`, the S3 headline) agrees with the builder.
  - Recorded, not part of the reading: control seed 5 has ungated Track 100 and mean tracking error 0.146 m. All 100 of its
    episodes end at about 467 of 600 steps, with no collision, so its survival-gated Track is 0.
- The PI decides the resultsV3 fold and the paper wording.
