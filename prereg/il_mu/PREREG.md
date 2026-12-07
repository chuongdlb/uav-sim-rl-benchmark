# IsaacLab PPO matched-update control: pre-registration

**STATUS: DRAFT, revised after the independent audit** (GO-with-fixes on `d7332387`; the fixes and the coordinator's decisions are in
section 12). Written 2026-10-30 by the authors on branch `il-mu-control`, before any run, smoke or score of this control. The PI approved the control (20 runs) on 2026-10-30; it may launch only after the external audit session's
last host_A evaluation window ends (Saturday 31 October afternoon at the earliest), through the session runner, after the
coordinator's GO. This file becomes the registered version when the commit that adds its section 12 lands (the GO
commit); from then on it is append-only. Nothing here changes a matrix cell: the matrix column stays as reported and the control is
reported beside it. Whether and where it enters the paper, and the final wording, are the PI's decision; section 8 fixes the
wording proposed for each outcome. No row is written to `resultsV3/` by this kit (the fold is a later, separately approved step).

## 1. Question

Both referees (reviewer A F-M1, reviewer B O-M3; TRIAGE T1, decision 2) ask for one control. The paper's IsaacLab PPO column takes 12,220
gradient steps in 5 M transitions, the CPU-bound stacks 195,520, because IsaacLab's minibatch is 4,096 and theirs is 256; IsaacLab
also runs without SB3's orthogonal initialization, which the CPU stacks keep. The paper says this factor is not measured (main.tex
L384, L481). **The question: does IsaacLab PPO's matrix outcome on S1, S2, S4 and S8 change when its update recipe is the CPU
stacks' (minibatch 256 and orthogonal initialization, hence 195,520 gradient steps) and nothing else changes?** It separates "the
stack" from "the update recipe" for these four cells. It does not separate the minibatch size from the gradient-step count (at a
fixed number of epochs the two move together) nor the minibatch from the initialization (both change; section 9).

## 2. What the records show (read before any run)

**The matrix column (the comparator).** `resultsV3/per_seed.csv` rows `il_S{1,2,8}_ppo` (arm `il_ppo_128x64`) and, for S4,
`resultsV3/arms/course_f800_ppo/per_seed.csv` row `il_S4_ppo` (arm `course_f800_il_ppo_128x64`): the matrix's S4 headline is course
completion under the course reward, read by `emit_v6_tables.py` (MATRIX block: "S4/S6/S7 course completion"). Best rule:
`resultsV3/v5rule/per_seed.csv` and `resultsV3/arms/course_f800_ppo/v5rule/per_seed.csv` (`v5rule_screen`). Values, seeds 1-5:

| cell | reward (train and score) | headline | final, seeds 1-5 | best, seeds 1-5 | trained on |
|---|---|---|---|---|---|
| S1 | harmonized `dnorm` | Reach (0.5 m) | 100 / 0 / 100 / 0 / 0 | 97 / 0 / 100 / 0 / 0 | host_A, RTX 5070 Ti (CUDA 0) |
| S2 | harmonized `dnorm` | Reach | 100 / 0 / 100 / 100 / 0 | 100 / 0 / 100 / 100 / 0 | host_A, RTX 5060 Ti (CUDA 1) |
| S4 | course, K_P 80, F 800 | course completion | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | the RTX 3090 host (`/<home-B>`) |
| S8 | harmonized `absclip` | Catch (0.5 m held 1.0 s) | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | host_A, RTX 5060 Ti (CUDA 1) |

Contract hashes (the plant, per scenario): S1 `c333949222059afd`, S2 `c674aab2183f16ca`, S4 `0b0acb1a3a5098b9`, S8
`8d3ee729a7edc893`. Evaluation, all four: 100 episodes, eval seed 900, spawn jitter 0.1; S8 headline `catch_success_rate`; the best
rule screens the 20 periodic checkpoints and the final model by mean return, then scores a fresh 100-episode rollout. S7's
contact-free rule does not apply (S7 is not in this control).

**The comparator's recipe, read from its own artifacts** (`data/host_A_facts_20261030.txt`, one read-only call; the 15 S1/S2/S8
`final_model.zip` records on host_A): `batch_size 4096, n_epochs 10, n_steps 64, n_envs 128, _n_updates 6110, num_timesteps 5005312,
policy_kwargs.ortho_init False, net_arch [256, 256, 128]`, all 15. meta.json: Tanh, lr 3e-4, gamma 0.99, GAE 0.95, clip 0.2,
ent_coef 0.01, vf_coef 0.5, max_grad_norm 0.5, no reward or observation normalization. S4's course runs carry the same shape and
`train_batch_size 4096` in their payloads (`il_S4_ppo_s*.json`; launcher
`course_arm/arm/course_arm_il.sh`: `--num_envs 128 --n_steps 64`, trainer md5 `b2b57be0`, evaluator md5 `65289e31`).
**S4's `ortho_init False` is read from that launcher, not from a zip:** it passes no `--ortho_init` to trainer `b2b57be0`, whose
flag defaults off; its `meta.json` records `batch_size 4096` but has no `ortho_init` key, and its `final_model.zip` is not mirrored.
The S4 comparator is pinned by file (audit F8): its five final- and five best-rule payloads (tracked) and its five `meta.json` and
TensorBoard files (local mirror `v6_il_tb/3090/<home-B>/course_arm/arm/il_S4_ppo_s*`, equal to that mirror's
`MANIFEST.sha256`) are in `comparator_pins.json` (`s4_course`); `ilmu_readout.py read` refuses unless the payloads match and
`ilmu_readout.py pins --mirror <v6_il_tb>` checks the mirrored files (run 2026-10-30: OK).

**The CPU stacks' recipe** (`training/common/ablation_train.py` L1282-1287, the matrix's gym-pybullet, CrazyFlow and Flightmare
runs): `PPO("MlpPolicy", n_steps=2048, batch_size=256, n_epochs=10, ...)` on 4 environments (`--n_envs` default 4 for PPO), with
`policy_kwargs=dict(net_arch=[256, 256, 128], activation_fn=Tanh)` and no `ortho_init` key, so SB3's default orthogonal
initialization is on. Every other PPO setting equals IsaacLab's above.

**The arithmetic.** SB3 collects whole rollouts until `num_timesteps >= total_timesteps`: 5,000,000 / 8,192 = 610.4, so 611 rollouts
= 5,005,312 transitions on both sides (the CPU rollout is 4 x 2,048 = 8,192; IsaacLab's is 128 x 64 = 8,192). Each rollout is passed
10 times (`_n_updates` grows by `n_epochs` per rollout: 6,110 in all), in 8,192 / minibatch minibatches:
- CPU stacks: 611 x 10 x (8,192 / 256 = 32) = **195,520** gradient steps;
- IsaacLab matrix column: 611 x 10 x (8,192 / 4,096 = 2) = **12,220** (the 15 zips: `_n_updates 6110` x 2);
- the control: 611 x 10 x 32 = **195,520**, equal to the CPU stacks'. `ilmu_record_check.py gradsteps` prints these.

## 3. Design: the control recipe

**One change set against the matrix column: `--batch_size 256 --ortho_init`** (minibatch 256 and orthogonal initialization), the
two settings in which the IsaacLab column differs from the CPU stacks' update recipe. **Everything else is the matrix column's**:
128 environments x 64 steps, 10 epochs, the network, activations and optimizer settings above, 5,000,000 requested transitions, the
seed of each run (1-5), spawn jitter 0.1 in training, the reward of each matrix row (S1/S2 `dnorm`, S8 `absclip`, S4 course K_P 80,
F 800), the v6 plant (`~/uav_v6`, band DC 0.7992 / DD 0.1004, the contract hash of each cell), IsaacSim 6.0.1.0 / IsaacLab 6.1.14 /
SB3 2.9.0 / torch 2.11.0+cu130 in `~/source/il6-venv`, 20 periodic checkpoints, and the evaluator and protocol of section 2.

**Why 128 x 64.** It is the matrix column's own shape, and its 8,192-transition rollout equals the CPU stacks'; with minibatch 256
and 10 epochs it gives exactly their 195,520 gradient steps and their 32 minibatches per pass. Alternatives considered and rejected:
4 x 2,048 on IsaacLab would match the CPU collection too, but changes IsaacLab's vectorization (the separate collection-shape lever,
L373) and runs about 30 times slower; keeping minibatch 4,096 and raising the epochs to 160 matches the step count but not the
minibatch, and 160 passes over each rollout is a different update, not the CPU recipe; the 256 x 16 reference shape of the recipe
study changes the shape as well. TRIAGE's "128 x 64, minibatch 256, 10 epochs, orthogonal init as on the CPU stacks" is therefore
the right control, and it is what reviewer B ("minibatch 256 WITH orthogonal init") and reviewer A ("the CPU recipe on IsaacLab") specify.

**Bundling.** Minibatch and initialization change together, as both referees specify. reviewer A notes that a minibatch-only arm would
attribute; it is not part of this registration (section 10, open question 1).

**3.1 The optional S4 baseline arm (audit F5; the PI's decision pending, built both ways).** Five runs of the **matrix recipe** (no arm
flag: minibatch 4,096, orthogonal init off) on S4 under the course reward, seeds 1-5, on the card of the lane that runs S4 (lane B,
RTX 5070 Ti), named `il_S4_ppo_s<seed>_base`, scored exactly as the control. It exists because S4 is one of the only two cells that
can decide (5.3) and its archived comparator ran on another host and card (RTX 3090), which no replay here can check. It is **OFF by
default** and is switched on only by the GO variable `ILMU_S4_BASE=1`; the pre-check always smokes its recipe (G2b), so it can be
switched on later without a new pre-check.
- **If the PI says yes (before the GO):** the GO sets `ILMU_S4_BASE=1`; the five baseline runs train with the control, each after its
  seed's S4 control run on lane B. The archived matrix rows stay the paper's comparator (5.1-5.2), and the baseline is the S4
  comparator of a **same-card check**: the control's five S4 values against the baseline's five under the same rule.
- **The S4 reading rule when the baseline ran (fix check FC-1, fixed before any data):** S4 is attributed to the update recipe, and
  counts in the verdict and in the Limitations sentence, **only if the control is separated, in the same direction, from both the
  archived 3090 rows and the same-card baseline**. Separated from the archived rows but not (in the same direction) from the baseline:
  the S4 clause is descriptive only (S4DESC, section 8), and S4 drops out of the verdict and of LIMIT. The S4BASE sentence always
  states the direction (the control higher or lower than the baseline by d points, or the same mean). Whenever the baseline's own
  class against the archived rows is not "both at floor", the read-out prints a **MATRIX-CELL line for the PI**: the matrix recipe on
  this card did not repeat the archived S4 cell, a finding about the matrix cell itself.
- **If the PI says no:** the baseline runs only if S4 is detected (5.2), and only after the PI's later word (a `resume` with
  `ILMU_S4_BASE=1`); until then the registered S4 text carries the S4AWAIT sentence, and the Limitations sentence the matching
  placeholder (FC-2), and no S4 sentence is final. When the baseline then runs, the rule above decides.
- **Cost:** 5 runs at the matrix recipe = the matrix column's 0.26-0.30 h of training per S4 run (TensorBoard wall time of the matrix
  harmonized S4 runs on host_A) plus about 5 minutes of evaluation and Kit starts, so about **0.35-0.4 GPU-h per run, 1.75-2 GPU-h in all,
  about 1.75-2 h more wall time on lane B** (lane B then holds 15 units and sets the end of the campaign); the pre-check's G2b smoke
  adds about 5 minutes. Beyond the 20 runs the PI approved.

**The trainer needs no change.** The deployed course-arm trainer (`il/train_v6_isaac_sb3.py`, md5 `b2b57be0`, sha256 `976f16de...`,
byte-equal to `train_v6_isaac_sb3.py` and to `~/course_arm/il_f800/train_v6_isaac_sb3.py` on host_A)
already has `--batch_size N` (0 = the automatic largest power-of-two divisor of the rollout, capped at 4,096) and `--ortho_init`
(`policy_kwargs ortho_init=args.ortho_init`), `--n_steps`, and a fixed `n_epochs=10`. Unset, both flags give the matrix recipe.
Against the trainer that trained the S1/S2/S8 matrix rows (live `~/uav_v6/train_v6_isaac_sb3.py`, md5 `0be89c03`, repo copy
`probes/il_library_arm/wave9_net/train_v6_isaac_sb3_deployed.py`) it differs in 44 lines, all in the course-reward hunks (the
`--reward_mode course` choice, the `--course_*` flags, the `install_v5` course branch, the course meta keys, and the text of one
`note()` line); none touches `batch_size`, `ortho_init`, `n_epochs`, the PPO constructor or the harmonized reward (diff pinned by
`test_ilmu_kit_files.py`). One trainer therefore serves all four scenarios, as the course arm already used it for S4.
meta.json does not record `ortho_init`; the run's own SB3 record does (`final_model.zip` `data`: `policy_kwargs.ortho_init`,
`batch_size`, `n_epochs`, `_n_updates`, `num_timesteps`), and the record check reads it there, so no trainer edit is needed.

## 4. Scoring

The pinned course-arm evaluator (`il/eval_v6_isaac_sb3.py`, md5 `65289e31`, sha256 `8d2cfff8...`, git `9ff6baa0`, the scorer of the
S4 comparator) for all four scenarios: `--episodes 100 --seed 900 --spawn_jitter 0.1`; final rule `--ckpt <run>/final_model.zip`;
best rule `--ckpt_dir <run>/ckpt --select_by reward` (20 periodic checkpoints + final, screened by mean return, then a fresh
100-episode rollout). Against the scorer of the S1/S2/S8 matrix rows (`80d0827d`, git `eb25c041`, live on host_A) it adds the payload's
scorer stamp, `--baseline` (unused, default none), the unrounded screen value, and the course block, which is active only when the
run's meta says `reward_mode course`; on harmonized runs every headline expression is unchanged (diff pinned by
`test_ilmu_kit_files.py`). The evaluator reads `reward_mode course` and the course magnitudes from the S4 run's meta.json, so S4 is
scored on course completion exactly as the comparator. Every payload is judged by `ilmu_record_check.py payload`.

## 5. Readout and the rule (verbatim; `ilmu_readout.py` implements it)

5.1 **Per scenario** s in {S1, S2, S4, S8}: the control's five per-seed headlines against the matrix column's five (section 2 table),
**final checkpoint deciding**. The rule is the matrix's and the physics arms' own (`physics_stats.perm_p`, `classify`): two-sided
exact permutation test of the difference in five-seed means over all 252 splits; **detected iff p < 0.05 and |difference|
>= 10 points**; otherwise **both at floor** (both means <= 5), **both high** (both >= 90) or **undecided**. Difference = control minus
matrix. No multiplicity correction is applied, and no result is described as surviving one: as in the matrix, a detection is a
screen result.

5.2 **Verdict** (final checkpoint): **supported (rise)** if at least one of the four scenarios is detected and every detected one is
higher under the control; **supported (fall)** / **supported (mixed)** likewise; **not supported** if none is detected, each cell's
class named. INCOMPLETE (no reading) if any scenario lacks one of seeds 1-5.

5.3 **What the rule can show with this comparator, computed before any run** (`ilmu_readout.py reach`; the minimum p over every
multiset of five control values on 0, 10, ..., 100 -- the test pools the values, so order does not matter; the auditor confirmed it
in steps of 5 and on 30,000 random draws):
- **At the final checkpoint, S1 and S2 cannot be detected in either direction.** The matrix seeds split 100 / 0 / 100 / 0 / 0 and
  100 / 0 / 100 / 100 / 0; the smallest attainable p is 42 / 252 = **0.167** (S1 even with all five control seeds at 100). These two
  cells are read as k of 5 only (5.4), never as a detection or as "no difference".
- **S4 and S8 can be detected only upward**, and only if **at least four of five control seeds score above 0** with a mean of at
  least 10 (four non-zero seeds against five zeros: p = 12 / 252 = 0.048; three: 42 / 252 = 0.167; five: 2 / 252 = 0.008).
- So "supported" can only mean that the CPU update recipe lifts IsaacLab PPO off the floor on S4 and/or S8.
- **Under the best rule (reported, never deciding), S1 CAN be detected** (audit F4): its best-rule comparator is 97 / 0 / 100 / 0 / 0,
  and the 97 breaks the tie, so five control seeds at 100 give p = 12 / 252 = 0.048. The best-rule table therefore prints the S1 and
  S2 classes marked "descriptive only, not a screen result"; S1 and S2 are read at the final checkpoint only.

5.4 **Reported beside the verdict, descriptive only**: per seed and per rule the headline; k of 5 seeds at 50 or more, with the
exact two-sided 95% Clopper-Pearson interval printed outward at three decimals (the supplement's ladder: 0/5 [0, 0.522], 1/5
[0.005, 0.717], 2/5 [0.052, 0.854], 3/5 [0.146, 0.948], 4/5 [0.283, 0.995], 5/5 [0.478, 1]); the mean evaluation episode length and,
on S1/S2, the recipe study's fly classes (>= 100 steps flies, < 20 crashes early); S4 mean gates passed; the gradient steps and
`ortho_init` read from each run's own zip; the card. The **best checkpoint** gets the same table and classes and never changes the
verdict. Under the best rule the S1 and S2 classes are marked "descriptive only, not a screen result" (5.3).

5.5 **Attained and reliable** (the rubric's counts) are not changed by this control: the matrix column stays the paper's IsaacLab
PPO column. The read-out prints, per cell and rule, attained (some seed at 50 or more) and reliable (every seed at 50 or more) for
the control and the matrix column, and a RUBRIC TRIGGER line: **any change in attained or reliable on the four cells at the final
checkpoint, whatever the screen verdict, sends the rubric, Table 3 and the pair screen to the PI's decision** (section 10.4; audit F7,
reviewer A round 2: "if the result changes which IsaacLab cells are attained, the rubric's IsaacLab PPO row and Table 3 must follow").

## 6. Pre-check (`ilmu_precheck.sh`; no 5 M run starts without `PRECHECK_PASS`)

Gates in order; the first failure writes `PRECHECK_FAIL` and stops.
- **G0 host and tree:** CPU model i7-14700K; the lanes (section 7) inside the grant **8-27** (CPUs 0-7 only if the GO names them in
  `ILMU_GRANT_EXTRA_CPUS`), no CPU or scenario on two lanes, every lane CPU's hyperthread sibling in the same lane; the code tree equal
  to its manifest and no other `.py/.sh/.so` in it; trainer, evaluator and `il_course_arm.py` (md5 `0f0e6019`) equal to their pins;
  the plant band DC 0.7992 / DD 0.1004; both `contract_stamp.py` copies present (sha256 recorded; the gate on the plant is the
  contract hash below); the interpreter Python 3.12.13 and its seven pinned distributions; the lanes' CPUs free (no other process
  pinned there, none >= 10% busy over 5 s, B2's `b2_host_check.py`); each lane's card the expected model, **no foreign compute process
  on it except the GO's tolerated pids under their caps, and at least 6144 MiB free**; MemAvailable >= 16 GiB; the CPU package below
  96 C; no `runs/` yet. The grant, the extra grant and the tolerated pids are written to `PRECHECK_PASS` (`grant ...` line).
- **G1 comparator:** the 15 S1/S2/S8 matrix runs on host_A equal to `comparator_pins.json` (meta.json and the TensorBoard file in full,
  final_model.zip to 16 hex) and their own SB3 record the matrix recipe (12,220 gradient steps, init off).
- **G2 smoke, per lane:** the control recipe on each of the lane's scenarios, seed 1, 163,840 transitions (20 rollouts, 20
  checkpoints); the record check of the run (minibatch 256, `ortho_init` true, 200 epoch passes = **6,400** gradient steps, the
  cell's contract hash, the lane's card, the course parameters on S4) and of its two payloads (5 episodes; the best rule screening
  the 21 candidates). A switch that never reaches the model fails here.
- **G2b, on the lane that runs S4:** the matrix recipe on S4 under the course reward (the optional baseline arm's recipe, 3.1), its
  record (400 gradient steps, init off) and both payloads, so the arm can be switched on without a new pre-check.
- **G3 replay (recorded, never gating; audit F5):** the matrix recipe (no flag) on matrix runs trained on the lane's card -- **lane B:
  S1 seed 1 (5070 Ti); lane C: S8 seed 1, then S2 seed 1 (5060 Ti)**. S8 is on the list because it is one of the two cells that can
  decide; S2 is kept because one more 163,840-transition smoke costs about 2-3 minutes, under the coordinator's 10-minute bound.
  S4's comparator ran on the RTX 3090 and cannot be replayed here (hence 3.1). Each replay's record must show minibatch 4,096 and init
  off (gating); its TensorBoard scalars for the first 20 rollouts are compared bit for bit with the matrix run's. **IDENTICAL** means
  this tree, venv and card reproduce the archived run's first 20 rollouts; it does **not** show that whole runs repeat (DATA_AUDIT M4
  found same-card repeats bit for bit, but GPU training is not guaranteed to repeat, main.tex L483). **DIFFERENT** means the
  comparator is an archived run this setup does not reproduce, so the control-vs-matrix contrast carries repeat noise on top of seed
  noise, as the paper already says of GPU training.
- Recorded: GPU snapshot, CPU topology, `contract_stamp.py` sha256, each control smoke's `time/fps`, the projected wall time.
- A smoke whose log stays at 0 bytes for 180 s with no CPU progress for 60 s is TERMed by its own process group and re-run once.

## 7. Execution

- **Host:** host_A, after the external audit window ends and on the coordinator's GO; launch, watch and pull through runner.
- **Grant and lanes (coordinator's decision on audit B1).** The grant is **CPUs 8-27**. CPUs 0-7 belong to peer session and are refused
  unless the GO names them in `ILMU_GRANT_EXTRA_CPUS`. Default lanes (the GO may override CPUs and scenarios inside the grant; the
  pre-check records what it checked, and launch refuses anything else): lane **B = GPU 0, RTX 5070 Ti, CPUs 8-13, S1 and S4** (three
  whole P-core hyperthread pairs 8-9, 10-11, 12-13, read 2026-10-30); lane **C = GPU 1, RTX 5060 Ti, CPUs 14-19, S2 and S8** (the
  P-core pair 14-15 and the E-cores 16-19). These defaults (IL 8-19) are disjoint from the gym-pybullet S3 kit's (CPUs 20-24), which
  may run at the same time; 25-27 stay spare. Each matrix S1/S2/S8 run was trained on the card its scenario gets here; S4's
  comparator was trained on another host, so S4 balances lane B. 10 runs per lane (15 on lane B with the S4 baseline arm), seed-major
  (B: S1 s1, S4 s1, [S4 base s1,] S1 s2, ...).
- **Jobs:** each IsaacLab python runs in its own process group (`setsid`, its pgid recorded before it execs), `taskset` to the lane's
  CPUs, `nice 10`, under an outer wall limit (training 3 h, final evaluation 30 min, best 90 min), with `CUDA_DEVICE_ORDER=PCI_BUS_ID
  CUDA_VISIBLE_DEVICES=<lane card> OMNI_KIT_ACCEPT_EULA=YES UAV_ROOT=~/uav_v6 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
  PYTHONDONTWRITEBYTECODE=1`. Record checks run under the system python3 (stdlib only), pinned to the lane's CPUs.
- **Guards, before every job:** the worker WAITS, polling every 60 s and never killing anything, while the CPU package is at **96 C**
  or above (unreadable = hot), MemAvailable is under 16 GiB, its card has a foreign compute process or less than **6144 MiB** free,
  or a process outside our recorded groups is pinned to, or >= 10% busy on, its CPUs (another server process held about 14 GiB per card on 10-29;
  external audit evaluations and peer session count as foreign; peer session's idle Isaac Sim context, about 76 MiB, counts too). `launch_ilmu.sh run|resume`
  and the pre-check refuse outright on the same conditions.
- **Tolerated GPU pids (audit F6):** the GO may name foreign GPU processes to tolerate, `ILMU_TOLERATE_GPU_PIDS="pid:maxMiB ..."`,
  empty by default, by pid only and never by name. A listed pid is tolerated while its memory stays at or under its cap; above the
  cap (or with its memory unreadable) it blocks new starts like any foreign process. The 6144 MiB free floor applies whatever is
  tolerated. The list is written to `PRECHECK_PASS`, launch refuses a different list, and the worker re-checks it before every job.
- **Queue:** claim-based. A lane claims a unit (`mkdir claims/<run>`) before training it; a unit claimed by anyone else is skipped.
- **Failures and the one restart:** IsaacSim can exit 0 after an exception, so a run counts as finished only when its record passes
  the check (section 6, G2's checks at the full budget: 5,005,312 transitions, 6,110 epoch passes, **195,520** gradient steps, the 20
  checkpoints `ppo_249984_steps.zip` ... `ppo_4999680_steps.zip`). A run that fails (bad record, non-zero exit, wall stop, or a
  startup hang: 0-byte log for 180 s and no CPU progress for 60 s, TERMed by its own group) is moved to `runs_dead_<UTC>/` and
  **restarted once** from step 0 under the same name; a second failure writes `STOP_<lane>` and that lane ends (the other lane goes on);
  the PI decides. An evaluation that fails or writes a payload the check rejects is set aside in `eval_rejected/` and re-run once; a
  second failure stops the lane the same way. A run never resumes from its checkpoints (`resume` moves a partial run aside).
- **Trees:** deploy tree `~/uav_ilmu` (git archive of the GO commit's `DEPLOY_FILES`), work dir `~/il_mu` (both must not exist before
  deploy; checked 2026-10-30: absent). Run names `il_<S>_ppo_s<seed>_mu`. Nothing is written under `~/v6_il_ppo128` (read only),
  `~/uav_v6` (read only), `~/course_arm`, `~/uav_pas/runs/pas_*` or any other run tree.
- **Stop:** `stop_ilmu.sh new` (no new job) or `now` (TERM the pool's recorded group and each live job's recorded group whose leader
  names its job); never by pattern.
- **Time (estimate; the pre-check prints a measured projection).** The matrix column's runs took 0.22-0.33 h each on these cards
  (TensorBoard wall time of the 15 S1/S2/S8 runs, mirror `v6_il_tb`). The control adds 183,300 minibatch updates of a
  [256, 256, 128] MLP on 256 samples, launch-bound on the GPU at roughly 2-5 ms each, so about 6-15 minutes; plus about 5 minutes for
  both evaluations and the Kit starts. Expected **0.45-0.75 h per run, up to the TRIAGE bound of 1 h**: 10 runs per lane = about
  **5-8 h wall on two lanes** (10 h at the bound), about 9-15 GPU-h in all, plus a 25-35 minute pre-check (four smokes per lane).
  With the S4 baseline arm (3.1): about 1.75-2 GPU-h more, all on lane B, which then ends about 1.75-2 h later. RSS about 6 GB per Kit
  process; two lanes fit the 16 GiB floor on host_A's 61 GiB.

## 8. What goes into the paper under each outcome (proposed; the wording goes to the PI)

The matrix is unchanged under every outcome. **Splice (audit N10):** in main.tex's RQ2 paragraph "Data budget and optimization
schedule" (L384) the text below replaces the clause "No IsaacLab run of the reported release used the CPU-bound minibatch of 256, so
what this difference does to the column is not measured;" and the remainder of that sentence, which begins with a lower-case "the
library study below takes the same 12{,}220 gradient steps ...", is re-capitalized as its own sentence ("The library study below
takes ..."), so no lower-case clause follows a full stop. In Limitations (L481) the LIMIT sentence replaces "Whether its sixteen times
larger minibatches, rather than the stack, set the column is not measured." The supplement gets the per-seed table under both rules
(section 5.4). Register: numbers "reported"; our own re-runs "repeat", never "reproduce"; never "no effect", "outperforms",
"significant" or "equal". The texts are `ilmu_readout.py`'s templates verbatim; `{...}` are filled from the data.

- **Every outcome starts with:** "As a control, IsaacLab PPO was re-trained on S1, S2, S4, and S8 with the update recipe of the CPU-bound stacks, minibatches of 256 and orthogonal initialization, and every other setting of the matrix column was kept: the $128\times64$ shape, ten epochs, the 5\,M-transition budget, the rewards and evaluation of the matrix, and five seeds. The control takes 195{,}520 gradient steps, as the CPU-bound stacks do, against 12{,}220 for the matrix column. At the final checkpoint, {S1_k} of 5 control seeds reached the S1 waypoint on at least half of the evaluation episodes, and {S2_k} of 5 on S2, against 2 and 3 for the matrix column. The control completed {S4_mean}\% of S4 courses, with {S4_k} of 5 seeds at 50 or more, and caught the S8 target on {S8_mean}\% of episodes, with {S8_k} of 5 seeds at 50 or more, against 0 on both for the matrix column."
- **Not supported:** "The screen used in Figure~\ref{fig:matrix_heat} separates the control from the matrix column on none of the four tasks at the final checkpoint. At the final checkpoint, on S1 and S2 the screen cannot separate two configurations at five seeds, because the seeds of the matrix column split between 0 and 100, so whether the update recipe rather than the stack sets those two cells is not resolved. {S4/S8 clause}" where the S4/S8 clause is "On S4 and S8 the CPU update recipe left IsaacLab PPO at the floor at this budget." (both at floor), "On S4 and S8 the control was not separated from the matrix column at this budget, with exact permutation $p$ values of {p4} and {p8}." (both undecided), or "On S4 {clause}, and on S8 {clause}, at this budget." for a mix.
  Limitations: "A control with the minibatch and initialization of the CPU-bound stacks was not separated from the column on S1, S2, S4, or S8 at the final checkpoint, and on S1 and S2 five seeds cannot separate it."
- **Supported (rise):** "The screen used in Figure~\ref{fig:matrix_heat} separates the control from the matrix column at the final checkpoint on {S}, higher by {d} points at an exact permutation $p$ of {p}, so on {S} the column reflects the update recipe as well as the stack{; on S8 both are at the floor | ; on S8 the two are not separated, with an exact permutation $p$ of {p}}. {S4AWAIT if S4 is detected and the baseline arm did not run}At the final checkpoint, on S1 and S2 the screen cannot separate two configurations at five seeds, because the seeds of the matrix column split between 0 and 100, so whether the update recipe rather than the stack sets those two cells is not resolved. The control changes the minibatch size and the initialization together, and with the minibatch size the number of gradient steps, so it does not show which of these carries the difference."
  where S4AWAIT is "The S4 runs of the matrix column were trained on another host and card, so this S4 reading awaits five runs of the matrix recipe on the control's card. " (a placeholder for the PI: no S4 sentence is final while it stands).
  Limitations: "A control with the minibatch and initialization of the CPU-bound stacks was separated from the column by the screen on {S}, so on those tasks the column reflects the update recipe as well as the stack." If S4 is among {S} and the baseline arm did not run, it ends with the placeholder "On S4 this awaits five runs of the matrix recipe on the control's card." (FC-2).
- **Supported (fall or mixed):** unreachable with this comparator at the final checkpoint (5.3); the readout would print the same template with "lower".
- **When the S4 baseline arm ran (3.1), under every outcome:** "On S4, five runs of the matrix recipe trained on the control's card completed {b_mean}\% of courses, with {b_k} of 5 seeds at 50 or more; the control {is higher than them by {d} points | is lower than them by {d} points | has the same five-seed mean as them}, and the screen {separates | does not separate} the two, with an exact permutation $p$ of {b_p}."
- **When S4 is separated from the archived rows but not, in the same direction, from the baseline (FC-1):** S4 leaves the verdict, and the text adds "On S4 the control was separated from the archived matrix runs but not from five runs of the matrix recipe on the same card in the same direction, so the S4 difference is not attributed to the update recipe." Under "not supported" the opening sentence becomes the S4-descriptive variant "The screen used in Figure~\ref{fig:matrix_heat} separates the control from the matrix column on none of S1, S2, and S8 at the final checkpoint." (never "none of the four tasks"; RC-1), the S4 sentence replaces the S4 half of the S4/S8 clause ("On S8 {clause} at this budget." follows it), and the Limitations sentence becomes "A control with the minibatch and initialization of the CPU-bound stacks was not separated from the column on S1, S2, or S8 at the final checkpoint, and on S1 and S2 five seeds cannot separate it. Its S4 difference from the archived runs is not attributed to the update recipe, because five runs of the matrix recipe on the same card do not confirm it." The same holds when the two comparators separate the control in opposite directions. The MATRIX-CELL line goes to the PI, not into the paper text.
- **Every outcome ends with:** "At the best checkpoint, the five-seed means of S1 Reach, S2 Reach, S4 completion, and S8 Catch are {best_c} for the control and {best_m} for the matrix column. This checkpoint rule is reported beside the final one and does not decide. The matrix column is unchanged, and the control is reported beside it under both checkpoint rules. It is one configuration on four tasks with five seeds, so it does not show what the update recipe does on the other four tasks, under other libraries, or at other budgets."
- **Abstract (both referees):** under every outcome the abstract does not place "one sixteenth as many optimizer steps" beside what
  "decided which tasks were learned"; the step count stays a stated fact in RQ2. Under "supported" the abstract may say that the
  update recipe moved IsaacLab PPO on the detected task(s); the wording is the PI's.
- **Never claimed, under any outcome:** that the gradient-step count (rather than the minibatch size or the initialization) causes a
  difference; anything about S3, S5, S6, S7, TD3, other stacks, libraries or budgets; that S1 or S2 shows "no difference"; a
  best-rule class of S1 or S2 as a screen result; a difference between cards or hosts; a corrected significance.

## 9. What the control cannot show (stated before the run)

- **Which of the bundled changes matters.** Minibatch size, gradient-step count and initialization move together; a detection is
  attributed to "the CPU update recipe", not to the step count. Separating them needs a minibatch-only arm (open question 1) and,
  for the step count proper, an arm that changes epochs at a fixed minibatch.
- **S1 and S2 at five seeds.** The comparator's 2/5 and 3/5 splits make both cells undetectable by the paper's rule at the final
  checkpoint (5.3); the k of 5
  and the Clopper-Pearson intervals are all that can be said, and they overlap at any outcome.
- **Repeat noise.** GPU training is not guaranteed to repeat; a repeat of IsaacLab S1 PPO seeds 1-3 at the matrix recipe reached the
  waypoint on none against two of three (main.tex L483). G3 records whether this tree repeats the comparator's first 20 rollouts on
  each card; it does not repeat whole runs.
- **S4's comparator ran on another host and card** (RTX 3090); the control's S4 runs on the 5070 Ti. Same trainer, evaluator, plant
  hash and recipe; card and host are not part of the contract. Only the optional same-card baseline arm (3.1) can separate this
  confound from the update recipe on S4; without it an S4 detection stays provisional (S4AWAIT, section 8).
- **Everything outside the update recipe stays bundled**: IsaacLab's collection topology (128 x 64 against 4 x 2,048, which changes
  GAE horizons and the timeout bootstrap of `isaaclab_rl`), the plant, observations, terminations, GPU arithmetic and the library.
  The control asks only whether the update recipe moves these four cells, not whether IsaacLab "is" any of the CPU stacks.
- **Budget:** 5 M transitions only; the 20 M budget study (L386) is not repeated.
- One library (SB3), PPO only, four of eight scenarios, five seeds; descriptive except for the screen rule.

## 10. Decisions for the PI (before the GO unless marked)

1. **Bundled vs separated.** Registered: the bundle (minibatch 256 + orthogonal init), as both referees specify. Alternative: add a
   minibatch-only arm. Recommendation: **not now**; if the bundle is detected on S4 or S8, add a minibatch-only arm on the detected
   scenario(s) only (5 runs each, same kit, its own short pre-registration), since S1/S2 cannot be detected at the final checkpoint.
2. **The S4 baseline arm (3.1; pending the PI, built both ways).** Yes: `ILMU_S4_BASE=1` at the GO, 5 runs, about 1.75-2 GPU-h and
   1.75-2 h more on lane B, reported beside the archived 3090 rows as a same-card check. No: the arm runs only after an S4 detection
   and the PI's later word. Either way G3 now replays S8 (decisive) as well as S1 and S2, and the GO request quotes every replay line.
3. **Lane grant (decided by the coordinator on audit B1).** Grant 8-27; defaults B = GPU 0 + CPUs 8-13, C = GPU 1 + CPUs 14-19 (disjoint from the gpb S3 kit's 20-24); CPUs
   0-7 (peer session's) only through `ILMU_GRANT_EXTRA_CPUS` at the GO. The GO must still confirm with the other host_A sessions that both
   cards hold no foreign compute context (peer session's idle Isaac Sim context counts; at 2026-10-30 17:00 a `.venv/bin/python` group, pgid
   1007173, held about 600 MiB per card) or name such pids with caps in `ILMU_TOLERATE_GPU_PIDS`.
4. **Rubric, Table 3 and the pair screen** (after the run): registered default, keep the matrix column and report the control beside
   it. **Trigger (audit F7):** any change in attained (at least 1 of 5 seeds at 50 or more) or reliable (5 of 5) on the four IsaacLab
   PPO cells at the final checkpoint, whatever the screen verdict, sends the rubric, Table 3 and the pair screen to the PI's decision;
   the read-out prints the trigger line.
5. **The fold** (after the run): the write into `resultsV3/arms/` (name `il_ppo_128x64_mb256_ortho`, the read-out's and the stage's
   arm name, which matches reviewer A's label "the CPU recipe on IsaacLab"; the S4 baseline, if run, as `il_ppo_128x64_s4base`) is a
   separate approval.

## 11. Timing and what was known

Written before any control run, smoke or score. Known: the matrix column's per-seed values under both rules and their records
(section 2); the recipe study (L373-375) including its orthogonal-initialization variant at 256 x 16 (flies S1 3/3, completes no
S4 course); the library study (12,220 steps at minibatch 2,048 completes S4 under three libraries); the 20 M budget study; the S1
repeat; both referees' reports and TRIAGE. Not known: any IsaacLab run at minibatch 256 (none exists: DATA_AUDIT item b).

## 12. Commits and audit

- `d7332387`: the kit and the first text of this file.
- Independent audit (2026-10-30): **GO-with-fixes**, B1, F1-F9, N1-N11. The coordinator decided: B1 grant 8-27 with the defaults of section 7; F1-F4 reworded as the audit says and
  scoped to the final checkpoint; F5 G3 replays S1 on B and S8 (plus S2) on C, and the optional S4 baseline arm built both ways (3.1),
  pending the PI; F6 the pid allowlist with caps; F7 the attained/reliable trigger; F8 the S4 file pins; F9 one refusal test per
  surviving mutant and a re-run of the auditor's eight mutants (`MUTATION.md`); all NITs. The fix commit is the one that adds this
  section; it changes no rule except as listed here, and no run, smoke or score had happened.
- Fix check on `4c0b7d22` (2026-10-30): GO once FC-1 lands; 14 of 14 mutants caught. The commit after `4c0b7d22` applies FC-1 (the
  S4 reading with the baseline: both comparators, same direction; S4DESC; direction in S4BASE; the MATRIX-CELL line), FC-2 (the
  Limitations placeholder), FC-3 (resume retires dead group records) and FC-4 (RUNBOOK note); FC-5 skipped by the coordinator.
- Re-check of `cb4abc6b` (2026-10-30): GO after RC-1. The next commit applies RC-1 (the S4-descriptive "not supported" opening,
  "none of S1, S2, and S8"), RC-2 (a test with the two comparators in opposite directions), RC-3 (the watchdog test's stand-in sleeps
  60 s) and the two style NITs (S4DESC without the aside; the S4-descriptive Limitations variant in two sentences).
- Registration and the GO commit: appended here after the coordinator's GO.
- 2026-10-31, confirm of `cb2f3fc6` (AUDIT.md, "Confirm cb2f3fc6"): GO for deploy, code side. Left for the GO: the PI's word on the
  S4 baseline arm, the clear cards and CPUs, and this registration.
- 2026-10-31 22:3x +0700, registration and GO: the PI approved the S4 baseline arm of section 3.1 ("yes extras but tmr",
  2026-10-31 00:xx) and the launch once host_A is free ("host_A will be free in the next 4.2 hrs", "be ready by that time to run all
  above", 22:2x). GO: deploy this commit; audited code `cb2f3fc6`, no file other than this one changed after it; lanes as in
  section 7, B = GPU 0 + CPUs 8-13 (S1, S4), C = GPU 1 + CPUs 14-19 (S2, S8); `ILMU_S4_BASE=1` (25 runs);
  `ILMU_GRANT_EXTRA_CPUS` empty. `ILMU_TOLERATE_GPU_PIDS` is set at the pre-check only if a foreign context remains on a card and
  the coordinator names it, and is recorded in the `grant` line of `PRECHECK_PASS`. Nothing had run.

## Result (2026-11-01, appended; no rule above changed)

- Run: pre-check PASS 2026-11-01 02:58 (grant 8-27, no extra CPUs, no tolerated pids; tree digest `ea348b5a`; G1 15/15 at 12,220
  gradient steps; G2 and G2b smokes OK; G3 replays `replay_B_S1`, `replay_C_S8`, `replay_C_S2` all IDENTICAL, 230 values over the
  first 20 rollouts). Launched 03:22 (pool pgid 1275423), POOL COMPLETE 07:47; 25 of 25 DONE and SCORED, no FAIL, STOP or HANG.
  The only WAITs (10-17 min, three) were a previous run's `omni.telemetry` child left on the lane CPUs; each cleared by itself.
- Pull: `v6_il_mu_host_A` (git-ignored), `SHA256SUMS_host_A` sha256 `2a21e87f…` (817 files, 500 periodic checkpoints
  listed and left on host_A), 317 pulled files equal. `stage_fold_ilmu.py` passed every guard and record check.
- Final checkpoint (deciding), control vs matrix, seeds 1-5: S1 0 0 0 0 0 vs 100 0 100 0 0 (p 0.444, undecided); S2 0 0 0 0 0 vs
  100 0 100 100 0 (p 0.167, undecided); S4 0 100 100 100 100 vs 0 0 0 0 0 (+80, p 0.048, detected, control higher); S8 10 12 19 0 24
  vs 0 0 0 0 0 (+13, p 0.048, detected, control higher). Every S1 and S2 control seed is in the crashes-early class (mean episode
  length 7-14 steps). S4 baseline (matrix recipe, same card): 0 0 0 0 0; control vs baseline p 0.048, detected, same direction.
- Best checkpoint (reported, never deciding): S1 0 vs 39.4, S2 0 vs 60, S4 80 vs 0 (p 0.048), S8 0 0 1 0 0 vs 0 (both at floor).
- VERDICT (final checkpoint): supported (rise). MATRIX-CELL: the matrix recipe on the control's card is at the floor on S4, as the
  archived 3090 runs are. RUBRIC TRIGGER (10.4): attained changes on S1 (1 -> 0), S2 (1 -> 0) and S4 (0 -> 1); the rubric, Table 3
  and the pair screen go to the PI.
- Recomputed by the coordinator from the 50 payloads and the resultsV3 comparator rows with its own permutation code: every value,
  p and class above agrees. Nothing is written to `resultsV3/` or the paper before the PI's word.
- Fold (2026-11-01, the PI: "fold default", the registered default of 10.4): the rubric, Table 3, the pair screen and the matrix
  column are unchanged; the control is written beside the matrix as `resultsV3/arms/il_ppo_128x64_mb256_ortho` (20 rows per rule)
  and the S4 baseline as `resultsV3/arms/il_ppo_128x64_s4base` (5 rows per rule), by the writer this commit adds,
  `build_resultsv3_arm_il_mu.py` (Mac only, never deployed; it pins the `SHA256SUMS_host_A` sha256, the GO commit, the tree and code
  digests and the grant line of `PRECHECK_PASS`, re-runs `stage_fold_ilmu.stage()` and the read-out, and never overwrites an arm).
  The paper text is the coordinator's shortened form of section 8 in main.tex, with the registered text in the supplement.

## Amendment r71 (2026-11-06, written before any r71 run, smoke or score)

**Status.** Append-only, like everything above. Requested by maintainer for r71 (two blind peer reviews of main @ 559b9138, both
"major revision", top concern: the IsaacLab PPO column ran a different update recipe). Nothing here changes a matrix cell or any text above. Written by runner, on branch `r71-runner`.

### R1. Question

The control above covers S1, S2, S4 and S8. **Does IsaacLab PPO's matrix outcome on S3, S5, S6 and S7 change when its update recipe is
the CPU stacks' (minibatch 256 and orthogonal initialization, hence 195,520 gradient steps) and nothing else changes?** It completes the
arm to all eight scenarios. It has the same limits as section 9: the minibatch size, the initialization and the gradient-step count
move together.

### R2. What the records show (read from resultsV3 at 559b9138 before any run)

The comparator is the matrix column, the cells the paper prints; contract hashes are the matrix cells'.

| cell | reward (train and score) | headline | final, seeds 1-5 | best, seeds 1-5 | comparator trained on | contract hash |
|---|---|---|---|---|---|---|
| S3 | harmonized `absclip` | gated track success (`track_success_rate_gated`) | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | host_A, RTX 5070 Ti | `d49ef82cf8762ecf` |
| S5 | harmonized `dnorm` | Reach (0.5 m) | 0 / 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 / 0 | host_A, RTX 5070 Ti | `c3c24df176d7011d` |
| S6 | course, K_P 80, F 800 | course completion | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | the RTX 3090 host (`/<home-B>`) | `010e2dd21b6d1cc7` |
| S7 | course, K_P 80, F 800 | course completion | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | the RTX 3090 host (`/<home-B>`) | `2f3d1660a997c069` |

S3 and S5 rows: `resultsV3/per_seed.csv` and `resultsV3/v5rule/per_seed.csv`, cells `il_S3_ppo`, `il_S5_ppo`, arm `il_ppo_128x64`. S6 and S7
rows: `resultsV3/arms/course_f800_ppo/{,v5rule/}per_seed.csv`, cells `il_S6_ppo`, `il_S7_ppo`, arm `course_f800_il_ppo_128x64`, metric
`completion_rate` (the matrix's S4/S6/S7 headline is course completion; `emit_v6_tables.py` MATRIX block). **S7 is contact-free in the
paper**; IsaacLab records no contact on S7 (`collision_rate_explicit` empty in the course arm's `measures.csv`), so the matrix's IsaacLab S7
value is the raw completion and the control's is read the same way. The comparator's recipe, read from its own artifacts (meta.json of the
five S3 and five S5 runs, and the S6/S7 course-arm payloads): `batch_size 4096`, 128 x 64, 5,000,000 requested transitions, no reward or
observation normalization. Evaluation, all four: 100 episodes, eval seed 900, spawn jitter 0.1.

The S3 and S5 comparator runs were trained on the RTX 5070 Ti (lane B's card). The S6 and S7 comparator runs were trained on the
RTX 3090 and cannot be replayed here; this is the S4 situation of section 3.1.

### R3. Design

**The same change set as the control: `--batch_size 256 --ortho_init`** (`ILMU_ARM_FLAGS` of `ilmu_env.sh`, unchanged), on S3, S5, S6, S7,
seeds 1-5, 5,000,000 requested transitions (611 rollouts = 5,005,312 transitions, 195,520 gradient steps), 128 environments x 64 steps, ten
epochs, spawn jitter 0.1 in training, the reward of each matrix row: S3 `--reward_mode absclip`, S5 `--reward_mode dnorm`, S6 and S7
`--reward_mode course --course_K_P 80 --course_F 800` (`ilmu_reward_flags`). The trainer and the evaluator are the control's, byte for byte
(trainer md5 `b2b57be0`, evaluator md5 `65289e31`, `il_course_arm.py` md5 `0f0e6019`; the pre-check pins them). The course-arm evaluator's
harmonized path leaves every headline unchanged (section 4, pinned by `test_ilmu_kit_files.py` for the control's cells; S3 and S5 use the same
harmonized code path as S1, S2 and S8). IsaacSim 6.0.1.0 / IsaacLab 6.1.14 / SB3 2.9.0 in `~/source/il6-venv`, 20 periodic checkpoints,
the plant `~/uav_v6` (read only).

**The kit is the control's kit with four scenarios added** (commit list in R9): `ilmu_env.sh` (tasks `Isaac-Uav-S3-Figure8-v0`,
`S5-ObstacleNav`, `S6-ObstacleGateRacing`, `S7-MazeNavigation`; rewards; the scenario list of the lane check; tree and work names and the
comparator-pins file are overridable: `ILMU_TREE`, `ILMU_WORK`, `ILMU_PINS`; replay scenarios per lane `ILMU_B_REPLAY`, `ILMU_C_REPLAY`),
`ilmu_record_check.py` (the four scenarios with the matrix cells' contract hashes above), `score_ilmu.sh` (run-name pattern S1-S8),
`comparator_pins_r71.json` (built by `make_pins_r71.py`), `ilmu_readout_r71.py`, `stage_fold_ilmu.py --r71` and the writer's `--r71` mode.
No line of the first four scenarios' behaviour changes (their tests run unchanged).

**Execution (host_A, through runner).** Deploy tree `~/uav_ilmu_r71`, work dir `~/il_mu_r71` (neither exists before deploy). Grant
CPUs 8-27, CPUs 0-7 never. **Lane B = GPU 0 (RTX 5070 Ti), CPUs 8-13, S3 and S5**: the card of the S3/S5 comparator runs. **Lane C = GPU 1
(RTX 5060 Ti), CPUs 14-19, S6 and S7.** 10 runs per lane, seed-major; the guards, the restart-once rule, the stop rules and the claims of
section 7 are unchanged. CPUs 20-27 stay free for the scripted reward check of the same release (kit `probes/s12_scripted_*`, CPU only).
No other host_A session's process, no another server process, no `~/uav_pas/runs/pas_*`, no first-round `~/refctrl` file is touched.

**Pre-check (section 6, with these changes).** G0 as before. **G1 comparator:** the ten S3/S5 matrix runs in `~/v6_il_ppo128` equal to
`comparator_pins_r71.json` (meta.json, TensorBoard file, final_model.zip to 16 hex) and record the matrix recipe in their own zips (12,220
gradient steps, init off). The S6/S7 comparator is pinned by file (tracked payloads and mirrored meta.json / TensorBoard files, as S4) and
checked on the Mac by `ilmu_readout_r71.py pins --mirror`. **G2 smoke, per lane**: the control recipe on each of the lane's scenarios, seed 1,
163,840 transitions, record and both payloads checked as in section 6 (6,400 gradient steps, `ortho_init` true, the cell's contract hash,
the course parameters on S6/S7). **G2b does not apply** (no S4). **G3 replay (recorded, never gating): lane B, S3 then S5**, the matrix
recipe on the 5070 Ti, first 20 rollouts compared bit for bit with the matrix runs `il_S3_ppo_s1`, `il_S5_ppo_s1`. **Lane C has no replay**:
its scenarios' comparator ran on the 3090. There is no same-card baseline arm for S6 and S7 in this registration (R6).

### R4. Scoring

As section 4, final and best rules, for S3, S5, S6, S7: `--episodes 100 --seed 900 --spawn_jitter 0.1`; final `--ckpt <run>/final_model.zip`;
best `--ckpt_dir <run>/ckpt --select_by reward` (20 periodic checkpoints + final screened by mean return, then a fresh rollout). S6 and S7 are
scored on course completion (the evaluator reads the course reward from the run's meta.json), S3 on gated track success, S5 on Reach. The
stage stores, beside the headline, the measures the course arm stores: `progress_mean`, `progress_n_targets`, `any_goal_rate`,
`mean_goals_reached`, `timeout_rate` (= `frac_full_horizon`), `collision_rate_explicit` (where the payload has it), `mean_reward`. Every payload
is judged by `ilmu_record_check.py payload` (the pinned evaluator sha256, the cell's contract hash, the recipe fields).

### R5. Readout and the rule (`ilmu_readout_r71.py`)

The rule is section 5.1 unchanged, per scenario: the control's five per-seed headlines against the matrix column's, **final checkpoint
deciding**, two-sided exact permutation test of the difference in five-seed means over all 252 splits, **detected iff p < 0.05 and
|difference| >= 10 points**, otherwise both at floor (both means <= 5), both high (both >= 90) or undecided; difference = control minus
matrix; the best checkpoint is reported beside with the same classes and never decides; no multiplicity correction is applied or claimed.

**What the rule can show with these comparators, computed before any run** (`ilmu_readout_r71.py reach`): every comparator is at the floor, so
as for S4 and S8 a detection is possible **only upward**, and only if **at least four of five control seeds score above 0** with a mean of at
least 10 (four non-zero seeds against five zeros: p = 12 / 252 = 0.048; five: 2 / 252 = 0.008); three non-zero seeds give 0.167. The same holds
under the best rule (S5's comparator 1 / 0 / 0 / 0 / 0 does not change it). The classes reachable are both at floor, undecided, detected upward.

**Reported beside, descriptive only**: per scenario and rule the five headlines, k of 5 seeds at 50 or more with the exact two-sided 95%
Clopper-Pearson interval, attained and reliable for the control and the matrix column, mean episode length, S6/S7 graded progress and contact
measures. **The completed column**: attained (some seed at 50 or more) and reliable (every seed at 50 or more) counts of the control and of the
matrix column, over the five unflagged scenarios (S1, S2, S3, S4, S6) and over all eight, using the first fold's S1, S2, S4, S8 values; any
scenario whose attained or reliable status differs is listed. As in section 10.4, **any change in attained or reliable on any scenario at the
final checkpoint, whatever the screen result, goes to the PI and the maintainer's decision** on the rubric, Table 3 and the pair screen. There is no
verdict sentence and no registered paper text in this amendment: the paper decision is the maintainer's and the PI's, after the numbers.

### R6. What this extension cannot show (stated before the run)

- Everything in section 9 applies: the bundled minibatch / initialization / step-count change, one library, PPO only, 5 M transitions, five seeds.
- **S6 and S7: the comparator ran on another host and card** (the RTX 3090); the control's runs are on the 5060 Ti. Same trainer, evaluator,
  plant hash and recipe; card and host are not part of the contract. For S4 a same-card baseline (section 3.1) separated the card from the
  recipe and found the matrix recipe at the floor on this card as well. **No such baseline is registered for S6 and S7.** If either is
  detected, the reading is "the control is higher than the archived 3090 runs", not "the update recipe", until five runs of the matrix recipe on
  the control's card are added (about 0.35-0.4 GPU-h per run); that is a separate request to the maintainer and the PI.
- S3 and S5: the comparator and the control share a card (the 5070 Ti); GPU training is not guaranteed to repeat (section 9), and G3 records
  whether this tree repeats the comparator's first 20 rollouts.
- S7's completion is not collision-free by construction (contact does not end an S7 episode); IsaacLab records no contact, so the matrix's and the
  control's IsaacLab S7 values are both raw.
- A detection is a screen result at five seeds, not an effect size.

### R7. Fold (a separate step; the PI's word)

Through the arm's only writer, `build_resultsv3_arm_il_mu.py --r71`: it extends `resultsV3/arms/il_ppo_128x64_mb256_ortho` (by 20 rows per
rule and 40 measures rows) so that the arm holds all eight scenarios x five seeds x both rules, with its README provenance as before. It
refuses unless the directory is the first fold's byte for byte (sha256 of its four files pinned), never alters one of the existing rows
(re-read after writing), refuses a second run, and works on a scratch copy unless `--write` is given. **`--write` is run only after the PI's own
confirmation**; the maintainer's message quotes his approval of the resultsV3 write for this item, and the runner holds the write until the PI
confirms it in his own words. The pins of the run (sha of `SHA256SUMS_host_A`, deployed commit, tree and code digests, grant line) are added
after the run in their own commit (`R71_PINS`), as the first fold's were; until then `--write` refuses. Beside the matrix, never merged into it.

### R8. Never claimed

That the gradient-step count (rather than the minibatch size or the initialization) causes a difference; anything about TD3, other stacks,
libraries or budgets; a difference between cards or hosts; a corrected significance; that a scenario at the floor "shows no difference".

### R9. Commits and audit

Kit and this amendment: `r71-runner` (the commit that adds this section is the registered version; the GO commit is the one the pre-check
deploys). Audit: by the runner's own tests (the control's tests unchanged and green, new tests for each added path, one refusal test per new
guard) and the maintainer's review; no independent auditor was available to this session (usage rule: no helper sessions).

## Addendum r71-S7 (2026-11-06 12:4x +07, written before any clearance re-score run)

**Why.** IsaacLab keeps no contact counter on S7, so the five new `il_S7_ppo_s{1..5}_mu` values (final 80.0, best 79.6) are raw, while every other
stack's S7 headline is contact-free. The maintainer (item 2) asked for the same runs under the matrix's common
clearance rule. Evaluation only; no training; nothing is written into resultsV3.

**Rule (E3's, `PREREG_E3.md` sections 3, 5, 6, unchanged).** An episode is safe-complete at tau iff the task was completed ignoring any contact clause
(`completed_contact_agnostic_per_episode`; on S7 this equals `completed_per_episode`) AND its minimum canonical clearance (vehicle centre to obstacle surface,
`min_clearance_per_episode`) is at least tau. Primary tau 0.15 m; sensitivity 0 and 0.22 m (E2's three). Contact at tau is a minimum strictly below tau.

**Rows.** The 5 final models (`runs/il_S7_ppo_s{1..5}_mu/final_model.zip`) and the 5 best-rule models (`--ckpt_dir runs/<run>/ckpt --select_by reward`, as the
control's own scoring), 10 evaluations. Eval seed 900, 100 episodes, spawn jitter 0.1: the control's own scoring draws, so the same episodes.

**Evaluator.** E3's IsaacLab course copy (`~/e3run/build/il_course/eval_v6_isaac_sb3.py`, sha256 1b72aefa6b57e896f524d0f13221500b9f9764238e8279a62e32bb1dbca92e11, built from the
control's pinned evaluator 8d2cfff8b373921f783b2b9482bdcdd9f67bb16fa7512561db162ff880ea8282 by additive lines only; `e2_clearance.py` dc061cdd beside it), the path E3 used for the 150 final
checkpoints. Card 1 (RTX 5060 Ti, the card that scored these runs and that E1/E3 used), UAV_ROOT ~/uav_v6, nice 10; the finals on CPUs 14-19, the best-rule runs on CPUs 8-13.
The copy is staged as `~/s7_clr_r71/harness/` (E3's `harness/il_course` layout: the two E3 files copied from the build, `il_course_arm.py` md5 0f0e6019 symlinked, as the evaluator imports it from its own directory; the first attempt at 12:28 failed at that import within 3 s and wrote no payload). Output only under host_A `~/s7_clr_r71`; the control's work dir `~/il_mu_r71` and the kit tree are not touched.

**Gate (per payload; any failure excludes that payload from the analysis and is reported, nothing is retried silently).**
(1) every key of the control's own payload (`eval_final/<run>.json` or `eval_best/<run>.json`) is equal in the re-score, value for value (the file is read as JSON; no float tolerance), the
added keys being only `min_clearance_per_episode`, `e2_checks` and E3's five lists; (2) the five E3 keys have 100 bools each (`contact_native_per_episode` and `native_success_per_episode` null);
(3) mean(`completed_per_episode`) x 100 = `completion_rate`; contact-agnostic equals completed per episode; (4) `e2_checks` reports no non-finite episode and 100 episodes. If (1) fails on card 1 the
re-score is not a re-score of those episodes: it is reported as "not reproduced" with the differing keys, and is not used as a clearance value.

**Reported (per seed, per rule; judge: `s7_clearance_r71/judge_s7_clearance.py`).** raw completion (the control's value); safe completion at 0.15 m (primary), at 0 and at 0.22 m;
touch share = share of the 100 episodes whose minimum clearance is below 0.15 m, and the same among the completed episodes; mean of the per-episode minimum clearance. Per scenario:
five-seed means, and the screen against the matrix S7 contact-free values (all zero on IsaacLab, the rescore_s7 overlay) with the registered rule (two-sided exact permutation, detected iff p<0.05 and difference >= 10).
**Never claimed:** that a safe completion value is a measure of safety across stacks (termination on contact differs, E3 section 1); anything about seeds 6-10, TD3 or other scenarios.
The re-score is staged in scratch beside the arm and is not part of the arm's four files.

**Gate correction (2026-11-06 ~12:55, after the ten payloads existed, before any value was read).** Gate (1) above said "every key equal"; I forgot that the payload's `scorer`
stamp (evaluator path and sha256) differs by construction between the control's evaluator (8d2cfff8) and E3's copy (1b72aefa), which E3's own gate also treats separately ("the scorer stamp
equal to the E3 copy's pinned sha256"). The first judge run therefore refused all ten payloads on that one key only (listing the differing keys of each file showed `scorer` alone). Corrected
gate (1): every key other than `scorer` and the added keys is equal, and `scorer.sha256` equals the E3 copy's 1b72aefa6b57e896f524d0f13221500b9f9764238e8279a62e32bb1dbca92e11.
No threshold, row or rule changed.
