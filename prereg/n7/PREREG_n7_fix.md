# N7-FIX: IsaacLab PPO trained with the true terminal observation, on the matrix S8 cell and on the update-recipe control's S3
# (pre-registration, round 5: round 4 plus five new S8 stock runs)

Written by the maintainer 2026-11-12 on the PI's choice (2) (about 11:20): run the fixed-wrapper test on the matrix S8 cell (card 1) and
on the update-recipe control's S3 (card 0), in parallel. It replaces the S3-only draft
and adopts the corrections of both reviews of that draft (cited below as F and O). Round 3 adopts the second-round reviews (cited F2 and O2). Round 4 adopts the round-3 re-checks (F3, O3).
Round 5 (the PI's word, 2026-11-12, before any run of this test): five new S8 stock runs, seeds 6-10, join the stock arm (§3.1,
§7, §8). Nothing of this test runs before the code audits, the gates of §5 and the maintainer's GO.

## 1. What is known before this test (measured today, all counted runs replayed their archived runs bit for bit)
Time-out share of training transitions (the episodes that end at the time limit are the ones the shipped wrapper bootstraps from
the next episode's first observation), counted by the marked-block counter (N7 prereg A4.5, A5, A6):
- matrix S1 s2: 3 of 549,438 episodes (staggered first episodes only); S2 s2: 4 of 548,406 (same); S3 s1: 0 of 156,532.
- matrix S8 s4 (fails, Catch 3): 16.3 % of transitions, first full-length time-out at 1.49 M; S8 s1 (fails, 12): 36.7 %, at 1.32 M.
- control S3 s1 (does not track): 73.6 %, at 1.25 M; control S3 s4 (tracks): 78.9 %, at 1.00 M.
Failing runs on S5 and S7 also end many episodes at the time limit (`data/tb_join.csv`) and are not part of this test.

## 2. Questions
- S8 (matrix): does training with the true terminal observation change the Catch of IsaacLab PPO on S8 under the matrix recipe?
- S3 (control): does it change the share of control-recipe runs that track the figure-8?
Each cell is read on its own (§7); no statement is made about cells not trained.

## 3. Arms and run trees
### 3.1 S8, card 1 (RTX 5060 Ti, the card of the matrix S8 runs)
- Recipe of record: `~/s578_trial/il/train_v6_isaac_sb3.py` (md5 93ce7bf1) `--task Isaac-Uav-S8-DynamicPursuit-v0 --algo ppo
  --seed k --num_envs 128 --n_steps 64 --timesteps 5000000 --reward_mode task --spawn_jitter 0.1`, with the launch environment of
  `~/s578_trial/trial/task_trial_il.sh` (OMNI_KIT_ACCEPT_EULA, UAV_ROOT=~/uav_v6, CUDA_DEVICE_ORDER=PCI_BUS_ID,
  CUDA_VISIBLE_DEVICES=1, PYTHONDONTWRITEBYTECODE=1, OPENBLAS_NUM_THREADS=1, OMP_PROC_BIND=false, PYTHONPYCACHEPREFIX), one core
  (the matrix runs had one core; no `--ortho_init`, so the init does not depend on the thread count), contract 8d3ee729a7edc893.
- Run tree: byte copies (sha256-checked) of all five files of `~/s578_trial/il/` plus the fixed trainer copy.
- Stock arm: all five archived matrix S8 runs (final Catch 12, 59, 71, 3, 19; the paper's cell). Seeds 1 and 4, one from each lane
  (seed 1 from `runs_il`, seed 4 from `s25/runs_il`), replayed bit for bit over the full run today (counted runs), which supports the archive as the stock arm
  through the time-out regime.
- New stock runs (round 5): seeds 6-10 with the trainer of record itself (the run tree's byte copy of md5 93ce7bf1, not the fixed
  copy), the same argv and launch environment, no N7 flag. The S8 stock arm is the ten runs: archived seeds 1-5 and new seeds 6-10.
  Table 3 keeps the five archived seeds (the matrix protocol); the new runs serve this test and the supplement only. Before stock
  6, the stock launch itself (same worker arm, same tree file) runs seed 1 for 20 rollouts into a scratch directory; every
  TensorBoard scalar but `time/fps` equals the archived run at all 20 dumps, or no new stock run starts (F5-1).
- Fixed arm: seeds 1-10, `--true_terminal_obs`. Core 7 (one core), card 1.
- Order on card 1: fixed 1, stock 6, fixed 2, stock 7, fixed 3, stock 8, fixed 4, stock 9, fixed 5, stock 10, then fixed 6-10.
### 3.2 S3, card 0 (RTX 5070 Ti, the card of the control's S3 runs)
- Recipe of record: the il_mu kit trainer `train_v6_isaac_sb3.py` (md5 b2b57be0) with the
  control's argv (`--batch_size 256 --ortho_init`, absclip, 128 × 64, 5 M, jitter 0.1) and the `ilmu_job_env` words plus
  `OMP_NUM_THREADS=6` (the deviation of N7 A6.3: `--ortho_init` depends on the intra-op thread count; with it the seed-1 and
  seed-4 counted runs replayed the archived runs over the full run), cores 5,26,27, nice 10, contract d49ef82cf8762ecf.
- Run tree: byte copies (sha256-checked) of all three files of the kit directory plus the fixed trainer copy.
- Stock arm: the five archived control runs `~/il_mu_r71/runs/il_S3_ppo_s{1..5}_mu` (gated Track 0, 0, 0, 100, 100).
- Fixed arm: seeds 1-10, `--true_terminal_obs`.
### 3.3 Common
- One run per card at a time; the two cards run in parallel. Every 5 M run starts in a new, empty directory. Neither card overlaps
  the IL evaluation lane (H3) or any other card job.
- Every GPU job of this test (gates, runs, scoring) holds the card lock and the core locks; a card starts only when no H3
  evaluation process is on it (not at a clock time).
- Run time: the estimate is today's counted runs' wall time (S3 control 0.32-0.33 h, S8 0.18-0.19 h) times G5's flag-on/flag-off
  ratio; if a cell's runs (S8: fifteen, S3: ten), scoring included, exceed 5 GPU hours (S8) or 4 GPU hours (S3), the maintainer reports
  to the PI before that cell's runs.

## 4. The fix (one sha-pinned module, marked blocks in each trainer copy)
- One module `n7_fix.py`, pinned by sha256, holds all fix code. Each trainer copy loads it by path with a sha256 check (the kit
  trainer does not put its own directory on `sys.path` in absclip mode; F2-M7). Each trainer copy differs from its original only by
  marked blocks; a tool that strips N marked blocks (each BEGIN/END pair, numbered, no nesting) gives the original byte for byte
  (G1; O2-M1). The block reads `n7_fix.py` once in binary, checks it against the literal sha256 pin and executes those bytes into a
  new module (no import, no `spec_from_file_location`; O3-5). A gate copy has one more marked block before `model.learn(` (the
  harness) and declares `--n7_gate {g2b,g3,g4}` and `--n7_pass` inside its ARG block, before `parse_known_args`; the production copy
  does not declare them, so there they are refused as unknown (O2-M2, O3-3).
- Flags: `--true_terminal_obs` (replace mode) and `--n7_shadow` (refused without the first): shadow mode runs the capture, the stash
  checks and all counts, but leaves the stock row in `terminal_observation` and counts would-be replacements separately (O2-N-B3).
  Any unknown argument is refused before Kit starts (both trainers use `parse_known_args`). Install line and meta record
  `n7_mode: shadow|replace`, the module sha256 and the card name.
- Block sites per trainer: the line table of `S8_READONLY.md` §4 (O2-M7 confirms a unique anchor for each, and that the capture stays
  the outermost `_reset_idx` patch: capture, jitter, task arm, v5, env).
- Step scope (O2-M6): the wrapper subclass overrides `step_wait`: set the step flag, record the env's step counter c0, call the
  stock `step_wait`, and in `finally` clear the flag and the stash. The capture runs only while the flag is set and the counter is
  c0 + 1; never during `env.reset()`. Install-time guards: `gym_env.spec.max_episode_steps is None`, no `step` in the env's
  instance dict, no gym `TimeLimit` in the chain, `cfg.observation_noise_model` None, no interval events, algo ppo, fast variant of
  the wrapper. Pinned by value and checked at install (O3-5, F3-8): the file of `inspect.getfile(type(raw_env))`, S3 `env.py`
  be3ec17e…, S8 `env.py` 6299df0a… plus `il_task_arm.py` aafa9431… (not the contract digest); `isaaclab_rl/sb3.py` 81810ab7…;
  SB3 2.9.0 `on_policy_algorithm.py` ce1984ea…
- Capture: at `_reset_idx(env_ids)` inside a step, `self._get_observations()` once, keep the `policy` rows of `env_ids` (detached
  clone, int64 ids, step counter), then the previous `_reset_idx`. Use: for every index in `reset_ids`, the stashed row (converted
  once per step for all rows) goes in `terminal_observation` in replace mode; the ids must equal `reset_ids` element by element and
  the counter must be the current step. The four stash fault cases (missing, extra, wrong ids, stale counter) are unit-tested
  (O2-M5).
- Fail-loud: any exception in the capture or in `_process_extras` writes an `N7_FAIL` note line and calls `os._exit(3)`. Every
  refusal (unknown argument, `--n7_shadow` alone, an install guard, a sha pin) writes an `N7_FAIL` line and exits 4 (O3-4, F3-8).
  The worker records the exit code and treats exit 3, exit 4 or an `N7_FAIL` line as STOP for that cell, never as a crash (O2-M3).
- Record (F2-M7, O2-M4): at the first replaced (or would-be replaced) time-out the run writes one note line with the step, the
  rollout r and the env index; meta carries r, the counts (captures, replaced or would-be replaced observations, replaced
  time-outs, staggered versus full-length on S8, rows both terminated and truncated). Nothing goes to TensorBoard.
- S8 data layer (F2-M3): on S8 the capture is the first in-step reader of `root_ang_vel_b` (env.py L305). The decision is made by
  G2(b) and the shadow runs on the S8 stack (the reset rows of channels 9-11 and 54 are reported); if they fail only there, the S8
  arm is refused, not patched around.

## 5. Gates (each must pass for its cell; a failure stops that cell's arm and is reported)
Order (O2-M8): the H3 evaluation process gone from the card; anchor re-scores; G1; G2(b); G2(a); G3; G4; G5; run-time rule; runs.
- Anchor re-scores: the archived seed-1 and seed-4 finals of the cell, re-scored today from copies into new output paths (never the
  paper's payload paths), must reproduce their stored payloads.
- G1 Identity: each trainer copy (and the gate copy) minus its marked blocks equals its original byte for byte; the module's
  sha256 equals the pin.
- G2(b) Harness non-perturbation (deployed module, the cell's env stack), run through the gate copy (`--n7_gate g2b`), stepping
  only through the wrapper's `step_wait` (O3-2): 2,000 scripted steps (half of the envs at a = 0, clocks set by hand after
  `reset()` where needed, identically in all runs) holding at least 100 termination-reset rows, 20 time-out-reset rows and one step
  with both (F3-7). The run without the capture is flag off, the run with it is shadow mode. After an A/A pair of flag-off runs is
  shown bit-equal (if it is not, the gate stops and is reported), the `reset()` observation and every returned observation, reward,
  done, `episode` and `TimeLimit.truncated` are bit-equal between flag off and shadow; the shadow run's captures equal its in-step
  reset rows and are > 0; on S8 the reset rows of channels 9-11 and 54 are reported.
- G2(a) Fixed trainer copy, seed 1, 20 rollouts from scratch: flag off, shadow, and replace. Flag off and shadow: every TensorBoard
  scalar but `time/fps` equals the archived run at all 20 dumps. The shadow run also shows captures > 0 and would-be replaced
  observations > 0; on S8 its first would-be replaced time-out (rollout and count) equals the counted replay's (F3-1). Replace: equal up to and including dump r as the run records it,
  captures > 0, replaced observations > 0; r and the replaced time-outs in rollout r equal the counted replay's (S3: no time-out in
  20 rollouts, so all 20 dumps equal).
- G3 Known answer.
  - S3 (F first round, unchanged): control seed 4 `ppo_1499904_steps.zip`, deterministic actions; run A replace, run B replace with
    an instance patch of `_get_dones` that never returns a time-out; pass 1 clocks after `reset()`, pass 2 staggered clocks set
    identically; A's `terminal_observation` equals B's returned row at that step (pass 1 bit-equal; pass 2 up to 1e-5 per channel
    accepted and reported); the stock row differs by more than 1e-2 in at least one channel; at least 100 envs in pass 1, 60 in pass 2.
  - S8 (F2 replacement): seed 1's `ppo_4999680_steps.zip`; only the first time-out step k of each pass is compared (S8 draws its
    resets and all target changes from one global stream, env.py L221-L231, L456-L499). Passes from a fresh `reset()` with the seed
    set again: P1 all clocks at 1199 - 120; P2 even envs at 1199 - 120, odd at 0; P3 envs 0, 10, ..., 120 at 1199 - 90, the rest at
    0; P4 env 77 alone at 1199 - 60; P5 as P2 with `terminated` forced for envs 1 and 3 at step 120. A and B as for S3, deterministic
    actions; the compared rows differ between envs. For every env timing out at k in
    A, A's `terminal_observation` equals B's returned row at k in all 55 channels, bit for bit (two B runs bit-equal at k first), and
    A's returned row differs by more than 1e-2 in at least one of the 12 kinematic channels; at least 100 compared envs in P1, 50 in
    P2 and P5, 10 in P3, 1 in P4; in P5 envs 1 and 3 carry `TimeLimit.truncated` False.
- G4 Bootstrap (gate copy, `PPO.load` from the trainer's own resume path, a test subclass copying raw rewards inside `step_wait`):
  (a) every `obs_to_tensor` call of the bootstrap receives a stash row; (b) at `_on_rollout_end`, for every time-out,
  |buffer - (float32(raw) + float32(0.99) x V(stash row))| <= 1e-5 x max(1, |raw|, |V|); a time-out is distinguishable when
  |V(stash row) - V(returned row)| > 1e-2, at least 90 % are, and on each the buffer is nearer the stash form by a factor of 100;
  a shadow run shows the reverse: on every distinguishable time-out the buffer is nearer the returned-row form by a factor of 100
  (F3-6). S3: control seed 4 `ppo_1499904_steps.zip`, 12 rollouts, at least 100 time-outs. S8: seed 1
  `ppo_4999680_steps.zip`, 20 rollouts, at least 60 time-outs, 40 of them on steps whose reset set is a strict subset. SB3 2.9.0's
  `on_policy_algorithm.py` L236-L242 (in `ref/`) is the bootstrap cited.
- G5 Warm pilot (the fixed trainer itself, through its own resume path, own launcher): four scratch dirs, each holding a copy of the
  cell's late checkpoint (S3: seed 4 `ppo_1499904_steps.zip`, `--timesteps 1762048`; S8: seed 1 `ppo_4999680_steps.zip`,
  `--timesteps 5261824`), 32 rollouts after the resume: flag off twice, shadow once, replace once. The two flag-off runs and the
  shadow run are bit-equal over all 32 rollouts; the shadow run counts at least 100 would-be replaced time-outs, and its first
  would-be replaced note line (step, rollout, env) equals the replace run's first replaced line (F3-1); the replace run equals them
  up to and including dump r and differs in `train/value_loss` at dump r + 1 or r + 2; replaced time-outs at least 100; install line, no `N7_FAIL`,
  counts in meta. Wall time per rollout recorded (the run-time rule of §3.3). The replace run's final model is scored once with the
  evaluator of record. This is the only production use of a resume.
- G3-G5 use `--seed` equal to the checkpoint's own seed (S8: 1, S3: 4) (O3-7). A flag-off gate run is accepted only with no
  install line and no N7 key in meta.
- Optional, if card 1 has time before the S8 runs: one full 5 M shadow run of S8 seed 4, which must equal the archived run over all
  611 rollouts.

## 6. Per-run validity
- Numbering (O3-1): rollouts are numbered from 0, as in the counter (rollout i ends at step 64(i+1)). Dump i is the TensorBoard
  record at `num_timesteps` 8192(i+1); it is written after rollout i and holds the update of rollout i-1 (SB3 2.9.0 `learn`
  collects, dumps, then trains). r is the rollout of the run's first replaced time-out. "Dump r" in §5 and §6 means this. In the
  resumed gate runs (G4, G5) rollouts, dumps and r are counted from the resume: dump i is the record at the checkpoint's step count
  + 8192(i+1) (F3 confirm).
- V1 (seeds 1-5): every TensorBoard scalar but `time/fps` equals the archived run at every dump up to and including r. On a failure
  a flag-off twin of that seed is run to r: if the twin equals the archive, the fixed run is void (the fix perturbed it); if not, the
  archived seed does not repeat today and the case goes to the PI before anything else runs.
- V2 (seeds 1-5): the first later dump d at which some scalar differs is reported. Let q be the rollout in which the run's count
  of replaced time-outs reaches 20; the run is void only if it still equals the archive at dump q + 1, the first dump that holds
  the update of rollout q. A run whose count never reaches 20 is kept and its count is reported. (On S8 r is usually 0, a staggered
  first episode whose effect can be below float32 resolution; F2-M1.)
- V3 (seeds 1 and 4): r and the replaced time-outs in rollout r equal the counted replay's.
- S8 fixed seeds 6-10: V1 and V2 as above, against the new stock run of the same seed. If that stock run is void or missing, V1
  and V2 are not checked for that seed and this is reported.
- Acceptance of every run: rc 0 recorded by the worker; install line with the module sha256 and `n7_mode: replace`; META with
  `true_terminal_obs: true`, r and the counts; no `N7_FAIL` line; no `resume from` line; `training_done`; `final_model.zip`; 20
  checkpoints; the TB file; the cell's contract hash; the card name; replaced time-outs > 0; S3 runs also `batch_size` 256 and
  `ortho_init` True read from the checkpoint. New S8 stock runs: the same items without the N7 ones; no install line and no N7 key
  in meta; trainer bytes equal to md5 93ce7bf1.
- Scoring: the evaluator of record of the cell (S8: `~/s578_trial/il/eval_v6_isaac_sb3.py`, sha256 0d6a7976…, final and best =
  `--ckpt_dir ckpt --screen_stride 1 --select_by reward`; S3: the kit evaluator md5 65289e31 with the `ilmu_eval_args` settings),
  100 episodes, seed 900, jitter 0.1, on the card of the run. Output paths are new and refused if they exist, and payload names
  carry the arm. Each payload must show the evaluator sha256 (S8 0d6a7976…, S3 8d2cfff8…), the cell's contract hash and, on S8,
  `il_task_arm_sha256` aafa9431…; the S8 evaluator runs from `~/s578_trial/il/` (O3-6).
- A crashed run (no meta, no `N7_FAIL`) is restarted fresh into `<out>_r2` once.
- A run that is void by V1 or V2, or that fails acceptance after its one restart, stops that cell's arm and is reported to the PI.
  No run is dropped or replaced (F3-5, O3-4). S3 is read only with its ten accepted fixed runs. S8 is read ten against ten only if
  all five new stock runs are accepted; if one is not accepted after its one restart, S8 is read by the round-4 rule (ten fixed
  against the five archived, 3,003 splits; the rule can fire only for a ten-run mean of about 15 or less or about 50
  or more, and ten equal runs fire at 11.3 or less or 50.4 or more; the round-4 S8 texts), and the accepted new stock runs are
  listed only (F5-2). A new stock run that fails acceptance after its one restart stops the S8 arm and is reported to the PI like
  any other (a stock failure points at the box, not at the fix); the round-4 reading applies if the arm goes on on his word.

## 7. Reading, fixed now
- S8, primary: final Catch per seed, ten fixed runs against the ten stock runs; the statistic is the difference of means,
  two-sided by absolute value over the 184,756 splits, p < 0.05 and at least 10 points. The constant-arm bounds (the largest m
  and the smallest m for which ten fixed runs all at m fire) are computed once the new stock runs are scored, by the same exact
  test, and reported with the result. Power (Monte Carlo, 1,500 draws, new stock runs drawn from 12, 59, 71, 3, 19; script
  `n7_fix_power_s8.py`, output `data/n7_fix_power_s8_out.txt`): 0.26 / 0.64 / 0.90 / 0.99 for stock values shifted by 20 / 30 / 40 / 50 points; 0.30 / 0.68 /
  0.94 if a run is rescued to 93-97 with probability 0.4 / 0.6 / 0.8; 0.014 for no shift. Against the five archived runs alone the
  exact power was 0.05 / 0.29 / 0.85 / 1.00 and 0.41 / 0.84 (round 4). With power 0.9 or more this cell can show a lift of the mean
  of about 40 points, a rescue of about four in five runs, or a collapse; at a lift of 30 points or a rescue of three in five its
  power is about two in three. These are planning figures: they assume the new stock runs follow the law of the archived five
  (F5-4).
- Reported beside the S8 primary, not deciding: the round-4 reading (ten fixed against the five archived runs) and the means of the
  archived and of the new stock runs (F5-3).
- S3, primary: a run tracks when its final gated Track is 50 or more. The statistic is the difference between the arms in the
  share of runs that track, exact two-sided test over the 3,003 splits (ten against five), p < 0.05 and at least 10 points. With two of five in the archive the rule fires only if all
  ten fixed runs track (p = 0.022); nine of ten gives p = 0.077, none of ten p = 0.095. The mean gated Track of each arm is reported
  beside it and does not decide (F3-3).
- Secondaries (same exact test, do not decide): the best rule (S8 archived stock values 16, 69, 65, 9, 0, plus the new stock runs); S3 `mean_track_err`; for both
  cells the mean of `rollout/ep_rew_mean` over the last 20 rollouts.
- Reported per run: r, the counts, value loss and explained variance.
- The two cells are read separately at 0.05, and the text says two cells were tested. If exactly one is detected at
  0.025 <= p < 0.05, the text gives p and says that a Holm correction over the two cells does not retain it. No pooled statement
  over the two cells. A change of one seed's class is not read.

## 8. Paper consequence, fixed now (F2 §8)
- Limitations, in place of the last clause of N7 A3.7's sentence, one sentence per cell and one scope sentence:
  - S8 detected: "On S8, ten IsaacLab PPO runs trained with the last observation of the ended episode caught the target in [x]\,% of
    episodes, against [y]\,% for ten runs with the wrapper as shipped, the five of Table 3 and five more ($p=[..]$)."
  - S8 not detected: "On S8, ten IsaacLab PPO runs trained with the last observation of the ended episode caught the target in
    [x]\,% of episodes, against [y]\,% for ten runs with the wrapper as shipped, the five of Table 3 and five more; against these
    ten runs, ten runs that all score one value are separated from them only below [a]\,% or above [b]\,%." ([a], [b]: the
    constant-arm bounds of §7.)
  - S3 detected: "On S3 under the control's update recipe, [k] of ten such runs tracked the figure-8, against two of five with the
    wrapper as shipped ($p=[..]$)."
  - S3 not detected: "On S3 under the control's update recipe, [k] of ten such runs tracked the figure-8, against two of five with
    the wrapper as shipped; ten runs separate these only if all ten track."
  - Scope, always: "The corrected wrapper was trained on these two cells only; its effect on S1, S2, S4--S7, on S3 and S8 under the
    other recipe, and on TD3 is not measured." If either cell is detected: "Part of the difference between libraries on that
    scenario may come from how each handles the time limit."
  - Exposure, in the supplement beside the per-seed table: "Two matrix S8 runs and two control S3 runs were replayed with a counter:
    16\,% and 37\,% (S8) and 74\,% and 79\,% (S3) of their training transitions lay in episodes that ended at the time limit."
- The five new stock runs are listed in the supplement beside the per-seed table, marked as trained for this test.
- S8 detected only: Section 4.2 gives both arms beside the matrix S8 cell; Table 3 keeps the matrix value with a note; every
  main-text sentence that reads the IsaacLab PPO S8 cell is listed by a search at edit time and gets the same pointer.
- Not to be written: "the one cell", "did not change", "the wrapper does not matter", "the failing seeds spent", "in one of two
  cells", or that the wrapper explains or does not explain the seeds that fail. The deviation-table row (N7 A3.7) stands.

## 9. Not changed after seeing data
The cells, arms, seeds, cards, recipes, module, gates, metric and rule. The only data seen before this file are the archived runs'
scores and logs and the counted replays of §1. Round 5 was added before any run of this test; no new data had been seen.

## 10. Record of the gates (added during the gates; no rule above is changed)
- 2026-11-12 15:05 anchor and G1 PASS on both cells (deploy 65252c36; trees S8 2133e608…, S3 a28e490a…). The four anchor re-scores equal
  their stored payloads on every compared key (S8 s1 12, s4 3; S3 s1 0, s4 100).
- 2026-11-12 ~15:14 **S8 G2(b) FAIL**: flag off and shadow differ in `obs` and in the terminal-observation rows, on channels 9-11 and 54
  only, in exactly the 7,849 reset rows of the run; every other array is equal. The returned post-reset row carries the pre-reset
  angular velocity in shadow mode, the data-layer risk of §4 (F2-M3). By §4 the S8 arm of this test is refused and not patched around.
  The new stock runs of seeds 6-10 are not trained under this test.
- 2026-11-12 ~15:16 S3 G2(b) PASS. **S3 G2(a): the judge applied a rule this text does not contain.** It required the r of the
  counted replay (151) in a 20-rollout run, and read "S3: no time-out in 20 rollouts, so all 20 dumps equal" as a demand for a
  time-out. The registered S3 rule of §5 is: all 20 dumps equal for off, shadow and replace; no time-out in 20 rollouts; captures and
  (would-be) replaced observations > 0. The judge is corrected to that rule, with a test that fails on the old judge, and the saved
  dumps are judged again. This is an implementation deviation, recorded here; the rule is the one written above.

## 11. Round 6: redesign of both cells after the gates (the PI's choice, 2026-11-12 ~15:45; no training run of this test exists)
Written after §10's gate results and the resume diagnosis below. It is a new registered design for both cells, not a patch inside the
round-5 one: §4's "refused, not patched around" ended the round-5 S8 arm, and the PI chose to register a redesigned arm. Every rule of
§3-§9 holds unless this section replaces it. The only data seen are the gate dumps of §10 and the diagnosis of §11.1; no fixed-wrapper
training run exists and no fixed-wrapper policy has been scored.

### 11.1 What the gates and the diagnosis showed (measured)
- S8 G2(b): the capture's extra `_get_observations()` is the first in-step read of `root_ang_vel_b`. In IsaacLab 6.1.14 (isaaclab_physx
  `articulation_data.py` L1093-1111) that property is a lazy `TimestampedBufferWarp`. It is recomputed only when its `.timestamp` is
  older than the sim time, and the reset's `write_root_velocity_to_sim` / `write_root_pose_to_sim` (`articulation.py` L680-733,
  L445-503) do not invalidate it. The post-reset observation then carries the pre-reset angular velocity (channels 9-11, 54), in all
  7,849 reset rows. The same source shows that stock S8 returns the pre-reset body-frame linear velocity (channels 3-5, and its norm
  in channel 51) on reset rows, because the task reward reads `root_lin_vel_b` before the reset. §10's result agrees: those channels
  were equal between flag off and shadow on all reset rows. G2(b) now reports, for the shadow run, the reset rows whose returned
  channels 3-5 equal the stash row's. This is a property of the stock stack in both arms and changes no text of §8. Whether and how
  the paper reports it is decided apart from this test, after it is measured per scenario (F6-5).
- S3 G4: from `ppo_1499904_steps.zip` of seed 4, the STOCK kit trainer's resume (md5 b2b57be0, no N7 code) gives episodes of about
  25 steps from the fifth dump on, against 599 in the archived run at the same steps. Its fourth update has KL 30.6 and clip fraction
  0.75 (archived at most 0.04 and 0.37), and the TB of the resumed run is identical with or without N7 code. The checkpoint itself
  scores mean episode length 599 (deterministic). A resumed training run is therefore not a valid stand-in for the original run.
  G4 and G5 as registered cannot test the fix. No IsaacLab run of the paper was resumed: no `resume from` line in any sentinel or
  log of the paper's trees.

### 11.2 The module (both cells)
- The capture snapshots `.timestamp` of every attribute of the `.data` of every articulation and rigid object in `env.scene` that
  carries a `timestamp` and a `data` field (by duck typing; the class names found are recorded in meta), immediately before its
  `_get_observations()` call. It restores each one, by object identity, in a `finally`, before the previous `_reset_idx` runs. The
  value restored is the snapshot value, never -1. A buffer first stamped by the capture is then recomputed by the post-reset read,
  as in stock; a buffer already stamped earlier in the step is restored to the same value. The captured rows are a clone (as before).
- After the restore the set of such buffers is listed again. A buffer that is new or rebound is an `N7_FAIL` (exit 3).
- Meta records, per run, how many timestamps the capture's read changed and the buffer names. On S8, G2(b) requires this count to be
  above 0 and to name `root_com_ang_vel_b`; on S3 it is reported. The install refuses (exit 4) if S8 finds no such buffer, if
  `env.scene.sensors` is not empty, or if the scene holds an asset kind other than articulations and rigid objects (F6-4).
- The module changes, so on both cells the trees are rebuilt. The anchor, G1, G2(b), G2(a) and G3 are run again in the new trees.
  The §10 markers do not count.

### 11.3 Gates replacing G4 and G5 (both cells; no resume anywhere in this test)
- reviewer A's round-6 review (F6-1..6) is adopted below.
- **G4' (bootstrap, from scratch).** The gate copy trains the archived seed from scratch with the G4 harness active from the first
  rollout, through the cell's first full time-out wave:
  - S3: seed 4, `--timesteps` 1,310,720 (160 rollouts; counted first full time-out at rollout 121; 485 time-outs in the window,
    100 by rollout 130, from `il_S3_ppo_s4.counts.jsonl`).
  - S8: seed 1, `--timesteps` 2,129,920 (260 rollouts; counted first full time-out at rollout 160; 60 full-length time-outs by
    rollout 222 and 100 by 236; read from the counted replay `il_S8_ppo_s1.counts.jsonl`, 28 in the first 200 rollouts).
  It runs twice, in replace mode and in shadow mode, with the bootstrap criteria (a) and (b) of §5 G4 and their tolerances unchanged.
  Required counts: S3 at least 100 time-outs; S8 at least 60, of which 40 lie on steps whose reset set is a strict subset. Shadow
  shows the reverse, as in §5. On S8 the counts and the 90 % share are taken over full-length time-outs; staggered ones are held to
  the tolerance of (b) and reported. The S8 counts above are those of the shadow run, which is on the archived trajectory. The S8
  replace run leaves that trajectory after rollout r, so its count is not known in advance. If it holds fewer than 60 full-length
  time-outs at rollout 260, that is a window miss, not a gate failure: it is repeated once in a new directory with `--timesteps`
  4,096,000 (500 rollouts). A second miss goes to the PI. The same rule holds for the S3 replace run (100). On S8 every time-out step
  resets a strict subset, so the 40 follows from the 60; it is kept and decides nothing. Reported beside it, not deciding: the
  time-outs on steps with two or more reset rows. The mapping of rows to envs is decided by G3 P2-P5 (F6-1).
- **G5' (non-perturbation and divergence, the same two runs).**
  - Shadow equals the archived run at every TensorBoard dump of its window (every scalar but `time/fps`).
  - Replace equals the archived run up to and including dump r. r is the run's first replaced time-out, 0-based as in §6, and
    equals the counted replay's r for that seed. S3: it differs at dump r + 1 or r + 2. S8, where r is a staggered time-out: it
    differs no later than dump q + 1, with q the rollout in which its replaced time-outs reach 20 (the rule of V2); the first
    differing dump is reported.
  - The shadow run's first would-be replaced note line (step, rollout, env) equals the replace run's first replaced line (F6-2).
  - Both runs: no `N7_FAIL`, install line with `n7_mode`, counts in meta.
- Harness from scratch. The gate block installs its taps and joins its callback to `ckpt_cb`, then returns; the trainer's own
  `model.learn`, save and meta write run. The gate result is written at the end of training. No late-checkpoint check.
- Production pilot (per cell, after G4'/G5'). The fixed trainer copy, launched by the worker with the full acceptance check,
  replace mode, same seed and `--timesteps` as G4'. It equals the gate-copy replace run at every dump (every scalar but
  `time/fps`). Its final model is scored once with the evaluator of record into a scratch path; the payload checks of §6 apply,
  and the value is recorded and not read as a result. The run-time ratio is this run's wall against the archived run's wall over
  the same rollouts.
- If the gate-copy shadow run differs from the archive, a production-copy shadow run over the same window decides: equal means the
  harness perturbs and G4' is void; different means the module perturbs and the cell stops (F6-3).
- The optional full 5 M S8 shadow run of §5 stays optional.
- Unchanged: anchor, G1, G2(b) (now required to pass on S8 with channels 9-11 and 54 bit-equal), G2(a), G3 (inference from the late
  checkpoint with `model.predict`; no training resume), the stock launch check, V1-V3, acceptance, scoring, §7 and §8.
- If S8 G2(b) fails again in any array, the S8 arm is refused for good and §8's S8 texts are replaced by: "On S8 the corrected
  wrapper could not be trained without changing the next episode's first observation through IsaacLab's lazy data buffers, so S8
  was not tested." The scope sentence then reads "The corrected wrapper was trained on S3 under the control's update recipe only;
  its effect on S1, S2, S4--S8, on S3 under the matrix recipe, and on TD3 is not measured." The text says one cell was tested, and
  the Holm sentence of §7 does not apply. Stock seeds 6-10 are not trained (F6-6).

### 11.4 Order and cards
After the code audit of the changed module and harness and the maintainer's GO: S3 on card 0: anchor, G1, G2(b), G2(a), G3, G4'/G5',
the production pilot, then runs. S8 on card 1 after the C1 ProjectAirSim runs leave it:
anchor, G1, G2(b), G2(a), G3, G4'/G5', the production pilot, the stock launch check, then runs.

### 11.5 What counts as an S8 G2(b) failure (maintainer, 2026-11-12 ~18:20, before any round-6 S8 gate ran; audit r6 MAJOR-1)
The S8 refusal of §11.3 ("if S8 G2(b) fails again in any array") binds only to a mismatch between flag off and shadow in a compared
array (the returned observations, rewards, dones, `episode`, `TimeLimit.truncated`, the reset observation). The following are code
faults, to be fixed and re-audited, and do not refuse S8:
- a G2(b) job that stops before its dumps are written (exit 3 or 4 from the relist, an install refusal, a crash);
- a FAIL only on the line that requires the changed-timestamp count to be above 0 and to name `root_com_ang_vel_b`, with every
  compared array equal.
Before S8 G2(b) runs, the il6-venv sources of `articulation_data.py` and `interactive_scene.py` are read on host_A (no run) to confirm
the module's assumptions: `ArticulationData` has an instance `__dict__`; the buffer behind `root_ang_vel_b` is named
`_root_com_ang_vel_b`; no attribute carrying `timestamp` and `data` is created fresh on a read; and S8's `scene.sensors` and
`scene.extras` are empty.

### 11.6 S8 G4': the value-based share does not decide (maintainer, 2026-11-12 19:13, after the first S8 G4' replace run and BEFORE its registered 500-rollout repeat ended)
Seen: the first S8 replace run (260 rollouts) gave 42 time-outs (39 full-length), and every one passed the bootstrap checks: the
spy saw 42 calls with 0 mismatches against the stash row; the buffer was within tolerance on 42 of 42, with own-form difference 0.0.
But none was "distinguishable": |V(stash) - V(returned)| <= 1e-2 on all 42. The S8 critic at this stage does not separate the two
rows by value, so the 90 % share of §5 G4 (b) cannot be met by a correct bootstrap. The share was a guard that gives the buffer check
teeth when the spy is not trusted. The spy decides the row by identity, and on S8 the rows differ on every reset row: G2(b) found the
stash rows' channels 9-11 between -10 and 10 and channel 54 between 5.8e-10 and 1, and the returned rows 0 in all four. That the two
rows differ is not counted inside the G4' runs (aggregates only). It rests on G2(b) and G3 P1-P5 of the same tree, which must have
passed, and on G5'. If the gate module is rebuilt for another reason, it also counts the time-outs whose stash row differs from the
returned row (reviewer A, addendum).
Rule for S8 G4', replacing the share criterion and "shadow shows the reverse" there:
- replace: the spy's calls equal the time-outs and its mismatches against the stash row are 0; the buffer is within tolerance on every
  time-out; the own-form difference is within the tolerance;
- shadow: the spy's calls equal the time-outs and its mismatches against the returned row are 0; the buffer is within tolerance of
  the returned-row form on every time-out;
- the count minimum (60 full-length time-outs, binding the shadow run) and the window-miss rule stand;
- the share of value-distinguishable time-outs is reported for both runs and decides nothing.
S3 keeps the registered rule; it passed it (488 of 488 distinguishable). The rule is applied by a re-judge of the saved result files,
deploy side; the gate module and the trees do not change. If the running launcher stops S8 on the old share rule, that stop is
mechanical and the saved results are judged again by this rule.
- 2026-11-12 ~19:30 the PI's word on the run-time rule (§3.3): S3 estimate 4.95 GPU-hours (training 10 x 0.325 h x 1.231, scoring
  0.95 h) against 4 h; the PI: start the ten S3 runs.

### 11.7 Record: S3 result (2026-11-12 22:50, registered reader `n7_fix_read.py` sha256 187f16b8…, output sha256 986432f4…)
- Ten fixed runs, all accepted, none restarted or void; V1 ok on seeds 1-5, V3 ok on seeds 1 and 4; every first replaced time-out
  equals the counted replay where one exists. Final gated Track s1-s10: 100, 0, 100, 100, 100, 100, 100, 97, 95, 0.
- Primary (share of runs with final gated Track >= 50): 8 of 10 against 2 of 5 (archived 0, 0, 0, 100, 100); difference 40 points,
  exact two-sided p = 0.2507 (753 of 3,003 splits); not detected. Mean gated Track 79.2 against 40.0, reported beside.
- Secondaries, deciding nothing: final `mean_track_err` 0.337 against 0.637 m (p = 0.102); mean `rollout/ep_rew_mean` over the last
  20 rollouts 6698 against 6217 (p = 0.493).
- §8's S3 "not detected" sentence applies with k = 8.

### 11.8 Record: S8 result (2026-11-12 23:31, registered reader sha256 187f16b8…, output sha256 8565ea19…)
- Ten fixed runs and five new stock runs, all accepted, none restarted or void; V1 ok on seeds 1-5 (V1 against the new stock run of the
  same seed on 6-10), V3 ok on seeds 1 and 4. All five new stock runs accepted, so the primary is ten against ten.
- Final Catch: fixed s1-s10 0, 0, 0, 64, 3, 2, 0, 45, 79, 19 (mean 21.2); stock archived s1-s5 12, 59, 71, 3, 19 and new s6-s10 1, 55,
  88, 1, 25 (ten, mean 33.4).
- Primary (difference of means, exact over 184,756 splits): -12.2 points, p = 0.389; not detected. Constant-arm bounds 10.7 and 55.2.
- Round-4 reading beside it (ten fixed against the five archived, 3,003 splits): -11.6 points, p = 0.496; not detected; bounds 11.3
  and 50.4.
- Secondaries, deciding nothing: best rule 17.9 against 33.7 (p = 0.260); mean `rollout/ep_rew_mean` over the last 20 rollouts -299.9
  against -49.7 (p = 0.372).
- Neither cell is detected, so the Holm sentence of §7 does not apply. §8's S8 "not detected" sentence applies with [x] = 21.2,
  [y] = 33.4, [a] = 11 and [b] = 55.
