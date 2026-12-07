# N7 pre-registration: IsaacLab PPO with the true terminal observation

Written by the maintainer 2026-11-12 from the read-only findings (commit a0351641 and the S2/S3 addendum). GPU0 lent 2026-11-12 07:55 for this retrain, used from about 08:15.

Status at commit: the question (§1), what is held fixed (§2), the stock arm (§5) and the reading (§6, §7) are fixed now, before any
run. The stock arm is the matrix trainer itself, unchanged, so it starts now. The fix (§3) and its gates (§4) are under two design
audits and may be amended, dated, before any fixed-arm run; no fixed-arm run starts before the code is audited twice, the gates
pass and the maintainer gives GO.

## 1. Question
The IsaacLab SB3 wrapper as shipped (`isaaclab_rl` 0.5.5, `sb3.py`) passes the observation of the NEXT episode as
`terminal_observation` (L257, L407-411; slow variant L441-450), because `DirectRLEnv.step` resets finished envs (L472-474) before it
computes observations (L486). SB3 2.9.0 PPO bootstraps every time-out (`TimeLimit.truncated`) from
`V(terminal_observation)` (`on_policy_algorithm.py` L239-242), so at every time-out the matrix IsaacLab PPO column bootstrapped from
the value of a spawn state instead of the last state of the finished episode. Terminations (crashes) are not bootstrapped and are
unaffected.

Question: does giving SB3 the true terminal observation change the IsaacLab PPO headline on S1, S2 and S3, the scenarios where
surviving episodes end at the time limit?

Hypothesis (two-sided): the fixed and the stock wrapper differ in the PPO headline on at least one of S1, S2, S3.

## 2. What is held fixed
The matrix IsaacLab PPO recipe of record, exactly: `~/uav_v6/train_v6_isaac_sb3.py` (md5 0be89c03) launch line of the runs_il6
column, venv `~/source/il6-venv` (IsaacSim 6.0.1, IsaacLab 6.1.14, SB3 2.9.0), `UAV_ROOT=~/uav_v6`, num_envs 128, n_steps 64,
5 M transitions, batch size and epochs as recorded, `env_overrides` as recorded (moment_scale 0.001, ...), reward_mode per cell as
recorded, spawn jitter 0.1, seeds 1-5. The runner derives the per-cell launch argv from the runs_il6 `meta.json` of each cell and
the launch script, and the DRY prints the diff against it: the ONLY difference allowed is the new flag (section 3) and the output
directory.

## 3. The fix (one flag, default off)
A new trainer copy in a new deploy tree (never over `~/uav_v6`), with `--true_terminal_obs` (default off).

Off: no code path, attribute, call or payload key differs from the matrix trainer; a test diffs the two files and allows only the
flag's own lines, each guarded by `if args.true_terminal_obs:`.

On:
1. Capture. After `install_spawn_jitter` (so it is the OUTERMOST instance patch), `raw_env._reset_idx` is wrapped:
   `stash = self._get_observations()` for ALL envs, keep `stash["policy"][env_ids]` (detached clone) with the ids and the env's
   step counter, then call the previous `_reset_idx(env_ids)`. Nothing else changes; the capture writes only its own attribute.
   Calls of `_reset_idx` from `env.reset()` (full reset) are stashed too and discarded, never used.
2. Use. A subclass of `Sb3VecEnvWrapper` overrides only `_process_extras` (fast variant; the slow variant is refused):
   for each `idx` in `reset_ids` it sets `terminal_observation` to the stashed row for `idx`, converted by the wrapper's OWN
   `_process_obs` (same dtype, shape, device move and any clipping as the returned obs). Every other info key and value is the
   stock wrapper's. The stash must hold exactly the ids of `reset_ids` from the same step (step counter equal); anything else
   raises (fail loud, never fall back to the stock behaviour).
3. Scope guards: refused unless scenario in {S1, S2, S3}, algo ppo, `cfg.observation_noise_model` is None, and the env's
   `_get_observations` is the one whose purity was read (S1 L193-240, inherited by S2; S3 L186-217; sha of each env file pinned).
4. Record: meta.json gains `true_terminal_obs: true` and, at the end, the count of terminal observations replaced and of those
   that were time-outs (only when the flag is on).

Why the capture is the true terminal observation: `_get_dones` (L467) and `_get_rewards` (L469) have run, physics has stepped,
and nothing has been reset; `_get_observations` for S1, S2 and S3 is a pure read (READONLY_FINDINGS 5 and addendum), so the
captured row equals the observation that the same env would have returned at the end of this step had it not been reset.

## 4. Pre-run gates (all must pass; a failure stops N7 and is reported)
- G1 OFF identity: the file diff test above, plus an import-level test that the off path creates no new attribute on the env or
  the wrapper.
- G2 Known-answer test on the real env (host_A, il6-venv, no training). Two envs from the same seed and the same scripted action
  sequence, one with `max_episode_length` L and one with L + 10. With the flag on, the `terminal_observation` delivered at the
  first time-out of run A must equal run B's observation at the same step. Run on the CPU physics device if IsaacLab supports it
  for these envs (expect exact equality); otherwise on card 0 with a tolerance stated before running (positions within 1e-4 m,
  all other entries within 1e-5) and with the stock wrapper's terminal observation shown to FAIL the same check (it must differ
  from run B by the spawn displacement). For S1, S2 and S3, at least 8 envs, at least 3 time-outs each.
- G3 SB3 consumption: a 1-update PPO smoke with a hook on `obs_to_tensor` inside `collect_rollouts` shows that the bootstrap of
  every time-out uses the stashed observation (flag on) and the post-reset one (flag off).
- G4 Pilot: S1 seed 1, both arms, 0.5 M transitions on card 0: the replaced count is > 0, every replaced time-out observation
  differs from the returned post-reset observation, and nothing raised. Pilot runs are discarded, not reported.

## 5. Runs
- N7 arms: S1, S2, S3 × {stock, fixed} × seeds 1-5 = 30 runs, all on card 0 (RTX 5070 Ti), at most two at a time.
  - Stock arm: the matrix trainer `~/uav_v6/train_v6_isaac_sb3.py` (md5 0be89c03) itself, unchanged, with the matrix launch argv
    of each cell; it starts first (the PI's word above), so the arms are not interleaved in time. GPU training is not repeatable run
    to run anyway, and both arms run on the same card, venv and plant; the time order is stated beside the result.
  - Fixed arm: the new trainer with `--true_terminal_obs`, after the gates of §4; its flag-off path must be identical to the matrix
    trainer (G1).
- S6 comparator: the matrix IsaacLab PPO S6 recipe of record × seeds 1-5 on card 1 (RTX 5060 Ti), the card of the update-recipe
  control's S6 runs, so that the control's S6 difference can be read on one card.
- Scoring: each run on the card it trained on, with the evaluator of record of its cell (S1-S3: the il6 evaluator, single
  checkpoint path, 100 episodes, seed 900, jitter 0.1; S6: as the control's S6 runs were scored), final model and the best
  checkpoint by the matrix's screen. A crash of a run is re-run with the same seed and reported.

## 6. Reading, fixed now
- Primary (decides): per scenario S1, S2, S3, final checkpoint, the detection rule of the paper between the fixed and the stock
  arm (exact two-sided permutation over the 252 splits, p < 0.05, and at least 10 points).
  - Detected on at least one scenario: "the shipped wrapper's terminal observation changed the IsaacLab PPO headline".
  - Detected on none: "not detected at five seeds per arm"; on 0-or-100 cells the rule needs four of five seeds to differ, and
    this is stated beside the result.
- Reported, does not decide: the best checkpoint; the stock arm against the matrix column (run-to-run spread on GPU); training
  traces (mean episode length, value loss, explained variance); the share of episodes ending at the time limit.
- S6: the control against the card-1 matrix recipe by the same rule; replaces the Limitations sentence that the S6 difference is
  not attributed to the recipe.
- Paper consequence, stated in advance: the matrix column stays (it is the stack with its shipped wrapper). If detected, Section 4.2
  and Limitations report both arms and say the shipped wrapper changed the result; if not, one Limitations sentence says that
  fixing it did not change S1-S3 detectably.

## 7. Not changed after seeing data
The flag, the gates, the arms, the seeds, the card assignment, the evaluator and the rule above. No seed is dropped.

## 8. Out of scope
TD3 on IsaacLab (its replay buffer stores the same post-reset observation as `next_obs` on time-outs; 6 h per run), and PPO on
S4-S8 (completion ends those episodes as terminations under the task reward, so time-outs are fewer; purity of their
`_get_observations` is not read). Both are named in Limitations.

## Amendment 1 (2026-11-12, before any N7 run; from the design audit)

A1.1 §2 named the wrong run tree. `runs_il6` is the superseded v5 IsaacLab column. The paper's IsaacLab PPO S1-S3 cells are the v6
128×64 column `~/v6_il_ppo128/il_S{1,2,3}_ppo_s{1..5}` (arm `il_ppo_128x64`, resultsV3/V4), launched by
`v6_il_lane.sh`:
`~/source/il6-venv/bin/python ~/uav_v6/train_v6_isaac_sb3.py --task T --algo ppo --seed s --num_envs 128 --n_steps 64 --timesteps 5000000 --reward_mode RM --spawn_jitter 0.1 --out D`
with RM dnorm on S1 and S2 and absclip on S3, and no env override, no `--ortho_init`, no `--batch_size`. §2 is replaced by this.
Every N7 run's meta must carry the cell's contract hash (S1 c333949222059afd, S2 c674aab2183f16ca, S3 d49ef82cf8762ecf), the
trainer md5 and the card ("RTX 5070 Ti"), or it is refused. `CUDA_DEVICE_ORDER=PCI_BUS_ID`; the PID's card is checked in
`nvidia-smi` within 2 minutes of launch. The DRY compares each argv field by field with the matrix run's meta.json.

A1.2 Evaluator. The evaluator of record of these cells is `~/uav_v6/eval_v6_isaac_sb3.py` (final via `--ckpt`, best via
`--ckpt_dir --select_by reward`, as `v6_il_ppo128_eval.sh`), pinned by sha256. Not the il6 evaluator (v5 plant, no gated Track).
Before any N7 run is scored, an anchor re-score of `~/v6_il_ppo128/il_S1_ppo_s1/final_model.zip` and of S3 s1 on card 0 with the
pinned file must reproduce the matrix payloads; otherwise scoring stops.

A1.3 Stock arm. The matrix trainer itself (`~/uav_v6/train_v6_isaac_sb3.py`, md5 pinned at launch) with the A1.1 argv, all 15 runs
on card 0, out roots new and empty under `~/n7/stock/` (a non-empty `--out` is refused: the trainer would resume). Replay check:
the matrix S1 and S3 runs trained on card 0. If IsaacLab training replays bit for bit on this host, as the il_mu arm found, the stock
S1 s1 and S3 s1 runs repeat the matrix runs exactly (TensorBoard scalars and evaluations). This is compared and reported, and it
is the OFF-identity anchor of the comparison. S2's matrix runs trained on card 1, so S2 is not expected to replay. The sentence in
§5 that GPU training is not repeatable is withdrawn.

A1.4 Seal. Stock runs are trained now. Until the fixed arm has its GO, they are neither scored nor their traces read beyond health
checks (process alive, meta written, checkpoints present, card); the replay check of A1.3 is computed by the runner and reported
only as "equal / not equal".

A1.5 Crash rule (replaces §5's "re-run with the same seed"). A run that crashes is restarted fresh, never resumed, into
`<out>_r2`; the restart counts, and the crashed attempt is reported. A second crash leaves the seed missing and reported.

A1.6 Reading (§6). The decision across S1, S2, S3 uses Holm over the three scenarios at family-wise 0.05 (each scenario's exact
permutation p, plus the 10-point margin); the uncorrected p values are reported beside it. With five seeds per arm the smallest p is
0.008, under Holm's first threshold of 0.0167, so a scenario is detected only when the arms separate completely or nearly so.

A1.7 If the fixed arm never passes its gates, no N7 claim is made; the stock runs are reported only as a repeat of the matrix cells
(A1.3) and the Limitations sentence on the wrapper stays as it is.

A1.8 S6 comparator (§5). The matrix S6 cell is the course arm `course_f800_il_ppo_128x64`: trainer
`~/course_arm/il_f800/train_v6_isaac_sb3.py` (md5 b2b57be0) with `il_course_arm.py` (0f0e6019), `--reward_mode course
--course_K_P 80 --course_F 800 --num_envs 128 --n_steps 64`, 5 M, contract hash 010e2dd21b6d1cc7, scored by
`eval_v6_isaac_sb3.py` (65289e31). The comparator repeats that recipe × seeds 1-5 on card 1 (ours under the 10-09 split; the
control's S6 card), as the il_mu S4 same-card baseline did. The runner confirms each md5 and path before the DRY.

§3 and §4 (the fix and its gates) wait for the second design review and are amended before any fixed-arm code is written.

## Amendment 2 (2026-11-12, before any N7 run; maintainer, after both design reviews and the TensorBoard exposure read)

Inputs: the TB timeout-share analysis (6d4580e5;
`rollout/ep_len_mean` of the 15 matrix runs, horizon 600, a time-out episode counts 599 steps).

A2.1 Exposure, measured before any run. On the S1 and S2 seeds that crash early (S1 s2, s4, s5; S2 s2, s5) `ep_len_mean` is 7-9 from
the first rollout on (maximum 13.8-15.0), so at most about 1 % of their training episodes ended at the time limit. On S3 it never
reaches 590 (maxima 44-62), so at most 7-10 % did. On the seeds that fly (S1 s1, s3; S2 s1, s3, s4) every episode ends at the time
limit from 1.42-1.99 M transitions on, and their headline is at the ceiling (97-100). The defect acts only at time-outs; the crash
basin forms before any time-out. Both reviews predict no change of the binary headline from the fix, and on 0-or-100 cells five
seeds give the comparison a power of about 0.19.

A2.2 The fixed arm is therefore not run. The N7 reading for the paper is the measured exposure of A2.1: the shipped wrapper
bootstraps every time-out from the next episode's first observation; on the runs that fail on S1-S3 that path was taken in at
most about 1 % (S1, S2) or 10 % (S3) of training episodes, so it cannot account for those failures; on the runs that fly, it acted
on every episode after they had learned to reach the waypoint. §3, §4 and the fixed arm of §5 lapse; §6's primary rule is not
applied; A1.6-A1.7 lapse with them. No fixed-arm code is written.

A2.3 The stock arm is reduced to the replay check (A1.3): S1 s1 and S3 s1 on card 0 (RTX 5070 Ti), the card their matrix runs trained
on, and S2 s1 on card 1 (RTX 5060 Ti), its matrix card; one run per card at a time, as the matrix lanes ran. Reading: each run is
"replays" when every checkpoint digest and every TensorBoard scalar equals its matrix run's (`n7_stock.py replay`), else "does not
replay". If all three replay, IsaacLab PPO training on this host repeats bit for bit on the same card, and the other 12 stock runs
would be copies of the matrix runs, so they are not run. If any does not replay, the maintainer decides on the remaining seeds before
anything else is launched. The SEAL of A1.4 is lifted for these three runs, which are not compared with any fixed arm.

A2.4 The S6 comparator (A1.8) stands as a separate arm on card 1: the course-arm recipe with the matrix update recipe, seeds 1-5,
against the update-recipe control's S6 runs `~/il_mu_r71/runs/il_S6_ppo_s{1..5}_mu` (card 1, contract hash 010e2dd2). The matrix S6
runs themselves trained on the 3090 host (`/<home-B>/course_arm/arm/il_S6_ppo_s{1..5}`), so they are not the comparator. Reading: the
paper's detection rule between the control and this card-1 matrix-recipe baseline at the final checkpoint, as the il_mu S4 same-card
baseline was read.

## Amendment 3 (2026-11-12, before any N7 run; maintainer, from the external review, requested by the PI)

Status: Amendment 2 supersedes the top status paragraph ("the stock arm ... starts now"); Amendment 3 supersedes the parts of
Amendment 2 named below. The only data seen before Amendments 2 and 3 are the TensorBoard files of the 15 matrix S1-S3 runs and
their evaluation payloads; no N7 run existed. §7 is superseded by this record.

A3.1 (replaces A2.1) Exposure, measured before any run. `rollout/ep_len_mean` is the mean length of the last 100 finished episodes,
logged once per 8,192-transition rollout, 611 values per run. An episode that runs to the time limit counts 599 steps, so in a
logged window with mean m at most (m - 1)/598 of the episodes can have ended there. On the S1 and S2 seeds that crash early (S1 s2,
s4, s5; S2 s2, s5) every value is at most 15.0 and the median is 7 to 9, so the bound is 2.3 % at the first rollouts and 1.0 to 1.3 %
at the settled level. On S3 the values rise from about 14 to 44-62, so the bound rises to 7-10 % at the end; a share of zero is
equally consistent. On the seeds that fly (S1 s1, s3; S2 s1, s3, s4) every logged episode ends at the time limit from 1.42 to
1.99 M transitions on, and these runs score 100 at the final checkpoint. Limits: the read samples the last 100 episodes of each
rollout (about one episode in ten on the early-crashing seeds); it is a share of episodes, not of transitions; and it does not see
the first episode of each environment on S1 and S2, where IsaacLab staggers the episode clocks at the initial reset, so about three
environments per run are expected to time out within their first steps, in the first rollout, bootstrapped from the untrained critic.

A3.2 (replaces the reading of A2.2) The N7 reading for the paper is the measured exposure, not an effect of the fix. The shipped
wrapper bootstraps every time-out from the first observation of the next episode. On the S1-S3 runs that fail, the logged episode
lengths allow at most about 2 % (S1, S2) or 10 % (S3) of training episodes to have ended at the time limit, apart from about three
staggered first episodes per S1 or S2 run, so this bootstrap was nearly absent from their training. On the runs that fly, it acted
on every episode from 1.4-2.0 M transitions on. The hypothesis of §1 is not tested: no fixed-wrapper run exists, and no statement
is made about what a fixed wrapper would score on any cell. A1.7 lapses; this exposure reading is not a claim about the fix. §6's
"paper consequence" is replaced by the texts of A3.7. Not to be written anywhere: "cannot account for", "the crash basin forms
before any time-out", "after they had learned to reach the waypoint", or what a corrected wrapper would score. If A3.4 runs and its
runs replay, the bounds are replaced by the counts.

A3.3 (replaces A2.3) Replay check. Tool: `n7_stock.py replay` compares every TensorBoard scalar except `time/fps` (wall clock), by
float bit pattern (so a NaN equals the same NaN), and the member digests of `policy.pth`, `policy.optimizer.pth`,
`pytorch_variables.pth` of the 20 checkpoints and the final model; on a digest mismatch it loads both state dicts and compares
tensors before reporting; for each differing tag it prints the first differing step. Before launch the runner records, and compares
with the matrix run where the matrix run recorded it: `lib_versions`, the driver version, the git HEAD and dirty state of
`~/source/IsaacLab3`, the sha256 of `sb3.py` and `direct_rl_env.py` against `ref/SHA256SUMS`, the compute contexts on the card, and
that the matrix run's sentinel has no `resume from` line. Reading, fixed now: (i) all runs replay: IsaacLab PPO training of these
runs repeats bit for bit on the card of the archived run. (ii) a run differs from the first logged step: the environment or the
launch differs from the matrix run's; the recorded items are compared and no statement about repeatability is made. (iii) a run
agrees for k > 1 rollouts and then differs: the same seed is run a second time on the same card; if the two new runs equal each
other, training repeats today and the archived run is not reproducible in today's environment; if they differ, training does not
repeat on this card. In (ii) and (iii) the counts of A3.4 are void and the paper uses the bounds. No further stock seed is run in
any branch; the other stock seeds are not run because nothing needs them once the fixed arm is dropped. Replay runs are not
scored (a run that replays has the matrix run's weights). A1.2 (evaluator anchor) lapses, since nothing is scored. A1.5 (crash
rule) stands for these runs. A1.1's card text reads "the card of the matrix run". A1.3's "all 15 runs on card 0" is superseded.

A3.4 (new) Exposure count by instrumented replay. The replay runs of A3.3 are run through a launcher that leaves the trainer file
untouched (md5 0be89c03) and, before running it, wraps `Sb3VecEnvWrapper._process_extras` to count per rollout: episodes,
terminations, time-outs (`truncated and not terminated`) and the wrapper length of each time-out, written to a side file, never to
TensorBoard. Validity, fixed now: an instrumented run's counts are used only if the run replays its matrix run by A3.3; bit-for-bit
equality is then the proof that the counter changed nothing. Runs (one per card at a time, cores 5 and 7):
S1 s1 (flies), S1 s2 (crashes early), S3 s1 on card 0, the card of their matrix runs; S2 s2 (crashes early) on card 1, its matrix
card. These four replace the three runs of A2.3. What they settle: S3, if its count is 0, a fixed wrapper has no code path that
differs from the shipped one on that run; S1 s2 and S2 s2, "k time-outs in N episodes" in place of the bound; S1 s1, the step of
the first non-staggered time-out.

A3.5 (new) Scope beyond S1-S3, zero GPU, before any paper sentence. The same TensorBoard read is run on every IsaacLab PPO run of
the paper that has TensorBoard files: the matrix cells S4-S8 (S5, S7, S8 task-reward runs on host_A; S4 and S6 course-arm runs, if their
files are kept), the update-recipe control on all eight scenarios, and the 20 M and library arms where files exist; the full
series are committed, not summaries. Trigger, fixed now: if a scenario on which another library or the control succeeds shows
failing SB3 runs that end most episodes at the time limit, the maintainer reports this to the PI before the N7 sentence is written. §8's
sentence is replaced by: "PPO on S4-S8, the library arms and TD3 are not tested; their exposure is reported from the same read."

A3.6 (moves A2.4 out of N7) The S6 same-card comparator is its own pre-registration, `PREREG_s6_samecard.md`,
committed before its runs. It is labelled as added after the control's S6 result (34, 46, 1, 43, 44) was known; it answers only
the S6 half of the Limitations caveat, and S7 stays.

A3.7 Paper texts, fixed now (numbers filled from the measurements; counts version only if A3.4 replays):
- Limitations, "Recipe, budget, and library", after the S6/S7 comparator sentence: "IsaacLab's Stable-Baselines3 wrapper gives the
  learner the first observation of the next episode where an episode ends at the time limit, so PPO bootstraps such an episode
  from a start state, where the CPU-bound stacks bootstrap from its last observation. On S1--S3 the runs that fail seldom reached the
  time limit in training, [bounds or counts], so this bootstrap was nearly absent from them; a corrected wrapper was not trained,
  and its effect on the seeds that fly, on S4--S8, and on TD3 is not measured."
- Supplement, deviation table, one row, unconditional: "Time-limit bootstrap. gym-pybullet, CrazyFlow, Flightmare,
  ProjectAirSim: value of the last observation of the ended episode. IsaacLab: value of the first observation of the next episode
  (wrapper as shipped)."
- Supplement, one paragraph beside the IsaacLab per-seed table, with the A3.1 bounds, the A3.4 counts if valid and the A3.5 exposure.

## Amendment 4 (2026-11-12, before any N7 run; maintainer, from the package audit)

A4.1 Replay rule completed. A checkpoint member whose serialized bytes differ while every tensor is bit-equal (the tool's
"serialization differs, all tensors bit-equal") counts as replaying for that member; the run replays only if every TensorBoard
scalar but `time/fps` and every checkpoint member replays.
A4.2 Count validity (adds to A3.4). A run's counts are valid only if, besides replaying, its side file holds the `patched` marker
line and exactly one line per rollout, 611 lines with continuous rollout index and step count, each with errors 0. A missing
marker, a missing or extra rollout line, or any counter error makes that run's counts void (the run's replay result stands).
A4.3 Order on card 1: S2 s2 (A3.4), then the S6 anchor, then the S6 comparator runs; one run on the card at a time. The S6 anchor
writes to a new, empty directory under `~/n7/s6_anchor/`; any other path is refused. The anchor's launch differences from the
control's (CPU set, nice level, trainer path of the byte copy) are recorded beside its result.
A4.4 (2026-11-12 ~09:45, the PI: the GPUs are idle) Card 1 order changed, before any run: the S6 anchor, then the S6 comparator
runs, then S2 s2. The order carries no reading; one run on the card at a time still holds.
A4.5 (2026-11-12 ~09:35, before any counted run) The import-hook counter of A3.4 did not fire inside the Kit process (the first
instrumented run, il_S1_ppo_s1, left an empty side file; VOID by A4.2; its replay reading stands). The counter becomes one
marked block in a copy of the trainer, right after its own `from isaaclab_rl.sb3 import Sb3VecEnvWrapper`; deleting the marked
block gives the trainer's md5 0be89c03 byte for byte. Validity unchanged (A4.2 plus a replay of the matrix run). Counted runs go to
new directories; the three runs started under A3.4 count for the replay reading only.

## Amendment 5 (2026-11-12 ~10:15, before any S8 run; the PI's choice (c))

A5.1 Trigger (A3.5) reported to the PI: the external review of the S3-control draft
found that the failing matrix S8 task-reward IsaacLab PPO runs (seeds 1, 4, 5) end training with a mean episode length at 71-93 % of
the horizon, while the update-recipe control and the 20 M configuration attain S8 on five of five seeds. The PI chose to count first.
A5.2 Counted replays of matrix S8 seeds 4 and 1 (in that order): the task-reward trainer of record of those runs and their exact
launch argv, read from their meta/sentinel and the launcher of record, with the counter block of A4.5 inserted after the trainer's
own `from isaaclab_rl.sb3 import Sb3VecEnvWrapper` line. The copy runs from a directory holding byte copies (sha256-checked) of
every file of the original trainer's directory, so that its own directory resolves the same sibling modules. On the card of each
matrix run, one run per card at a time, new directories under `~/n7/counted_s8/`. Validity as A4.2, with the rollout count and the
time-out length set from S8's horizon, plus a replay of the matrix run by A3.3.
A5.3 Reading: per seed, the count of time-outs, of full-length time-outs, and their share of finished episodes and of transitions.
No rule decides from these numbers alone; they go to the PI, who chooses where the fixed-wrapper test runs. If a run does not replay,
its counts are void and that is reported.

## Amendment 6 (2026-11-12 ~10:25, before any run it names; maintainer; uses card 0 while card 1 runs the S8 counts)

A6.1 Counted replays of the update-recipe control's S3 seeds 1 (fails) then 4 (tracks), on card 0, the card of the control's S3
runs: the il_mu kit trainer of record (md5 b2b57be0; the kit directory per the reviewer B review of the S3-control draft) with the counter block of A4.5, run from a directory of byte copies (sha256-checked) of every file of
the kit directory, with the control's argv (`--batch_size 256 --ortho_init`, reward absclip, 128 × 64, 5 M, jitter 0.1) and the
environment variables of the control's job environment. The control's CPU set (6 cores) and nice 10 are reproduced where cores
allow; otherwise the difference is recorded. New directories under `~/n7/counted_s3ctrl/`. A 20-rollout counted anchor of seed 1
first; it must PASS (marker, 20 continuous lines, bit-equal to the archived run) before the full runs.
A6.2 Reading: per seed, replay equal or not (A3.3 readings), and the counts (A4.2, horizon 600, full length 599): episodes,
terminations, time-outs, full-length time-outs, and their shares. A full-length replay that is equal also shows that the archived
control runs can stand as the stock arm of a later fixed-wrapper test through the time-out regime. If seed 1's anchor does not
replay, the counts are void, nothing further runs on this line, and the result is reported with the launch differences.
A6.3 (2026-11-12 ~10:30, after the seed-1 anchor of A6.1 failed, before any full run of this line) The anchor's first rollout
differed at the 6th significant digit. A CPU-only measurement on host_A showed that `torch.nn.init.orthogonal_` (the control's
`--ortho_init`) gives different tensors for different intra-op thread counts, and torch's default thread count follows the affinity
mask: the control ran with 6 (`taskset -c 8-13`), the anchor with 3. One retry of the seed-1 anchor is allowed with
`OMP_NUM_THREADS=6` added to the job environment (a recorded deviation: the control got 6 threads from its mask, not from the
variable), on the same cores and nice level. PASS: the full counted runs of A6.1 go ahead with the same variable. FAIL: this line
stops, as A6.2 says. No further retry.
