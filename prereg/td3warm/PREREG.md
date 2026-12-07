# TD3 demonstration warm-up arm (Flightmare S1): pre-registration

Written 2026-11-21 by runner on the maintainer's spec of the same
day. It is registered when committed, before any smoke, training step or score. Nothing here changes a matrix cell: the matrix's TD3 S1
rows stay as reported and the arm is reported beside them. Whether and where it enters the paper, and the wording, are the PI's decision;
the readout (td3w_readout.py) holds the sentence registered for each outcome.

## 1. Question

TD3 scores 0 on S1 on all five stacks under the shared recipe. Is that because the exploring policy never reaches the goal
(**discovery**), or because TD3 cannot use or keep the reward once it has it? Evidence so far (maintainer): the replay buffers of all 10
gpb/fm S1/S2 TD3 runs hold 0 transitions with r >= 9 in their last 300 k steps, and the harmonized dnorm reward pays approach
5/d0 = 0.77 per metre but charges 0.05/dt = 1.5 per metre of speed plus tilt, so partial approaches lose to parking.

The arm gives TD3 goal-reaching data it would not find: its first 10,000 transitions (the learning_starts of the shared recipe) come from
a PPO policy that reaches S1 (Reach 100), with every episode that comes within 0.5 m cut 30 steps later so that the buffer holds many
approaches. Everything after step 10,000 is the shared recipe. The intervention is one package that changes the source of the warm-up actions: the donor's
sample in place of SB3's uniform draw, **without the N(0, 0.1) noise SB3 adds to its own warm-up draws**, and the cut. Nothing else differs.

## 2. Design

- **Cell:** fm S1, `static_waypoint`, TD3, 1.5 M transitions, spawn jitter 0.1, harmonized dnorm reward, seeds 1-3. CPU, `~/uav/fm-venv`
  (SB3 2.9.0, torch 2.12.1, numpy 2.5.0), UAV_ROOT `~/uav_v6` as it is deployed on the day of the launch.
- **Arms (6 runs):**

  | arm | what differs | hub flags |
  |---|---|---|
  | `warm` | transitions 0-9,999 come from the donor, stochastic, clipped; episodes cut 30 steps after the first d < 0.5 m | `--warmstart_donor <donor> --warmstart_cut 30` |
  | `ctl` | nothing: the shared recipe, trained fresh in the same hub copy on the same host and tree; the passive observer only | `--train_stats` |

- **Donor:** `~/v6_pilot_b/fm_S1_ppo_s1/final_model.zip` (PPO, Reach 100, contract `6ce9df35af2e1e38`; sha256 pinned in
  `DONOR_SHA256`). The donor has no VecNormalize; its observation and action spaces are checked against the training env's.
- **What "the warm-up" is.** For the first `learning_starts` = 10,000 transitions SB3 draws a uniform random action, **adds the
  exploration noise to it** (the shared recipe's sigma 0.1; SB3 does this also during the warm-up) and clips to [-1, 1]. In the `warm`
  arm the donor's action replaces that draw: `predict(deterministic=False)` (a sample of the donor's Gaussian), clipped to the
  action space, scaled to [-1, 1], stored in the buffer exactly as SB3 stores its own (`buffer_action`, the scaled action), and passed
  to the env as `unscale_action` of it. **No TD3 noise is added to the donor's action** (decision for the audit, section 8 item 1).
  From step 10,000 on the code path is SB3's own: actor + N(0, 0.1), lr 1e-3, buffer 300 k, batch 256, tau 0.005, gamma 0.99,
  one gradient step per transition.
- **The cut.** `TrainWatch` (a gymnasium wrapper on the TRAINING env only, outside HarmonizedReward) reads
  `info["harm_distance"]` (the post-step distance to the active goal: the same d the reward's +10 reads). The first step of an episode
  with d < 0.5 m is the entry step; the cut returns `truncated=True` (terminated is left as the env set it) on the 30th step after
  the entry step, only while the transition index is below 10,000. It is a TRUNCATION: SB3's DummyVecEnv flags it as a time-limit
  end and the replay buffer bootstraps through it (done masked by timeouts), as it does for the env's own horizon. It is applied
  outside the reward wrapper, so the -30 at an end farther than 0.5 m is not charged at a cut step (the episode is cut, not failed).
  An episode in progress at step 10,000 continues under the TD3 policy.
- **Checkpoints:** every 250 k (all zips kept); the replay buffer at 250 k, 500 k and 1.5 M (besides the newest two), via
  `--ckpt_every 250000 --keep_buffers_at 250000,500000,1500000`. The shared recipe's own cadence (timesteps // 20) is not used.
- **Meta:** `meta.json` carries `warmstart` (donor path and sha256, cut, `n_donor_actions`, the warm-up counters: transitions with
  d < 0.5, episodes ended, episodes ended that reached 0.5 m, episodes cut) and `train_stats.json` carries, per 250 k window, the share of
  training episodes that came within 0.5 m and the share of action components at the bound. The control carries `train_watch` and the
  same `train_stats.json` (the observer changes no observation, reward or flag; tested).

## 3. The hub copy

`training/common/ablation_train.py` is not edited. `make_hub.py` writes `hub/ablation_train.py` from it with 12 anchored replacements
(each must occur exactly once in the canonical file) that import `td3w_warm.py` and are guarded by flags whose default is off; the
canonical `ablation_eval.py`, `contract_stamp.py` and `plant_library.py` are deployed byte for byte (`hub/HUB_SHA256SUMS`). The tests
(`test_td3w.py`, toy plant, stable-baselines3) prove: flag off, the copy's training equals the canonical hub's step for step (every
action the env received and the final parameters) and a default run's meta keeps its exact key set; flag on, the first 10,000 actions
are the donor's draws (the donor is asked exactly 10,000 times, stochastically), the buffer holds the scaled action, the cut is exact,
a truncation, warm-up-only, never after step 10,000; a warm run is never resumed; the saved zip carries no donor and loads with a plain
`TD3.load`; the evaluation env is never wrapped. The tests ran against SB3 2.3.2 / torch 2.2.2 (the last wheels for this Mac); the
smoke (section 6) runs the same mechanics against the deployed SB3 2.9.0.

## 4. Scoring

`training/common/ablation_eval.py` (canonical bytes), 100 episodes, eval seed 900, jitter 0.1, harmonized dnorm, the run's own
checkpoints at **250 k, 500 k, 750 k, 1.5 M** and its **best_eval_model**. Reach = `reach_success_rate`. Every payload is checked by
`td3w_check.py` (this checkpoint, 100 episodes, seed 900, jitter 0.1, the contract hash of the smoke, the scorer's sha256 equal to the deployed `ablation_eval.py`'s). Each run's
meta also records the sha256 of the hub copy and of `td3w_warm.py` (checked against `HUB_SHA256SUMS`), the donor's sha256 at load and at the end, and the donor's action std.

## 5. Pre-registered reading (decided at 1.5 M)

Reach >= 50 is "attained"; 2 of 3 seeds is the quorum. **The floor comes first.**

- **NO_DEMO (floor).** A warm seed whose warm-up held fewer than **20 approaches** (`n_warm_episodes_cut`, the episodes that came within 0.5 m and were
  cut 30 steps later; the maintainer expects about 60) is not read: the donor's stochastic samples did not give TD3 goal-reaching data, so the question
  was not asked. The record check enforces it on every warm meta, the smoke included (the counters are final at 11,000 steps), and the readout
  gives no class when a warm seed is below it. Without it, a donor that never reaches the goal under sampling would read as class C.
- **VOID.** A control seed has Reach >= 50 at 1.5 M (the recipe drifted). The arm is not read.
- **A, discovery:** Reach(1.5 M) >= 50 on at least 2 warm seeds (the demonstrations have left the buffer by about 310 k steps).
- **B, attained and not kept:** on at least 2 warm seeds, Reach >= 50 at 250 k or at 500 k and < 50 at 1.5 M.
- **C, goal-reaching data was not enough:** Reach < 50 at every scored point (250 k, 500 k, 750 k, 1.5 M and best) on at least 2 warm seeds.
- **MIXED:** anything else, reported per seed.
- **INCOMPLETE:** a payload the rule needs is missing (VOID is decided from the controls alone; B is decided by the seeds that have both early points).
  A run that dies is rerun from step 0, same seed, in a fresh `--out`; CPU training is deterministic per seed, so the rerun is the same run and no choice
  is involved.

With three seeds A, B and C exclude each other (each needs two seeds the others exclude). Controls must be < 50 at 1.5 M on all three or the arm
is void.

**Registered sentences** (counts only are filled in; the text is `TEXT` in `td3w_readout.py`; the audit of 2026-11-21 required them to follow section 7):

- **A.** "With 10,000 transitions from a PPO policy that reaches S1 in place of the uniform warm-up, TD3 attained Flightmare S1 (Reach >= 50 at 1.5 M) on
  {warm} of 3 seeds, against {ctl} of 3 under the shared recipe. Under the same reward and update, TD3 learned and kept the goal once goal-reaching
  transitions were in its buffer, so its zero under the shared recipe is a failure to discover the goal."
- **B.** "... TD3 attained Flightmare S1 (Reach >= 50 at 250 k or 500 k) on {early} of 3 seeds while or shortly after the demonstrations were in its buffer
  (they leave it by about 310 k steps) and did not keep it to 1.5 M, against {ctl} of 3 attaining it under the shared recipe."
- **C.** "... TD3 did not attain Flightmare S1 at any scored point on {never} of 3 seeds, although each seed's warm-up held approaches within 0.5 m
  ({cuts}), against {ctl} of 3 under the shared recipe. On Flightmare S1, with this reward and update, goal-reaching transitions in the buffer were not enough."
- **VOID, MIXED, NO_DEMO:** as in `TEXT`.

Report-only (never changes the class): per 250 k window the share of training episodes entering 0.5 m and the saturated-action share
(`train_stats.json`); the warm-up counters; the donor's per-component action std next to sigma 0.1 (meta and `SMOKE_PASS`); the critic's Q at the start
state against the realised discounted return (`td3w_qcheck.py`, run after the fact on the saved checkpoints; the gap is biased by construction: Q
bootstraps through a time limit, the realised return stops at the horizon and includes a far end's -30); and **the bonus check**: control seed 1's
`evaluations.npz` against `~/v6_stage11/fm_S1_td3_s1/evaluations.npz` up to 1.5 M (the smoke already compares its first three points; identical if the plant is
unchanged; a report, not a gate; the matrix run carries contract `10c828cc17e6b9aa`, the two hashes differ only in S4/S6-S8 scenario modules).

## 6. Run order and gates (nothing starts before the audit PASS and the GO)

1. Deploy: the hub files and the kit to `~/td3_warm/{hub,kit}` (README.md); the donor's sha256 is read and pinned (`DONOR_SHA256`).
2. `td3w_smoke.sh dry`, then `run` (two CPUs, about 8 minutes): the hub copy trains 11,000 transitions with the warm arm and 45,000 with the
   control (three best-model evaluation points), each 10 k checkpoint scored for 5 episodes, `td3w_check.py smoke` judges the metas and
   counters and one contract hash, and the control's evaluation points are compared with the matrix seed-1 run's (report only); writes `SMOKE_PASS`. **The contract hash
   the deployed uav_v6 gives today is read there and reported; all six runs must carry it. The smoke also reports the warm approach count (it must be
   >= 20), the donor's action std and the steps/s.**
3. `td3w_launch.sh dry`, then `run` after the GO: six runs, one per granted CPU (none of 20-27; MemAvailable >= 32 GiB), taskset, nice 10,
   each scoring itself when done. The thermal rule: none; the runner reports a package temperature at or above 93 C and never throttles.
4. After the last run: `td3w_readout.py`; the result goes to the maintainer, with the registered sentence of the class.

## 7. What this arm does not claim

One stack (Flightmare), one donor, one demonstration length (10,000 transitions), one cut rule, three seeds, a 1.5 M budget. A result is
read for Flightmare S1 only. It does not test whether TD3 with a different reward, a different noise or a longer horizon attains S1.
Reading A says that discovery was binding under the harmonized reward with this donor; it does not say a TD3 that explores better
without demonstrations would also attain it.

## 8. Choices the audit should look at

1. **No TD3 noise on the donor's actions** (the spec reads "stochastic, clipped to the action space, instead of SB3's uniform random warm-up").
   SB3 would add N(0, 0.1) to any warm-up action; here the donor's own sampling is the exploration. An alternative (donor + SB3's noise) is a
   one-line change in `td3w_warm.warm_td3` and is not run.
2. **The cut is outside the reward wrapper**, so a cut episode ends without the -30 even if it drifted back out past 0.5 m in its last
   steps. An end counted by the env itself (a kill, the horizon) is charged as always.
3. **The "30 steps after entry"** is the 30th call after the entry step (the entry step is step 0 of the count): an episode that enters at
   step e is cut at step e + 30.
4. **The control carries the passive observer** (`--train_stats`), so that both arms produce the same statistics; the tests show the observer changes no
   observation, reward or flag. A control without it would be byte-identical to the canonical hub; the observer was preferred for symmetric secondary data.
5. **Tests ran on SB3 2.3.2**, the deployed SB3 is 2.9.0 (the `_sample_action` source is the same in the part that matters; the smoke
   runs the real mechanics on 2.9.0 before anything is launched).
6. **The contract hash is not known before the smoke.** The run records pin it to the smoke's hash, not to a hash written here.
7. **Class C counts the run's `best` checkpoint as a scored point** (the spec lists "every point"; `best` is the checkpoint with the highest in-training mean reward (10 episodes on the rank-900 env), not the highest Reach; counting it makes C stricter).
8. **The registered sentences** were rewritten after the audit (section 5) so that they follow section 7: A no longer attributes the control's failure to
   exploration rather than the reward, B says "attained ... did not keep" (not "followed"), C names the approach counts and drops "goal bonus".
9. **The control is not literally "flag off".** It runs `--train_stats --ckpt_every 250000 --keep_buffers_at ...`; the tests show training equal
   to the canonical hub's under exactly these flags (actions the env received and final parameters).

## 9. Extension seeds 4-5 (the PI 2026-11-22, registered after the seeds 1-3 readout)

This section is written and committed before the extension launches. The
seeds 1-3 readout (2026-11-22 03:12 +07: class A) was obtained under sections 1-8 and is not touched by anything below.

**Scope.** Four runs: warm s4 and s5 (the PI's request) and ctl s4 and s5 (the maintainer's addition, so that every warm seed has a paired control). Same hub
(`HUB_SHA256SUMS` unchanged, so no smoke is repeated), same donor (`DONOR_SHA256`), same smoke contract hash, same 1.5 M budget, same five scoring points
(250 k, 500 k, 750 k, 1.5 M and best; 100 episodes, eval seed 900, jitter 0.1). Run names `fm_S1_td3_{warm,ctl}_s{4,5}_td3w`, so they cannot meet the
six finished runs or their payloads. The kit change is parameters only: `TD3W_SEEDS` (default "1 2 3"; the extension uses "4 5"), the CPU grant and the plan
size are 2 x the number of seeds, and the pool record goes to `TD3W_POOL` (default the old place; the extension uses its own directory).

**Reading (no other reading is made).**

1. The registered class of seeds 1-3 stays **class A** and is not re-decided.
2. Seeds 4 and 5 are reported per seed, and pooled over the five seeds as: "Reach >= 50 at 1.5 M on {w} of 5 warm seeds, against {c} of 5 controls."
3. The NO_DEMO floor (20 cut episodes, section 5) applies to each extension warm seed. A warm extension seed below it is reported as NO_DEMO, is not
   counted in {w}, and the sentence says so.
4. If a control s4 or s5 has Reach >= 50 at 1.5 M, that is reported as such; it does not void the class of seeds 1-3.
5. A payload missing at 1.5 M for a run that is read gives INCOMPLETE and no sentence. A NO_DEMO warm seed is not scored (the record check refuses a
   warm meta below the floor), so its payloads are not required; an unreadable cut count is not NO_DEMO but INCOMPLETE.

**Readout.** `td3w_readout.py --seeds 1-5` prints the five-seed table, the class of seeds 1-3 as registered, the extension per-seed lines and the pooled
sentence (`pooled_reading` in the file). `--seeds 1-3` (the default) prints exactly what it printed before. Nothing from this extension goes into
the results trees or the paper without the maintainer's and the PI's word.
