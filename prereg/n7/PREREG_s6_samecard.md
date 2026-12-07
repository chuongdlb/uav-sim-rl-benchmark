# S6 same-card baseline for the IsaacLab update-recipe control: pre-registration

Written by the maintainer 2026-11-12, before any run of this arm. Moved out of the N7 pre-registration (its Amendment 3, A3.6).
**Added after the control's S6 result was known** (control final completion per seed 34, 46, 1, 43, 44; `il_mu/PREREG.md` L438
registered no same-card S6/S7 baseline). The rule below is fixed before the baseline runs exist.

## 1. Question
The paper reports the update-recipe control (minibatch 256, orthogonal initialization) higher than the matrix IsaacLab PPO column on
S6 by 33.6 points (p = 0.008). The matrix S6 runs trained on another host and GPU (the 3090 host), so the Limitations sentence says
the S6 difference is not attributed to the recipe. Does the control also separate from runs of the matrix update recipe trained on
the control's own card?

## 2. Runs
- Recipe: the control's command of record (`il_mu` S6: `~/course_arm/il_f800/train_v6_isaac_sb3.py` md5 b2b57be0 with
  `il_course_arm.py` 0f0e6019, `--task Isaac-Uav-S6-ObstacleGateRacing-v0 --algo ppo --num_envs 128 --n_steps 64 --timesteps
  5000000 --reward_mode course --course_K_P 80 --course_F 800 --spawn_jitter 0.1`, env_overrides num_obstacles 15, contract hash
  010e2dd21b6d1cc7) WITHOUT `--batch_size 256 --ortho_init`, i.e. the matrix update recipe (batch 4096, no orthogonal init).
  The DRY (`n7_s6.py`, `data/n7_s6_dry_20261112.txt`) shows these two as the only differing fields in all five seeds.
- Seeds 1-5, card 1 (RTX 5060 Ti, the control's S6 card), il_mu environment, out dirs new and empty under `~/n7/s6/`.
- Anchor, first: replay the first 20 rollouts of `il_S6_ppo_s1_mu` (control flags on) on card 1, compared with the archived control
  run by the N7 A3.3 tool. EQUAL: the comparison is within one environment. DIFFERENT: the comparison is across two environments
  (today against six days ago) and is reported as such; the runs still go ahead.
- Crash rule: a crashed run is restarted fresh into `<out>_r2` once; a second crash leaves the seed missing and reported.

## 3. Metric and scoring
Contact-free course completion at the final checkpoint (the S6 headline of Table 3), scored by the control's evaluator
(`eval_v6_isaac_sb3.py` md5 65289e31) on card 1 with the control's scoring settings (100 episodes, seed 900, jitter 0.1, course
reward). The best checkpoint is reported and does not decide.

## 4. Reading (the il_mu two-condition rule, `il_mu/PREREG.md` L96)
The S6 difference is attributed to the update recipe only if the control is separated from BOTH the archived matrix S6 runs
(already: +33.6, p = 0.008) AND these five same-card baseline runs, in the same direction, by the paper's detection rule (exact
two-sided permutation over the 252 splits, p < 0.05, at least 10 points), at the final checkpoint.

Paper consequence, both branches fixed now:
- Separated from the baseline too: the Limitations sentence loses its S6 half (it keeps "Its S7 comparator runs were trained on
  another GPU ..."), and Section 4.2 gains "Five runs of the matrix recipe on the same GPU as the control completed [x] of the S6
  courses", as it has for S4. The supplement states that this arm was added after the control's result.
- Not separated: the S6 clause of Section 4.2 is qualified in place: "on S6 the control is higher than the archived runs by 33.6
  points but is not separated from five runs of the matrix recipe on its own GPU, so that difference is not attributed to the
  recipe". The Limitations sentence keeps its S6 half.

## 5. Not changed after seeing data
The recipe, seeds, card, metric, evaluator and the rule. No seed is dropped.
