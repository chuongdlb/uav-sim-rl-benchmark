# E3 for ProjectAirSim: one clearance rule on the pas S5-S7 finals (pre-registration)

Status: written 2026-11-03 by maintainer before any payload exists. The PI, 2026-11-03: "B on host_A cpu and GPU1 if needed"
(external audit item E1: score ProjectAirSim under the 0.15 m clearance rule the other four stacks were re-scored under in E2/E3).
Nothing goes into resultsV3 or the manuscript without the PI's word.

## 1. Question
The paper's contact table (Table S20), safe-completion table (Table S21), Table 5's contact share and the contact-rule lever all say
"ProjectAirSim was not re-scored". The stored pas payloads keep only the mean of the per-episode minimum clearance, so the share of
episodes within 0.15 m of an obstacle, and completion with a minimum clearance of at least 0.15 m, need a new rollout. This package
measures them on ProjectAirSim exactly as E2 and E3 did on the four other stacks.

## 2. Inputs (fixed now)
- 30 final checkpoints, the pas matrix cells of S5-S7: harmonized S5 (`pas_ppo`, `pas_td3`) and course F800 S6/S7 (`pas_course_f800_ppo`,
  `pas_course_f800_td3`), PPO and TD3, seeds 1-5. `queue.tsv` = the 30 seed-900 S5-S7 lines of `queue.tsv`, ordered by seed, algorithm, scenario so the
  first four payloads (the early check) cover S5, S6 and S7
  (same checkpoint paths and reward modes; course rows take course_params from the run's meta.json, as in the folded scoring).
- Evaluator: `harness/ablation_eval.py` sha256 b082a82a..., the pinned pas evaluator (1996e230..., the file behind every folded pas
  payload) with E2's and E3's additive patches applied by `make_e3_evaluators.patch(orig, "cpu")` unchanged. It adds
  `min_clearance_per_episode` and the five E3 lists; the diff inserts lines only (checked on host_A by the queue script). The pas copy
  already keeps the per-step contact flag, so `contact_native_per_episode` is the evaluator's own `ep_contact`.
- Hub `ablation_train.py` 57da71d2..., pas_servers 22ffdc19..., Blocks binary 0f68a06b..., plant hashes S5 67a6a986, S6 a6baa815,
  S7 6d59fb67 (all pinned and refused on mismatch).
- 100 episodes, eval seed 900, spawn jitter 0.1, deterministic policy, one fresh single Blocks server per evaluation, CPU only
  (CUDA hidden; GPU1 is not needed).

## 3. Procedure
`e3_pas_queue.sh` (dry / run / verify), adapted from the audited `e1_pas/pas_e1_eval_queue.sh`. Stage `queue.tsv` and
`harness/ablation_eval.py` in `~/pas_e3/stage`. `run` builds `~/pas_e3/harness` (the E3 copy, read-only, beside symlinks to every
other file of `~/uav_pas/training/common`), then starts one worker per CPU slice (default 20-22 and 23-25; any slice set the runner
chooses within 8-27; 0-7 refused). Output only under `~/pas_e3` (Blocks also writes its own Unreal logs under `~/pas/blocks/Blocks/Saved`, as every pas run does);
no `~/uav_pas/runs` tree is written. Resume = move `~/pas_e3/e3pas900`, `~/pas_e3/harness` and the stage's run files aside and run
all 30 again (run mode refuses stale stage files). Placement (runner, 11-03): one worker on CPUs 26-27, the only free cores; the
folded pas scoring also ran one evaluator on two CPUs (20-21), and pas steps in lockstep with its server, so the slice changes
wall time, not dynamics. Host-side validator: payload
fields, scorer sha, contract hash, list lengths and sums, side record; early check after 4 payloads (STOPNEW on any failure); thermal
guard. About 0.7 h of evaluation in series (the folded wall times), so under 30 min with two workers.

## 4. Gate (`e3_pas_judge.py`, on the Mac, before any analysis)
Each payload against (a) the folded payload and (b) the e1_pas seed-900 re-evaluation, with e1_compare's classes (IDENTICAL,
CONT_ONLY, FAIL), leaving out the added keys, `scorer` and the restamp keys. pas is not bit-reproducible, on rates either (e1_pas:
3 of 78 rows moved by one episode), so a FAIL is recorded, not fatal; every E3 quantity of that row is formed on its own new episodes.
STOP and report to the PI before any use (amended after the independent audit, 11-03, before any payload exists):
- against the folded payload, the headline, contact_any_rate, collision_rate_explicit or completion_rate moves more than 3.0 points
  (A3 decision 2), or mean_min_clearance more than 0.05 m (e1_pas maxima: one episode on rates, 0.0095 m);
- any key other than a rate or count differs from the folded payload (configuration or provenance: course_params, reward_mode,
  contract, ckpt, ...);
- an added list breaks an invariant: sums equal completion_rate, contact_any_rate, collision_rate_explicit, reach_success_rate and,
  on S5, success_rate; mean of minima equals mean_min_clearance; S6/S7 agnostic-and-no-contact equals completion_rate_nocontact; S7
  agnostic equals completion_rate; S5 agnostic equals reach; completed implies agnostic; on S5/S6 completed implies no native contact;
- any episode's native contact flag disagrees with "minimum clearance below 0". On pas both are the same XY formula on the same
  position (projectairsim_envs/base_env.py), so they must agree exactly; this is the one check of the minima that does not share
  variables with the aggregates.

## 5. Analysis (fixed now; identical to E2/E3 for the other stacks)
Code: per-seed values by `e3_analyze.run_metrics`, unchanged (pas run names get its CPU semantics); pairs by
`emit_v6_scoring.relation` on per-seed values; printed SD is the sample SD (`statistics.stdev`), as Tables S20/S21 print; Table 5's
contact share, attained count and contact lever by `rubric_v6` (contact_share, lever_contact) with pas cells added.
Per cell (scenario x algorithm, five seeds): contact share = % of episodes with minimum clearance below tau; safe completion = %
of episodes with contact-agnostic completion and minimum clearance at least tau; tau = 0.15 m primary, 0 and 0.22 m sensitivity;
mean and sample SD over seeds. Native comparison on the same episodes: S5 completion_rate (reach and no contact), S6 completion_rate,
S7 completion_rate_nocontact. The pas cells of S20/S21 print the matrix headline (folded) in brackets, as for the other stacks;
where a new payload's own headline differs from the folded one, a footnote says so. Expected and checked: pas contact at tau = 0
equals its stored contact rate exactly in every cell (S20 reports 19 of 24 for the other stacks). Pairs: the paper's detection rule (emit_v6_scoring.relation) between pas and each other stack, from
the E2/E3 per-seed values already committed. Table 5: pas contact share, its attained count under the common rule, and the
contact-rule lever, computed as for the other stacks.

## 6. Reading rules
Low contact often belongs to a policy that does not fly the course; contact is read beside the headline, never as "safer".
No rule above changes after a payload is read; any amendment is dated and listed here.

Amendment 2026-11-03 (after the analysis, presentation only): the S5 PPO headline difference (1.4 on the re-scored episodes, 1.2 in
the matrix) is kept as a LaTeX source comment beside the row, not as a printed footnote, following the PI's rule (via external audit)
that provenance notes stay out of the rendered page. No value changes.
