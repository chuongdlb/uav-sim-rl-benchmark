# PREREG_relabel5m: ProjectAirSim figure-8 tracking (S3), TD3, with the C1 relabel, at the matrix budget

Written and committed BEFORE any run. The C1 pre-registration (`PREREG_c1_kill_as_termination.md`, line 57) fixes a 1.5 M budget and excludes a longer one; this is a separate arm with its own rule, and C1's verdict is not touched.

## Question
The matrix scores ProjectAirSim S3 TD3 at 0.0 on every seed while the same task is attained on the other four stacks. C1's flag (`--kill_as_termination`: a killed episode is labelled a termination in the TD3 target) is the candidate cause. C1 tested the escape at 1.5 M. Does the flag, at the matrix's own 5 M budget and five seeds, move the final checkpoint away from the matrix column?

## Arm
- ProjectAirSim S3, TD3, absclip, `--kill_as_termination` ON (hub `~/s578_trial/c1/hub`, `ablation_train.py` sha256 f7764d2a..., plant contract hash 87857e048e1c204f), `--device cuda` on card 1 (the CUDA-update arm: matrix seeds 2-5 trained so; seed 1's CPU update path was ruled out as a cause by the earlier update-path round), 5 000 000 steps, seeds 1-5, `pas_pilot_td3_gpu_c1_5m.sh` (made from the audited C1 launcher, `DIFF_5m.txt`).
- Checkpoints scored: `final_model.zip` (**decides detection**), `best_eval_model/best_model.zip` (the BEST rule of the paper, the v5 rule: the checkpoint the training-time evaluation kept) and `ckpt/rl_5000000_steps.zip` (a further reading; it never moves a claim). The paper reports every run "at its final and best checkpoints" and says the other four stacks attained TD3 S3 "under both rules", so both rules are scored.

## Metric and evaluator
`track_success_rate_gated`, the matrix headline of pas S3. Evaluator: the one named in the `scorer` field of the matrix pas S3 TD3 payloads, `/<home-A>/uav_pas/training/common/ablation_eval.py`, sha256 `1996e23095d410bd97759dc178c8e85babf02d4644db6012d8675e7820d3f213`. 100 episodes, eval seed 900, spawn jitter 0.1, reward mode absclip, one host. The judge refuses any payload whose scorer, protocol fields, checkpoint name, seed or contract hash differ.

## Comparison (the detection rule, as in the rest of the paper)
The five relabelled seeds against the five stored matrix pas S3 TD3 seeds of the SAME rule: `data/stored_matrix/` (final_model rows of resultsV4 `per_seed.csv`) and `data/stored_matrix_best/` (best_model rows of `v5rule/per_seed.csv`), from `v6_pas_td3/fold*`; all ten stored values are 0.0. Exact two-sided permutation test of the difference of means over all C(10,5) = 252 splits. **Detected iff p < 0.05 AND the difference is at least 10 points.** The power check is printed first for each rule: with the stored values all 0.0 and five new seeds at the ceiling the smallest reachable p is 2/252 = 0.0079 (< 0.05, reachable); the judge refuses to read anything if it were not. One seed at 50 and four at 0 gives p = 1.0 (not detected).

## Claim rule
The paper's own criterion for a cell (`opendiscovery_ai/main.tex`, Outcomes paragraph: "A scenario is attained by a stack when some seed scores at least 50, and reliable when every seed does"; emitter `rubric_v6.py`, `ATTAIN = 50.0`, `att += max(heads) >= ATTAIN` at the final checkpoint). The four other stacks met it on TD3 S3 ("attained on four of its five stacks under both rules").
- **ProjectAirSim attains under a rule** iff some of the five relabelled seeds scores at least 50 on `track_success_rate_gated` at that rule's checkpoint (final, or best). The claim holds for each rule only if that rule passes: "five stacks under both rules" needs both; one rule alone is worded as that rule only; a rule that fails keeps "four of five stacks" under it. The sentence NAMES the recipe: ProjectAirSim under the kill-as-termination relabel at 5 M with five seeds, not the matrix recipe. Whether the difference from the matrix column is detected is stated in the same sentence (read at the final checkpoint, with the best-rule detection printed beside it); "attained" and "detected" are separate readings and neither stands in for the other.
- Otherwise the text stays "four of five stacks".
- The rl_5000000 reading is reported beside the others and does not change any verdict.

## Not decided here
No extra seeds, no longer budget, no re-run of a seed that did not attain, no change of threshold or evaluator after seeing a score. A run that fails (crash, server fault) is reported and re-run once from scratch under the same command only if it produced no `final_model.zip`; both runs are then listed.

## Operations (hold)
The launcher refuses unless `precheck_relabel5m.py` passes: a GO file naming the sha256 of this launcher, of this PREREG and of `precheck_relabel5m.py` itself (written by the runner after the audit verdict and after the shape driver's `LANE DONE`), PAR=1, the card check repeated before EVERY queued seed (under the host lock, after the memory gate), card 1 with no compute context, the shape driver's `LANE DONE`, CPUS a subset of 14-19 or 20-27 that overlaps no core pinned by a live process of another kit (maintainer 2026-11-15: relabel5m runs on cores 14-19), every core below 20 % busy, package below 92 C.
