# PREREG_sb3_29_gpb_s1: gpb S1 PPO retrained under SB3 2.9.0 / gymnasium 0.29.1 — DRAFT, committed before any run

Third gate of item 9 (after the parity gate and the eval gate of `README_sb3_29.md`). Both must have passed; a failure of either is reported and this run does not start.

## Question
The matrix trained gym-pybullet under SB3 2.3.2 with gymnasium 0.28.1. Does the matrix's gpb S1 PPO cell reproduce when only those two libraries change (to SB3 2.9.0 with gymnasium 0.29.1, `~/il_r2/sb3_29_venv`, whose freeze differs from the matrix venv's in exactly those two pins)?

## Arm
gpb S1 PPO, seeds 1-5, dnorm, no fixed target, spawn jitter 0.1, 5 000 000 steps, CPU: the command of the matrix launcher of the cell (`v6_gpb_ppo_reunify`, 4 envs x 2048, `cpu_ppo_4x2048`) with the new venv's python as the ONLY change, one core per run, the checkpoints at the matrix's cadence; the shared hyper-parameters of the five matrix metas (`~/v6_gpb_ppo_reunify/gpb_S1_ppo_s{1..5}/meta.json`) are the pins and the run's own meta.json is checked against them (the driver is `gpbs1_run.py`, MADE from the audited `cpu_r2.py` by `../make_cpu_variant.py`, `DIFF_gpbs1_run.txt`; plan `plan_gpbs1.json` from `../build_variant_plans.py`: the shared fields of the five matrix metas with `python_exe` the new venv's, the contract hash 392155ff, the matrix twins' rl_5000000 policy.pth shas; `run` requires `--lanes`; judged on the Mac by `../judge_variant.py gpbs1`). Checkpoints scored: `final_model.zip` (**decides**) and `best_eval_model/best_model.zip` (the v5 rule), with the matrix evaluator (hub `ablation_eval.py`, the stored payload's command), 100 episodes, eval seed 900, jitter 0.1, one host, in the NEW venv and, for the record, the same checkpoints in the matrix venv (the eval gate has shown the two venvs score one model identically).

## Metric
`reach_success_rate`, the matrix headline of gpb S1; `completion_rate` (the design hover predicate: 0.3 m held 1.0 s) and `mean_ep_len` are reported, descriptive only.

## Comparison (the detection rule of the paper)
The five new finals against the five stored matrix finals (resultsV4 `per_seed.csv`, gpb S1 PPO seeds 1-5: 100, 100, 100, 100, 100). Exact two-sided permutation test of the difference of means over all C(10,5) = 252 splits; **detected iff p < 0.05 AND the difference is at least 10 points** (either direction). The POWER CHECK is printed first: against five stored values of 100 the smallest reachable p is 2/252 = 0.0079 (when the five new values are all below 100); the judge refuses to read anything if the rule could not reach p < 0.05. The best rule is compared the same way (stored v5rule best values, 100 x 5).

**What non-detection means, stated in advance.** Against five stored values of 100 the permutation p is below 0.05 only when at least FOUR of the five new values are below 100 (exactly four: p = 12/252 = 0.0476; all five: 2/252 = 0.0079) and the mean drop is at least 10 points; one or two or three seeds that fail (p = 1.0, 0.44 to 1.0, 0.167) are not detected. No detected difference is therefore reported as "no difference detected at five seeds", never as equivalence; the descriptive readings below carry the rest.

## Descriptive readings (printed, no inference)
Per seed new vs stored `reach_success_rate`, `completion_rate`, `mean_ep_len`; the paper's own criteria: attained (some seed >= 50) and reliable (every seed >= 50), the matrix reading being attained and reliable; the number of the five new finals below 100; for each seed the sha256 of the new `policy.pth` of `rl_5000000_steps.zip` against the matrix twin's (CPU training is deterministic on one host, so a match means the SB3 learning path is bitwise the same and a mismatch means it is not; neither decides the claim).

## Claim rule
- Detected difference at the final checkpoint, either direction: the paper says the matrix's gpb S1 PPO result depends on the library versions (SB3 and gymnasium are part of the recipe), naming both versions and the size and direction; the gpb column's other cells are then flagged as not tested under the newer libraries.
- No detected difference and attained and reliable as in the matrix: the paper may say that retraining the gpb S1 PPO cell under SB3 2.9.0 / gymnasium 0.29.1 at five seeds detected no difference from the matrix (attained and reliable on both), naming the versions, and says plainly that five seeds cannot rule out smaller differences. It does not say the libraries are interchangeable for the other cells.
- No detected difference but attained or reliable differs from the matrix: reported as that, with the seeds.

## Not decided here
No extra seeds, no other cell, no change of threshold, evaluator or checkpoint rule after seeing a score. A run that fails (crash) is reported and re-run once from scratch under the same command only if it produced no `final_model.zip`; both are then listed.
