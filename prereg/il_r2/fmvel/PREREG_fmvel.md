# PREREG_fmvel: Flightmare figure-8 (S3) PPO with the reference velocity in the observation — committed before any run

## Question
The paper states that Flightmare's S3 observation, "unlike CrazyFlow's and ProjectAirSim's, omits the reference velocity" (main.tex Results and the Attribution paragraph: a difference "that coincide[s] with the S3" outcome), and the Flightmare S3 PPO headline is 0.0 on every seed at both checkpoint rules while CrazyFlow and ProjectAirSim track on every seed. The omission is an uncontrolled difference. This arm controls it: does Flightmare S3 PPO change when the observation carries the reference velocity, encoded as CrazyFlow's and ProjectAirSim's do?

## Arm
Flightmare S3 PPO, seeds 1-5, **5 000 000** transitions, absclip, CPU, spawn jitter 0.1: the matrix launcher's command (`v6_pilot_b` template: hub `ablation_train.py` with `--sim fm --scenario S3 --algo ppo --seed N --timesteps T --reward_mode absclip --device cpu --spawn_jitter 0.1`, the pins of the five matrix metas, as `cpu_r2.py` checks them) with ONE change: the env is `Figure8VelEnv` (`figure8_vel.py`, made by `make_fm_vel_env.py` from the real v6 env, `DIFF_fm_vel.txt`): observation 16 -> 19 dims, `[base 12, relative 3, target_vel 3, distance 1]`, the reference velocity in the world frame and RAW m/s, CrazyFlow's own encoding (maintainer decision 2026-11-14); trajectory, reward, termination and reset are the real env's. `fmvel_hub.py` registers the class and runs the hub's own trainer and evaluator; every run records the variant (`env_variant.json`, and the key `env_variant` in each payload, with the file's sha256 and the observation shape, dtype and space of the env the hub actually BUILT, checked at every build; the contract hash still certifies the matrix plant because `figure8_vel.py` lies outside UAV_ROOT, so this record is the only mark of the variant); the driver refuses a run or a payload without them.
Checkpoints scored: `final_model.zip` (**decides**) and `best_eval_model/best_model.zip` (the v5 rule), with the matrix evaluator (hub `ablation_eval.py` 4209f20e, the matrix scoring command) in the variant env, 100 episodes, eval seed 900, jitter 0.1.

## Metric
`track_success_rate_gated`, the matrix headline of S3.

## Comparison (the paper's detection rule)
The five new finals against the five stored matrix finals (`data/stored_matrix_final/`, resultsV4 `per_seed.csv`; all 0.0), and the five new bests against the stored v5rule bests (`data/stored_matrix_best/`; all 0.0). Exact two-sided permutation test of the difference of means over all C(10,5) = 252 splits; **detected iff p < 0.05 AND the difference is at least 10 points**. The power check prints first, per rule: against five zeros the smallest reachable p is 2/252 = 0.0079 (all five new values above 0); the judge refuses to read anything if it were not. One seed at 50 with four at 0 gives p = 1.0. Also reported: the paper's own criterion, attained (some seed scores at least 50) and reliable (every seed does), per rule (`rubric_v6.py` ATTAIN = 50).

## Claim rule
- Detected at the final checkpoint AND some seed attains: the paper may say that giving Flightmare's S3 the reference velocity (CrazyFlow's raw encoding, five seeds, 5 M) raises the PPO headline to the stated value and attains the scenario, i.e. the omission accounts for the zero; if the best rule differs it says so.
- Detected but no seed reaches 50: the rise is reported and S3 stays not attained; the omission is not said to explain the zero.
- Attained on some seed but not detected: reported as that; not said to explain.
- Neither: the omission is not shown to explain the zero; the sentence keeps it as an uncontrolled difference.
The two readings ("detected", "attained") are separate and neither stands in for the other. The 5 M budget is the matrix's; no result here speaks for other budgets or for TD3.

## Not decided here
No extra seeds, no longer budget, no other algorithm, no change of threshold, evaluator or checkpoint rule, no second encoding after seeing a score. A run that fails (crash) is reported and re-run once from scratch under the same command only if it produced no `final_model.zip`; both are then listed.

## Operations
`fmvel_run.py` is `cpu_r2.py` with the variant wrapper (made by `make_cpu_variant.py`, `DIFF_fmvel_run.txt`); the cores are named at launch (`--lanes`, required); the host rules are `cpu_r2.py`'s; the order is `smoke`, then `run`; judging on the Mac with `judge_variant.py fmvel`.
