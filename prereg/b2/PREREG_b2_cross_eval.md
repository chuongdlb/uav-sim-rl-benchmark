# B2 pre-registration: zero-shot cross-evaluation of CrazyFlow per-rotor and ProjectAirSim PPO policies under a documented rotor-index map

Written 2026-11-12 after B2 step 1 (live pas plant) and probes (a), (b), (c); edited with the maintainer's amendments of the same day; committed BEFORE any cross-scoring. Nothing below is changed after a cross-scoring result is seen.

## 1. Question
Do PPO policies trained on one stack's env carry over, with no further training, to the other stack's env when the only change the policy sees is a documented relabelling of its four action channels?
Pairs: CrazyFlow per-rotor (`cf_motor` arm, PPO) and ProjectAirSim PPO, S3, S4 and S8, seeds 1-5, both directions. The paper's wording: "zero-shot under the documented rotor-index map".

## 2. What is the same and what is not (measured and read, with the files)
Same, by code (file:line in `RESULT_probe_a.md`):
- observation layout and dimension on S3 (19), S4 (22) and S8 (55): the `_compute_obs` text is identical in `crazyflow_envs/{figure8,gate_racing,dynamic_pursuit}.py` and `projectairsim_envs/...`;
- state helpers: the same ZYX roll-pitch-yaw convention, body-frame angular velocity (crazyflow `sim/data.py:34`; pas `client_shim.py:39-40`), world-frame position and velocity;
- control rate 30 Hz; the action map a in [-1,1]^4 -> per-rotor thrust (1 + DC*mean(a) + DD*(a_i - mean(a)))*W/4 (`cf_motor.py` L44-47 against `projectairsim_envs/v6_actuation.py`); both airframes weigh 43.38 g.
- **The common vehicle contract:** both plants were built to the same contract: the collective band DC = 0.7992 (per-rotor thrust in [(1-DC)W/4, (1+DC)W/4] = [0.0214, 0.1914] N at W = 0.4255 N) and the differential band DD = 0.1004, which gives a FULL-COMMAND angular acceleration of about 60 rad/s^2 on every stack (verified on the live plants by Gate 3). The observed full-command responses agree with that (probe (b) below).
Not the same:
- **Channel -> rotor order** (probe (a), `RESULT_probe_a.md`; B2 step 1, `data/pas_rotor_signs.json`). Measured on both plants with a +60 % kick of one rotor on a hovering drone (signs of body roll, pitch, yaw rate):

  | channel | cf rotor_vel index (measured) | pas actuator (measured) |
  |---|---|---|
  | 0 | (-,-,-) | (-,-,-) |
  | 1 | (-,+,+) | (+,+,-) |
  | 2 | (+,+,-) | (+,-,+) |
  | 3 | (+,-,+) | (-,+,+) |

  The sign triples are the same set on different channels. **pi** (pas channel j -> cf rotor index) = {0 -> 0, 1 -> 2, 2 -> 3, 3 -> 1}, derived from BOTH measurements including yaw; the 4-step and 8-step kicks give the same signs.
  A cf_motor policy's action a (cf order) reaches the pas env as a_pas[j] = a_cf[pi(j)]; a pas policy's action reaches the cf env as a_cf[i] = a_pas[pi^-1(i)].
- **Short-time response (a confound this study cannot remove):** at the same +60 % single-rotor kick over the same 16.7 ms the measured body angular-velocity response differs: pas roll/pitch 0.102 / 0.091 rad/s against cf 0.026 / 0.023 (about 4x larger), pas yaw 0.0087 against cf 0.095 (about 11x smaller).
  The contract equalises the thrust band and the full-command angular acceleration; the kick response at 16.7 ms ADDS rotor lag (the first-order rotor filter of each plant), which the contract does not equalise. Probe (b) (below) measured the full-command response over 0.1 s and found it close (pas/cf about 0.89 on roll and pitch rate, about 0.52 on yaw rate).
  A failure to transfer therefore cannot be told from "policy specific to the actuator layout" by this study alone.
- **Probe (b), the observation under pi** (`data/obs_cf.json`, `obs_pas.json`, `obs_compare.json`; S3 env, no spawn jitter, a one-channel command +1 / 0 / 0 / 0 for 3 control steps, action relabelled by pi): the observation has dimension 19 on both; the signs of obs roll, pitch and angular velocity agree on all four channels under pi (and yaw where it responds); the unmapped comparison disagrees on channels 1, 2 and 3. Card-0 watcher: no contact.

## 3. Pairings (30) and sources (natives from `resultsV4`, final checkpoint)
| scenario | cf_motor policies | pas policies | headline | evaluation reward mode |
|---|---|---|---|---|
| S3 | `resultsV4/arms/cf_motor_ppo` S3 s1-5 | `resultsV4/arms/pas_ppo` S3 s1-5 | gated Track (`track_success_rate_gated`) | absclip |
| S4 | `resultsV4/arms/cf_motor_ppo` S4 s1-5 (course reward, F = 800) | `resultsV4/arms/pas_course_f800_ppo` S4 s1-5 (course reward, F = 800) | course completion (`completion_rate`) | course, F = 800 |
| S8 | `resultsV4/arms/task_cf_motor_ppo` S8 s1-5 | `resultsV4/arms/task_s578_ppo` pas_S8_ppo s1-5 | Catch = `task_completion_rate` | task |
S8 moved to the task reward; the old absclip S8 runs are in `resultsV4/reference/` and are NOT used. 3 scenarios x 5 seeds x 2 directions = 30 cross-scorings; the 30 policies' own native scores (the native payloads of record, `data/policies30.json` gives their sources and checkpoints) are the reference N.
Native means (final checkpoints): cf S3 100.0, cf S4 80.0 (seeds 4/100/96/100/100), cf S8 92.4; pas S3 100.0, pas S4 100.0, pas S8 91.2. All six are at least 50, so all six directions are read.

## 4. Evaluation settings
The standard evaluator of each destination stack, unchanged except for the action relabelling by pi in a cross mode that exists only in this harness path (no effect on any normal run, tested): 100 episodes, eval seed 900, spawn jitter 0.1, the scenario's headline and reward mode of section 3, the final checkpoint.
**VecNormalize (probe (c)):** none of the 30 policies used VecNormalize. Every run directory exists with its `final_model.zip`; none holds any file with "norm" in its name or any .pkl; no `meta.json` has a key with "norm"; the harness hub (`ablation_train.py`, `ablation_eval.py`), the pas training scripts and the cf and pas env code contain no VecNormalize. The policies take raw observations, so nothing is carried to the other plant. (Had any used it, its own frozen statistics would go with it.)

## 5. Identity gate (before any cross-scoring; a failure stops B2)
Each of the 30 policies is scored on its OWN stack through the cross-mode harness path with pi = identity, same settings. The result must equal its native payload of record:
- **cf: exactly** (every stored key equal; CPU evaluation repeats bit for bit on these stacks);
- **pas: |headline of the identity scoring - headline of the payload of record| <= 1 point (one episode) on EVERY run; anything larger stops B2** (maintainer, 2026-11-12). The tolerance is taken from the earlier repeats (E1 pas,): of 78 re-evaluated pas rows, 25 were identical, 50 differed only in continuous fields (mean reward up to 7.05, mean_ep_len up to 9.1 steps, distances up to 0.08 m) and 3 differed by ONE episode in a rate field (the headline moved once, 4 -> 5); the cause is the server-side reset race, about 1 in 400 resets. Other fields of a pas identity scoring are reported, not gated.

## 6. Reading (the maintainer's thresholds), per scenario and direction, over the 5 seeds, final checkpoint
Let X = the mean cross headline, N = the mean native headline of the same five policies, and Z = the larger of the destination env's zero-action and random-policy headlines (the nulls are run on the DESTINATION env itself through the same cross harness and settings: for the pas -> cf direction on the cf_motor env, whose zero action is a per-rotor hover command and not the attitude interface's).
- Read only if N >= 50; otherwise "not read: the native policy does not attain". (All six are >= 50.)
- **Transfer:** X >= 0.5 N AND X >= Z + 10.
- **No transfer:** X < Z + 10.
- **Partial:** anything else.
- Per-seed X and N are reported. The detection rule on X against N (an exact permutation test of the 5 + 5 values, 252 labelings, two-sided p < 0.05, and a mean difference of at least 10 points) is reported beside the reading and does not decide it.
- Overall reading, stated now: transfer in both directions on a scenario supports shared behaviour across the two plants under this map; no transfer in both says the policies are specific to plant dynamics beyond the actuator layout (section 2: rotor lag and the plant response) or to env details; mixed directions are reported as mixed. A failure to transfer does NOT say the map is wrong: the map is fixed by the measurements.

## 7. Not changed after seeing data
pi, the pairing table, the sources, the evaluator settings, the thresholds, the gate. No seed is dropped. A cross-scoring that errors is re-run with the same seed and reported.

## 8. Order of work
The cross-mode harness (pi only in cross mode; tests that every normal run is byte-identical), the audit, the maintainer's GO, the identity gate, then the 30 cross-scorings and the destination nulls (cf side on CPU; pas side with one Blocks server at a time on our cores 20-27 and 0-7, nothing on card 0, the card-0 watcher in log mode).

(Amendment 2026-11-12, before any cross-scoring: the pas identity-gate rule of section 5 is the maintainer's one-line form above; the earlier draft's per-field-family wording is replaced.)
