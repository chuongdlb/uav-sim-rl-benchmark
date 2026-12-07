# IsaacLab PPO under two other command interfaces: pre-registration (draft)

**STATUS: DRAFT for the maintainer's review** (then, if wanted, an audit; then the PI's GO). Written 2026-11-24 by runner on branch `il-interface` (worktree `uav-wt-ifc`), before any run of either arm.
It becomes the registered version when the commit that adds its final section lands (the GO commit); from then on it is append-only. Nothing here changes a matrix cell, and nothing is written to `resultsV3/` or
`resultsV4/` by this kit (the fold is a later, separately approved step, in the record layout of `il_wallclock/data/`, section 10). **Nothing has been run for this kit** except the numpy tests on the Mac.

## 1. Question

**Does the command interface move IsaacLab's PPO results under the shared recipe?** In the matrix, IsaacLab is the one stack whose actuation is a body wrench rather than rotor commands, and the matrix row of IsaacLab PPO
is trained on the interface the paper's vehicle contract defines for it: `a = [collective, mx, my, mz]`, a per-axis moment scale matched to the rotor stacks' authority, and a first-order lag of 0.0649 s. Two other interfaces are
trained under the **same recipe, the same budget, the same evaluator and the same scenarios**; only the map from the 4-vector action to the body wrench changes:

* **Arm R (per-rotor).** The action is four rotor commands in [-1, 1]^4, mapped exactly as the rotor-thrust stacks' v6 adapters do (Flightmare, ProjectAirSim): section 3.
* **Arm N (IsaacLab's own wrench).** The mapping IsaacLab's quadcopter task ships (thrust = 1.9 W (a0 + 1)/2, one scalar moment scale 0.01, no actuator lag) on the reference airframe. It breaks the vehicle contract on purpose
  (the shipped moment scale is 400 rad/s^2 on the roll axis against the contract's 60): **its numbers are reported in the supplement only** and are never read as a vehicle-contract result.

Each arm is read beside the matrix row of IsaacLab PPO by the paper's detection rule and the r97 blind-floor attained rule (section 6). The question is the per-scenario one: for which of S1-S8 does a change of interface
move the result, in which direction, and which of those moves the rule can and cannot see.

## 2. What the records show (read before any run)

**The matrix row of IsaacLab PPO** (`resultsV4/arms/il_ppo_128x64_mb256_ortho` for S1-S4 and S6, `resultsV4/arms/task_il_ppo_128x64_mb256_ortho` for S5, S7, S8; final checkpoint; best checkpoint in
`v5rule/per_seed.csv`), seeds 1-5, 100 episodes, eval seed 900, jitter 0.1:

| cell | reward (train and score) | headline | final, seeds 1-5 | mean | seeds >= 50 | contract hash |
|---|---|---|---|---|---|---|
| S1 | `dnorm` | reach_success_rate | 0 / 0 / 0 / 0 / 0 | 0.0 | 0 | `c333949222059afd` |
| S2 | `dnorm` | reach_success_rate | 0 / 0 / 0 / 0 / 0 | 0.0 | 0 | `c674aab2183f16ca` |
| S3 | `absclip` | track_success_rate_gated | 0 / 0 / 0 / 100 / 100 | 40.0 | 2 | `d49ef82cf8762ecf` |
| S4 | course (K_P 80, F 800) | completion_rate | 0 / 100 / 100 / 100 / 100 | 80.0 | 4 | `0b0acb1a3a5098b9` |
| S5 | task (K_P 80, G 200, C 500, c_rem 1, F 800) | task_completion_rate | 62 / 71 / 71 / 78 / 33 | 63.0 | 4 | `c3c24df176d7011d` |
| S6 | course | completion_rate | 34 / 46 / 1 / 43 / 44 | 33.6 | 0 | `010e2dd21b6d1cc7` |
| S7 | task | task_completion_rate | 0 / 0 / 0 / 0 / 0 | 0.0 | 0 | `2f3d1660a997c069` |
| S8 | task | task_completion_rate | 97 / 96 / 97 / 95 / 93 | 95.6 | 5 | `8d3ee729a7edc893` |

The readout reads these rows from the files, not from this table (`if_readout.py --matrix-arms`). **The recipe of that row** (all rows, and of both arms): SB3 PPO, net [256, 256, 128], Tanh, orthogonal
initialisation on, minibatch 256, learning rate 3e-4, gamma 0.99, GAE 0.95, clip 0.2, entropy 0.01, value coefficient 0.5, gradient-norm clip 0.5, 10 epochs, **128 environments x 64 steps = 8,192-transition rollouts, 611 rollouts =
5,005,312 transitions, 195,520 gradient steps, 20 checkpoints**, no reward or observation normalisation, spawn jitter 0.1 in training.

## 3. The two interfaces (code: `il_interface.py`, in the kit's own hub; `~/uav_v6/uav_envs` is not edited)

**How they are selected.** The hub trainer and evaluator are the matrix row's pinned files (task-arm trainer `248f0f5c`, evaluator `0d6a7976`) plus ONE flag, `--interface moment|rotor|native` (default `moment`), added by anchored
insertions (`make_hub.py --diff` prints them; a test checks that every added line sits in the flag or under `if args.interface != "moment":`). With the default **no line of the patch is reached**: `il_interface` is not imported, `meta.json`
gains no key, and the run is the matrix's code path. The flag replaces the name `v6_wrench` in the module of each env class that calls it, before the environment is built (the envs call it as a module-level function; the env's own
first-order wrench filter, `_apply_action` and `set_external_force_and_torque` are unchanged and stay the path of the matrix). The evaluator reads the interface from the run's `meta.json`, as it reads the other overrides, so a policy cannot be
scored under another interface than it was trained under. **Default-path proof** (`if_default_check.py`, in the smoke): on the real env.step the unmodified env is run twice (determinism floor, required at most 1e-6; the manual 240 Hz loop of
the wrench check was bit-identical to itself) and then with the rotor interface installed and driven by the equivalent rotor commands: the state after each of 30 control steps must agree with the matrix interface's within 1e-4.

**Arm R.** u_i = DC mean(a) + DD (a_i - mean(a)), T_i = (W/4)(1 + u_i), with DC = 0.7992 and DD = 0.1004 (the map of the Flightmare and ProjectAirSim v6 adapters, `v6_mode_scale`): equal commands give T/W = 1 + DC a in [0.2008, 1.7992]
(|u_i| <= DC for every command in the cube; a test checks 20,000 random commands) and a full differential gives the contract's alpha (60.42, 53.95, 5.18 rad/s^2: `il.json`, `contract_dd1004`). The four rotors sit at the corners of an X
(body x forward, y left; lever L = ARM_REF/sqrt(2) = 0.0354 m on each axis, as in the vehicle figure) and spin alternately: rotor 1 at (+, +) spin +1, rotor 2 at (-, +) spin -1, rotor 3 at (-, -) spin +1, rotor 4 at (+, -) spin -1
(the figure shows the X; the spin directions are not drawn, and the pattern is a convention a policy can learn either way). The mixer is F_z = sum T_i, tau_x = L sum y_i T_i, tau_y = -L sum x_i T_i, tau_z = KAPPA_REF sum s_i T_i
(KAPPA_REF 0.00594). **The first-order lag per rotor (tau 0.0649 s at 240 Hz) is applied by the env's own wrench filter**: the mixer is linear and all four rotors share tau, so lag-then-mix and mix-then-lag are the same map (a test proves it to
1e-12 from the hover trim), and the hover trim (every rotor at W/4) is the env's trim. The two interfaces are the same linear map before the per-rotor clamp (`equivalent_moment_action`, a test); what differs is the basis of the action
(four rotor commands against collective plus three moments) and the clamp (a rotor at its limit against a command at its limit). **That is the interface question this arm asks, and no more.**

**Arm N.** thrust = 1.9 W (a0 + 1)/2, moment = 0.01 a[1:4] with one scalar, no lag (the env's filter coefficient is set to zero after construction), reference mass and inertia kept: hover is at a0 = 0.053, T/W spans 0 to 1.9, alpha is
400 / 357 / 204 rad/s^2 on x / y / z. The wrench check records these (section 4).

## 4. Gates (fixed before any run)

**The wrench check, `if_wrench_check.py`** (the il_wrench_check.py of commit `6f576ffa`, a byte copy in the hub, on each arm's interface; one Kit process per arm in the smoke; arm R's commands are the equivalent per-rotor commands: a collective is four
equal rotor commands, a full roll/pitch/yaw differential the sign pattern of the mixer). **Arm R is gated** (a FAIL stops the arm before any training run: `if_launch.sh` refuses without a `wrench_R VERDICT PASS` in the smoke stamp):
C0 versions (isaacsim 6.0.1.0, isaaclab 6.1.14) and provenance recorded; C1 mass and J read back within 0.1%, T/W at a = 0, +1, -1 from the achieved vertical acceleration of a level drone at rest 1.0000 / 1.7992 / 0.2008 within 0.002,
**alpha_x, alpha_y, alpha_z within 5% of the contract targets with the least-squares slope of the body rate over 96 steps (the window starts at step 132 = 0.55 s = 8.5 tau after the step and ends at step 228) at amplitude 0.02 of the full
differential (0.10 for yaw)**; C2 the linear acceleration with gravity added back lies within 2 degrees of the body z axis at roll 30, pitch 30, roll 60; C3 collective alone gives an angular acceleration below 1% of each axis's alpha;
C4 a pure torque gives an angular acceleration within 3 degrees of the commanded body axis in four cases (three of them at attitudes where the body axis is 30 degrees from the world axis); C5 the delivered wrench follows a first-order step with
tau 0.0649 s within 5%; H1 the manual 240 Hz stepping equals `env.step` (below 1e-5). **The 96-step slope estimator is registered here because run 4 of the il_wrench_check showed the 24-step endpoint estimator to depend on the phase of a deterministic
20 Hz roll/pitch rate oscillation (alpha_x 55.8 to 61.2 as the window start moved; the slope over the same 24 steps gave 60.44, over 96 steps 58.2 (-3.7%) on x and 53.2 (-1.3%) on y); the tolerance is the il_wrench_check's, 5%.** If arm R lands between 4% and 5%
low it is reported as measured; nothing is tuned. **Arm N is recorded, never gated**: the same measurements (T/W at a0 = -1, 0, +1; alpha per axis; the lag fit) are stored with the contract targets beside them, with amplitudes small enough for 400 rad/s^2.
The wrench checks of both arms are written to the smoke stamp and become part of the record (`data/smoke/`).

**The smoke** (`if_smoke.sh`): phase 0 the two wrench checks and the default-path proof; phase 1 both arms, all eight scenarios, 163,840 transitions each (20 rollouts, 20 checkpoints), scored (final and best, 5 episodes) through the pool's own scripts, the four lanes at
the same time (arm N on card 0, arm R on card 1, two lanes each); phase 2 the freeze + resume drill on the real library. SMOKE_PASS requires every record and payload accepted, the arm R wrench check PASS, the default-path proof PASS, a projected full run
(5,000,000 / the steady throughput) within 80% of the 5 h wall limit for every scenario and arm, the peak card memory of each card below 14,000 MiB, and the four jobs seen overlapping. It stamps the hub sha, N, the budget, both ETAs and both wrench verdicts;
`if_launch.sh` refuses when any differs.

## 5. Training and scoring

**Runs.** Seeds 1-5, S1-S8, **40 runs per arm, 80 in all**, named `il_<S>_ppo_s<seed>_r` (arm R) and `_n` (arm N), trained with the hub trainer for all eight scenarios (rewards as the matrix: `dnorm` S1 S2, `absclip` S3, course S4 S6 with K_P 80, F 800,
15 obstacles on S6, task S5 S7 S8: the same flags as `il_wallclock`, a test compares them with the matrix launcher's own), `--num_envs 128 --n_steps 64 --batch_size 256 --ortho_init --spawn_jitter 0.1 --timesteps 5000000`, plus `--interface rotor|native`.
Plant `~/uav_v6`, interpreter `~/source/il6-venv` (IsaacSim 6.0.1.0, IsaacLab 6.1.14, SB3 2.9.0); the contract hash of every meta and payload is the matrix cell's, and the record checker (`if_check.py`) refuses any other, and checks
the interface, its lag coefficient, its parameters and the shas of the hub trainer and `il_interface.py` in every meta, and the interface in every payload. Scoring exactly as the matrix: 100 episodes, eval seed 900, spawn jitter 0.1, **final checkpoint
decides**, the best checkpoint (the 20 periodic checkpoints plus final screened by mean return, then a fresh 100-episode rollout: the v5rule screen) is reported beside. The headline per scenario is the matrix row's. There is **no wall-clock target and
no budget tuning**: the budget is the matrix's.

## 6. Readout and reading (`if_readout.py --arm R|N`; nothing chooses a wording after seeing a number)

For each arm, scenario and rule: the five per-seed headlines beside the matrix row's, five-seed means and standard deviations, the number of seeds at or above 50 (k/5), whether the scenario is **attained** and **reliable under the paper's rule of r97**, and
**the paper's detection rule of the arm against the matrix cell**: two-sided exact permutation test over the 5 + 5 scores (252 splits), DETECTED iff p < 0.05 and |difference of means| >= 10 points; the class is DETECTED_HIGHER / DETECTED_LOWER / NOT_DETECTED /
INCOMPLETE (a seed lacks an accepted payload, or the record checks reject a run or payload). Then the attained counts of the arm and of the matrix row. **"Attained" is the paper's rule of r97:** some seed at or above 50 and, on S5 and S6, the five-seed mean at the same
checkpoint at least 10 points above IsaacLab's blind floor (S5 37, S6 20; `blind_floor.py` and `tables/pid_r2.json` are byte copies of the paper's module and record); "reliable" is every seed at or above 50 and the same condition. The final checkpoint decides; the best is reported.
**NOT_DETECTED is not equality.**

**What the rule can see, given the matrix cell (5 seeds each side; the readout prints it per scenario, for each arm):** S1, S2, S7 (all 0): HIGHER only; with 0/100 arm scores only an arm with 4 or 5 of 5 seeds at 100, with intermediate scores any arm whose seeds are above 0 on at least four of five and whose mean is at least 10 points higher (e.g. 10, 20, 30, 40, 0 against five zeros: p 0.048, +20, DETECTED with no seed at 50); S3 (0, 0, 0, 100, 100): nothing either way, at 0/100 scores and at every score of a 10-point grid (vacuous); S4 (0, 100 x 4): LOWER only (HIGHER is impossible at any scores), with 0/100 arm scores only if all five arm seeds are 0, with intermediate scores a very low arm is detected too (e.g. 0, 0, 0, 0, 99: p 0.048, -60); S5 and S6 (continuous): a shift of about 28 points either way (S5 best checkpoint 24); S8 (93-97): LOWER only (nothing above). **The attained count can therefore only gain on S1, S2, S6, S7 and only lose on S3, S4, S5, S8** (a cell the matrix attains cannot gain, one it does not cannot lose); the readout prints this line. (The readout prints this per scenario for each arm.)

**What a 0/100 cell means here.** Arm N is expected to be flown poorly (a moment authority 6.6 times the contract's on roll; no lag): if it scores 0 on every scenario the rule reads NOT_DETECTED on S1, S2, S7 (the matrix is 0 there too) and
DETECTED_LOWER only where the matrix cell is high enough for the permutation test to see a drop (S4, S5, S8; S3 never: the matrix's 0/0/0/100/100 makes every outcome vacuous). **A 0 under arm N is not evidence about the vehicle contract**, and the reading says
so: it is a statement about what a wrench interface with IsaacLab's shipped constants does under this recipe. For arm R the same arithmetic applies.

**What is not claimed.** That arm R changes the plant: its map is a linear reparameterization of the same plant (it changes the action box and couples the per-rotor limits across axes), so an R effect is an action-parameterization effect, not a rotor-physics one. That an interface effect found here transfers to other recipes, libraries or budgets (one recipe, not tuned); that arm R is "the" per-rotor interface (the layout and spin signs are a convention, section 3); that arm N is a fair vehicle (it is not,
by design); that the cards are the same as the matrix row's (its cells were trained on the host_A cards recorded in each meta; both arms' lanes use both of host_A's cards, one arm per card); any statement about TD3 or other stacks. The arms are read **separately** against the
matrix row; no contrast between the two arms is registered (each differs from the matrix by one change, the arms differ from each other by two things, the interface and the card).

## 7. Lanes, hours and ETA (host_A, both cards free; the guard unchanged)

**Both arms in parallel, one per card** (the PI, via the maintainer, 2026-11-24): arm N on card 0 (lanes `n0a`, `n0b`), arm R on card 1 (`r1a`, `r1b`), two lanes per card as the il_wallclock kit (CPUs a P-core pair plus two E-cores each, within the 8-27 grant; the
lane lists are in `if_env.sh` and overridable by `IF_<LANE>_CPUS` if another project holds some of those CPUs). One pool per arm (`if_launch.sh run R|N`), seed-major queue (all eight scenarios of seed 1, then seed 2, ...), each run trained and then scored (final, best)
before the lane takes the next. **ETA (an estimate; the smoke stamps the real one, and nothing here is a measurement of this kit).** The matrix row's median IsaacLab PPO run is 0.271 h (main.tex rubric table, "median operational hours per run"; 5 M transitions at 128 environments). At 128 environments
the il_wallclock design measured the cost per transition as about 200 us, mostly collection, against 60 us for the update; with two lanes per card the card is shared and a lane runs slower than solo (at 4,096 environments one lane alone on a card was 1.8 times faster than with two; the factor at
128 environments is not measured and is probably smaller). Taking 0.27 h as the solo figure and a slowdown of 1 to 1.8 times, a run trains in 0.27-0.5 h; scoring (final and best, 100 episodes each) took about 9 minutes per run in the il_wallclock records (S5, IMU job): about 0.45-0.65 h per run per lane,
**20 runs per lane, about 9-13 h per arm, both arms at once, plus the smoke (about 40 minutes with the two wrench checks and the drill)**. The training guard stays as it is: a lane waits (never kills) while
the package is at 96 C, MemAvailable is below 16 GiB, its card has a foreign compute process or less than 6 GiB free, or anything foreign is pinned to or 10% busy on its CPUs. **If another project holds card 0 or CPUs of the grant when the launch is due, arm N's lanes wait and arm R runs alone; the ETA of the arm that waits moves by the wait.**

## 8. Failure and stop rules

As the il_wallclock kit (the scripts are its scripts): a training that fails the record check is not re-run (the partial run is moved aside, `STOP_<lane>`, that lane ends, the other lanes go on, the maintainer decides) except one startup hang (the empty run moved aside and
started once more from step 0); an evaluation that fails or is rejected is set aside and re-run once, a second failure writes `STOP_<lane>`; one resume from the last periodic checkpoint after a mid-run freeze is ON at launch (marked `RESUMED`, named in the readout, the
resumed record checked exactly); the mid-run freeze watchdog (log unchanged 1,800 s with flat CPU ticks) terminates only the frozen job's own recorded group. Stop only on the PI's word, by `if_stop.sh new|dry|now`, by recorded process groups, never by pattern.
Training is judged by its record whatever its exit code; an evaluation counts only with exit code 0 and an accepted payload.

## 9. Files

`il_interface.py` (the two maps and the hook), `make_hub.py` + `hub/` (the pinned sources, the patched trainer and evaluator, `il_interface.py`, `il_wrench_check.py` as a byte copy, `if_wrench_check.py`, `if_default_check.py`), `if_env.sh` (the one place of paths, lanes, arms,
recipe, thresholds), `if_proofs.sh`, `if_smoke.sh`, `if_wrench.sh`, `if_default_check.sh`, `if_launch.sh`, `if_worker.sh`, `if_score.sh`, `if_drill.sh`, `if_stop.sh`, `if_check.py`, `if_readout.py`, `if_tp_report.py`, `if_pull.sh` (the record pull),
`ilmu_gpu_check.py` and `b2_host_check.py` and `blind_floor.py` (byte copies), `tables/`, `testdata/`, `README.md`, tests `test_il_interface.py`, `test_if_kit.py`, `test_if_shell.py`. Deploy: `~/ifc/{hub,kit}` on host_A (`README.md`).

## 10. Record layout (for the fold into resultsV4, as `il_wallclock/data/`)

`data/`: `eval/*.json` (final and best of every run, 160 payloads), `runs/<run>/meta.json` (no checkpoints), `pool/` (both arms' pool logs and claim lists), `smoke/` (the stamp, the two wrench checks, the default-path proof, the projection),
`readout_R.txt`, `readout_N.txt`, and the sha256 list of the payloads. Checkpoints stay on host_A and in the Mac pull directory; they are not committed. The folded arms are named `il_ppo_interface_rotor` and `il_ppo_interface_native` (the maintainer's choice).

## 11. What the maintainer is asked

1. The mixer convention of arm R (X layout, spin +1 -1 +1 -1, the clamp per rotor) and that the per-rotor lag is realised by the env's wrench filter (a proof by test, section 3), or an explicit per-rotor filter in the hub.
2. The arm R gate (section 4) and the 96-step slope estimator registered before any run.
3. That arm N is supplement-only and read separately, with the 0/100 text of section 6.
4. The ETA (section 7) and the CPU grant if another project holds CPUs 8-27.
