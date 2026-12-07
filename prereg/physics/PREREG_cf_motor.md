# cf_motor pre-registration: CrazyFlow PPO commanded per rotor instead of through its attitude controller

**STATUS: REGISTERED.** Written 2026-10-23 by the authors; audited by an independent auditor (GO-with-fixes on
d709785b, every required and optional fix applied as quoted, section 12). This is the registered version: its commit time is the
registration time, and it was committed before any cf_motor flight, pre-check, training step or score. Later changes are appended
as amendments; no line above an amendment heading is edited after registration.

## 1. Why

A blind referee (review r31, concern M1 and question 2) noted that CrazyFlow is the only one of the five stacks commanded through
attitude setpoints: the policy's four numbers become [collective thrust, roll, pitch, yaw] setpoints that crazyflow's own Mellinger
controller tracks. The other four stacks take motor speeds (gym-pybullet), rotor thrusts (Flightmare, ProjectAirSim) or a body
wrench (IsaacLab). crazyflow also exposes rotor-level commands (supplement Table S12: "per-motor thrust setpoints"). The referee
suspects that the inner attitude loop explains CrazyFlow's strong PPO results on S3 (figure-8 tracking, 100), S4 (gate course
completion, 82) and S8 (pursuit catch, 75.2), and notes that the vehicle contract's angular-authority target is not met on the
attitude path. The PI chose to run a motor-level arm (2026-10-23).

## 2. Hypothesis

Commanding CrazyFlow per rotor, through the same mode-scaled thrust band the rotor stacks use (section 3), instead of through its
attitude-setpoint interface, changes CrazyFlow's PPO headline on at least one of S3, S4 and S8 by the paper's detection rule
(section 6). Two-sided: a detected change up or down counts, and a supported verdict always names its direction (section 6.1).
The referee's reading predicts a fall.

Known before registration, and not a prediction: ProjectAirSim, whose environments are a port of CrazyFlow's and which is commanded
per rotor through the same band, scored PPO S3 100, S4 100 (course completion) and S8 71.2 (resultsV3/arms/pas_ppo,
pas_course_f800_ppo). That shows the band is learnable on those tasks on another simulator; it does not say what CrazyFlow does.

## 3. The interface

**Chosen: crazyflow 0.3.2 `Control.rotor_vel`.** crazyflow 0.3.2 offers four control modes (`crazyflow/control/core.py`): `state`,
`attitude` (the matrix's), `force_torque` ([collective force, three body torques], turned into rotor speeds by the library's own
force-torque-to-rotor mixer) and `rotor_vel` (four rotor speeds in RPM; `build_control_fns` adds no controller stage, the command
goes straight to the rotor dynamics). `rotor_vel` is the closest to how gym-pybullet (motor speeds), Flightmare and ProjectAirSim
(rotor thrusts) are commanded, and it lets the policy's four numbers mean what they mean on those stacks: one number per rotor.
`force_torque` would be IsaacLab's body-wrench semantics with a library mixer in between; it is not chosen.

**The map** (`training/common/cf_motor.py`), the v6 mode-scaled band of `projectairsim_envs/v6_actuation.v6_mode_scale`:

    a in [-1, 1]^4 (clipped),  c = mean(a),  u_i = 0.7992 c + 0.1004 (a_i - c),  thrust_i = (1 + u_i) W/4,

with W = m |g| read off the live sim, and each thrust turned into a rotor-speed command by inverting crazyflow's own thrust curve
(the formula of `crazyflow.control.transform.motor_force2rotor_vel`, the function the attitude path's mixer calls). |u_i| <= 0.7992,
so every rotor thrust lies in [0.0214, 0.1914] N, inside the [0.0214, 0.2] N the attitude path clips to; nothing clips. The command
is held for 16 physics steps (480 Hz physics, 30 Hz control), as the attitude setpoint is.

**How it is applied.** `--physics_variant cf_motor` (the hub's existing variant flag, so the evaluator's meta check, the record
checks and the fold refuse a mismatch exactly as for B2; it is an action-interface change, not a physics change). After the scenario
env is built, the hub rebuilds its crazyflow Sim with the old Sim's constructor arguments except `control=Control.rotor_vel`,
carries over every other block of the old Sim's data (states, state derivatives, params, core, plugins; working data and reset default), binds a step that replaces
only the actuation lines of `CrazyFlowBaseEnv.step` (the attitude remap and `attitude_control` become `rotor_vel_control` of the
mapped speeds; the step count, observation, reward, termination, truncation and info calls follow in the same order), and reads
the result back off the live env (`cf_motor.motor_applied`): rotor_vel control on first_principles dynamics, the motor step bound,
the loaded `crazyflow_envs.v6_actuation` band equal to the map's, the recorded weight equal to the live sim's. The same builder
(`build_env` -> `make_env`) makes the training envs, the training evaluation env (best-model rule) and the scoring env.

**What does not change.** Mass, inertia, thrust and torque curves, rotor dynamics (`rotor_dyn_coef`: the motor lag is the plant's
own, identical on both interfaces; nothing is added), mixer, linear drag, integrator, 480 Hz / 30 Hz, observation, reward,
termination, spawn and spawn jitter, episode length, PPO recipe, budget, seeds, evaluation, scoring code. No plant file changes,
so the contract hash stays the matrix's `9f074e60cb2508ea`; the interface is recorded beside the hash, in every meta and payload,
as `plant_library.airframe.action_interface` read off the live env (absent on any base record).

**At a uniform action the two interfaces command the same rotors.** a_i = c gives (1 + 0.7992 c) W/4 per rotor, which is what the
attitude path commands at collective c with a level setpoint (base_env maps channel 0 linearly onto [0.2008 W, 1.7992 W]). The
collective channel is therefore the same; what differs is the lateral and yaw channel: a tracked attitude setpoint against a direct
rotor differential. The pre-check measures this (M3).

**Expected contract numbers** (computed on the Mac from the crazyflow 0.3.2 cf21B_500 parameters in the wheel; crazyflow cannot run
on this Mac, jax >= 0.7 has no Intel-macOS wheel, so nothing was flown locally): T/W 0.2008 (floor), 1.0000 (hover), 1.7992
(ceiling) on both interfaces; angular acceleration at full differential on the motor interface x 60.42, y 53.95, z 5.10 rad/s^2
against contract targets 60.42, 53.95, 5.18 (z is 1.5% low: the plant's torque-to-thrust slope at hover is 0.005852 m against the
contract's 0.005939); rotor time to 63.2% of a +-0.25 collective step 0.058 s up and 0.0625 s down (Euler at 480 Hz; M5's own
estimator, see section 5 M5 for how it relates to the contract's 0.0649 s and the paper's 0.054 / 0.072 s); hover 15,896 RPM, floor 7,327 RPM, ceiling 21,199 RPM. On the attitude path the angular authority is a tracked setpoint and
stays reported, not gated, as in the paper.

A wiring check, not a measurement: `contract_cf_motor.run` was executed end to end on the Mac against the v6 `crazyflow_envs` plant
files and a hand-written numpy port of the crazyflow 0.3.2 code path (first_principles dynamics, Euler, the Mellinger attitude and
force-torque stages, `rotor_vel`; scratch only, not in the repository, not deployed). On the port M1-M5 passed with hover 1.0000,
ceiling 1.7992, floor 0.2008 on both arms, motor alpha 60.37 / 53.90 / 5.10 rad/s^2 (linear to 0.04%), rotor time 0.0583 s up and
0.0625 s down on both arms, and attitude-path peaks 59.9 / 60.8 / 37.9 rad/s^2 (the yaw peak at about seven times its target, as
the paper reports for the library); M6 and M7 failed only on what a port cannot have (the crazyflow wheel RECORD and the non-cf
plant data files the hash digests). These are a port's numbers; the library's are G1's.

**If the contract cannot be met at motor level, the arm stops** and the pre-check numbers are the finding (section 8). That is G1.

## 4. Design

- **One arm, against the matrix runs.** Arm `cf_motor`. Scenarios S3, S4, S8. Seeds 1-5. 15 runs. The comparator is the
  matrix's CrazyFlow PPO cells as the paper reports them: S3 `resultsV3/per_seed.csv` cell cf_S3_ppo (final 100 x 5; best 100 x 5),
  S8 the same table's cf_S8_ppo (final 77, 81, 76, 72, 70 = 75.2; best 69, 73, 76, 73, 63 = 70.8), S4 the course arm
  `resultsV3/arms/course_f800_ppo` cf_S4_ppo, completion under the course reward (final 90, 100, 20, 100, 100 = 82.0; best 100 x 5);
  the best-rule values from each table's `v5rule/per_seed.csv`. No base arm is trained.
- **Why one arm is valid here, and B2's design was paired.** B2 (PREREG.md A2.3) trained a base arm because no full-length replay of
  a matrix CrazyFlow PPO run under the current harness existed and B1's cross-host replay had failed. B2 then produced that replay:
  all 20 as-shipped runs, which include S3, S4 and S8 seeds 1-5, repeat the matrix runs bit for bit (`evaluations.npz`, all 333
  points, and `policy.pth` in both zips, against `v6_pilot_b`, `v6_stage9`, `v6_stage10` and `course_arm/arm`; PREREG.md A2.13), on
  host_A, pinned E-cores 20-27, interpreter `~/uav/cf032-venv`, tree `~/uav_physb2` at 9ef8561c, the same process environment as here.
  The matrix runs themselves ran unpinned on P- and E-cores and were still repeated on pinned E-cores. So a base arm trained in this
  kit would, by that evidence, repeat the comparator's numbers; training it would spend 15 runs to re-derive known values. What
  B2 did not cover is this kit's tree (it adds `cf_motor.py` and the switch to the hub). G3 (section 5) closes that on the E-cores:
  a base smoke in this tree must repeat the matrix runs' first two evaluation points on S3, S4 and S8 on an E-core. The P-cores,
  which B2 never repeated on full-length, are not used under this design (audit 2026-10-23, R1).
- **Recipe, identical to the matrix cells.** crazyflow 0.3.2, `--sim cf --algo ppo`, 5,000,000 steps, 4 envs x 2048 steps, minibatch
  256, `--device cpu`, spawn jitter 0.1, evaluation every 15,000 steps (hub defaults), reward `absclip` on S3 and S8, `course` with
  K_P 80, G 200, C 500, c_rem 1, F 800 on S4. Headline: S3 Track (gated), S4 design completion under the course reward, S8 Catch.
  Scoring: `training/common/ablation_eval.py`, 100 episodes, eval seed 900, spawn jitter 0.1, `--physics_variant cf_motor`, both
  checkpoint rules (`cfm/score_cfm.sh`); every payload judged when written (`cfm/cfm_record_check.py`).
- **Host and execution.** host_A (i7-14700K). CPUs: an explicit list `CFM_CPUS`. CPUs 20-27 (E-cores, the class B2
  repeated full-length) only; under one_arm a P-core is never used. The GO names CFM_CPUS="20 21 22 23 24 25 26 27". (the PI's grant
  is 8-13 and 20-27; 0-7, 14-19 and both GPUs belong to other work; the TD3 diagnostic kit takes 8-13.) The scripts refuse an empty
  list, a CPU outside the grant, a duplicate; the pre-check keeps only class E as replayed under one_arm and fails if E does not
  replay; the launcher refuses any non-E CPU under one_arm, and the fold refuses a run whose pool-log START line names one. One run per CPU (`taskset`), `nice 10`. Process
  environment `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, `OMP_PROC_BIND=false`, `JAX_PLATFORMS=cpu`,
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `SCIPY_ARRAY_API=1`, `PYTHONDONTWRITEBYTECODE=1`, `UAV_ROOT` the tree. Interpreter
  `~/uav/cf032-venv/bin/python`. Tree `~/uav_cfmotor`: the git archive of the GO commit (`cfm/DEPLOY_FILES`) plus the 23 plant files
  the stamp digests, copied from `~/uav_v6` and checked against `b2/plant_9f074e60.sha256`. Work dir `~/cf_motor`. Neither touches
  `~/uav_physb2` or `~/cf_drag_b2`. Run names `cf_S{S}_ppo_s{seed}_cf_motor_host_A`. Occupancy guard and heat rule as B2 (A2.12): the
  pre-check and the launcher refuse if any user process is pinned onto a listed CPU or any listed CPU is >= 10% busy over 5 s;
  before each run a worker waits while the package is at 96 C or above (unreadable counts as hot) or MemAvailable is under 16 GiB,
  and never kills. Stop only by the recorded process group or session (`pool.pgid`, `pool.sid`, `precheck.sid`), never by pattern.

## 5. Pre-check (`cfm/cfm_precheck.sh`; no 5 M run starts without `PRECHECK_PASS`)

Gates in order; the first failure writes `PRECHECK_FAIL` and stops the arm.

- **G0 host and tree.** CPU model i7-14700K; the code tree equal to its manifest; the 23 plant files equal to the pins; no other
  `.py/.urdf/.yaml/.toml/.so` in the tree; the interpreter's crazyflow is 0.3.2; every listed CPU inside the grant, of a known class
  (P or E from `/sys/devices/cpu_core/cpus` and `cpu_atom/cpus`) and free. The tree digest goes into `PRECHECK_PASS`; the launcher
  refuses a tree that differs from it.
- **G1 contract re-measure on both interfaces** (`cfm/contract_cf_motor.py`, StaticWaypointEnv at 3.0 m as `experiments/v6_contract.py`
  builds it, the motor arm applied by the hub's own function):
  - M1 every leaf of Sim.data and Sim.default_data except the control block (states, state derivatives, params, core, plugins;
    >= 20 leaves) bit-identical between the arms; drone, dynamics, integrator, frequency, device, world and drone counts equal; control blocks
    `attitude` and `rotor_vel`;
  - M2 the motor read-back (`motor_applied`), the weight within 1e-6 relative of 0.04338 x 9.81, the attitude path refused by the
    motor sim; the base sim on `attitude` with no motor record;
  - M3 from one reset state, one control step with base [c, 0, 0, 0] and motor [c, c, c, c] for c in {-1, -0.5, 0, 0.5, 1}: rotor
    command and rotor speed equal to 1e-4 relative, vertical speed to 1e-4 m/s + 1e-3 relative, height to 1e-5 m, body rates within
    1e-4 rad/s of zero on both; the motor command equal to the library's `motor_force2rotor_vel` of (1 + 0.7992 c) W/4 to 1e-5;
  - M4 `v6_contract.run` on both: base with the setpoint semantics the matrix was measured with, motor with the rotor semantics of
    the rotor stacks; both pass Gate 3; hover, ceiling, floor equal between the arms to 1e-3; on the motor arm each of alpha x, y, z
    excited by exactly one probe pattern, within 10% of its target and linear (< 2%);
  - M5 rotor time to 63.2% of a +-0.25 collective step at 480 Hz through each arm's own sim: the arms within one physics step of
    each other in both directions, the motor arm in [0.045, 0.085] s. The [0.045, 0.085] s window is a sanity bound set here, not
    a contract tolerance; the paper holds CrazyFlow's rotor lag as a disclosed exception (stab:harness note b), unchanged on this
    arm. M5's estimator (63.2% of a +-0.25 thrust step at 480 Hz) differs from the one behind the paper's 0.054/0.072 s; no paper
    sentence quotes M5 until the two are reconciled;
  - M6 the hub's `build_env` for S3, S4, S8 on both arms: contract hash `9f074e60cb2508ea` on all six, the reset observation
    bit-identical between the arms per scenario, a clean plant_library record on all six with `action_interface` rotor_vel on the
    motor three and absent on the base three;
  - M7 crazyflow 0.3.2 with a clean wheel RECORD, params.toml sha256 c3f4d299..., every `crazyflow_envs` module and `cf_motor` loaded
    from the tree.
  G1 passes iff M1-M7 all pass.
- **G2 smoke.** cf_motor, S3 / S4 / S8 seed 1, 32,768 steps each, a 5-episode score of each final model; every meta and payload must
  carry cf_motor, contract `9f074e60cb2508ea`, the tree as uav_root, a clean library record, the contract airframe, the shipped
  drag, and the rotor_vel action interface read off the live env.
- **G3 replay** (gating under the registered design). Base, S3 / S4 / S8 seed 1, 32,768 steps, on the first listed CPU of each class
  the list holds; the first two evaluation points (`timesteps`, `results`, `ep_lengths` at 15,000 and 30,000 steps) must equal the
  matrix runs' exactly (`cfm/replay_ref.json`, built from `~/v6_pilot_b/cf_S3_ppo_s1`, `~/course_arm/arm/cf_S4_ppo_s1`,
  `~/v6_stage9/cf_S8_ppo_s1`, each sha-pinned; B2's as-shipped seed-1 runs give IDENTICAL against it and B2's drag-off S3 run gives
  DIFFERENT, so the two points discriminate). A class counts as replayed only if all three scenarios repeat. Under one_arm only class
  E counts: E must replay or the pre-check fails (`G3 class E did not replay`), and section 6.2 applies; a P replay, if a P-core was
  listed, is recorded only. The launcher runs only on E under one_arm, and the fold refuses a run trained on another class (from the
  START lines of every pool log, the moved-aside ones included).
- **A failed pre-check is kept and reported; a second attempt needs a GO and is reported with the first.** The pre-check refuses to
  start while a `PRECHECK_FAIL` or a smoke directory from an earlier attempt sits in `precheck/`; the earlier attempt is moved to
  `precheck_failed_<UTC>/` on the GO, never deleted. Test-only environment overrides are printed into `PRECHECK_PASS`
  (`test_overrides`), and the pre-check and the launcher refuse if any is set on the real host_A.
- **Recorded, never gating:** a second cf_motor S3 smoke (if its `evaluations.npz` is byte-identical to the first, a restart from step
  0 is expected to repeat the run; if not, a restarted run is a new draw and is reported as one); the smokes' steps/s per CPU.
- **No scripted-flight gate.** B1/B2's G2 asked whether a physics variant moves a flown path enough to be worth training. An interface
  change does not pose that question: it removes the closed attitude loop by construction, and what it keeps and what it changes are
  measured directly (M3 the collective channel identical, M4 the lateral authority on the contract target, M5 the same rotor lag).

## 6. The rule

### 6.1 Rule and verdict (unchanged from the paper and the physics tests)

`cf_motor_stats.py`, which imports `physics_stats.perm_p` and `classify`: per scenario, the five cf_motor
per-seed headlines against the comparator's five; two-sided exact permutation test of the difference in means over all 252 splits;
**detected iff p < 0.05 and |mean difference| >= 10 points**; otherwise both at floor (both means <= 5), both high (both >= 90) or
undecided. The difference is stated as per rotor minus attitude. **The final model decides**; the same test on the best model kept
during training is reported beside it and never changes the verdict. **Supported** if at least one of S3, S4, S8 is detected, and labelled by the sign of the
difference in the detected cells: **supported (fall)** if every detected cell fell, **supported (rise)** if every one rose,
**supported (mixed)** otherwise; **not supported** if none is detected. There is no S1 control in this arm (section 9). Before reading, the statistic checks that B2's
as-shipped S3/S4/S8 values equal the comparator's seed for seed under both rules (the tables' own record of the repeat) and refuses
otherwise. No multiplicity correction; the rule is descriptive, as in the paper.

### 6.2 Fallback: paired design (pre-registered; trigger, criterion, combination)

- **Trigger**, evaluated before any 5 M run: the one_arm pre-check fails G3 on class E (the E-cores do not replay the matrix runs),
  or G3 cannot be run.
- **Response:** after a GO naming it, a fresh pre-check with `CFM_DESIGN=paired` (G0-G2 as above; G3 recorded, not gating), and the
  launcher queues 30 runs: the 15 cf_motor runs and the 15 matching `base` runs (the attitude interface, `--physics_variant base`) in
  the same tree, on the same CPU list, the two runs of a (scenario, seed) pair adjacent.
- **Criterion:** section 6.1's rule with the fold's own base arm as the comparator, B2's design. The matrix cells are then shown beside
  it as a description only; no test is run against them.
- **Combination:** none. The paired reading replaces the one-arm reading entirely; the two are never pooled or chosen between.

### 6.3 What the known comparator already decides (computed 2026-10-23 with the rule above, before any cf_motor number exists)

| scen. | comparator, final | detectable up? | detectable down? | comparator, best | up? | down? |
|---|---|---|---|---|---|---|
| S3 | 100 x 5 | no | yes (e.g. all five <= 90; or four at 0 and one at 100, p 0.048) | 100 x 5 | no | yes |
| S4 | 90 100 20 100 100 (82.0) | no (all five at 100 gives p 0.44) | yes (all five <= 54) | 100 x 5 | no | yes (all five <= 90) |
| S8 | 77 81 76 72 70 (75.2) | yes (all five >= 86) | yes (all five <= 65) | 69 73 76 73 63 (70.8) | yes (>= 81) | yes (<= 60) |

The thresholds in brackets are for five equal cf_motor values; other patterns can cross too (e.g. on S3 four seeds at 0 and one at
100). (`cf_motor_stats.py --reachable-only` prints the reachability from the tables.) So "supported" can only mean a FALL on S3 or S4, and
either direction on S8. S3's comparator sits at the ceiling: there, no detection reads "both high" or "undecided", never "equal".

## 7. Failures and restarts

A run that fails is restarted once from step 0 under its own name (its partial directory moved aside, never resumed from a
checkpoint; `launch_cfm.sh resume-dry`, a GO, then `resume`). A second failure of the same run stops the arm and goes to the PI
(`resume` refuses it in code). No verdict is read with fewer than five seeds per scenario (`cf_motor_stats.py` refuses). A run whose
pre-check self-repeat (section 5) was not byte-identical is reported as a new draw when restarted.

## 8. What goes into the paper under each outcome (the wording of every sentence goes to the PI)

- **G1 fails** (the contract cannot be met per rotor on CrazyFlow, or the switch changed more than the interface): nothing is
  trained; the supplement may state the measured numbers ("commanded per rotor, CrazyFlow's <item> read <value> against the contract's
  <target>, so the motor-level arm was not run"); the PI is told why.
- **G3 triggers 6.2 and no GO follows:** nothing about this arm enters the paper.
- **Supported (fall):** "Commanding CrazyFlow per rotor through the common thrust band, instead of through attitude setpoints, lowered
  the PPO headline on <scenarios> (five seeds against the matrix's five, <diff> points, exact permutation p = <p>); CrazyFlow's
  attitude-setpoint interface contributes to its result there." The cause is named as the action interface (setpoints tracked by
  the library's 480 Hz controller vs per-rotor thrust), not the inner loop alone.
- **Supported (rise):** "Commanding CrazyFlow per rotor through the common thrust band, instead of through attitude setpoints, raised
  the PPO headline on <scenarios> (...); its attitude interface does not account for its result there." Same attribution: the action
  interface (setpoints tracked by the library's 480 Hz controller vs per-rotor thrust).
- **Supported (mixed):** cell by cell, each cell with its own sentence above.
- **Under any supported label:** it may not be said that the interface explains any other stack's result or the ranking, nor that
  another stack would score like CrazyFlow given an attitude loop.
- **Not supported:** "No difference in the PPO headline was detected on S3, S4 or S8 with CrazyFlow commanded per rotor (not
  supported at five seeds per arm)", with each undetected cell's class named (both high, both at floor, undecided). Never "no effect",
  "the interface does not matter" or "equal".
- **Under every outcome:** the best-model reading is reported beside the final-model verdict and does not change it; the motor arm's
  contract numbers (M4, M5) are reported, the angular authority as the largest relative error of M4's three motor-arm angular
  accelerations against their targets (the measured number, not "met"), M5 under the caveat of section 5; the paper's matrix stays as it
  is (this arm is reported beside it and never merged into it); the answer to the referee's question 2 cites this arm.

## 9. Known limits (stated before the run)

- Five seeds per arm: only differences of 10 points or more with near-perfect separation are detectable (smallest p 0.0079), and
  section 6.3 rules out a detected rise on S3 and S4.
- One arm: the comparator was trained months earlier by other launchers, unpinned. Its validity rests on B2's bit-for-bit repeat
  (PREREG.md A2.13) and on G3's two-point replay in this tree on the E-cores, the class B2's 20 full-length repeats ran on. Two points of 333 are a necessary check, not a proof that
  a 5 M base run in this tree would repeat all 333; B2's 20 full-length repeats on E-cores are the evidence for that.
- No S1 control (audit 2026-10-23 recommends none): the interface acts on every scenario, so S1 is not a negative control; at five
  seeds it would detect only a total collapse (five zeros against the matrix's 100/0/100/100/100 gives p 0.048; four zeros and one
  100 gives p 0.21); it would not change any sentence section 8 permits; and ProjectAirSim's per-rotor S1 is bimodal, at 60. A
  detected change says the interface matters for that task, not why.
- The motor arm changes the lateral and yaw command semantics (a setpoint tracked at 480 Hz against a rotor differential held for
  1/30 s). It does not separate the attitude loop's bandwidth from its action parameterization.
- The arm tests CrazyFlow only. It says nothing about the other stacks' interfaces (IsaacLab's body wrench stays the other
  non-rotor interface).
- The contract hash does not see the interface (no plant file changes); the `action_interface` record does, read off the live env,
  and every gate and the fold read that record.

## 10. Timing and what was known

This file and the code it names are committed before any cf_motor flight, training step or score. Known at registration: the
matrix's CrazyFlow PPO values (section 4), B1's and B2's verdicts (not supported, PREREG.md A1.11 and A2.13), ProjectAirSim's
rotor-level PPO values (section 2). The scenarios (S3, S4, S8), seeds and rule were fixed by the PI's request (2026-10-23) and the
paper's rule, not chosen from any cf_motor number (none exists).

## 11. Compute plan

15 runs. Per-run wall time from B2 on pinned E-cores with 8 concurrent CrazyFlow runs (`v6_physics_b2_host_A/pool.log`
and run metas): S3 6.1-6.5 h (about 218 steps/s), S8 5.1-5.2 h (about 270 steps/s), S4 5.0-5.3 h (about 270 steps/s), plus 2-6 min
of scoring per run. The motor step drops the Mellinger stages from the 480 Hz pipeline, so a motor run may be somewhat faster; the
G2 smokes record steps/s per CPU and refine this. Longest scenarios first (S3, S8, S4).

CPUs 20-27 (8 E-cores, the only CPUs under one_arm): about 11.7 h from `run` (S3 x5 and S8 x3 at once, the rest as slots free;
85 run-hours of work, bound 10.6 h). Pre-check about 20-30 min (the three replays run serially on CPU 20, the other jobs round-robin
on 21-27).

## 12. Commits

- `abb1c2a2`: the switch (`training/common/cf_motor.py`, the `cf_motor` variant in `ablation_train.py`, the `action_interface`
  record in `plant_library.py`), with tests.
- `11691ebd`: the kit in `cfm/` (contract re-measure, pre-check, plant build, launcher, worker, scorer, record checks, replay
  reference, runbook), the fold builder and the statistic, with tests.
- `d709785b`: this file as drafted for the audit.
- `037be9e9`: the audit fixes in code (GO-with-fixes on d709785b): R1 E-cores only under one_arm (pre-check keeps class E only and
  fails without it; launcher and fold refuse a non-E CPU), R3 the directional verdict in `cf_motor_stats.py`, R5 a failed pre-check
  kept and a second attempt refused without a GO, R6 every pool log read by the fold; O1, O2, O4, O6 as listed in that commit.
- The audit's text changes to this file (R1 CPUs, R2, R3 hypothesis and section 8 wording, R4 the M5 caveat, R5 the kept-pre-check
  rule, O5 the measured angular-authority error, the S1 reasons in section 9) are in the registering commit.
- **The GO commit for deployment is the commit that adds this registered version** (it contains `abb1c2a2`, `11691ebd`, `d709785b`
  and `037be9e9`). A descendant may be deployed only if it changes no file named in `cfm/DEPLOY_FILES`. The fold builder requires
  the deployed commit to hold this file.

## Amendment 1 (2026-11-12, recorded after the fact): S8 leg retrained on the task reward

Recorded after the retrained S8 leg had run and been read; it changes no rule.
- When the matrix S8 row moved to the task reward (G3 fold, resultsV4), the per-rotor S8 leg was retrained on it,
  seeds 1-5, 5 M transitions, PPO, under the matrix recipe of the task-reward S8 cell, and compared with the matrix's
  task-reward CrazyFlow S8 PPO runs. Design, rule and reading unchanged.
- The registered S8 leg under the earlier reward had already been run and read (final 75.2 against 67.8, -7.4, p 0.071,
  undecided). It is kept in resultsV4/reference and not reported in the paper's tables.
- Retrained leg (resultsV4/arms/task_cf_motor_ppo), final model (decides): matrix 93.4 (93 95 92 94 93) against per
  rotor 92.4 (91 91 92 94 94), -1.0, p 0.373, both high; best model 89.4 against 87.8, p 0.310, undecided. Not
  detected under either reward; the verdict stays **not supported**.
- The per-rotor S8 runs trained on the rented CPU server; the matrix seed-1 S8 run trained on the i7-14700K host.

## Amendment 2 (2026-11-25, before any run of it): the five scenarios the arm did not train

Written by runner on branch `cf-motor-ext` on the PI's word (relayed by the maintainer, 2026-11-25), before a deploy, a pre-check or a run of the new legs. It adds scenarios; **nothing else changes**.
- **What is added:** CrazyFlow PPO commanded per rotor on **S1, S2, S5, S6 and S7**, seeds 1-5 (25 runs), under the arm's interface and the matrix cell's recipe exactly as the first 15 runs: crazyflow 0.3.2 under `Control.rotor_vel`,
  the v6 band (DC 0.7992, DD 0.1004), CPU, 4 environments x 2,048 steps, 5 M transitions, spawn jitter 0.1, EvalCallback every 15,000 steps, 20 checkpoints, one run per E-core of host_A, `nice 10`. **Reward per scenario as the matrix row:**
  S1 and S2 `dnorm`, S6 `course` (K_P 80, G 200, C 500, c_rem 1, F 800), S5 and S7 `task` (the trainer's fixed task constants K_P 80, G 200, C 500, c_rem 1, F 800). Headlines: reach (S1, S2), completion (S6), task completion (S5, S7).
- **Comparator:** the matrix's CrazyFlow PPO rows of the same scenarios (CPU, attitude setpoints, `resultsV4/per_seed.csv`: S1 and S2 `cpu_ppo_4x2048`, S6 `course_f800_cpu_ppo_4x2048`, S5 and S7 `task_cpu_ppo_4x2048`; best model
  from `resultsV4/v5rule/per_seed.csv`), five seeds each. **Rule and verdict: section 6.1 unchanged** (the paper's detection rule, two-sided exact permutation, p < 0.05 and at least 10 points, the final model decides, the best is reported). Each new scenario gets its own class; the "supported / not supported" label of 6.1 stays defined over S3, S4 and S8 and is not recomputed. Together with the first arm's 15 runs (S3, S4 in `arms/cf_motor_ppo`, S8 in `arms/task_cf_motor_ppo`) the per-rotor CrazyFlow row then has all eight scenarios; the eight reads are reported side by side and are not pooled.
- **Design:** `one_arm` (section 4), unchanged. **Kit:** the cf_motor kit, extended only by naming the scenarios: `cfm_env.sh` (reward flags and the evaluation reward of the five scenarios; `CFM_SCENARIOS`, default the first arm's `S3 S8 S4`; `CFM_TAG`
  gives the new deploy tree and work directory their own names `~/uav_cfmotor_ext`, `~/cf_motor_ext`, so the first arm's trees stay as they are; the CPU grant gains the E-cores 16-19, all of host_A being free), `cfm_record_check.py` (rewards, headlines and
  the course / task constants of the new scenarios), `cfm_precheck.sh` (the G2 smokes run on the scenarios named by `CFM_G2_SCEN`), `contract_cf_motor.py` (M6 builds the scenarios named by `CFM_M6_SCEN`), `launch_cfm.sh` (the queue length follows the
  scenario list). The defaults reproduce the first arm. **G1 (the contract on both interfaces, M1-M7) and G3 (the replay of the matrix runs, which tests the CPU class, not a scenario: S3, S4, S8 as before) are unchanged**; G2 becomes the five
  smokes of the new scenarios. A one-arm run is on class E only (section 4).
- **Queue:** longest first, as the first arm: S7, S5, S6, S2, S1, seeds 1-5 within a scenario. Failure and restart rules of section 7 apply unchanged.
- **Timing:** from the pre-check's smokes (steps/s per CPU) and the first arm's measured hours (5.0-6.5 h per run on an E-core); stamped by the launch, not estimated here.
- **Not claimed:** that a per-rotor effect measured on these five scenarios transfers to another stack; that the CPU E-core runs of the extension and the matrix runs (partly other hosts, section 9) differ only by the interface.
