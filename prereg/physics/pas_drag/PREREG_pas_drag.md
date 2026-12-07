# Part B3 pre-registration: ProjectAirSim's own aerodynamic drag switched on

**STATUS: DRAFT FOR THE MAINTAINER'S AUDIT.** Author: runner (message bus `runner`), 2026-11-17. Nothing is launched before the audit PASS and
a GO commit; the pre-check numbers, once produced, are the finding if they fail the rule.

This is the third leg of part B (`PREREG.md`, B3 row), registered here on its own because the original B3
was conditional and never run.

## 1. Hypothesis

The PPO headline of the ProjectAirSim stack does not move when the aerodynamic drag the engine already models is switched on:
if the matrix flies with per-link drag coefficient 0 and the same airframe flies with ProjectAirSim's own value, and if no
scenario of S3, S4, S8 is detected by the registered rule, then drag is not one of the named terms that the headline depends on.

## 2. Variant

One variant, valid on the ProjectAirSim stack only: `--physics_variant pas_drag`.

- **The switch.** `projectairsim_envs/airframe.py` generates the robot config; every link carries
  `inertial.aerodynamics.drag-coefficient`, which the matrix sets to **0.0** explicitly. The variant sets the same field to
  **0.325** on every link — the value ProjectAirSim's own shipped basic-drone configs use
  (`site-packages/projectairsim/autonomy/gym_envs/sim_config/basic_drone_detect_avoid.jsonc`, five links, sha256 recorded in
  §7). Nothing else changes: same masses, inertia, rotor geometry, clock, spawn, actions, rewards, seeds, harness.
- **What the engine does with it** (ProjectAirSim 1.0.1, `physics/src/fast_physics.cpp:202-209, 725-735`): drag is quadratic,
  force-only (no torque), applied to the aggregated cross-sectional areas of every link; the root link's coefficient is read
  (`links[0].GetInertial().GetDragCoefficient()`), and faces are culled below `kDragMinVelocity = 0.1 m/s`. With the v6
  geometry the aggregated areas are Ax = Ay = 3.59e-3 m^2, Az = 1.51e-2 m^2 (derived in `pas_drag_contract.py --areas`).
- **Two stamps, both recorded.** The coefficient is a constructor/kwarg default (`robot_config(drag_coefficient=0.0)`), and the
  generated `robot_pas_v6.jsonc` lives in the server config dir outside `UAV_ROOT`, which the contract stamp does not digest; the
  default therefore keeps the *generated config* byte-identical. But `contract_stamp.py` digests the `projectairsim_envs` module
  BYTES, so adding the kwarg moves the stamp: the variant's stamp is NEW and differs from the matrix rows' stamps
  (S1 d01e984150da794f, S3 87857e048e1c204f, S4 be383a5f1fa8ca26, S8 d96120328824ea46 under the task reward). The new stamp is
  recorded on every variant run and payload and quoted beside the matrix's in the fold README; the base arm is not re-run.
- **No plant file.** As with B1/B2 there is no plant copy and no constructor change beyond the coefficient; the deployed
  modules are pinned by `DEPLOY_FILES` and their shas (§7).

## 3. Design

| arm | what flies | rows |
|---|---|---|
| `pas_drag` | the same v6 airframe with drag coefficient 0.325 | 4 scenarios x seeds 1-5 = 20 runs |
| `base` | the matrix itself (no new run) | read from `resultsV4` |

- Scenarios **S1 (control), S3, S4, S8**, PPO, seeds 1-5, **5,000,000 steps**, CPU only, spawn jitter 0.1.
- Rewards per the matrix cells (read off `resultsV4/arms/pas_ppo/per_seed.csv` and `task_s578_ppo`): S1 `dnorm`, S3 `absclip`,
  S4 `dnorm`, S8 `task` (`task_completion_rate` is its headline). NOTE: the B1/B2 drag tests used `course` for S4; for the
  ProjectAirSim stack the matrix's S4 cell is the harmonized `dnorm` cell (`pas_S4_ppo`, metric `reach_success_rate`), and this
  leg compares against that cell, so `course` is NOT used here.
- Base rows: S1/S3/S4 from `resultsV4/arms/pas_ppo/{per_seed.csv,v5rule/per_seed.csv}` and S8 from
  `resultsV4/arms/task_s578_ppo/…` (metric `task_completion_rate`), exactly as `emit_physics_table.py` reads the
  two B tests today. They are not re-run and not re-scored.
- Scoring: **final and best** (`final_model.zip`, `best_eval_model/best_model.zip`), the pas evaluator of record
  (`ablation_eval.py` sha 1996e230…), 100 episodes, eval seed 900, jitter 0.1.
- Run names `pas_S{S}_ppo_s{seed}_pas_drag_host_B2`; the base arm keeps the matrix's own names.

## 4. Step 0: scripted pre-check (no training)

Flights, exactly as `physics/precheck_physics.py`: **hover** 10 s at 1 m; **dash** 2 m/s for 3 m; **gate turn** 90 degrees at
1.5 m/s. Report the maximum position deviation in metres between base and variant, and base-vs-base as the noise floor.

The pas action is **four rotor commands**, not CrazyFlow's attitude setpoint, so this kit ships its own controller
(`precheck_pas_drag.py`, a cascaded position PD on the v6 rotor mix, trimmed on the base arm and calibrated once) instead of
reusing the cf `CfPD`. That pairing is unverified until it runs, and the output says so.

Commands (one core, after GO; ProjectAirSim servers free):

```
taskset -c 20 python3 precheck_pas_drag.py \
  --scenario S1 --seed 1 --hub_dir <tree>/training/common --out <tree>/pas_drag_precheck/pas_drag.json
python3 precheck_pas_drag.py --verdict <tree>/pas_drag_precheck/*.json
```

**Pass rule (verbatim, mirroring physics PREREG §4):**

- A variant trains only if its deviation **exceeds 0.1 m** (the spawn perturbation) on at least the dash or the turn. This is
  the same bar as B1 and B2 (maintainer, 2026-11-17: no extra comparison against B1's value; the tests stay comparable).
- A base-vs-base flight gives the noise floor and must be at most **0.01 m**, or the reading is VOID.
- An early episode end on the dash or the turn VOIDs that trajectory rather than hiding it.

A variant that fails the rule is not trained; the pre-check numbers are the finding.

## 5. Pass rule for the trained arms

Supported iff **at least one** of S3, S4, S8 is detected and S1 is not. The registered statistic is `physics_stats.py`'s:
a two-sided **exact permutation test** of the difference in the two cells' five seed means (all C(10,5) = 252 splits),
**detected when p < 0.05 and |difference| >= 10 points**; the smallest attainable two-sided p is 2/252 = 0.0079; no
multiplicity correction. The **final** model is primary and decides the verdict; the best model is reported beside it and does
not change it. `pas_drag` is added to `physics_stats.py`'s `KNOWN_VARIANTS` and `DEFAULT_FOLD` with the fold at
`resultsV4/arms/physics_pas_drag`; the S8 leg is read with `headline={"S8": "task_completion_rate"}`, S4 with the matrix's
`reach_success_rate`.

## 6. What counts as "no effect"

As §6 of the parent PREREG: a cell is reported as **both at floor** (both means <= 5), **both high** (both >= 90) or
**undecided**; it is never called "equal". The paper sentence is written from the class, not from a non-significant p.

## 7. Contract and disclosure

- Pins that must appear in every meta/payload: `protocol == "v6"`; band DC 0.7992 / DD 0.1004; `uav_root` `/<home-A>/uav_pas`
  on host_B2. The matrix rows' per-scenario stamps are S1 d01e984150da794f, S3 87857e048e1c204f, S4 be383a5f1fa8ca26, S8
  d96120328824ea46; the variant's stamps are the NEW values the deployed modules produce (read at deploy, recorded per run) and
  are expected to differ from these because `projectairsim_envs` is digested by bytes - both are quoted.
- The variant is proved by readback, not by the flag: `plant_library.airframe_readback(env, "pas")` reads the **generated**
  `robot_pas_v6.jsonc` back off the server config dir and records the coefficient set it carries (`drag.drag_coefficients` in
  `meta.json`); `pas_drag_contract.py` requires the two configs to agree on every byte except `drag-coefficient`, and
  `--flown` accepts a run only when it records 0.325.
- The ProjectAirSim template sha (`basic_drone_detect_avoid.jsonc`) and the patched module shas are in `DEPLOY_FILES`; the GO
  commit is the commit that adds this PREREG, and a descendant may be deployed only if it changes no file in `DEPLOY_FILES`.
- Both contract stamps are reported: the matrix's (from its rows) and the variant's (from its runs), with any difference
  disclosed in the fold README.

## 8. Known limits (stated before the run)

- The engine's drag is force-only and quadratic with face culling below 0.1 m/s; a linear-drag stack (gym-pybullet,
  CrazyFlow) is not the same perturbation, so B3 is not a replication of B1/B2 and its numbers are not pooled with theirs.
- Only the root link's coefficient is read; the propeller areas enter only through the geometry.
- The controller in the pre-check is new for this stack; a controller that cannot track the base well voids the reading
  rather than producing a false pass.
- 20 runs on 2 lanes is a long job (see §10); a host that cannot hold 2 lanes runs them in more waves, and the ETA is
  recomputed, never the design.

## 9. Pre-check result

(append-only; empty until the pre-check has run and been read.)

**First gate run (2026-11-17 ~23:40 +7, host_B2): VOID.** `{"trains": null, "dash_turn_max_dev_m": 0.0413,
"reason": "VOID: the base flight ended early on a trajectory"}`; hover and turn void, dash 0.0413 m. Gate P (parity)
had PASSED on the same tree minutes earlier (16/16 rate keys at the default drag 0.0), so the plant was unchanged;
the failure was in the pre-check controller. The calibration that followed (Amendment 1) found three probe defects;
after it, the base arm flies all three scripts in full: hover 300/300 steps (ends at z 0.9999), dash 105/105
(ends at x 3.72, reference 3.0), turn 150/150 (ends at (4.02, 2.89), reference (3, 3), max track error 1.97 m).

**Gate re-run (2026-11-17 ~00:30 +7, host_B2, after Amendment 1): DOES NOT TRAIN.**
`{"trains": false, "dash_turn_max_dev_m": 0.0602, "reason": "max(dash, turn) = 0.0602 m vs threshold 0.1 m"}`;
per trajectory max deviation base vs variant: hover 0.0044 m, dash 0.0602 m, turn 0.0535 m; base-vs-base noise floor
0.0 m; no early end; the measured attitude signs are recorded in the gate JSON (`attitude_signs`). Per section 4 the
variant is NOT trained and these pre-check numbers are the finding: ProjectAirSim's own drag (coefficient 0.325 on
every link, against the matrix's explicit 0.0) moves the scripted flights by at most 0.06 m, below the 0.1 m spawn
perturbation. Raw JSON: `pas_drag_precheck/pas_drag_gate2.json` (host_B2 tree, mirrored to
`pas_drag_tree/`).

## 10. Compute plan and ETA

Host **host_B2** (CPU only, `/<home-A>`, no GPU, no `/root`, cap 14 vCPU; the PI's another project is root elsewhere and is never
touched). One PPO run needs 5 cores (4 train servers + 1 eval server, `pas_pilot.sh`) and about 6.7 GB resident, so **2 lanes
fit the 14-vCPU cap** (cores 8-12 and 13-17); scoring uses cores 18-20. 20 runs = 10 waves. Measure first on the box; the
working range from the matrix is 3.0-6.0 h per PPO run, so **2 lanes ≈ 30-60 h**, plus 40 scorings at 3-5 min each inside the
workers (≈ 3 h). Pre-check ≈ 0.3 h. Total **≈ 33-65 h from `run`**; if host_B2 must run 1 lane only, double it and say so.

## 11. Commits and kit shas

(appended at audit: the GO commit, `pas_drag_plan.py`, `precheck_pas_drag.py`, `pas_drag_contract.py`, `pas_drag_launch.sh`,
`pas_drag_parity.py`, `test_pas_drag_kit.py`, `DEPLOY_FILES`, and the shas of `projectairsim_envs/{airframe,base_env,client_shim}.py`,
`training/common/{plant_library,ablation_train}.py`.)


## Amendment 1 (2026-11-17, recorded ~00:15 +7, BEFORE the gate re-run): the pre-check controller was calibrated

(append-only. No line above this heading was edited. Where this amendment supersedes an earlier line, that line stays
as written and is read as replaced from here on.)

The maintainer's option (a) ordered the calibration:
base arm only, no variant flight during it, a hover soak, until the base flies the full scripts. Everything below
changed the PROBE ONLY; the plant, the variant, the rewards, the thresholds and the training plan are untouched.

1. **State reading.** The probe read observation indices 3-6 as velocity; the S1 observation is
   `[pos, rpy, vel, ang_vel, rel, dist]`, so those indices carry attitude. The probe now reads pos/vel/rpy/ang_vel
   from the env accessors (`_get_pos/_get_vel/_get_rpy/_get_ang_vel`) and assumes no observation layout.
2. **Collective map, measured.** A constant-action sweep on the BASE arm (five 4 s soaks) measured
   a_z = 7.82 m/s^2 per action unit, linear (0.2 -> 1.56, 0.4 -> 3.13 m/s^2), zero crossing at action 0.0. The
   registered gate is flown with the MEASURED `--trim 0.0 --coll-gain 0.12785` (the assumption 1/(2g) was 2.5x off).
3. **Rotor mix and attitude damping.** The mix was diagonal (a yaw torque); it now follows the airframe's own
   geometry (Quad-X, PX4 order FR, RL, FL, RR; pitch = front/rear, roll = left/right), capped at 0.25 rad commanded
   tilt, and the controller gained an inner attitude loop. Every sign in the loop is IDENTIFIED, not assumed: before
   each gate run two 0.05-action 0.6 s pulses on the base arm measure each channel's rpy response and velocity
   direction, and the same signs fly every arm (recorded in the gate JSON as `attitude_signs`).
4. **Probe flight semantics.** The scripted probe is not the S1 task: the scenario's mission-success termination
   and the episode time limit are lifted for the probe flights, on both arms identically. Leaving the arena - the
   shared bounds rule (floor, ceiling, tilt) - still ends a flight early and VOIDs the trajectory.

UNCHANGED: the pass rule (max deviation over the dash or the turn must exceed 0.1 m), the noise floor (base-vs-base
at most 0.01 m or VOID), the early-end VOID, the flights themselves (hover 10 s at 1 m; dash 2 m/s for 3 m; gate turn
of 90 degrees at 1.5 m/s), the flight's scenario and seed, the variant, the training plan, and everything in
sections 3-8.

## Amendment 2 (2026-11-18, recorded after the result): how the section 9 outcome is read

(append-only. The PI asked on 2026-11-18 whether the drag arm "lost"; this note records the reading so it does not
have to be re-derived later. No line above this heading is edited and no number changes.)

1. **The outcome is a registered null result, not a failure and not a VOID.** The gate ran clean: three flights per
   arm, no early end, base-vs-base noise floor 0.0 m, and the deviations 0.0044 / 0.0602 / 0.0535 m (hover / dash /
   turn) all sit inside the 0.1 m rule. Section 4 states that a variant failing the rule is not trained and that its
   pre-check numbers are the finding. That is what happened. No training run was launched, so none was lost.
2. **What it means.** ProjectAirSim's own drag, at the coefficient its shipped basic-drone templates carry (0.325 on
   every link, against the matrix's explicit 0.0), moves the scripted flights by at most 6 cm, less than the 10 cm
   spawn perturbation every matrix evaluation uses. At the resolution of these experiments the drag term cannot
   separate the two arms, so a PPO comparison would have had nothing to detect.
3. **What it does not mean.** It is not evidence that drag is irrelevant to the plant in general, and it is not a
   statement about the matrix's numbers: the matrix flies drag off by construction. It bounds one term, over the
   three scripted flights, the S1 plant and the seed recorded in the gate JSON.
4. **Use in the paper (handoff item).** The physics table's drag row and the Attribution/Limitations sentence:
   "ProjectAirSim's own drag coefficient (0.325 per link, against the matrix's explicit 0.0) moves the scripted
   hover, dash and turn flights by at most 0.06 m, below the 0.1 m spawn perturbation, so the drag-on arm was not
   trained."
5. **Status.** Branch `pas-drag` carries this file, the probe and its tests, gate P (16/16 rate keys, PASS) and both
   gate JSONs. Not merged, per the maintainer's ruling that the variant moves the contract stamp; the branch is the
   evidence, and `pas_drag_tree/` is its mirrored copy.
