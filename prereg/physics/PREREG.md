# Part B pre-registration: does adding named physics terms move the PPO headline?

**STATUS: DRAFT FOR AUDIT. Not yet committed as final, and no run (pre-check or training) has started.**
Written 2026-10-17 by a worker script for the independent audit. The audit may amend any line below; the version
that is committed after the audit, before the pre-check runs, is the registered one (its commit timestamp is the
registration time). Spec: `docs/specs/2026-10-17-rq-restructure-physics-rubric.md` section 2, part B.
Plan: Tasks 7 and 8 of `docs/plans/2026-10-17-rq-restructure-physics-rubric.md`.

## 1. Hypothesis

Adding the named physics terms (below) to a stack's simulator changes that stack's PPO headline on S3, S4 and S8
(flight at speed, where drag acts) by at least the detection rule (section 5), and does not change it on S1 (the
negative control, hovering near a fixed waypoint).

The hypothesis is two-sided in direction: a detected change up or down counts. S1 is a control: a detected S1
change would mean the variant changes something other than flight at speed, and the S3/S4/S8 reading is then
reported with that caveat.

## 2. Variants

| Id | Flag | Stack | What changes |
|---|---|---|---|
| B1 | `--physics_variant gpb_drag` | gym-pybullet | `Physics.PYB_DRAG` instead of `Physics.PYB` (the aviary adds a drag force on top of PyBullet's own damping) |
| B2 | `--physics_variant cf_so_rpy_rotor_drag` | CrazyFlow | crazyflow `Sim(physics="so_rpy_rotor_drag")`. It replaces the attitude controller as well as the dynamics, so the vehicle contract changes. Re-measured and reported as a disclosed exception. |
| B3 | `--physics_variant pas_drag` | ProjectAirSim | non-zero aerodynamic drag in the robot config. **Conditional**: trains only if the pre-check shows a larger effect than B1 (section 4). |

Each variant is valid on its own stack only; the hub refuses it elsewhere (`physics_kwargs`).
`base` is every existing run and changes nothing apart from one new meta key, `physics_variant: "base"`.

## 3. Design

- Scenarios: S1 (control), S3, S4, S8.
- Algorithm: PPO only. Seeds 1-5. 5 M transitions per run.
- Reward: the reward mode of the matrix row for that (stack, scenario), read from that row's own `meta.json`
  `reward_mode` at launch, never typed by hand (it is per cell: absclip for S3 and S8 except gym-pybullet S3 = dnorm).
- Headline metric: the one the matrix prints for that scenario: S1 Reach, S3 Track (gated), S8 Catch, and **S4 design
  completion under the course reward** (audit 2026-10-18: main.tex Section 3 "Course reward" makes the S4/S6/S7 headline
  design completion, and the matrix S4 PPO row is `resultsV3/arms/course_f800_ppo`, reward `course` with
  K_P 80, G 200, C 500, c_rem 1, F 800). S4 variant runs therefore train with `--reward_mode course --course_K_P 80
  --course_G 200 --course_C 500 --course_c_rem 1 --course_F 800`.
- Evaluation: the matrix protocol (100 episodes, spawn jitter 0.1, eval seed 900), with the same
  `--physics_variant` passed to `ablation_eval.py`; the evaluator refuses a flag that disagrees with the run's meta.
- Base cell: the matrix's existing five seeds for that (stack, scenario, PPO). Part B is reported beside the matrix
  and is never merged into it.
- Runs per variant: 4 scenarios x 5 seeds = 20; B1 + B2 = 40 runs, about 90 CPU-hours (spec).
- Execution: a NEW tree on host_A (never over `~/uav_v6` or `~/uav_pas`), pinned by sha in a start check, after the
  BIOS work and the heat rule, sharing host_A with ProjectAirSim's TD3.

## 4. Step 0: scripted pre-check (no training)

For each variant, fly three scripted trajectories on base and on the variant with the same seed and the same
controller: hover 10 s at 1 m; dash 2 m/s for 3 m; gate turn of 90 degrees at 1.5 m/s. Report the maximum
position deviation in metres (`precheck_physics.py`; a base-vs-base flight gives the
noise floor and must be at most 0.01 m or the reading is void).

Decision, fixed before the run:

- A variant trains only if its deviation **exceeds 0.1 m** (the spawn perturbation) on at least the dash or the turn.
- B3 trains only if its deviation also exceeds B1's (compared on max(dash, turn)).
- A variant that fails the rule is not trained; the pre-check numbers are reported as the finding.

Exact intended command (run per variant, after the GO, one core each, never anywhere else). `$TREE` is the new
host_A tree built per Task 7 step 3, `$PY` the trainer interpreter of that stack, `$CORE` one core granted by the
launch owner:

```
export UAV_ROOT="$TREE" OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
taskset -c "$CORE" "$PY" "$TREE/precheck_physics.py" \
  --sim gpb --variant gpb_drag --scenario S1 --seed 1 --hub_dir "$TREE/training/common" \
  --out "$TREE/physics_precheck/gpb_drag.json"
taskset -c "$CORE" "$PY" "$TREE/precheck_physics.py" \
  --sim cf  --variant cf_so_rpy_rotor_drag --scenario S1 --seed 1 --hub_dir "$TREE/training/common" \
  --out "$TREE/physics_precheck/cf_so_rpy_rotor_drag.json"
taskset -c "$CORE" "$PY" "$TREE/precheck_physics.py" \
  --sim pas --variant pas_drag --scenario S1 --seed 1 --hub_dir "$TREE/training/common" \
  --out "$TREE/physics_precheck/pas_drag.json"      # only if ProjectAirSim servers are free
"$PY" "$TREE/precheck_physics.py" --verdict "$TREE"/physics_precheck/*.json
```

The pas flight uses the cf attitude controller (pas mirrors cf's interface); that pairing is unverified until it
runs, and the output says so.

## 5. Pass rule (verbatim)

From the plan (Task 8 step 1): "pass rule: exact permutation test of the five per-seed headlines, p < 0.05 and
|mean difference| >= 10 points, against the base cell of the matrix; contract re-measured per variant and
reported; what counts as "no effect"."

From the spec (section 2, part B): "**Pass rule (pre-registered).** The matrix's detection rule against the base
cell: an exact permutation test at p < 0.05 with a gap of at least 10 points."

Implementation of that rule is the matrix's own (`docs/specs/2026-10-09-simulator-scoring-design.md`
section 5.2): a two-sided exact permutation test of the difference in the two cells' five seed means (all
C(10,5) = 252 splits), detected when p < 0.05 and |difference| >= 10 points. The smallest attainable two-sided p is
2/252 = 0.0079. No multiplicity correction; the rule is descriptive.

## 6. What counts as "no effect"

"No detected difference" under the rule above, classified as the matrix does: both cells at floor (both means
<= 5), both high (both >= 90), or undecided. It is not "equal" and the text never says it is. A cell where the
variant and the base are both at floor is reported as "both at floor" and gives no information about drag.
The hypothesis is **supported** for a variant if at least one of S3, S4, S8 is detected on that stack and S1 is not
detected; **not supported** if none of S3, S4, S8 is detected; **mixed** otherwise (reported cell by cell).

## 7. Contract and disclosure

The vehicle contract (thrust, angular authority, lag; the Task 5 contract measurement) is re-measured on each
variant and reported beside its result. For B2 the contract is expected to differ from base (controller
replacement); it is reported as a disclosed exception, not scored as a contract match. No sentence in the paper
may say physics explains an RQ1 result unless a detected part-B difference supports it.

## 8. Known limits (stated before the run)

- The base cells come from the matrix trees; the variant runs come from a new tree. The tree is pinned and its
  plant modules must hash equal to the matrix's on every file except the variant hook (checked in the start check);
  otherwise the base-vs-variant gap includes a tree difference.
- Five seeds per side: only effects of 10 points or more with near-perfect separation can be detected.
- B2 changes the controller as well as the dynamics; a B2 difference is not attributable to drag alone.
  CrazyFlow's base physics already carries a drag matrix on the `first_principles` path (the gate log,
  measured drag rate 0.43-0.51 /s), so B2 is "identified response model", not "drag on".
- Gym-pybullet's downwash does nothing with one drone and its ground effect is about 0.15 % of thrust at the 0.5 m
  spawn (spec); only drag is varied.

## 8a. Pinned version (audit 2026-10-18)

The gym-pybullet base cells, from resultsV3 (seeds 1-5 each):

| Scenario | Base runs (host_A) | Trained | Reward | Contract hash |
|---|---|---|---|---|
| S1 | `~/v6_gpb_ppo_reunify` | 2026-09-22 | dnorm | 392155ff03180004 |
| S3 | `~/v6_gpb_ppo_reunify` | 2026-09-22 | dnorm | b55af58f0f85228f |
| S4 | `~/course_arm/arm` | 2026-09-30 | course (F 800) | 198c7e00430ad533 |
| S8 | `~/v6_stage9` (s1-3), `~/v6_stage10` (s4-5) | 2026-09-13/14 | absclip | 3b5dc0780548c6a7 |

Variant tree: `host_A:~/uav_phys`, built 2026-10-18 from `~/uav_v6` (envs/, gym_pybullet_drones/, the stamped flightmare
data files; read-only), harness and pre-check from git `75bfca79` (`~/uav_phys/DEPLOYED_COMMIT`). One file differs from
`~/uav_v6`: `envs/DynamicPursuitTD3_env.py` is the 2026-09-13 copy (sha 9a7489c3, `.bak_prev6s8actbox`), because the S8
PPO cells trained before the 2026-09-19 TD3 action-box fix and the S8 stamp includes that module. Interpreter
`~/uav_v6/DRL-Drones/.venv/bin/python` (pybullet 3.2.7, SB3 2.3.2, torch 2.12.1, numpy 1.26.4, all installed
2026-07-09); engine `gym_pybullet_drones` resolves inside `~/uav_phys`, BaseAviary.py unchanged since 2026-09-12.

Checks, all passed:
- Contract hash in the new tree equals the matrix hash on all four scenarios, for base and for `gpb_drag` (the variant
  changes no file); M 0.04338, L 0.05, HOVER_RPM 18348.7; PHYSICS reads PYB on base and PYB_DRAG on the variant.
- Replay: the new tree's harness (git HEAD, not the older harness each base wave used) trained base PPO seed 1 for
  32,768 steps on each scenario; both evaluation points (15,000 and 30,000 steps) match the base run's
  evaluations.npz bit for bit on S1, S3, S4 and S8. The base-vs-variant gap therefore contains no tree or harness
  difference.

## 9. Pre-check result

(append-only; empty until the pre-check has run and been read)

2026-10-18, B1 (gpb_drag), S1 seed 1, host_A CPU 22, tree `~/uav_phys` @ 75bfca79, payload
`data/precheck_gpb_drag.json` (sha256 6adeabd5...). Controller: align_probe RotorGeo (kp 2.0, kd 1.8), calibrated
on base. The GpbPD copy named in the draft inverted the v5 action map and could not fly a v6 env; it was replaced
before the run (75bfca79), with a void rule for an unflown base. The decision rule (0.1 m) is the draft's, unchanged.

| Flight | Base vs variant, max | Base vs base | Base lag behind script, max | Base end error |
|---|---|---|---|---|
| hover | 0.020 m | 0.000 | 0.10 m | 0.001 m |
| dash | **0.148 m** | 0.000 | 2.02 m | 0.19 m |
| turn | **0.130 m** | 0.000 | 1.54 m | 0.08 m |

Verdict: max(dash, turn) = 0.148 m > 0.1 m, so **B1 trains** under the rule. Reading limit: the controller has no
velocity feed-forward and trails the 2 m/s dash by up to 2 m, so the deviation is that of a soft position loop; a
stiffer loop would show less. A trained policy is not this controller.

## Amendment 1 (2026-10-19, recorded 2026-10-20): host and paired base arm

(append-only. No line above this heading was edited. Where this amendment supersedes an earlier line, that line
stays as written and is read as replaced from here on.)

### A1.1 What changed and why

Section 3 (lines 46-47) placed the variant runs in a new tree on host_A. They could not run there: on 2026-10-18 the PI
ruled that part-B training waits until the ProjectAirSim TD3 runs have finished (plan Task 9 step 1, commit
873a49fc), and those runs occupy host_A. The variant runs were moved to the PI's own cloud VM (host_E; CPU AMD EPYC-Rome,
family 23 model 49 stepping 0, microcode 0x1000065, avx2 and fma present, no avx512; tree `/<home-C>/uav_phys`).

On 2026-10-19 a cross-host replay gate ("Gate C") asked whether the VM reproduces host_A's base runs bit for bit, as
the host_A tree did in section 8a. It failed: the VM did not reproduce host_A's base runs bit for bit, in its default
environment or in an AVX2-matched one. The VM does repeat its own runs byte for byte (self-repeat in the default
environment, re-confirmed 2026-10-20). A VM variant run compared with the matrix cell, which was trained on host_A,
would therefore carry the physics change and a host change together, and the test could not separate them.

Decision (the PI, 2026-10-19, about 13:50 +07): a paired design with both arms on the VM. Arms `base` and
`gpb_drag`; scenarios S1, S3, S4, S8; seeds 1-5; 4 scenarios x 5 seeds x 2 arms = 40 runs, launched by
`launch_gpb_pair.sh` (sha 34f00cf2). This amendment does not change the run recipe of section 3 (PPO, 5 M
transitions, the matrix row's reward, S4 under the course reward with the section 3 parameters, spawn jitter 0.1).
The fold builder refuses any run whose meta.json departs from that recipe.

### A1.2 The test from here on

Per scenario, the five VM `base` seeds against the five VM `gpb_drag` seeds. The rule is section 5's, unchanged: a
two-sided exact permutation test of the difference in the two arms' five seed means (all C(10,5) = 252 splits),
detected when p < 0.05 and |mean difference| >= 10 points. The headline per scenario is section 3's: S1 Reach, S3
Track (gated), S4 design completion under the course reward, S8 Catch. Scoring is section 3's and plan Task 9
step 2's: `ablation_eval.py`, 100 episodes, eval seed 900, spawn jitter 0.1, `--physics_variant` recorded in each
payload, under both checkpoint rules (the final model and the best model kept during training). The rule is applied
under each checkpoint rule separately and both results are reported. Section 6's classes and its supported / not
supported / mixed reading apply with "the two arms" in place of "the variant and the base".

The matrix cell is no longer the comparator. The VM base arm may be shown beside the matrix cell of the same
(scenario, PPO) only as a description, a host check. No test is run between them and nothing about drag is
concluded from that comparison.

### A1.3 Earlier lines this amendment supersedes

- Line 3 (status: "no run (pre-check or training) has started"): it describes the file as first drafted. It was
  already out of date when section 9 was added, and it is not true of this record.
- Lines 43-44 (section 3, "Base cell: the matrix's existing five seeds ..."): the base side is the five VM `base`
  seeds per scenario. The second sentence (part B is reported beside the matrix and never merged into it) still
  holds.
- Line 45 ("B1 + B2 = 40 runs, about 90 CPU-hours"): B1 alone is now 40 runs (20 `base`, 20 `gpb_drag`). B2 is not
  run under this amendment (A1.8). The 90 CPU-hour estimate was made for the other design and is not restated.
- Lines 46-47 ("Execution: a NEW tree on host_A ..."): both arms ran on the VM, tree `/<home-C>/uav_phys`.
- Lines 85-87 and 89-90 (section 5, the plan's "against the base cell of the matrix" and the spec's "against the base
  cell"): the quotations stay as the record of what was registered. The comparator is now the VM base arm (A1.2).
  The implementation of the rule (lines 92-95) is unchanged.
- Lines 114-116 (section 8, first bullet, base cells from the matrix trees and variant runs from a new tree):
  replaced. Both arms come from one tree on one host, so the base-vs-variant gap contains no tree or host
  difference by design. The fold builder refuses a set of runs that does not share one tree root and one
  simulator-library record.
- Lines 128-140 (section 8a, the "(host_A)" base runs and the variant tree `host_A:~/uav_phys`): they describe host_A and
  remain true of host_A, but they are not the trees of this test. The four contract hashes (lines 130-133) remain the
  pins (A1.4).
- Lines 145-148 (section 8a, the replay check and "The base-vs-variant gap therefore contains no tree or harness
  difference"): that check was run on host_A and does not carry over to the VM; Gate C showed the VM does not
  reproduce host_A bit for bit. For the paired design the claim holds only in the form given for lines 114-116 above.
- Lines 154-157 (section 9, pre-check on host_A CPU 22, tree `~/uav_phys` @ 75bfca79): a true record of a flight on
  host_A. It is not a measurement on the VM (A1.6).

### A1.4 Equal contract on the VM, and its limit

The meta.json `contract_hash` of VM runs, read on 2026-10-20, equals the section 8a pins: S1 392155ff03180004
(`base` seed 1), S3 b55af58f0f85228f (`gpb_drag` seed 1), S4 198c7e00430ad533 (`base` seed 1), S8 3b5dc0780548c6a7
(`base` seed 1 and `gpb_drag` seed 1). The other runs were not read for this record. The fold builder
(`build_resultsv3_arm_physics_gpb.py`, commit 6004fb58) refuses any run or payload whose
hash is not the pin for its scenario, so all 40 are checked at fold time.

Limit: the hash digests the env modules loaded from under the tree root, the plant data files, the protocol, the
action band and the runtime overrides (`training/common/contract_stamp.py`). It does not digest the base
`gym_pybullet_drones` package (which holds the aviary), the training harness, the library versions or the CPU. An
equal hash shows that the VM tree loaded the same scenario and plant files as the matrix runs. It does not prove an
equal plant, and Gate C shows that the VM's training does not reproduce host_A's. Within the VM both arms run from one
tree, which is what the paired comparison needs.

### A1.5 Execution incidents

- The VM rebooted uncleanly at 2026-10-20 01:10 +07. At that time 33 of the 40 runs had finished. The 7
  interrupted runs, all S4, were restarted from scratch under the same names. Their old directories were moved
  aside and are not used.
- Later on 2026-10-20 the provider capped the account's CPU. Of those 7 S4 runs, 4 were left running under the cap
  and 3 were stopped and restarted from scratch again, behind a hardware-identity check against the record in A1.1
  (CPU model, family/model/stepping, microcode and flags).
- No run was resumed from a checkpoint; every restart began at step 0. Because the VM repeats its own runs byte for
  byte, a restart from scratch is expected to change only wall-clock time.

### A1.6 Pre-check on the VM

The scripted pre-check of section 9 was flown on host_A (Intel), and B1's go under the 0.1 m rule rests on that
reading. It was not re-run on the VM before the 40 runs.

Pre-check on the VM: not run. B1's go rests on the host_A reading of section 9 alone.

### A1.7 Timing

The paired design was fixed on 2026-10-19 (about 13:50 +07). No scored evaluation (the 100-episode
`ablation_eval.py` run of A1.2) of any VM run existed then, and none existed when this record was written
(2026-10-20). Training itself writes periodic evaluation points (`evaluations.npz`, which the best-checkpoint rule
uses); they are part of each run, not the scored evaluation. This record does not say that no training curve was
seen; it says only that no scored evaluation existed. The analysis rule of section 5 is unchanged. This record was
written after the 40 runs had started.

### A1.8 Not run under this amendment

B2 (CrazyFlow, `cf_so_rpy_rotor_drag`) and B3 (ProjectAirSim drag, `pas_drag`) are not run under this amendment.
B2 is a later decision.

### Sources

The PI's 2026-10-18 hold is in plan Task 9 step 1 (commit 873a49fc). The paired design and Gate C's failure are also
recorded in the docstring of `build_resultsv3_arm_physics_gpb.py` (commit 6004fb58). The VM hardware and tree path,
the AVX2-matched replay, the self-repeat, the decision time, the launcher sha, the contract-hash readings and the
incidents in A1.5 come from host records kept in the session logs, not from files in this repository.

### A1.9 Clarifications (recorded 2026-10-20, before any VM run was scored)

- Primary checkpoint rule: the final model is primary, as in the matrix. The test of A1.2 is applied to the final
  model and decides the verdict of section 6. The same test on the best model kept during training is reported beside
  it and does not change the verdict.
- The hardware-identity check of A1.5 passed (CPU model, family/model/stepping, microcode and flags equal to A1.1)
  before the 3 restarted S4 runs began on 2026-10-20 (16:59 +07).
- The 4 S4 runs left under the CPU cap all finished with exit code 0 on 2026-10-20 (from session records).

### A1.10 VM software record (read 2026-10-21, before any VM run was scored)

- Tree `/<home-C>/uav_phys`, DEPLOYED_COMMIT 75bfca79 (the same commit as the section 9 pre-check tree on host_A).
- Interpreter `/<home-C>/gpb-venv/bin/python`, Python 3.12.13; pybullet 3.2.7, stable-baselines3 2.3.2, torch 2.12.1,
  numpy 1.26.4, gymnasium 0.28.1.
- The gym_pybullet_drones engine digest recorded in every finished VM run's meta.json (`plant_library.library.engine_digest`,
  prefix 946d7f0bffff4bd9) equals the digest recorded by the host_A v6 gym-pybullet course-arm runs. The fold builder
  (commit 6918f97d, which supersedes 6004fb58 cited in A1.4) requires one digest across all 40 runs and 80 payloads.
- Scoring will set `UAV_ROOT=/<home-C>/uav_phys`.

### A1.11 Result (recorded 2026-10-21, after scoring; no rule above was changed after this point)

- 40 VM runs scored on the VM (80 payloads, one engine digest 946d7f0bffff4bd9), pulled with sha checks, folded by
  `build_resultsv3_arm_physics_gpb.py --write` with 0 problems: `resultsV3/arms/physics_gpb_drag/`.
- Final model (decides): S1 base 100.0 / drag 80.0 (p 1.0000), S3 20.0 / 40.0 (p 1.0000), S4 80.0 / 20.0 (p 0.2063),
  S8 38.8 / 38.2 (p 0.8810). No scenario detected; S1 control not detected. **Verdict: not supported.**
- Best model (reported, does not decide): S1 100.0 / 80.0, S3 20.0 / 40.0, S4 80.0 / 60.0, S8 34.2 / 31.8; none detected.
- Full output: `b1_stats.txt`. Figure: `opendiscovery_ai/figures/physics_gpb_drag.pdf`
  (`plot_v6_physics.py --check` OK).

## Amendment 2 (2026-10-21): B2 is CrazyFlow's drag switched off against the as-shipped plant, both arms on host_A

(append-only. No line above this heading was edited. Where this amendment supersedes an earlier line, that line stays as
written and is read as replaced from here on. Written by the authors for the independent audit; registered when it is
committed, before any B2 flight, training step or score.)

### A2.1 What changed and why

The PI, 2026-10-21: run a second physics test, drag on CrazyFlow ("B2"), beside the finished B1, queued on host_A.

The B2 registered in section 2 (`cf_so_rpy_rotor_drag`, crazyflow's `so_rpy_rotor_drag` dynamics) replaces the attitude
controller as well as the dynamics (sections 7 and 8), so a difference could not be put on drag. The v6 CrazyFlow plant
already integrates a linear drag term: crazyflow 0.3.2 `first_principles` dynamics (the library default, the path every
matrix CrazyFlow run flew), `drag_matrix` = diag(-0.02149163, -0.02149163, -0.02359736) N/(m/s) for `cf21B_500`
(`crazyflow/drones/params.toml`, sha256 c3f4d299..., re-hashed against the wheel RECORD by every v6 run's plant_library
record), measured on the live plant at 0.43-0.51 /s (gate log, P10/F19); the paper's rubric marks
CrazyFlow as modelling drag. B2 is therefore redefined as the one-term lever on that plant: CrazyFlow with its drag switched
OFF (`cf_drag_off`) against the as-shipped plant (`base`, drag on). It runs in the opposite direction to B1 (B1 adds drag to
a stack that has almost none; B2 removes it from the stack that has the most). `cf_so_rpy_rotor_drag` is not run.

### A2.2 The variant

- The term. crazyflow 0.3.2 `crazyflow/dynamics/first_principles/dynamics.py`, `dynamics()`:
  `force_drag = (rot_mat.mT @ (drag_matrix @ (rot_mat @ vel[..., None])))[..., 0]` with `rot_mat` world-to-body, i.e.
  R D R^T v with R body-to-world, added to the thrust and gravity forces; it enters no torque. `drag_matrix` is a field of
  `Sim.data.params` and is read nowhere else in the library (the controllers carry their own params; the identification
  utilities are not on the simulation path). `Sim.reset()` restores `Sim.default_data`, params included.
- The switch. `--physics_variant cf_drag_off` (training/common/ablation_train.py). After the scenario env is constructed,
  `cf_zero_drag` replaces `drag_matrix` by `drag_matrix - drag_matrix` (+0.0 everywhere, same shape, dtype and device, so
  the jitted step keeps its input signature) in `Sim.data` and in `Sim.default_data`, then `_check_variant_applied` reads
  both back off the live sim and refuses anything but nine +0.0 on the `first_principles` path. It refuses a sim on another
  dynamics path, a matrix already zero, and a data/default mismatch. The same builder (`build_env` -> `make_env`) makes the
  training envs, the training evaluation env (the best-model rule) and the scoring env. `--cf_vec` refuses every variant.
- What does not change: mass, inertia, thrust and torque curves, rotor dynamics, mixer, the Mellinger attitude
  controller and its gains, integrator, 480 Hz physics / 30 Hz control, action band, observation, reward, spawn and
  spawn jitter, episode length, termination. Checked, not assumed: A2.5 C1, C3, C4.
- No plant file and no constructor changes, so the contract hash is the matrix's `9f074e60cb2508ea` on both arms, as B1's
  arms carried the gym-pybullet matrix hashes. What the env flew is recorded beside the stamp in every meta.json and every
  payload: `physics_variant`, and `plant_library.airframe.drag_matrix`, `.drag_matrix_default` and `.dynamics` read off the
  live env (training/common/plant_library.py; not a contract field, so no existing check moves).

### A2.3 Design

- **Paired, both arms re-trained on host_A in one tree.** The matrix's CrazyFlow PPO cells are not the comparator, for three
  reasons. (1) Their base seeds come from four launches with different harness versions: S1/S3 seeds 1-3 from `v6_pilot_b`,
  S8 seeds 1-3 from `v6_stage9`, S1/S3/S8 seeds 4-5 from `v6_stage10`, S4 seeds 1-5 from the course arm (`harness_f800`);
  and S1/S3 seeds 1-3 trained at plant `81b0178833aa653a`, seeds 4-5 at `9f074e60cb2508ea` (the step was declared inert for
  S1-S3, `check_stage11_run.PAYLOAD_META_ALIAS`), so no one tree reproduces both training stamps. (2) They ran unpinned
  under 11-13 concurrent runs on P- and E-cores. (3) CrazyFlow PPO's CPU determinism is measured on one host over 100 k
  steps (cf032 `determinism_probe.sh`, 0.3.2) and across hosts only for TD3 through 10 k updates; no full-length replay of
  a matrix CrazyFlow PPO run under the current harness exists, and B1's Gate C showed such a replay can fail. One tree,
  one harness, one interpreter and one CPU class for both arms removes all three by construction and is the design B1
  ended with (A1.2), so the two tests read side by side. Cost: the 20 base runs.
- Arms `base` and `cf_drag_off`. Scenarios S1 (control), S3, S4, S8, as B1. Seeds 1-5. PPO, 5 M transitions, 4 envs x
  2048 steps, minibatch 256, `--device cpu`, spawn jitter 0.1, evaluation every 15,000 steps (hub default). Reward, the
  matrix row's for CrazyFlow PPO: S1 `dnorm`, S3 `absclip`, S4 `course` (K_P 80, G 200, C 500, c_rem 1, F 800), S8
  `absclip`. Headline: S1 Reach, S3 Track (gated), S4 design completion under the course reward, S8 Catch.
- Why the same four scenarios. The matrix cells (final model, for context; no test is run against them): S1 80
  (100/0/100/100/100), S3 100 (all five), S4 82 (90/100/20/100/100), S8 75.2. S3 sits at the ceiling, so there a change is
  detectable downward only and "both high" is its expected no-detection class; it is kept because a figure-8 at speed is
  where the loss of drag's damping is most plausible, and because the side-by-side reading with B1 needs the same cells.
  S1 is the control, as in B1; its matrix cell is bimodal (one seed at 0).
- Host and execution: host_A (i7-14700K), CPUs 20-27 (E-cores), one run per CPU (`taskset`), `nice 10`; environment
  `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`, `OMP_PROC_BIND=false`, `JAX_PLATFORMS=cpu`,
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `SCIPY_ARRAY_API=1`; interpreter `~/uav/cf032-venv/bin/python` (crazyflow 0.3.2,
  the matrix's). Tree `~/uav_physb2`: the git archive of the GO commit
  (`DEPLOY_FILES`) plus the 23 plant files the stamp digests, copied from `~/uav_v6` and checked
  against `b2/plant_9f074e60.sha256` (the digests the matrix's own CrazyFlow payloads recorded). Work dir `~/cf_drag_b2`.
  Run names `cf_S{S}_ppo_s{seed}_{arm}_host_A`. Launcher `b2/launch_cf_pair.sh`, runbook `b2/RUNBOOK.md`.
- Scoring: `training/common/ablation_eval.py`, 100 episodes, eval seed 900, spawn jitter 0.1, the run's own
  `--physics_variant`, both checkpoint rules (`b2/score_cf_pair.sh`); each payload is judged by `b2/b2_record_check.py`
  when written. The final model decides (A1.9); the best model is reported beside it.
- Failures: a run that fails is restarted once from step 0 under its own name (its partial directory moved aside, never
  resumed from a checkpoint; `launch_cf_pair.sh resume`). A second failure of the same run stops B2 and goes to the PI. No
  verdict is read with fewer than five seeds per arm in any scenario (`physics_stats.py` refuses).

### A2.4 The rule (unchanged)

Section 5 as implemented by `physics_stats.py`, now called with `--variant cf_drag_off` (the arms base and cf_drag_off; the
B1 defaults are unchanged and `data/b1_stats.txt` is reproduced byte for byte). Two-sided exact permutation test of the five
per-seed headlines per arm over all 252 splits; detected iff p < 0.05 and |mean difference| >= 10 points. Section 6's
classes and verdict: supported if at least one of S3, S4, S8 is detected and S1 is not; not supported if none of S3, S4,
S8 is detected; mixed otherwise. Wording: "not supported at five seeds per arm", never "no effect", "drag does not
matter" or "equal". B1 and B2 are read side by side; they are never pooled into one test (different stacks, directions and
hosts).

### A2.5 Pre-check (`b2/b2_precheck.sh`; no 5 M run starts without `PRECHECK_PASS`)

Gates in order; the first failure writes `PRECHECK_FAIL` and stops B2.

- **G0 host and tree.** CPU model i7-14700K; the code tree equal to its manifest; the 23 plant files equal to the pins; no
  other `.py/.urdf/.yaml/.toml/.so` in the tree; the interpreter's crazyflow is 0.3.2. The tree digest is written into
  `PRECHECK_PASS` and the launcher refuses a tree that differs from it.
- **G1 contract re-measure** (`b2/contract_cf_drag.py`, an S1 env at 3.0 m as `experiments/v6_contract.py` builds it):
  - C1 with `params.drag_matrix` set to zero on both arms, every leaf of `Sim.data` and `Sim.default_data` bit-identical
    between the arms (nothing but the drag field differs);
  - C2 base: both matrices equal the shipped diagonal (float32); variant: nine +0.0 in both;
  - C3 the library's `dynamics()` on one fixed off-hover state: `pos_dot`, `quat_dot`, `ang_vel_dot`, `rotor_vel_dot`
    bit-identical; `vel_dot` differs by R D R^T v / m (to 1e-4 relative + 1e-5 m/s^2), non-zero;
  - C4 `v6_contract.run` on both arms: both pass Gate 3; hover, ceiling, alpha x/y/z and peak body rates equal to 1e-6
    relative; floor to 1e-4 absolute;
  - C5 drag rate flown on the live plant: base vertical 0.544 /s and horizontal 0.495 /s each within +-15%; variant
    |rate| <= 0.05 /s on both;
  - C6 the contract hash, from the hub's own builder for S1, S3, S4, S8 on both arms: all eight `9f074e60cb2508ea`;
  - C7 crazyflow 0.3.2 with 0 files differing from its wheel RECORD, params.toml sha256 c3f4d299..., every
    `crazyflow_envs` module loaded from the tree.
  G1 passes iff C1-C7 all pass.
- **G2 scripted flights**: section 4's procedure and rule, unchanged, for `cf_drag_off` (`precheck_physics.py --sim cf
  --variant cf_drag_off --scenario S1 --seed 1`, CfPD calibrated once on base): B2 trains only if max(dash, turn)
  deviation exceeds 0.1 m with a base-vs-base noise floor <= 0.01 m and the base flight flown. If the verdict is
  `trains: false`, B2 is not trained and the pre-check numbers are the finding (section 4). If it is VOID (the base was not
  flown or the noise floor is above tolerance), B2 is not trained under this amendment; a replacement controller needs a
  further amendment, committed before any flight is re-read. There is no other fallback.
- **G3 smoke**: both arms, S1 seed 1, 32,768 steps on separate cores, each final model scored for 5 episodes; every meta and
  payload must carry its arm's `physics_variant`, contract `9f074e60cb2508ea` and `uav_root` the tree, a clean
  plant_library record (crazyflow 0.3.2, RECORD clean, contract airframe) and its arm's drag read-back.
- Recorded, never gating: a second base smoke on another core (self-repeat of `evaluations.npz`), and, if the file is on
  host_A, the base smoke's first two evaluation points against the matrix run `~/v6_pilot_b/cf_S1_ppo_s1/evaluations.npz` (a
  description of host and harness; no test, no consequence). The self-repeat says only how a restart is described: if it is
  byte-identical, a restart from step 0 is expected to repeat the run; if not, a restarted run is a new draw and is reported
  as one.

### A2.6 Code fixed before any B2 flight or run

All in branch `physics-b2`, commits listed in A2.10: the switch and its read-back (`ablation_train.py`), the drag record
(`plant_library.py`), the variant in the pre-check's choices and CfPD's collective trim started at the plant's weight
(`precheck_physics.py`: 0.30 N was crazyflow 0.0.2's 0.033 kg drone; cf21B_500 hovers at 0.4256 N; CfPD flew in no B1
reading, which used RotorGeo on gym-pybullet), `physics_stats.py --variant`, and the kit in `b2/`.

### A2.7 What goes into the paper under each outcome

- G1 fails (the switch did not change drag alone): B2 is not run; nothing about B2 enters the paper; the PI is told why.
- G2 `trains: false`: B2 is not trained; supplement S23 gets one sentence with the measured deviations ("switching
  CrazyFlow's drag off moved the scripted dash and turn by at most X m, below the 0.1 m threshold, so it was not
  trained"), as section 4 fixes. G2 VOID: nothing enters the paper.
- **Supported**: the RQ2 drag paragraph and the supplement's B1 tables and figure gain CrazyFlow: "Switching off
  CrazyFlow's linear drag (0.50 /s horizontal, 0.54 /s vertical as shipped) changed the PPO headline on <scenarios> (five
  seeds per arm, <diff> points, exact permutation p = <p>); the S1 control did not move." It may not be said that drag
  explains any cross-stack difference or ranking (RQ1), nor that a stack is more or less faithful (section 7).
- **Not supported**: "Switching CrazyFlow's drag off was not detected on S3, S4 or S8 (not supported at five seeds per
  arm)", with each undetected cell's class named (both high, both at floor, undecided); with B1: "neither drag lever moved
  a headline detectably". Never "no effect".
- **Mixed**: cell by cell; a detected S1 control carries section 1's caveat (the switch changed more than flight at
  speed).
- Under every outcome: the best-model reading is reported beside the final-model verdict and does not change it; the B2 base
  arm is shown beside the matrix's CrazyFlow cell only as a description of host and harness; the rubric's CrazyFlow drag
  mark is unchanged (it records what the stack models, not what B2 finds). The wording of every sentence goes to the PI.

### A2.8 Known limits (stated before the run)

- Five seeds per arm: only effects of 10 points or more with near-perfect separation are detectable (smallest p 0.0079).
- B2 varies one linear term. It says nothing about drag models crazyflow 0.3.2 does not have on this path (quadratic
  airframe drag, ground effect, downwash).
- The B2 base arm is the matrix plant (same contract hash) but not the matrix runs: other harness, pinned E-cores.
- B1 and B2 differ in stack, direction (add vs remove), size of the term and host. Side by side is the only reading.

### A2.9 Timing and what was known

This amendment and the code it names are committed before any B2 flight, training step or score. B1's result (A1.11, not
supported) was known when the B2 design was chosen; the scenarios, seeds and rule were kept as B1's so that the two read
side by side, not chosen from any B2 number (none exists). The matrix's CrazyFlow cells (A2.3) were known; they are reported in
the paper's matrix.

### A2.10 Earlier lines this amendment supersedes (for B2 only; B1's reading is untouched)

- Line 24 (section 2, the B2 row, `cf_so_rpy_rotor_drag`): replaced by A2.2 (`cf_drag_off`).
- Lines 43-44 (section 3, "Base cell: the matrix's existing five seeds"): for B2 the base side is the paired host_A `base`
  arm (A2.3). The second sentence (part B is reported beside the matrix, never merged into it) still holds.
- Line 45 ("B1 + B2 = 40 runs"): B2 alone is 40 runs (20 `base`, 20 `cf_drag_off`).
- Lines 71-73 (section 4, the cf pre-check command): replaced by `b2/b2_precheck.sh` G2 (same script, same rule,
  variant `cf_drag_off`).
- Lines 108-109 (section 7, "For B2 the contract is expected to differ from base"): B2's contract is expected to be
  identical except the drag term, and that is a gate (A2.5 C1-C5), not a disclosed exception. The last sentence of
  section 7 holds unchanged.
- Lines 118-120 (section 8, "B2 changes the controller as well as the dynamics"): no longer true of B2; the observation
  that CrazyFlow's base physics already carries drag is what A2.1 builds on.
- Lines 278-279 (A1.8, "B2 is a later decision"): decided here.

### A2.11 Commits


- `db7f8050`: the switch, its read-back and the drag record (training/common), with tests.
- `b9a3dbac`: the kit in `b2/` (contract re-measure, pre-check, plant build, launcher, worker, scorer, record checks,
  runbook), `precheck_physics.py` (variant choice, CfPD trim), `physics_stats.py --variant`, with tests.
- This amendment is the commit that follows them. The deploy commit named in the GO must contain all three, and
  `b2/DEPLOY_FILES` names what is copied to host_A.

### A2.12 Audit fixes and wording (recorded 2026-10-22, before any B2 flight, training step or score)

(append-only. Nothing above this heading was edited.)

- The independent audit of the kit at `92bcdc3e` returned GO-with-fixes. The fixes are commit `5c134d44`. **The GO commit
  for deployment is the commit that adds this A2.12** (it contains `db7f8050`, `b9a3dbac`, `92bcdc3e` and `5c134d44`); a
  descendant may be deployed only if it changes no file in `b2/DEPLOY_FILES`.
- Execution additions (A2.3 and A2.5 otherwise unchanged): the pre-check (G0) and the launcher (`run`, `resume`) refuse
  if any user process is pinned onto CPUs 20-27 or any of them is at least 10% busy over 5 s (`b2/b2_host_check.py`).
  The heat rule PREREG section 3 requires: before starting each run, a worker waits, polling every 60 s, while the CPU
  package is at 96 C or above (an unreadable temperature counts as hot) or MemAvailable is under 16 GiB; it never kills
  a process. Restart-once (A2.3) is enforced in code: `resume` refuses a run that already has a copy in `runs_dead_*`.
- Wording, replacing the A2.7 lines named here (the rest of A2.7 stands):
  - Supported: "... changed the PPO headline on <scenarios> (...); no difference was detected on the S1 control."
    replaces "...; the S1 control did not move."
  - Not supported: "No difference in the PPO headline was detected on S3, S4 or S8 with CrazyFlow's drag switched off
    (not supported at five seeds per arm)" replaces "Switching CrazyFlow's drag off was not detected on S3, S4 or S8
    (not supported at five seeds per arm)".
  - Drag rates: the sentence quotes the vertical and horizontal drag rates C5 measures on the live plant
    (`precheck/contract/b2_contract.json`), not the analytic 0.50 /s and 0.54 /s of the shipped matrix over the
    contract mass. The supplement (supplementary.tex line 740) states 0.43-0.51 /s from an older regression; it is
    not edited here. That figure will be reconciled with the C5 measurement and the wording put to the PI.
- Labels: in the B2 fold, statistic output and figure, the arms are "as shipped (drag on)" (`base`) and "drag off"
  (`cf_drag_off`), and a difference is stated as off minus on. `physics_stats.py --variant cf_drag_off` prints these
  labels; B1's output is byte-identical.

### A2.13 Result (recorded 2026-10-23, after scoring; no rule above was changed after this point)

(append-only. Nothing above this heading was edited.)

- Pre-check (`precheck/PRECHECK_PASS`, 2026-10-22 01:26 +07:00, deployed commit `9ef8561c`, the A2.12 GO commit; tree
  digest `a2a0c1a6...`; crazyflow 0.3.2; CPUs 20-27): G0-G3 passed, C1-C7 all passing.
  - C5 drag rate on the live plant: as shipped vertical 0.544 /s, horizontal 0.481 /s; drag off -0.0001 /s and
    -0.0087 /s.
  - G2 (CfPD): max(dash, turn) deviation 0.356 m (dash 0.356, turn 0.343, hover 0.233) against 0.1 m; noise floor
    0.000 m; base flown; trains = true. The settle maximum was 0.203 m (B1: 0.028 m); the as-shipped hover is up to
    0.228 m off target after the 4 s settle. The settle reading is recorded here only; the gate is read as registered.
  - Recorded, not gating: the second base smoke repeats the first, and the base smoke's first two evaluation points
    equal the matrix run `~/v6_pilot_b/cf_S1_ppo_s1` (both IDENTICAL).
- 40 runs (S1, S3, S4, S8 x 2 arms x 5 seeds), 5 M steps each, one per CPU on 20-27; the pool log shows 40 START, 40
  DONE rc=0 and 40 SCORED. No run was restarted or resumed. 80 payloads scored on host_A, pulled with all 240 files in
  `SHA256SUMS_host_A` checked, folded by `build_resultsv3_arm_physics_cf.py --host-shas --precheck --write` with 0
  problems: `resultsV3/arms/physics_cf_drag_off/`.
- Final model (decides), as shipped (drag on) / drag off, off minus on:
  - S1 80.0 (100 0 100 100 100) / 100.0, +20.0, p 1.0000, undecided;
  - S3 100.0 / 100.0, 0.0, p 1.0000, both high;
  - S4 82.0 (90 100 20 100 100) / 100.0, +18.0, p 0.4444, undecided;
  - S8 75.2 / 73.6, -1.6, p 0.6905, undecided.
  No scenario detected; S1 control not detected. **Verdict: not supported.**
- Best model (reported, does not decide): S1 92.6 / 100.0 both high; S3 100.0 / 100.0 both high; S4 100.0 / 100.0 both
  high; S8 70.8 / 68.2 (p 0.9206) undecided; none detected.
- Comparator (a description of host and harness under A2.7; no test): all 20 as-shipped runs repeat the matrix's
  CrazyFlow PPO runs bit for bit (`evaluations.npz`, all 333 points, and `policy.pth` in both `final_model.zip` and
  `best_model.zip`, against `v6_pilot_b`, `v6_stage9`, `v6_stage10` and `course_arm/arm`), so the as-shipped per-seed
  values equal `resultsV3/per_seed.csv` (S1, S3, S8) and `arms/course_f800_ppo` (S4) under both checkpoint rules.
- Full output: `b2_stats.txt`. Independent recomputation (exact permutation test over the 80
  payloads) by the independent fold audit: every number equal.

## Amendment 3 (2026-11-12, recorded after the fact): S8 legs retrained on the task reward

Recorded after the retrained S8 legs had run and been read; it changes no rule.
- When the matrix S8 row moved to the task reward (G3 fold, resultsV4), the S8 legs of both drag tests were retrained on
  it: gym-pybullet base and drag, and CrazyFlow as shipped and drag off, seeds 1-5, 5 M transitions, PPO, under the
  matrix recipe of the task-reward S8 cell. The design, the detection rule and the reading of this file are unchanged.
- The registered S8 legs under the earlier reward had already been run and read (above; resultsV4/reference). They are
  kept and not reported in the paper's tables.
- Result of the retrained legs (resultsV4/arms/task_physics_{gpb_drag,cf_drag_off}), final model (decides):
  gym-pybullet 33.8 (30 37 45 30 27) without drag against 31.8 (26 33 47 29 24) with, -2.0, p 0.714;
  CrazyFlow 93.4 (93 95 92 94 93) as shipped against 92.8 (91 95 94 92 92) drag off, -0.6, p 0.651, both high.
  Best model: 26.8 against 30.4 (p 0.413) and 89.6 against 90.2 (p 0.762). No S8 leg is detected under either reward;
  the verdict of both tests stays **not supported**.
- Comparator note: the as-shipped S8 runs trained on the rented CPU server; the matrix CrazyFlow S8 run of seed 1 trained
  on the i7-14700K host and is not bit-identical to the as-shipped seed 1 (final 93 both, best 90 against 91). Seeds
  2-5 are identical.

## Amendment 4 (2026-11-22, the PI's "go"; written before any code of this amendment and before any run): the gym-pybullet drag arm on host_A, against the matrix cells

(append-only; nothing above is edited. Where this amendment differs from an earlier line, that line stays as written.)

### A4.1 Why

Amendment 1 moved B1 to the rented cloud VM and compared its two arms with each other, because the VM does not reproduce host_A's training (Gate C) and the matrix cells were trained on host_A. The cost is that the paper's drag table (Table 6) and the matrix table (Table 4) now come from different hosts, and the VM base does not repeat the matrix: on S4 the VM base is 100, 0, 100, 100, 100 against the matrix 0, 100, 0, 100, 100 (same contract hash 198c7e00430ad533). On host_A, CPU training has repeated bit for bit wherever it has been checked (section 8a's replay at 32,768 steps on S1, S3, S4, S8). This amendment runs the drag arm on host_A, the matrix host, and compares it with the matrix cells, so that both tables rest on one host. It does not retract Amendment 1's result; the VM pair stays as recorded.

### A4.2 Step 1, the base check (no drag run starts before it passes)

Two matrix cells are re-run on host_A from scratch with the base physics, from the same tree as the drag runs: **gpb S4 PPO seeds 1 and 3** (the two seeds that flip between the VM base and the matrix). Tree `~/uav_phys` (DEPLOYED_COMMIT 75bfca79, the 216 files of `gate_ref_sum.txt`, pinned by sha before launch), interpreter `~/uav_v6/DRL-Drones/.venv/bin/python`, `UAV_ROOT=~/uav_phys`, one CPU per run, `OMP_NUM_THREADS=1`. Command per run, as the matrix's: `ablation_train.py --sim gpb --scenario S4 --algo ppo --seed {1,3} --timesteps 5000000 --spawn_jitter 0.1 --reward_mode course --course_K_P 80 --course_G 200 --course_C 500 --course_c_rem 1 --course_F 800` (no `--physics_variant`; base). The matrix runs they are compared with are `~/course_arm/arm/gpb_S4_ppo_s1` and `..._s3` (trained 2026-09-30 on host_A, `meta.json` `reward_mode course`, 4 x 2048, minibatch 256, 5 M).

**Bit-equal** means all three hold: (i) `evaluations.npz` of the two runs has equal `timesteps`, `results` and `ep_lengths` arrays (`numpy.array_equal`, no tolerance), the 15,000-step cadence over the 5 M steps; (ii) every tensor of the `final_model.zip` policy state dict is equal (`torch.equal`); (iii) the same evaluator (the tree's `ablation_eval.py`, 100 episodes, eval seed 900, jitter 0.1) scores the new `final_model.zip` and the matrix's `final_model.zip` to the same completion rate. **Pass** iff both runs are bit-equal. If either is not, the work stops, the differences are reported (which of (i)-(iii) fails, the first differing evaluation step), and no drag run is launched; whether to proceed anyway is the maintainer's and the PI's decision, not the runner's.

### A4.3 Step 2, the drag arm on host_A

gym-pybullet PPO with `--physics_variant gpb_drag` (the aviary's `Physics.PYB_DRAG`), scenarios **S1, S3, S4**, seeds 1-5 = **15 runs**, 5,000,000 transitions, spawn jitter 0.1, the matrix recipe and the matrix reward of each row (S1 and S3 `dnorm`; S4 `course` with K_P 80, G 200, C 500, c_rem 1, F 800), identical to the VM arm's drag setting (`launch_gpb_pair.sh`, sha 34f00cf2), same tree and interpreter as A4.2. One run per granted CPU, nice 10. Run names `gpb_S{1,3,4}_ppo_s{n}_gpb_drag_host_A`. Scoring: the tree's `ablation_eval.py` with `--physics_variant gpb_drag`, 100 episodes, eval seed 900, jitter 0.1, at `final_model.zip` (final, decides) and `best_eval_model/best_model.zip` (best, reported).

**S8 is not re-run.** The S8 task-reward pair (gpb base and drag, seeds 1-5) was trained and scored on host_A on 2026-11-10 (`resultsV4/arms/task_physics_gpb_drag`, train and eval host host_A, plant 4eac6643641775a5, `physics_variant` recorded per run); it already has an host_A base of its own (30, 37, 45, 30, 27; mean 33.8). The matrix S8 cell (33, 24, 39, 32, 23; mean 30.2) was trained on the rented host_B server and scored on host_A (`resultsV4/arms/task_s578_ppo/measures.csv`, `train_host host_B`), which is why it does not equal the host_A S8 base: it is the host effect this amendment is about, on the one scenario whose matrix cell was not trained on host_A. The S8 leg of the verdict is the existing host_A pair, base against drag, as registered in Amendment 3; the matrix S8 cell is not a comparator.

Where the S1, S3 and S4 matrix cells were trained (host_A, from the run records): S1 and S3 `~/v6_gpb_ppo_reunify` (2026-09-22), S4 `~/course_arm/arm` (2026-09-30).

### A4.4 Step 3, the reading (registered here, before any run)

Per scenario S1, S3, S4: the five drag seeds against the five matrix seeds of the same (scenario, PPO) cell, as published in `resultsV4/per_seed.csv` (final-model rows, headlines S1 Reach, S3 Track (gated), S4 design completion), by section 5's rule unchanged: two-sided exact permutation test of the difference of the two five-seed means (252 splits), detected iff p < 0.05 and |difference| >= 10 points. Decided at the **final** model; the best model is read by the same rule and reported. The classes and the verdict of section 6 apply with "the drag arm" and "the matrix cell": **supported** iff at least one of S3, S4, S8 is detected and S1 is not; **not supported** iff none of S3, S4, S8 is detected; **mixed** otherwise; a pair at floor on both sides (both means <= 5) is "both at floor" and a pair high on both sides (both >= 90) "both high". The S8 leg is read from the host_A pair of A4.3 (drag against its host_A base). A leg whose runs or payloads are incomplete or fail a record check is INCOMPLETE and not read.

Two controls, printed and decisive of nothing: (a) **matrix re-score**: the 15 matrix final checkpoints (and best checkpoints) are re-scored with the same evaluator and flags as the drag runs; the published value, the re-scored value and their difference are printed per seed, and the reading above is also printed against the re-scored matrix; if the two readings differ in class on any scenario the finding is reported as scorer-dependent for that scenario and the published reading stays the registered one. (b) **host context**: the VM arm of Amendment 1 (VM base against VM drag) and the matrix against the VM base, by the same rule, are printed beside the host_A reading as a description.

### A4.5 What goes into the paper under each outcome (for the maintainer; nothing is folded without the PI's word)

The host_A reading replaces the VM pair as the drag arm's headline only if the base check of A4.2 passes and every one of the 15 runs and 30 payloads passes its record check; the VM pair is then reported, if at all, as a host-replication. If the base check fails, the VM pair stays the reported arm and the paper's two tables remain on two hosts, with the base check's failure as the stated reason.

### A4.6 Not claimed

That drag has no effect at other speeds, scenarios, seeds or budgets; that a `not detected` pair is equal; anything about CrazyFlow's drag arm; that the VM arm was wrong (it is a paired comparison on one host, correct as such).

### A4.7 Erratum (2026-11-22, before any code ran): the best-model comparator

A4.4 says the best model is "read by the same rule" without naming the comparator. The published best-rule rows of the matrix are not the `best_eval_model` checkpoints for S1 and S3 (they are the return-screened v5-rule checkpoints), while the drag runs' best is `best_eval_model/best_model.zip`. The comparator of the best-model reading is therefore the matrix runs' own `best_eval_model` checkpoints, re-scored with the same evaluator and flags as the drag runs (control (a) of A4.4 produces them: `matrix_<S>_s<seed>.best.json`). The final-model reading (the one that decides) is unchanged: the matrix cells as published.

### A4.8 Corrections and additions after the audit (2026-11-22, before any run; the audit PASSED the base check and the drag launch with these)

(Append-only; where a line differs from an earlier line of this amendment, the earlier line stays as written and this one governs.)
1. **Seeds.** A4.2's "the two seeds that flip" is read as "two of the three seeds that flip between the VM base and the matrix on S4" (seeds 1, 2 and 3 flip: VM 100, 0, 100, 100, 100 against matrix 0, 100, 0, 100, 100). Seeds 1 and 3 are both 0 in the matrix, so check (iii) will most likely compare 0 with 0 and checks (i) and (ii) carry the base check.
2. **A crashed or failed run.** The kit never restarts or resumes a run. A drag run that crashes, is killed, or fails its record check is reported to the maintainer at once; a restart from scratch under a new name is the maintainer's decision and needs his word before the run is started; until a run of every seed of a leg is accepted the leg is INCOMPLETE and is not read (A4.4). A failed base-check run makes the base check FAIL (nothing is read, nothing launches).
3. **Limit of the base check.** It covers S4 (seeds 1 and 3). For S1 and S3 the statement that the host_A training repeats the matrix rests on section 8a's replay (32,768 steps, S1, S3, S4, S8, bit equal) and on the full-length 5 M repeat of matrix S3 seed 5 on host_A recorded in the gpb S3 seed-5 control (identical), not on this check; the matrix S1/S3 harness was not pinned at the time they were trained. A4.1's wording "wherever it has been checked" refers to those records and to Amendment 2's A2.13 (CrazyFlow, 20 of 20 runs identical over 5 M steps on host_A).
4. **S8 wording.** A4.3's "which is why it does not equal the host_A S8 base: it is the host effect this amendment is about" is read as "which is consistent with a host effect": the two S8 cells share the plant (4eac6643641775a5), the reward (task) and the 4 x 2048 recipe, and the records do not show that they share one training harness.
5. **Best model on S8.** The S8 host_A pair's per-seed file holds final-model rows only; the best-model reading is not made for S8 (the readout prints "not available"), and the verdict is decided at the final model as registered.
6. **Process environment.** The base check and the drag runs unset `OPENBLAS_CORETYPE`, `MKL_CBWR`, `ATEN_CPU_CAPABILITY` and `LD_PRELOAD` (the matrix launcher set none of them; an inherited one could change the arithmetic), and write `env | sort` into the base-check directory.
7. **No heat or load rule.** As in the TD3 and the Flightmare kits (maintainer, 2026-11-21): heat is reported, not acted on; nothing is throttled or killed by the kit; stopping is by the recorded process group only, on the PI's word.

## Amendment 5 (2026-12-01, written before any run of it): the S8 leg of `task_physics_gpb_drag` is retrained on the spawn-fixed environment

**Why.** The S8 pair of Amendment 3/4 (`arms/task_physics_gpb_drag`, base 33.8 / drag 31.8, p 0.71) was trained and scored on host_A under plant 4eac6643641775a5, whose S8 reset could place a moving obstacle on the drone's spawn point (97 of 500 final-checkpoint episodes ended at step 1 in `gpb_s8_spawnfix_ppo`). The registered reading is a paired test, and both arms ran on the same old environment, so the difference stands as a paired reading; but the two levels are not values of S8 on the fixed environment, and the PI (2026-12-01) asked for the pair to be retrained.

**What changes (one thing).** The environment: `UAV_ROOT=~/uav_gpbs8fix` (the `DynamicPursuitV5_env.py` of the spawn fix, sha256 74836cfe82b4cd96..., contract b7e8165b5b1071c9) instead of `~/uav_v6` (4eac6643641775a5). Nothing else: harness `~/s578_trial/harness` (ablation_train.py md5 17ccf281, ablation_eval.py md5 a1ba431c), PPO, task reward (K_P 80, G 200, C 500, c_rem 1, F 800), 4 envs x 2048, batch 256, 5 M transitions, jitter 0.1, CPU, one CPU per run, nice 10.

**Design.** Both arms, `--physics_variant base` and `--physics_variant gpb_drag`, seeds 1-5: 10 runs, on the same host (host_A) and the same tree, so the pair stays paired. The matrix cell `gpb_s8_spawnfix_ppo` is not used as the base (its seed 1 was trained on the host_E VM). Names `gpb_S8_ppo_s{1-5}_{base,gpb_drag}_sfx`. Kit, record check, gates and ETAs: `prereg/gpb_s8_retrain/PREREG.md`.

**Reading (unchanged rule).** Final model decides; the paired test and the detection rule of section 5 (exact permutation, p < 0.05 and a difference of at least 10 points); "not detected at five seeds per arm", never "no effect". The old S8 pair stays in the record as the old-environment reading; the paper's Table `tab:physics` S8 row is replaced by the new pair only after the reviewer's audit and the maintainer's fold. A run that fails its record check (contract not b7e8165b5b1071c9, reward or variant not the cell's, resumed) is reported and is not restarted without the maintainer's word.
