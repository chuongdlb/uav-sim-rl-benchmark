# Reference controller under the reporting protocol, and the sensor check: PRE-REGISTRATION

Written 2026-11-03 by maintainer, after the PI's "go" of 11-03. external audit's advice of 11-03 was read; where this
text departs from it, the reason is given. Nothing below has run. No payload has been read.

## 1. Purpose

A reviewer can ask how a classical controller does on the eight tasks. The matrix has two trivial floors, zero action
and random action, and no controller that flies. This kit scores one classical reference controller on every task and
stack under the matrix reporting protocol. It is not an RL competitor and is never ranked against the learners.

The controller is **privileged**. It reads the true vehicle state, the true goal and gate positions, the true obstacle
map (S5, S6, S8), and a hand-written route through the fixed S7 maze. It uses no sensor model. external audit assumed it
had "no obstacle input". That is wrong for this controller: S5 and S6 plan an A* path over the true obstacle map, and S8
steers away from the moving obstacles.

## 2. The controller (fixed before any scored run)

The position loop is a PD loop in x and y and a PID loop in z, the s6_probe/align_v6 controllers carried over unchanged
(`align_probe.py`, classes RotorGeo and CfAtt, AST-identical to s6_probe.py):

| gain | value | where |
|---|---|---|
| position kp, kd | 2.0, 1.8 | all stacks |
| hold kp, kd (within the hold radius) | 2.8, 2.4 | all stacks |
| z integral rate, clip | 0.6, ±1.0 | all stacks |
| lateral acceleration limit | 2.2 m/s² | all stacks |
| vertical acceleration clip | ±3.5 m/s² | all stacks |
| attitude kr, kw | 25.0, 7.0 | rotor-level stacks (gpb, fm, pas), and IsaacLab (torque level) |
| yaw hold | −1.5·Δψ − 1.2·ω_z | rotor-level stacks and IsaacLab |
| rotor-pattern amplitude limit | 0.3 | rotor-level stacks |
| attitude-setpoint limit | 0.35 rad | CrazyFlow (attitude setpoints) |

The inner loop is the one each stack's command level needs: rotor patterns on gym-pybullet, Flightmare and
ProjectAirSim; attitude setpoints on CrazyFlow; body thrust and torque on IsaacLab. The map from inner-loop command to
angular acceleration is calibrated in-process at the start of each run, as RotorGeo and CfAtt already do. That is a
measurement of the plant, not gain tuning. IsaacLab gets a new class, TorqueGeo, with the RotorGeo attitude law and a
calibration of angular acceleration per unit torque command on each axis. ProjectAirSim uses RotorGeo unchanged,
with a state accessor for its env.

Gains are the same on every stack on purpose, so that the row measures the stacks and not tuning effort.

## 3. What it aims at, per scenario

| scenario | pilot | source |
|---|---|---|
| S1, S2 | fly straight to the live goal and hold there (hold gains inside 0.35 m) | new, small |
| S3 | aim point r(t) + (kd/kp)·ṙ(t) on the env's own figure-8 reference at the env clock | new, small; the S8 feed-forward form of align_probe |
| S4 | `course`: pure-pursuit follower through the gates | align_probe begin_pilot, unchanged |
| S5 | `reach`: A* over the true obstacles to the goal, then hold | align_probe, unchanged |
| S6 | `course`: A* through the gates over the true obstacles | align_probe, unchanged |
| S7 | `course`: the fixed S7_ROUTE through the canonical maze | align_probe, unchanged |
| S8 | `catch`: pursuit with obstacle repulsion | align_probe, unchanged |

All align_probe pilot arguments keep their align_probe defaults.

## 4. Protocol: the matrix reporting protocol

- Evaluator: a copy of `training/common/ablation_eval.py` (gpb, cf, fm, pas) with one added `--baseline pid` branch
  that builds the pilot at each reset and asks it for every action. A copy of `probes/eval_v6_isaac_sb3.py` for
  IsaacLab, with the same branch. Every other line is unchanged, and a test checks the diff against the source.
- 100 episodes, evaluation seed 900, spawn jitter 0.1.
- Each matrix row's objective, as `rm_for` in `probes/nulls_v6/nulls_v6.sh`: S1, S2 and S5 dnorm; S3 dnorm on
  gym-pybullet and absclip elsewhere; S8 absclip; S4, S6 and S7 the course reward with K_P 80, G 200, C 500, c_rem 1,
  F 800, which also sets the course episode endings. The objective changes only the reward and the episode endings,
  never what the controller does.
- The reported number per cell is the matrix headline (Reach S1, S2, S5; Track S3; contact-free completion S4, S6, S7;
  Catch S8), and the payload keeps every field the evaluator writes. One evaluation per cell: the controller has no
  training seed and no checkpoint.

## 5. Port acceptance, outcome-blind, before any scored run

On each stack, in the S1 env: hold the spawn point plus (0, 0, 0.5) m for 3.0 s, then a 1.0 m step in x for 4.0 s.
Pass if the position error at the end of each phase is under 0.15 m and the episode did not end. A failing port gets
at most two fix rounds, each a reviewable diff. After that the stack is reported as "not run", never with numbers
from another protocol (the 20-episode align_probe check included).

## 6. Second gain pair (one stack)

On gym-pybullet, all eight scenarios, kp 4.5 and kd 2.7. That keeps the damping ratio at 0.64 and raises the natural
frequency 1.5 times. The hold gains are unchanged. The supplement reports it beside the fixed-gain row. No third pair
is run.

## 7. Reading and reporting rules

- A supplement table gives the reference row per stack and scenario, next to the zero-action and random floors.
  Pairs that are not run show "not run". The caption defines privileged and lists the gains.
- Main text, one or two sentences: what the row measures, read as a reference, with no ordering claims against the RL
  cells. Never "solves" or "outperforms": the wording is "completes every episode under this protocol" and the like.
- If the reference completes a task, the text says the task can be flown with the true state and map on that stack.
  It does not say the task needs no obstacle avoidance, because the controller avoids obstacles from the true map.
- Caveats go in the Limitations section, once: no planner with sensing and no tuned per-stack PID were run.
- Paper text is written only after the PI has seen the numbers. Nothing is written to resultsV3.

## 8. Verification

- The S4–S8 pilots, run through the new path on align_probe's toy aviary, give the same action sequence as
  align_probe, step for step.
- The evaluator copies differ from their sources only in the declared hunks (a reverse-substitution test).
- A launcher dry run lists the 48 jobs (5 stacks × 8 scenarios, plus 8 gym-pybullet second-gain jobs) and their exact
  arguments.
- `verify_refctrl.py` checks every pulled payload: episodes 100, seed 900, jitter 0.1, baseline pid, the objective of
  its row, the scorer sha, and no error key.
- An independent audit reads the kit before anything is staged on a host.

## 9. Sensor check (part B, separate code)

For each stack's pinned release, in our harness's env where possible, try to create each sensor that Table 5 lists
(RGB, depth, segmentation, LiDAR, IMU) and read one frame. Record per sensor one of: runs, fails (with the error), or
not offered. Nothing is trained, and frame rates are not reported, because the five renderers cannot be set up alike.
Flightmare needs its Unity binary, and ProjectAirSim needs rendering on. Where a stack cannot be set up to render on
our hosts, the column says so. The result replaces the "Sensing, capability" row of Table 5 with a measured row.

## 10. Hosts

gym-pybullet and CrazyFlow may be built and smoke-tested on the Mac. Every scored run goes through runner on
host_A or host_F, on slots it reports free. Never use peer session's CPUs 0-7.

## Amendment 1 (2026-11-04, before any run; after the independent audit and its round-1 re-audit)

1. IsaacLab S4-S8 are built in a second round, after the IsaacLab S1 port acceptance (section 5) passes on host_A. Until
   then the launcher skips those five jobs and `verify_refctrl.py` reports them as "not run (not built)". If they are
   never built, the table shows "not run" for them, as for any pair that is not run.
2. The rate-frame check that `accept_ref.py` adds decides acceptance on ProjectAirSim only, whose controller reads the
   body rate. CrazyFlow's controller never reads the rate, so its result is recorded as information (re-audit N1).
3. Before ProjectAirSim numbers are read, each pas payload's contract hash is compared with the pas matrix evaluation
   payloads on host_A, and the md5 of the pas `ablation_train.py` used is recorded (re-audit N2).
4. The evaluator lineage, the harness pin (harness_td3 with HEAD's `ablation_train.py`) and the nulls_v6 anchor (zero-action
   gym-pybullet S5 and CrazyFlow S5, bit-equal) are as in README.md; the cpu lane starts no pid job until the anchor passes.

## Amendment 2 (2026-11-04, after the PI's "go both"; written before any S4 or S7 re-run, first-round S7 payloads unread)

1. **S4 speed (an error in section 3).** At align_probe's default course setting (L 0.8, L_gate 0.55, kp 2.0, kd 1.8,
   about 0.9 m/s) the route cannot be flown inside S4's 20 s horizon. In the first round every stack timed out after 3
   of 4 gates, as align_probe README item 11 had already recorded for gym-pybullet. S4 now uses align_probe's S4
   `course_fast` setting on all five stacks: L 1.1, L_gate 0.7, kp 2.6, kd 1.7 (`probes/align_v6/run_course_chain.sh:47`).
   The first-round S4 payloads are kept as records and are not reported. The gym-pybullet second-gain S4 run (kp 4.5,
   kd 2.7) finished inside the horizon and is not re-run.
2. **S7 route.** S7_ROUTE comes within gym-pybullet's 0.25 m contact distance on three legs and inside IsaacLab's
   contact rule (clearance under 0.15 m, an obstacle counting while the drone is within 0.5 m of its height range) on
   two, so its contact-free completion would be near zero on those stacks by route design. It is replaced by
   `S7_ROUTE_V2` in `ref_controller.py`, designed from the maze geometry alone (`s7_route_design/`):
   - Margin rule: at every point of the route, and at every altitude within 0.2 m of it, the distance to contact is at
     least 0.26 m under each stack's own S7 rule: gym-pybullet 3-D distance under 0.25 m; IsaacLab as above; CrazyFlow,
     Flightmare and ProjectAirSim inside the radius of an obstacle active at that height. On gym-pybullet, the binding
     stack, that is at least 0.51 m from every obstacle surface.
   - The CP1-CP4 waypoints sit 0.30 m from the checkpoint centres (capture radius 0.6 m). The route ends 0.46 m from
     CP5, where the pilot stops, so CP5 is captured on arrival. The checkpoints are checked against the live env at
     every reset, as S7_ROUTE's were (tolerance 0.31 m, 0.47 m for CP5).
   - Planning: A* on a 0.1 m grid with a clearance-weighted cost, then line-of-sight shortening at the same rule. The
     route has 19 waypoints and is 25.3 m long, at altitudes 0.6-2.5 m.
   - Timing check: a kinematic stand-in of the controller (align_probe's Follower, the section 2 outer loop, a
     second-order attitude response at kr 25, kw 7) completes it in 25.9 s at the S7 setting of item 3, 74% of the
     35 s horizon. On the S6 route the same stand-in was within 8% of the measured S6 episode lengths of all five stacks.
     The stand-in is a design check only and is never reported.
   - A route meeting the rule exists, so the fallback the PI approved (keep S7_ROUTE and explain the near-zero) is not
     used. The first-round S7 payloads stay unread and are not reported.
3. **S7 speed.** At the default course setting the stand-in needs 33.6 s for the new route, too close to the 35 s
   horizon. S7 uses align_probe's S7 `course_fast` setting: L 0.8, L_gate 0.55, kp 2.6, kd 1.7
   (`run_course_chain.sh:49`), which differs from the default only in kp and kd. The gym-pybullet second-gain S7 run keeps
   kp 4.5, kd 2.7, whose look-ahead is the same.
4. Section 2 still holds: the gains are the same on every stack. The course setting is chosen per scenario (S4, S7),
   never per stack. S1-S3, S5, S6 and S8 are unchanged and are not re-run.
5. **Runs.** 11 jobs: S4 and S7 at the fixed setting on all five stacks, IsaacLab S7 now built on the new route, plus
   gym-pybullet S7 at kp 4.5, kd 2.7. They write to a new output root (`JOBSET=a2`), so the first-round payloads are
   untouched. Section 4's protocol is unchanged. The harness is rebuilt, so the cpu lane re-runs the nulls anchor first.
   Port acceptance (section 5) is not repeated: it tests the S1 hold and step, and neither the controller law nor the
   plant changed.
6. **Verification.** Each payload records the course setting and the S7 route's sha256. `verify_refctrl.py --jobset a2`
   checks both against `ref_controller.py`, and a test checks the margin rule on the route against each stack's
   contact code.

### Amendment 2, erratum (2026-11-04, after the independent audit round 4, before any run)

- Item 1: the gym-pybullet second-gain S4 run **is** re-run (audit R4-1). Keeping it from the first round would leave that
  row's S4 at a different look-ahead from the fixed row, kept because its result was known. It flies kp 4.5, kd 2.7 at the
  S4 look-ahead (L 1.1, L_gate 0.7), as the code already does. Item 5 is therefore 12 jobs.
- Item 3: align_probe README item 11 had already recorded that on S7 only the faster variants finish within 35 s (R4-5).
- Item 6: the margin test runs on `s7_route_design/geom.py`; a second test checks geom.py's rule constants against the
  stack sources where they are present on the machine (R4-4).
- Verification adds (R4-3): `completion_rate_nocontact` present on every S4/S7 payload of the CPU stacks and pas and on
  IsaacLab S7; IsaacLab S7 `contact_check_mismatch_steps` and `contact_check_episode_mismatch` both 0; 100 S7 route
  entries. The launcher refuses an a2 output root that holds any payload without `amendment: 2` (R4-2).

## Amendment 3 (2026-11-04, before any part-B code)

Section 9 is extended. For each listed sensor that runs, also record whether the pinned release offers a sensor-error model for it, such as IMU noise and bias, camera or depth noise, LiDAR range noise or dropout, or sensor latency. Cite the file and parameter in the release that offers it. Then enable it with its default or documented example values and read one frame under the same seed as the noise-off frame. Per sensor, record one of: model offered and changes the frame; offered but fails, with the error; offered but leaves the frame unchanged; not offered. How close any model is to a real sensor is not measured, since that needs real sensor data. Section 9's other rules stand: no training, no frame rates, and 'not set up on our hosts' is recorded as such.

Erratum to Amendment 3 (2026-11-04, before the IsaacLab LiDAR noise run): where the release ships a model at zero with no documented example, a small stated value is used and recorded as ours; IsaacLab RayCaster drift_range (-0.05, 0.05) m.

## Amendment 4 (2026-11-22, the PI's "4 ok" via the maintainer; before any step-0 code and before any frame is read)

**Step 0 of the sensor-realism question, no training.** The 11-04 check showed that a sensor runs; it did not show that the sensor sees what the matrix scenarios contain. This step asks, per stack and in the HARNESS environment of S5 (the env `ablation_train.build_env` builds for the matrix runs, or for IsaacLab the harness env of its own scripts), whether the depth camera and the RGB camera image the S5 obstacles at all. If the obstacles exist only in the environment's reward and observation code (as IsaacLab's S5 states of itself: "modelled analytically (no USD geometry)"), a camera cannot see them, and a sensor-fidelity comparison on S5 would compare cameras that never see an obstacle.

**Setup (every stack).** Build the S5 harness env, reset with seed 900 and spawn jitter 0, and read the env's own obstacle list (centre x, y and radius of each cylinder). If the env exposes no such list, record `cannot_read` with the reason and stop for that stack. Take the first obstacle in the env's list. Place the camera on the horizontal line through the cylinder's axis, at horizontal distance D = 2.0 m from the axis, at height z = 1.5 m (the camera's own height; the cylinder is a vertical pillar), with the camera's optical axis pointing horizontally at the axis (so the cylinder is centred). If the stack's camera is the drone's, the drone is placed there by the stack's own reset-pose call and the stack's own camera mount is used (mount, field of view and resolution recorded). The expected range of the cylinder's near surface on the optical axis is E = D - r, where r is the obstacle's own radius. If another obstacle of the list lies within the camera's field of view in front of the target, the expected range is the smallest ray-cylinder intersection of the optical axis with any listed obstacle (computed from the list, not from the frame); the target is then that obstacle. The geometry (list, pose, E) is written to the record before the frames are read.

**Reference frame.** The same stack's S1 harness env (same plant, no obstacles), camera at the same pose, same seed. It supplies the "no cylinder" background of the same renderer and the same camera.

**Pass rule, depth (registered now).** Let w be the median of the central 5 x 5 pixels of the depth frame, converted to metres by the release's own documented conversion (the conversion and its constants are recorded; where the release's depth cannot be converted to metres, record `cannot_read`). Let tol = max(0.10 m, 0.05 x E). The stack **images the obstacle** iff (a) |w - E| <= tol, and (b) the same window of the reference frame differs from w by more than 2 x tol and is larger than w (the background is farther than the cylinder), and (c) both frames pass the part-B frame rule (finite, not constant). It **does not image the obstacle (obstacle not rendered)** iff the frames are readable and (a) fails. It is **cannot read through the harness env** iff the env gives no obstacle list, no camera, no pose-setting call, or an error that the record states.

**Pass rule, RGB (registered now).** The RGB frame (grayscale if the camera is grayscale) of the S5 setup and the reference frame are read; a second reference frame under the same seed gives the render-jitter floor j (the mean absolute difference of the two reference frames, 0 if identical). Let m be the mean absolute difference over the central 15 x 15 pixels of the S5 frame and the first reference frame, in grey levels of an 8-bit image (values scaled to 0-255 for float images). The stack **images the obstacle in RGB** iff m >= max(8, 3 x j); otherwise **does not**. A stack whose depth camera images the obstacle and whose RGB does not (or the reverse) is recorded as such.

**S6.** The same rule on one S6 gate, only if it costs no more than the S5 step on that stack: the target is the gate's frame bar nearest the camera, E from the env's own gate list. Otherwise S5 only, and the record says so.

**What is recorded per stack:** the status (`images`, `does_not_image`, `cannot_read`), the geometry, the window values, tol, E, w, the reference window value, the RGB statistics, the frames (at most 200 KB each, stride-decimated if larger, as in the 11-04 record) and their sha256, and the host and release. Flightmare: the harness obstacles are probably not in the Unity scene; the record states what is true, and no bridge to the scene is built. Nothing is trained, no frame rate is measured, no noise model is enabled. Where a stack cannot be set up to render on our hosts the record says so (section 9).

**Not claimed:** anything about how close a camera is to a real camera; anything about S5 in the stacks' training observations (the policies see the analytic obstacle sensor, not the images); anything about other scenarios beyond the one S6 gate.

### Amendment 4, clarification (2026-11-22, written after a read-only survey of the five stacks' S5 code and before any step-0 code or frame)

The survey found, from the environments' source, that only gym-pybullet creates the S5 cylinders as scene geometry (pybullet bodies, radius 0.45 m, height 6 m, `ObstacleNavigationPPO_env.py:123-136`); CrazyFlow, Flightmare, IsaacLab and ProjectAirSim keep them as arrays (centre x, y, a constant z, a radius) used for reward, observation and collision, XY only, "infinite cylinder". This does not replace the measurement: the step reads frames and applies the rule above, and the source reading is recorded as a reason, not as the result. Three points of the setup are made exact here.

1. **Which obstacle.** The first obstacle of the env's list whose camera position (D = 2.0 m on the -x side of its axis, same y) lies at least 0.6 m outside every listed obstacle's surface. Skipped indices and the reason are recorded. With seed 900 the choice is deterministic.
2. **Expected range from the camera's real axis.** After the stack places the camera, the probe reads the camera's actual world position and optical axis from the stack (pybullet eye position and view matrix, MuJoCo camera pose, USD camera pose, the camera's configured pose in ProjectAirSim). E is the nearest intersection of that axis with any listed obstacle, each treated as an infinite vertical pillar (the environments' own model), measured along the optical axis: E = t_xy / |cos(pitch)| for a pitched axis, where t_xy is the horizontal distance to the pillar surface and pitch is the axis's elevation. The depth value compared is the stack's own central-pixel depth in metres along the optical axis (planar or z-depth); where the stack's depth is a ray length, E is the same at the central pixel. Where a stack's camera cannot be moved to this pose, the record says which constraint and the status is `cannot_read`.
3. **Window and no-hit values.** The central 5 x 5 pixels (depth) and 15 x 15 (RGB); no-hit values (inf, -1, the far-plane saturation value of the stack, 65504 for float16) are kept as read: a window median at a no-hit value is a depth that differs from E, that is `does_not_image`, and the record states the stack's no-hit value.

The pass rules (depth, RGB), the reference frame and the three statuses are unchanged.

Clarification, point 4 (2026-11-22, written after the gym-pybullet development run, whose result does not depend on it, and before any other stack's frame was read): **no-hit values count as infinitely far in the comparison (b)**. Each stack declares its no-hit value (CrazyFlow -1, IsaacLab inf, ProjectAirSim float16 65504 where that is what the record shows, gym-pybullet's far-plane value 1000 m needs no declaration); a window median at a declared no-hit value is treated as +inf in conditions (a) and (b), so a background that is a no-hit is "farther than the cylinder" and a cylinder window that is a no-hit is a depth that differs from E. Nothing else in the rule changes.

Clarification, point 5 (2026-11-22, after the independent audit of the step-0 code and before any recorded frame; no recorded frame existed at that time, only development runs):
1. **Statuses.** (a) true and (b) false (the window is at the expected range but the background window of the same camera is not farther by more than 2 x tol) is `does_not_image`: the obstacle is not distinguished from the background. A frame that fails the frame rule (NaN, constant, undeclared inf, every pixel a no-hit value) is `cannot_read`; so is any case where the comparison is not made on the registered setup: the camera eye of the S5 and the reference read differ (in env-local coordinates), the two IsaacLab runs have different environment origins, the S5 obstacle list read in the pose pass differs from the one read in the frame pass, or the S5 and reference cameras were not both read at the registered pose. These are recorded with the reason.
2. **Same pose** means the same env-local eye and axis in the S5 and the reference read; where a stack has an environment origin (IsaacLab), both reads use one environment per process (`num_envs = 1`) and the two origins must be equal.
3. **Jitter floor j.** The mean absolute difference over the central 15 x 15 pixels of two reads of the reference scene at the same pose that differ by a render: a second render in the same process for gym-pybullet, CrazyFlow and ProjectAirSim; a second Kit process (a second S1 reference run) for IsaacLab, because the reference and the S5 frames come from different processes. j is never taken from two reads of the same buffer.
4. **RGB arithmetic.** Colour frames are converted to grey by the mean of the first three channels; frames in [0, 1] floats are scaled to 8-bit once, by the S5 frame's dtype and range, and the same scaling is applied to every frame of the comparison.
5. **Order and records.** The geometry (obstacle list, camera pose read from the stack, E, tolerance) is written to `<stack>_step0_geometry.json` before any frame statistic is computed; every record carries the sha256 of `step0lib.py` and of the probe file, the host and the release; the S6 line of every record says "S6 not run (S5 only)". Output files are never overwritten (a probe refuses an existing record before it writes a frame). Records are written as standard JSON (inf as the string "inf").
6. **Positive control (evidence only, decides nothing).** For gym-pybullet, CrazyFlow and IsaacLab one more frame is read at the same eye with the optical axis pitched 30 degrees down; the central depth window should read 1.5 / sin(30 deg) = 3.0 m (the floor) within 0.15 m. It shows that the stack's depth unit and camera axis are read correctly, so that a `does_not_image` is not a unit or axis error. A failed control is reported as such and does not change the status.
Clarification, point 6 addendum (2026-11-22, after a development run, before any recorded frame): where an obstacle of the list lies on the pitched axis before the floor (gym-pybullet's cylinder is 1.55 m away, so the pitched ray meets it at 1.55 / cos 30 deg = 1.79 m), the control's expected value is the smaller of the floor distance 3.0 m and the nearest obstacle's along-axis distance computed from the list by the same `expected_range`; the tolerance is max(0.15 m, 5% of the expected value). The control stays evidence only.
Clarification, point 6, second addendum (2026-11-22, after a second development run, before any recorded frame; it replaces the first addendum's rule): the positive control is read in the **reference (S1) environment** of each stack, where no obstacle exists and the floor is the only surface on the pitched axis, so the expected central depth is always the floor distance 1.5 / sin(30 deg) = 3.0 m, tolerance 0.15 m. (In the S5 environments an analytic obstacle is not geometry and cannot be on the axis, and gym-pybullet's real cylinder would be: reading the control in S1 avoids both cases.) For gym-pybullet the pitched S5 read is also recorded as supporting evidence (its central depth should equal the cylinder's along-axis distance computed from the list); it decides nothing.
Clarification, point 7 (2026-11-22, after the second independent audit round, before any recorded frame): (1) **ProjectAirSim's reference is identical by construction.** The harness scene config has no scenario input (airframe.scene_config() writes the robot actor only, for every scenario), so the S5 and the S1 reads load the same scene: the depth rule's condition (b) cannot be met and RGB differs from the reference only by render jitter; the ProjectAirSim record states this, its status rests on (a) and on the scene config holding no object besides the robot actor, and it carries no positive control (point 6 covers gym-pybullet, CrazyFlow and IsaacLab). (2) **ProjectAirSim read pose.** The drone's pose at the time of each read is read back with `get_ground_truth_kinematics` (converted by `ned_kinematics_to_hub`) and the status is `cannot_read` unless the position is within 0.01 m of the hold and the attitude is the identity within 1e-3 in both scenes. (3) **CrazyFlow RGB.** The RGB renderer's own camera position (mj_data.cam_xpos after each render) must equal the eye read from mjx_data within 1e-3 m for both the S5 and the reference render; otherwise the RGB status is `cannot_read` (depth is unaffected). (4) **Flightmare evidence.** If the pybind module cannot be imported or the C++ source is not found, the record says the evidence is incomplete (status `cannot_read` with that reason, `in_unity_scene` unknown); the quadrotor-only claim is the quoted text of addObjectsToUnity and the render-off claim is the quoted wrapper line. (5) **Records without a verdict.** A run that cannot produce a record (an IsaacLab Kit run that does not finish, no eye chosen) writes `il_step0.json` through the finalizer with status `cannot_read` and the reason. (6) **Code shas** cover every file that reads or judges a frame: for IsaacLab `probe_il_read.py`, `probe_il_finalize.py`, `run_il_step0.sh` and `step0lib.py`; for ProjectAirSim both phase files.

## Amendment 5 (2026-11-22, the PI's "go" via the maintainer; before any recording and before any Allan curve is read): IMU noise statistics, step 1

**Question.** How close is each stack's simulated IMU to a real MEMS IMU in its noise statistics? Step 1 only: no training; the PI decides step 2 (retraining pas S3 PPO with IMU-derived body rates) after seeing step 1. Amendment 3 recorded that ProjectAirSim's IMU model changes the reading and that IsaacLab offers no sensor-level IMU model; it did not measure how close any is to a real sensor. The PI's decision (2026-11-22, "a"): **no dataset is downloaded**; the real reference is published values and datasheets, cited by document and table.

**Sim recordings (vehicle at rest).**
- **ProjectAirSim 1.0.1**, the 11-04 probe's robot (harness airframe copy with an `imu` sensor entry), at rest on the ground in the loaded scene unless it does not come to rest within 5 s of sim time (then held at a fixed pose by the stack's own kinematics call, which is recorded). Two variants: (a) the release's documented example values (the ones used on 11-04: accelerometer velocity-random-walk 2.3e-3, tau 800, bias-stability 3.53e-4; gyroscope angle-random-walk 1.027e-4, tau 500, bias-stability 2.23e-5, turn-on-bias 0), (b) the release defaults (the IMU entry without those keys; the values the release applies are recorded from its `ImuParams`). The IMU's output rate is read from the record (timestamps), not assumed.
- **IsaacLab 6.1.14** `ImuCfg` on the S1 harness env (as in 11-04), on the ground at rest if the vehicle comes to rest (angular speed < 1e-3 rad/s within 5 s of zero action), else held at a fixed pose by writing the root state every step; recorded. The release has no sensor-level IMU noise model (expected ideal). The rate is the env step rate; recorded.
- **gym-pybullet-drones, CrazyFlow, Flightmare:** no IMU is offered (11-04); the record says "no IMU; state passthrough" and no Allan curve is made. (gpb's BetaAviary packs the true body rates and zero acceleration for Betaflight; that is state, not a sensor reading.)
- **Length.** The target is at least 1 h of sim time per recording at the IMU's rate (the length is stated). If a recording of that length costs more than 3 h of wall time on one core, the longest recording within that budget is used and its length is stated; the Allan curve is reported only for tau up to N/9 samples, and a curve whose minimum is not interior is reported as "minimum not reached" (value at the longest tau given).

**Allan deviation (one registered implementation, validated before any sim data is read).** Overlapping Allan deviation of each axis' rate signal (gyro: rad/s; accelerometer: m/s^2) at the recording's sample rate fs: sigma^2(tau = m/fs) = 1/(2 (N - 2m + 1)) sum_i (ybar_{i+m} - ybar_i)^2 over all i, ybar the m-sample mean, m on a grid of 25 values per decade from 1 to N/9. Read-outs per axis: **noise density** N0 (angle random walk for the gyro, velocity random walk for the accelerometer), the curve value at tau = 1 s when the local slope of the curve between 0.5 s and 2 s lies in [-0.6, -0.4] (the -1/2 line), otherwise "not on the -1/2 line at 1 s" and no value; **Allan minimum** sigma_min and its **tau_min** (the "bias instability" read-off; no division by 0.664 is applied, so it compares with datasheet "in-run bias stability" read as the curve minimum); whether the minimum is interior; and a rate-random-walk coefficient K only if the curve has a +1/2 slope region (reported, not compared). A signal whose Allan deviation is below 1e-12 at every tau (a noise-free, constant signal) is reported as **ideal: zero**.
**Validation (before reading any sim record).** `allan.py` is tested on synthetic signals with known parameters: white noise of density N (recovered N within 3%), a rate random walk of coefficient K (recovered K within 8%), white noise plus random walk (the minimum's tau within 15% and its value within 10% of the analytic tau = sqrt(3) N / K and sigma_min = sqrt(2 N K / sqrt(3))), a constant signal (ideal, zero), and a signal with a constant offset (unchanged curve).

**Real reference (primary sources only; nothing downloaded).**
- TUM VI benchmark, IROS 2018 (DOI 10.1109/IROS.2018.8593419; the IMU is a Bosch BMI160 at 200 Hz, paper Table II and Section III-C): the project page's own Allan analysis of its static recording, noise density read at tau = 1 s: accelerometer 1.4e-3 m/s^2/sqrt(Hz), gyroscope 8.0e-5 rad/s/sqrt(Hz); bias random walk read at tau = 3 s: 8.6e-5 m/s^3/sqrt(Hz) and 2.2e-6 rad/s^2/sqrt(Hz) (https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset). These are values of a measurement of a BMI160, not a datasheet.
- Bosch Sensortec BMI160 data sheet BST-BMI160-DS000-09, Revision 1.0, 25 November 2020: Table 3 (gyroscope) output noise density n_G,nD typical 0.007 deg/s/sqrt(Hz) (at 10 Hz; = 1.222e-4 rad/s/sqrt(Hz)); Table 2 (accelerometer) output noise density n_A,nd typical 180 and maximum 300 ug/sqrt(Hz) (= 1.765e-3 and 2.942e-3 m/s^2/sqrt(Hz), g = 9.80665 m/s^2). The data sheet gives no bias-stability figure (it gives zero-rate and zero-g offsets), so it supplies no reference for the Allan minimum.
- Analog Devices ADIS16448 data sheet (the IMU of the EuRoC MAV visual-inertial unit, 200 Hz; EuRoC project page): the in-run bias stability and the noise figures of its specification table, to be read from analog.com. If the document cannot be read by the time of the readout, the ADIS16448 reference is recorded as "not obtained" and the reference range is the other sources'; nothing is filled in from memory.
- UZH-FPV (Snapdragon Flight board): neither the ICRA 2019 paper (Delmerico et al., DOI 10.1109/ICRA.2019.8793887) nor the dataset site names the IMU chip, so no datasheet can be cited; it is not used and the record says so.

**Readout (registered here, before any sim record is read).** Per stack (PAS example, PAS defaults, IsaacLab) and per axis (gx, gy, gz, ax, ay, az): the sim value of (i) noise density and (ii) the Allan minimum against the **real range**: the minimum to the maximum of the reference values listed above for that quantity and sensor (gyro noise density: BMI160 typical, TUM VI measured, ADIS16448 if obtained; accelerometer noise density: BMI160 typical and maximum, TUM VI measured, ADIS16448 if obtained; Allan minimum: ADIS16448 in-run bias stability if obtained, otherwise "no reference"). Label **below** (sim < range minimum), **within**, or **above** (sim > range maximum), and the **ratio** sim / nearest bound (1 within; 0 for an ideal signal, labelled "below, ideal"). No pass or fail on "realistic" is given; the table is a measurement for the rubric. A figure shows the sim Allan curves with the reference values marked. Not claimed: that the sim IMU is representative of any particular real IMU beyond these numbers; anything about the IMU in flight (vibration, temperature, motion); anything about CrazyFlow, Flightmare or gym-pybullet.

### Amendment 5, clarification (2026-11-22, after a development read of the ProjectAirSim IMU topic's rate and speed (no noise statistic was computed), before any registered recording)

1. **Rest condition on ProjectAirSim.** The harness airframe disables collision with the scene (airframe.py: "every floor, obstacle and gate rule is client-side"), so a vehicle cannot rest on the ground in that scene: it would fall. The registered fallback applies: the vehicle is **held at a fixed pose** (hub frame (0, 0, 0.5), identity attitude, zero twist) by the stack's own `set_ground_truth_kinematics` call made before every 240 Hz physics step. The record states this. The IMU of this stack publishes one message per physics step (the development read showed 240 per simulated second; the registered record measures the rate from the message time stamps).
2. **IsaacLab step rate.** The S1 harness env steps physics at 240 Hz with decimation 8; a script can read the IMU data only after an env step, so the recorded IMU series has the env step rate (30 Hz, from the env's own `step_dt`), each sample being the sensor's value at the last physics step of the interval, not an average. The record states it. The Allan curve is then valid for tau >= 1/30 s.
3. **Ground rest on IsaacLab** is tried first (zero action for 5 s of env time; at rest if the body's angular speed stays below 1e-3 rad/s and the base height changes by less than 1e-3 m over the last 2 s and no env reset occurred); if the vehicle does not come to rest, it is held by writing its root pose and zero velocity every env step. The record states which.
4. **The release defaults** of the ProjectAirSim IMU (variant b) are the values the release's `ImuParams` assigns when the config entry omits the noise keys; the record quotes them with the file and line read from the pinned release source tree (`~/pas/repo`).

### Amendment 5, clarification 2 (2026-11-22, after the independent audit and before any registered recording; the only readings so far are a 60 s ProjectAirSim development recording and a 30 s IsaacLab one, whose Allan curves were not computed)

1. **Validation, restated as measured.** The synthetic validation (`test_allan.py`, 40-seed sweeps by the audit) supports: noise density N0 within 3% (40 of 40 seeds, white noise alone and with a random walk); Allan minimum sigma_min within 10% in 95% of seeds when tau* = sqrt(3) N / K is at most T/100 (T the recording length); **tau_min within about +-30%** (5th to 95th percentile -18% to +29% at tau* = 29 s, T = 1 h), not 15%; the rate-random-walk coefficient K within 8% where the curve has a +1/2 region (the read-out fits tau >= 2 tau_min and needs an interior minimum). Where the tau* of a recording is nearer to T/20 the minimum is poorly determined: the record then says so (interior-minimum flag, and the measured tau_min is reported with that caveat). The validation case was changed from tau* = 173 s to 29 s before any sim data was read, because one realisation at tau* = T/21 gave tau_min 22% off.
2. **Convention.** A data sheet "noise density" is a one-sided amplitude spectral density (ASD) in unit/sqrt(Hz); for white noise the Allan deviation at tau is ASD / sqrt(2 tau), so the Allan-read noise density N0 = sigma(1 s) equals ASD / sqrt(2). **Primary comparison:** the real range is built on the Allan scale: the BMI160 data sheet values divided by sqrt(2) (gyro 8.64e-5 rad/s/sqrt(Hz); accelerometer 1.248e-3 typ, 2.080e-3 max m/s^2/sqrt(Hz)) and TUM VI's published Allan values as they are (8.0e-5, 1.4e-3). **Sensitivity:** the same labels with the data sheet values taken as they stand (no division). Both columns are printed; the primary one is the label of record.
3. **ProjectAirSim defaults variant (b).** The release's loader skips the noise-parameter load when the `accelerometer` or `gyroscope` key is absent, and the bias state members have no initialisers (core_sim imu.cpp), so the white-noise terms take `ImuParams` defaults but the bias random walk and starting bias are undefined. Variant (b) is therefore recorded and labelled as what it is ("white-noise defaults; bias terms not initialised by the release"); a non-finite column is refused and the variant is reported as such; the Allan minimum of this variant is not interpreted.
4. **Recording length.** ProjectAirSim: 4 h of sim time per variant (the configured accelerometer and gyroscope models have tau* near 320 s and 180 s, so 1 h gives an interior minimum in fewer than half of the realisations; at about 8 times real time, 4 h costs about 30 min of wall time, inside the 3 h budget). IsaacLab: 1 h (no noise model is offered; the length cannot change the label).
5. **ProjectAirSim record gates.** The recording is valid only if the messages received equal the physics steps, every time-stamp difference equals the step (4,166,667 ns), the time stamps strictly increase and every column is finite; otherwise it is marked invalid and no Allan curve is read from it.
6. **IsaacLab record gates.** The env's time-limit truncation is disabled (episode length longer than the recording) and the recording is valid only if no reset occurred; the first sample after the rest test is dropped; `lazy_sensor_update` is set to False so that the IMU is evaluated at every physics step (its finite-differenced acceleration divides by the physics step), and the record states the setting; the series is read at the env step rate (30 Hz) as registered.
7. **Numerical ideal.** A signal whose Allan deviation is below 1e-6 (SI: rad/s or m/s^2) at every tau is labelled "ideal (numerical residue)" (float32 jitter around 1e-7 appears when a vehicle is held kinematically); only below 1e-12 is it "ideal: zero".
8. **Noise-off control** (ProjectAirSim with every noise term 0): expected ideal (the 11-04 off read: gyro exactly 0, accelerometer constant at the weight term); if it is not ideal, the excess is the measurement chain's own noise and is reported as such; it is a control row, not a stack row.
9. **Predicted values for ProjectAirSim.** The ProjectAirSim model is white noise plus a bias random walk of coefficient K = bias_stability / sqrt(tau); the readout prints the configured white-noise value, the Allan-scale prediction (configured value divided by sqrt(2) when the release's parameter is an ASD), tau* and sigma_min predicted from the configured values, beside the measured ones. Differences are reported, not judged.
10. **Interior minimum rule** (as coded): the curve minimum at index i of n points is interior iff 2 <= i < n - 2.
11. **K claim withdrawn and restated (2026-11-22, before any registered recording).** A 20-seed sweep of the validation case (tau* = 29 s, T = 1 h) gave a K error with a standard deviation of about 12% (mean -1% to -3%) for the estimator median(sigma / sqrt(tau/3)) over tau >= 2 tau_min, and a fitted slope that ranges from 0.19 to 0.77 over seeds: the "+1/2 slope" gate cannot be applied reliably and the 8% claim in item 1 is withdrawn. The read-out reports K (no slope gate) when the minimum is interior and the region tau >= 2 tau_min holds at least 5 curve points, with the uncertainty above; K is reported, never compared with a reference.
12. **Item 3 corrected (2026-11-22, after a development attempt, before any registered recording).** The robot-config schema requires all four keys of the `accelerometer` and of the `gyroscope` object (`velocity-random-walk`/`angle-random-walk`, `tau`, `bias-stability`, `turn-on-bias`), so a config that omits them is rejected by the release's own validator; variant (b) cannot be "the entry without the keys". Variant (b) is the release's `ImuParams` defaults **written out explicitly** (core_sim/include/core_sim/sensors/imu.hpp lines 33-50): accelerometer velocity-random-walk 0.24 x 9.80665 / 1000 = 2.3536e-3, tau 800, bias-stability 36e-6 x 9.80665 = 3.5304e-4, turn-on-bias "0 0 0"; gyroscope angle-random-walk 0.3 / sqrt(3600) x pi / 180 = 8.7266e-5, tau 500, bias-stability 4.6 / 3600 x pi / 180 = 2.2301e-5, turn-on-bias "0 0 0". With every key given, the loader initialises the bias state, so the uninitialised-state concern of item 3 does not arise; variants (a) and (b) then differ only by the rounding of the documented example values (2.3e-3 against 2.3536e-3, 1.027e-4 against 8.7266e-5 for the gyroscope: a 15% difference in the ARW).
13. **Corrections after the re-audit (2026-11-22, before any registered recording).** (a) Item 9: the release's noise parameters are on the Allan scale: the ProjectAirSim IMU draws each sample with sigma = parameter / sqrt(dt) (core_sim imu.cpp), so the Allan deviation at 1 s of the white part equals the configured value (a 864,000-sample simulation of that model at 240 Hz gave a ratio of 1.010); the prediction therefore uses the configured white-noise value **without** the division by sqrt(2): N = configured, K = bias_stability / sqrt(tau), tau* = sqrt(3) N / K, sigma_min = sqrt(2 N K / sqrt(3)). The division by sqrt(2) applies only to data sheet spectral densities (item 2). (b) Item 1: the "K within 8%" clause is withdrawn (item 11). (c) Item 8: "constant at the weight term" reads "constant (the rotor thrust term)". (d) Item 3 is superseded by item 12; the `defaults` variant has every key and its prediction is printed like the others. (e) The IsaacLab series is point-sampled at 30 Hz: a noise density read from a 30 Hz point-sampled series of a white-noise signal is sqrt(8) times that of the 240 Hz sensor; the IsaacLab channel has no noise model, so the label does not change, and the record says so. (f) The dt gate compares the integer time-stamp differences exactly with the step (4,166,667 ns). (g) The IsaacLab record states the value of `lazy_sensor_update` and the episode length the env actually used, and the run is invalid unless the env's own maximum episode length exceeds the recording by 5 s.
14. **First IsaacLab recording invalid; procedure fix (2026-11-22 18:15 host_A, before the second recording).** The first 1 h IsaacLab recording (`imu_step1_il`, 108,000 samples) was marked invalid by gate 6 (two env resets during the recording; no npz was written, so no Allan curve was read from it; its json is kept). Cause: IsaacLab's `DirectRLEnv.reset` initialises `episode_length_buf` to a random value in [0, max_episode_length) to desynchronise environments, so a time-limit truncation can occur at a random step well before the extended episode length. Fix: `episode_length_buf` is set to zero after every `env.reset` in the recorder, and the validity gate stays (no reset in the recording). The second recording uses the same code otherwise and the same registered length (1 h).
