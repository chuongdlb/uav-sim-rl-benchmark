# E3 pre-registration: completion and one common clearance criterion on the same episodes, S5, S6, S7

Written Thu 2026-10-15 by a v6 worker for the orchestrator's audit, BEFORE any E3 rollout exists. Nothing here changes a manuscript number;
what goes into the paper is the PI's decision after the gate and the analysis.
Amended Fri 2026-10-16 00:06 +0700 on the orchestrator's audit of 90cff561, still before any E3 rollout: the primary safe completion is the
one common rule (section 6), and the run moves to CPUs 0-7 from a new run directory `~/e3run/uav_e1` (section 7). Evaluators, gate and the
files that go to host_A are unchanged (same sha256).

## 1. Question

The peer review of 2026-10-15 (item M1) notes that the S5/S6/S7 headline
"completion with no obstacle contact" uses each stack's native contact rule (0 m CrazyFlow and Flightmare, 0.22 m gym-pybullet, 0.15 m
IsaacLab, no counter on IsaacLab S7), and asks for completion AND one common clearance criterion computed on the same episodes. E2 measured
the minimum clearance of every episode on all four stacks, but its payloads carry no per-episode outcome, so the
conjunction cannot be formed from stored files. E3 re-runs E2's rollout and records, beside E2's clearance list, the per-episode outcome
flags. The claim it can support: **the share of episodes that completed the task and kept at least tau of clearance throughout, per stack,
under one tau**. Termination on contact still differs between stacks (IsaacLab ends an S5/S6 episode at the third counted contact), so it
is not "which simulator is safer".

## 2. Rows

E2's 120 rows exactly (`e2_run.select_rows`): the finals of the E1 manifest on S5 (harmonized arm) and S6 and S7 (course arm), four stacks,
PPO and TD3, seeds 1-5, eval seed 900, 100 episodes, spawn jitter 0.1. By evaluator: cpu_harm 30, course_ppo 15, course_td3 15,
course_ppo_s7nc 15, course_td3_s7nc 15 (CPU: 90); il_harm 10, il_course 20 (IsaacLab: 30). ProjectAirSim is not in E2 or E3.

## 3. What changes in the evaluators

`make_e3_evaluators.py` builds the E3 copies from the SAME seven pinned originals as E2 (full sha256 checked against
`e2/data/e2_expected_shas.json`), applies E2's patch unchanged (and refuses unless it reproduces E2's recorded copy byte for byte), then
inserts the E3 lines by E2's exact-anchor mechanism with E2's refusals (missing, doubled or already-patched anchor). Nothing is removed or
reordered; every added line reads a value the evaluator already computed for its own aggregates. `data/patches.diff` (original to E3) and
`data/patches_e2_to_e3.diff` (the E3 delta alone) show every line; `data/e3_expected_shas.json` records original, E2 and E3 sha256.

Five keys are added to every payload, each a list of exactly `episodes` (100) Python bools, or null for the whole list where the quantity
does not exist:

| key | CPU (`ablation_eval.py`) | IsaacLab (`eval_v6_isaac_sb3.py`) |
|---|---|---|
| `completed_per_episode` | `ep_done`, the flag behind `completion_rate` (S5 reach and not `is_collision(last)`; S6 every gate in order and not `is_collision(last)`; S7 every checkpoint in order, no contact clause) | S6/S7: the evaluator's `completed` array (course mode ANDs `colmax == 0` on S6; S7 has no counter). S5: the evaluator's own S5 predicate `reach_no_collision` from `design_completion`, closest approach < 0.5 m AND `colmax == 0`, recomputed per env from the same arrays |
| `completed_contact_agnostic_per_episode` | the same predicate without its native no-contact clause: S5 `ep_reach`; S6/S7 every gate or checkpoint in order (`seq`) | S5 the reach flag; S6/S7 `gm >= ngoals` |
| `contact_native_per_episode` | the env's own contact flag on ANY step: `ep_contact` in the two S7 copies (which keep it); elsewhere an added per-step accumulator over the same two info keys (`collision`, `obstacle_collision`), i.e. the keys `collision_rate_explicit` reads on the last step. Flightmare's `reason == "crash"` is not one of them | `colmax > 0` (the env's `_col_count`, max over the episode, the quantity behind `collision_rate`); **null on S7**, which keeps no counter |
| `reach_per_episode` | `ep_reach`: episode-minimum goal distance < `reach_thresh` (0.5 m) | finite `ep_min` < `reach_thresh` (0.5 m) |
| `native_success_per_episode` | **S5:** `is_success(last)`, the signal behind `success_rate`; null on S6 and S7 | **null everywhere: this evaluator reads no env success signal at all** (its payloads carry no `success_rate`) |

Line counts against the original: CPU +17 (+15 on the two S7 copies, which already keep `ep_contact`), of which 1 is E2's; IsaacLab +48,
of which 33 are E2's. Checked on the real originals by `test_make_e3_evaluators.py` when `E3_SRC` is set.

Note on the definition (ruling of 2026-10-16). On S5 and S6 `completed_per_episode` already contains the stack's native no-contact
clause (thresholds 0 / 0 / 0.22 / 0.15 m, and on CPU read on the last step only), so "completed and clearance >= tau" formed from it is the
native rule AND the common one, not the common rule alone (gym-pybullet S5/S6 at tau = 0.15 would in effect be judged at 0.22). The
contact-agnostic list exists so that the common criterion alone can be formed; it is the primary quantity (section 6).

## 4. The gate (per row; all must hold)

1. E2's judge (`e2_run.judge`), applied to the payload with the five E3 keys removed: every field of E1's `gate900` output for the row
   reproduced bit for bit (no float tolerance), the scorer stamp equal to the E3 copy's pinned sha256, the added keys exactly E2's
   (`min_clearance_per_episode`, plus `e2_checks` on IsaacLab), and E2's clearance and cross-checks passing.
2. All five E3 keys present; each a list of exactly `episodes` bools (type `bool`, not 0/1), except the nulls fixed above
   (`contact_native_per_episode` on IsaacLab S7; `native_success_per_episode` on IsaacLab and on S6/S7), which must be null. Any other added
   key fails (1).
3. Consistency with the payload's own rates, tolerance 1e-9 on CPU and 1e-6 on IsaacLab:
   mean(`completed_per_episode`) x 100 = `completion_rate`; mean(`reach_per_episode`) x 100 = `reach_success_rate`;
   mean(`native_success_per_episode`) x 100 = `success_rate` (CPU S5); mean(`contact_native_per_episode`) x 100 = `contact_any_rate`
   where that key exists (CPU S7), = `collision_rate` on IsaacLab S5/S6, and on CPU S5/S6 at least `collision_rate_explicit` (an any-step
   flag covers the last-step one; equality is not required there).
4. Per-episode logic: completed implies completed-ignoring-contact; S5: contact-agnostic equals reach; S7: contact-agnostic equals
   completed; IsaacLab S5: completed = reach and no counted contact; IsaacLab S6: completed = contact-agnostic and no counted contact;
   CPU S7: mean(contact-agnostic and no native contact) x 100 = `completion_rate_nocontact`.
5. Where E2's payload for the row is present under `<out>/e2gate900/` (a link to `~/uav_e1/e2gate900/`), `min_clearance_per_episode` and `e2_checks` equal it exactly
   (same seed, same rollout). The verdict records `e2_compared`.

A failing row is excluded from the analysis and listed. **Stop rule:** any row failing 1, 2 or 5 stops E3 for that evaluator family; a row
failing only 3 or 4 is reported with its defects before any analysis. Nothing is changed without an audited amendment.

## 5. Thresholds (fixed now, taken from E2)

An episode is safe at tau iff its minimum canonical clearance (vehicle centre to obstacle surface) is at least tau; contact is the
complement, strictly below tau (E2's rule). **Primary tau = 0.15 m; sensitivity tau = 0 m and 0.22 m.** None is chosen after the data.

## 6. Analysis (`e3_analyze.py`, on gate-passing payloads only)

**Primary quantity, the one common rule: safe completion at tau = `completed_contact_agnostic_per_episode[i]` AND
`min_clearance_per_episode[i]` >= tau**, at tau = 0.15 m. Why: the review asks for completion and ONE common clearance criterion; the
contact-agnostic predicate is the task (S5 reach the goal, S6 every gate in order, S7 every checkpoint in order) with no stack's own
contact rule, so the only contact criterion left is the common clearance. On S7 it equals `completed_per_episode` (S7 completion has no
contact clause on any stack). On CrazyFlow, Flightmare and IsaacLab S5/S6 it equals the native-clause version at 0.15 m because their
native thresholds (0, 0, 0.15 m) are at or below 0.15 m; only gym-pybullet (0.22 m) can differ. **Sensitivity:** the same at tau = 0 and
0.22 m, and "native contact clause and 0.15 m" = `completed_per_episode[i]` AND minimum >= 0.15 (completion as stored plus the common
clearance).

Per cell (stack, scenario, algorithm), per seed in percent of 100 episodes, then the five-seed mean and population std: completion (as
stored, `completion_rate`); safe completion (primary) at each tau; native contact clause and 0.15 m; contact at each tau; on S7 the stored
native contact-free rate where it exists (CPU). S5 adds reach, safe reach (reach and minimum >= tau, the same as the primary on S5), native
success and safe native success (CPU only). Orders: for each scenario and algorithm, the paper's detection rule
(`emit_v6_scoring.relation`, exact permutation test of the five per-seed values, p < 0.05 and at least 10 points), higher ahead, reported
as detected pairs only (A > B), never as chains, for completion, safe completion at the three taus, and native contact clause and 0.15 m.
Attainment per stack over its six S5-S7 cells, final checkpoint: attained if some seed is at least 50, reliable if every seed is. A cell
whose contact at 0.15 m is 100 in every seed has safe completion 0 by construction under both definitions (the script refuses
otherwise); it prints those cells and, with `--e2-report`, checks they are E2's (CrazyFlow S7 PPO and TD3, Flightmare S7 PPO). Outputs:
`e3_report.json`, `REPORT_E3.md`, and `safe_completion_rows.tex` (scenario, algorithm, the four stacks, ProjectAirSim "--"; each cell
"completion / safe completion at 0.15 m" with the primary definition, mean $\pm$ std).

## 7. Operations

**Where and when (ruling of 2026-10-16).** The E1 guards pin the CPU set recorded in the run directory's `cpuset.json` and refuse any
Blocks or `--sim pas` process whose affinity meets that set. `~/uav_e1` records 20-27 (E cores), and tonight four AirSim TD3 trainers hold
CPUs 16-27, so E3 does not run under `~/uav_e1`. It runs on **CPUs 0-7 (P cores) after 00:21**, when they free up, from a NEW run
directory `~/e3run/uav_e1` (`check_out_dir` needs the basename `uav_e1` and refuses only the protected trees; `e3run/` is not one). It
holds symlinks to E1/E2's inputs and its own fresh `cpuset.json`, written by the first run as `{"cpus": "0-7", "core_type": "P"}`;
E1's `cpuset.json` (20-27) is never read, and a later launch from the same directory on another CPU set is refused. Note the pas guard
also fires on an UNPINNED Blocks process (its affinity is every CPU); that refusal is correct and is not to be bypassed.

What is read through the links and what is written (checked by `test_e3_run.py::test_a_second_out_dir_of_symlinks...`, which builds
this layout in a tmp directory and runs E1's `check_out_dir` and `check_pins`, `stage_harness`, `check_pins_e3` and the phase with its
guards on CPUs 0-7): read through links `stored/` (the guard's per-row check), `gate900/` (the comparison), `e2gate900/` (gate item 5),
`ckpt/` (staged checkpoints of the off-host_A rows), `pins.json` (E1's evaluator and tool pins, re-checked by the guards). Written as real
files under `~/e3run/uav_e1`: `cpuset.json`, `launcher.pgid`, `e3/harness/`, `e3/pins_e3.json`, `e3gate900/`. Nothing is written
under `~/uav_e1`. `e2_run.check_pins_e2` is not on E3's path (E3 checks its own `e3/pins_e3.json`), so no `e2/` link is needed.

Slice: CPUs 0-7 under `taskset -c 0-7` (the guard compares the launcher's affinity with `--cpus 0-7`), nice 10 (added by the runner to
every evaluator command), `OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false` in the launcher environment (the evaluator environment adds
`OMP_NUM_THREADS=1` as E1 did), `--par 8` for the 90 CPU rows; the 30 IsaacLab rows run after the CPU rows in the same invocation, on
GPU 1 (`CUDA_VISIBLE_DEVICES=1`), one at a time, each after an idle wait (peer session's Kit context counts). Stop only by the recorded
process group (`e3_run.py stop --out ~/e3run/uav_e1`). Off-limits as in E2: ~/pas, ~/uav_pas, ports 8900-11000, ~/uavdt_runs,
~/uavdt_artifacts. Expected compute as E2: CPU rows about 1.3 min each on E cores in E2 (not measured on P cores), IsaacLab about 1 to 2
hours in all. Prerequisites already on host_A from E1/E2: `~/uav_e1/pins.json`, `~/uav_e1/stored/`, `~/uav_e1/gate900/`,
`~/uav_e1/e2gate900/`, `~/uav_e1/ckpt/`, and the seven originals at their E1 paths.

### Files to copy to host_A (into ONE flat directory, `~/e3run/tools/`)

| repo path | sha256 |
|---|---|
| e3_run.py | f727a57a010127cfd341372c69b30dbf3d7921ed4aad0121f2f9084e9a427913 |
| make_e3_evaluators.py | 6dd1b33d7be391efda655788b601562d6c26e0ab2d37c5ffc8035ab0020e959b |
| e3_expected_shas.json | 5e744400a712db4fe0c433f91a95c4e58b38553becd926fadf196bce21834a5e |
| e2_run.py | c4510e90c715478c6538f8b241513ac2ee0ab0390e8de778212e623ac6214fe0 |
| make_e2_evaluators.py | 75510b9646071f33fbc6d4b13832d05800776cac328518f0e3e86e8bdf4a6b1e |
| e2_clearance.py | dc061cdd01ee483529e2e2d8e946205b722b4b8ba018f88c1f57daa878b5468c |
| e2_expected_shas.json | fc17a04f1bf95ef0555c683b56bb0e1908548ed39e7698fb517677c984daea76 |
| e1_run.py | 3b4bfe8c59b2b25c3d620e13b447ee7ec64fdc74c8114798b9d7184f458cae8b |
| compare_e1.py | cb42aeaa8f76624620c784d00d83173f42bd1f02607d6bc31b66b7cb5ba3d1ed |
| e1_final_manifest.csv | c05e859479d142f5a692d56a113df988ac96176644b6af368f55e5c43f5ad748 |

The same list in `sha256sum -c` form, flat names: `host_A_files.sha256` (copy it too; `test_e3_run.py` keeps it in
step with the repo). The E1/E2 tools are byte-identical to the versions E2 pinned and ran (`e2/data/pins_e2.json`, `tools`).

### Command sequence on host_A

```bash
# 0. the run directory: links to E1/E2's inputs, nothing else (cpuset.json is written by the first run)
mkdir -p ~/e3run/uav_e1 ~/e3run/tools
ln -s ~/uav_e1/stored    ~/e3run/uav_e1/stored
ln -s ~/uav_e1/gate900   ~/e3run/uav_e1/gate900
ln -s ~/uav_e1/e2gate900 ~/e3run/uav_e1/e2gate900
ln -s ~/uav_e1/ckpt      ~/e3run/uav_e1/ckpt
ln -s ~/uav_e1/pins.json ~/e3run/uav_e1/pins.json
ls -l ~/e3run/uav_e1                                                       # five links, no cpuset.json yet
# 1. tools (the ten files above plus host_A_files.sha256, copied flat into ~/e3run/tools)
T=~/e3run/tools; O=~/e3run/uav_e1
cd $T && sha256sum -c host_A_files.sha256                                     # every line OK
python3 e3_run.py check --out $O                                           # manifest ok: 120 E3 rows; ... il_course 20, il_harm 10
python3 make_e3_evaluators.py --from-scripts --out ~/e3run/build --expect e3_expected_shas.json   # "build equals e3_expected_shas.json"
python3 e3_run.py stage-e3 --out $O --build ~/e3run/build                  # writes $O/e3/pins_e3.json: audit it before running
# 2. pilot, after 00:21 once CPUs 0-7 are free: four rows (cpu_harm, course_td3_s7nc, il_harm, il_course)
cd $T && OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false taskset -c 0-7 setsid nohup python3 e3_run.py run --out $O --cpus 0-7 --par 8 \
  --only gpb_S5_ppo_s1,cf_S7_td3_s1,il_S5_ppo_s1,il_S7_td3_s1 > ~/e3run/e3_pilot.launcher.log 2>&1 < /dev/null &
python3 e3_run.py status --out $O                                          # e3gate900: 4 verdicts, 4 ok; read $O/e3gate900/verdicts.jsonl
cat $O/cpuset.json                                                         # {"cpus": "0-7", "core_type": "P"}
# 3. the full 120 (the four pilot rows are skipped as finished; CPU rows first at par 8, then IsaacLab one at a time on GPU 1)
cd $T && OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false taskset -c 0-7 setsid nohup python3 e3_run.py run --out $O --cpus 0-7 --par 8 \
  > ~/e3run/e3_full.launcher.log 2>&1 < /dev/null &
python3 e3_run.py status --out $O
python3 e3_run.py stop --out $O                                            # only if needed: the recorded process group, nothing else
```

Back on the Mac, after copying `~/e3run/uav_e1/e3gate900/` to `data/e3gate900/`:

```bash
.venv/bin/python e3_analyze.py --data data/e3gate900 --out data \
  --e2-report e2_report.json
```

## 8. Not tested here

Termination semantics, spawn jitter above 0.1, observation noise, other eval seeds, ProjectAirSim. The CPU per-step contact flag is read
from the same two info keys on every step; whether every S5/S6 CPU env sets them on every step (rather than only at termination) is not
established here, so `contact_native_per_episode` on CPU S5/S6 is gated only against the last-step rate from below.
