#!/usr/bin/env python3
"""Emit the manuscript's v6 result-table row blocks from resultsV3 (Stage 12).

    .venv/bin/python analysis/emit_v6_tables.py            # write tables/ + summary.json
    .venv/bin/python analysis/emit_v6_tables.py --check    # diff main.tex/supp blocks, exit 1 on drift
    .venv/bin/python analysis/emit_v6_tables.py --paste    # rewrite the marked blocks in place

the PI, 2026-10-03 (gates.md de02608): v6 replaces v5 and v5 is dropped; every matrix cell shows both
checkpoint rules, "final / best", each mean +- sample std (divisor n-1, revision r40; before r40 the population std); S4/S6/S7 are scored on course completion and
come from the course-reward arm; the harmonized-reward S4/S6/S7 results go to the supplementary.
Review response 10-16: in the MATRIX block (Table 4) and the recipe table (Table 7) the final checkpoint is primary: upper line
"mean +- std" at table size, lower line the best-checkpoint MEAN ONLY in \\scriptsize (its per-seed values and stds are in the
supplement, Tables S14 and S22). The bold rule is unchanged and applies to each line. The supplementary blocks keep both stds.

BLOCKS (each pasted between `%% V6_<NAME>_BEGIN` / `%% V6_<NAME>_END` markers):
  MATRIX      main.tex  tab:harmonized_matrix  S1/S2/S3/S5/S8 harmonized headline, S4/S6/S7 course completion
  COMPLETION  supp      stab:completion        design completion on the five harmonized-reward scenarios
  PROGRESS    supp      stab:progress          course arm: gates/CPs passed, >=1 gate, explicit contact (S6/S7)
  HARM467     supp      stab:harmonized_s467   harmonized reward on S4/S6/S7: Reach, completion, progress

SOURCES -- the only ones, and which scenario reads which:
  harmonized  resultsV3/per_seed.csv (final), resultsV3/v5rule/per_seed.csv (best)       S1/S2/S3/S5/S8 + supp
  course      resultsV3/arms/course_f800_{ppo,td3}/{,v5rule/}per_seed.csv + measures.csv S4/S6/S7
The CSV `value` is cross-checked against the payload its `source` names; secondary measures are read
from that payload (harmonized) or from measures.csv (course, itself cross-checked against the payload).

REFUSES (exit 1, nothing written) on any of:
  * a cell without exactly seeds 1-5 under either rule;
  * a contract hash fold_v3._hash_ok does not allow for the cell (single source: check_stage11_run.want_for);
  * protocol != v6, jitter != 0.1, episodes != 100, eval seed != 900, uav_root not ending in uav_v6;
  * a checkpoint rule that is not the file's rule (final_model under final, v5rule_* under best);
  * a harmonized row trained or scored on the course reward, or a course row that is not;
  * the wrong metric for the scenario (S3 track-gated, S8 catch, S4/S6/S7 course = completion_rate, else reach);
  * a missing payload, a payload carrying an `error` key, or a payload whose identity or headline
    disagrees with its CSV row.

Sample std (ddof=1, revision r40: reviewers asked for the sample SD; every earlier aggregator in this repo used ddof=0). Bold: matrix = row maximum per rule
(final and best judged separately), suppressed when that maximum is within 5 points of zero; completion =
absolute level >= 50; progress/supp: none.

IsaacLab design completion on S1/S2/S3/S5: the v6 IsaacLab evaluator did not record it, so it is 0 by construction
on every seed whose superset headline is 0, read from the accepted IsaacLab re-score otherwise, and `--` until that
re-score exists (see _overlay). Its S8 completion is `catch_success_rate`, the same 0.5 m / 1.0 s predicate the CPU
evaluator names `catch_0.5m_1.0s` (equal on all 60 CPU S8 payloads, checked here on every run).
S7 course headline: contact-free completion from the accepted S7 re-score (see _overlay).
Re-run gate: fm S6 TD3 seeds 2 and 4 are being re-run fresh; while their course rows are still the resumed ones,
their cell prints `--` and --paste refuses (RERUN_PENDING).

TASK KIND (r73a groundwork; the default sources do NOT use it yet). The task-reward arm of S5/S7/S8 (resultsV4/arms/task_s578_
{ppo,td3}/{,v5rule/}per_seed.csv, all five stacks in one file per algorithm, metric task_completion_rate) loads as kind "task" when
sources[("task", rule)] names it: `default_sources(task_arms=DIR)` or `--task-arms DIR`. Its rules:
  * a task row is refused in the harmonized and course tables (and a harmonized or course row in the task table): the kind is decided
    from BOTH reward fields of the row and the payload, never from "is it course" alone (risk 1: a task row used to load silently as
    harmonized because only `course` was tested);
  * the headline is task_completion_rate and nothing else; the payload must be a task payload, and it is the completion itself
    (compl = head), so no overlay is ever needed or applied to it (risk 6: _overlay touches only the earlier S7 course rows and
    refuses to leave a task row changed);
  * S8: the payload's Catch must equal task completion exactly on IsaacLab, and on the CPU stacks within the payload's recorded
    task_s8_evaluator_boundary_disagreements episodes (risk 7); S7 needs the progress fields; S5 Reach must not be below completion.
With sources that carry no ("task", rule) key nothing changes: every emitted block is byte-identical to the pre-task emitter.

FIFTH STACK, ProjectAirSim ("pas", code PA; the PI 2026-10-14 PPO, 2026-10-21 TD3). Sources: resultsV3/arms/pas_ppo/
{,v5rule/}per_seed.csv, 40 rows per rule (8 scenarios x seeds 1-5, PPO only, harmonized reward), plus (the PI 2026-10-17) the
course-reward arm resultsV3/arms/pas_course_f800_ppo/{,v5rule/}per_seed.csv + measures.csv, 15 rows per rule (S4/S6/S7 x seeds
1-5, PPO), and (the PI 2026-10-21, "Yes") the TD3 columns resultsV3/arms/pas_td3/{,v5rule/}per_seed.csv (40 rows per rule since
the 2026-10-30 fold, the PI "fold": 8 scenarios x seeds 1-5, harmonized reward; 28 before it, S4/S6/S7 at seed 1 only) and resultsV3/arms/pas_course_f800_td3/{,v5rule/}per_seed.csv
+ measures.csv (15 rows per rule, S4/S6/S7 x seeds 1-5). One algorithm per source file. All are read through the same refusals as
the four stacks except uav_root (must end in uav_pas). SIMS stays the four stacks of the full 64-cell matrix, so every consumer that has no pas data (E1, E2, the nulls) is
unchanged; SIMS_ALL adds pas and is what the table emitters, the scoring and the figures iterate. Rules for pas:
  * S1/S2/S3/S5/S8 PPO: final/best mean +- sample SD exactly as the other stacks (harmonized headline).
  * S4/S6/S7 PPO: the course-reward arm, exactly as the other stacks' course cells, with the arm's own headline (PAS_COURSE_METRIC):
    completion_rate on S4 and S6, completion_rate_nocontact on S7 (S7 completion itself is not contact-free, so it is never the
    headline; it is kept as compl_with_contact). The CSV value is cross-checked against measures.csv and the payload. The
    harmonized-reward result of the same scenarios (pas_ppo rows) goes to HARM467 (stab:harmonized_s467) as a fifth column:
    Reach from the CSV (checked against the payload), Compl from the PAYLOAD (completion_rate on S4/S6/S7, as the four stacks'
    harmonized rows; audit 10-14) and the passed-targets mean from the payload.
  * pas TD3: the same rules as pas PPO (matrix, completion, progress from seeds 1-5). Its harmonized-reward S4/S6/S7 cells have
    seeds 1-5 since the 2026-10-30 fold (PAS_TD3_HARM_ONE_SEED is empty; before it they were seed 1 only and HARM467 printed
    the one value, no SD; the one-seed path is kept for a cell listed there). pas rows never enter _overlay (the S7
    course rows already carry completion_rate_nocontact as their headline, so the S7 re-score is neither needed nor applied).
  * NULLS (the PI 2026-10-22, "1. Yes, 2 yes 3 ok"): pas's trivial-policy floors, zero and random action on S1-S8 at eval seed 900,
    each under its matrix row's objective, from the git-ignored payload tree
    analysis/inputs/campaign/v6_pas_nulls_v2 (sources "pas_nulls"), read by pas_nulls: its SHA256SUMS re-hashed and every payload
    checked against its queue intent by e1_pas/pas_e1_report.py, and each payload's sha256 and headline checked against the
    tracked record e1_pas/data/nulls.csv. Before 2026-10-22 the pas column was `--`.

ROTOR LEVEL (restructure 2026-11-28, maintainer decisions a and b; on by default when resultsV4/arms holds the five rotor arms, sources
"rotor"). RQ1's PPO matrix is five rotor-level rows. The rotor arms fill the PPO matrix cells (MATRIX_KIND per scenario):
  CrazyFlow per-rotor   cf_motor_ppo (S3, S4), cf_motor_ppo_ext (S1, S2, S5, S6, S7), task_cf_motor_ppo (S8)
  IsaacLab per-rotor    il_ppo_rotor_interface (S1-S8; S3 is the 5 M cell; S5/S7/S8 task reward)
  gym-pybullet S8       gpb_s8_spawnfix_ppo (contract b7e8165b, the spawn-fixed env); gpb S1-S7, Flightmare and pas are unchanged
Each rotor row goes through _row (uav_root and, for gym-pybullet S8, the contract hash are the arm's), with the arm's cell name, payload
uav_root, checkpoint-path fragment and (CrazyFlow) physics_variant cf_motor checked; course rows read their measures from the payload
(the arms have no measures.csv); IL-R's S2 design completion is the il_interface cmp re-score (_ilr_compl). The rows they replace are
kept for RQ2 under kind ROTOR_DISPLACED[sim] + kind: attitude_<kind> (CrazyFlow attitude interface), wrench_<kind> (IsaacLab body
wrench, the M1 shared-recipe control; script_<kind> still holds the script recipe) and oldenv_task (gym-pybullet S8 before the spawn
fix). A displaced row naming a rotor source, or a rotor row not naming one, refuses (the two vintages share contract hashes on
CrazyFlow and IsaacLab). TD3 (decision b): the 17 cells of ROTOR_TD3_PENDING (CrazyFlow and IsaacLab S1-S8, gym-pybullet S8) have no
rotor-level data; their earlier rows are re-keyed the same way and the cells print PENDING_TEXT, never a displaced value. The
harmonized-reward S4-S8 and course S7 rows (supplement and internal tables only) are not matrix cells and are left as they were.
With sources that carry no "rotor" key every block and summary.json are byte-identical to the pre-rotor emitter.
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys


def repo_root():
    d = os.path.dirname(os.path.abspath(__file__))
    while d != "/":
        if os.path.exists(os.path.join(d, ".git")):   # a file in a worktree
            return d
        d = os.path.dirname(d)
    sys.exit("no .git marker above this file")


ROOT = repo_root()
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import fold_v3  # noqa: E402  (_hash_ok: the fold's own per-cell plant check, not a copy)

MAIN = os.path.join(ROOT, "opendiscovery_ai", "main.tex")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
INTL = os.path.join(ROOT, "opendiscovery_ai", "internal_supp.tex")   # r73g: earlier-reward blocks live here (never submitted)
OUT = os.path.join(ROOT, "analysis", "inputs", "tables")


def default_sources(root=ROOT, task_arms="auto"):
    """The sources the paper reads (resultsV3). `task_arms` (a directory holding task_s578_{ppo,td3}/, normally resultsV4/arms) adds the
    ("task", rule) keys that switch the task kind on; None leaves every source exactly as it was. r73g: the default "auto" takes
    <root>/resultsV4/arms when it holds both task arms (the G3 fold, 3711eab7), else None, so a root without resultsV4 reads as before."""
    if task_arms == "auto":
        d = os.path.join(root, "resultsV4", "arms")
        task_arms = d if all(os.path.isfile(os.path.join(d, f"task_s578_{a}", "per_seed.csv")) for a in ALGOS) else None
    r3 = os.path.join(root, "resultsV3")
    arm = lambda a, sub="": os.path.join(r3, "arms", f"course_f800_{a}", sub, "per_seed.csv")  # noqa: E731
    src = {
        ("harm", "final"): [os.path.join(r3, "per_seed.csv")],
        ("harm", "best"): [os.path.join(r3, "v5rule", "per_seed.csv")],
        ("course", "final"): [arm("ppo"), arm("td3")],
        ("course", "best"): [arm("ppo", "v5rule"), arm("td3", "v5rule")],
        # pas: one file per algorithm, PPO first (index 0 stays the PPO file); TD3 added 2026-10-21 (the PI, "Yes")
        ("pas", "final"): [os.path.join(r3, "arms", f"pas_{a}", "per_seed.csv") for a in ALGOS],
        ("pas", "best"): [os.path.join(r3, "arms", f"pas_{a}", "v5rule", "per_seed.csv") for a in ALGOS],
        ("pas_course", "final"): [os.path.join(r3, "arms", f"pas_course_f800_{a}", "per_seed.csv") for a in ALGOS],
        ("pas_course", "best"): [os.path.join(r3, "arms", f"pas_course_f800_{a}", "v5rule", "per_seed.csv") for a in ALGOS],
        "measures": [os.path.join(r3, "arms", f"course_f800_{a}", "measures.csv") for a in ("ppo", "td3")] +
                    [os.path.join(r3, "arms", f"pas_course_f800_{a}", "measures.csv") for a in ALGOS],
        # accepted evaluation-only re-scores (the PI 10-03): same checkpoints, same rollouts, new fields
        "s7_nocontact": os.path.join(root, "analysis", "inputs", "probes", "course_arm", "rescore_s7", "data"),
        "il_compl": os.path.join(root, "analysis", "inputs", "probes", "rescore_il", "data"),
        "s5_arrival": os.path.join(root, "analysis", "inputs", "s5_arrival.csv"),
        "nulls": os.path.join(root, "analysis", "inputs", "probes", "nulls_v6", "data"),
        # ProjectAirSim's floors and evaluation redraw (the PI 2026-10-22): git-ignored payload trees, each with a SHA256SUMS,
        # and the tracked record of the analysis that read them (e1_pas/data: nulls.csv, runs.csv)
        "pas_nulls": os.path.join(root, "results", "campaign", "v6_pas_nulls_v2"),
        "pas_redraw": os.path.join(root, "results", "campaign", "v6_pas_redraw_e1"),
        "pas_e1_data": os.path.join(root, "analysis", "inputs", "e1_pas", "data"),
    }
    if task_arms:
        own = os.path.normpath(task_arms) == os.path.normpath(os.path.join(root, "resultsV4", "arms"))
        for rule, sub in (("final", ""), ("best", "v5rule")):
            src[("task", rule)] = [os.path.join(task_arms, f"task_s578_{a}", sub, "per_seed.csv") for a in ALGOS]
            # r16 (the PI 2026-12-01; audit, 1.2): the task arms' gym-pybullet S8
            # rows (the S8 env before the spawn fix, contract 4eac6643) were moved to archive/resultsV4-invalidated/task_s578_gpb_S8/. They are read
            # from there, by this explicit path, for the root's own resultsV4/arms only, so that the rotor re-keying keeps them as kind oldenv_task
            # (never a matrix cell: the matrix's gpb S8 cells are arms/gpb_s8_spawnfix_{ppo,td3}). With no archive copy nothing is added.
            arc = [os.path.join(root, "archive", "resultsV4-invalidated", "task_s578_gpb_S8", "arms", f"task_s578_{a}", sub, "per_seed.csv")
                   for a in ALGOS]
            src[("task", rule)] += [f for f in arc if own and os.path.isfile(f)]
        # M1: IsaacLab PPO in the matrix is the shared-recipe control (minibatch 256, orthogonal
        # initialisation, as the other four stacks); the script-default rows load under kind "script_<kind>" (see IL_SHARED)
        shared = [os.path.join(task_arms, "il_ppo_128x64_mb256_ortho"), os.path.join(task_arms, "task_il_ppo_128x64_mb256_ortho")]
        if all(os.path.isfile(os.path.join(d, "per_seed.csv")) for d in shared):
            for rule, sub in (("final", ""), ("best", "v5rule")):
                src[("il_shared", rule)] = [os.path.join(d, sub, "per_seed.csv") for d in shared]
            src["il_shared_measures"] = [os.path.join(d, "measures.csv") for d in shared]
            # the control's IsaacLab design-completion re-score (S3 seeds 4-5; git-ignored payloads, rescore_il layout)
            src["il_compl_shared"] = os.path.join(root, "results", "campaign", "v6_il_mu_h3", "rescore_il")
            # ROTOR (restructure 2026-11-28, maintainer decision a): RQ1's PPO matrix is the five rotor-level rows; on when every rotor arm is
            # present (it needs the task kind and the IL control on, since it re-keys the cells those two fill)
            if all(os.path.isfile(os.path.join(task_arms, a, sub, "per_seed.csv")) for a in ROTOR_ARMS for sub in ("", "v5rule")):
                src["rotor"] = {a: os.path.join(task_arms, a) for a in ROTOR_ARMS}
                ilr = os.path.join(root, "analysis", "inputs", "il_interface", "data", "ilr_rollouts")
                src["ilr_compl"] = os.path.join(ilr, "cmp")          # IL-R S2 design completion (seeds 1, 2; the nonzero cells)
                src["ilr_pins"] = os.path.join(ilr, "pins.json")     # cmp_patched_sha256: the evaluator that wrote them
    return src


TASK_PARAMS = {"K_P": 80.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 800.0}   # == check_stage11_run.TASK_PARAMS (checked in tests)
SIMS = ["gpb", "cf", "fm", "il"]          # the four stacks of the full 64-cell matrix, paper column order
PAS = "pas"                               # ProjectAirSim, code PA: the fifth stack (PPO and TD3)
SIMS_ALL = SIMS + [PAS]                   # the paper's column order with the fifth stack
PAS_ROWS = 40                             # per checkpoint rule: 8 scenarios x 5 seeds, PPO, harmonized reward
PAS_COURSE_ROWS = 15                      # per checkpoint rule: S4/S6/S7 x seeds 1-5, PPO, course reward
PAS_TD3_ROWS = 40                         # per checkpoint rule: 8 scenarios x seeds 1-5, TD3, harmonized (28 before the 2026-10-30 fold)
PAS_TD3_COURSE_ROWS = 15                  # per checkpoint rule: S4/S6/S7 x seeds 1-5, TD3, course reward
PAS_ROWS_BY_ALGO = {"ppo": PAS_ROWS, "td3": PAS_TD3_ROWS}
PAS_COURSE_ROWS_BY_ALGO = {"ppo": PAS_COURSE_ROWS, "td3": PAS_TD3_COURSE_ROWS}
# Harmonized-reward cells of pas TD3 that hold seed 1 only. Until the 2026-10-30 fold (resultsV3/arms/pas_td3/README.md) this was
# S4/S6/S7; the fold added seeds 2-5 there, so none is left. A listed cell would reach the supplement's harmonized S4/S6/S7 table
# as one seed (no SD); the matrix reads the course-reward arm on S4/S6/S7 either way.
PAS_TD3_HARM_ONE_SEED = ()
# headline of a pas course row: the course arm's own (S7 completion is not contact-free, so S7 reads the contact-free field)
PAS_COURSE_METRIC = {"S4": "completion_rate", "S6": "completion_rate", "S7": "completion_rate_nocontact"}
SCEN = [f"S{i}" for i in range(1, 9)]
ALGOS = ["ppo", "td3"]
RULES = ["final", "best"]
SEEDS = ["1", "2", "3", "4", "5"]
COURSE_SC = ["S4", "S6", "S7"]
HARM_SC = ["S1", "S2", "S3", "S5", "S8"]
TASK_SC = ["S5", "S7", "S8"]              # scenarios of the task-reward arm (kind "task"); inert unless sources carry ("task", rule)
TASK_METRIC = "task_completion_rate"
TASK_COMPLETION_METRIC = {"S5": "reach_no_contact", "S7": "all_checkpoints_no_contact", "S8": "catch_0.5m_1.0s"}
FLOOR_PTS = 5.0
COMPL_BOLD = 50.0
RULE_CKPT = {"final": {"final_model"}, "best": {"v5rule_best_eval", "v5rule_screen"}}
# M1: the (kind, scenario) cells of IsaacLab PPO that the shared-recipe control replaces when sources carry ("il_shared", rule). The
# script-default rows of these cells stay loaded under kind "script_" + kind (RQ2's update-recipe lever, Table 4's second IsaacLab
# row); IsaacLab PPO's harmonized-reward S4-S8 rows and course S7 row (supplement and internal tables only) are not replaced: the
# control was not run there.
IL_SHARED = {("harm", "S1"), ("harm", "S2"), ("harm", "S3"), ("course", "S4"), ("course", "S6"),
             ("task", "S5"), ("task", "S7"), ("task", "S8")}
HEAD = {"S3": "track_success_rate_gated", "S8": "catch_success_rate"}
# ROTOR (restructure 2026-11-28, maintainer decisions a and b). When sources carry "rotor", RQ1's PPO matrix is the five rotor-level rows:
# gym-pybullet (S8 from the spawn-fixed env), Flightmare, ProjectAirSim (unchanged), CrazyFlow per-rotor (three arms) and IsaacLab
# per-rotor (IL-R). The rotor rows replace the matrix-kind cells (MATRIX_KIND: harmonized S1-S3, course S4/S6, task S5/S7/S8) of the
# rows they stand in for; the rows they displace are kept, re-keyed to kind ROTOR_DISPLACED[sim] + kind, for RQ2:
#   attitude_<kind>  CrazyFlow attitude-interface rows (resultsV3 / course_f800 / task_s578)
#   wrench_<kind>    IsaacLab body-wrench rows: the shared-recipe control of M1 (script_<kind> keeps the script-default recipe)
#   oldenv_task      gym-pybullet S8 on the env before the spawn fix (task_s578)
# Harmonized-reward S4-S8 and course S7 rows (supplement and internal tables only) are not matrix cells and are not touched.
MATRIX_KIND = {"S1": "harm", "S2": "harm", "S3": "harm", "S4": "course", "S5": "task", "S6": "course", "S7": "task", "S8": "task"}
ROTOR_GPB_S8_HASH = "b7e8165b5b1071c9"     # == experiments/fold_r98.S8FIX_HASH (checked in tests): the spawn-fixed gpb S8 plant
# arm directory (resultsV4/arms) -> (sim, scenarios, cell name, uav_root suffix of row and payload, required contract hash or None
# for fold_v3._hash_ok, checkpoint-path fragment of the payload)
# The last element is the arm's algorithm. TD3 (fold-td3, 2026-11-29): cf_motor_td3 (CrazyFlow S1-S8), il_td3_rotor_interface (IsaacLab S1-S8)
# and gpb_s8_spawnfix_td3 (gym-pybullet S8, contract b7e8165b) fill the TD3 matrix cells the same way; their payloads are host_A evaluations of runs
# that were trained on host_A, host_C, host_B or host_F (resultsV4/arms/<arm>/README.md).
ROTOR_ARMS = {
    "cf_motor_ppo": ("cf", ("S3", "S4"), "cf_{sc}_ppo_cf_motor", "uav_cfmotor", None, "cf_{sc}_ppo_s{seed}_cf_motor", "ppo"),
    "cf_motor_ppo_ext": ("cf", ("S1", "S2", "S5", "S6", "S7"), "cf_{sc}_ppo_cf_motor", "uav_cfmotor_ext", None,
                         "cf_{sc}_ppo_s{seed}_cf_motor", "ppo"),
    "task_cf_motor_ppo": ("cf", ("S8",), "cf_{sc}_ppo_cf_motor", "uav_v6", None, "cf_{sc}_ppo_s{seed}_cf_motor", "ppo"),
    "il_ppo_rotor_interface": ("il", tuple(f"S{i}" for i in range(1, 9)), "il_{sc}_ppo_r", "uav_v6", None, "/il_{sc}_ppo_s{seed}_r/", "ppo"),
    "gpb_s8_spawnfix_ppo": ("gpb", ("S8",), "gpb_S8_ppo", "uav_gpbs8fix", ROTOR_GPB_S8_HASH, "gpb_S8_ppo_s{seed}_spawnfix", "ppo"),
    "cf_motor_td3": ("cf", tuple(f"S{i}" for i in range(1, 9)), "cf_{sc}_td3_cf_motor", "uav_cfmotor_td3", None, "cf_{sc}_td3_s{seed}_cf_motor", "td3"),
    "il_td3_rotor_interface": ("il", tuple(f"S{i}" for i in range(1, 9)), "il_{sc}_td3_r", "uav_v6", None, "/il_{sc}_td3_s{seed}_rotor/", "td3"),
    "gpb_s8_spawnfix_td3": ("gpb", ("S8",), "gpb_S8_td3", "uav_gpbs8fix", ROTOR_GPB_S8_HASH, "gpb_S8_td3_s{seed}_spawnfix", "td3"),
}
ROTOR_DISPLACED = {"cf": "attitude_", "il": "wrench_", "gpb": "oldenv_"}
# Decision b: the TD3 cells with no rotor-level data yet print as pending (no value, marked), never fall back to the attitude / wrench rows or the
# old-env gym-pybullet S8; their earlier rows are re-keyed like the PPO ones. The 17 cells were pending until 2026-11-29; the fold-td3 arms (ROTOR_ARMS
# above) filled all of them, so the tuple is empty and every pending code path is inert. The tests pin the empty tuple.
ROTOR_TD3_PENDING = ()
PENDING_TEXT = r"\textit{pending}"
# A source path of an earlier (displaced) row must not name a rotor run; a rotor row's source must (no mixing of vintages: the rotor
# and the earlier rows share contract hashes on CrazyFlow and IsaacLab, so the hash cannot tell them apart)
ROTOR_SOURCE_MARK = ("cf_motor", "il_interface", "spawnfix", "td3_xhost")
# Course TD3 runs lost to the 10-02 power loss and being re-run fresh (the PI 10-03). Until the rebuilt rows replace
# the resumed ones (resumed_from empty), their cells are withheld. fm S6 s3/s5, fm S7 s2/s4 and gpb S7 s3 stay
# resumed by decision ("resume all runs above 3M steps") and are reported as resumed runs.
RERUN_PENDING = {("fm", "S6", "td3", "2"), ("fm", "S6", "td3", "4")}   # rebuilt 94d88e5: gate open, kept as a guard
# Scorers of the accepted re-scores (sha256 of the deployed evaluator, as each payload records it), and the
# comparator's acceptance record that must list every overlaid run as OK.
RESCORE_SCORER = {"harness_f800_s7nc": "8a8f34dc2cc7e50694044c2b808a0b2275b5f12df6ecd8896aa1f7356c828581",
                  "harness_td3_s7nc": "87b0b427f9a6c337b3a713e452ea78cf32f1b920616aac7bd37ba147a4551a58",
                  "rescore_il": "2e129e3fbaf98960f16335869ebdfb77537837f9dc4b409376e0fe445e3857fd"}

# Scenario names are the lower-case form of experiments/figlib_v6.SCEN_NAME (S1 waypoint ... S8 pursuit). The metric word is Reach,
# Track, Catch, or completion; S6 and S7 completion requires no contact, which the label says. A matrix label is a two-line cell
# (name, then the metric in brackets) so the long S6 / S7 metric fits the label column; NULLS_LABEL is the one-line form.
SCEN_NAME = {"S1": "S1 waypoint", "S2": "S2 random waypoint", "S3": "S3 figure-8", "S4": "S4 gates", "S5": "S5 obstacles",
             "S6": "S6 obstacle gates", "S7": "S7 maze", "S8": "S8 pursuit"}
SCEN_METRIC = {"S1": "Reach", "S2": "Reach", "S3": "Track", "S4": "completion", "S5": "Reach",
               "S6": "completion, no contact", "S7": "completion, no contact", "S8": "Catch"}
MATRIX_LABEL = {sc: "\\makecell[l]{%s\\\\(%s\\%%)}" % (SCEN_NAME[sc], SCEN_METRIC[sc]) for sc in SCEN_NAME}
NULLS_LABEL = {sc: "%s (%s\\%%)" % (SCEN_NAME[sc], SCEN_METRIC[sc].split(",")[0]) for sc in SCEN_NAME}
COMPL_LABEL = {"S1": "S1 waypoint (hover)", "S2": "S2 random waypoint (hover)",
               "S3": "S3 figure-8 (track)", "S5": r"S5 obstacles (reach\,$\wedge$\,safe)",
               "S8": "S8 pursuit (catch)"}
PROG_LABEL = {"S4": ("S4 gates (gates passed, of 4)", r"S4 gates ($\geq$1 gate, \%)", None),
              "S6": ("S6 obstacle gates (gates passed, of 4)", r"S6 obstacle gates ($\geq$1 gate, \%)",
                     r"S6 obstacle gates (contact, \%)"),
              "S7": ("S7 maze (CPs passed, of 5)", r"S7 maze ($\geq$1 CP, \%)",
                     r"S7 maze (contact, \%)")}
H467_LABEL = {"S4": "S4 gates", "S6": "S6 obstacle gates", "S7": "S7 maze"}
H467_MEASURES = (("head", r"Reach\%"), ("compl", r"completion\%"), ("prog", "passed"))


def headline(sc):
    return HEAD.get(sc, "reach_success_rate")


class Refuse(Exception):
    pass


def sd(xs):
    """Sample standard deviation (divisor n-1; 0.0 for a single value). Review r40: every seed SD in the paper is the sample SD."""
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def ms(xs):
    """(mean, sample SD) of the seed values, or (None, None) for none."""
    return (statistics.mean(xs), sd(xs)) if xs else (None, None)


def fmt(m, s, bold=False, prec=1):
    if m is None:
        return "--"
    t = f"{m:.{prec}f}$\\pm${s:.{prec}f}"
    return f"\\textbf{{{t}}}" if bold else t


def fmt_mean(m, bold=False, prec=1):
    """Mean only (no std), for the lighter lower line of Tables 4 and 7."""
    if m is None:
        return "--"
    t = f"{m:.{prec}f}"
    return f"\\textbf{{{t}}}" if bold else t


def pair_light(f, b):
    """Final checkpoint primary (upper, mean $\\pm$ std at the table size); best-checkpoint mean only below, in \\scriptsize.
    The best checkpoint's per-seed values and stds stay in the supplement (Tables S14 and S22)."""
    return f"\\makecell[r]{{{f}\\\\{{\\scriptsize {b}}}}}"


def pair(f, b):
    """Both checkpoint rules in one cell, stacked: final on top, best below (the PI 10-03: two numbers per cell)."""
    return f"\\makecell[r]{{{f}\\\\{b}}}"


def _payload(path, root):
    p = path if os.path.isabs(path) else os.path.join(root, path)
    if not os.path.exists(p):
        raise Refuse(f"payload missing: {path}")
    d = json.load(open(p))
    if not isinstance(d, dict) or d.get("error"):
        raise Refuse(f"payload carries an error: {path} ({d.get('error') if isinstance(d, dict) else d})")
    return d


def _prog(d, key):
    """CPU evaluator field, or the IsaacLab course evaluator's name for the same quantity."""
    alias = {"progress_mean": "mean_goals_reached", "progress_ge1_rate": "any_goal_rate"}[key]
    v = d.get(key)
    return d.get(alias) if v is None else v


def _task_on(sources):
    """True when the sources name the task-reward arm (both rules or neither)."""
    on = [("task", r) in sources for r in RULES]
    if any(on) and not all(on):
        raise Refuse("task sources: both rules or neither")
    return all(on)


def reward_kind(rec):
    """'task' | 'course' | 'harm' of a CSV row or payload, from BOTH reward fields. A task row is never a harmonized one: the old test
    (`course` or not) let a task row through every table that was not the course table."""
    modes = {rec.get("reward_mode"), rec.get("train_reward_mode")}
    if "task" in modes:
        return "task"
    return "course" if "course" in modes else "harm"


def load(sources=None, root=ROOT):
    """{(kind, rule, sim, sc, algo): {seed: rec}} after every refusal check. kind = harm | course | task (task only when the
    sources name the task-reward arm; the default sources do not)."""
    sources = sources or default_sources(root)
    out, problems = {}, []
    meas = {}
    for p in sources["measures"]:
        for r in csv.DictReader(open(p)):
            meas[(r["cell"], r["seed"], r["ckpt_rule"])] = r
    kinds = ("harm", "course") + (("task",) if _task_on(sources) else ())
    shared = _il_shared_on(sources)
    for kind in kinds:
        for rule in RULES:
            for path in sources[(kind, rule)]:
                for r in csv.DictReader(open(path)):
                    where = f"{os.path.relpath(path, root)} {r['cell']} s{r['seed']}"
                    try:
                        rec = _row(kind, rule, r, meas, root)
                    except Refuse as e:
                        problems.append(f"{where}: {e}")
                        continue
                    key = (kind, rule, r["sim"], r["scenario"], r["algo"])
                    if shared and r["sim"] == "il" and r["algo"] == "ppo" and (kind, r["scenario"]) in IL_SHARED:
                        key = ("script_" + kind,) + key[1:]          # M1: the script-default row, kept beside the control
                    if r["seed"] in out.setdefault(key, {}):
                        problems.append(f"{where}: duplicate seed")
                    out[key][r["seed"]] = rec
    if shared:
        problems += _load_il_shared(out, sources, root)
    for kind, scs in (("harm", SCEN), ("course", COURSE_SC)):
        for rule in RULES:
            for sim in SIMS:
                for sc in scs:
                    for al in ALGOS:
                        got = sorted(out.get((kind, rule, sim, sc, al), {}))
                        if got != SEEDS:
                            problems.append(f"{kind}/{rule} {sim}_{sc}_{al}: seeds {got}, want 1-5")
    extra = sorted({k[3] for k in out if k[0] == "course"} - set(COURSE_SC))
    if extra:
        problems.append(f"course rows outside S4/S6/S7: {extra}")
    if _task_on(sources):
        for rule in RULES:
            for sim in SIMS_ALL:
                for sc in TASK_SC:
                    for al in ALGOS:
                        got = sorted(out.get(("task", rule, sim, sc, al), {}))
                        if got != SEEDS:
                            problems.append(f"task/{rule} {sim}_{sc}_{al}: seeds {got}, want 1-5")
        extra = sorted({k[3] for k in out if k[0] == "task"} - set(TASK_SC))
        if extra:
            problems.append(f"task rows outside S5/S7/S8: {extra}")
    problems += _load_pas(out, sources, meas, root)
    problems += _load_pas_course(out, sources, meas, root)
    if not problems:
        problems += _overlay(out, sources, root)
    if not problems and _rotor_on(sources):
        problems += _load_rotor(out, sources, root)       # after every check and overlay of the earlier rows, which it re-keys
    if problems:
        raise Refuse(f"{len(problems)} problem(s):\n  " + "\n  ".join(problems[:40]) +
                     (f"\n  ... +{len(problems) - 40} more" if len(problems) > 40 else ""))
    return out


def _il_shared_on(sources):
    """True when the sources name the IsaacLab PPO shared-recipe control (both rules or neither; it needs the task kind on, since
    its S5/S7/S8 rows are task rows)."""
    on = [("il_shared", r) in sources for r in RULES]
    if any(on) and not all(on):
        raise Refuse("il_shared sources: both rules or neither")
    if all(on) and not _task_on(sources):
        raise Refuse("il_shared sources without the task arm")
    return all(on)


IL_SHARED_RUN = "il_{sc}_ppo_s{seed}_mu"      # run name of a control run in the arms' measures.csv
IL_SHARED_RULE = {"final_model": "final", "v5rule_screen": "best"}


def _il_shared_meas(paths, root):
    """{(run, rule): measures row} of the control arms, each with scenario, seed, headline and either chosen_ckpt (the S1-S4/S6 arm's
    columns) or source (the task arm's, normalised here: cell + seed -> run, ckpt_rule -> rule, task_completion_rate -> headline)."""
    out = {}
    for p in paths:
        for m in csv.DictReader(open(p)):
            if "run" not in m:
                sc = m["cell"].split("_")[1]
                m = dict(m, run=IL_SHARED_RUN.format(sc=sc, seed=m["seed"]), rule=IL_SHARED_RULE.get(m["ckpt_rule"]),
                         scenario=sc, headline=m["task_completion_rate"])
            k = (m["run"], m["rule"])
            if k in out:
                raise Refuse(f"{os.path.relpath(p, root)}: duplicate measures row {k}")
            out[k] = m
    return out


def _load_il_shared(out, sources, root):
    """M1: load the shared-recipe control rows into the IsaacLab PPO cells listed in IL_SHARED, through the same _row refusals as every
    other row. The control arms' measures.csv has its own columns (run, rule, headline, chosen_ckpt, ...), so a course row's measures
    row is rebuilt in the course arm's shape from the payload, after the arm's own headline and chosen checkpoint are checked
    against the per-seed row. Returns problems; a cell of IL_SHARED left without seeds 1-5 is one."""
    probs = []
    M = _il_shared_meas(sources["il_shared_measures"], root)
    for rule in RULES:
        for path in sources[("il_shared", rule)]:
            for r in csv.DictReader(open(path)):
                where = f"{os.path.relpath(path, root)} {r['cell']} s{r['seed']}"
                sc, seed = r["scenario"], r["seed"]
                kind = reward_kind(r)
                if (r["sim"], r["algo"]) != ("il", "ppo") or (kind, sc) not in IL_SHARED:
                    probs.append(f"{where}: not an IsaacLab PPO cell the control replaces ({kind} {sc})")
                    continue
                m = M.get((IL_SHARED_RUN.format(sc=sc, seed=seed), rule))
                if m is None or m["scenario"] != sc or m["seed"] != seed:
                    probs.append(f"{where}: no control measures row")
                    continue
                same = m["chosen_ckpt"] == r["chosen_ckpt"] if "chosen_ckpt" in m else m["source"] == r["source"]
                if abs(float(m["headline"]) - float(r["value"])) > 1e-6 or not same:
                    probs.append(f"{where}: control measures.csv disagrees with per_seed.csv")
                    continue
                if IL_SHARED_RULE.get(r["ckpt_rule"]) != rule:
                    probs.append(f"{where}: ckpt_rule {r['ckpt_rule']} in the {rule} table")
                    continue
                meas = {}
                if kind == "course":
                    try:
                        d = _payload(r["source"], root)
                    except Refuse as e:
                        probs.append(f"{where}: {e}")
                        continue
                    if os.path.basename(str(d.get("ckpt", ""))) != r["chosen_ckpt"]:
                        probs.append(f"{where}: payload ckpt {d.get('ckpt')} is not {r['chosen_ckpt']}")
                        continue
                    cre = d.get("collision_rate_explicit")
                    meas[(r["cell"], seed, r["ckpt_rule"])] = {
                        "completion_rate": r["value"], "source": r["source"], "progress_mean": _prog(d, "progress_mean"),
                        "progress_ge1_rate": _prog(d, "progress_ge1_rate"), "n_targets": 4,
                        "collision_rate_explicit": "" if cre is None else cre, "resumed_from": ""}
                try:
                    rec = _row(kind, rule, r, meas, root)
                except Refuse as e:
                    probs.append(f"{where}: {e}")
                    continue
                rec["recipe"] = "shared"
                key = (kind, rule, "il", sc, "ppo")
                if seed in out.setdefault(key, {}):
                    probs.append(f"{where}: duplicate seed")
                out[key][seed] = rec
    for kind, sc in sorted(IL_SHARED):
        for rule in RULES:
            for k in ((kind, rule, "il", sc, "ppo"), ("script_" + kind, rule, "il", sc, "ppo")):
                got = sorted(out.get(k, {}))
                if got != SEEDS:
                    probs.append(f"{k[0]}/{rule} il_{sc}_ppo: seeds {got}, want 1-5")
    return probs


def _rotor_on(sources):
    """True when the sources name the rotor arms (restructure 2026-11-28). The rotor rows re-key the cells the task kind and the IsaacLab
    shared-recipe control fill, so both must be on."""
    if "rotor" not in sources:
        return False
    if not (_task_on(sources) and _il_shared_on(sources)):
        raise Refuse("rotor sources without the task arm and the IsaacLab control")
    if sorted(sources["rotor"]) != sorted(ROTOR_ARMS):
        raise Refuse(f"rotor sources name {sorted(sources['rotor'])}, want exactly {sorted(ROTOR_ARMS)}")
    return True


def rotor_cells():
    """{(sim, sc, algo): arm} of the matrix cells the rotor arms fill (PPO: CrazyFlow S1-S8 over three arms, IsaacLab S1-S8, gym-pybullet S8; TD3: the
    same 17 cells over three arms). Refuses if two arms claim one cell."""
    out = {}
    for arm, (sim, scs, *_rest, algo) in ROTOR_ARMS.items():
        for sc in scs:
            if (sim, sc, algo) in out:
                raise Refuse(f"rotor arms {out[(sim, sc, algo)]} and {arm} both fill {sim}_{sc}_{algo}")
            out[(sim, sc, algo)] = arm
    return out


def _ilr_compl(rec, rule, sc, seed, sources, root, algo="ppo"):
    """IL-R design completion of one harmonized-reward row (S1-S3): 0 by construction when the superset headline is 0; otherwise the
    il_interface cmp re-score (S2 seeds 1 and 2), which must be written by the pinned evaluator (pins.json cmp_patched_sha256), at seed
    900 over 100 episodes, on the stored checkpoint, and reproduce the stored headline. Returns problems (empty) or a list of one.
    TD3 (S3, seeds 1-5, both rules): the same checks on the td3_xhost cmp re-scores. The stored rows were written by the hub evaluator, so the
    best-rule completion is a re-score by the pinned evaluator, not the row's own process."""
    if rec["head"] == 0.0:
        rec["compl"], rec["compl_how"] = 0.0, "by construction (superset headline 0)"
        return []
    p = os.path.join(sources.get("ilr_compl", ""), f"il_{sc}_{algo}_s{seed}_r.{rule}.json")
    if algo == "td3":       # 2026-11-30: the TD3 re-scores (td3_xhost/rubric_evals: step3 for the final rule, s3best for the best rule; the cmp evaluator, seed 900)
        p = os.path.join(ROOT, "analysis", "inputs", "td3_xhost", "rubric_evals", {"final": "step3", "best": "s3best"}[rule], "il_completion",
                         f"il_{sc}_td3_s{seed}_rotor.json")
    if not os.path.isfile(p):
        return []                                                   # not re-scored and not zero by construction: the cell prints --
    try:
        n = _payload(p, root)
        old = _payload(rec["source"], root)
    except Refuse as e:
        return [f"IL-R {sc} s{seed} {rule} completion: {e}"]
    pin = json.load(open(sources["ilr_pins"], encoding="utf-8")).get("cmp_patched_sha256")
    if (n.get("scorer") or {}).get("sha256") != pin or not pin:
        return [f"IL-R {sc} s{seed} {rule} completion: {p} not written by the pinned evaluator {pin}"]
    if n.get("ckpt") != old.get("ckpt") or n.get("eval_seed") != 900 or n.get("episodes") != 100:
        return [f"IL-R {sc} s{seed} {rule} completion: {p} is not the stored checkpoint at seed 900 over 100 episodes"]
    if algo == "td3" and rule == "best" and n.get(headline(sc)) != old.get(headline(sc)):
        return []     # TD3 S3 best rule, seed 4: the hub row (93a0fe85) and the cmp re-score differ in the gated track headline (98 / 96); not accepted, the cell prints --
    if n.get(headline(sc)) != old.get(headline(sc)) or n.get("completion_rate") is None:
        return [f"IL-R {sc} s{seed} {rule} completion: {p} does not reproduce the stored {headline(sc)}"]
    rec["compl"], rec["compl_how"] = float(n["completion_rate"]), "IL-R re-score (il_interface cmp)"
    return []


def _load_rotor(out, sources, root):
    """ROTOR: move the earlier rows of every rotor cell and every ROTOR_TD3_PENDING cell to kind ROTOR_DISPLACED[sim] + kind, then load
    the rotor arms' rows into the rotor cells through _row (every refusal of a matrix row; uav_root and, for gym-pybullet S8, the
    contract hash are the arm's), with the arm's cell name, payload root and checkpoint-path fragment checked, a course row's measures
    rebuilt from its payload (these arms have no measures.csv) and IL-R's design completion read by _ilr_compl. Afterwards each rotor
    cell holds seeds 1-5 under both rules, and no pending cell holds a row. Returns problems."""
    probs = []
    cells_ = rotor_cells()
    pend = set(ROTOR_TD3_PENDING)
    if pend & set(cells_):
        return [f"cells both rotor and pending: {sorted(pend & set(cells_))}"]
    for (sim, sc, al) in list(cells_) + sorted(pend):
        kind = MATRIX_KIND[sc]
        for rule in RULES:
            k = (kind, rule, sim, sc, al)
            if k not in out:
                probs.append(f"{kind}/{rule} {sim}_{sc}_{al}: no earlier rows to re-key")
                continue
            rows = out.pop(k)
            for s, rec in rows.items():
                if any(m in str(rec.get("source", "")) for m in ROTOR_SOURCE_MARK):
                    probs.append(f"{kind}/{rule} {sim}_{sc}_{al} s{s}: an earlier row names a rotor source {rec.get('source')}")
            out[(ROTOR_DISPLACED[sim] + kind,) + k[1:]] = rows
    for arm, (sim, scs, cell, uroot, want_hash, frag, algo) in ROTOR_ARMS.items():
        for rule, sub in (("final", ""), ("best", "v5rule")):
            path = os.path.join(sources["rotor"][arm], sub, "per_seed.csv")
            for r in csv.DictReader(open(path)):
                where = f"{os.path.relpath(path, root)} {r['cell']} s{r['seed']}"
                sc, seed = r["scenario"], r["seed"]
                kind = MATRIX_KIND.get(sc)
                if (r["sim"], r["algo"]) != (sim, algo) or sc not in scs or cells_.get((sim, sc, algo)) != arm:
                    probs.append(f"{where}: not a cell of arm {arm} ({r['sim']}_{sc}_{r['algo']})")
                    continue
                if r["cell"] != cell.format(sc=sc):
                    probs.append(f"{where}: cell name {r['cell']}, want {cell.format(sc=sc)}")
                    continue
                if reward_kind(r) != kind:
                    probs.append(f"{where}: reward {reward_kind(r)} on {sc}, the matrix reads {kind}")
                    continue
                if not any(m in r["source"] for m in ROTOR_SOURCE_MARK):
                    probs.append(f"{where}: source {r['source']} is not a rotor run's")
                    continue
                if want_hash is not None and r["contract_hash"] != want_hash:
                    probs.append(f"{where}: contract hash {r['contract_hash']}, the arm's plant is {want_hash}")
                    continue
                meas = {}
                try:
                    d = _payload(r["source"], root)
                    if not str(d.get("uav_root", "")).rstrip("/").endswith(uroot):
                        raise Refuse(f"payload uav_root {d.get('uav_root')}, the arm's is {uroot}")
                    if frag.format(sc=sc, seed=seed) not in str(d.get("ckpt", "")):
                        raise Refuse(f"payload ckpt {d.get('ckpt')} is not run {frag.format(sc=sc, seed=seed)}")
                    if os.path.basename(str(d.get("ckpt", ""))) != r["chosen_ckpt"]:
                        raise Refuse(f"payload ckpt {d.get('ckpt')} is not {r['chosen_ckpt']}")
                    if sim == "cf" and d.get("physics_variant") != "cf_motor":
                        raise Refuse(f"payload physics_variant {d.get('physics_variant')}, a per-rotor row")
                    if want_hash is not None and (d.get("contract") or {}).get("contract_hash") != want_hash:
                        raise Refuse(f"payload contract hash {(d.get('contract') or {}).get('contract_hash')}, want {want_hash}")
                    if kind == "course":
                        cre = d.get("collision_rate_explicit")
                        meas[(r["cell"], seed, r["ckpt_rule"])] = {
                            "completion_rate": r["value"], "source": r["source"], "progress_mean": _prog(d, "progress_mean"),
                            "progress_ge1_rate": _prog(d, "progress_ge1_rate"), "n_targets": d.get("progress_n_targets") or 4,
                            "collision_rate_explicit": "" if cre is None else cre, "resumed_from": ""}
                        if None in (meas[(r["cell"], seed, r["ckpt_rule"])]["progress_mean"],
                                    meas[(r["cell"], seed, r["ckpt_rule"])]["progress_ge1_rate"]):
                            raise Refuse("course payload without progress fields")
                    rec = _row(kind, rule, r, meas, root, want_root=uroot, want_hash=want_hash)
                except Refuse as e:
                    probs.append(f"{where}: {e}")
                    continue
                rec["recipe"], rec["arm"] = "rotor", arm
                if sim == "il" and kind == "harm" and rec.get("compl") is None:
                    probs += _ilr_compl(rec, rule, sc, seed, sources, root, algo)
                key = (kind, rule, sim, sc, algo)
                if seed in out.setdefault(key, {}):
                    probs.append(f"{where}: duplicate seed")
                out[key][seed] = rec
    for (sim, sc, al), arm in sorted(cells_.items()):
        for rule in RULES:
            got = sorted(out.get((MATRIX_KIND[sc], rule, sim, sc, al), {}))
            if got != SEEDS:
                probs.append(f"rotor {arm} {MATRIX_KIND[sc]}/{rule} {sim}_{sc}_{al}: seeds {got}, want 1-5")
    for (sim, sc, al) in sorted(pend):
        for rule in RULES:
            if out.get((MATRIX_KIND[sc], rule, sim, sc, al)):
                probs.append(f"pending {sim}_{sc}_{al} {rule}: holds rows")
    return probs


def pas_harm_seeds(sc, al):
    """The seeds a pas harmonized-reward cell must have: 1-5, except a TD3 cell listed in PAS_TD3_HARM_ONE_SEED (seed 1 only;
    none since the 2026-10-30 fold)."""
    return ["1"] if (al == "td3" and sc in PAS_TD3_HARM_ONE_SEED) else list(SEEDS)


def _pas_rows(path):
    """The rows of one pas source file, which must hold one algorithm only (one arm per file). Returns (algo, rows) or raises
    Refuse."""
    rows = list(csv.DictReader(open(path)))
    algos = sorted({r["algo"] for r in rows})
    if len(algos) > 1:
        raise Refuse(f"{path}: one pas source holds more than one algorithm {algos}")
    return (algos[0] if algos else None), rows


def _load_pas(out, sources, meas, root):
    """The fifth stack on the harmonized reward. Per algorithm, exactly PAS_ROWS_BY_ALGO rows per rule (PPO 40: 8 scenarios x seeds
    1-5; TD3 40 since the 2026-10-30 fold, 8 scenarios x seeds 1-5, 28 before it with S4/S6/S7 at seed 1), each cell at exactly pas_harm_seeds, every row through _row (kind
    harm: these runs trained on the harmonized reward). Returns problems."""
    problems = []
    for rule in RULES:
        paths = sources.get((PAS, rule), [])
        if not paths:
            problems.append(f"pas/{rule}: no source named")
            continue
        n = {}
        for path in paths:
            try:
                _, rows = _pas_rows(path)
            except Refuse as e:
                problems.append(str(e))
                continue
            for r in rows:
                where = f"{os.path.relpath(path, root)} {r['cell']} s{r['seed']}"
                if r["sim"] != PAS or r["algo"] not in ALGOS:
                    problems.append(f"{where}: pas source holds a {r['sim']}/{r['algo']} row")
                    continue
                n[r["algo"]] = n.get(r["algo"], 0) + 1
                try:
                    rec = _row("harm", rule, r, meas, root)
                except Refuse as e:
                    problems.append(f"{where}: {e}")
                    continue
                key = ("harm", rule, PAS, r["scenario"], r["algo"])
                if r["seed"] in out.setdefault(key, {}):
                    problems.append(f"{where}: duplicate seed")
                out[key][r["seed"]] = rec
        for al in ALGOS:
            if n.get(al, 0) != PAS_ROWS_BY_ALGO[al]:
                problems.append(f"pas/{rule} {al}: {n.get(al, 0)} rows, want {PAS_ROWS_BY_ALGO[al]}")
            for sc in SCEN:
                got, want = sorted(out.get(("harm", rule, PAS, sc, al), {})), pas_harm_seeds(sc, al)
                if got != want:
                    problems.append(f"harm/{rule} pas_{sc}_{al}: seeds {got}, want {'1-5' if want == SEEDS else want}")
    return problems


def _load_pas_course(out, sources, meas, root):
    """The fifth stack on the course reward: per algorithm, exactly PAS_COURSE_ROWS_BY_ALGO rows per rule (S4, S6, S7 x seeds 1-5),
    each through _row as kind course (headline PAS_COURSE_METRIC, cross-checked against measures.csv and the payload). pas rows are
    never passed to _overlay: the S7 rows already carry the contact-free completion as their headline. Returns problems."""
    problems = []
    for rule in RULES:
        paths = sources.get(("pas_course", rule), [])
        if not paths:
            problems.append(f"pas_course/{rule}: no source named")
            continue
        n = {}
        for path in paths:
            try:
                _, rows = _pas_rows(path)
            except Refuse as e:
                problems.append(str(e))
                continue
            for r in rows:
                where = f"{os.path.relpath(path, root)} {r['cell']} s{r['seed']}"
                if r["sim"] != PAS or r["algo"] not in ALGOS or r["scenario"] not in COURSE_SC:
                    problems.append(f"{where}: pas course source holds a {r['sim']}/{r['scenario']}/{r['algo']} row "
                                    f"(only pas PPO and TD3 on S4/S6/S7 have a course arm)")
                    continue
                n[r["algo"]] = n.get(r["algo"], 0) + 1
                try:
                    rec = _row("course", rule, r, meas, root)
                except Refuse as e:
                    problems.append(f"{where}: {e}")
                    continue
                key = ("course", rule, PAS, r["scenario"], r["algo"])
                if r["seed"] in out.setdefault(key, {}):
                    problems.append(f"{where}: duplicate seed")
                out[key][r["seed"]] = rec
        for al in ALGOS:
            if n.get(al, 0) != PAS_COURSE_ROWS_BY_ALGO[al]:
                problems.append(f"pas_course/{rule} {al}: {n.get(al, 0)} rows, want {PAS_COURSE_ROWS_BY_ALGO[al]}")
            for sc in COURSE_SC:
                got = sorted(out.get(("course", rule, PAS, sc, al), {}))
                if got != SEEDS:
                    problems.append(f"course/{rule} pas_{sc}_{al}: seeds {got}, want 1-5")
    return problems


def _accepted(data_dir, rule, run):
    """The comparator's record for this data dir must accept everything and list this run as OK."""
    rec = os.path.join(data_dir, "compare.txt")
    if not os.path.exists(rec):
        raise Refuse(f"no acceptance record {rec}")
    lines = open(rec).read().splitlines()
    if not lines or " 0 failed," not in lines[-1]:
        raise Refuse(f"acceptance record {rec} does not end in a 0-failed verdict")
    if not any(ln.startswith(f"OK   {rule:5} {run}:") for ln in lines):
        raise Refuse(f"{run} {rule} is not listed OK in {rec}")


def _rescored(path, stored_rec, root, field):
    """A re-scored payload for a stored row: accepted by the comparator, scored by the pinned evaluator, on the
    same checkpoint, reproducing the stored value -- or Refuse."""
    if not os.path.exists(path):
        raise Refuse(f"re-score missing: {os.path.relpath(path, root)}")
    rule_dir = os.path.dirname(path)
    _accepted(os.path.dirname(rule_dir), os.path.basename(rule_dir), os.path.basename(path)[:-5])
    n = json.load(open(path))
    if "error" in n:
        raise Refuse(f"re-score carries an error: {path}")
    sc_ = n.get("scorer") or {}
    keys = [k for k in RESCORE_SCORER if k in str(sc_.get("path", ""))]
    if len(keys) != 1 or sc_.get("sha256") != RESCORE_SCORER[keys[0]]:
        raise Refuse(f"re-score {path} not written by a pinned scorer ({sc_})")
    old = _payload(stored_rec["source"], root)
    if n.get("ckpt") != old.get("ckpt"):
        raise Refuse(f"re-score scored {n.get('ckpt')}, the stored row {old.get('ckpt')}")
    for k in (field,):
        if n.get(k) != old.get(k):
            raise Refuse(f"re-score {k} {n.get(k)} != stored {old.get(k)}")
    return n


def _overlay(out, sources, root):
    """Apply the two accepted re-scores (Stage 12, the PI 10-03). Returns problems.

    S7 (course arm, CPU stacks): the headline becomes completion_rate_nocontact, all checkpoints in order AND no
    contact (S6's predicate). Each re-scored payload must name the stored checkpoint and reproduce the stored
    completion_rate. IsaacLab S7 has no contact counter; its course completion is used as is and must be 0 on
    every seed (a non-zero IL S7 completion could not be called contact-free, so it refuses).
    IsaacLab design completion (S1/S2/S3/S5), per seed: if the seed's superset headline (Reach on S1/S2/S5,
    gated Track on S3) is 0, design completion is 0 by construction (each design predicate implies its superset);
    otherwise it is read from the IsaacLab re-score, which must name the stored checkpoint and reproduce the
    stored headline. A seed with neither stays None and its cell prints --.

    RISK 6: the task arm's S7 (kind "task") is contact-free completion already and is NEVER overlaid: this function reads and writes
    kind "course" and "harm" rows only, and a task row that differs after it ran is a problem (post-condition below)."""
    probs = []
    task_before = {k: {sd: dict(rec) for sd, rec in v.items()} for k, v in out.items() if k[0] == "task"}
    for rule in RULES:
        for al in ALGOS:
            for sim in SIMS:
                for s in SEEDS:
                    rec = out[("course", rule, sim, "S7", al)][s]
                    rec["compl_with_contact"] = rec["head"]
                    if sim == "il":
                        if rec["head"] != 0.0:
                            probs.append(f"il_S7_{al} s{s} {rule}: completion {rec['head']} cannot be called contact-free")
                        continue
                    p = os.path.join(sources["s7_nocontact"], rule, f"{sim}_S7_{al}_s{s}.json")
                    try:
                        n = _rescored(p, rec, root, "completion_rate")
                    except Refuse as e:
                        probs.append(f"{sim}_S7_{al} s{s} {rule}: {e}")
                        continue
                    if n.get("completion_rate_nocontact") is None:
                        probs.append(f"{p}: no completion_rate_nocontact")
                        continue
                    rec["head"] = rec["compl"] = float(n["completion_rate_nocontact"])
                    rec["contact"] = float(n["contact_any_rate"])
    for rule in RULES:
        for al in ALGOS:
            for sc in ("S1", "S2", "S3", "S5"):
                for s in SEEDS:
                    rec = out[("harm", rule, "il", sc, al)][s]
                    if rec.get("compl") is not None:
                        continue
                    # M1: a control row reads only the control's own re-score (sources "il_compl_shared"), never the script column's
                    cdir = sources.get("il_compl_shared") if rec.get("recipe") == "shared" else sources["il_compl"]
                    p = os.path.join(cdir, rule, f"il_{sc}_{al}_s{s}.json") if cdir else ""
                    if p and os.path.exists(p):   # measured: always preferred where it exists
                        try:
                            n = _rescored(p, rec, root, headline(sc))
                        except Refuse as e:
                            probs.append(f"il_{sc}_{al} s{s} {rule}: {e}")
                            continue
                        c = float(n["completion_rate"])
                        if rec["head"] == 0.0 and c != 0.0:
                            probs.append(f"il_{sc}_{al} s{s} {rule}: completion {c} with a zero superset headline")
                            continue
                        rec["compl"], rec["compl_how"] = c, "IsaacLab re-score"
                    elif rec["head"] == 0.0:
                        rec["compl"], rec["compl_how"] = 0.0, "by construction (superset headline 0)"
                    # else: not re-scored and not zero by construction: the cell prints --
    for k, v in out.items():
        if k[0] == "task" and {sd: dict(rec) for sd, rec in v.items()} != task_before[k]:
            probs.append(f"{k}: the S7 overlay changed a task row (it must never touch the task arm)")
    return probs


def _row(kind, rule, r, meas, root, want_root=None, want_hash=None):
    """want_root / want_hash: only _load_rotor passes them (the rotor arm's uav_root suffix, and the one contract hash of an arm on its
    own plant, gym-pybullet S8 spawn-fixed); every other caller keeps uav_v6 / uav_pas and fold_v3._hash_ok."""
    sim, sc, al, seed = r["sim"], r["scenario"], r["algo"], r["seed"]
    if r["protocol"] != "v6":
        raise Refuse(f"protocol {r['protocol']}")
    if float(r["spawn_jitter"]) != 0.1 or int(r["episodes"]) != 100 or r["eval_seed"] != "900":
        raise Refuse(f"jitter/episodes/eval_seed {r['spawn_jitter']}/{r['episodes']}/{r['eval_seed']}")
    pas = sim == PAS
    if not r["uav_root"].rstrip("/").endswith(want_root or ("uav_pas" if pas else "uav_v6")):
        raise Refuse(f"uav_root {r['uav_root']}")
    if pas and al not in ALGOS:
        raise Refuse(f"pas {al}: not an algorithm of the matrix")
    if r["ckpt_rule"] not in RULE_CKPT[rule]:
        raise Refuse(f"ckpt_rule {r['ckpt_rule']} in the {rule} table")
    if reward_kind(r) != kind:                 # risk 1: a task row must not load as harmonized (and a harmonized one not as task)
        raise Refuse(f"reward {r['reward_mode']}/{r['train_reward_mode']} ({reward_kind(r)}) in the {kind} table")
    if kind == "task" and sc not in TASK_SC:
        raise Refuse(f"task row on {sc}: the task arm is S5/S7/S8 only")
    want_metric = (TASK_METRIC if kind == "task" else
                   (PAS_COURSE_METRIC[sc] if pas else "completion_rate") if kind == "course" else headline(sc))
    if r["metric"] != want_metric:
        raise Refuse(f"metric {r['metric']}, want {want_metric}")
    if want_hash is not None:
        if r["contract_hash"] != want_hash:
            raise Refuse(f"contract hash {r['contract_hash']}, want {want_hash}")
    else:
        ok, why = fold_v3._hash_ok(sim, sc, al, r["contract_hash"])
        if not ok:
            raise Refuse(why)
    d = _payload(r["source"], root)
    if (d.get("sim"), d.get("scenario")) != (sim, sc):
        raise Refuse(f"payload is {d.get('sim')}_{d.get('scenario')}")
    for k, want in (("train_algo", al), ("algo", al), ("train_seed", int(seed))):
        if d.get(k) is not None and d.get(k) != want:
            raise Refuse(f"payload {k}={d.get(k)}, row says {want}")
    if d.get("eval_seed") != 900 or d.get("episodes", d.get("n")) != 100:
        raise Refuse(f"payload eval_seed/episodes {d.get('eval_seed')}/{d.get('episodes')}")
    v = float(r["value"])
    pv = d.get(want_metric)
    if pv is None or abs(float(pv) - v) > 1e-6:
        raise Refuse(f"CSV value {v} != payload {want_metric} {pv}")
    if pas and not str(d.get("uav_root", "")).rstrip("/").endswith("uav_pas"):
        raise Refuse(f"payload uav_root {d.get('uav_root')}, a pas row")
    if pas and (d.get("reward_mode") == "course") != (kind == "course"):
        raise Refuse(f"payload reward_mode {d.get('reward_mode')} in the {kind} table")
    if (reward_kind(d) == "task") != (kind == "task"):      # the payload must agree with the table about the task objective
        raise Refuse(f"payload reward_mode {d.get('reward_mode')}/{d.get('train_reward_mode')} in the {kind} table")
    rec = {"head": v, "hash": r["contract_hash"][:8], "source": r["source"]}
    if kind == "task":
        _task_rec(rec, r, d, sim, sc, v)
    elif kind == "harm":
        if sc == "S8":   # the completion predicate IS the catch predicate; assert it wherever both exist
            c = d.get("completion_rate")
            if c is not None and abs(float(c) - float(d["catch_success_rate"])) > 1e-9:
                raise Refuse(f"S8 completion {c} != catch {d['catch_success_rate']}")
            rec["compl"] = float(d["catch_success_rate"])
        else:
            # completion_rate on every harmonized row, pas S7 included (audit 10-14: the four stacks' harmonized S7 Compl
            # in HARM467 is completion_rate, so pas reads the same field); the CSV value is REACH on S4/S6/S7 and is never
            # read as completion -- completion comes from the payload field only. pas S7's contact-free completion is kept
            # beside it as compl_nocontact (not printed).
            c = d.get("completion_rate")
            rec["compl"] = None if c is None else float(c)
            if pas and sc == "S7":
                rec["compl_nocontact"] = (None if d.get("completion_rate_nocontact") is None
                                          else float(d["completion_rate_nocontact"]))
        if sc in COURSE_SC:
            for k in ("progress_mean", "progress_ge1_rate"):
                if _prog(d, k) is None:
                    raise Refuse(f"payload has no {k}")
            rec["prog"] = float(_prog(d, "progress_mean"))
            rec["ge1"] = float(_prog(d, "progress_ge1_rate"))
            if rec["compl"] is None:
                raise Refuse("payload has no completion_rate on a course scenario")
    else:
        m = meas.get((r["cell"], seed, r["ckpt_rule"]))
        if m is None:
            raise Refuse("no measures.csv row")
        mcol = want_metric if pas else "completion_rate"       # pas S7: the contact-free field, not completion_rate
        if abs(float(m[mcol]) - v) > 1e-6 or m["source"] != r["source"]:
            raise Refuse("measures.csv disagrees with per_seed.csv")
        if abs(float(m["progress_mean"]) - float(_prog(d, "progress_mean"))) > 1e-6:
            raise Refuse("measures.csv progress_mean disagrees with the payload")
        rec.update(compl=v, prog=float(m["progress_mean"]), ge1=float(m["progress_ge1_rate"]),
                   n_targets=int(m["n_targets"]),
                   contact=None if m["collision_rate_explicit"] == "" else float(m["collision_rate_explicit"]),
                   resumed_from=m.get("resumed_from") or "")
        rec["pending"] = (sim, sc, al, seed) in RERUN_PENDING and bool(rec["resumed_from"])
        if pas:
            # pas has no re-score overlay: the payload itself carries contact_any_rate / completion_rate_nocontact. S7 completion
            # counts a collision as a completion, so it is kept beside the headline and never printed as it.
            rec["compl_with_contact"] = float(m["completion_rate"])
            if sc == "S7" and (d.get("contact_any_rate") is None or
                               abs(float(d["contact_any_rate"]) - (rec["contact"] if rec["contact"] is not None else -1)) > 1e-6):
                raise Refuse("pas S7 contact_any_rate disagrees with measures.csv collision_rate_explicit")
    return rec


def _task_rec(rec, r, d, sim, sc, v):
    """The secondary measures of a task row, read from its payload (the CSV value was cross-checked against it by the caller).
    Completion IS the headline on the task reward, and it is contact-free by construction (S5, S7) or the catch itself (S8), so no
    re-score overlay exists or is applied to a task row (risk 6)."""
    if d.get("course_params") != TASK_PARAMS:
        raise Refuse(f"payload course_params {d.get('course_params')!r}, want the task constants {TASK_PARAMS}")
    cm = d.get("completion_metric")
    if cm != TASK_COMPLETION_METRIC[sc] and not (sim == "il" and cm is None):
        raise Refuse(f"payload completion_metric {cm!r}, want {TASK_COMPLETION_METRIC[sc]!r}")
    if sc == "S5":
        reach = d.get("reach_success_rate")
        if reach is None or float(reach) < v:
            raise Refuse(f"S5 Reach {reach} is below task completion {v}: a read from the wrong state")
    if sc == "S8":                                            # risk 7: the catch IS the S8 completion
        catch = d.get("catch_success_rate")
        if catch is None:
            raise Refuse("S8 task payload has no catch_success_rate")
        if sim == "il":
            if float(catch) != v:
                raise Refuse(f"IsaacLab S8 Catch {catch} != task completion {v}")
        else:
            bd, n = d.get("task_s8_evaluator_boundary_disagreements"), d.get("n", d.get("episodes"))
            if isinstance(bd, bool) or not isinstance(bd, int) or n is None:
                raise Refuse(f"S8 task payload records no integer task_s8_evaluator_boundary_disagreements ({bd!r})")
            if abs(float(catch) - v) * float(n) / 100.0 > bd + 1e-6:
                raise Refuse(f"S8 Catch {catch} != task completion {v} beyond the {bd} recorded boundary disagreement(s)")
    rec["compl"] = v
    rec["contact"] = None if d.get("contact_any_rate") is None else float(d["contact_any_rate"])
    if sc == "S7":
        for k in ("progress_mean", "progress_ge1_rate"):
            if _prog(d, k) is None:
                raise Refuse(f"payload has no {k}")
    rec["prog"] = None if _prog(d, "progress_mean") is None else float(_prog(d, "progress_mean"))
    rec["ge1"] = None if _prog(d, "progress_ge1_rate") is None else float(_prog(d, "progress_ge1_rate"))


# ------------------------------------------------------------------------------------------------
def _has_task(D):
    return any(k[0] == "task" for k in D)


class Cells(dict):
    """The cells of cells(): a dict, with .rotor_on True when the rotor rows are loaded (no key of any cell differs from the earlier dict)."""
    rotor_on = False


def cells(D):
    """(sim, sc, al) -> {rule: {measure: (mean, std)}} for the paper's selection of sources. In rotor mode a ROTOR_TD3_PENDING cell is
    an unfilled cell (unfilled "pending", rotor_pending True): no values, never the displaced rows."""
    C = Cells()
    rotor = rotor_mode(D)
    rotor_set = (set(rotor_cells()) | set(ROTOR_TD3_PENDING)) if rotor else set()
    for sim in SIMS_ALL:
        for sc in SCEN:
            for al in ALGOS:
                kind = "task" if (sc in TASK_SC and _has_task(D)) else "course" if sc in COURSE_SC else "harm"
                c = {"kind": kind}
                if sim == PAS:
                    C[(sim, sc, al)] = _pas_cell(D, sc, al, kind)
                    continue
                if rotor and (sim, sc, al) in ROTOR_TD3_PENDING:
                    C[(sim, sc, al)] = _pending_cell(D, sim, sc, al, kind)
                    continue
                for rule in RULES:
                    seeds = D[(kind, rule, sim, sc, al)]
                    vals = {m: [seeds[s].get(m) for s in SEEDS] for m in ("head", "compl", "prog", "ge1", "contact")}
                    c[rule] = {m: (ms(v) if None not in v else (None, None)) for m, v in vals.items()}
                    pend = sorted(s for s in SEEDS if seeds[s].get("pending"))
                    if pend:                          # a re-run seed still holds its superseded row: withhold
                        c[rule] = {m: (None, None) for m in vals}
                        c[rule]["pending"] = pend
                    c[rule]["per_seed"] = {s: seeds[s]["head"] for s in SEEDS}
                    c[rule]["hashes"] = sorted({seeds[s]["hash"] for s in SEEDS})
                    if kind == "course":
                        c[rule]["resumed"] = {s: seeds[s]["resumed_from"] for s in SEEDS if seeds[s]["resumed_from"]}
                if sc in COURSE_SC:   # the harmonized-reward result for the same cell, for the supplement
                    c["harm"] = {}
                    for rule in RULES:
                        if rotor and (sim, sc, al) in rotor_set:
                            # ROTOR (E5): no rotor-level run was trained on the harmonized reward on S4/S6/S7; never the earlier rows
                            c["harm"][rule] = {m: (None, None) for m in ("head", "compl", "prog", "ge1")}
                            continue
                        seeds = D[("harm", rule, sim, sc, al)]
                        c["harm"][rule] = {m: ms([seeds[s][m] for s in SEEDS]) for m in ("head", "compl", "prog", "ge1")}
                C[(sim, sc, al)] = c
    C.rotor_on = bool(rotor)                  # fold-td3 (2026-11-29): a consumer can tell "rotor rows on" from "a cell pending" (the cells themselves are unchanged)
    return C


MEASURES = ("head", "compl", "prog", "ge1", "contact")


def _pas_cell(D, sc, al, kind):
    """One pas cell, PPO or TD3, exactly as a four-stack cell (harmonized reward on S1/S2/S3/S5/S8, the course-reward arm on
    S4/S6/S7, seeds 1-5). The harmonized-reward result of S4/S6/S7 sits in c["harm"] for the supplement (Reach from the CSV,
    completion and progress from the payload); a cell with fewer than five seeds carries its count in c["harm"][rule]["n"] (a pas TD3
    cell listed in PAS_TD3_HARM_ONE_SEED: 1, none since the 2026-10-30 fold; the emitters print a one-seed cell as its value, no SD). `unfilled` is kept for a cell with no rows."""
    c = {"kind": kind}
    filled = all(len(D.get((kind, rule, PAS, sc, al), {})) for rule in RULES)
    for rule in RULES:
        seeds = D.get((kind, rule, PAS, sc, al), {}) if filled else {}
        if filled:
            vals = {m: [seeds[s].get(m) for s in SEEDS] for m in MEASURES}
            c[rule] = {m: (ms(v) if None not in v else (None, None)) for m, v in vals.items()}
            c[rule]["per_seed"] = {s: seeds[s]["head"] for s in SEEDS}
        else:
            c[rule] = {m: (None, None) for m in MEASURES}
            c[rule]["per_seed"] = {s: None for s in SEEDS}
        if kind == "course":
            c[rule]["resumed"] = {}
        c[rule]["hashes"] = sorted({seeds[s]["hash"] for s in SEEDS}) if seeds else []
    if not filled:
        c["unfilled"] = "not run"
    if sc in COURSE_SC:
        c["harm"] = {}
        for rule in RULES:
            seeds = D.get(("harm", rule, PAS, sc, al), {})
            got = sorted(seeds)
            c["harm"][rule] = {m: ms([seeds[s][m] for s in got]) if seeds else (None, None)
                               for m in ("head", "compl", "prog", "ge1")}
            if len(got) != len(SEEDS):
                c["harm"][rule]["n"] = len(got)          # only where it is not five, so every five-seed cell reads as before
    return c


def rotor_mode(D):
    """True when load() ran the rotor pass (the displaced CrazyFlow rows are present)."""
    return any(k[0].startswith(ROTOR_DISPLACED["cf"]) for k in D)


def _pending_cell(D, sim, sc, al, kind):
    """A ROTOR_TD3_PENDING cell: every measure None, no per-seed values, marked unfilled "pending". The harmonized-reward S4/S6/S7
    entry for the supplement (c["harm"]) is left as before: those rows are not matrix cells and the rotor pass does not touch them."""
    c = {"kind": kind, "unfilled": "pending", "rotor_pending": True}
    for rule in RULES:
        c[rule] = {m: (None, None) for m in MEASURES}
        c[rule]["per_seed"] = {s: None for s in SEEDS}
        c[rule]["hashes"] = []
        if kind == "course":
            c[rule]["resumed"] = {}
    if sc in COURSE_SC:                       # ROTOR (E5): no harmonized-reward rotor run exists; never the earlier rows
        c["harm"] = {rule: {m: (None, None) for m in ("head", "compl", "prog", "ge1")} for rule in RULES}
    return c


def is_pending(C, sim, sc, al):
    return bool(C[(sim, sc, al)].get("rotor_pending"))


def is_filled(C, sim, sc, al):
    return not C[(sim, sc, al)].get("unfilled")


def _bold_top(C, sc, al, rule):
    vals = [C[(s, sc, al)][rule]["head"][0] for s in SIMS_ALL]
    return max((v for v in vals if v is not None), default=None)


def emit_matrix(C):
    lines = []
    for sc in SCEN:
        for ai, al in enumerate(ALGOS):
            tops = {rule: _bold_top(C, sc, al, rule) for rule in RULES}
            cols = []
            for sim in SIMS_ALL:
                if is_pending(C, sim, sc, al):
                    cols.append(PENDING_TEXT)       # decision b: no value, marked
                    continue
                parts = []
                for rule in RULES:
                    m, s = C[(sim, sc, al)][rule]["head"]
                    top = tops[rule]
                    bold = m is not None and top is not None and m >= top - 1e-9 and top > FLOOR_PTS
                    # final: mean +- std; best: mean only (its std is in the supplement), same bold rule per line
                    parts.append(fmt(m, s, bold) if rule == "final" else fmt_mean(m, bold))
                cols.append(pair_light(*parts))
            head = f"{_matrix_label(C, sc):<44}" if ai == 0 else " " * 44
            lines.append(f"{head} & {al.upper()} & " + " & ".join(cols) + r" \\" +
                         (r" \addlinespace[2pt]" if ai == 1 and sc != SCEN[-1] else ""))
    return "\n".join(lines) + "\n"


def _task_mode(C):
    return any(c.get("kind") == "task" for c in C.values())


def _matrix_label(C, sc):
    """r73g: under the task reward S5's headline is completion (task_completion_rate), not Reach."""
    if sc == "S5" and _task_mode(C):
        return "\\makecell[l]{%s\\\\(%s\\%%)}" % (SCEN_NAME[sc], "completion")
    return MATRIX_LABEL[sc]


def emit_completion(C):
    lines = []
    scs = [sc for sc in HARM_SC if not (_task_mode(C) and sc in TASK_SC)]   # r73g: S5/S8 headlines ARE completion under the task reward
    for sc in scs:
        for ai, al in enumerate(ALGOS):
            cols = []
            for sim in SIMS_ALL:
                if is_pending(C, sim, sc, al):
                    cols.append(PENDING_TEXT)
                    continue
                parts = []
                for rule in RULES:
                    m, s = C[(sim, sc, al)][rule]["compl"]
                    parts.append(fmt(m, s, m is not None and m >= COMPL_BOLD))
                cols.append(pair(*parts))
            head = f"{COMPL_LABEL[sc]:<44}" if ai == 0 else " " * 44
            lines.append(f"{head} & {al.upper()} & " + " & ".join(cols) + r" \\" +
                         (r" \addlinespace[2pt]" if ai == 1 and sc != scs[-1] else ""))
    return "\n".join(lines) + "\n"


def emit_progress(C):
    lines = []
    for sc in COURSE_SC:
        for mi, key in enumerate(("prog", "ge1", "contact")):
            lab = PROG_LABEL[sc][mi]
            if lab is None:
                continue
            for ai, al in enumerate(ALGOS):
                cols = []
                for sim in SIMS_ALL:
                    if is_pending(C, sim, sc, al):
                        cols.append(PENDING_TEXT)
                        continue
                    prec = 2 if key == "prog" else 1
                    parts = [fmt(*C[(sim, sc, al)][rule][key], prec=prec) for rule in RULES]
                    cols.append(pair(*parts))
                head = f"{lab:<40}" if ai == 0 else " " * 40
                lines.append(f"{head} & {al.upper()} & " + " & ".join(cols) + r" \\")
    return "\n".join(lines) + "\n"


def _harm_fmt(h, key, prec):
    """A HARM467 cell: mean +- sample SD over five seeds, or the value alone for a one-seed cell (PAS_TD3_HARM_ONE_SEED; none since
    the 2026-10-30 fold)."""
    if h.get("n") == 1:
        return fmt_mean(h[key][0], prec=prec)
    return fmt(*h[key], prec=prec)


def emit_harm467(C):
    lines = []
    for sc in COURSE_SC:
        for mi, (key, mlab) in enumerate(H467_MEASURES):
            for ai, al in enumerate(ALGOS):
                prec = 2 if key == "prog" else 1
                cols = [pair(*(_harm_fmt(C[(sim, sc, al)]["harm"][rule], key, prec) for rule in RULES))
                        for sim in SIMS_ALL]
                lab = (f"{H467_LABEL[sc]} ({mlab})" if ai == 0 else "")
                lines.append(f"{lab:<36} & {al.upper()} & " + " & ".join(cols) + r" \\")
    return "\n".join(lines) + "\n"


def emit_s5arrival(C, sources=None):
    """gpb S5 PPO: reported Reach and native arrival without contact per seed (analysis/inputs/s5_arrival.csv).
    Every arrival must be exact (low == high), and each Reach must equal the matrix's per-seed value."""
    sources = sources or default_sources()
    rows = [r for r in csv.DictReader(open(sources["s5_arrival"])) if r["cell"] == "gpb_S5_ppo"]
    lines = []
    for rule in RULES:
        rr = {r["seed"]: r for r in rows if r["rule"] == rule}
        if sorted(rr) != SEEDS:
            raise Refuse(f"s5_arrival.csv gpb_S5_ppo {rule}: seeds {sorted(rr)}")
        reach, arr = [], []
        for sk in SEEDS:
            r = rr[sk]
            if r["s5_arrival_low"] != r["s5_arrival_high"]:
                raise Refuse(f"s5 arrival gpb s{sk} {rule} is only bounded")
            if abs(float(r["reach_reported"]) - C[("gpb", "S5", "ppo")][rule]["per_seed"][sk]) > 1e-9:
                raise Refuse(f"s5 arrival gpb s{sk} {rule}: Reach {r['reach_reported']} != the matrix's")
            reach.append(float(r["reach_reported"]))
            arr.append(float(r["s5_arrival_low"]))
        for lab, v in (("Reach", reach), ("arrival", arr)):
            lines.append(f"{rule.capitalize()}, {lab} & " + " & ".join(f"{x:.0f}" for x in v) +
                         f" & {fmt(*ms(v))} \\\\")
    return "\n".join(lines) + "\n"


# r76: the evaluation-only bundle (H3) scored the zero and random policies under the task reward on S5, S7 and S8 on the five stacks;
# its audited analyzer output (h3an/out_r4/floors.json, branch h3-analyzers 5e3e97be) replaces those rows in task mode. Where a
# stack has a TD3-class floor beside the PPO-class one (gym-pybullet S8), the larger of the two is printed, as the analyzer reads it.
H3_FLOORS = os.path.join(ROOT, "analysis", "inputs", "h3an", "out_r9", "floors.json")


def h3_floor(F, sim, sc, pol):
    """The task-reward floor of one stack, scenario and policy (zero / random) from H3 floors.json, the larger algorithm class."""
    f = F["floors"][f"{sim}_{sc}"]
    return max(float(f[pol]["completion"]), float(f.get(f"{pol}_td3class", f[pol])["completion"]))


def emit_nulls(C, sources=None):
    """Trivial-policy baselines, zero / random, per stack and scenario (main set). None until the four stacks' null payloads
    are pulled; refuses unless verify_nulls.py accepts the whole set, and unless pas_nulls() accepts ProjectAirSim's
    (its column since 2026-10-22)."""
    sources = sources or default_sources()
    d = sources["nulls"]
    if not os.path.isdir(d):
        return None
    sys.path.insert(0, os.path.join(ROOT, "analysis", "inputs", "probes", "nulls_v6"))
    import verify_nulls as VN
    import contextlib
    import io
    if not all(os.path.exists(VN.path(d, "main", "il", sc, pol)) for sc in SCEN for pol in ("zero", "random")):
        return None                       # the IsaacLab half has not run yet (GPU lane): pending, not refused
    with contextlib.redirect_stdout(io.StringIO()):
        ok = VN.main([d]) == 0
    if not ok:
        raise Refuse(f"verify_nulls.py refuses {d}")
    pas = pas_nulls(sources)
    task = _task_mode(C)
    H = json.load(open(H3_FLOORS, encoding="utf-8")) if (task and os.path.exists(H3_FLOORS)) else None
    if task and H is None:
        raise Refuse(f"task mode needs the H3 floors of S5, S7 and S8: {H3_FLOORS}")
    # the rotor rows' own floors apply whenever the sources carry the rotor arms (until 2026-11-29 only while some TD3 cell was still pending)
    rn = rotor_nulls() if C is not None and ("rotor" in sources or any(c.get("rotor_pending") for c in C.values())) else {}
    f0 = lambda v: "--" if v is None else f"{v:.0f}"  # noqa: E731
    lines = []
    for sc in SCEN:
        cols = []
        if H is not None and sc in TASK_SC:
            for sim in SIMS_ALL:
                cols.append("\\,/\\,".join(f0(rn[(sim, sc, pol)]) if (sim, sc, pol) in rn else f"{h3_floor(H, sim, sc, pol):.0f}"
                                            for pol in ("zero", "random")))
            label = f"{SCEN_NAME[sc]} (completion\\%)" if sc == "S5" else NULLS_LABEL[sc]
            lines.append(f"{label:<44} & " + " & ".join(cols) + " \\\\")
            continue
        for sim in SIMS:
            v = []
            for pol in ("zero", "random"):
                if (sim, sc, pol) in rn:                      # ROTOR: the rotor row's own floor
                    v.append(f0(rn[(sim, sc, pol)]))
                    continue
                r = json.load(open(VN.path(d, "main", sim, sc, pol)))
                v.append(f"{float(r[VN.headline('main', sim, sc)]):.0f}")
            cols.append("\\,/\\,".join(v))
        cols.append("\\,/\\,".join(f"{pas[(sc, pol)]:.0f}" for pol in ("zero", "random")))   # pas (the PI 2026-10-22)
        lines.append(f"{NULLS_LABEL[sc]:<44} & " + " & ".join(cols) + " \\\\")
    return "\n".join(lines) + "\n"


NULLS_ROTOR = os.path.join(ROOT, "analysis", "inputs", "nulls_rotor")
ILR_RANDOM = os.path.join(ROOT, "analysis", "inputs", "il_interface", "lead_row", "data", "random_rotor")
NULL_HEAD = {"S1": "reach_success_rate", "S2": "reach_success_rate", "S3": "track_success_rate_gated", "S4": "completion_rate",
             "S6": "completion_rate"}


def rotor_nulls():
    """ROTOR (restructure 2026-11-28, E4): {(sim, sc, policy): floor or None} of the rotor rows whose trivial-policy floors differ from the
    earlier rows'; a key absent here keeps the earlier floor (unchanged rows), None prints --.
      CrazyFlow per-rotor  nulls_rotor/cf_motor/cf_motor_<S>_<zero|random>.json (host_A ~/cf_motor_measures/base, 27-11; SHA256SUMS), scored
                           on the cf_motor plant (contract 9f074e60) at seed 900, 100 episodes, jitter 0.1. S1-S4, S6: the matrix headline
                           (verify_nulls.headline). S5, S7, S8 (scored on the harmonized reward, no task_completion_rate field): S8 task
                           completion IS the catch predicate (catch_0.5m_1.0s), so catch_success_rate; S5 and S7 task completion is bounded
                           by Reach (S5) and by all-checkpoints completion (S7), and both are 0 for both policies, so 0 (refused otherwise).
      IsaacLab IL-R        random: il_interface/lead_row/data/random_rotor (interface rotor); zero: the earlier IsaacLab zero floors apply
                           (lead_row/NOTES.md: the rotor zero action is the matrix zero wrench, T_i = W/4, zero moments).
      gym-pybullet S8      the spawn-fixed env's payloads (gpb_s8_spawnfix/nulls, host_A ~/gpbs8fix_nulls, 28-11; SHA256SUMS; contract
                           b7e8165b5b1071c9, task reward, seed 900, 100 episodes, jitter 0.1): task_completion_rate, the larger of the PPO
                           and TD3 action classes, as the H3 floors take it (zero 15, random 0; the old env's 2 and 0 are never used)."""
    out = {}
    d = os.path.join(NULLS_ROTOR, "cf_motor")
    import hashlib
    sums = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in open(os.path.join(d, "SHA256SUMS")) if ln.strip()}
    for sc in SCEN:
        for pol in ("zero", "random"):
            name = f"cf_motor_{sc}_{pol}.json"
            p = os.path.join(d, name)
            if sums.get(name) != hashlib.sha256(open(p, "rb").read()).hexdigest():
                raise Refuse(f"{name}: not in SHA256SUMS with its sha256")
            x = json.load(open(p))
            if ("error" in x or x.get("baseline") != pol or x.get("scenario") != sc or x.get("eval_seed") != 900 or x.get("episodes") != 100
                    or x.get("spawn_jitter") != 0.1 or x.get("physics_variant") != "cf_motor"
                    or (x.get("contract") or {}).get("contract_hash") != "9f074e60cb2508ea"):
                raise Refuse(f"{name}: not the cf_motor {pol} policy at seed 900, 100 episodes, jitter 0.1")
            if sc in NULL_HEAD:
                v = x[NULL_HEAD[sc]]
            elif sc == "S8":
                v = x["catch_success_rate"]
            else:
                bound = x["reach_success_rate"] if sc == "S5" else x["completion_rate"]
                if bound != 0:
                    raise Refuse(f"{name}: the task-completion bound is {bound}, not 0")
                v = 0.0
            out[("cf", sc, pol)] = float(v)
    for sc in SCEN:
        x = json.load(open(os.path.join(ILR_RANDOM, f"il_{sc}_random_rotor.json")))
        if "error" in x or x.get("baseline") != "random" or x.get("interface") != "rotor" or x.get("eval_seed") != 900 or x.get("episodes") != 100:
            raise Refuse(f"il_{sc}_random_rotor.json: not the IL-R random policy at seed 900, 100 episodes")
        k = NULL_HEAD.get(sc, TASK_METRIC)
        if x.get(k) is None:
            raise Refuse(f"il_{sc}_random_rotor.json: no {k}")
        out[("il", sc, "random")] = float(x[k])
    d8 = os.path.join(ROOT, "analysis", "inputs", "gpb_s8_spawnfix", "nulls")
    sums8 = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in open(os.path.join(d8, "SHA256SUMS")) if ln.strip()}
    for pol in ("zero", "random"):
        vals = []
        for name, algo in ((f"{pol}/gpb_S8.json", "ppo"), (f"{pol}/gpb_S8_td3class.json", "td3")):
            p = os.path.join(d8, name)
            if sums8.get(name) != hashlib.sha256(open(p, "rb").read()).hexdigest():
                raise Refuse(f"gpb_s8_spawnfix/nulls/{name}: not in SHA256SUMS with its sha256")
            x = json.load(open(p))
            if ("error" in x or x.get("baseline") != pol or x.get("algo") != algo or x.get("reward_mode") != "task" or x.get("eval_seed") != 900
                    or x.get("episodes") != 100 or x.get("spawn_jitter") != 0.1
                    or (x.get("contract") or {}).get("contract_hash") != "b7e8165b5b1071c9"):
                raise Refuse(f"gpb_s8_spawnfix/nulls/{name}: not the spawn-fixed {pol} policy ({algo} class) at seed 900, 100 episodes, jitter 0.1")
            vals.append(float(x["task_completion_rate"]))
        out[("gpb", "S8", pol)] = max(vals)
    return out


def _e1_pas():
    """analysis/pas_e1_report.py (the pas E1 analysis: SHA256SUMS re-hash, intent checks, loaders)."""
    d = os.path.join(ROOT, "analysis", "inputs", "e1_pas")
    if d not in sys.path:
        sys.path.insert(0, d)
    import pas_e1_report as P
    return P


def pas_nulls(sources=None):
    """{(scenario, policy): headline} of ProjectAirSim's 16 trivial-policy floors (policy zero / random; the PI 2026-10-22). Read
    from the payload tree sources["pas_nulls"] after pas_e1_report re-hashes every line of its SHA256SUMS and checks every
    payload against its queue intent (scenario, eval seed 900, 100 episodes, jitter 0.1, the matrix row's reward mode and
    course parameters, contract hash, scorer, side record); the headline is the matrix row's (pas_e1_report.HEAD). Refuses
    when the tree is absent or any check fails, and unless each payload's sha256 and headline equal the tracked record
    e1_pas/data/nulls.csv."""
    sources = sources or default_sources()
    tree = sources["pas_nulls"]
    if not os.path.isdir(tree):
        raise Refuse(f"pas null payloads not found: {tree}")
    P = _e1_pas()
    try:
        P.verify_sums(tree)
        got = P.load_nulls(tree)
    except P.Refuse as e:
        raise Refuse(f"pas nulls: {e}")
    rec = {(r["scenario"], r["policy"]): r for r in csv.DictReader(open(os.path.join(sources["pas_e1_data"], "nulls.csv"),
                                                                        newline="", encoding="utf-8"))}
    out = {}
    for (pol, sc), (d, sha) in sorted(got.items()):
        r = rec.get((sc, pol))
        v = float(d[P.HEAD[sc]])
        if r is None or r["payload_sha256"] != sha or r["headline_key"] != P.HEAD[sc] or float(r["headline"]) != v:
            raise Refuse(f"pas null {sc} {pol}: payload (sha {sha[:12]}, {P.HEAD[sc]} {v}) differs from e1_pas/data/nulls.csv")
        out[(sc, pol)] = v
    if sorted(out) != sorted((sc, pol) for sc in SCEN for pol in ("zero", "random")) or len(rec) != len(out):
        raise Refuse(f"pas nulls: want zero and random on S1-S8, got {sorted(out)}")
    return out


BLOCKS = {  # name -> (file, emitter)
    "MATRIX": (SUPP, emit_matrix),  # moved to supplement S9 by the 2026-10-16 restructure (main shows the heat map)
    "COMPLETION": (SUPP, emit_completion),
    # "PROGRESS": r14 (the PI 2026-11-30) the course-progress table left Online Resource 1 (analysis/inputs/supp_moved_r14.tex); emit_progress stays
    "HARM467": (INTL, emit_harm467),     # r73e: moved to the internal supplement with its section (one reward per scenario in the paper)
    # S5ARRIVAL left the paper (H8, r73b); its r72 text is kept verbatim in internal_supp.tex, so it is no longer emitted.
    "NULLS": (SUPP, emit_nulls),
}


def _block_re(name):
    return re.compile(rf"(%% V6_{name}_BEGIN[^\n]*\n)(.*?)(%% V6_{name}_END)", re.S)


def summary(C, D):
    """Every number the prose may quote, plus the rule comparison at seed level."""
    out = {"cells": {}, "rule_compare": {}}
    for (sim, sc, al), c in C.items():
        out["cells"][f"{sim}_{sc}_{al}"] = c
    for kind, scs in (("harm", SCEN), ("course", COURSE_SC)) + ((("task", TASK_SC),) if _has_task(D) else ()):
        hi = lo = eq = 0
        for sim in SIMS:
            for sc in scs:
                for al in ALGOS:
                    if (kind, "final", sim, sc, al) not in D:
                        continue                  # rotor mode: a ROTOR_TD3_PENDING cell has no row of its matrix kind
                    for s in SEEDS:
                        if D[(kind, "final", sim, sc, al)][s].get("pending"):
                            continue
                        f = D[(kind, "final", sim, sc, al)][s]["head"]
                        b = D[(kind, "best", sim, sc, al)][s]["head"]
                        hi += b > f
                        lo += b < f
                        eq += b == f
        out["rule_compare"][kind] = {"best_higher": hi, "best_lower": lo, "equal": eq}
    out["rule_compare_all"] = rule_compare_all(D)
    out["rule_compare_matrix"] = rule_compare_matrix(C, D)
    if any(k[0].startswith("script_") for k in D):
        out["il_ppo_script_cells"] = script_cells(D)
    if rotor_mode(D):
        out["rotor"] = {"arms": {f"{s}_{sc}_{al}": a for (s, sc, al), a in sorted(rotor_cells().items())},
                        "td3_pending": [f"{s}_{sc}_{al}" for s, sc, al in ROTOR_TD3_PENDING],
                        "displaced_kinds": dict(ROTOR_DISPLACED)}
    return out


def script_cells(D):
    """M1: IsaacLab PPO under its script-default recipe (minibatch 4096, no orthogonal initialisation), the cells the shared-recipe control
    replaced in the matrix: {"il_<sc>_ppo": {rule: {"head": (mean, sd), "per_seed": {...}}}}. The library arm's SB3 rows and the
    recipe table's column A are these runs."""
    out = {}
    for kind, sc in sorted(IL_SHARED, key=lambda t: t[1]):
        c = {"kind": kind}
        for rule in RULES:
            seeds = D[("script_" + kind, rule, "il", sc, "ppo")]
            c[rule] = {"head": ms([seeds[s]["head"] for s in SEEDS]), "per_seed": {s: seeds[s]["head"] for s in SEEDS}}
        out[f"il_{sc}_ppo"] = c
    return out


def rule_compare_matrix(C, D):
    """r73g: the seed-level comparison over the cells the matrix actually shows (each cell's own kind: harmonized S1-S3, course S4/S6,
    task S5/S7/S8 once the task arm is loaded), four stacks and with pas."""
    out = {}
    for label, sims in (("four", SIMS), ("five", SIMS_ALL)):
        hi = lo = eq = 0
        for (sim, sc, al), c in C.items():
            if sim not in sims or c.get("unfilled"):
                continue
            kind = c["kind"]
            for s in SEEDS:
                if D[(kind, "final", sim, sc, al)][s].get("pending"):
                    continue
                f = D[(kind, "final", sim, sc, al)][s]["head"]
                b = D[(kind, "best", sim, sc, al)][s]["head"]
                hi += b > f
                lo += b < f
                eq += b == f
        out[label] = {"best_higher": hi, "best_lower": lo, "equal": eq}
    return out


def rule_compare_all(D):
    """The same seed-level comparison with the pas rows added (PPO, and TD3 since 2026-10-21): the five harmonized-reward scenarios to
    the harmonized kind and S4/S6/S7 to the course kind; pas's harmonized-reward S4/S6/S7 rows are left out, as before (rule_compare
    above is the four-stack count, unchanged)."""
    out = {}
    for kind, scs in (("harm", SCEN), ("course", COURSE_SC)) + ((("task", TASK_SC),) if _has_task(D) else ()):
        hi = lo = eq = 0
        for sim in SIMS_ALL:
            for sc in scs:
                for al in ALGOS:
                    if sim == PAS and kind == "harm" and sc in COURSE_SC:
                        continue
                    if (kind, "final", sim, sc, al) not in D:
                        continue                  # rotor mode: a ROTOR_TD3_PENDING cell
                    for s in SEEDS:
                        if D[(kind, "final", sim, sc, al)][s].get("pending"):
                            continue
                        f = D[(kind, "final", sim, sc, al)][s]["head"]
                        b = D[(kind, "best", sim, sc, al)][s]["head"]
                        hi += b > f
                        lo += b < f
                        eq += b == f
        out[kind] = {"best_higher": hi, "best_lower": lo, "equal": eq}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="diff the marked blocks in main.tex/supp; exit 1 on drift")
    g.add_argument("--paste", action="store_true", help="rewrite the marked blocks from the current emit")
    ap.add_argument("--task-arms", default="auto", metavar="DIR",
                    help="load the task-reward arm from DIR/task_s578_{ppo,td3} (default: resultsV4/arms when present; 'none' for the "
                         "pre-fold sources)")
    a = ap.parse_args(argv)
    try:
        ta = None if a.task_arms == "none" else ("auto" if a.task_arms == "auto" else os.path.abspath(a.task_arms))
        D = load(default_sources(task_arms=ta))
    except Refuse as e:
        print(f"REFUSE  {e}")
        return 1
    C = cells(D)
    pending = sorted(f"{sim}_{sc}_{al}/{rule}" for (sim, sc, al), c in C.items() for rule in RULES
                     if c[rule].get("pending"))
    if a.check or a.paste:
        bad = 0
        texts = {p: open(p, encoding="utf-8").read() for p in {path for path, _ in BLOCKS.values()}}
        for name, (path, fn) in BLOCKS.items():
            try:
                want = fn(C)
            except Refuse as e:               # a block emitter that refuses is a clean exit, never a traceback (r73a audit m7)
                print(f"REFUSE  V6_{name}: {e}")
                bad += 1
                continue
            if want is None:
                print(f"-- V6_{name}: data not available yet, skipped")
                continue
            m = _block_re(name).search(texts[path])
            if m is None:
                print(f"?? V6_{name} markers not found in {os.path.basename(path)}")
                bad += 1
                continue
            if a.paste:
                if pending:
                    print(f"REFUSE V6_{name}: cells withheld for a pending re-run: {pending}")
                    bad += 1
                    continue
                texts[path] = _block_re(name).sub(lambda mm: mm.group(1) + want + mm.group(3), texts[path])
                print(f"pasted V6_{name}: {len(want.splitlines())} rows -> {os.path.basename(path)}")
            elif m.group(2) != want:
                got, exp = m.group(2).splitlines(), want.splitlines()
                nd = sum(x != y for x, y in zip(got, exp)) + abs(len(got) - len(exp))
                print(f"XX V6_{name}: {nd} row(s) differ from the emit")
                bad += 1
            else:
                print(f"ok V6_{name}")
        if a.paste:
            if bad:
                print("nothing written: markers missing or a block refused")
                return 1
            for p, t in texts.items():
                open(p, "w", encoding="utf-8").write(t)
            return 0
        print(f"--check: {'OK' if not bad else str(bad) + ' block(s) differ'}")
        return 1 if bad else 0
    try:
        block_rows = {name: fn(C) for name, (_, fn) in BLOCKS.items()}
    except Refuse as e:                       # before anything is written (r73a audit m7)
        print(f"REFUSE  {e}")
        return 1
    os.makedirs(OUT, exist_ok=True)
    for name, rows in block_rows.items():
        if rows is not None:
            open(os.path.join(OUT, f"{name.lower()}_rows.tex"), "w").write(rows)
    S = summary(C, D)
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1, sort_keys=True, default=str)
    print(f"read {sum(len(v) for v in D.values())} rows; 64 cells x 2 rules + 16 pas cells (PPO, TD3); wrote {os.path.relpath(OUT, ROOT)}/")
    print(f"final vs best, seed level: {S['rule_compare']}")
    print(f"final vs best, seed level, with the pas rows: {S['rule_compare_all']}")
    print(f"final vs best, seed level, the matrix's own cells: {S['rule_compare_matrix']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
