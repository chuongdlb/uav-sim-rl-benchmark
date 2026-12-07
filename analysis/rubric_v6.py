#!/usr/bin/env python3
"""The RQ3 evaluation rubric: one value per stack, algorithm and factor, from repository data only. Read-only except --out.

    .venv/bin/python analysis/rubric_v6.py            # write tables/rubric.json
    .venv/bin/python analysis/rubric_v6.py --check    # diff the V6_LEVERS / V6_RUBRIC_CHECKLIST blocks; exit 1 on drift
    .venv/bin/python analysis/rubric_v6.py --paste    # rewrite those blocks in supplementary.tex from rubric.json

BLOCKS (supplementary.tex, each between `%% V6_<NAME>_BEGIN` / `%% V6_<NAME>_END`; rows only, the caption and column spec are
hand-written around them):
  LEVERS            one row per stack and algorithm (paper order, the stack named on its PPO row): per lever of LEVER_TABLE the
                    signed change of the cell with the largest |change| and its scenario ("$+60.0$ (S4)"), a redraw unsigned (it
                    has no direction), "0.0" with no scenario when nothing moved, "--" when the lever was not run. Levers that
                    no stack ran (physics, until it is measured) get no column.
  RUBRIC_CHECKLIST  one row per item of the documentation-sourced factors (requirements, hardware path, sensing, completeness),
                    five stack columns; a check mark / a cross for present / absent, strings as given, each pinned release with the
                    stack's cite keys (CITE). No source path is printed: the per-cell sources stay in rubric_static.json.
Both are emitted from tables/rubric.json (--rubric); --check and --paste first rebuild the rubric and refuse (exit 1, nothing
written) when rubric.json differs from it, so a stale JSON cannot reach the paper.

Rules (spec v2 section 3): no composite score; success/completion/contact are /100 with no per-scenario min-max; PPO and TD3 never
pooled; "--" (None) means only not run / not measured; wall-clock hours stay raw plus the ratio to the fastest stack (operational).

SOURCES (every value is read from a repository file; nothing is typed in here except the paths and the statistic definitions)
  coverage        tables/figure_inputs/cells_per_seed.csv, final checkpoint. Rows of kind=course win over kind=harm for the same
                  (sim, scenario, algo, rule, seed): the paper's matrix and Table 3 use the course reward on S4/S6/S7 (ruling R4).
                  Cross-checked in the tests against emit_v6_scoring.profile / profile_pas (Table 3).
  contact_share   e2/data/e2_report.json cells[<sim>_<S5|S6|S7>_<algo>]["0.15"]["seeds"]: the per-seed share of the 100 evaluation
                  episodes with an obstacle within 0.15 m, in PERCENT (0-100). Value = mean over S5, S6, S7 of the five-seed mean of
                  bounded(seed) = seed/100 clipped to [0, 1]. ProjectAirSim's cells come from e3_pas/data/e3_pas_report.json (its own
                  re-score, the PI 2026-11-03), added beside the four by with_pas.
  wallclock       tables/walltime.json (median_h per 5 M-transition run, median_steps_per_s).
  forgiveness     gate4_all/<sim>.json (pas: pas/gate34_results/gate4.json): worst scenario's mean random-policy episode length in
                  control steps (SB3 PPO initialization, sigma 1.0); raw, not colored. The 600-step horizon max_steps of the same
                  payload is kept beside it. pas was probed on S1-S3 only.
  reproducibility rubric_static.json (cited to supplement S19 and the pas eval-repeat note).
  contract_match  contract_postfix/<sim>.json (gpb: contract_lagfix/gpb.json, pas: pas/gate34_results/gate3_settle20.json) and
                  tau/<sim>.json: thrust_pct = largest |delivered - target| of the neutral, maximum and minimum thrust, in percent of
                  the vehicle weight; angacc_pct = largest relative error of the three angular accelerations, percent (None on cf,
                  whose attitude loop is reported as a peak and not held to the target); tau_s = fitted rotor time constant, raw
                  (contract 0.0649 s); cf also reports the spin-down value; pas has its configured value only (not measured).
  protocol_sensitivity  lever_moves: per lever, stack and algorithm, the LARGEST absolute change of a five-seed cell mean over the
                  scenarios that lever was run on (R10). reward, checkpoint and (since 2026-10-22, when ProjectAirSim's redraw made it
                  five-stack; the PI "3 ok", option B) redraw, run on every stack, are colored (max/100 in [0, 1]); the other levers
                  are raw points. The signed mean, every per-scenario change and the scenario of the maximum are kept in "raw".
                  None = the lever was not run on that stack and algorithm.
  sensing, hardware_path, requirements, completeness   rubric_static.json, every value with its own source.
  se              tables/se.json (analysis/inputs/se/build_se.py; plan Task 10): value = the IQM over the stack-algorithm's runs of
                  per-run SE (mean success at 0.5/1/2/3.5/5 M transitions / 100, on each scenario's matrix headline: the course arm
                  on S4/S6/S7, contact-free completion on S7), already 0-1, colored like coverage (more is better). None for a
                  stack-algorithm se.json does not hold (IsaacLab, ProjectAirSim) or one without a run that has SE. "raw" keeps the
                  interval, the mean, time-to-50, n and the curve; "pilot" the comparability verdicts per stack.
"""
import argparse
import csv
import json
import os
import statistics
import sys


def repo_root():
    d = os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):       # a worktree's .git is a file: exists(), never isdir()
        nd = os.path.dirname(d)
        if nd == d:
            raise RuntimeError("no .git marker above " + __file__)
        d = nd
    return d


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blind_floor as BF  # noqa: E402  (r97: the blind-floor rule for S5 and S6)
ROOT = repo_root()
V6 = os.path.join(ROOT, "analysis", "inputs")
T = os.path.join(V6, "tables")
CELLS = os.path.join(T, "figure_inputs", "cells_per_seed.csv")
WALL = os.path.join(T, "walltime.json")
STATIC = os.path.join(V6, "rubric_static.json")
OUT = os.path.join(T, "rubric.json")
E2 = os.path.join(V6, "e2", "data", "e2_report.json")
E3 = os.path.join(V6, "e3", "data", "e3_report.json")
E3_PAS = os.path.join(V6, "e3_pas", "data", "e3_pas_report.json")
SE = os.path.join(T, "se.json")
# round 2 (the PI 2026-11-14): IsaacLab PPO's sample efficiency, the shared-recipe control under build_se.py's SE rule
# (se/build_se_il.py: the 0.5/1/2/3.5 M ladder of the nearest periodic checkpoints, 100 episodes, seed 900, and the folded 5 M
# final). Its comparability check is the M1 re-score of the 40 control finals at seed 900 (b0), which repeated every stored payload
# bit for bit, so every IsaacLab run is admitted as PASS.
SE_IL = os.path.join(T, "se_il.json")
# r76: the evaluation-only bundle (H3) re-scored the task-reward S5/S7/S8 finals; its audited analyzer output (branch
# h3-analyzers, 5e3e97be, out_r4, byte copies) replaces the earlier-reward S5/S7/S8 parts of the redraw lever, the contact-rule lever,
# the contact share and sample efficiency. r80: out_r4 adds IsaacLab's S5/S7 (its E23 rows, 20 runs), so IsaacLab now has a contact
# share and a contact-rule lever; the lever is 0 by its own rule (clearance < 0.15 m with termination), not evidence of robustness.
# r91 (the PI 2026-11-15): out_r8 = out_r7 with the IsaacLab PPO redraws (seeds 901, 902; 80 evaluations) replaced by the re-run
# that seeds the generators with the evaluation seed after PPO.load (round-2 kit redraw_fix); the first redraws had re-drawn the
# spawn jitter only, because PPO.load restores the training seed and IsaacLab draws its layouts from the global generators.
# Made with the unchanged analyzer (branch h3-analyzers 9da3e30d, h3_emit.py) and an --il-control directory assembled from the M1
# control tree (plan, b0, il_e23) with s901/ and s902/ and their verdict rows taken from the redraw_fix tree; without the swap the
# analyzer reproduces out_r7 byte for byte, and diff_out.py out_r7 out_r8 reports 0 violations (only e1.json, summary.json,
# provenance.json and tex/redraw_rows.tex differ: IsaacLab PPO redraw lever 1.2 (S6) -> 3.8 (S5); pair sets changed under a
# redraw S5 PPO, S5 TD3, S6 PPO, S8 PPO -> S5 TD3, S8 PPO).
# r91 part B (maintainer 2026-11-16): out_r9 = out_r8 with the IsaacLab TD3 redraws (80 evaluations, tree v6_il_td3_redraw_fix) re-run
# the same way and paired against each run's record value at seed 900, not the GPU-1 gate900 re-run (h3an/build_out_r9.py wraps the
# unchanged analyzer; provenance.json il_td3_redraw lists the 80 payloads and the two runs whose base changed, S3 seeds 4 and 5).
# Only e1.json, summary.json, provenance.json and tex/redraw_rows.tex differ from out_r8: IsaacLab TD3 redraw lever 1.2 (S8) ->
# 1.6 (S3); pair sets, relations and leaders under a redraw are unchanged.
H3 = os.path.join(V6, "h3an", "out_r9")
# ROTOR (restructure 2026-11-28, E4-E10). When the cells are rotor-mode (cells_per_seed.csv carries the displaced attitude_ rows), the
# rubric reads the rotor-level records: SE tables/se_rotor.json (se/build_se_rotor.py; se_with_h3 and se_with_il are not applied),
# contact share and contact lever rotor_contact/out/contact.json, hours tables/walltime_rotor.json, survival survival_m/v3 (all 40 rotor
# cells; RANGE over the eight scenarios per stack), redraw cell moves rotor_redraw/out (or out_incomplete: cells without both redraws
# have no move, and a stack-algorithm with a missing or pending scenario has no lever), the CrazyFlow per-rotor contract
# (physics/cf_motor_ext/precheck/contract/contract_cf_motor.json, CrazyFlow then not ATTITUDE_COMMANDED), and every quantity that spans
# a pending TD3 cell is None (decision b). The reward lever compares course with harmonized-reward runs of the same rows; no rotor run
# was trained on the harmonized reward on S4/S6/S7, so it is None on the rotor rows.
SE_ROTOR = os.path.join(T, "se_rotor.json")
CONTACT_ROTOR = os.path.join(V6, "rotor_contact", "out", "contact.json")
WALL_ROTOR = os.path.join(T, "walltime_rotor.json")
REDRAW_ROTOR = (os.path.join(V6, "rotor_redraw", "out", "e1.json"), os.path.join(V6, "rotor_redraw", "out_incomplete", "e1.json"))
SURV = os.path.join(V6, "survival_m", "v3")
CONTRACT_CF_ROTOR = "physics/cf_motor_ext/precheck/contract/contract_cf_motor.json"
# 2026-12-01 (r07): the rotor-level rows of the contract. CrazyFlow per-rotor: the rotor time constants of the cf_motor_ext pre-check (M5, spin-up and
# spin-down judged within one control step), not the attitude-path fit of tau/cf.json. IsaacLab IL-R: the arm-R wrench check of the rotor interface
# (thrust at the neutral, maximum and minimum collective, angular acceleration by the registered 96-step slope, the lag fit C5), not the moment interface's
# contract_postfix/il.json.
CF_ROTOR_TAU = "physics/cf_motor_ext/precheck/contract/cfm_contract.json"
IL_ROTOR_CHECK = "il_interface/data/smoke/wrench_R.json"
ROTOR_PENDING = ()  # r07: no TD3 rotor cell is pending since fold-td3; was (("cf", "td3"), ("il", "td3"), ("gpb", "td3"))
ROTOR_ROWS = (("gpb", "ppo"), ("cf", "ppo"), ("il", "ppo"))          # stack-algorithms whose matrix row holds a rotor arm


def is_rotor(cells_path=CELLS):
    with open(cells_path, newline="") as f:
        return any(r["kind"].startswith(ROTOR_DISPLACED) for r in csv.DictReader(f))


def survival_rotor(root=SURV):
    """{stack: {"per_scenario": {S: mean steps}, "lo", "hi", "steps" (the lowest), "horizon"}} of the five rotor rows at the headline
    condition ppo_init_sigma_1.0, from survival M v3 (survival_m/v3/RESULTS.md): CPU rows out/iso/<row>_<S>.json (row cf_motor for
    CrazyFlow; gym-pybullet S8 out/s8fix/iso_s8fix/gpb_S8.json, the spawn-fixed env), IL-R il/out/il_r_<S>_r{1,2,3}.json (three repeats that
    must agree; headline_mean). Every file must be the v3 protocol M at 20 episodes and a 600-step horizon."""
    out = {}
    for sim, row in (("gpb", "gpb"), ("cf", "cf_motor"), ("fm", "fm"), ("pas", "pas")):
        per = {}
        for sc in SCEN:
            pth = (os.path.join(root, "out", "s8fix", "iso_s8fix", "gpb_S8.json") if (sim, sc) == ("gpb", "S8")
                   else os.path.join(root, "out", "iso", f"{row}_{sc}.json"))
            d = json.load(open(pth))
            if (d.get("protocol"), d.get("version"), d.get("episodes"), d.get("max_steps"), d.get("headline_condition")) != \
                    ("M", "v3", 20, 600, HORIZON_KEY):
                raise ValueError(f"{pth}: not survival M v3, 20 episodes, 600 steps, {HORIZON_KEY}")
            per[sc] = float(d["per_scenario"][sc][HORIZON_KEY]["mean"])
        out[sim] = per
    per = {}
    for sc in SCEN:
        v = []
        for k in (1, 2, 3):
            d = json.load(open(os.path.join(root, "il", "out", f"il_r_{sc}_r{k}.json")))
            if (d.get("protocol"), d.get("max_steps"), d.get("headline_condition"), d.get("interface")) != ("M", 600, HORIZON_KEY, "rotor"):
                raise ValueError(f"il_r_{sc}_r{k}.json: not protocol M, 600 steps, {HORIZON_KEY}, interface rotor")
            v.append(float(d["headline_mean"]))
        if len(set(v)) != 1:
            raise ValueError(f"IL-R {sc}: the three repeats differ {v}")
        per[sc] = v[0]
    out["il"] = per
    return {s: {"per_scenario": p, "lo": min(p.values()), "hi": max(p.values()), "steps": min(p.values()), "horizon": 600}
            for s, p in out.items()}


def pas_survival_disclosure(surv):
    """ROTOR (maintainer 2026-11-28, item 3): the ProjectAirSim disclosure of the survival row, from survival M v3. Before the restructure it
    said that ProjectAirSim was measured on S1-S3 only; v3 measures all eight scenarios, so the disclosure now states where its lowest mean
    lies against the four other stacks and that its order check covers the normal and repeat sweeps only (RESULTS.md, F4)."""
    p = surv["pas"]["per_scenario"]
    lo_sc = min(p, key=p.get)
    four = [x for s, v in surv.items() if s != "pas" for x in v["per_scenario"].values()]
    rel = "below" if p[lo_sc] < min(four) else ("within" if p[lo_sc] <= max(four) else "above")
    return (f"ProjectAirSim measured on S1-S8 (S1-S3 only before survival M v3), its lowest mean, {p[lo_sc]:.2f} on {lo_sc}, {rel} the range of "
            "the four other stacks, and its order check covers the normal and repeat sweeps only")


def survival_range_text(surv):
    """'from 19 to 26 control steps over all 40 rotor cells' (maintainer 2026-11-28), from the cells' means rounded half up."""
    v = [x for s in surv.values() for x in s["per_scenario"].values()]
    from decimal import Decimal, ROUND_HALF_UP
    r = lambda x: int(Decimal(repr(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))  # noqa: E731
    return f"from {r(min(v))} to {r(max(v))} control steps over all {len(v)} rotor cells"


def se_from_rotor(path=SE_ROTOR):
    """se.json's shape from tables/se_rotor.json: by_stack_algo of the four measured PPO rows (gpb, fm, cf per-rotor, IL-R), per_run of
    their 160 runs, and ProjectAirSim PPO once se_rotor.json fills its row (2026-11-28, 39 admitted runs); the two interface rows (RQ2) are kept apart under "interface_rows"."""
    J = json.load(open(path))
    rows = ("gpb_ppo", "fm_ppo", "cf_ppo", "il_ppo") + (("pas_ppo",) if J["by_row"].get("pas_ppo") else ())   # pas filled 2026-11-28
    rows += tuple(k for k in ("gpb_td3", "cf_td3", "il_td3") if J["by_row"].get(k))      # 2026-12-01 (r07): the TD3 rotor rows, from the td3_xhost ladders
    return {"by_stack_algo": {k: J["by_row"][k] for k in rows},
            "per_run": [dict(r, pilot=r.get("pilot") or "rotor ladder") for r in J["per_run"] if r["sim"] in ("gpb", "fm", "cf", "il", "pas")],
            "interface_rows": {k: J["by_row"][k] for k in ("cf_attitude_ppo", "il_wrench_ppo")}, "slots": {} if J["by_row"].get("pas_ppo") else {"pas_ppo": None},
            "ladder": "se/build_se_rotor.py (se_ladders/*, gpb_s8_spawnfix/ladder, se.json and h3an/out_r9/se.json per_run)"}


def rotor_redraw_moves(paths=REDRAW_ROTOR):
    """(moves in redraw_cell_moves' shape, the path read): the complete rotor redraw analysis when it exists, else the incomplete one."""
    for pth in paths:
        if os.path.isfile(pth):
            return h3_redraw_moves(json.load(open(pth, encoding="utf-8"))), os.path.relpath(pth, ROOT)
    return {}, None
H3_SC = ("S5", "S7", "S8")
LIBRARY = os.path.join(T, "figure_inputs", "library_per_seed.csv")
GATE4 = {s: os.path.join(V6, "gate4_all", f"{s}.json") for s in ("gpb", "cf", "fm", "il")}
GATE4["pas"] = os.path.join(V6, "pas", "gate34_results", "gate4.json")
CONTRACT = {"gpb": "contract_lagfix/gpb.json", "cf": "contract_postfix/cf.json", "fm": "contract_postfix/fm.json",
            "il": "contract_postfix/il.json", "pas": "pas/gate34_results/gate3_settle20.json"}
TAU = {"gpb": "tau/gpb_after_fix.json", "cf": "tau/cf.json", "fm": "tau/fm.json", "il": "tau/il.json"}   # pas: configured only

STACKS = ["gpb", "cf", "fm", "il", "pas"]
ALGOS = ["ppo", "td3"]
SCEN = [f"S{i}" for i in range(1, 9)]
COURSE_SC = ["S4", "S6", "S7"]
CONTACT_SC = ["S5", "S6", "S7"]
ATTAIN = 50.0
FLAGGED = ("S5", "S7", "S8")       # rows whose reward failed the scripted check or keeps its bonus after contact (main.tex RQ2)
ALIGNED = [sc for sc in SCEN if sc not in FLAGGED]
FLOOR_PTS = 5.0                    # emit_v6_tables.FLOOR_PTS: a five-seed mean at or below this is "at the floor"
HORIZON_KEY = "ppo_init_sigma_1.0"
ATTITUDE_COMMANDED = {"cf"}        # angular authority is its attitude controller's transient peak, not held to the target
COLORED_LEVERS = ("reward", "checkpoint", "redraw")      # run on all five stacks: bounded 0-1 (R10); redraw since 2026-10-22
LEVERS = ["reward", "checkpoint", "recipe", "shape", "library", "redraw", "contact", "physics"]
# r94 step F (2026-11-24): the main rubric table's Flightmare cell of "library / collection shape, PPO" ("-- / 20") and its two measured
# Deployment rows. The Flightmare collection-shape change is the lever "shape"; it is not a column of LEVER_TABLE of its own: emit_levers prints it in the
# Collection shape column (the "recipe" column) on the Flightmare PPO row, and plot_v6_rubric.library_recipe reads it beside "recipe".
FMR_READOUT = os.path.join(V6, "fmrecipe", "data", "readout_2152.txt")          # fm-ppo-recipe 25c61b37, registered readout
FMR_SC = ("S3", "S5")
STEP0 = os.path.join(V6, "refctrl", "sensors", "step0", "data")                   # sensor-step0 490b0ea7 (PREREG Amendment 4)
STEP0_FILE = {"gpb": "gpb/gpb_step0.json", "cf": "cf/cf_step0.json", "fm": "fm/fm_step0.json",
              "il": "il_raw/record/il_step0.json", "pas": "pas/pas_step0.json"}
IMU_READOUT = os.path.join(V6, "refctrl", "imu", "data", "readout", "imu_step1_readout.json")   # imu-step1 f634a853 (Amendment 5)
SENSOR_DATA = os.path.join(V6, "refctrl", "sensors", "data")
IMU_RECORDINGS = {"il": ("imu_il",), "pas": ("imu_pas_defaults", "imu_pas_example")}           # the controls are not the stack's setting
MEMS_RATIO = 1.25            # judgment call (not registered): "MEMS level" = every axis' noise density within 25 % above the BMI160 range on
IDEAL_SIM = 1e-9             # the Allan scale (observed 1.01-1.19) and inside it as the data sheet stands; "none" = at least 4 orders below it


def bounded(x):
    return max(0.0, min(1.0, float(x) / 100.0))


def key(sim, algo):
    return f"{sim}|{algo}"


# ------------------------------------------------------------------------------------------------------------------------ cells
PRIORITY = {"harm": 0, "course": 1, "task": 2}
ROTOR_DISPLACED = ("attitude_", "wrench_", "oldenv_")      # == emit_v6_tables.ROTOR_DISPLACED values (checked in test_emit_v6_tables_rotor)
ROTOR_MATRIX_KIND = {"S1": "harm", "S2": "harm", "S3": "harm", "S4": "course", "S5": "task", "S6": "course", "S7": "task",
                     "S8": "task"}                         # == emit_v6_tables.MATRIX_KIND


def load_cells(path=CELLS, kind=None, script=False):
    """{(sim, scenario, algo, rule): {seed: row}}. kind=None: the paper's selection, a kind=course row winning over a kind=harm row
    for the same (sim, scenario, algo, rule, seed) whatever the row order (ruling R4). kind="harm"/"course": that kind only.
    M1: rows of kind "script_<kind>" (IsaacLab PPO's script-default recipe, beside the shared-recipe control of the matrix) are
    skipped, unless script=True, when each is read as its <kind> and replaces the control row of the same key."""
    best = {}
    rows = list(csv.DictReader(open(path, newline="")))
    # ROTOR (restructure 2026-11-28): inputs that carry the displaced CrazyFlow / IsaacLab / gym-pybullet S8 rows (kinds attitude_*,
    # wrench_*, oldenv_*) are rotor-mode. Their displaced rows are never read here, and the selection is by the matrix kind of the
    # scenario only (harm S1-S3, course S4/S6, task S5/S7/S8): a pending rotor TD3 cell has no row of that kind, and the priority rule
    # below must not fall back to the harmonized-reward attitude / wrench row of the same key.
    rotor = any(r["kind"].startswith(ROTOR_DISPLACED) for r in rows)
    for r in rows:
        if r["kind"].startswith(ROTOR_DISPLACED):
            continue
        if rotor and kind is None and not r["kind"].startswith("script_") and r["kind"] != ROTOR_MATRIX_KIND[r["scenario"]]:
            continue
        if r["kind"].startswith("script_"):
            if not script:
                continue
            r = dict(r, kind=r["kind"][len("script_"):], script="1")
        elif script and (r["sim"], r["algo"]) == ("il", "ppo"):
            r = dict(r, script="")
        if kind is not None and r["kind"] != kind:
            continue
        k = (r["sim"], r["scenario"], r["algo"], r["rule"], r["seed"])
        # r73g: a kind=task row (the G3 fold, S5/S7/S8) wins over course and harm; course still wins over harm
        if script and k in best and best[k].get("script") != r.get("script"):
            if r.get("script"):
                best[k] = r                  # the script row replaces the control row of the same key
            continue
        if k not in best or PRIORITY[r["kind"]] > PRIORITY[best[k]["kind"]]:
            best[k] = r
    out = {}
    for (sim, sc, algo, rule, seed), r in best.items():
        out.setdefault((sim, sc, algo, rule), {})[seed] = r
    return out


def _seeds(C, sim, sc, algo, rule="final"):
    return C.get((sim, sc, algo, rule))


def _mean_head(C, sim, sc, algo, rule="final", field="head"):
    s = _seeds(C, sim, sc, algo, rule)
    return statistics.mean(float(r[field]) for r in s.values()) if s else None


def coverage(C, sim, algo, scens=SCEN, rule="final", threshold=ATTAIN, floors=None):
    """(attained, reliable) of the scenarios `scens` (default all 8) at one checkpoint rule (default final), or None when the cell was
    not run. r97 (the PI 2026-11-23, referee T1): on S5 and S6 a cell is attained only when its five-seed mean is also at least
    blind_floor.MARGIN points above the stack's blind floor (and reliable only when it is attained); `floors` None reads them from
    the PID record (blind_floor.floors), {} or any dict is used as given."""
    att = rel = 0
    seen = False
    for sc in scens:
        s = _seeds(C, sim, sc, algo, rule)
        if not s:
            continue
        seen = True
        a, r = BF.attained_reliable_cell([float(x["head"]) for x in s.values()], sim, sc, threshold, floors)
        att += a
        rel += r
    return (att, rel) if seen else None


def floor_scenarios(C):
    """{algo: [scenarios where every stack that ran the cell sits at the floor]}, computed from the cells, never listed."""
    out = {}
    for algo in ALGOS:
        fl = []
        for sc in SCEN:
            ms = [_mean_head(C, s, sc, algo) for s in STACKS]
            ms = [m for m in ms if m is not None]
            if ms and all(m <= FLOOR_PTS for m in ms):
                fl.append(sc)
        out[algo] = fl
    return out


def with_pas(e2, e3, pas_path=E3_PAS):
    """Copies of the E2 and E3 reports with ProjectAirSim's cells (e3_pas_report.json: e2_cells, e2_headline, e3_cells) added beside
    the four stacks' cells, which are left as they are. pas_path None or missing: the reports unchanged."""
    if not pas_path or not os.path.exists(pas_path):
        return e2, e3
    P = json.load(open(pas_path))
    e2 = dict(e2, cells={**e2.get("cells", {}), **P["e2_cells"]}, headline={**e2.get("headline", {}), **P["e2_headline"]})
    e3 = dict(e3, cells={**e3.get("cells", {}), **P["e3_cells"]})
    return e2, e3


def contact_share(E2_report, sim, algo):
    """Mean over S5-S7 of the five-seed mean contact share at 0.15 m (final checkpoint), in 0-1; None when no cell exists.
    The stored per-seed values are percent (0-100) and are divided by 100 (bounded). Needs all of S5-S7: a partial set is None."""
    cells = E2_report.get("cells", {})
    means = []
    for sc in CONTACT_SC:
        c = cells.get(f"{sim}_{sc}_{algo}")
        if not c:
            return None
        means.append(statistics.mean(bounded(v) for v in c["0.15"]["seeds"]))
    return round(statistics.mean(means), 4)


def _sig3(v):
    """Three significant figures, rounding half up (the printing of emit_rubric_table.sig3), as a float."""
    import math
    from decimal import Decimal, ROUND_HALF_UP
    if not v:
        return 0.0
    q = Decimal(1).scaleb(int(math.floor(math.log10(abs(v)))) - 2)
    return float(Decimal(repr(v)).quantize(q, rounding=ROUND_HALF_UP))


def wallclock(W, sim, algo, fastest_pending=False):
    """fastest_pending (ROTOR): the algorithm's fastest median spans a pending cell, so the ratio is None (never over a subset)."""
    e = W.get(f"{sim}_{algo}")
    if not e:
        return None
    # r73g: the ratio is taken between the hours as printed (three significant figures, half up), so a reader dividing the printed
    # hours lands on the printed ratio (audit r46 F2); with the unrounded hours 1.7697 / 0.2925 = 6.05 printed 6.1 against 1.77 / 0.293 = 6.04
    fastest = min(_sig3(v["median_h"]) for k, v in W.items() if k.endswith("_" + algo) and isinstance(v, dict) and "median_h" in v)
    return {"median_h": e["median_h"], "ratio_to_fastest": None if fastest_pending else round(_sig3(e["median_h"]) / fastest, 4),
            "steps_per_s": e.get("median_steps_per_s")}


# ------------------------------------------------------------------------------------------------------------------ forgiveness
def forgiveness_steps(sim):
    """(worst-scenario mean random-policy survival in control steps, episode horizon in steps) or None."""
    p = GATE4.get(sim)
    if not p or not os.path.exists(p):
        return None
    d = json.load(open(p))
    worst = min(v[HORIZON_KEY]["mean"] for v in d["per_scenario"].values())
    return (worst, int(d["max_steps"]))


# -------------------------------------------------------------------------------------------------------------- reproducibility
def reproducibility(S, sim, algo):
    f = S.get("factors", {}).get("reproducibility", {}).get("values", {}).get(key(sim, algo))
    return None if f is None else {k: v["value"] for k, v in f.items()}


# --------------------------------------------------------------------------------------------------------------- contract match
def _payload(rel):
    return json.load(open(os.path.join(V6, rel)))


def contract_match(sim, S=None, rotor=False):
    """{"thrust_pct", "angacc_pct", "tau_s", ...}; see the module docstring for the definitions. S: rubric_static.json (loaded), whose
    "contract_notes" add the cited cf spin-down time constant and the pas configured value. The rotor time constant is raw; there is
    no pass/fail flag."""
    # ROTOR (E8): CrazyFlow commanded per rotor is measured on its rotor interface (the cf_motor pre-check, supplement
    # ssec:physics_cfmotor: within 1.5% per axis), so it is not attitude-commanded there
    if rotor and sim == "il":
        return _contract_il_rotor()
    chk = _payload(CONTRACT_CF_ROTOR if (rotor and sim == "cf") else CONTRACT[sim])["checks"]
    thrust = max(abs(chk[k]["value"] - chk[k]["target"]) for k in ("hover", "ceiling", "floor")) * 100.0
    if sim in ATTITUDE_COMMANDED and not rotor:
        ang = None
    else:
        al = [v for k, v in chk.items() if k.startswith("alpha_")]
        ang = max(abs(abs(a["value"]) - abs(a["target"])) / abs(a["target"]) for a in al) * 100.0
    out = {"thrust_pct": round(thrust, 4), "angacc_pct": None if ang is None else round(ang, 3), "tau_s": None}
    if rotor and sim == "cf":
        m5 = _payload(CF_ROTOR_TAU)["checks"]["M5_rotor_lag"]["taus"]["cf_motor"]
        out["tau_s"], out["tau_spin_down_s"] = round(m5["up"], 4), round(m5["down"], 4)
        out["tau_note"] = "per-rotor rotor time constants of the cf_motor pre-check (M5), spin-up and spin-down"
        return out
    if sim in TAU:
        out["tau_s"] = round(_payload(TAU[sim])["tau_fit_s"], 4)
    for k, cell in ((S or {}).get("contract_notes", {}).get(sim, {})).items():
        out[k] = cell["value"]
    return out


def _contract_il_rotor():
    """IL-R (arm R): thrust error (largest |delivered - target| of C1 TW hover, ceiling and floor, percent of weight), angular-acceleration error (largest
    relative error of C1 alpha x, y, z, the registered least-squares slope over 96 steps) and the C5 lag fit, from the gated arm-R wrench check."""
    d = _payload(IL_ROTOR_CHECK)
    if d.get("verdict") != "PASS" or not d.get("gated") or d.get("interface") != "rotor":
        raise ValueError(f"{IL_ROTOR_CHECK}: not a gated PASS of the rotor interface")
    c1, c5 = d["checks"]["C1"], d["checks"]["C5"]
    thrust = max(abs(c1["TW"][k]["value"] - c1["TW"][k]["target"]) for k in ("hover", "ceiling", "floor")) * 100.0
    ang = max(abs(a["value"] - a["target"]) / abs(a["target"]) for a in c1["alpha"].values() if isinstance(a, dict) and "target" in a) * 100.0
    return {"thrust_pct": round(thrust, 4), "angacc_pct": round(ang, 3), "tau_s": round(c5["tau"], 4)}


# --------------------------------------------------------------------------------------------------------------------- levers
def _summ(deltas):
    """deltas: {cell: signed change in points}. {"max_abs", "max_cell", "max_scenario", "signed_mean", "deltas"} or None when empty
    or when any change is missing. max_abs is the largest |change| (the first cell wins a tie)."""
    if not deltas or any(v is None for v in deltas.values()):
        return None
    cell = max(deltas, key=lambda c: abs(deltas[c]))
    return {"max_abs": round(abs(deltas[cell]), 4), "max_cell": cell, "max_scenario": cell.split("|")[-1],
            "signed_mean": round(statistics.mean(deltas.values()), 4),
            "deltas": {c: round(v, 4) for c, v in deltas.items()}}


def _diff(a, b):
    return None if a is None or b is None else a - b


def lever_reward(course, harm, sim, algo):
    """Reward form: course-reward minus harmonized-reward five-seed mean COMPLETION at the final checkpoint on S4, S6, S7. The `compl`
    column is used for both arms: a harmonized-reward row's `head` is Reach (arrival at the first gate), not completion, while the course
    rows' `head` and `compl` are the course completion (S7 contact-free)."""
    return _summ({sc: _diff(_mean_head(course, sim, sc, algo, field="compl"), _mean_head(harm, sim, sc, algo, field="compl"))
                  for sc in COURSE_SC})


def lever_checkpoint(C, sim, algo):
    """Checkpoint rule: best minus final five-seed mean headline on each of the eight scenarios."""
    return _summ({sc: _diff(_mean_head(C, sim, sc, algo, "best"), _mean_head(C, sim, sc, algo, "final")) for sc in SCEN})


def lever_recipe(means):
    """IsaacLab PPO: reference recipe (256x16, 5 M) minus the script recipe at 128x64, 5 M (M1: no longer the matrix row), final five-seed mean headline per scenario.
    means: {(column, scenario): mean}, columns as in emit_recipe_table (A, B)."""
    return _summ({sc: means[("B", sc)] - means[("A", sc)] for sc in SCEN})


def fm_shape_readout(path=FMR_READOUT):
    """{scenario: {"base": [five finals], "R1": [...], "R2": [...]}} from the registered readout of the Flightmare recipe test, final
    checkpoint ("decides") sections. Each arm's printed mean must be the mean of its five seeds."""
    import re
    text = open(path, encoding="utf-8").read()
    arms = {"base": "same-host base (matrix recipe)", "R1": "R1 16 x 512, minibatch 256", "R2": "R2 4 x 2048, minibatch 4096"}
    out = {}
    for sec in re.split(r"(?m)^== ", text)[1:]:
        sc = sec.split()[0]
        m = re.search(r"-- final checkpoint \(decides\)\n(.*?)(?=\n  -- best|\nREADING|\Z)", sec, re.S)
        if m is None:
            raise ValueError(f"{path}: no final-checkpoint section for {sc}")
        out[sc] = {}
        for k, label in arms.items():
            mm = re.search(r"^\s+" + re.escape(label) + r"\s+((?:-?\d+(?:\.\d+)?\s+){5})mean (-?\d+(?:\.\d+)?) sd", m.group(1), re.M)
            if mm is None:
                raise ValueError(f"{path}: {sc} has no row '{label}'")
            v = [float(x) for x in mm.group(1).split()]
            if abs(statistics.mean(v) - float(mm.group(2))) > 0.05:
                raise ValueError(f"{path}: {sc} {k}: the seeds average {statistics.mean(v):.2f}, the readout prints {mm.group(2)}")
            out[sc][k] = v
        d = re.search(r"R1 vs same-host base: \w+\s+\(difference ([+-]\d+(?:\.\d+)?) points", m.group(1))
        if d is None or abs(float(d.group(1)) - (statistics.mean(out[sc]["R1"]) - statistics.mean(out[sc]["base"]))) > 0.05:
            raise ValueError(f"{path}: {sc}: the readout's R1 difference does not equal the difference of the seed means")
    return out


def lever_shape(readout=None):
    """Flightmare PPO: 16 environments x 512 steps (R1) minus the matrix recipe's 4 x 2048 on the same host, same rollout size, final
    five-seed mean on S3 and S5 (the scenarios of the registered test). Cells are 'R1|scenario'."""
    R = readout if readout is not None else fm_shape_readout()
    return _summ({f"R1|{sc}": statistics.mean(R[sc]["R1"]) - statistics.mean(R[sc]["base"]) for sc in FMR_SC})


def load_recipe_means():
    import emit_recipe_table as RT
    t = RT.build()
    return {(c, sc): RT.half_stats(t, c, sc, "final", False)[0] for c in "AB" for sc in SCEN}


def lever_library(rows):
    """IsaacLab PPO: for each of the three other libraries (RSL-RL, skrl, rl-games) and scenario, the library's final five-seed mean
    minus SB3's, each library at its own defaults at the matrix's data shape. Cells are 'library|scenario'. rows: library_per_seed.csv."""
    V = {}
    for r in rows:
        if r["rule"] == "final":
            V.setdefault((r["library"], r["scenario"]), []).append(float(r["value"]))
    mean = lambda lib, sc: statistics.mean(V[(lib, sc)])  # noqa: E731
    return _summ({f"{lib}|{sc}": mean(lib, sc) - mean("sb3", sc) for lib in ("rsl_rl", "skrl", "rl_games") for sc in SCEN})


def redraw_cell_moves(e1_dir=os.path.join(V6, "e1", "data"), manifest=os.path.join(V6, "e1", "e1_final_manifest.csv"), pas=None):
    """{redraw seed: {(sim, scenario, algo): |change of the five-seed cell mean|}} for the two evaluation-seed redraws, built with the
    E1 analysis's own loaders (e1_analyze) so the baseline is the one E1 used (stored value, IsaacLab paired on GPU 1).
    ProjectAirSim (the PI 2026-10-22): its cells are added from pas (emit_v6_scoring.pas_redraw_values(), read when None), each
    paired against pas's own re-evaluation at seed 900, as e1_pas/cross_stack.py computes its redraw lever. pas=False leaves
    them out (the four-stack moves)."""
    sys.path.insert(0, os.path.join(V6, "e1"))
    import e1_analyze as A
    import e1_run as R1
    rows = R1.load_manifest(manifest)
    base = A.paired_baseline(rows, A.stored_headlines(rows, ROOT), A.phase_headlines(rows, e1_dir, "gate900", only_ok=False))
    vp = {d["run"]: d["ok"] or bool(d.get("provenance_only"))
          for d in map(json.loads, open(os.path.join(e1_dir, "gate900", "verdicts.jsonl")))}
    out = {}
    for sd in (901, 902):
        groups = {}
        for k, v in A.redraw_values(rows, e1_dir, sd, vp).items():
            if k in base:
                groups.setdefault(k[:3], []).append((base[k], v))
        out[sd] = {g: abs(statistics.mean(b for _, b in ps) - statistics.mean(a for a, _ in ps)) for g, ps in groups.items()}
    if pas is False:
        return out
    if pas is None:
        import emit_v6_scoring as S
        pas = S.pas_redraw_values()
    for sd in (901, 902):
        groups = {}
        for k, v in pas[sd].items():
            groups.setdefault(k[:3], []).append((pas[900][k], v))
        out[sd].update({g: abs(statistics.mean(b for _, b in ps) - statistics.mean(a for a, _ in ps)) for g, ps in groups.items()})
    return out


def lever_redraw(moves, sim, algo):
    """Evaluation redraw: per scenario, the larger of the two redraws' |change of the five-seed cell mean|, final checkpoints (no
    direction, so the signed mean is the mean absolute change). moves: redraw_cell_moves(). None for a stack with no redraw (every
    stack has one since 2026-10-22)."""
    d = {}
    for sc in SCEN:
        v = [m[(sim, sc, algo)] for m in moves.values() if (sim, sc, algo) in m]
        if v:
            d[sc] = max(v)
    return _summ(d)


def lever_contact(e2, e3, sim, algo):
    """One contact rule: on the same E3 episodes, completion with minimum clearance of at least 0.15 m (safe_completion@0.15) minus the
    completion under the stack's native rule, five-seed means, S5-S7. The native baseline is E3's `completion` on S5 (goal reached; on
    the four stacks S5 is unchanged by the rule, on pas PPO it moves 1.4 -> 1.0) and `completion_native_nocontact` on S6 and S7; where E3 has none (IsaacLab S7 keeps no contact counter) the
    matrix headline of E2 is used (0 by construction). pas: its cells once with_pas() has added them."""
    d = {}
    for sc in CONTACT_SC:
        c = f"{sim}_{sc}_{algo}"
        x = e3.get("cells", {}).get(c)
        if x is None:
            return None
        base = x["completion"] if sc == "S5" else x.get("completion_native_nocontact")
        base = base["mean"] if base else e2.get("headline", {}).get(c)
        d[sc] = _diff(x["safe_completion@0.15"]["mean"], base)
    return _summ(d)


LEVER_NOTES = {
    "reward": ("Largest change of a five-seed cell mean, in points divided by 100: course reward against harmonized reward, completion at "
                "the final checkpoint, over S4, S6, S7. Run on every stack and algorithm.", True),
    "checkpoint": ("Largest change of a five-seed cell mean, in points divided by 100: best against final checkpoint, headline, over the "
                   "eight scenarios. Run on every stack and algorithm.", True),
    "recipe": ("Largest change of a five-seed cell mean, in points: IsaacLab PPO reference recipe (256x16, 5 M) against the script recipe "
               "(128x64, 5 M), final checkpoint, over the eight scenarios. IsaacLab PPO only.", False),
    "shape": ("Largest change of a five-seed cell mean, in points: Flightmare PPO collecting 16 environments x 512 steps against the matrix "
              "recipe's 4 x 2048 on the same host (same rollout size), final checkpoint, S3 and S5 only (fm-ppo-recipe, registered readout). "
              "Flightmare PPO only; the supplement's lever table does not carry it.", False),
    "library": ("Largest change of a five-seed cell mean, in points: IsaacLab PPO under RSL-RL, skrl or rl-games against SB3, each at its "
                "own defaults at the matrix's data shape, final checkpoint, over the eight scenarios. IsaacLab PPO only.", False),
    "redraw": ("Largest change of a five-seed cell mean, in points divided by 100, when the 100 evaluation episodes are redrawn (seeds "
               "901 and 902), final checkpoints, over the eight scenarios; no direction. Run on every stack and algorithm "
               "(ProjectAirSim against its own re-evaluation at the reported seed).", True),
    "contact": ("Largest change of a five-seed cell mean, in points: completion with a minimum clearance of at least 0.15 m against "
                "completion under the stack's native contact rule, same episodes (IsaacLab S7 has none: the matrix headline), final checkpoint, "
                "over S5, S6, S7. r76: S5 and S7 are the evaluation-only bundle's re-score of the task-reward finals (H3); r80: IsaacLab's "
                "included, whose own rule is the 0.15 m threshold with termination, so its lever at 0.15 m is 0 by construction. Five "
                "stacks, both algorithms.", False),
    "physics": ("Largest change of a five-seed cell mean, in points, of a physics variant against its base cell. Not yet measured on any "
                "stack (part B of the plan).", False),
}


def lever_moves(cells_path=CELLS, e2_path=E2, e3_path=E3, library_path=LIBRARY, recipe_means=None, redraw_moves=None, pas_path=E3_PAS,
                h3=None, fm_readout=None):
    """{lever: {"sim|algo": summary|None}} for the seven levers (summary: see _summ); LEVER_NOTES defines each statistic.
    h3: load_h3(); with it the redraw lever reads H3's cell moves (unless redraw_moves is given) and the contact lever H3's 0.15 m reading."""
    C = load_cells(cells_path)
    harm = load_cells(cells_path, kind="harm")
    Cs = load_cells(cells_path, script=True)
    e2, e3 = with_pas(*(json.load(open(p)) for p in (e2_path, e3_path)), pas_path)
    lib = list(csv.DictReader(open(library_path, newline="")))
    moves = redraw_moves if redraw_moves is not None else (h3_redraw_moves(h3["e1"]) if h3 else redraw_cell_moves())
    out = {lv: {key(s, a): None for s in STACKS for a in ALGOS} for lv in LEVERS}
    for s in STACKS:
        for a in ALGOS:
            k = key(s, a)
            # M1: IsaacLab PPO's harmonized-reward rows are the script recipe, so its reward lever compares the script recipe's
            # course/task rows with them, never the shared-recipe control
            out["reward"][k] = lever_reward(Cs if k == "il|ppo" else C, harm, s, a)
            out["checkpoint"][k] = lever_checkpoint(C, s, a)
            out["redraw"][k] = lever_redraw(moves, s, a)
            out["contact"][k] = h3_lever_contact(h3["contact"], s, a) if h3 else lever_contact(e2, e3, s, a)
    out["library"]["il|ppo"] = lever_library(lib)
    out["recipe"]["il|ppo"] = lever_recipe(recipe_means if recipe_means is not None else load_recipe_means())
    out["shape"]["fm|ppo"] = lever_shape(fm_readout if fm_readout is not None else fm_shape_readout())
    return out


def lever_value(lever, summary):
    """The number a table or figure shows: colored levers max/100 bounded to [0, 1], the others raw points; None when not run."""
    if summary is None:
        return None
    return round(bounded(summary["max_abs"]), 4) if lever in COLORED_LEVERS else round(summary["max_abs"], 4)


# ------------------------------------------------------------------------------------------------------------------------- H3
def load_h3(h3_dir=H3):
    """{"e1", "contact", "se"}: the H3 analyzer's JSON output, or None when h3_dir is None or absent."""
    if not h3_dir or not os.path.isdir(h3_dir):
        return None
    return {n: json.load(open(os.path.join(h3_dir, f"{n}.json"), encoding="utf-8")) for n in ("e1", "contact", "se")}


def h3_redraw_moves(e1):
    """{redraw seed: {(sim, scenario, algo): |change of the five-seed cell mean|}} from the H3 E1 analysis (400 final checkpoints, the
    task-reward S5/S7/S8 finals included), the shape redraw_cell_moves() returns."""
    out = {}
    for cell, by in e1["cell_moves"].items():
        sim, sc, algo = cell.split("_")
        for sd, v in by.items():
            out.setdefault(int(sd), {})[(sim, sc, algo)] = v["move"]
    return out


def h3_contact_share(contact, sim, algo):
    """Mean over S5-S7 of the five-seed mean contact share at 0.15 m, 0-1 (H3: S5/S7 task-reward finals, S6 the existing E2 cells);
    None where H3 has no value."""
    v = contact["rubric_share"].get(key(sim, algo), {}).get("@0.15")
    return None if not v or v.get("share") is None else round(v["share"] / 100, 4)


def h3_lever_contact(contact, sim, algo):
    """Contact rule at 0.15 m (H3): safe completion minus native completion per scenario of S5-S7; None where H3 has no value."""
    v = contact["lever"].get(key(sim, algo), {}).get("@0.15")
    if not v or v.get("max_abs") is None:
        return None
    return _summ({sc: v["per_scenario"][sc] for sc in CONTACT_SC})


def se_with_h3(se, h3se):
    """se.json with H3's sample efficiency: per stack and algorithm the 40 runs of H3 (the 25 of S1-S4 and S6 unchanged, the 15
    task-reward runs of S5, S7, S8 with their ladder), so by_stack_algo is H3's aggregate and per_run keeps the S1-S4/S6 rows and adds
    H3's. A task run's 5 M point is its final value, admitted because the bundle's seed-900 re-run repeated it (D8 X8b: 150 PASS on
    the CPU stacks), so its comparability verdict is PASS."""
    keep = [r for r in se.get("per_run", []) if r["scenario"] not in H3_SC]
    add = [dict(r, pilot="PASS", arm="task") for r in h3se["per_run"]]
    return dict(se, by_stack_algo=h3se["aggregate"], per_run=keep + add)


# ----------------------------------------------------------------------------------------------------------------------- build
def sample_efficiency(se, sim, algo):
    """IQM of per-run SE for one stack and algorithm, or None (not in se.json, or no run with SE)."""
    a = se.get("by_stack_algo", {}).get(f"{sim}_{algo}")
    return a["se_iqm"] if a and a.get("n_with_se") else None


def se_raw(se, sim, algo):
    """Everything the supplement table and the prose quote, for one stack and algorithm (None when not measured)."""
    a = se.get("by_stack_algo", {}).get(f"{sim}_{algo}")
    if not a or not a.get("n_with_se"):
        return None
    keep = ("se_iqm", "se_iqm_ci95", "se_mean", "se_mean_ci95", "n_runs", "n_with_se", "n_missing_se", "t50_reached",
            "t50_censored", "t50_undetermined", "t50_median_step")
    out = {k: a[k] for k in keep}
    out["curve"] = {k: v["mean"] for k, v in a["curve"].items()}
    by = {}
    for r in se.get("per_run", []):                       # runs whose first point >= 50 is each ladder step
        if (r["sim"], r["algo"]) == (sim, algo) and r["t50"][0] == "reached":
            by[str(r["t50"][1])] = by.get(str(r["t50"][1]), 0) + 1
    out["t50_by_step"] = by
    return out


def se_with_il(se, seil):
    """se.json with IsaacLab PPO's sample efficiency (se_il.json): by_stack_algo gains il_ppo, per_run gains its 40 runs."""
    if not seil:
        return se
    by = dict(se.get("by_stack_algo", {}))
    by["il_ppo"] = seil["by_stack_algo"]["il_ppo"]
    return dict(se, by_stack_algo=by, per_run=list(se.get("per_run", [])) + list(seil["per_run"]))


def se_pilot(se):
    """{sim: {verdict: runs}} over the runs se.json scored, and the course-arm count."""
    out = {}
    for r in se.get("per_run", []):
        d = out.setdefault(r["sim"], {})
        d[r.get("pilot")] = d.get(r.get("pilot"), 0) + 1
    return {"by_sim": out, "course_runs": sum(1 for r in se.get("per_run", []) if r.get("arm") == "course"),
            "runs": len(se.get("per_run", [])), "refused_payloads": len(se.get("refused_payloads", []))}


def _static_factor(spec):
    """Flatten a cited static factor: values[key][item] = value, sources[key][item] = source."""
    vals = {k: {i: c["value"] for i, c in items.items()} for k, items in spec["values"].items()}
    srcs = {k: {i: c["source"] for i, c in items.items()} for k, items in spec["values"].items()}
    out = {k: v for k, v in spec.items() if k not in ("values",)}
    out.update({"values": vals, "sources": srcs, "note": spec.get("note", "")})
    return out


def build(cells_path=CELLS, wall_path=WALL, static_path=STATIC, e2_path=E2, e3_path=E3, recipe_means=None, redraw_moves=None,
          se_path=SE, pas_path=E3_PAS, h3_dir=H3, se_il_path=SE_IL, fm_readout=None, step0_dir=STEP0, imu_readout=IMU_READOUT,
          sensor_dir=SENSOR_DATA):
    C = load_cells(cells_path)
    rotor = is_rotor(cells_path)
    H = load_h3(h3_dir)
    if rotor:
        # the rotor contact analysis stands in for H3's contact; H3's e1 (attitude / wrench rows) and se are not read
        H3se = H["se"] if H else None            # kept only for the untouched TD3 rows' sample efficiency (Flightmare TD3)
        H = {"e1": None, "contact": json.load(open(CONTACT_ROTOR, encoding="utf-8")), "se": None}
        if wall_path == WALL and os.path.isfile(WALL_ROTOR):
            wall_path = WALL_ROTOR
    W = {k: v for k, v in json.load(open(wall_path)).items() if v is not None}
    S = json.load(open(static_path)) if os.path.exists(static_path) else {}
    E2r, _ = with_pas(json.load(open(e2_path)), {}, pas_path)
    f = {}
    cov = {key(s, a): (None if (rotor and (s, a) in ROTOR_PENDING) else coverage(C, s, a))     # ROTOR: never over a subset
           for s in STACKS for a in ALGOS}            # computed once per key
    f["coverage"] = {"block": "Outcomes", "kind": "colored", "per": "stack_algo", "scale": 8,
                     "values": {k: (list(v) if v else None) for k, v in cov.items()},
                     "note": "scenarios attained (some seed >= 50; on S5 and S6 also a five-seed mean at least 10 points above the stack's blind floor) and "
                             "reliable (every seed >= 50, and attained) at the final checkpoint, of 8"}
    # r73g (H1): the "of 5" count over the unflagged scenarios is gone; coverage is over all eight only
    # r97: IsaacLab PPO under its script recipe (the cells the shared-recipe control replaced in the matrix), the same rule; read for
    # the profile figure's hollow markers and checked against the 3 (0) of Table 5's note c
    scr = coverage(load_cells(cells_path, script=True), "il", "ppo")
    f["coverage"]["script_recipe"] = {key("il", "ppo"): list(scr) if scr else None}
    if rotor:
        SEd = se_from_rotor()                    # se_with_h3 / se_with_il are not applied on the rotor rows (E6)
        # 2026-11-28: a TD3 row with no pending cell and no rotor arm (Flightmare) keeps its pre-restructure value, se.json with H3's
        # task-reward runs exactly as before; a pending TD3 row (CrazyFlow, IsaacLab, gym-pybullet S8) has none
        if H3se and se_path and os.path.exists(se_path):
            base = se_with_h3(json.load(open(se_path)), H3se)
            for s in STACKS:
                a = base["by_stack_algo"].get(f"{s}_td3")
                if (s, "td3") in ROTOR_PENDING or not a or f"{s}_td3" in SEd["by_stack_algo"]:      # r07: a TD3 rotor row of se_rotor.json is not replaced
                    continue
                SEd["by_stack_algo"][f"{s}_td3"] = a
                SEd["per_run"] += [r for r in base["per_run"] if (r["sim"], r["algo"]) == (s, "td3")]
    else:
        SEd = json.load(open(se_path)) if se_path and os.path.exists(se_path) else {}
        if H and SEd:
            SEd = se_with_h3(SEd, H["se"])
        if SEd and se_il_path and os.path.exists(se_il_path):
            SEd = se_with_il(SEd, json.load(open(se_il_path)))
    f["se"] = {"block": "Outcomes", "kind": "colored", "per": "stack_algo",
               "values": {key(s, a): sample_efficiency(SEd, s, a) for s in STACKS for a in ALGOS},
               "raw": {key(s, a): se_raw(SEd, s, a) for s in STACKS for a in ALGOS},
               "pilot": se_pilot(SEd), "ladder": SEd.get("ladder"),
               "note": "sample efficiency: IQM over 8 scenarios x 5 seeds of the per-run mean success at 0.5, 1, 2, 3.5 and 5 M "
                       "transitions / 100, on each scenario's matrix headline; measured on gym-pybullet, CrazyFlow, Flightmare and "
                       "IsaacLab PPO (IsaacLab at the nearest periodic checkpoint, at most 224 transitions from the step); not on "
                       "ProjectAirSim, whose evaluation is not bit-reproducible, which the comparability check requires"}
    f["contact_share"] = {"block": "Outcomes", "kind": "colored", "per": "stack_algo",
                          "values": {key(s, a): (h3_contact_share(H["contact"], s, a) if H else contact_share(E2r, s, a))
                                     for s in STACKS for a in ALGOS},
                          "note": "share of S5-S7 episodes within 0.15 m of an obstacle at the final checkpoint; read with coverage, since "
                                  "a policy that does not fly has little contact; S5 and S7 from the evaluation-only bundle (H3); IsaacLab's "
                                  "readings below 0.15 m are cut short by its own termination"}
    f["wallclock"] = {"block": "Cost", "kind": "raw", "per": "stack_algo",
                      "values": {key(s, a): wallclock(W, s, a, rotor and any(x == a for _, x in ROTOR_PENDING)) for s in STACKS for a in ALGOS},
                      "note": "operational timings on shared hosts; median hours per 5 M-transition run"}
    surv = survival_rotor() if rotor else None
    f["forgiveness"] = {"block": "Trust", "kind": "raw", "per": "stack",
                        "values": ({s: {"steps": v["steps"], "lo": v["lo"], "hi": v["hi"], "horizon": v["horizon"],
                                        "per_scenario": v["per_scenario"]} for s, v in surv.items()} if rotor else
                                   {s: (lambda sh: None if sh is None else {"steps": sh[0], "horizon": sh[1]})(forgiveness_steps(s))
                                    for s in STACKS}),
                        "note": "worst scenario's mean random-policy survival in control steps (episode horizon 600 steps); S1-S8 on the "
                                "four stacks, S1-S3 only on ProjectAirSim"}
    repro = S.get("factors", {}).get("reproducibility", {})
    f["reproducibility"] = {"block": "Trust", "kind": "yesno", "per": "stack_algo",
                            "values": {key(s, a): (None if (rotor and (s, a) in ROTOR_PENDING) else reproducibility(S, s, a))
                                       for s in STACKS for a in ALGOS},           # ROTOR: a pending TD3 half has no runs to repeat
                            "note": repro.get("note", "")}
    rmoves, rsrc = rotor_redraw_moves() if rotor else ({}, None)
    levers = lever_moves(cells_path, e2_path, e3_path, recipe_means=recipe_means,
                         redraw_moves=(rmoves if rotor else redraw_moves), h3=H, fm_readout=fm_readout)
    if rotor:
        for s in STACKS:
            for a in ALGOS:
                k = key(s, a)
                if (s, a) in ROTOR_PENDING:
                    for lv in LEVERS:
                        levers[lv][k] = None                 # spans a pending TD3 cell
                if (s, a) in ROTOR_ROWS:
                    levers["reward"][k] = None               # no harmonized-reward rotor run on S4/S6/S7
                if any((s, sc, a) not in m for m in rmoves.values() for sc in SCEN) or not rmoves:
                    levers["redraw"][k] = None               # a scenario without both rotor redraws (cf S8 PPO until its payloads land)
    f["protocol_sensitivity"] = {
        "block": "Trust", "kind": "levers", "per": "stack_algo",
        "values": {key(s, a): {lv: lever_value(lv, levers[lv][key(s, a)]) for lv in LEVERS} for s in STACKS for a in ALGOS},
        "raw": {key(s, a): {lv: levers[lv][key(s, a)] for lv in LEVERS} for s in STACKS for a in ALGOS},
        "levers": {lv: {"note": LEVER_NOTES[lv][0], "colored": LEVER_NOTES[lv][1]} for lv in LEVERS},
        "note": "per lever, the largest change of a five-seed cell mean; reward form, checkpoint rule and evaluation redraw, the levers "
                "run on all five stacks, are colored (points / 100), the others are raw points; the signed mean and every per-scenario "
                "change are in raw"}
    f["contract_match"] = {"block": "Modeled physics", "kind": "raw", "per": "stack",
                           "values": {s: contract_match(s, S, rotor=rotor) for s in STACKS},
                           "note": "thrust_pct: largest thrust error, percent of vehicle weight; angacc_pct: largest angular-acceleration "
                                   "error, percent (None on CrazyFlow, attitude loop); tau_s: fitted rotor time constant in seconds "
                                   "(contract 0.0649); CrazyFlow's rotor is the library reference rotor, disclosed, with a separate "
                                   "spin-down value; ProjectAirSim's is configured, not measured"}
    f["camera_obstacles"] = {"block": "Deployment", "kind": "raw", "per": "stack",
                             "values": {s: camera_obstacles(s, step0_dir) for s in STACKS},
                             "note": "sensor step 0 (refctrl PREREG Amendment 4): does the stack's camera image an S5 obstacle in the harness "
                                     "environment (depth and RGB rules registered before any frame was read); None: the stack's bindings "
                                     "return no frame through the harness environment (Flightmare)"}
    sensors = load_sensor_records(sensor_dir)
    imu = json.load(open(imu_readout, encoding="utf-8"))
    f["imu_noise"] = {"block": "Deployment", "kind": "raw", "per": "stack",
                      "values": {s: imu_noise(s, sensors, imu) for s in STACKS},
                      "note": "IMU noise at rest (refctrl PREREG Amendment 5, imu step 1): 'none' = the recorded IMU is noise-free; "
                              "'MEMS level' = its noise density is within MEMS_RATIO of the Bosch BMI160 range on the Allan scale and inside "
                              "it as the data sheet stands; 'no IMU' = the release offers none (sensor check)"}
    for fid, spec in S.get("factors", {}).items():           # documentation-sourced factors, each value cited
        if fid == "reproducibility":
            continue
        f[fid] = _static_factor(spec)
        f[fid].setdefault("per", "stack")
    out = {"stacks": STACKS, "algos": ALGOS, "floor_scenarios": floor_scenarios(C), "factors": f}
    if rotor:
        f["forgiveness"]["note"] = ("random-policy survival (survival M v3, PPO-init sigma 1.0, 20 episodes, 600-step horizon) on the rotor rows: "
                                    "the range of the eight scenario means per stack; " + survival_range_text(surv) + "; "
                                    + pas_survival_disclosure(surv))
        f["forgiveness"]["range_text"] = survival_range_text(surv)
        f["forgiveness"]["supplement_note"] = SURVIVAL_SUPP_NOTE
        f["protocol_sensitivity"]["redraw_source"] = rsrc
        out["rotor"] = {"pending": [key(s, a) for s, a in ROTOR_PENDING], "se": "tables/se_rotor.json", "contact": os.path.relpath(CONTACT_ROTOR, ROOT),
                        "hours": os.path.relpath(wall_path, ROOT), "redraw": rsrc, "survival": "survival_m/v3",
                        "contract_cf": CONTRACT_CF_ROTOR}
    return out


SURVIVAL_SUPP_NOTE = [
    "(a) the CrazyFlow attitude-interface and Flightmare S1-S3 cells ran on a plant stamp that differs from the pilot cell hash (the matrix "
    "cells of S1-S3 are pilot runs under an earlier plant hash); the worst value of either row is not on those scenarios",
    "(b) the IsaacLab rows ran with 20 parallel worlds on the RTX 3090 host (host_F), not on the training cards",
    "(c) IL-R S8 at sigma 0.20 has one world that ended at step 1 with no reason given; it is not the headline condition (sigma 1.0)",
    "(d) ProjectAirSim is measured on S1-S8 (on S1-S3 only before survival M v3); its order check covers the normal and repeat sweeps only, "
    "with no reversed sweep (survival_m/v3/RESULTS.md, F4)"]


# ------------------------------------------------------------------------------------------------ measured Deployment rows (r94 F)
def camera_obstacles(sim, root=STEP0):
    """{"imaged": True | False | None, "depth", "rgb", "source"} from the sensor-step-0 record of one stack. True: depth and RGB both image the
    S5 obstacle ('images'); False: both 'does_not_image'; None: both 'cannot_read' (no frame through the harness environment). Any other
    pairing has no row in the table and refuses."""
    rel = STEP0_FILE[sim]
    rec = json.load(open(os.path.join(root, rel), encoding="utf-8"))
    if rec.get("stack") != sim:
        raise ValueError(f"{rel}: the record is of stack {rec.get('stack')!r}, not {sim!r}")
    d, r = rec["summary"]["depth"], rec["summary"]["rgb"]
    verdict = {("images", "images"): True, ("does_not_image", "does_not_image"): False, ("cannot_read", "cannot_read"): None}
    if (d, r) not in verdict:
        raise ValueError(f"{rel}: depth {d!r} with RGB {r!r} has no rule in the rubric row")
    if rec["summary"].get("both_image") is not (verdict[(d, r)] is True):
        raise ValueError(f"{rel}: summary.both_image disagrees with its depth and RGB statuses")
    return {"imaged": verdict[(d, r)], "depth": d, "rgb": r,
            "source": os.path.relpath(os.path.join(root, rel), ROOT).replace(os.sep, "/")}


def load_sensor_records(root=SENSOR_DATA):
    """{stack: record} of the sensor check (analysis/inputs/refctrl/sensors/data/<stack>/<stack>.json)."""
    out = {}
    for sim in STACKS:
        p = os.path.join(root, sim, f"{sim}.json")
        if os.path.exists(p):
            out[sim] = json.load(open(p, encoding="utf-8"))
    return out


def imu_noise(sim, sensors, readout):
    """{"label": "no IMU" | "none" | "MEMS level", ...}. 'no IMU': the sensor check records the IMU as not offered. Otherwise the noise-density
    rows of the stack's recordings (the noise-off controls excluded) decide: 'none' when every row is below the reference with a measured
    value at most IDEAL_SIM (or none: numerical residue); 'MEMS level' when every row has a value and a ratio to the BMI160 range on the
    Allan scale of at most MEMS_RATIO, and lies within it as the data sheet stands (label_asis). Anything else has no word and refuses."""
    if sim not in sensors:
        raise ValueError(f"{sim}: no sensor-check record")
    status = sensors[sim]["sensors"]["imu"]["status"]
    if status == "not_offered":
        return {"label": "no IMU", "status": status, "source": "refctrl/sensors/data sensor check"}
    recs = IMU_RECORDINGS.get(sim)
    if status != "runs" or recs is None:
        raise ValueError(f"{sim}: the IMU status {status!r} has no recording in the IMU step-1 readout")
    rows = [r for r in readout["rows"] if r["recording"] in recs and r["quantity"] == "noise_density" and not r["control"]]
    if len(rows) != 6 * len(recs):
        raise ValueError(f"{sim}: {len(rows)} noise-density rows, expected {6 * len(recs)} (gyro and accel, three axes, {len(recs)} recordings)")
    if all(r["label"] == "below" and (r["sim"] is None or r["sim"] <= IDEAL_SIM) and r["label_asis"] == "below" for r in rows):
        label = "none"
    elif all(r["sim"] is not None and r["ratio"] is not None and r["ratio"] <= MEMS_RATIO and r["label_asis"] == "within" for r in rows):
        label = "MEMS level"
    else:
        raise ValueError(f"{sim}: the IMU noise-density rows are neither ideal nor at MEMS level (rule in imu_noise)")
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    return {"label": label, "status": status, "recordings": list(recs), "max_ratio": round(max(ratios), 3) if ratios else None,
            "source": os.path.relpath(IMU_READOUT, ROOT).replace(os.sep, "/")}


# ------------------------------------------------------------------------------------------------------- LaTeX blocks (Task 4)
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
NAME = {"gpb": "gym-pybullet", "cf": "CrazyFlow", "fm": "Flightmare", "il": "IsaacLab", "pas": "ProjectAirSim"}
ALGO_NAME = {"ppo": "PPO", "td3": "TD3"}
CITE = {"gpb": ["panerati2021learning"], "cf": ["crazyflow"], "fm": ["song2021flightmare"], "il": ["Mittal_2023", "isaacSim2025"],
        "pas": ["projectairsim2026"]}
LEVER_TABLE = ["checkpoint", "redraw", "contact", "library", "recipe"]     # physics: no stack has run it; r73e: the reward lever (course against
# harmonized reward) left the paper with the one-reward-per-scenario rule, so it is computed (lever_moves) but not tabled
UNSIGNED_LEVERS = ("redraw",)                                                          # stored as |change|: no direction
CHECKLIST_FACTORS = ["requirements", "hardware_path", "sensing", "completeness"]
CHECKLIST_GROUP = {"requirements": "Requirements",
                   "hardware_path": "Hardware path (routes to a vehicle, none exercised here)",
                   "sensing": "Sensing (capability; the policies here observe state only)",
                   "completeness": "Physics-model completeness (as run here)"}
ITEM_LABEL = {"pinned release": "Pinned release", "training device in the benchmark": "Training device here",
              "separate simulator server process": "Separate simulator server", "command level": "Command level",
              "autopilot firmware in the loop (SITL)": "Autopilot firmware in the loop, in software (SITL)",
              "autopilot firmware in the loop (HITL)": "Autopilot firmware in the loop, in hardware (HITL)",
              "ROS 1": "ROS~1 interface", "ROS 2": "ROS~2 interface", "RGB": "RGB camera", "depth": "Depth",
              "segmentation": "Segmentation", "LiDAR": "LiDAR", "IMU": "IMU", "event camera": "Event camera",
              "rotor dynamics": "Rotor dynamics", "motor lag": "Motor lag", "drag": "Aerodynamic drag",
              "ground effect": "Ground effect", "gyroscopic (propeller)": "Propeller gyroscopic torque",
              "contact physics": "Contact physics"}


def _half_up(v, nd=1):
    from decimal import Decimal, ROUND_HALF_UP
    return Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def lever_cell(lever, s):
    """One V6_LEVERS cell from a lever summary (see _summ)."""
    if s is None:
        return "--"
    if _half_up(s["max_abs"]) == 0:
        return "0.0"
    if lever in UNSIGNED_LEVERS:
        return f"{_half_up(s['max_abs'])} ({s['max_scenario']})"
    v = _half_up(s["deltas"][s["max_cell"]])
    return f"${'+' if v > 0 else '-'}{abs(v)}$ ({s['max_scenario']})"


def emit_levers(rubric):
    raw = rubric["factors"]["protocol_sensitivity"]["raw"]
    rows = []
    for s in STACKS:
        for a in ALGOS:
            name = NAME[s] if a == ALGOS[0] else ""
            # the Collection shape column: IsaacLab PPO's recipe lever (reference against script recipe) or Flightmare PPO's shape lever (16x512 against 4x2048)
            if key(s, a) in (rubric.get("rotor") or {}).get("pending", []):     # ROTOR (decision b): pending, visibly
                rows.append(" & ".join([name, ALGO_NAME[a]] + ["\\textit{pending}"] * len(LEVER_TABLE)) + " \\\\")
                continue
            cells = [lever_cell(lv, raw[key(s, a)][lv] if lv != "recipe" or raw[key(s, a)][lv] is not None else raw[key(s, a)].get("shape"))
                     for lv in LEVER_TABLE]
            rows.append(" & ".join([name, ALGO_NAME[a]] + cells) + " \\\\")
    return "\n".join(rows) + "\n"


def _tex(v):
    """Escape the LaTeX specials and allow a line break after a slash ("Flightmare/Flightlib" in a narrow column)."""
    s = str(v).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")
    return s.replace("/", "/\\allowbreak{}")


def checklist_cell(v):
    if v is None:
        return "--"
    if isinstance(v, bool):
        return "\\cmark" if v else "\\xmark"
    return _tex(v)


def emit_checklist(rubric):
    rows = []
    for fid in CHECKLIST_FACTORS:
        f = rubric["factors"][fid]
        rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{CHECKLIST_GROUP[fid]}}}}} \\\\")
        for it in f["items"]:
            cells = []
            for s in STACKS:
                c = checklist_cell(f["values"][s][it])
                if it == "pinned release":
                    c += "~\\cite{" + ",".join(CITE[s]) + "}"
                cells.append(c)
            rows.append(" & ".join([ITEM_LABEL[it]] + cells) + " \\\\")
    return "\n".join(rows) + "\n"


def _d3(v):
    return str(_half_up(v, 3))


def _steps(v):
    """A transition count in millions, as the supplement prints it: 500000 -> '0.5\\,M', 2750000 -> '2.75\\,M'."""
    return f"{v / 1e6:g}\\,M"


def emit_se(rubric):
    """One row per measured stack and algorithm (paper order, the stack named on its first row): runs with SE, the IQM and the
    mean with their 95 % intervals, runs reaching 50 / not by 5 M, and the median time-to-50 ('not reached' when it is censored)."""
    raw = rubric["factors"]["se"]["raw"]
    rows = []
    for s in STACKS:
        first = True
        for a in ALGOS:
            r = raw[key(s, a)]
            if r is None:
                continue
            ci = lambda c: f"[{_d3(c[0])}, {_d3(c[1])}]"                         # noqa: E731
            med = "not reached" if r["t50_median_step"] is None else _steps(r["t50_median_step"])
            rows.append(" & ".join([NAME[s] if first else "", ALGO_NAME[a], str(r["n_with_se"]),
                                    f"{_d3(r['se_iqm'])} {ci(r['se_iqm_ci95'])}", f"{_d3(r['se_mean'])} {ci(r['se_mean_ci95'])}",
                                    f"{r['t50_reached']} / {r['t50_censored']}", med]) + " \\\\")
            first = False
    return "\n".join(rows) + "\n"


# r15 (the PI 2026-11-30): the checklist table left Online Resource 1 (analysis/inputs/supp_moved_r14.tex; it duplicated the lower half
# of the main article's rubric table); emit_checklist stays for its tests, and --check fails while its markers are still in the file
BLOCKS = {"LEVERS": emit_levers, "SE": emit_se}
RETIRED = ("RUBRIC_CHECKLIST",)


def _block_re(name):
    import re
    return re.compile(rf"(%% V6_{name}_BEGIN[^\n]*\n)(.*?)(%% V6_{name}_END)", re.S)


def check_or_paste(rubric_path, supp_path, paste=False):
    """--check: exit 1 when rubric.json is stale or a block differs from its emit; --paste: rewrite the blocks (nothing written
    when the JSON is stale or a marker pair is missing)."""
    rubric = json.load(open(rubric_path, encoding="utf-8"))
    if json.loads(json.dumps(build(), sort_keys=True)) != rubric:
        print(f"REFUSE  {os.path.basename(rubric_path)} differs from the rubric built from the repository data; "
              "regenerate it (rubric_v6.py) first; nothing written")
        return 1
    text = open(supp_path, encoding="utf-8").read()
    bad = 0
    for name in RETIRED:                                                   # r15
        if f"%% V6_{name}_BEGIN" in text or f"%% V6_{name}_END" in text:
            print(f"XX V6_{name}: retired, but its markers are still in {os.path.basename(supp_path)}")
            bad += 1
    for name, fn in BLOCKS.items():
        want = fn(rubric)
        rx = _block_re(name)
        m = rx.search(text)
        if m is None:
            print(f"?? V6_{name} markers not found in {os.path.basename(supp_path)}")
            bad += 1
            continue
        if paste:
            text = rx.sub(lambda mm: mm.group(1) + want + mm.group(3), text)
            print(f"pasted V6_{name}: {len(want.splitlines())} rows -> {os.path.basename(supp_path)}")
        elif m.group(2) != want:
            got, exp = m.group(2).splitlines(), want.splitlines()
            nd = sum(x != y for x, y in zip(got, exp)) + abs(len(got) - len(exp))
            print(f"XX V6_{name}: {nd} row(s) differ from the emit")
            bad += 1
        else:
            print(f"ok V6_{name}")
    if paste:
        if bad:
            print("nothing written: markers missing")
            return 1
        with open(supp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return 0
    print(f"--check: {'OK' if not bad else str(bad) + ' block(s) differ'}")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--paste", action="store_true")
    ap.add_argument("--out", default=OUT, help="where to write the JSON (default tables/rubric.json)")
    ap.add_argument("--rubric", default=OUT, help="rubric.json the blocks are emitted from (--check / --paste)")
    ap.add_argument("--supp", default=SUPP, help="the LaTeX file holding the blocks (--check / --paste)")
    a = ap.parse_args(argv)
    if a.check or a.paste:
        return check_or_paste(a.rubric, a.supp, paste=a.paste)
    out = build()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"wrote {os.path.relpath(a.out, ROOT) if a.out.startswith(ROOT) else a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
