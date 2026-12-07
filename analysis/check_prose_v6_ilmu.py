#!/usr/bin/env python3
"""The IsaacLab PPO update-recipe sentences and table (all eight scenarios) must equal the folded arms. Read-only.

M1 (the PI 2026-11-14): the shared-recipe control (minibatch 256, orthogonal init., the CPU-bound stacks' update recipe) IS the matrix's
IsaacLab PPO row; the former matrix column is IsaacLab's script recipe (minibatch 4096, no orthogonal init.), RQ2's update-recipe lever.
The loaders keep their names: control is the shared recipe (the matrix row), matrix the script recipe (its arms: resultsV4/per_seed.csv
il S1-S3, course_f800_ppo il S4/S6, task_s578_ppo il S5/S7/S8). The text calls them "the shared recipe" and "the script recipe".

    .venv/bin/python analysis/check_prose_v6_ilmu.py [main.tex supplementary.tex]
    .venv/bin/python analysis/check_prose_v6_ilmu.py --emit-table      # prints the body of stab:matchedupdate

r73h: S5, S7 and S8 are on the task reward ("task completion", S8 is called Catch), so the control's S5/S7/S8 come from
resultsV4/arms/task_il_ppo_128x64_mb256_ortho (per_seed.csv final, v5rule/per_seed.csv best; secondary fields and GPUs in measures.csv)
and the matrix column's from resultsV4/arms/task_s578_ppo (the il_S5/S7/S8_ppo rows). Under the task reward contact ends an S7
episode, so there is no S7 clearance reading: the S7 raw and 0.15 m rows of the earlier table are one "S7 completion" row and the
clearance file (il_mu/data/s7_clearance_r71) is no longer read.

Sources: resultsV4/arms/il_ppo_128x64_mb256_ortho/{per_seed.csv, v5rule/per_seed.csv, measures.csv} (the control, S1-S4 and S6; the
rows that stay current), resultsV4/arms/task_il_ppo_128x64_mb256_ortho/{...} (the control, S5/S7/S8), resultsV4/arms/il_ppo_128x64_s4base
(the S4 same-GPU baseline). The comparator rows are the matrix's: resultsV4/per_seed.csv and v5rule/per_seed.csv (il S1/S2/S3 PPO, arm
il_ppo_128x64), resultsV4/arms/course_f800_ppo (il S4/S6, also the source of the RQ1 "IsaacLab PPO passes 1.4 gates" on S6), and
resultsV4/arms/task_s578_ppo (il S5/S7/S8). The matrix column's S5/S7/S8 training GPUs are read from the git-ignored stage metas
analysis/inputs/campaign/v6_task_s578/stage/<run>/meta.json (a missing meta FAILS, it is never skipped). Each fragment and table row is built FROM
the values, so a number that drifts in the data or the text is a FAIL. The wording also relies on conditions checked here, each a FAIL
of its own:
- the screen (exact two-sided permutation over the 252 splits, detected iff p < 0.05 and |diff| >= 10) detects exactly S4, S5, S6 and S8
  at the final checkpoint, all higher; at the best checkpoint the same four keep their class (detected, higher) and S7 is at the floor;
- every control S1/S2 value is 0 at the final checkpoint, every final S1/S2 control run is in the crashes-early class, every
  matrix S1/S2 value is 0 or 100 ("in any" / "every control run crashes early" / "in every episode"), S1/S2 undecided;
- S3: control seeds only 0 or 100 (the printed counts), the matrix column 0 on every seed, the screen undecided;
- S5: the control's seeds at the final checkpoint against the column's (completion, seeds at 50 or more);
- S6: the control's mean gates per episode (progress_mean, equal to mean_goals_reached, of four gates) and the matrix course arm's
  (the comparator the RQ1 "1.4 gates" sentence reads, pinned too); completion is a third of the courses; no seed's completion plus
  explicit contact exceeds 100 (the completed courses are contact-free); every seed is below 50, the four highest lie between the
  two printed numbers and the fifth below them, and the highest is at most five points short of 50;
- S7: zero on every seed of the control and of the column under both rules (contact ends the episode under the task reward);
- S8: every control seed at the printed floor, the column's mean and seeds at 50 or more;
- learned (some seed >= 50) and reliable (every seed >= 50) over all eight scenarios, both rules: the control learns S3, S4, S5 and
  S8 and is reliable on S8 only, the matrix column S1, S2 and S8 and is reliable on none;
- the S4 baseline is all 0 under both rules and trained at the matrix recipe on the control's S4 GPU; the S6 comparator runs were
  trained on another host than the control and the baseline arm has no S6 rows; the GPUs per scenario and per seed as printed, the
  matrix column's S5/S7/S8 runs all on the RTX 5060 Ti, and on S5 and S8 the control seeds on that card score above every column seed;
- every control run records minibatch 256, orthogonal initialization and 195,520 gradient steps in its own record.
Removed with the S7 clearance reading (r73g): the "IsaacLab keeps no contact flag on S7" sentence, the S7 raw / 0.15 m rows and sentences,
the figure caption's "The control's S7 is read at the 0.15 m clearance", and the "of the five unflagged scenarios" counts. Exit 1 on any failure.
"""
import csv
import itertools
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blind_floor as BF  # noqa: E402  (r97: the blind-floor rule of an learned cell)


def _rotor():
    """ROTOR (restructure 2026-11-28): True when the matrix inputs are rotor-mode (attitude_ kinds displaced in cells_per_seed.csv)."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "figure_inputs", "cells_per_seed.csv")
    with open(p, newline="") as fh:
        return any(r["kind"].startswith("attitude_") for r in csv.DictReader(fh))


def repo_root():
    d = os.environ.get("UAV_REPO") or os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
V4 = os.path.join(ROOT, "resultsV4")
ARMS4 = os.path.join(V4, "arms")
ARM = os.path.join(ARMS4, "il_ppo_128x64_mb256_ortho")           # the control, S1-S4 and S6
TARM = os.path.join(ARMS4, "task_il_ppo_128x64_mb256_ortho")      # the control, S5/S7/S8 on the task reward
BASE = os.path.join(ARMS4, "il_ppo_128x64_s4base")
COURSE_ARM = os.path.join(ARMS4, "course_f800_ppo")
TASK_ARM = os.path.join(ARMS4, "task_s578_ppo")
STAGE = os.path.join(ROOT, "results", "campaign", "v6_task_s578", "stage")   # git-ignored: the matrix column's S5/S7/S8 run metas
MAIN = os.path.join(ROOT, "opendiscovery_ai", "main.tex")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
SCENS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
SEEDS = ("1", "2", "3", "4", "5")
TASK_SC = ("S5", "S7", "S8")                    # trained on the task reward; the control and the matrix read them from the task arms
COURSE = ("S4", "S6")                           # the matrix reads these from the course arm
GPU_B, GPU_C = "NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5060 Ti"
LABEL = {"S1": "S1 Reach", "S2": "S2 Reach", "S3": "S3 Track", "S4": "S4 completion", "S5": "S5 completion", "S6": "S6 completion",
         "S7": "S7 completion", "S8": "S8 Catch", "S4base": "S4, same GPU"}
WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
TASK = {"S1": "the waypoint", "S2": "the waypoint", "S3": "the figure-8", "S4": "the gate course", "S5": "the obstacle scenario",
        "S6": "the gate course"}
# r73g/r73h: sentences of the earlier text that must not come back (the S7 clearance reading and the "of five unflagged" counts)
STALE = ["No IsaacLab run of the reported release used the CPU-bound minibatch of 256",
         "what this difference does to the column is not measured",
         "Whether its sixteen times larger minibatches, rather than the stack, set the column is not measured.",
         "re-trained on S1, S2, S4, and S8",
         "carries its difference from the column on S4 and S8",
         "It is one configuration on four tasks",
         "Matched-update control & IL & S1, S2, S4, S8",
         "IsaacLab keeps no contact flag on S7",
         "The control's S7 is read at the 0.15\\,m clearance",
         "of the five unflagged scenarios",
         "S7 raw",
         "Read at the raw S7",
         # M1 (the PI 2026-11-14): the control is the matrix row and the former matrix column the script recipe
         "As a control, IsaacLab PPO was re-trained", "the control from the matrix column", "Update-recipe control & IL",
         "IsaacLab PPO passes $1.4$ gates", "This PPO column takes about one sixteenth", "under its own update recipe",
         "under its own recipe", "update-recipe control"]


def norm(t):
    return re.sub(r"\s+", " ", t)


def _rule_path(d, rule):
    return os.path.join(d, "per_seed.csv" if rule == "final" else os.path.join("v5rule", "per_seed.csv"))


def load(d, rule, cell, arm, field="value"):
    got = {}
    for r in csv.DictReader(open(_rule_path(d, rule), newline="")):
        if r["cell"] == cell and r.get("arm") == arm:
            if r["seed"] in got:
                raise SystemExit(f"{d} {rule} {cell} seed {r['seed']} twice")
            got[r["seed"]] = float(r["value"]) if field == "value" else r[field]
    if tuple(sorted(got)) != SEEDS:
        raise SystemExit(f"{d} {rule} {cell} {arm}: seeds {sorted(got)}")
    return [got[s] for s in SEEDS]


def control(rule, sc, field="value"):
    """The control's cell: the task arm on S5/S7/S8, the arm of the rows that stay current elsewhere."""
    if sc in TASK_SC:
        return load(TARM, rule, f"il_{sc}_ppo", "task_il_ppo_128x64_mb256_ortho", field)
    return load(ARM, rule, f"il_{sc}_ppo", "il_ppo_128x64_mb256_ortho", field)


def matrix(rule, sc, field="value"):
    """The matrix column's IsaacLab PPO cell: the task arm on S5/S7/S8, the course arm on S4/S6, the matrix tables on S1-S3."""
    if sc in TASK_SC:
        return load(TASK_ARM, rule, f"il_{sc}_ppo", "task_il_ppo_128x64", field)
    if sc in COURSE:
        return load(COURSE_ARM, rule, f"il_{sc}_ppo", "course_f800_il_ppo_128x64", field)
    return load(V4, rule, f"il_{sc}_ppo", "il_ppo_128x64", field)


def data():
    out = {}
    for rule in ("final", "best"):
        c = {sc: control(rule, sc) for sc in SCENS}
        m = {sc: matrix(rule, sc) for sc in SCENS}
        b = load(BASE, rule, "il_S4_ppo", "il_ppo_128x64_s4base")
        out[rule] = (c, m, b)
    meas = list(csv.DictReader(open(os.path.join(ARM, "measures.csv"), newline="")))       # S1-S4, S6 (old measures format)
    tmeas = list(csv.DictReader(open(os.path.join(TARM, "measures.csv"), newline="")))     # S5, S7, S8 (task measures format)
    bmeas = list(csv.DictReader(open(os.path.join(BASE, "measures.csv"), newline="")))
    cmeas = list(csv.DictReader(open(os.path.join(COURSE_ARM, "measures.csv"), newline="")))
    return out, meas, tmeas, bmeas, cmeas


def matrix_gpus():
    """{(scenario, seed): gpu} of the matrix column's S5/S7/S8 runs, from the stage metas; SystemExit when a meta is missing."""
    out = {}
    for sc in TASK_SC:
        for s in SEEDS:
            p = os.path.join(STAGE, f"il_{sc}_ppo_s{s}", "meta.json")
            if not os.path.isfile(p):
                raise SystemExit(f"FAIL source: {p} is not readable (the matrix column's S5/S7/S8 training GPU)")
            out[(sc, s)] = json.load(open(p)).get("gpu")
    return out


def mean(v):
    return sum(v) / len(v)


# r16 (the PI 2026-12-01, fold-eq1): the shared-recipe repeat, seeds 6-10 (arm il_ppo_128x64_mb256_ortho_rep), final checkpoint
REP = os.path.join(ARMS4, "il_ppo_128x64_mb256_ortho_rep")


def rep_final(sc):
    return rep_rule("final", sc)


def rep_rule(rule, sc):
    """r17j: the repeat's seeds 6-10 at either checkpoint rule (final: per_seed.csv, best: v5rule/per_seed.csv)."""
    got = {int(r["seed"]): float(r["value"]) for r in csv.DictReader(open(_rule_path(REP, rule), newline=""))
           if r["cell"] == f"il_{sc}_ppo" and r.get("arm") == "il_ppo_128x64_mb256_ortho_rep"}
    if sorted(got) != [6, 7, 8, 9, 10]:
        raise SystemExit(f"{REP}: {sc} seeds {sorted(got)}")
    return [got[k] for k in (6, 7, 8, 9, 10)]


def perm_p(a, b):
    pool, n = a + b, len(a)
    obs = abs(mean(a) - mean(b))
    hits = tot = 0
    for idx in itertools.combinations(range(len(pool)), n):
        x = [pool[i] for i in idx]
        y = [pool[i] for i in range(len(pool)) if i not in idx]
        tot += 1
        hits += abs(mean(x) - mean(y)) >= obs - 1e-12
    return hits / tot


# r76: the S6 same-card baseline (PREREG_s6_samecard.md, registered before its runs): five runs of the matrix recipe on the control's
# S6 GPU, scored with the control's evaluator. Final and best course completion per seed, from the registered reading
# analysis/inputs/n7/data/n7_s6_samecard_reading.txt (s578-task 39016f61); payloads analysis/inputs/campaign/v6_n7_s6_samecard/scores (git-ignored).
S6_SAMECARD = {"final": [0.0, 0.0, 0.0, 0.0, 42.0], "best": [0.0, 0.0, 0.0, 0.0, 43.0]}


def classify(c, m):
    d, p = mean(c) - mean(m), perm_p(c, m)
    if p < 0.05 and abs(d) >= 10:
        return ("up" if d > 0 else "down"), d, p
    if mean(c) <= 5 and mean(m) <= 5:
        return "floor", d, p
    if mean(c) >= 90 and mean(m) >= 90:
        return "high", d, p
    return "undecided", d, p


def num(x):
    return "%d" % x if float(x).is_integer() else "%.1f" % x


def pct(x):
    return num(round(x, 1))


def p1(x):
    """One decimal always: the text prints the task-reward S5 values so ("S5 by 59.0", "63.0\\%", "4.0\\%") although the other whole-number
    differences drop the decimal ("S4 by 80"); a formatting choice of the text, the numbers are the data's (reported)."""
    return f"{x:.1f}"


def nw(n):
    """A count as the text says it where it can be zero: 'none', else the word."""
    return "none" if n == 0 else WORDS[n]


def k50(v):
    return sum(x >= 50 for x in v)


def ratio_ok(meas, bmeas):
    """audit r46 N2: the gradient steps of the control runs (the CPU-bound recipe) over those of the matrix recipe on the control's
    card, read from the runs' own measures.csv rows, is about sixteen."""
    c = {int(r["gradient_steps"]) for r in meas}
    m = {int(r["gradient_steps"]) for r in bmeas}
    return len(c) == 1 and len(m) == 1 and abs(c.pop() / m.pop() - 16) < 0.05


def counts(vals, scens=SCENS):
    """(learned, reliable) scenario lists: some seed at 50 or more / every seed at 50 or more; r97 (referee T1): on S5 and S6 a cell also
    needs a five-seed mean at least 10 points above IsaacLab's blind floor (blind_floor.py), and a reliable cell must be learned."""
    ar = {sc: BF.attained_reliable_cell(vals[sc], "il", sc, 50.0) for sc in scens}
    return ([sc for sc in scens if ar[sc][0]], [sc for sc in scens if ar[sc][1]])


def table_rows(D):
    """The body of stab:matchedupdate, built from the values: S1-S8 against the matrix column, the S4 same-GPU baseline after S4."""
    cls_txt = {"up": "detected, higher", "down": "detected, lower", "floor": "both at floor", "high": "both high",
               "undecided": "undecided"}
    rows = []
    order = ("S1", "S2", "S3", "S4", "S4base", "S5", "S6", "S7", "S8")
    for i, sc in enumerate(order):
        for rule in ("final", "best"):
            c, m, b = D[rule]
            cc, mm = (c["S4"], b) if sc == "S4base" else (c[sc], m[sc])
            k, d, p = classify(cc, mm)
            cl = "not read" if (rule == "best" and sc in ("S1", "S2")) else cls_txt[k]
            task = LABEL[sc] if rule == "final" else ""
            rows.append(f"{task} & {rule} & {', '.join(num(x) for x in cc)} & {', '.join(num(x) for x in mm)} & "
                        f"${d:+.1f}$ & {p:.3f} & {cl} \\\\")
        if i < len(order) - 1:
            rows.append("\\addlinespace")
    return rows


def _and(xs):
    xs = list(xs)
    if len(xs) <= 1:
        return "".join(xs)
    if len(xs) == 2:
        return f"{xs[0]} and {xs[1]}"
    return ", ".join(xs[:-1]) + ", and " + xs[-1]


def _on(parts):
    """'on A, on B, and on C' (the 4.2 enumeration)."""
    parts = [f"on {p}" for p in parts]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + (", and " if len(parts) > 2 else " and ") + parts[-1]


def _seeds_on(sc_seeds):
    """'2, 3, and 5 of S5, 4 and 5 of S7, and 1 and 2 of S8' from {scenario: [seeds]} in scenario order."""
    parts = [f"{_and(list(map(str, s)))} of {sc}" for sc, s in sc_seeds.items()]
    return _and(parts)


def fewest_ok(main_tex, n_il):
    """The rubric table's "Attained of 8 (reliable)" row in main.tex: IsaacLab's count (fourth column) is n_il and the lowest of the five."""
    m = re.search(r"Learned of 8 \(reliable\) & ((?:\d+ \(\d+\)[^&]*& ){4}\d+ \(\d+\)[^&]*)\\\\", main_tex)
    if not m:
        return False
    counts_ = [int(re.match(r"\s*(\d+)", c).group(1)) for c in m.group(1).split("&")]
    return len(counts_) == 5 and counts_[3] == n_il and counts_[3] == min(counts_) and counts_.count(min(counts_)) == 1


# r16 (the PI 2026-12-01, reviewer T7): the Eq. 1 per-rotor sentences of the reward paragraph (main M447), read from the resultsV4 arms and the
# payloads their rows name
EQ1_ARMS4 = ARMS4      # fixed at import, as REP: the tests' fake trees redirect ARMS4 for the recipe arms only


def _arm_rows(arm, rule="final"):
    return list(csv.DictReader(open(_rule_path(os.path.join(EQ1_ARMS4, arm), rule), newline="")))


def _cell_seeds(arm, cell):
    v = {r["seed"]: float(r["value"]) for r in _arm_rows(arm) if r["cell"] == cell}
    if sorted(v) != ["1", "2", "3", "4", "5"]:
        raise SystemExit(f"{arm} {cell}: seeds {sorted(v)}")
    return [v[k] for k in ("1", "2", "3", "4", "5")]


def eq1_sentences():
    """-> the two pinned fragments of the Eq. 1 per-rotor reward sentences, or UNSAYABLE markers."""
    eq = {(r["sim"], r["scenario"]): [] for arm in ("cf_motor_ppo_eq1", "il_ppo_rotor_eq1") for r in _arm_rows(arm)}
    pay = {}
    for arm in ("cf_motor_ppo_eq1", "il_ppo_rotor_eq1"):
        for r in _arm_rows(arm):
            eq[(r["sim"], r["scenario"])].append(float(r["value"]))
            pay.setdefault((r["sim"], r["scenario"]), []).append(json.load(open(os.path.join(ROOT, r["source"]), encoding="utf-8")))
    cs = {("cf", "S4"): _cell_seeds("cf_motor_ppo", "cf_S4_ppo_cf_motor"), ("il", "S4"): _cell_seeds("il_ppo_rotor_interface", "il_S4_ppo_r"),
          ("cf", "S6"): _cell_seeds("cf_motor_ppo_ext", "cf_S6_ppo_cf_motor"), ("il", "S6"): _cell_seeds("il_ppo_rotor_interface", "il_S6_ppo_r"),
          ("cf", "S7"): _cell_seeds("cf_motor_ppo_ext", "cf_S7_ppo_cf_motor"), ("il", "S7"): _cell_seeds("il_ppo_rotor_interface", "il_S7_ppo_r")}
    comp = {k: mean(v) for k, v in cs.items()}
    all0 = all(v == 0.0 for vs in eq.values() for v in vs) and all(len(vs) == 5 for vs in eq.values())
    det = all(classify(eq[k], cs[k])[0] == "down" for k in cs if k != ("il", "S7"))
    f1 = (f"None of these runs completed a course. Under the task reward the same PPO configuration scored {pct(comp[('cf', 'S4')])} and "    # r17d: three sentences
          f"{pct(comp[('il', 'S4')])} on S4, {p1(comp[('cf', 'S6')])} and {p1(comp[('il', 'S6')])} on S6, and "
          f"{pct(comp[('cf', 'S7')])} on CrazyFlow S7, each a detected difference; IsaacLab S7 is 0 under both rewards."
          if all0 and det and comp[("il", "S7")] == 0.0 else "UNSAYABLE: an Eq. 1 per-rotor run completed, a comparison is not detected, or IsaacLab S7 moved")
    park4 = sum(d.get("reach_success_rate") == 100.0 for k in (("cf", "S4"), ("il", "S4")) for d in pay[k])
    park6 = sum(d.get("reach_success_rate") == 100.0 for d in pay[("cf", "S6")])
    rest = [d for k in (("il", "S6"), ("cf", "S7"), ("il", "S7")) for d in pay[k]]
    def first(d):      # share of episodes passing a first gate or checkpoint; CrazyFlow S7 records progress_ge1_rate
        return d["any_goal_rate"] if "any_goal_rate" in d else d["progress_ge1_rate"]
    mx = max(first(d) for d in rest)
    f2 = (f"{ {10: 'All', 9: 'Nine', 8: 'Eight', 7: 'Seven', 6: 'Six'}.get(park4, str(park4))} of the ten PPO S4 runs and the five CrazyFlow PPO S6 runs stay at the first gate, the policy the scripted check found to "
          "earn most. The IsaacLab PPO S6 runs and the PPO S7 runs of both stacks do not hold at the first goal, and pass a first gate or checkpoint in at "
          f"most {pct(mx)}\\% of episodes."
          if park6 == 5 and all(d.get("reach_success_rate") == 0.0 for k in (("il", "S6"), ("cf", "S7"), ("il", "S7")) for d in pay[k]) else "UNSAYABLE: the parking counts changed")   # r16: S7 of both stacks too
    return f1, f2, eq1_td3_sentence()


WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def eq1_td3_sentence():
    """r17d (the PI 2026-12-02): the TD3 sentences of the Eq. 1 reward paragraph, from arms cf_motor_td3_eq1 and il_td3_rotor_eq1 and their comparators."""
    eq, pay = {}, {}
    for arm in ("cf_motor_td3_eq1", "il_td3_rotor_eq1"):
        for r in _arm_rows(arm):
            eq.setdefault((r["sim"], r["scenario"]), []).append(float(r["value"]))
            pay.setdefault((r["sim"], r["scenario"]), []).append(json.load(open(os.path.join(ROOT, r["source"]), encoding="utf-8")))
    if sorted(eq) != [("cf", "S4"), ("il", "S4"), ("il", "S6")] or any(len(v) != 5 or any(x != 0.0 for x in v) for v in eq.values()):
        return "UNSAYABLE: a TD3 Eq. 1 cell is missing or a run completed"
    cs = {("cf", "S4"): _cell_seeds("cf_motor_td3", "cf_S4_td3_cf_motor"), ("il", "S4"): _cell_seeds("il_td3_rotor_interface", "il_S4_td3_r"),
          ("il", "S6"): _cell_seeds("il_td3_rotor_interface", "il_S6_td3_r")}
    det = [k for k in cs if classify(eq[k], cs[k])[0] == "down"]
    early = [d["mean_ep_len"] for d in pay[("cf", "S4")] if d["mean_ep_len"] <= 20]
    near = [d["mean_min_dist"] for d in pay[("cf", "S4")] if d["mean_ep_len"] > 20] + [d["mean_min_dist"] for d in pay[("il", "S4")]]
    if det != [("il", "S4")] or any(d.get("reach_success_rate") != 0.0 for k in (("cf", "S4"), ("il", "S4")) for d in pay[k]):
        return "UNSAYABLE: the TD3 detections or the S4 reach changed"
    z = sum(x == 0.0 for x in cs[("cf", "S4")])
    return (f"The TD3 policies do not stay at the first gate: {WORDS[len(early)]} of the five CrazyFlow S4 runs end their episodes after "
            f"{min(early):.0f} to {max(early):.0f} steps on average, and on the other S4 runs the closest approach to the first gate averages "
            f"{min(near):.1f} to {max(near):.1f}\\,m. Against TD3 under the task reward, {p1(mean(cs[('cf', 'S4')]))} on CrazyFlow S4, {p1(mean(cs[('il', 'S4')]))} on IsaacLab S4, "
            f"and {p1(mean(cs[('il', 'S6')]))} on IsaacLab S6, only the IsaacLab S4 difference is detected; {WORDS[z]} of the five CrazyFlow S4 seeds are 0 "
            "under the task reward as well.")


def check(main_tex, supp_tex):
    bad = []
    D, meas, tmeas, bmeas, cmeas = data()
    cf, mf, bf = D["final"]
    # ROTOR (2026-11-28): the matrix's IsaacLab row (IL-R) for the RQ1 sentence and the guide item
    import emit_v6_tables as _E
    _C = _E.cells(_E.load())
    ilr = {sc: [float(v) for v in _C[("il", sc, "ppo")]["final"]["per_seed"].values()] for sc in SCENS}
    ilr_att = sum(BF.attained_reliable_cell(ilr[sc], "il", sc, 50.0)[0] for sc in SCENS)
    cb, mb, bb = D["best"]
    fin = {sc: classify(cf[sc], mf[sc]) for sc in SCENS}
    bst = {sc: classify(cb[sc], mb[sc]) for sc in SCENS}
    s6b, s6bb = classify(cf["S6"], S6_SAMECARD["final"]), classify(cb["S6"], S6_SAMECARD["best"])   # r76: S6 same-card baseline
    # r17j: the repeat (seeds 6-10) against the same-GPU runs, and against seeds 1-5 (its registered A2 reading)
    r6, r6b = classify(rep_final("S6"), S6_SAMECARD["final"]), classify(rep_rule("best", "S6"), S6_SAMECARD["best"])
    a2_4, a2_6 = classify(rep_final("S4"), cf["S4"]), classify(rep_final("S6"), cf["S6"])

    # --- the screen
    det = [sc for sc in SCENS if fin[sc][0] in ("up", "down")]
    if det != ["S4", "S5", "S6", "S8"] or any(fin[sc][0] != "up" for sc in det):
        bad.append(f"the screen detects {det} at the final checkpoint ({ {s: fin[s][0] for s in SCENS} }); "
                   "the text says S4, S5, S6 and S8, all higher")
    for sc in ("S4", "S5", "S6", "S8"):
        if bst[sc][0] != "up":
            bad.append(f"best {sc} is {bst[sc][0]}, final {fin[sc][0]}; the text says the S4, S5, S6, and S8 readings are unchanged")
    if fin["S7"][0] != "floor" or bst["S7"][0] != "floor":
        bad.append(f"S7 is {fin['S7'][0]} (final) / {bst['S7'][0]} (best); the text says neither the control nor the column completes a course")

    # --- S1/S2
    if any(x != 0 for sc in ("S1", "S2") for x in cf[sc]):
        bad.append(f"a control S1/S2 seed is not 0 at the final checkpoint: {cf['S1']} {cf['S2']}")
    if any(x not in (0.0, 100.0) for sc in ("S1", "S2") for x in mf[sc]):
        bad.append(f"a matrix S1/S2 seed is neither 0 nor 100: {mf['S1']} {mf['S2']}")
    n100 = [sum(x == 100.0 for x in mf[sc]) for sc in ("S1", "S2")]
    if any(fin[sc][0] != "undecided" for sc in ("S1", "S2")):
        bad.append("S1/S2 are not undecided at the final checkpoint")
    fl12 = [r for r in meas if r["rule"] == "final" and r["scenario"] in ("S1", "S2")]
    if len(fl12) != 10 or any(r["fly_class"] != "crashes_early" for r in fl12):
        bad.append("an S1/S2 control run is not in the crashes-early class at the final checkpoint")
    fl = [float(r["mean_ep_len"]) for r in fl12] or [0.0]

    # --- S3
    s3c = cf["S3"]
    if any(x not in (0.0, 100.0) for x in s3c) or any(x != 0 for x in mf["S3"]) or fin["S3"][0] != "undecided":
        bad.append(f"S3 control {s3c} / matrix {mf['S3']} / {fin['S3'][0]}: the text says whole-or-none seeds against zeros, "
                   "not separated")
    n3_all, n3_none = sum(x == 100.0 for x in s3c), sum(x == 0.0 for x in s3c)

    # --- S6
    m6 = {r["seed"]: r for r in meas if r["scenario"] == "S6" and r["rule"] == "final"}
    c6 = {r["seed"]: r for r in cmeas if r["cell"] == "il_S6_ppo" and r["ckpt_rule"] == "final_model"}
    g6c = g6m = float("nan")
    ntarg = 0
    if sorted(m6) != list(SEEDS) or sorted(c6) != list(SEEDS):
        bad.append(f"S6 measures rows: control {sorted(m6)}, course arm {sorted(c6)}")
    else:
        g6c = mean([float(m6[s]["progress_mean"]) for s in SEEDS])
        g6m = mean([float(c6[s]["progress_mean"]) for s in SEEDS])
        nt = {int(m6[s]["progress_n_targets"]) for s in SEEDS} | {int(c6[s]["n_targets"]) for s in SEEDS}
        ntarg = nt.pop() if len(nt) == 1 else 0
        if any(abs(float(m6[s]["progress_mean"]) - float(m6[s]["mean_goals_reached"])) > 1e-9 for s in SEEDS):
            bad.append("S6 control progress_mean differs from mean_goals_reached")
        for s in SEEDS:
            h, col = float(m6[s]["headline"]), float(m6[s]["collision_rate_explicit"])
            if h != cf["S6"][int(s) - 1] or h + col > 100 + 1e-9:
                bad.append(f"S6 control seed {s}: completion {h:g} + contact {col:g} exceeds 100 or differs from per_seed.csv; "
                           "the text says the completed courses are contact-free")
    s6 = sorted(cf["S6"])
    lo, hi = s6[1], s6[-1]
    n6mid = sum(lo <= x <= hi for x in cf["S6"])
    if abs(mean(cf["S6"]) / 100 - 1 / 3) > 0.02:
        bad.append(f"S6 control completion {mean(cf['S6']):.1f} is not a third of the courses")
    if k50(cf["S6"]) != 0 or 50 - max(cf["S6"]) > 5 or n6mid != 4:
        bad.append(f"S6 control seeds {cf['S6']}: the text says all below 50, four between {lo:g} and {hi:g}, the highest a few "
                   "points short")

    # --- S7 (task reward: contact ends the episode, so a completed course is contact-free by construction)
    if any(x != 0 for x in cf["S7"] + cb["S7"] + mf["S7"] + mb["S7"]):
        bad.append(f"S7 control {cf['S7']} / {cb['S7']}, matrix {mf['S7']} / {mb['S7']} is not zero; the text says neither completes a course")

    # --- S5 and S8 (task reward)
    k5c, k5m, k8m = k50(cf["S5"]), k50(mf["S5"]), k50(mf["S8"])
    if not all(x >= 93 for x in cf["S8"]):
        bad.append(f"S8 control seeds {cf['S8']}: the text says every seed at 93 or more")
    s8floor = min(cf["S8"])

    # --- learned / reliable over the eight scenarios, both rules
    att = {}
    for rule, (vc, vm) in (("final", (cf, mf)), ("best", (cb, mb))):
        att[rule] = (counts(vc), counts(vm))
        (ac_, rc_), (am_, rm_) = att[rule]
        if (ac_, rc_) != (["S3", "S4", "S5", "S8"], ["S8"]) or (am_, rm_) != (["S1", "S2", "S8"], []):
            bad.append(f"attained/reliable at {rule}: control {ac_} / {rc_}; matrix {am_} / {rm_}; the text says S3, S4, S5, and S8 "
                       "(reliable on S8 only) against S1, S2, and S8 (reliable on none)")
    (ac, rc), (am, rm) = att["final"]
    shared = sorted(set(ac) & set(am))
    only_c = [s for s in ("S4", "S3", "S5") if s in set(ac) - set(am)]      # the order the text names them (gate course, figure-8, obstacle)

    # --- hosts, GPUs, recipe
    if any(x != 0 for x in bf) or any(x != 0 for x in bb):
        bad.append(f"the S4 baseline is {bf} (final) / {bb} (best); the text says it completed no S4 course")
    for r in meas + [dict(gradient_steps=r["gradient_steps"], batch_size=r["batch_size"], ortho_init=r["ortho_init"], run=r["cell"] + "_s" + r["seed"])
                     for r in tmeas]:
        if (r["batch_size"], r["ortho_init"], r["gradient_steps"]) != ("256", "True", "195520"):
            bad.append(f"control run {r['run']} records batch {r['batch_size']} ortho {r['ortho_init']} steps {r['gradient_steps']}")
            break
    s4gpu = {r["gpu"] for r in meas if r["scenario"] == "S4"}
    for r in bmeas:
        if (r["batch_size"], r["ortho_init"], r["gradient_steps"]) != ("4096", "False", "12220") or {r["gpu"]} != s4gpu:
            bad.append(f"baseline run {r['run']} is not the matrix recipe on the control's S4 GPU")
            break
    if {r["scenario"] for r in bmeas} != {"S4"}:
        bad.append("the same-GPU baseline arm holds scenarios other than S4; the text says S6 has none")
    gpus = {sc: {r["gpu"] for r in meas if r["scenario"] == sc} for sc in ("S1", "S2", "S3", "S4", "S6")}
    lane_b, lane_c = ("S1", "S3", "S4"), ("S2", "S6")
    if not (all(gpus[s] == {GPU_B} for s in lane_b) and all(gpus[s] == {GPU_C} for s in lane_c)):
        bad.append(f"GPUs {gpus} are not S1/S3/S4 on the 5070 Ti and S2/S6 on the 5060 Ti")
    tg = {}
    for r in tmeas:
        if r["ckpt_rule"] == "final_model":
            tg[(r["cell"].split("_")[1], r["seed"])] = r["gpu"]
    if sorted(tg) != sorted((sc, s) for sc in TASK_SC for s in SEEDS):
        bad.append(f"task control measures rows {sorted(tg)}")
    b_seeds = {sc: [int(s) for s in SEEDS if tg.get((sc, s)) == GPU_B] for sc in TASK_SC}
    c_seeds = {sc: [int(s) for s in SEEDS if tg.get((sc, s)) == GPU_C] for sc in TASK_SC}
    if any(not b_seeds[sc] or not c_seeds[sc] for sc in TASK_SC):
        bad.append(f"the S5/S7/S8 control runs do not use both GPUs: {b_seeds} / {c_seeds}")
    mg = matrix_gpus()
    if set(mg.values()) != {GPU_C}:
        bad.append(f"the matrix column's S5/S7/S8 runs are not all on the RTX 5060 Ti: {sorted(set(mg.values()), key=str)}")
    for sc in ("S5", "S8"):         # "on S5 and S8 the control's seeds on that GPU also score above every seed of the column"
        mx = max(mf[sc])
        if any(cf[sc][s - 1] <= mx for s in c_seeds[sc]):
            bad.append(f"{sc}: a control seed on the 5060 Ti does not score above every seed of the matrix column ({cf[sc]} vs {mf[sc]})")
    ctrl_root = {r for rule in ("final", "best") for sc in ("S1", "S2", "S3", "S4", "S6")
                 for r in control(rule, sc, "uav_root")}
    comp_root = {r for rule in ("final", "best") for r in matrix(rule, "S6", "uav_root")}
    if len(ctrl_root) != 1 or len(comp_root) != 1 or ctrl_root == comp_root:
        bad.append(f"S6 comparator host {comp_root} is not another host than the control's {ctrl_root}")
    g4 = {r["seed"]: (float(r["s4_mean_goals"]), float(r["headline"])) for r in meas if r["rule"] == "final" and r["scenario"] == "S4"}
    if g4 != {"1": (0.0, 0.0), "2": (4.0, 100.0), "3": (4.0, 100.0), "4": (4.0, 100.0), "5": (4.0, 100.0)}:
        bad.append(f"S4 control gates/completion per seed {g4}; the supplement says seeds 2 to 5 pass all four gates, seed 1 none")
    for rule in ("final", "best"):   # the control's task arm carries the task reward
        for r in csv.DictReader(open(_rule_path(TARM, rule), newline="")):
            if (r.get("reward_mode"), r.get("train_reward_mode")) != ("task", "task"):
                bad.append(f"{TARM} {rule} {r['scenario']} seed {r['seed']}: reward {r.get('reward_mode')}/{r.get('train_reward_mode')}, "
                           "the text says the task reward")
    kb, db, pb = classify(cf["S4"], bf)

    # --- fragments, every number from the values above
    # M1 (the PI 2026-11-14): the matrix's IsaacLab PPO row IS the control (the shared recipe of the CPU-bound stacks); the former matrix
    # column is IsaacLab's script recipe (minibatch 4096, no orthogonal init.), the update-recipe lever of RQ2. control() reads the
    # shared recipe, matrix() the script recipe; the text says "the shared recipe" and "the script recipe".
    M, S = norm(main_tex), norm(supp_tex)
    W = WORDS
    steps = {"shared": {(r["batch_size"], r["ortho_init"], r["gradient_steps"]) for r in meas},
             "script": {(r["batch_size"], r["ortho_init"], r["gradient_steps"]) for r in bmeas}}
    sh_rec = steps["shared"].pop() if len(steps["shared"]) == 1 else ("?", "?", "0")
    sc_rec = steps["script"].pop() if len(steps["script"]) == 1 else ("?", "?", "0")
    rollouts = {k: int(g) // (10 * (8192 // int(b))) if b.isdigit() and g.isdigit() else 0 for k, (b, _o, g) in (("shared", sh_rec), ("script", sc_rec))}
    tpg = {k: 611 * 8192 / int(g) if g.isdigit() and int(g) else 0 for k, (_b, _o, g) in (("shared", sh_rec), ("script", sc_rec))}
    big = lambda g: f"{int(g):,}".replace(",", "{,}") if str(g).isdigit() else "?"            # noqa: E731  ("?": the runs disagree)
    # RQ1 contact on S6 (explicit contact, final) and S7 (any contact, task arm, final) of the shared recipe
    c6 = mean([float(m6[s]["collision_rate_explicit"]) for s in SEEDS]) if sorted(m6) == list(SEEDS) else float("nan")
    c7 = [float(r["contact_any_rate"]) for r in tmeas if r["cell"] == "il_S7_ppo" and r["ckpt_rule"] == "final_model"]
    c7_done = any(cf["S7"])
    if _rotor():
        # ROTOR (maintainer 2026-11-30, r06): the supplement's S7 contact range is the IL-R matrix row's, from its E3 re-score at IsaacLab's own
        # 0.15 m rule (il_interface/data/ilr_rollouts/e3), the same payloads as the contact table, never the shared-recipe control's measures
        e3d = os.path.join(ROOT, "analysis", "inputs", "il_interface", "data", "ilr_rollouts", "e3")
        P7 = [json.load(open(os.path.join(e3d, f"il_S7_ppo_s{s}_r.json"), encoding="utf-8")) for s in SEEDS]
        c7 = [100.0 * sum(x < 0.15 for x in e["min_clearance_per_episode"]) / len(e["min_clearance_per_episode"]) for e in P7]
        c7_done = any(float(e["completion_rate"]) for e in P7)
    det_txt = (_on([f"{sc}, higher by {p1(fin[sc][1]) if sc == 'S5' else pct(fin[sc][1])} points" for sc in det]) +
               f", at exact permutation $p$ values of {_and([f'{fin[sc][2]:.3f}' for sc in det])}.")
    main_det = (f"the detection rule separates the shared recipe from the script recipe on {W[len(det)]} scenarios, each time with the "
                "shared recipe higher.")
    # 2026-11-23: the gaps and their p values are a second sentence of the paragraph
    main_gaps = (f"The gaps are {_and([(p1(fin[sc][1]) if sc == 'S5' else pct(fin[sc][1])) + (' points' if i == 0 else '') + f' on {sc}' for i, sc in enumerate(det)])}, "
                 f"at exact permutation $p$ values of {_and([f'{fin[sc][2]:.3f}' for sc in det])}.")
    mu_main_task = _and([TASK[s] for s in only_c])
    up3 = [fin[s][1] for s in ("S4", "S5", "S8")]
    frags = [
        # 3.5 Budget unit and library
        # 2026-11-23 (r100 text): the sentence split in two and "rather than 256" went with the third sentence of the paragraph
        # r12 (review r11): the recipe names moved to Section 3.6 and the step counts joined the definition
        (M, "main", f"IsaacLab's training script defaults to minibatches of ${big(sc_rec[0])}$ without orthogonal initialization, the "
                    f"\\emph{{script recipe}}, which takes {big(sc_rec[2])} gradient steps in 5\\,M transitions against {big(sh_rec[2])}."
                    if sc_rec[1] == "False" and sh_rec[1] == "True" and sh_rec[0] == "256" else "UNSAYABLE: the script recipe is not without orthogonal init."),
        (M, "main", ""),     # r12: joined the sentence above
        (M, "main", "Update recipe & IsaacLab wrench; shared vs script & S1--S8 PPO" if len(SCENS) == 8 else "UNSAYABLE: not eight scenarios"),   # r12: the variation table row
        # 4.1: the matrix row's contact on S6 and S7 (the shared recipe)
        # r90 (the PI 2026-11-14): contact leaves the main text; the S6 contact share is the supplement's course-progress table (generated),
        # and the S7 contact range moved to the supplement's contact section
        # 2026-11-28: "and IsaacLab PPO passes 3.6 gates." left the main text with the maintainer's rotor-level S6 wording (STALE)
        # the data guard of the former "touches an obstacle in 64%" clause: the IsaacLab cell of the supplement's course-progress table
        # (contact row of S6 PPO, generated) is the mean of the same five rates
        # ROTOR (2026-11-28): the course-progress table's IsaacLab cell is IL-R's (the matrix row since the restructure), not the
        # shared-recipe control's, so this guard reads the table only before the restructure; emit_v6_tables --check pins the IL-R cell
        ] + ([] if _rotor() else [(S, "supp", f"\\makecell[r]{{{c6:.1f}$\\pm$" if c6 == c6 else "UNSAYABLE: the S6 contact rows changed")]) + [
        (S, "supp", f"IsaacLab S7 PPO completes no maze on any seed while touching an obstacle in {min(c7):.0f} to {max(c7):.0f}\\% of "
                    "episodes at the final checkpoint, measured at 0.15\\,m" if len(c7) == 5 and not c7_done else "UNSAYABLE: the S7 contact rows changed"),
        # 4.2 Data budget and optimization schedule
        # r16 (reviewer T7): the Eq. 1 per-rotor reward sentences (main, reward paragraph)
        (M, "main", eq1_sentences()[0]),
        (M, "main", eq1_sentences()[1]),
        (M, "main", eq1_sentences()[2]),                   # r17d: the TD3 sentences
        # r16 (the PI 2026-12-01): the S6 reservation is replaced by the seeds 6-10 repeat (il_ppo_128x64_mb256_ortho_rep): S6 is listed with the others
        (M, "main", (f"The detection rule separates the shared recipe from the script recipe on {_and(det)}, each time with the "
                     f"shared recipe higher, by {_and([(p1(fin[s][1]) if s == 'S5' else pct(fin[s][1])) for s in det])} points.")
                    if "S6" in det and all(fin[s][1] > 0 for s in det) else "UNSAYABLE: the detected scenarios are not all higher, or S6 is not among them"),
        (M, "main", (f"Five further shared-recipe seeds, 6 to 10, completed every S4 course and {p1(mean(rep_final('S6')))}\\% of S6 courses; "
                     f"the differences from seeds 1 to 5, {p1(mean(rep_final('S4')) - mean(control('final', 'S4')))} and "
                     f"{p1(mean(rep_final('S6')) - mean(control('final', 'S6')))} points, are not detected.")
                    if all(x == 100.0 for x in rep_final("S4")) and all(classify(rep_final(sc), control("final", sc))[0] not in ("up", "down") for sc in ("S4", "S6"))
                    else "UNSAYABLE: the repeat's S4 seeds are not all 100, or it differs detectably from seeds 1-5"),
        # r17j (the PI 2026-12-02, blind reviews A3/B2): the main text read "On S6 they are 38.0 points above five script-recipe runs trained on
        # the same GPU, a detected difference", seeds 6-10 against the same-GPU arm, while S15.1 reads seeds 1-5 against it (25.2, p 0.056) and
        # does not attribute S6 to the recipe. The main text now states the supplement's comparison and conclusion
        # r17j option Y (the PI 2026-12-02 "Y"): both same-GPU comparisons, seeds 1-5 (not detected) and seeds 6-10 (detected)
        (M, "main", (f"On S6 the {pct(mean(control('final', 'S6')) - mean(matrix('final', 'S6')))}-point gap is against script-recipe runs trained on another "
                     f"GPU. Against five script-recipe runs trained on the same GPU, seeds 1 to 5 are "
                     f"{p1(mean(control('final', 'S6')) - mean(S6_SAMECARD['final']))} points higher, which the rule does not detect, and seeds 6 to 10 "
                     f"are {p1(mean(rep_final('S6')) - mean(S6_SAMECARD['final']))} points higher, which it does")
                    if (classify(control("final", "S6"), S6_SAMECARD["final"])[0] not in ("up", "down")
                        and classify(rep_final("S6"), S6_SAMECARD["final"])[0] == "up")
                    else "UNSAYABLE: the two same-GPU S6 comparisons no longer split (seeds 1-5 not detected, seeds 6-10 detected)"),
        (M, "main", "Five script-recipe runs on the GPU of the S4 shared-recipe runs completed no S4 course."
                    if all(x == 0.0 for x in load(BASE, "final", "il_S4_ppo", "il_ppo_128x64_s4base"))
                    else "UNSAYABLE: an S4 same-GPU script-recipe run completed a course"),
        (M, "main", f"while {W[n100[0]]} and {W[n100[1]]} of the five script-recipe seeds "
                    "reached the waypoint in every episode, a split the rule cannot separate at five seeds."),
        # 4.1: the matrix row's seeds (the RQ1 sentence on IsaacLab); S3, S4, S7 and S8 counts come from the values above
        # 2026-11-28 (maintainer wording): the RQ1 sentence on IsaacLab is the matrix's IL-R row (emit_v6_tables); the shared-recipe control's
        # seeds stay guarded above
        (M, "main", "Commanded per rotor, every IsaacLab PPO seed fails S1 and S7 and none tracks the figure-8 at 5\\,M transitions, while every "
                    f"seed completes every S4 course and catches the S8 target in {pct(min(ilr['S8']))} to {pct(max(ilr['S8']))}\\% of episodes."
                    if (all(x < 50 for x in ilr["S1"] + ilr["S7"] + ilr["S3"]) and all(x == 100.0 for x in ilr["S4"]))
                    else "UNSAYABLE: the IL-R row's S1, S3, S4 or S7 seeds changed"),
        # r90 (the PI 2026-11-14): the subsection leads with the matrix row, and the script recipe's counts follow its comparison
        (M, "main", f"Under the shared recipe IsaacLab PPO learns {_and(ac)} there and is reliable on {_and(rc) if rc else 'none'}."),
        (M, "main", f"The script recipe learns {_and(am)} and is reliable on {_and(rm) if rm else 'none'}."),
        (M, "main", "the update recipe, the collection shape, and each library with its defaults changed which tasks were learned"
                    if shared == ["S8"] and set(am) - set(ac) == {"S1", "S2"} else "UNSAYABLE: the tasks did not change as the text says"),
        (M, "main", "the update recipe and each learning library with its defaults changed which tasks were learned"
                    if shared == ["S8"] and set(am) - set(ac) == {"S1", "S2"} else "UNSAYABLE: the tasks did not change as the text says"),
        # r17i (M11, the PI 2026-12-02): the library paragraph is one sentence of the levers paragraph; it read "The step count alone therefore
        # does not decide the row, and a library with its defaults, not its code alone, is what moved these cells."
        (M, "main", "Each library, run with its own defaults and the same gradient steps as SB3, changed which tasks were learned"),
        # 4.3, Table 6 and the Conclusion
        # 4.3 (2026-11-23 text): "the fewest of any stack" is read off the rubric table's own "Attained of 8" row (IsaacLab's count against
        # the four others'), so the table and the sentence cannot disagree
        # 2026-11-29 (maintainer): "IsaacLab PPO, the least expensive configuration, learns four scenarios commanded per rotor, the fewest of any stack."; the script
        # recipe's count left this sentence (it stays in the recipe subsection above)
        (M, "main", f"IsaacLab PPO learns {W[ilr_att]} scenarios commanded per rotor, three to four across thresholds, the fewest of any stack"
                    if fewest_ok(M, ilr_att) else "UNSAYABLE: IsaacLab's learned count is not the fewest in the rubric table's row"),
        # 2026-11-28 (maintainer wording, guide item; the count is the IL-R row's under the blind-floor rule)
        (M, "main", f"learns {W[ilr_att]} scenarios commanded per rotor, and at the body-wrench level its result moves with the update recipe and library."),
        # 2026-11-23: the Conclusion's "attained four tasks ... the waypoint tasks in place of" sentence, the Discussion's "hurt the waypoint
        # tasks" and "scored 59.0 to 80 points above" sentences, and the 4.2 S3 and S6 seed sentences are no longer in main.tex; their data
        # guards (screen, S3, S6 blocks above) stay. The Conclusion's remaining claim:
        (M, "main", "On IsaacLab at its body-wrench command, the update recipe and each learning library with its defaults changed which tasks were learned."
                    if shared == ["S8"] and set(am) - set(ac) == {"S1", "S2"} else "UNSAYABLE: the tasks did not change as the text says"),
        # Limitations. r90 (the PI 2026-11-14): the recipe caveats left the main text's Limitations and the S6 GPU sentence left RQ2. The
        # supplement states them: the GPU sentences are pinned below (ssec:matchedupdate), and the other two here
        (S, "supp", "The two recipes differ in minibatch size and initialization together, and with the minibatch size in the number of "
                    "gradient steps, so the comparison does not show which of these carries the difference."),
        # r09: the supplement's Further limitations section was cut (the PI 2026-11-30); its S6 threshold sentence went with it
        # supplement, Section ssec:matchedupdate
        (S, "supp", f"IsaacLab PPO in the matrix uses the update recipe of the CPU-bound stacks, minibatches of {sh_rec[0]} and orthogonal "
                    f"initialization, and takes {big(sh_rec[2])} gradient steps, as the CPU-bound stacks do. IsaacLab's training script "
                    f"defaults to minibatches of {big(sc_rec[0])} without orthogonal initialization and takes {big(sc_rec[2])} gradient steps."
                    if sh_rec[1] == "True" and sc_rec[1] == "False" else "UNSAYABLE: the recipes' initialization changed"),
        (S, "supp", "This script recipe was trained on all eight scenarios with every other setting of the matrix kept, the $128\\times64$ "
                    "shape, ten epochs, the 5\\,M-transition budget, each scenario's matrix reward and evaluation, and five seeds, so S4 to S8 "
                    "were trained on the task reward."),
        (S, "supp", f"At the final checkpoint the screen separates the shared recipe from the script recipe {det_txt}"),
        (S, "supp", f"On S1 and S2, {k50(cf['S1'])} of 5 shared-recipe seeds reached the waypoint on at least half of the evaluation "
                    f"episodes, against {k50(mf['S1'])} and {k50(mf['S2'])} under the script recipe, a split the screen cannot "
                    "separate at five seeds." if k50(cf["S1"]) == k50(cf["S2"]) else "UNSAYABLE: S1 and S2 shared-recipe counts differ"),
        (S, "supp", f"On S3, {n3_all} of 5 shared-recipe seeds tracked the figure-8 on every episode and {n3_none} on none, against "
                    f"{k50(mf['S3'])} of 5 under the script recipe, which the screen does not separate."),
        (S, "supp", f"On S5 the shared recipe completed {p1(mean(cf['S5']))}\\% of episodes, with {k5c} of 5 seeds at 50 or more, against "
                    f"{p1(mean(mf['S5']))}\\% and {k5m} of 5 under the script recipe."),
        (S, "supp", f"On S6 the shared recipe completed {pct(mean(cf['S6']))}\\% of the courses, with {k50(cf['S6'])} of 5 seeds at 50 or "
                    f"more, and passed {g6c:.1f} of the four gates per episode, against {g6m:.1f} under the script recipe."),
        (S, "supp", f"On S8 the shared recipe caught the target in {pct(mean(cf['S8']))}\\% of episodes, every seed at {num(s8floor)} or more, "
                    f"against {pct(mean(mf['S8']))}\\% and {k8m} of 5 seeds at 50 or more under the script recipe."),
        (S, "supp", "On S7, where contact ends the episode under the task reward, neither recipe completed a course."),
        (S, "supp", f"At the best checkpoint the {_and(det)} readings are unchanged. The five-seed means of S1 to S8 at the best "
                    "checkpoint are " + " / ".join(pct(mean(cb[sc])) for sc in SCENS) + " for the shared recipe and "
                    + " / ".join(pct(mean(mb[sc])) for sc in SCENS) + " for the script recipe."),
        (S, "supp", f"Counted over the eight scenarios as in the main article's rubric, the shared recipe learns {W[len(ac)]} scenarios and "
                    f"is reliable on {W[len(rc)]}, against {W[len(am)]} and {nw(len(rm))} for the script recipe, under both checkpoint rules."),
        (S, "supp", f"On S4, five runs of the script recipe trained on the shared-recipe GPU completed {pct(mean(bf))}\\% of courses, "
                    f"with {k50(bf)} of 5 seeds at 50 or more. The shared recipe is higher than them by {pct(db)} points, and the screen "
                    f"separates the two, with an exact permutation $p$ of {pb:.3f}." if kb == "up" else
                    "UNSAYABLE: the screen does not separate the shared recipe from the S4 baseline upward"),
        (S, "supp", "The S6 runs of the script recipe were trained on another host and GPU. Five runs of the script recipe were therefore "
                    "trained on the shared-recipe S6 GPU, an arm added after the shared-recipe S6 result was known, and scored with the "
                    f"shared-recipe evaluator. They completed {', '.join(num(x) for x in S6_SAMECARD['final'][:-1])}, and "
                    f"{num(S6_SAMECARD['final'][-1])}\\% of the courses, and the screen does not separate seeds 1 to 5 of the shared recipe from them, "
                    f"higher by {pct(s6b[1])} points at an exact permutation $p$ of {s6b[2]:.3f}." if s6b[0] == "undecided"
                    else "UNSAYABLE: the S6 same-GPU baseline is not undecided"),
        # r17j option Y (the PI 2026-12-02): the repeat's seeds 6-10 against the same-GPU runs, and against seeds 1-5 (A2)
        (S, "supp", (f"Five further shared-recipe seeds, 6 to 10, trained later on the same S6 GPU, completed "
                     f"{', '.join(num(x) for x in rep_final('S6')[:-1])}, and {num(rep_final('S6')[-1])}\\% of the courses and are higher than "
                     f"the same-GPU runs by {p1(r6[1])} points at $p$ of {r6[2]:.3f}, which the screen separates.")
                    if r6[0] == "up" else "UNSAYABLE: the repeat's S6 is not separated above the same-GPU runs"),
        (S, "supp", (f"The same repeat completed every S4 course on seeds 6 to 10, and against seeds 1 to 5 it differs by {p1(a2_4[1])} points on S4 "
                     f"and {p1(a2_6[1])} on S6, at $p$ of {a2_4[2]:.3f} and {a2_6[2]:.3f}, neither separated.")
                    if all(x == 100.0 for x in rep_final("S4")) and a2_4[0] not in ("up", "down") and a2_6[0] not in ("up", "down")
                    else "UNSAYABLE: the repeat's S4 is not all 100 or it is separated from seeds 1-5"),
        (S, "supp", f"S6, same GPU, seeds 6--10 & final & {', '.join(num(x) for x in rep_final('S6'))} & {', '.join(num(x) for x in S6_SAMECARD['final'])} & "
                    f"${r6[1]:+.1f}$ & {r6[2]:.3f} & detected, higher \\\\" if r6[0] == "up" else "UNSAYABLE: repeat S6 final row"),
        (S, "supp", f" & best & {', '.join(num(x) for x in rep_rule('best', 'S6'))} & {', '.join(num(x) for x in S6_SAMECARD['best'])} & "
                    f"${r6b[1]:+.1f}$ & {r6b[2]:.3f} & detected, higher \\\\" if r6b[0] == "up" else "UNSAYABLE: repeat S6 best row"),
        (S, "supp", f"S6, same GPU & final & {', '.join(num(x) for x in cf['S6'])} & {', '.join(num(x) for x in S6_SAMECARD['final'])} & "
                    f"${s6b[1]:+.1f}$ & {s6b[2]:.3f} & undecided \\\\"),
        (S, "supp", f" & best & {', '.join(num(x) for x in cb['S6'])} & {', '.join(num(x) for x in S6_SAMECARD['best'])} & "
                    f"${s6bb[1]:+.1f}$ & {s6bb[2]:.3f} & {s6bb[0]} \\\\"),
        (S, "supp", "The S5, S7, and S8 runs of the script recipe were trained on the RTX 5060 Ti of the i7-14700K host and the "
                    "shared-recipe runs on both of its GPUs; on S5 and S8 the shared-recipe seeds on the RTX 5060 Ti also score above every "
                    "script-recipe seed."),
        (S, "supp", f"every S1 and S2 shared-recipe seed crashes early, with evaluation episodes of {round(min(fl))} to {round(max(fl))} "
                    "steps on average, and S4 shared-recipe seeds 2 to 5 pass all four gates on every course, while seed 1 passes none. "
                    f"On S6, {n6mid} shared-recipe seeds stand between {lo:g} and {hi:g} and seed {cf['S6'].index(s6[0]) + 1} at {s6[0]:g}."),
        (S, "supp", "The shared-recipe runs and the five same-GPU S4 runs were trained on the i7-14700K host, S1, S3, and S4 on the RTX 5070 "
                    "Ti and S2 and S6 on the RTX 5060 Ti"),
        (S, "supp", f"The S5, S7, and S8 shared-recipe runs used both GPUs, seeds {_seeds_on(b_seeds)} on the RTX 5070 Ti and the others on "
                    "the RTX 5060 Ti"),
        # r15 (the PI 2026-11-30): the experiments table (stab:cohort) left Online Resource 1 (supp_moved_r14.tex); its row's run counts stay a data guard
        (S, "supp", "" if (sum(len(mf[sc]) for sc in SCENS), len(bmeas) // 2, len(S6_SAMECARD['final'])) == (40, 5, 5)
                    else "UNSAYABLE: the script update recipe is no longer 40 runs + 5 S4 and 5 S6 same-GPU runs"),
        # Table S budget (gradient steps per run), the two IsaacLab PPO recipes
        (S, "supp", f"IsaacLab & PPO & $128\\times64$ & {sh_rec[0]} & 10 & {rollouts['shared']} & {big(sh_rec[2])} & {tpg['shared']:.1f} \\\\"),
        (S, "supp", f"\\shortstack[l]{{IsaacLab,\\\\script recipe}} & PPO & $128\\times64$ & {big(sc_rec[0])} & 10 & {rollouts['script']} & "
                    f"{big(sc_rec[2])} & {tpg['script']:.1f} \\\\"),
    ]
    frags += [(S, "supp table", r) for r in table_rows(D)]
    for text, where, fr in frags:
        if norm(fr) not in text:
            bad.append(f"{where}: fragment missing: {fr}")
    for st in STALE:
        for text, where in ((M, "main"), (S, "supp")):
            if norm(st) in text:
                bad.append(f"{where}: stale text present: {st}")
    return bad, len(frags)


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["--emit-table"]:
        D, *_ = data()
        print("\n".join(table_rows(D)))
        return 0
    mp, sp = (a[0], a[1]) if len(a) == 2 else (MAIN, SUPP)
    bad, n = check(open(mp).read(), open(sp).read())
    for b in bad:
        print("FAIL", b)
    print(f"{n} fragments from the IsaacLab PPO update recipes, shared and script (S1-S8, S5/S7/S8 on the task reward); "
          + ("OK" if not bad else f"{len(bad)} FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
