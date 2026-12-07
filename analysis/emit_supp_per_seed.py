#!/usr/bin/env python3
"""Per-seed headline values of all 64 cells (+ the pas PPO cells) for the supplement: one table per checkpoint rule.

    .venv/bin/python analysis/emit_supp_per_seed.py [--check | --paste]

Reads analysis/inputs/tables/figure_inputs/cells_per_seed.csv (the paper's selection of sources: course arm on
S4/S6/S7, harmonized elsewhere; S7 is the contact-free completion). Blocks pasted between
`%% V6_PERSEED_FINAL_BEGIN` / `%% V6_PERSEED_FINAL_END` (and BEST) in opendiscovery_ai/supplementary.tex.
Each row is one scenario and algorithm; each stack column lists the five seeds' values in seed order.
--check diffs the blocks and exits 1 on drift; --paste rewrites them; with neither, prints both blocks.

Fifth stack, ProjectAirSim (pas, column P): PPO and (since 2026-10-21) TD3 on all eight scenarios, S4/S6/S7 from its course-reward
arms (the PI 2026-10-17, 2026-10-21), as the other stacks. The CSV's pas S4/S6/S7 `harm` rows (harmonized reward, `head` =
reach_success_rate; TD3 seeds 1-5 since the 2026-10-30 fold) are never printed here: this table carries no harmonized-reward S4/S6/S7 rows for any stack (Table S-harmonized_s467).
"""
import csv
import os
import re
import sys


def repo_root():
    d = os.environ.get("UAV_REPO") or os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
IN = os.environ.get("FIG_IN") or os.path.join(ROOT, "analysis", "inputs", "tables", "figure_inputs")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
SIMS = ["gpb", "cf", "fm", "il", "pas"]               # the matrix order; pas is the fifth stack
LABEL = {"S1": "S1 waypoint", "S2": "S2 random waypoint", "S3": "S3 figure-8", "S4": "S4 gates", "S5": "S5 obstacles",
         "S6": "S6 obstacle gates (no contact)", "S7": "S7 maze (no contact)", "S8": "S8 pursuit"}
COURSE = ("S4", "S6", "S7")


TASK = ("S5", "S7", "S8")   # r73g: the task-reward arm (kind "task"), read on these scenarios when the inputs carry it
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# ROTOR (restructure 2026-11-28, decision b): a TD3 cell with no rotor-level data has no row of its matrix kind in the inputs and prints
# the pending marker; the attitude / wrench / old-env rows (kinds attitude_*, wrench_*, oldenv_*) are never read here
from emit_v6_tables import PENDING_TEXT, ROTOR_TD3_PENDING  # noqa: E402


def load():
    out = {}
    rows = list(csv.DictReader(open(os.path.join(IN, "cells_per_seed.csv"), newline="")))
    task_on = any(r["kind"] == "task" for r in rows)
    for r in rows:
        want = "task" if (task_on and r["scenario"] in TASK) else "course" if r["scenario"] in COURSE else "harm"
        if r["kind"] != want:
            continue
        out.setdefault((r["rule"], r["scenario"], r["algo"], r["sim"]), {})[r["seed"]] = float(r["head"])
    return out


def block(D, rule):
    lines = []
    for sc in LABEL:
        for al in ("ppo", "td3"):
            cells = []
            for sim in SIMS:
                v = D.get((rule, sc, al, sim))
                if v is None:
                    if (sim, sc, al) in ROTOR_TD3_PENDING:           # empty since the fold-td3 arms filled the 17 cells (2026-11-29)
                        cells.append(PENDING_TEXT)
                        continue
                    assert sim == "pas", (rule, sc, al, sim)       # only pas could have an empty cell (none since 2026-10-21)
                    cells.append("--")
                    continue
                assert sorted(v) == list("12345"), (rule, sc, al, sim)
                cells.append("~".join(f"{v[s]:g}" for s in "12345"))
            lines.append(f"{LABEL[sc] if al == 'ppo' else '':<30} & {al.upper()} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace[1pt]")
    return "\n".join(lines) + "\n"


def blocks():
    D = load()
    return {"FINAL": block(D, "final"), "BEST": block(D, "best")}


def rx(name):
    return re.compile(rf"(%% V6_PERSEED_{name}_BEGIN[^\n]*\n)(.*?)(%% V6_PERSEED_{name}_END)", re.S)


def main(argv):
    B = blocks()
    if "--check" not in argv and "--paste" not in argv:
        for k, v in B.items():
            print(f"--- {k}\n{v}")
        return 0
    text = open(SUPP, encoding="utf-8").read()
    bad = 0
    for k, v in B.items():
        m = rx(k).search(text)
        if m is None:
            print(f"?? V6_PERSEED_{k} markers not found in supplementary.tex")
            bad += 1
        elif "--paste" in argv:
            text = rx(k).sub(lambda mm: mm.group(1) + v + mm.group(3), text)
            print(f"pasted V6_PERSEED_{k}")
        elif m.group(2) != v:
            print(f"XX V6_PERSEED_{k}: differs from the emit")
            bad += 1
        else:
            print(f"ok V6_PERSEED_{k}")
    if "--paste" in argv and not bad:
        open(SUPP, "w", encoding="utf-8").write(text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
