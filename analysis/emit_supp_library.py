#!/usr/bin/env python3
"""The supplement's learning-library tables: per-library values and training outcomes, with the post hoc exact tests.

    .venv/bin/python analysis/emit_supp_library.py [--check | --paste]

Reads analysis/inputs/tables/figure_inputs/{library_per_seed,library_basin}.csv (r73g: S5/S7/S8 of those files are the task-reward
retrain, task_completion_rate; the SB3 column is the matrix's task rows; S1-S4/S6 are unchanged). Blocks pasted into
opendiscovery_ai/supplementary.tex between `%% V6_<NAME>_BEGIN` / `%% V6_<NAME>_END`:
  LIBRARY   per scenario and library the five-seed mean +- sample std (n-1), final (upper) and best (lower)
  LIBBASIN  crash-early outcomes of the default-settings runs (collapsed / intermediate / survives of 40) and of the
            identical-network S1 arm (survives of 5)
  LIBP      one sentence with the exact two-sided Fisher tests of the identical-network survivors, POST HOC
The tests were not pre-registered; the sentence says so.
--check diffs the blocks and exits 1 on drift; --paste rewrites them; with neither, prints them.
"""
import csv
import os
import re
import statistics
import sys
from math import comb


def repo_root():
    d = os.environ.get("UAV_REPO") or os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
IN = os.environ.get("FIG_IN") or os.path.join(ROOT, "analysis", "inputs", "tables", "figure_inputs")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
LIBS = [("sb3", "SB3"), ("rsl_rl", "RSL-RL"), ("skrl", "skrl"), ("rl_games", "rl-games")]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_v6_tables as E  # noqa: E402  (the one source of the scenario labels)
SCEN = [(sc, E._matrix_label({"task": {"kind": "task"}}, sc)) for sc in E.SCEN]     # r73g: S5's headline is completion (task mode)


def read(name):
    with open(os.path.join(IN, name), newline="") as f:
        return list(csv.DictReader(f))


def fisher_two_sided(a, b, n=5):
    """Exact two-sided p of survivors a/n against b/n (probabilities no larger than the observed table's)."""
    tot = a + b
    p_of = lambda k: comb(n, k) * comb(n, tot - k) / comb(2 * n, tot)      # noqa: E731
    obs = p_of(a)
    return sum(p_of(k) for k in range(max(0, tot - n), min(n, tot) + 1) if p_of(k) <= obs + 1e-12)


def blocks():
    V = {}
    for r in read("library_per_seed.csv"):
        V.setdefault((r["scenario"], r["library"], r["rule"]), []).append(float(r["value"]))
    lib = []
    for sc, label in SCEN:
        cells = []
        for k, _ in LIBS:
            f, b = V[(sc, k, "final")], V[(sc, k, "best")]
            assert len(f) == len(b) == 5
            cells.append("\\makecell[r]{%.1f$\\pm$%.1f\\\\%.1f$\\pm$%.1f}" % (statistics.mean(f), statistics.stdev(f),
                                                                           statistics.mean(b), statistics.stdev(b)))
        lib.append(f"{label:<44} & " + " & ".join(cells) + " \\\\\n\\addlinespace[1pt]")
    B = read("library_basin.csv")
    rows = []
    for k, name in LIBS[1:]:
        d = [r for r in B if r["arm"] == "defaults" and r["library"] == k]
        arm = {"rsl_rl": "RS256", "skrl": "SK256S", "rl_games": "RG256S"}[k]
        n = [r for r in B if r["arm"] == arm]
        c = lambda rs, o: sum(r["outcome"] == o for r in rs)             # noqa: E731
        rows.append(f"{name:<10} & {c(d, 'COLLAPSED')} & {c(d, 'INTERMEDIATE')} & {c(d, 'SURVIVES')} & "
                    f"{c(n, 'SURVIVES')} \\\\")
    surv = {k: sum(r["outcome"] == "SURVIVES" for r in B if r["arm"] == arm)
            for k, arm in (("rsl_rl", "RS256"), ("skrl", "SK256S"), ("rl_games", "RG256S"))}
    p_sk = fisher_two_sided(surv["rsl_rl"], surv["skrl"])
    p_rg = fisher_two_sided(surv["rsl_rl"], surv["rl_games"])
    sent = (f"Post hoc (not pre-registered), an exact two-sided Fisher test of the survivors at the identical network gives "
            f"$p={p_sk:.3f}$ for RSL-RL against skrl ({surv['rsl_rl']} of 5 against {surv['skrl']} of 5) and $p={p_rg:.3f}$ "
            f"for RSL-RL against rl-games ({surv['rsl_rl']} of 5 against {surv['rl_games']} of 5).")
    # r14 (the PI 2026-11-30): the crash-early table and its Fisher sentence left Online Resource 1 (analysis/inputs/supp_moved_r14.tex)
    return {"LIBRARY": "\n".join(lib) + "\n", "LIBBASIN": "\n".join(rows) + "\n", "LIBP": sent + "\n"}


ACTIVE = ("LIBRARY",)   # r14: LIBBASIN and LIBP are still computed (blocks()) but are no longer blocks of supplementary.tex


def rx(name):
    return re.compile(rf"(%% V6_{name}_BEGIN[^\n]*\n)(.*?)(%% V6_{name}_END)", re.S)


def main(argv):
    B = blocks()
    if "--check" not in argv and "--paste" not in argv:
        for k, v in B.items():
            print(f"--- {k}\n{v}")
        return 0
    text = open(SUPP, encoding="utf-8").read()
    bad = 0
    for k, v in B.items():
        if k not in ACTIVE:
            continue
        m = rx(k).search(text)
        if m is None:
            print(f"?? V6_{k} markers not found in supplementary.tex")
            bad += 1
        elif "--paste" in argv:
            text = rx(k).sub(lambda mm: mm.group(1) + v + mm.group(3), text)
            print(f"pasted V6_{k}")
        elif m.group(2) != v:
            print(f"XX V6_{k}: differs from the emit")
            bad += 1
        else:
            print(f"ok V6_{k}")
    if "--paste" in argv and not bad:
        open(SUPP, "w", encoding="utf-8").write(text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
