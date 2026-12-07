#!/usr/bin/env python3
"""emit_balance_table.py: the balance table of Section 4.3 (main.tex, tab:balance; r79, the PI 2026-11-13 "ok lam di").

Balance over the eight scenarios under PPO at the final checkpoint: the average and the lowest of a stack's eight scenario means,
(1) under each stack's own contact rule, the matrix headline, and (2) under one rule that also requires a minimum clearance of at
least 0.15 m on S5-S7 (completion with clearance >= 0.15 m on the same episodes):
  S5, S7  h3an contact.json cells[<sim>_<sc>_ppo]["0.15"]["safe_completion"]["mean"] (the H3 E23 re-score of the task-reward runs);
  S6      E3 report cells[<sim>_S6_ppo]["safe_completion@0.15"]["mean"] (rubric_v6.with_pas adds ProjectAirSim);
  S1-S4, S8  the matrix headline (no obstacles, or no clearance rule).
IsaacLab's own contact rule is the 0.15 m rule, so where its S5/S7 cell is not in contact.json its own headline is used: an
IsaacLab episode that passes within 0.15 m ends there and is not completed. When the cell is present it must equal the headline.

    .venv/bin/python analysis/emit_balance_table.py            # print the rows (supplement form, both rules)
    .venv/bin/python analysis/emit_balance_table.py --check    # diff of the supplement block; exit 1 on drift
    .venv/bin/python analysis/emit_balance_table.py --paste    # rewrite the supplement block
Block between `%% V6_BALANCE_SUPP_BEGIN` and `%% V6_BALANCE_SUPP_END` in supplementary.tex (Table stab:balance); both rules and the
20 M IsaacLab row. Retired 2026-11-24: the main-text block (`%% V6_BALANCE_BEGIN`, own-rule columns only, r90) is gone from main.tex, where
Section 4.3 no longer carries the balance table, so --check and --paste read the supplement only. Values are printed half-up to one decimal; the
largest value of each column is bold. Round 2 (the PI 2026-11-14, plan item D): after the own-rule average, its 95 % percentile interval from a
bootstrap that resamples the five seeds within each scenario (10,000 resamples, numpy default_rng(SEED)); the 20 M row prints a dash there.
"""
import argparse
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_v6_tables as E  # noqa: E402
import rubric_v6 as R  # noqa: E402

CONTACT = os.path.join(HERE, "h3an", "out_r9", "contact.json")
RECIPE = os.path.join(HERE, "tables", "recipe_summary.json")      # r80b: the IsaacLab 20 M reference-recipe row (column C), outside the matrix
SUPP = os.path.join(E.ROOT, "opendiscovery_ai", "supplementary.tex")
SBEGIN, SEND = "%% V6_BALANCE_SUPP_BEGIN", "%% V6_BALANCE_SUPP_END"
RETIRED = True   # r14: the table moved out of the supplement; il20() and the rows stay for check_prose_v6
NAMES = {"gpb": "gym-pybullet", "cf": "CrazyFlow", "fm": "Flightmare", "il": "IsaacLab", "pas": "ProjectAirSim"}
TAU = "0.15"
N_BOOT, SEED = 10_000, 20261020
# maintainer ruling 2026-11-28 (item 1): the ONLY cell exempt from the equality check of IsaacLab's 0.15 m safe completion against its own
# headline. Its E3 re-score (il_interface/data/ilr_rollouts/e3) ran on the other GPU from training and is not bit-reproducible: seed 4
# re-scores 69 against the stored 71. The cell prints the E3 value as measured, with E3_EXEMPT_NOTE; every other cell stays checked.
E3_EXEMPT = (("il", "S5"),)
E3_EXEMPT_NOTE = ("The IsaacLab re-score under one clearance rule ran on the other GPU from training; the seed-4 headline re-scores 69 against the stored 71")
E3_EXEMPT_MARK = "b"


def h1(x):
    """Half-up to one decimal, as the paper prints."""
    return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def scenario_means(C, contact, e3, sim, rule="final", il_shared=False):
    """-> (own-rule means, common-rule means), each a list over E.SCEN, PPO."""
    own = [C[(sim, sc, "ppo")][rule]["head"][0] for sc in E.SCEN]
    com = []
    for sc, head in zip(E.SCEN, own):
        if sc in ("S5", "S7"):
            cell = contact.get("cells", {}).get(f"{sim}_{sc}_ppo")
            if cell is None:
                if sim != "il":
                    raise SystemExit(f"no 0.15 m cell for {sim} {sc} PPO in {CONTACT}")
                com.append(head)                     # IsaacLab: its own rule is the 0.15 m rule
            else:
                v = cell[TAU]["safe_completion"]["mean"]
                if sim == "il" and abs(v - head) > 1e-9 and (sim, sc) not in E3_EXEMPT:
                    raise SystemExit(f"IsaacLab {sc}: 0.15 m safe completion {v} != its own headline {head}")
                com.append(v)
        elif sc == "S6" and "cells_s6" in contact and f"{sim}_S6_ppo" in contact["cells_s6"] and sim in ("cf", "il"):
            # ROTOR (maintainer 2026-11-28, item 2): the rotor rows' own S6 E3 (rotor_contact/out contact.json cells_s6), never the attitude /
            # wrench E3 report
            com.append(contact["cells_s6"][f"{sim}_S6_ppo"]["0.15"]["safe_completion"]["mean"])
        elif sc == "S6" and sim == "il" and il_shared:
            # M1 (the PI 2026-11-14): the IsaacLab row is the shared-recipe control, which the E3 report does not hold (it holds the
            # script recipe). Its own contact rule is the 0.15 m rule (PREREG_E3 section 6), so its S6 common-rule value is its
            # headline; S5 and S7 above are read from contact.json (out_r7 holds the control) and checked against the headline
            com.append(head)
        elif sc == "S6":
            com.append(e3["cells"][f"{sim}_S6_ppo"]["safe_completion@0.15"]["mean"])
        else:
            com.append(head)
    return own, com


def per_seed(C, sim, rule="final"):
    """[array of the five seed headlines] per scenario, PPO."""
    import numpy as np
    return [np.array([v for _, v in sorted(C[(sim, sc, "ppo")][rule]["per_seed"].items(), key=lambda kv: int(kv[0]))], dtype=float)
            for sc in E.SCEN]


def avg_ci(X, n_boot=N_BOOT, seed=SEED):
    """95 % percentile interval of the average of the scenario means, seeds resampled within each scenario."""
    import numpy as np
    rng = np.random.default_rng(seed)
    d = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in X]) for _ in range(n_boot)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def diff_ci(X, Y, n_boot=N_BOOT, seed=SEED):
    """(difference of the averages, 95 % interval) of two stacks' averages, each resampled as in avg_ci."""
    import numpy as np
    rng = np.random.default_rng(seed)
    d = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in X]) - np.mean([y[rng.integers(0, len(y), len(y))].mean() for y in Y])
         for _ in range(n_boot)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(np.mean([x.mean() for x in X]) - np.mean([y.mean() for y in Y])), (float(lo), float(hi))


def intervals(C=None):
    """{sim: (lo, hi)} of the own-rule average over the matrix rows."""
    if C is None:
        C = E.cells(E.load())
    return {sim: avg_ci(per_seed(C, sim)) for sim in E.SIMS_ALL}


def table(C=None, contact=None, e3=None):
    """{sim: (own avg, own min, common avg, common min)}"""
    il_shared = False
    if C is None:
        D = E.load()
        il_shared = any(k[0].startswith("script_") for k in D)
        C = E.cells(D)
    if contact is None:
        rc = os.path.join(E.ROOT, "analysis", "inputs", "rotor_contact", "out", "contact.json")
        # ROTOR (maintainer 2026-11-28, item 2): on the rotor rows the common rule reads the rotor contact analysis, never the wrench-row H3 file
        rot = bool(getattr(C, "rotor_on", False)) or any(c.get("rotor_pending") for c in C.values())   # rotor_on: no TD3 cell is pending since fold-td3
        contact = json.load(open(rc if (rot and os.path.isfile(rc)) else CONTACT))
    if e3 is None:
        _, e3 = R.with_pas(json.load(open(R.E2)), json.load(open(R.E3)))
    out = {}
    for sim in E.SIMS_ALL:
        own, com = scenario_means(C, contact, e3, sim, il_shared=il_shared)
        out[sim] = (sum(own) / len(own), min(own), sum(com) / len(com), min(com))
    return out


def il20(recipe=None):
    """IsaacLab PPO, the 256x16 reference recipe at 20 M transitions (recipe_summary column C, final checkpoint), outside the matrix.
    Its own contact rule is the 0.15 m rule, so the common-rule columns repeat the own-rule ones."""
    if recipe is None:
        recipe = json.load(open(RECIPE))
    v = [recipe["cells"][f"C_{sc}"]["final"]["mean"] for sc in E.SCEN]
    if any(x is None for x in v):
        raise SystemExit("the 20 M IsaacLab column is incomplete in recipe_summary.json")
    a, lo = sum(v) / len(v), min(v)
    return (a, lo, a, lo)


def rows(T, extra=None, ci=None, exempt_used=False):
    """Matrix rows, bold at each column's maximum over the matrix rows; then the 20 M IsaacLab row (never bold), marked a. With ci
    ({sim: (lo, hi)}), the own-rule average's interval follows it ("lo--hi", never bold; a dash on the 20 M row)."""
    cols = list(zip(*T.values()))
    top = [max(col, key=lambda v: Decimal(h1(v))) for col in cols]
    out = []
    marked = {s for s, _ in E3_EXEMPT} if exempt_used else set()
    for sim, vals in T.items():
        cells = [f"\\textbf{{{h1(v)}}}" if h1(v) == h1(t) else h1(v) for v, t in zip(vals, top)]
        if ci is not None:
            cells.insert(1, f"{h1(ci[sim][0])}--{h1(ci[sim][1])}")
        name = NAMES[sim] + (f"\\textsuperscript{{{E3_EXEMPT_MARK}}}" if sim in marked else "")
        out.append(f"{name} & " + " & ".join(cells) + " \\\\")
    if extra is not None:
        ex = [h1(v) for v in extra]
        if ci is not None:
            ex.insert(1, "--")
        out.append("\\midrule\nIsaacLab, 20\\,M\\textsuperscript{a} & " + " & ".join(ex) + " \\\\")
    if marked:
        out.append(f"\\multicolumn{{6}}{{@{{}}p{{0.9\\textwidth}}}}{{\\footnotesize\\textsuperscript{{{E3_EXEMPT_MARK}}}{E3_EXEMPT_NOTE}}} \\\\")
    return "\n".join(out) + "\n"


def block(text, begin=SBEGIN, end=SEND, name="supplementary.tex"):
    i, j = text.find(begin), text.find(end)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"{begin} / {end} not found in {name}")
    i = text.index("\n", i) + 1
    return i, j


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--paste", action="store_true")
    ap.add_argument("--supp", default=SUPP)
    a = ap.parse_args(argv)
    T = table()
    rc = os.path.join(E.ROOT, "analysis", "inputs", "rotor_contact", "out", "contact.json")
    used = os.path.isfile(rc) and any(json.load(open(rc))["cells"].get(f"{s}_{sc}_ppo") for s, sc in E3_EXEMPT)
    body = rows(T, il20(), intervals(), exempt_used=used)
    if not (a.check or a.paste):
        sys.stdout.write(body)
        return 0
    text = open(a.supp, encoding="utf-8").read()
    if RETIRED:     # r14 (the PI 2026-11-30): the balance table left Online Resource 1 (analysis/inputs/supp_moved_r14.tex)
        present = SBEGIN in text or SEND in text
        print(f"{len(body.splitlines())} rows; retired from supplementary.tex; --check: {'DIFFERS (markers still present)' if present else 'OK'}")
        return 1 if present else 0
    i, j = block(text)
    if a.check:
        ok = text[i:j] == body
        if not ok:
            sys.stdout.write("--- supplementary.tex\n" + text[i:j] + "+++ emitted\n" + body)
        print(f"{len(body.splitlines())} rows; --check: {'OK' if ok else 'DIFFERS'}")
        return 0 if ok else 1
    open(a.supp, "w", encoding="utf-8").write(text[:i] + body + text[j:])
    print("pasted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
