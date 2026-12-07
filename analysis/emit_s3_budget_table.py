#!/usr/bin/env python3
"""emit_s3_budget_table.py: the S3 budget tables (r91 part B) from analysis/inputs/tables/s3_budget.json (build_s3_budget.py).

Two generated blocks, both in the supplement (the main-article table tab:s3_budget was removed in r95, the PI 2026-11-23, and replaced
by a figure; rows_main below is kept as the tested rule for the paired change and its p, but no block in main.tex is written):
  supplementary.tex  %% V6_S3_BUDGET_SEEDS_BEGIN ... END   stab:s3_budget_seeds, one row per stack and budget, one column per seed.
  supplementary.tex  %% V6_S3_BUDGET_TESTS_BEGIN ... END   stab:s3_budget_tests, the paired comparisons (10 M against 5 M always;
                                                           20 M against 5 M only where at least five runs are paired).
A point that is not scored yet prints as a dash; a seed a stack did not plan prints blank.

    .venv/bin/python analysis/emit_s3_budget_table.py            # print the two blocks
    .venv/bin/python analysis/emit_s3_budget_table.py --check    # diff the blocks; exit 1 on drift
    .venv/bin/python analysis/emit_s3_budget_table.py --paste    # rewrite the blocks
"""
import argparse
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_s3_budget as B  # noqa: E402

TABLE = os.path.join(HERE, "tables", "s3_budget.json")
ROOT = B.repo_root()
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
NAMES = {"gpb": "gym-pybullet", "cf": "CrazyFlow", "fm": "Flightmare", "il": "IsaacLab", "pas": "ProjectAirSim"}
LABEL = {"5M": "5\\,M", "10M": "10\\,M", "15M": "15\\,M", "20M": "20\\,M"}
BLOCKS = {"seeds": ("%% V6_S3_BUDGET_SEEDS_BEGIN", "%% V6_S3_BUDGET_SEEDS_END"),
          "tests": ("%% V6_S3_BUDGET_TESTS_BEGIN", "%% V6_S3_BUDGET_TESTS_END")}
DASH = "--"
MAX_SEEDS = 10
MIN_N = 5                      # stab:s3_budget_tests prints the 20 M comparison only from five pairs up


def h1(x):
    """Half-up to one decimal, as the paper prints."""
    return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def signed(x):
    s = h1(abs(x))
    return "0.0" if s == "0.0" else f"${'+' if x > 0 else '-'}{s}$"


def pval(p):
    """p to three decimals, four where three would print 0.000."""
    s = str(Decimal(repr(p)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
    return s if s != "0.000" else str(Decimal(repr(p)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def can_detect(min_p, alpha):
    return min_p < alpha


def rows_main(t):
    out = []
    alpha = t["rule"]["alpha"]
    for sim in B.STACKS:
        s = t["stacks"][sim]
        cells = []
        for b in t["budgets"]:
            c = s["cells"][b]
            cells.append(DASH if not c["n"] else f"{h1(c['mean'])} ({c['n_attain']}/{c['n']})")
        pr = s["tests"]["paired"].get("10M")
        if pr is None:
            change, p = DASH, DASH
        else:
            change = signed(pr["diff"])
            p = pval(pr["p"]) if can_detect(pr["min_p"], alpha) else DASH
        out.append(f"{NAMES[sim]} & " + " & ".join(cells) + f" & {change} & {p} \\\\")
    return "\n".join(out)


def rows_seeds(t):
    resumed = {(p["sim"], p["seed"], p["budget"]) for p in t["points"] if p["resumed_from"] is not None}
    out = []
    for i, sim in enumerate(B.STACKS):
        s = t["stacks"][sim]
        if i:
            out.append("\\addlinespace[2pt]")
        for j, b in enumerate(t["budgets"]):
            cells = []
            for seed in range(1, MAX_SEEDS + 1):
                if seed not in s["planned_seeds"]:
                    cells.append("")
                elif str(seed) not in s["cells"][b]["seeds"]:
                    cells.append(DASH)
                else:
                    v = f"{s['cells'][b]['seeds'][str(seed)]:g}"
                    cells.append(v + ("$^{\\dagger}$" if (sim, seed, b) in resumed else ""))
            out.append(f"{NAMES[sim] if j == 0 else ''} & {LABEL[b]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


def rows_tests(t):
    out = []
    for i, sim in enumerate(B.STACKS):
        s = t["stacks"][sim]
        rows = []
        for b in ("10M", "20M"):
            pr = s["tests"]["paired"].get(b)
            if pr and (b == "10M" or pr["n"] >= MIN_N):               # the 5 M to 10 M row always; 20 M only with five pairs or more
                rows.append(f"{LABEL[b]} against 5\\,M & {pr['n']} & {signed(pr['diff'])} & {pval(pr['p'])} & {pval(pr['min_p'])} & {'yes' if pr['detected'] else 'no'} \\\\")
        if i and rows:
            out.append("\\addlinespace[2pt]")
        out += [(NAMES[sim] if k == 0 else "") + " & " + r for k, r in enumerate(rows)]
    return "\n".join(out)


EMIT = {"seeds": rows_seeds, "tests": rows_tests}


def block(text, begin, end, name):
    i, j = text.find(begin), text.find(end)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"{name}: no {begin} ... {end} block")
    k = text.index("\n", i) + 1
    return text[k:j].rstrip("\n"), k, j


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--paste", action="store_true")
    ap.add_argument("--table", default=TABLE)
    ap.add_argument("--supp", default=SUPP)
    a = ap.parse_args(argv)
    t = json.load(open(a.table, encoding="utf-8"))
    if not (a.check or a.paste):
        for name, fn in EMIT.items():
            print(f"-- {name}\n{fn(t)}")
        return 0
    bad = 0
    for name, fn in EMIT.items():
        path = a.supp
        text = open(path, encoding="utf-8").read()
        begin, end = BLOCKS[name]
        cur, k, j = block(text, begin, end, os.path.basename(path))
        new = fn(t)
        if a.paste:
            if cur != new:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text[:k] + new + "\n" + text[j:])
            print(f"pasted {begin[3:-6]}: {len(new.splitlines())} rows -> {os.path.basename(path)}")
        else:
            ok = cur == new
            bad += not ok
            print(("ok " if ok else "XX ") + begin[3:-6])
    if a.check:
        print(f"--check: {'OK' if not bad else f'{bad} block(s) differ'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
