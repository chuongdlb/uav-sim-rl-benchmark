#!/usr/bin/env python3
"""Emit the supplement's per-cell statistics table and the multiplicity and threshold-sensitivity paragraph (revision r40).

    .venv/bin/python analysis/emit_v6_stats.py            # write tables/stats_summary.json + tables/stats_rows.tex
    .venv/bin/python analysis/emit_v6_stats.py --check    # diff the marked block and the JSON; exit 1 on drift
    .venv/bin/python analysis/emit_v6_stats.py --paste    # rewrite the marked block (and the JSON) in place

Block pasted into opendiscovery_ai/supplementary.tex between `%% V6_STATS_BEGIN` / `%% V6_STATS_END`: one paragraph and the table
stab:stats (caption included, see CAPTION). The table is the final-checkpoint headline of every cell, 16 rows (scenario by
algorithm) by five stacks, each cell a two-line \\makecell: "mean  k/5" above and "[lo, hi]" below (one line is 225 pt too wide).

Source: the same selection as the benchmark matrix (emit_v6_tables.load / cells; ProjectAirSim included) and the pair test of
emit_v6_scoring (perm_p, seeds_of, scored_sims, ALPHA 0.05, MARGIN 10). Nothing here is read from a table of the paper.

STATISTICS, per cell, at the final checkpoint (the paper's) and at the best checkpoint (summary JSON only):
  * mean, sample SD (divisor n-1, emit_v6_tables.sd), k-of-5 = number of seeds whose headline is at least 50;
  * a seed-level percentile bootstrap 95% interval of the five-seed mean: the five seed values are resampled with replacement
    200,000 times, the mean of each resample is taken, and the 2.5th and 97.5th percentiles (numpy "linear" interpolation) are
    reported, rounded to one decimal. numpy.random.default_rng(cell_seed(key)) is created afresh for each cell, with the seed BOOT_SEED plus the CRC-32 of "sim|scenario|algo|rule", so a cell's
    interval does not depend on the order of the cells; BOOT_SEED = 20261029. A cell whose five values are identical has the
    degenerate interval [v, v]. The interval is descriptive: it carries the seed-to-seed spread of one training configuration
    and nothing else (not evaluation noise, not the choice of protocol).
    Values written on numpy 2.5.1; --check recomputes them, so a numpy whose Generator stream differs shows up as drift.

MULTIPLICITY, per row (one scenario, one algorithm, one checkpoint rule; the 10 pairs of five stacks):
  * the exact two-sided permutation p of every pair (emit_v6_scoring.perm_p, 252 splits of the ten pooled values);
  * Holm's step-down correction over the 10 p values: sorted ascending, adjusted p_(i) = max over j <= i of (m - j + 1) p_(j),
    capped at 1 (holm_adjust);
  * "uncorrected detected": p < 0.05 and the means differ by at least 10 points (the paper's rule, emit_v6_scoring.relation);
    "Holm detected": the Holm-adjusted p < 0.05 and the same margin. The count of uncorrected pairs is checked against
    emit_v6_scoring.detected_pairs, and the module refuses to write if they differ;
  * recorded per row: both counts, the smallest p observed, P_MIN_ATTAINABLE = 2 / C(10, 5) = 2/252 (the smallest two-sided
    p at five seeds against five) and the first Holm threshold 0.05 / m. A row in which P_MIN_ATTAINABLE exceeds that
    threshold cannot have a surviving pair; the emitter computes this flag per row and does not assume it.

COUNTS, per stack and algorithm, at the final checkpoint, over the scenarios where the cell is filled (all eight):
  attained = scenarios in which some seed is at or above the threshold, reliable = scenarios in which every seed is; r97 (referee T1):
  on S5 and S6 a cell counts only when its five-seed mean is also at least 10 points above the stack's blind floor (blind_floor.py,
  the margin fixed whatever the seed threshold). Thresholds 50 (the paper), and 40, 55, 60 as sensitivity. PPO and TD3 counts at 50 are also formed without S5, S7, and S8 (EXCLUDED, the
  scenarios whose reward pays more for parking or doing nothing on the stacks checked or keeps its completion bonus after contact), and the (stack, scenario) cells of S5, S7, S8 that enter each
  PPO attained count at 50 are listed. At 50 the counts are cross-checked against emit_v6_scoring.profile / profile_pas
  (the paper's profile table); the module refuses to write if they differ.

--check compares the block in supplementary.tex and tables/stats_summary.json with the emit (exit 1 on drift); --paste
rewrites both. Without a flag the JSON and tables/stats_rows.tex are written.
"""
import argparse
import itertools
import json
import math
import os
import re
import statistics
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_v6_scoring as S  # noqa: E402
import emit_v6_tables as E  # noqa: E402
import blind_floor as BF  # noqa: E402  (r97: the S5/S6 blind-floor rule of an attained cell)

BOOT_SEED = 20261029
N_BOOT = 200000
CI = (2.5, 97.5)
ALPHA, MARGIN, EPS = S.ALPHA, S.MARGIN, S.EPS
THRESHOLDS = (40.0, 50.0, 55.0, 60.0)
PRIMARY_T = 50.0
EXCLUDED = ("S5", "S7", "S8")
P_MIN_ATTAINABLE = 2 / math.comb(10, 5)           # 2/252: five seeds against five, two-sided exact permutation
JSON_PATH = os.path.join(E.OUT, "stats_summary.json")
ROWS_PATH = os.path.join(E.OUT, "stats_rows.tex")
NAME = S.NAME
LABEL = "stab:stats"


class Refuse(Exception):
    pass


# ------------------------------------------------------------------------------------------------ statistics
def cell_seed(key):
    """The seed of one cell's bootstrap: BOOT_SEED plus the CRC-32 of the cell key "sim|scenario|algo|rule" (a stable hash, the same on
    every platform and run); the empty key gives BOOT_SEED itself."""
    return BOOT_SEED + zlib.crc32(key.encode("utf-8"))


def bootstrap_ci(values, seed=BOOT_SEED, n_boot=None):
    """Seed-level percentile bootstrap 95% interval of the mean of `values` (resample with replacement, n_boot resamples,
    numpy default_rng(seed) created here). Returns (lo, hi) as floats, unrounded."""
    n_boot = N_BOOT if n_boot is None else n_boot
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, CI)
    return float(lo), float(hi)


def holm_adjust(pvals):
    """Holm's step-down adjusted p values, in the order given: ascending order statistics p_(1) <= ... <= p_(m), adjusted
    p_(i) = min(1, max_{j <= i} (m - j + 1) p_(j))."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def k_of_5(values, threshold=PRIMARY_T):
    return sum(v >= threshold - EPS for v in values)


def _binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), exact."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def _bisect(f, lo=0.0, hi=1.0):
    """The root of a monotone f on [lo, hi] by bisection to machine precision (f(lo) and f(hi) of opposite sign)."""
    flo = f(lo)
    for _ in range(200):
        mid = (lo + hi) / 2
        if (f(mid) > 0) == (flo > 0):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_interval(k, n=5, level=0.95):
    """Two-sided Clopper-Pearson interval for k successes in n trials: the exact binomial tails, each (1 - level) / 2. Lower p solves
    P(X >= k | p) = a/2 (0 for k = 0), upper p solves P(X <= k | p) = a/2 (1 for k = n); equal to the beta quantiles
    B(a/2; k, n-k+1) and B(1-a/2; k+1, n-k)."""
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else _bisect(lambda p: (1 - _binom_cdf(k - 1, n, p)) - a)
    hi = 1.0 if k == n else _bisect(lambda p: _binom_cdf(k, n, p) - a)
    return lo, hi


def cp_ladder(n=5, level=0.95):
    """{k: (lo, hi)} for k = 0..n."""
    return {k: cp_interval(k, n, level) for k in range(n + 1)}


def cell_stats(values, threshold=PRIMARY_T, key=""):
    lo, hi = bootstrap_ci(values, seed=cell_seed(key))
    vals = [float(x) for x in values]
    return {"seeds": vals, "mean": statistics.mean(vals), "sd": E.sd(vals), "k": k_of_5(vals, threshold),
            "n": len(vals), "ci_lo": round(lo, 1), "ci_hi": round(hi, 1)}


def row_pairs(seeds_by_stack):
    """The pairs of one row with their exact p, the Holm-adjusted p and the detection flags. seeds_by_stack {stack: five values}
    in the paper's stack order."""
    stacks = list(seeds_by_stack)
    pairs = list(itertools.combinations(stacks, 2))
    p = [S.perm_p(seeds_by_stack[a], seeds_by_stack[b]) for a, b in pairs]
    adj = holm_adjust(p)
    out = []
    for (a, b), pi, ai in zip(pairs, p, adj):
        d = statistics.mean(seeds_by_stack[a]) - statistics.mean(seeds_by_stack[b])
        wide = abs(d) >= MARGIN - EPS
        out.append({"a": a, "b": b, "diff": d, "p": pi, "p_holm": ai,
                    "detected": bool(wide and pi < ALPHA), "holm_detected": bool(wide and ai < ALPHA)})
    return out


def row_summary(seeds_by_stack):
    pairs = row_pairs(seeds_by_stack)
    m = len(pairs)
    first = ALPHA / m
    return {"n_pairs": m, "n_detected": sum(q["detected"] for q in pairs), "n_holm": sum(q["holm_detected"] for q in pairs),
            "p_min_observed": min(q["p"] for q in pairs), "p_min_attainable": P_MIN_ATTAINABLE, "holm_first_threshold": first,
            "cannot_survive": bool(P_MIN_ATTAINABLE >= first - 1e-15),
            "pairs": [q for q in pairs if q["detected"] or q["holm_detected"]]}


# ------------------------------------------------------------------------------------------------ counts
def attained_reliable(C, stack, al, threshold=PRIMARY_T, scenarios=None, rule="final"):
    """(attained, reliable, [attained scenarios], [reliable scenarios]) of one stack and algorithm over the scenarios where its cell
    is filled (all eight in the paper), at one threshold."""
    att, rel = [], []
    if any(E.is_pending(C, stack, sc, al) for sc in E.SCEN):
        return None, None, None, None        # ROTOR (decision b): a count over the eight scenarios with a pending cell is pending
    for sc in (scenarios or E.SCEN):
        if not E.is_filled(C, stack, sc, al):
            continue
        v = S.seeds_of(C, stack, sc, al, rule)
        a, r = BF.attained_reliable_cell(v, stack, sc, threshold)          # r97: S5 and S6 also need floor + 10 on the cell mean
        if a:
            att.append(sc)
        if r:
            rel.append(sc)
    return len(att), len(rel), att, rel


def counts(C):
    out = {}
    for al in E.ALGOS:
        out[al] = {}
        for t in THRESHOLDS:
            out[al][f"{t:g}"] = {st: attained_reliable(C, st, al, t)[:2] for st in E.SIMS_ALL}
        kept = [sc for sc in E.SCEN if sc not in EXCLUDED]
        out[al]["50_without_S5_S7_S8"] = {st: attained_reliable(C, st, al, PRIMARY_T, kept)[:2] for st in E.SIMS_ALL}
        out[al]["50_from_S5_S7_S8"] = {
            st: (None if attained_reliable(C, st, al, PRIMARY_T)[2] is None else
                 {"attained": [sc for sc in attained_reliable(C, st, al, PRIMARY_T)[2] if sc in EXCLUDED],
                  "reliable": [sc for sc in attained_reliable(C, st, al, PRIMARY_T)[3] if sc in EXCLUDED]}) for st in E.SIMS_ALL}
    return out


def cross_check_profile(C, wall):
    """The counts at 50 against emit_v6_scoring.profile (four stacks) and profile_pas (ProjectAirSim): returns problems."""
    bad = []
    prof = S.profile(C, wall)
    for (st, al), v in prof.items():
        if v is None:                        # ROTOR: a pending half on both sides, or a disagreement
            if attained_reliable(C, st, al)[0] is not None:
                bad.append(f"{st} {al}: profile pending, counts not")
            continue
        att, rel = v[:2]
        got = attained_reliable(C, st, al)[:2]
        if got != (att, rel):
            bad.append(f"{st} {al}: counts {got} != profile {(att, rel)}")
    for al in S.pas_algos(C):
        att, rel = S.profile_pas(C, wall, al)[:2]
        got = attained_reliable(C, E.PAS, al)[:2]
        if got != (att, rel):
            bad.append(f"pas {al}: counts {got} != profile_pas {(att, rel)}")
    return bad


# ------------------------------------------------------------------------------------------------ summary
def build(C, wall=None):
    """The whole summary dict. wall: the walltime table, only for the cross-check against the profile (skipped when None)."""
    S.check_complete(C)
    cells, rows = {}, {}
    for al in E.ALGOS:
        for sc in E.SCEN:
            for rule in E.RULES:
                sims = S.scored_sims(C, sc, al)
                row = {st: S.seeds_of(C, st, sc, al, rule) for st in sims}
                for st, v in row.items():
                    cells.setdefault(f"{st}_{sc}_{al}", {})[rule] = cell_stats(v, key=f"{st}|{sc}|{al}|{rule}")
                rs = row_summary(row)
                want = len(S.detected_pairs(row))
                if rs["n_detected"] != want:
                    raise Refuse(f"{sc} {al} {rule}: {rs['n_detected']} uncorrected pairs != detected_pairs {want}")
                rows[f"{sc}_{al}_{rule}"] = rs
    cnt = counts(C)
    if wall is not None:
        bad = cross_check_profile(C, wall)
        if bad:
            raise Refuse("counts differ from the profile table: " + "; ".join(bad))
    holm = {}
    for rule in E.RULES:
        r = [v for k, v in rows.items() if k.endswith("_" + rule)]
        holm[rule] = {"rows": len(r), "pairs": sum(v["n_pairs"] for v in r), "detected": sum(v["n_detected"] for v in r),
                      "holm_detected": sum(v["n_holm"] for v in r),
                      "rows_with_holm_detected": sorted(k for k, v in rows.items() if k.endswith("_" + rule) and v["n_holm"]),
                      "rows_that_cannot_survive": sum(v["cannot_survive"] for v in r)}
    return {"meta": {"boot_seed": BOOT_SEED, "n_boot": N_BOOT, "ci": list(CI), "alpha": ALPHA, "margin": MARGIN,
                     "thresholds": [f"{t:g}" for t in THRESHOLDS], "primary_threshold": f"{PRIMARY_T:g}",
                     "excluded": list(EXCLUDED), "p_min_attainable": P_MIN_ATTAINABLE, "sd": "sample (n-1)",
                     "stacks": list(E.SIMS_ALL)},
            "cells": cells, "holm_rows": rows, "holm_summary": holm, "counts": cnt,
            "cp_ladder": {str(k): [round(lo, 6), round(hi, 6)] for k, (lo, hi) in cp_ladder(len(E.SEEDS)).items()},
            "zero_width": {rule: sum(1 for c in cells.values() if len(set(c[rule]["seeds"])) == 1) for rule in E.RULES}}


# ------------------------------------------------------------------------------------------------ text
def _join(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _cell_text(c):
    """Mean and k/5; below them the bootstrap interval of the mean, only where the five seeds are not all equal (an interval of zero
    width reads as certainty). Two lines so that five stacks fit the 372 pt text width; the brace keeps the bracket from being read
    as the optional length of the line break."""
    top = f"{c['mean']:.1f}\\ \\ {c['k']}/{c['n']}"
    if len(set(c["seeds"])) == 1:
        return f"\\makecell[r]{{{top}}}"
    return f"\\makecell[r]{{{top}\\\\{{[{c['ci_lo']:.1f}, {c['ci_hi']:.1f}]}}}}"


CAPTION = (r"Final-checkpoint headline per cell: five-seed mean and the number of seeds at or above 50 (k/5). Below, the seed-bootstrap "
           r"95\% interval of the mean, from 200{,}000 resamples of the five seed values; it is left out where all five seeds score the same")


def _outward(x, upper, digits=3):
    """A proportion at `digits` decimals rounded outward: a lower bound is floored, an upper bound ceiled (a tolerance of 1e-9 keeps
    a bound that is an exact decimal from moving). 0 and 1 are written bare."""
    f = 10 ** digits
    v = math.ceil(x * f - 1e-9) / f if upper else math.floor(x * f + 1e-9) / f
    return "0" if v == 0 else "1" if v == 1 else f"{v:.{digits}f}"


def _cnt(h):
    return "none" if h["holm_detected"] == 0 else str(h["holm_detected"])


def paragraph(J):
    """One paragraph from the summary: the Holm result and the attainment sensitivity, with numbers from J only."""
    m = J["meta"]
    hf, hb = J["holm_summary"]["final"], J["holm_summary"]["best"]
    npairs = {v["n_pairs"] for v in J["holm_rows"].values()}
    if len(npairs) != 1:
        raise Refuse(f"rows with different numbers of pairs {sorted(npairs)}: the paragraph states one Holm threshold")
    n = npairs.pop()
    first = ALPHA / n
    pmin = m["p_min_attainable"]
    cnt = J["counts"]
    stacks = _join(NAME[s] for s in E.SIMS_ALL)
    parts = []
    parts.append(
        f"Table~\\ref{{{LABEL}}} lists the five-seed mean, a seed-level bootstrap interval, and the number of seeds at or above 50 "
        f"for every cell at the final checkpoint; the interval is omitted where all five seeds score the same.")
    lad = J["cp_ladder"]
    parts.append("The share of seeds that reach 50 has, for k of 5 seeds, the exact two-sided 95\\% Clopper-Pearson interval "
                 + ", ".join(f"{k}/5 [{_outward(lad[str(k)][0], False)}, {_outward(lad[str(k)][1], True)}]" for k in range(len(lad)))
                 + "; it is an interval on that share, not on the mean.")
    cannot = hf["rows_that_cannot_survive"] == hf["rows"] and hb["rows_that_cannot_survive"] == hb["rows"]
    why = (f"because the smallest attainable two-sided $p$ at five seeds per side, 2/252 = {pmin:.4f}, lies above the first Holm "
           f"threshold of {ALPHA:g}/{n} = {first:.3f}" if cannot else
           f"although in {hf['rows'] - hf['rows_that_cannot_survive']} rows the smallest attainable $p$ lies below the first Holm threshold")
    parts.append(
        f"Holm's step-down correction over the {n} pairs of each row leaves {_cnt(hf)} of the {hf['detected']} pairs "
        f"detected at the final checkpoint and {_cnt(hb)} of the {hb['detected']} detected at the best checkpoint, "
        f"{why}; the detected pairs are therefore an exploratory screen.")
    def vec(al, t):
        return ", ".join(str(cnt[al][t][st][0]) for st in E.SIMS_ALL)

    def by_threshold(al):
        groups = {}
        for t in ("50", "40", "55", "60"):
            groups.setdefault(vec(al, t), []).append(t)
        return groups

    sens = []
    for al in E.ALGOS:
        groups = by_threshold(al)
        if len(groups) == 1:
            sens.append(f"the {al.upper()} counts are {next(iter(groups))} at every threshold of 40, 50, 55, and 60")
        else:
            ph = [f"{v} at {_join(ts)}" for v, ts in groups.items()]
            sens.append(f"the {al.upper()} counts are " + (" and ".join(ph) if len(ph) == 2 else "; ".join(ph)))
    parts.append(f"For {stacks}, in this order, the learned counts at the final checkpoint are given for thresholds of 40, 50, 55, and 60 points: "
                 + "; ".join(sens) + ".")
    # r73g (H1): no flagged subset any more; the counts are over all eight scenarios only
    rel_all = ", ".join(str(cnt["ppo"]["50"][st][1]) for st in E.SIMS_ALL)
    parts.append(f"At 50 the PPO reliable counts, every seed at or above 50, are {rel_all} over the eight scenarios.")
    return " ".join(parts)


def _label(sc):
    """The scenario name as in the matrix, broken before its last word when it has more than two words (S2 random waypoint)."""
    w = E.SCEN_NAME[sc].split(" ")
    return E.SCEN_NAME[sc] if len(w) <= 2 else "\\makecell[l]{" + " ".join(w[:-1]) + "\\\\" + w[-1] + "}"


def rows_tex(J):
    """The 16 body rows: scenario & algorithm & five stacks."""
    lines = []
    for sc in E.SCEN:
        for ai, al in enumerate(E.ALGOS):
            cols = [_cell_text(J["cells"][f"{st}_{sc}_{al}"]["final"]) if f"{st}_{sc}_{al}" in J["cells"] else E.PENDING_TEXT
                    for st in E.SIMS_ALL]                     # ROTOR: a pending cell has no statistics
            lab = _label(sc) if ai == 0 else ""
            tail = r" \\" if (ai == 0 or sc == E.SCEN[-1]) else r" \\ \addlinespace[2pt]"
            lines.append(f"{lab:<20} & {al.upper()} & " + " & ".join(cols) + tail)
    return "\n".join(lines) + "\n"


def block_text(J):
    head = ("\\begin{spectable}[htbp]\n"
            f"\\caption{{{CAPTION}}}\n\\label{{{LABEL}}}\n\\centering\n\\scriptsize\n\\setlength{{\\tabcolsep}}{{1.5pt}}\n"
            "\\begin{tabular}{llrrrrr}\n\\toprule\n"
            "\\textbf{Scenario} & \\textbf{Algo.} & \\textbf{gym-pybullet} & \\textbf{CrazyFlow} & \\textbf{Flightmare} & "
            "\\textbf{IsaacLab} & \\textbf{\\makecell[r]{Project-\\\\AirSim}} \\\\\n\\midrule\n")
    tail = "\\bottomrule\n\\end{tabular}\n\\end{spectable}\n"
    return paragraph(J) + "\n\n" + head + rows_tex(J) + tail


# ------------------------------------------------------------------------------------------------ files
def _block_re():
    return re.compile(r"(%% V6_STATS_BEGIN[^\n]*\n)(.*?)(%% V6_STATS_END)", re.S)


def dumps(J):
    return json.dumps(J, indent=1, sort_keys=True) + "\n"


def check_files(J, supp, json_path):
    """Compare the marked block of `supp` and the JSON file with the emit of J. Returns the list of differences (empty = in sync)."""
    bad = []
    text = open(supp, encoding="utf-8").read()
    m = _block_re().search(text)
    if m is None:
        bad.append("V6_STATS markers not found")
    elif m.group(2) != block_text(J):
        bad.append("V6_STATS differs from the emit")
    if not os.path.exists(json_path) or open(json_path, encoding="utf-8").read() != dumps(J):
        bad.append(f"{os.path.basename(json_path)} differs from the emit")
    return bad


def paste_files(J, supp, json_path, rows_path=None):
    """Rewrite the marked block of `supp` and the JSON (and the rows file when given). Raises Refuse without the markers."""
    text = open(supp, encoding="utf-8").read()
    if _block_re().search(text) is None:
        raise Refuse("V6_STATS markers not found: nothing written")
    want = block_text(J)
    open(supp, "w", encoding="utf-8").write(_block_re().sub(lambda mm: mm.group(1) + want + mm.group(3), text))
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    open(json_path, "w", encoding="utf-8").write(dumps(J))
    if rows_path:
        open(rows_path, "w", encoding="utf-8").write(rows_tex(J))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="diff the marked block and the JSON; exit 1 on drift")
    g.add_argument("--paste", action="store_true", help="rewrite the marked block and the JSON")
    ap.add_argument("--supp", default=E.SUPP, help="supplement file holding the block")
    ap.add_argument("--json", default=JSON_PATH)
    ap.add_argument("--rows", default=ROWS_PATH)
    a = ap.parse_args(argv)
    try:
        C = E.cells(E.load())
        wall = json.load(open(S.WALL))
        J = build(C, wall)
    except (E.Refuse, S.Refuse, Refuse) as e:
        print(f"REFUSE  {e}")
        return 1
    if a.check:
        bad = check_files(J, a.supp, a.json)
        for b in bad:
            print(f"XX {b}")
        print(f"--check: {'OK' if not bad else str(len(bad)) + ' item(s) differ'}")
        return 1 if bad else 0
    try:
        if a.paste:
            paste_files(J, a.supp, a.json, a.rows)
            print(f"pasted V6_STATS -> {os.path.basename(a.supp)}")
        else:
            os.makedirs(os.path.dirname(a.json), exist_ok=True)
            open(a.json, "w", encoding="utf-8").write(dumps(J))
            open(a.rows, "w", encoding="utf-8").write(rows_tex(J))
    except Refuse as e:
        print(f"REFUSE  {e}")
        return 1
    hs = J["holm_summary"]
    print(f"wrote {os.path.relpath(a.json, E.ROOT)}; Holm: final {hs['final']['holm_detected']} of {hs['final']['detected']}, "
          f"best {hs['best']['holm_detected']} of {hs['best']['detected']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
