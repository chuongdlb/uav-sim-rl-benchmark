#!/usr/bin/env python3
"""Main-article figure (the PI 2026-12-01, option B): PPO learning curves per scenario, scored on each scenario's matrix headline.

    .venv/bin/python experiments/plot_v6_se_scen.py [--check]

Eight panels, S1-S8. In each, one line per stack: the mean over the five seeds of the headline at 0.5, 1, 2, 3.5 and 5 M transitions
(the sample-efficiency ladder, analysis/inputs/tables/se_rotor.json, built by analysis/inputs/se/build_se_rotor.py); no seed band
(the seeds are mostly bimodal). The 5 M point is the matrix's own final checkpoint (emit_v6_tables.load, the matrix kind of the
scenario), so the right end of every line is the cell of Figure matrix_mean. Where the ladder admitted fewer than five runs
(ProjectAirSim S8, four), the 0.5-3.5 M points are the mean of the admitted runs and the 5 M point is the mean of all five finals.
PPO only: the TD3 ladder is not complete for Flightmare and ProjectAirSim.
--check: every plotted point equals the ladder or the matrix, every ladder run's 5 M point equals its matrix final, each panel has the five
stacks, 8 pt lettering, no title; exit 1 otherwise. Writes opendiscovery_ai/figures/se_scen.{pdf,png}.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402

NAME = "se_scen"
ROTOR = os.path.join(L.ROOT, "analysis", "inputs", "tables", "se_rotor.json")
LADDER = ("500000", "1000000", "2000000", "3500000", "5000000")
SCEN = tuple(f"S{i}" for i in range(1, 9))
SCEN_NAME = {"S1": "Waypoint", "S2": "Random waypoint", "S3": "Figure-8", "S4": "Gates", "S5": "Obstacles", "S6": "Obstacle gates",
             "S7": "Maze", "S8": "Pursuit"}
SHAPE = {"gpb": "o", "cf": "^", "fm": "D", "il": "v", "pas": "p"}       # as the final-versus-best figure


def matrix_finals():
    """{(sim, scenario): [five final headlines, seeds 1-5]} for PPO, read through emit_v6_tables."""
    v6 = os.path.join(L.ROOT, "analysis", "inputs")
    if v6 not in sys.path:
        sys.path.insert(0, v6)
    import emit_v6_tables as E
    rows = E.load(E.default_sources())
    out = {}
    for sim, _ in L.SIMS:
        for sc in SCEN:
            c = rows.get((E.MATRIX_KIND[sc], "final", sim, sc, "ppo"))
            if c is None:
                raise SystemExit(f"matrix cell {sim} {sc} ppo missing")
            out[(sim, sc)] = [float(c[str(s)]["head"]) for s in (1, 2, 3, 4, 5)]
    return out


def data(rotor=None, mm=None):
    """{(sim, scenario): (x in M, mean, lo, hi, n_ladder)} and a list of problems."""
    rotor = rotor if rotor is not None else json.load(open(ROTOR, encoding="utf-8"))
    mm = mm if mm is not None else matrix_finals()
    runs = {}
    for r in rotor["per_run"]:
        if r["algo"] == "ppo" and r["sim"] in dict(L.SIMS):
            runs.setdefault((r["sim"], r["scenario"]), []).append(r)
    out, bad = {}, []
    for sim, _ in L.SIMS:
        for sc in SCEN:
            rs = runs.get((sim, sc), [])
            if not rs:
                bad.append(f"{sim} {sc}: no ladder runs")
                continue
            fin = mm[(sim, sc)]
            for r in rs:
                v = r["points"].get("5000000")
                if v is not None and abs(v - fin[int(r["seed"]) - 1]) > 1e-9:
                    bad.append(f"{sim} {sc} seed {r['seed']}: ladder 5 M {v} != matrix final {fin[int(r['seed']) - 1]}")
            mean, lo, hi = [], [], []
            for st in LADDER[:-1]:
                v = [r["points"][st] for r in rs if r["points"].get(st) is not None]
                mean.append(sum(v) / len(v))
                lo.append(min(v))
                hi.append(max(v))
            mean.append(sum(fin) / 5)
            lo.append(min(fin))
            hi.append(max(fin))
            out[(sim, sc)] = ([int(s) / 1e6 for s in LADDER], mean, lo, hi, len(rs))
    return out, bad


def build(D):
    L.style()
    fig, axes = plt.subplots(2, 4, figsize=(5.08, 3.5), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08, "hspace": 0.32})
    for ax, sc in zip(axes.flat, SCEN):
        for sim, _ in L.SIMS:
            if (sim, sc) not in D:
                continue
            x, m, lo, hi, _ = D[(sim, sc)]
            col = L.STACK_COLOR[sim]
            # no seed band: most cells are bimodal (seeds at 0 or 100), so a range spans the axis and hides the means;
            # the seeds of the 5 M point are the k/5 of the matrix figure, and every seed is in the Online Resource
            ln, = ax.plot(x, m, color=col, marker=SHAPE[sim], markersize=3.0, lw=1.0, clip_on=False, zorder=3)
            ln.set_gid(f"curve|{sim}|{sc}")
        ax.axhline(50, color=L.GUIDE, lw=0.5, zorder=0)
        ax.set_xlim(0, 5.2)
        ax.set_ylim(0, 100)
        ax.set_xticks([0.5, 1, 2, 3.5, 5])
        ax.set_xticklabels(["", "1", "2", "3.5", "5"])          # 0.5 unlabelled: it would touch the 1
        ax.set_yticks([0, 50, 100])
        ax.set_title(f"{sc} {SCEN_NAME[sc]}", loc="left")
    for ax in axes[1]:
        ax.set_xlabel("transitions (M)")
    for ax in axes[:, 0]:
        ax.set_ylabel("headline (%)")
    keys = [Line2D([], [], color=L.STACK_COLOR[s], marker=SHAPE[s], markersize=3.5, lw=1.0, label=n) for s, n in L.SIMS]
    fig.legend(handles=keys, loc="lower center", ncol=len(keys), handlelength=1.6, columnspacing=0.9, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.93, bottom=0.22)
    return fig


def check_figure(fig, D):
    bad = []
    drawn = {}
    for ax in fig.axes:
        for ln in ax.get_lines():
            g = ln.get_gid() or ""
            if g.startswith("curve|"):
                _, sim, sc = g.split("|")
                drawn[(sim, sc)] = (np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float))
    if set(drawn) != set(D):
        bad.append(f"lines {sorted(set(D) ^ set(drawn))} differ from the data")
    for k, (x, m, lo, hi, _) in D.items():
        if k in drawn and (not np.allclose(drawn[k][0], x) or not np.allclose(drawn[k][1], m, atol=1e-12)):
            bad.append(f"{k}: plotted {list(drawn[k][1])} != {m}")
        if any(not (a - 1e-9 <= b <= c + 1e-9) for a, b, c in zip(lo, m, hi)):
            bad.append(f"{k}: mean outside its band")
    for sc in SCEN:
        if sum(1 for s, _ in L.SIMS if (s, sc) in drawn) != len(L.SIMS):
            bad.append(f"{sc}: not every stack is drawn")
    return bad


NAMES = dict(L.SIMS)


def _and(xs):
    return xs[0] if len(xs) == 1 else (f"{xs[0]} and {xs[1]}" if len(xs) == 2 else ", ".join(xs[:-1]) + ", and " + xs[-1])


def text_fragments(D):
    """The sentences of the main article's budget paragraph that read this figure (r17b), derived from the data."""
    n35 = sum(abs(m[3] - m[4]) <= 5 for (_, m, *_r) in D.values())
    n2 = sum(abs(m[2] - m[4]) <= 5 for (_, m, *_r) in D.values())
    order = {s: i for i, (s, _) in enumerate(L.SIMS)}
    key = lambda k: (order[k[0]], k[1])
    rise = sorted((k for k, (_, m, *_r) in D.items() if m[4] - m[3] > 5), key=key)
    fall = sorted((k for k, (_, m, *_r) in D.items() if m[3] - m[4] > 5), key=key)
    # r17b (reviewer W1): a cell that peaked earlier and lost more than 10 points, not already in the last-step fall
    peak = sorted((k for k, (_, m, *_r) in D.items() if max(m) - m[4] > 10 and k not in fall), key=key)
    zero3 = sorted((k for k, (_, m, *_r) in D.items() if k[1] == "S3" and m[4] == 0.0), key=key)
    def grouped(ks):
        by = {}
        for s, sc in ks:
            by.setdefault(s, []).append(sc)
        return _and([f"{NAMES[s]} {_and(v)}" for s, v in by.items()])
    def h(x):
        return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.1f}"
    def pair(a, b):      # one decimal for both when either has one, as the text writes "47.4 to 42.0"
        whole = abs(a - round(a)) < 1e-9 and abs(b - round(b)) < 1e-9
        return f"{a:.0f} to {b:.0f}" if whole else f"{a:.1f} to {b:.1f}"
    W = ['no', 'one', 'two', 'three', 'four', 'five', 'six']
    pk = []
    for s, sc in peak:
        m = D[(s, sc)][1]
        at = [lab for lab, v in zip(("0.5", "1", "2", "3.5"), m[:4]) if v == max(m)]
        pk.append(f"{NAMES[s]} {sc} fell from {h(max(m))} at {_and(at)}\\,M to {h(m[4])}")
    out = [f"Of the {len(D)} PPO cells, {n35} are within 5 points of their 5\\,M mean at 3.5\\,M and {n2} already at 2\\,M.",
           f"Over the last 1.5\\,M transitions {W[len(rise)]} still rise by more than 5 points, {grouped(rise)}, and {W[len(fall)]} fall by more "
           "than 5, " + _and([f"{NAMES[s]} {sc} from {pair(D[(s, sc)][1][3], D[(s, sc)][1][4])}" for s, sc in fall]) + "; " + _and(pk) + ".",
           f"On S3, {_and([NAMES[s] for s, _ in zero3])} are still at 0 at 5\\,M."]
    return out


def text_problems(D):
    main_tex = open(os.path.join(L.ROOT, "opendiscovery_ai", "main.tex"), encoding="utf-8").read()
    if "figures/se_scen.pdf" not in main_tex:
        return []
    flat = " ".join(main_tex.split())
    return [f"main.tex lacks: {f}" for f in text_fragments(D) if f not in flat]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    D, bad = data()
    fig = build(D)
    bad += check_figure(fig, D) + L.figure_problems(fig, NAME) + text_problems(D)
    if a.check:
        plt.close(fig)
        for b in bad:
            print("XX", b)
        print(f"{len(D)} curves; --check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(fig, NAME)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
