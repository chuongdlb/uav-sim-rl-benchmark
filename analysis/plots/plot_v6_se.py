#!/usr/bin/env python3
"""Supplement figure: mean success at the five checkpoints of the sample-efficiency ladder, per stack, PPO and TD3 apart.

    .venv/bin/python experiments/plot_v6_se.py [--check] [--se analysis/inputs/tables/se.json]

Reads analysis/inputs/tables/se.json (analysis/inputs/se/build_se.py); since r10 the rows are rebuilt from tables/se_rotor.json (see DEFAULT_ROTOR) and every row's 5 M point is checked against the matrix's own final mean. Each line is one stack's "curve": the mean, over its
8 scenarios x 5 seeds, of the success at 0.5, 1, 2, 3.5 and 5 M transitions, on each scenario's matrix headline (5 M is the
matrix's final value). Only the stacks se.json holds are drawn (gym-pybullet, CrazyFlow, Flightmare; IsaacLab PPO from se_il.json); the order and colors are
the paper's. The rubric figure quotes the interquartile mean of per-run SE instead, so the two need not agree.
--check: every plotted point equals se.json's curve mean, every line has the five ladder points, each panel holds every stack
of se.json, the figure uses 8 pt lettering only and carries no title; exit 1 otherwise.
Writes opendiscovery_ai/figures/se_curves.{pdf,png}.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402

NAME = "se_curves"
DEFAULT_SE = os.path.join(L.ROOT, "analysis", "inputs", "tables", "se.json")
# r76: the evaluation-only bundle's analyzer (analysis/inputs/h3an/out_r4/se.json) holds the 40 runs per stack and algorithm with
# the task-reward S5/S7/S8 ladder; its "aggregate" replaces se.json's by_stack_algo, as rubric_v6.se_with_h3 does for the rubric
DEFAULT_H3_SE = os.path.join(L.ROOT, "analysis", "inputs", "h3an", "out_r9", "se.json")
# round 2 (2026-11-14): IsaacLab PPO from se_il.json (analysis/inputs/se/build_se_il.py), merged as rubric_v6.se_with_il does
DEFAULT_IL_SE = os.path.join(L.ROOT, "analysis", "inputs", "tables", "se_il.json")
# r10 (2026-11-30): the rotor-level matrix. se_rotor.json (analysis/inputs/se/build_se_rotor.py) holds every run of the rotor-level rows, with the five
# ladder points per run; the curve of a row is the mean of its runs at each point. Rows drawn: gym-pybullet, CrazyFlow, IsaacLab and ProjectAirSim (PPO) and the
# first three plus IsaacLab (TD3), and Flightmare from the h3 aggregate (fm_td3 is not in se_rotor.json). The 5 M point of every row must equal the
# matrix's own final mean (emit_v6_tables.load, the matrix kind of each scenario); on ProjectAirSim PPO, whose ladder admitted 39 of the 40 runs, the
# 5 M point is the mean of all 40 matrix finals and the other four points are the means of the 39 admitted runs.
DEFAULT_ROTOR = os.path.join(L.ROOT, "analysis", "inputs", "tables", "se_rotor.json")
LADDER = ("500000", "1000000", "2000000", "3500000", "5000000")
ROTOR_ROWS = ("gpb_ppo", "gpb_td3", "cf_ppo", "cf_td3", "fm_ppo", "il_ppo", "il_td3", "pas_ppo")


def matrix_final_means():
    """{(sim, algo): (mean of the 40 final headlines of the matrix, n)} for every row the matrix fills, read through emit_v6_tables."""
    v6 = os.path.join(L.ROOT, "analysis", "inputs")
    if v6 not in sys.path:
        sys.path.insert(0, v6)
    import emit_v6_tables as E
    rows = E.load(E.default_sources())
    out = {}
    for sim in ("gpb", "cf", "fm", "il", "pas"):
        for algo in ("ppo", "td3"):
            vals = []
            for sc in (f"S{i}" for i in range(1, 9)):
                c = rows.get((E.MATRIX_KIND[sc], "final", sim, sc, algo))
                if c is None:
                    vals = None
                    break
                vals += [float(c[str(s)]["head"]) for s in (1, 2, 3, 4, 5)]
            if vals:
                out[(sim, algo)] = (sum(vals) / len(vals), len(vals))
    return out


def rotor_se(se, rotor, mm):
    """se with by_stack_algo rebuilt from se_rotor.json (rows ROTOR_ROWS) and, for fm_td3, the h3 aggregate already in se. Refuses on a 5 M point that differs from the matrix."""
    steps = list(LADDER)
    by = {}
    runs = {}
    for r in rotor["per_run"]:
        runs.setdefault(f"{r['sim']}_{r['algo']}", []).append(r)
    for key in ROTOR_ROWS:
        rs = runs[key]
        curve = {}
        for st in steps:
            v = [r["points"][st] for r in rs if st in r["points"]]
            curve[st] = {"mean": sum(v) / len(v), "n": len(v)}
        sim, algo = key.split("_")
        m, n = mm[(sim, algo)]
        if abs(curve["5000000"]["mean"] - m) > 1e-9:
            if len(rs) < n:        # runs left out of the ladder: the 5 M point is the matrix's own final mean over all its runs
                curve["5000000"] = {"mean": m, "n": n}
            else:
                raise SystemExit(f"{key}: the 5 M point {curve['5000000']['mean']} is not the matrix mean {m}")
        by[key] = {"curve": curve, "n_runs": len(rs)}
    by["fm_td3"] = se["by_stack_algo"]["fm_td3"]
    m, _ = mm[("fm", "td3")]
    if abs(by["fm_td3"]["curve"]["5000000"]["mean"] - m) > 1e-9:
        raise SystemExit(f"fm_td3: the 5 M point {by['fm_td3']['curve']['5000000']['mean']} is not the matrix mean {m}")
    return dict(se, by_stack_algo=by)


def curves(se):
    """{(sim, algo): ([steps], [means])} in paper stack order, for every stack-algorithm se.json holds."""
    steps = [int(s) for s in se["ladder"]]
    out = {}
    for sim, _ in L.SIMS:
        for algo, _ in L.ALGOS:
            a = se["by_stack_algo"].get(f"{sim}_{algo}")
            if a is None:
                continue
            out[(sim, algo)] = (steps, [a["curve"][str(s)]["mean"] for s in steps])
    return out


def build(se):
    L.style()
    C = curves(se)
    sims = [(s, n) for s, n in L.SIMS if any(k[0] == s for k in C)]
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.35), sharey=True, gridspec_kw={"wspace": 0.08})
    for i, (ax, (algo, aname)) in enumerate(zip(axes, L.ALGOS)):
        for sim, _ in sims:
            if (sim, algo) not in C:
                continue
            x, y = C[(sim, algo)]
            ln, = ax.plot([v / 1e6 for v in x], y, color=L.STACK_COLOR[sim], marker=L.ALGO_MARKER[algo], markersize=3.2,
                          lw=1.0, clip_on=False)
            ln.set_gid(f"curve|{sim}|{algo}")
        ax.set_xlim(0, 5.2)
        ax.set_ylim(0, 100)
        ax.set_xticks([0.5, 1, 2, 3.5, 5])
        ax.set_xticklabels(["0.5", "1", "2", "3.5", "5"])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.axhline(50, color=L.GUIDE, lw=0.5, zorder=0)
        ax.set_title(f"({'ab'[i]}) {aname}", loc="left")
        ax.set_xlabel("transitions (M)")
        if i == 0:
            ax.set_ylabel("mean success (%)")
    fig.legend(handles=L.key_stacks(sims), loc="lower center", ncol=len(sims), handlelength=1.3, columnspacing=1.4,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.3)
    return fig


def check_figure(fig, se, mm=None):
    bad = []
    C = curves(se)
    drawn = {}
    for ax in fig.axes:
        for ln in ax.get_lines():
            g = ln.get_gid() or ""
            if g.startswith("curve|"):
                _, sim, algo = g.split("|")
                drawn[(sim, algo)] = (list(ln.get_xdata()), list(ln.get_ydata()))
    if set(drawn) != set(C):
        bad.append(f"lines {sorted(drawn)} != se.json {sorted(C)}")
    if mm is not None:
        for (sim, algo), (x, y) in C.items():
            if (sim, algo) in mm and abs(y[-1] - mm[(sim, algo)][0]) > 1e-9:
                bad.append(f"{sim} {algo}: the 5 M point {y[-1]} is not the matrix mean {mm[(sim, algo)][0]}")
    for k, (x, y) in C.items():
        if k not in drawn:
            continue
        dx, dy = drawn[k]
        if len(dy) != 5 or len(x) != 5:
            bad.append(f"{k}: {len(dy)} points, want 5")
        if not np.allclose(dx, [v / 1e6 for v in x]) or not np.allclose(dy, y, atol=1e-12):
            bad.append(f"{k}: plotted {dy} != se.json {y}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--se", default=DEFAULT_SE)
    ap.add_argument("--h3-se", default=DEFAULT_H3_SE, help="H3 se.json whose aggregate replaces by_stack_algo ('': off)")
    ap.add_argument("--il-se", default=DEFAULT_IL_SE, help="se_il.json whose il_ppo entry is added ('': off)")
    ap.add_argument("--se-rotor", default=DEFAULT_ROTOR, help="se_rotor.json: rebuild every row from the rotor-level runs; used with the default --se only ('': off)")
    a = ap.parse_args(argv)
    se = json.load(open(a.se, encoding="utf-8"))
    if a.h3_se and os.path.exists(a.h3_se):
        se = dict(se, by_stack_algo=json.load(open(a.h3_se, encoding="utf-8"))["aggregate"])
    if a.il_se and os.path.exists(a.il_se):
        se = dict(se, by_stack_algo=dict(se["by_stack_algo"], il_ppo=json.load(open(a.il_se, encoding="utf-8"))["by_stack_algo"]["il_ppo"]))
    mm = None
    if a.se_rotor and a.se == DEFAULT_SE and os.path.exists(a.se_rotor):
        mm = matrix_final_means()
        se = rotor_se(se, json.load(open(a.se_rotor, encoding="utf-8")), mm)
    fig = build(se)
    bad = check_figure(fig, se, mm) + L.figure_problems(fig, NAME)
    if a.check:
        plt.close(fig)
        for b in bad:
            print("XX", b)
        print(f"{len(curves(se))} curves; --check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(fig, NAME)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
