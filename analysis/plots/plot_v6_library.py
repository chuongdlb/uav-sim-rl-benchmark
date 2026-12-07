#!/usr/bin/env python3
"""F4: the learning library on IsaacLab: SB3, RSL-RL, skrl, rl-games, each library's own defaults, PPO, seeds 1-5.

    .venv/bin/python experiments/plot_v6_library.py [--check]

Reads analysis/inputs/tables/figure_inputs/library_per_seed.csv only. NOT part of the 64-cell matrix: the caption says each
library runs its own algorithm defaults, not the harmonized settings. Final filled, best hollow. 8 pt lettering only, no
title or caption inside the figure.
--check: 4 libraries x 8 scenarios x 2 rules x 5 seeds; the SB3 rows equal the IsaacLab PPO cells of the matrix table; the
libraries' purple steps stay distinguishable; the figure uses 8 pt lettering only; exit 1 on failure.
Writes opendiscovery_ai/figures/library_study.{pdf,png}.
"""
import json
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figlib_v6 as L

PITCH = 4.6     # vertical units per scenario block: four library lanes plus a gap


def table():
    out = {}
    for r in L.read("library_per_seed.csv"):
        out.setdefault((r["library"], r["scenario"], r["rule"]), {})[r["seed"]] = float(r["value"])
    return out


def problems(T):
    bad = []
    for lib, *_ in L.LIB:
        for sc, _ in L.SCEN:
            for rule in ("final", "best"):
                if sorted(T.get((lib, sc, rule), {})) != L.SEEDS:
                    bad.append(f"{lib} {sc} {rule}: seeds {sorted(T.get((lib, sc, rule), {}))}")
    S = json.load(open(L.SUMMARY))["cells"]
    for sc, _ in L.SCEN:
        for rule in ("final", "best"):
            v = T.get(("sb3", sc, rule))
            if v:
                # M1: the SB3 library rows are the script-default recipe, kept under il_ppo_script_cells when the matrix holds the control
                SS = json.load(open(L.SUMMARY)).get("il_ppo_script_cells", S)
                want = SS[f"il_{sc}_ppo"][rule]["head"][0]
                if want is None or abs(np.mean(list(v.values())) - want) > 1e-6:
                    bad.append(f"sb3 {sc} {rule}: figure {np.mean(list(v.values())):.3f} != matrix table {want}")
    de = L.cvd_min_delta_e([c for *_, c in L.LIB])
    if de < 12:
        bad.append(f"library purple steps min dE {de:.1f} < 12")
    if L.LIB[0][3] != L.STACK_COLOR["il"]:
        bad.append("the SB3 library colour is not the IsaacLab matrix colour")
    if any(mk == "s" for _, _, mk, _ in L.LIB):
        bad.append("a library uses the square marker (TD3's)")
    return bad


def build(T):
    """Two columns of four scenarios (S1-S4 left, S5-S8 right) so the figure takes about half the height of one column."""
    L.style()
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.9))
    for half, ax in enumerate(axes):
        scen = L.SCEN[4 * half:4 * half + 4]
        for i, (sc, name) in enumerate(scen):
            if sc in L.COURSE:
                ax.axhspan(-(i * PITCH + 3) - 0.6, -(i * PITCH) + 0.6, color=L.STRIPE, lw=0, zorder=0)
            for j, (lib, lname, mk, col) in enumerate(L.LIB):
                y = -(i * PITCH + j)
                ax.plot([0, 100], [y, y], color=L.GUIDE, lw=0.5, zorder=1)
                fin = [T[(lib, sc, "final")][s] for s in L.SEEDS]
                best = [T[(lib, sc, "best")][s] for s in L.SEEDS]
                for k in range(5):
                    yk = y + (k - 2) * 0.11
                    if abs(fin[k] - best[k]) > 1e-9:
                        ax.plot([fin[k], best[k]], [yk, yk], color=col, lw=L.LW_CONN, alpha=0.7, zorder=2)
                    ax.scatter(best[k], yk, s=L.S_HOLLOW, marker=mk, facecolors="white", edgecolors=col, linewidths=0.6, zorder=3)
                    ax.scatter(fin[k], yk, s=L.S_FILLED, marker=mk, color=col, zorder=4)
                ax.plot([np.mean(fin)] * 2, [y - 0.4, y + 0.4], color="black", lw=L.LW_MEAN, zorder=2.8)   # under the dots
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel("episodes, per seed (%)")
        ax.set_yticks([-(i * PITCH + 1.5) for i in range(len(scen))])
        ax.set_yticklabels([n for _, n in scen])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    libs = [Line2D([], [], marker=mk, ls="", color=col, markersize=4, label=n) for _, n, mk, col in L.LIB]
    keys = [L.key_filled("final checkpoint"), L.key_hollow("best checkpoint"), Line2D([], [], color="black", lw=L.LW_MEAN, label="mean (final)")]
    L.legend_rows(fig, [libs, keys], ncol=4)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.99, bottom=0.33, wspace=0.95)   # the right half's two-line labels clear the left axes
    return fig


def main(argv):
    T = table()
    bad = problems(T)
    if not bad:
        fig = build(T)
        bad += L.figure_problems(fig, "library_study")
        plt.close(fig)
    if "--check" in argv:
        for b in bad:
            print("XX", b)
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(build(T), "library_study")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
