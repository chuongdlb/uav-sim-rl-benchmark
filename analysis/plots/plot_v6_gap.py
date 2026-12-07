#!/usr/bin/env python3
"""F2: proximity headline versus episode-level completion, seed by seed, on S1, S2 and S3 (r73g: S5 left, its headline is
completion under the task reward).

    .venv/bin/python experiments/plot_v6_gap.py [--check]

pas (ProjectAirSim) is drawn under both algorithms (TD3 since 2026-10-21). S8 is left off: its Catch headline IS its completion predicate (emit_v6_tables asserts equality on every run), so it
would sit on the diagonal by construction. S4/S6/S7 are scored on completion itself (see F3).
--check: every (stack, algo, scenario) has five seeds; each plotted headline mean equals the table cell; the figure uses 8 pt
lettering only and carries no title; exit 1 otherwise.
Writes opendiscovery_ai/figures/headline_vs_completion.{pdf,png}.
"""
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figlib_v6 as L

SC = ["S1", "S2", "S3"]
NAME = dict(L.SCEN)
LABEL = {sc: L.SCEN_NAME[sc] for sc in SC}
HEAD = {"S1": "Reach", "S2": "Reach", "S3": "Track"}
NS = len(L.SIMS)
# included at 0.8 \\textwidth = 298 pt, so saved at that width (tight crop included): 8 pt prints at 8 pt or more
FIGSIZE = (3.9, 3.7)
ADJUST = dict(left=0.285, right=0.99, top=0.95, bottom=0.36)


def build(C):
    L.style()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharex=True, gridspec_kw={"wspace": 0.10})
    for ax, (al, aname) in zip(axes, L.ALGOS):
        mk = L.ALGO_MARKER[al]                                   # circle = PPO, square = TD3
        for i, sc in enumerate(SC):
            for j, (sim, _) in enumerate(L.SIMS):
                y = -(i * (NS + 1.2) + j)
                col = L.STACK_COLOR[sim]
                if (sim, sc, al, "final") not in C:             # a cell with no rows
                    continue
                ax.plot([0, 100], [y, y], color=L.GUIDE, lw=0.5, zorder=1)
                head = C[(sim, sc, al, "final")]
                comp = C[(sim, sc, al, "final", "compl")]
                for k in range(5):
                    yk = y + (k - 2) * 0.12
                    if abs(head[k] - comp[k]) > 1e-9:
                        ax.plot([head[k], comp[k]], [yk, yk], color=col, lw=L.LW_CONN, alpha=0.7, zorder=2)
                    ax.scatter(comp[k], yk, s=L.S_HOLLOW, marker=mk, facecolors="white", edgecolors=col, linewidths=0.6, zorder=3)
                    ax.scatter(head[k], yk, s=L.S_FILLED, marker=mk, color=col, zorder=4)
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(f"({'ab'[L.ALGOS.index((al, aname))]}) {aname}", loc="left")
        ax.set_xlabel("episodes, per seed (%)")
        ax.spines["left"].set_visible(False)
        ax.set_yticks([-(i * (NS + 1.2) + (NS - 1) / 2) for i in range(len(SC))])
        ax.set_yticklabels([f"{LABEL[s]}\n{HEAD[s]} / completion" for s in SC] if al == "ppo" else [])
        ax.tick_params(axis="y", length=0)
    L.legend_stacks_first(fig, [L.key_filled("proximity headline"), L.key_hollow("episode-level completion"), *L.key_algos()],
                          ncol=2, stack_ncol=3)
    fig.subplots_adjust(**ADJUST)
    return fig


def main(argv):
    C = L.cells()
    pend = L.pending()                     # ROTOR (2026-11-28): the pending TD3 cells have no rows and are not drawn
    bad = [f"{sim}_{sc}_{al}: {len(C.get((sim, sc, al, 'final'), []))} seeds" for sim, _ in L.SIMS for sc in SC
           for al, _ in L.ALGOS if len(C.get((sim, sc, al, "final"), [])) != (0 if (sim, sc, al) in pend else 5)]
    bad += L.check_means_against_summary({k: v for k, v in C.items() if len(k) == 4})
    # M1 (the PI 2026-11-14): a seed without a design-completion value (the shared-recipe IsaacLab PPO S3 seeds 4-5 until their re-score)
    # cannot be drawn; refuse, naming it, rather than fail inside the plot
    gap = [f"{sim}_{sc}_{al} seed {k + 1}" for sim, _ in L.SIMS for sc in SC for al, _ in L.ALGOS
           for k, v in enumerate(C.get((sim, sc, al, "final", "compl"), [])) if v is None]
    if gap:
        print("XX M1-PENDING: no design completion for " + ", ".join(gap) + " (re-score pending); the figure is not drawn")
        print("--check: FAIL" if "--check" in argv else "nothing written")
        return 1
    fig = build(C)
    bad += L.figure_problems(fig, "headline_vs_completion")
    plt.close(fig)
    if "--check" in argv:
        for b in bad:
            print("XX", b)
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(build(C), "headline_vs_completion")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
