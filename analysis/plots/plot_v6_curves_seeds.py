#!/usr/bin/env python3
"""Per-seed learning curves (never an average): the curated subset for the main text and every cell for the supplement.

    .venv/bin/python experiments/plot_v6_curves_seeds.py [--all] [--check]

Reads analysis/inputs/tables/figure_inputs/curves_per_seed.npz only (built by build_curves_input.py), raw reward. CPU stacks
plot the periodic deterministic evaluation return, IsaacLab the training rolling mean, and each panel's axis says which.
All lettering is one 8 pt size and no figure carries a title or caption.
Default: four panels in the main text, five seed lines each, chosen to show what the final-checkpoint matrix cannot:
(a) CrazyFlow S1 PPO, brief return peaks (raw single evaluations of 5100, 8400 and 8500 in three seeds, smoothed to 3500
and 7600 in the plotted curves) against late values of 300 to 600, so the best-return checkpoint is not the final policy;
(b) IsaacLab S1 PPO, two seeds leave the flat basin (final training returns 344 and 5770 raw, more than ten times apart, so
the axis is symmetric logarithmic) and three stay at about -48; (c) gym-pybullet S4 PPO, one seed falling from about 2500 to
-800 near the end of training, which is how the best checkpoint can differ from the final one; (d) Flightmare S3 TD3, every
seed converging. The curves are smoothed with a 5% moving average (plot_v6_curves.smooth).
--all: the supplement figures, one per stack and algorithm (10 figures with ProjectAirSim; the curves are the runs of record of resultsV4, see build_curves_input.py), each a 4 x 2 grid of the eight scenarios with five
seed lines per panel.
--check: the file holds all 400 curves, each has a finite point, the figures use 8 pt lettering only and print between 8 and 12 pt at their included width; exit 1 otherwise.
Writes opendiscovery_ai/figures/curves_subset.{pdf,png}, or curves_<stack>_<algo>.{pdf,png} with --all.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

import figlib_v6 as L

FILE = os.path.join(L.IN, "curves_per_seed.npz")
SUBSET = [("cf", "S1", "ppo", "(a) CrazyFlow S1 PPO", False), ("il", "S1", "ppo", "(b) IsaacLab S1 PPO", True),
          ("gpb", "S4", "ppo", "(c) gym-pybullet S4 PPO", False), ("fm", "S3", "td3", "(d) Flightmare S3 TD3", False)]
SHADE = [-0.45, -0.22, 0.0, 0.18, 0.34]   # darken (<0) or lighten (>0) the stack hue; seed identity does not matter


def seed_colors(sim):
    """Five lightness steps of the stack's own hue, so a seed line never borrows another stack's colour."""
    base = np.array([int(L.STACK_COLOR[sim][i:i + 2], 16) for i in (1, 3, 5)], float) / 255
    out = []
    for t in SHADE:
        c = base * (1 + t) if t < 0 else base + (1 - base) * t
        out.append(tuple(np.clip(c, 0, 1)))
    return out


def curves(Z, sim, sc, al):
    return [Z[f"{sim}_{sc}_{al}_s{s}"] for s in L.SEEDS]


def panel(ax, Z, sim, sc, al, title, symlog=False):
    g = Z["grid"] / 1e6
    cols = seed_colors(sim)
    for k, y in enumerate(curves(Z, sim, sc, al)):
        ax.plot(g, y, color=cols[k], lw=0.8, alpha=0.95)
    if symlog:
        ax.set_yscale("symlog", linthresh=100)
    ax.set_xlim(0, 5)
    ax.set_title(title, loc="left")
    ax.grid(alpha=0.25, lw=0.4)


def basis(Z, sim):
    return "training return" if str(Z[f"basis_{sim}"]) == "train" else "evaluation return"


def problems(Z):
    bad = []
    names = [f"{s}_{sc}_{a}_s{k}" for s, _ in L.SIMS for sc, _ in L.SCEN for a, _ in L.ALGOS for k in L.SEEDS]
    miss = [n for n in names if n not in Z.files]
    bad += [f"missing curve {n}" for n in miss[:5]]
    for n in names:
        if n in Z.files and not np.isfinite(Z[n]).any():
            bad.append(f"{n}: no finite point")
    return bad


def build_subset(Z):
    L.style()
    fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.2))
    for ax, (sim, sc, al, title, symlog) in zip(axes.flat, SUBSET):
        panel(ax, Z, sim, sc, al, title, symlog)
        ax.set_ylabel(basis(Z, sim))
    for ax in axes[1]:
        ax.set_xlabel("environment transitions (M)")
    fig.tight_layout()
    return fig


def build_stack(Z, sim, al):
    L.style()
    fig, axes = plt.subplots(4, 2, figsize=(5.0, 6.9))
    for n, (sc, _) in enumerate(L.SCEN):
        ax = axes[n // 2, n % 2]
        panel(ax, Z, sim, sc, al, L.SCEN_SHORT[sc])
        if n % 2 == 0:
            ax.set_ylabel(basis(Z, sim))
        if n // 2 == 3:
            ax.set_xlabel("environment transitions (M)")
    fig.tight_layout()
    return fig


def main(argv):
    Z = np.load(FILE)
    bad = problems(Z)
    if not bad:
        figs = [(build_subset(Z), "curves_subset")] + [(build_stack(Z, sim, al), f"curves_{sim}_{al}")
                                                       for sim, _ in L.SIMS for al, _ in L.ALGOS]
        for fig, name in figs:
            bad += L.figure_problems(fig, name)
            plt.close(fig)
    if "--check" in argv:
        for b in bad:
            print("XX", b)
        print("--check:", "FAIL" if bad else "OK (400 curves, all finite somewhere, 8 pt lettering)")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    if "--all" in argv:
        for sim, _ in L.SIMS:
            for al, _ in L.ALGOS:
                L.save(build_stack(Z, sim, al), f"curves_{sim}_{al}")
        return 0
    L.save(build_subset(Z), "curves_subset")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
