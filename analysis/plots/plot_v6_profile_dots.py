#!/usr/bin/env python3
"""r97 alternative to the profile radar (the PI 2026-11-23: "show both versions"): the same six factors as plot_v6_profile.py, drawn as
a dot strip, one panel per stack (2026-11-28: energy bars, a grey 0-1 track filled to the value) (reviewer A r96 follow-up: small multiples, a dot at the value and a thin line back to 0, axis names once
at the left; the PI 2026-11-23: dot strip chosen, no script-recipe marks, the recipes are compared in RQ1/RQ2). Values come from plot_v6_profile.values() on tables/rubric.json, never typed here.

    .venv/bin/python experiments/plot_v6_profile_dots.py     # write opendiscovery_ai/figures/profile_dots.{pdf,png}
"""
import os
import sys

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402
import plot_v6_profile as P  # noqa: E402

NAME = "profile_dots"
LABELS = {"learned": "Tasks learned", "reliable": "Tasks reliable", "speed": "Training speed",
          "stability": "Checkpoint stability", "physics": "Physics modeled", "routes": "Deployment routes,\ndocumented"}


TRACK_H = 0.55            # bar height as a share of the row pitch (the PI 2026-11-28: "energy bars")


def _bar(ax, x0, x1, y, **kw):
    """A horizontal bar from x0 to x1 centred on y, with rounded ends (FancyBboxPatch, round box, no pad)."""
    from matplotlib.patches import FancyBboxPatch
    w = max(x1 - x0, 1e-9)
    r = min(TRACK_H / 2, w / 2)
    ax.add_patch(FancyBboxPatch((x0, y - TRACK_H / 2), w, TRACK_H, boxstyle=f"round,pad=0,rounding_size={r}",
                                mutation_aspect=1, **kw))


def build(V):
    """the PI 2026-11-28: each factor row is a grey track from 0 to 1 with the stack's colour filled from 0 to the value, like a progress
    bar; no dot, stem or value label. A value of 0 shows the grey track only; a pending value (None) shows a hatched, outlined empty track."""
    L.style()
    axes = [a for a, _ in P.AXES]
    n = len(P.STACKS)
    fig = plt.figure(figsize=(5.15, 2.35))
    left, right, gap = 0.215, 0.985, 0.018
    w = (right - left - gap * (n - 1)) / n
    ys = list(range(len(axes)))[::-1]
    for i, s in enumerate(P.STACKS):
        ax = fig.add_axes([left + i * (w + gap), 0.13, w, 0.75])
        c = L.STACK_COLOR[s]
        for a, y in zip(axes, ys):
            v = V["stacks"][s].get(a)
            if v is None:
                _bar(ax, 0.0, 1.0, y, facecolor="none", edgecolor=L.FLOOR, hatch="////", lw=0.5, zorder=1, gid=f"pending|{s}|{a}")
                continue
            _bar(ax, 0.0, 1.0, y, facecolor=L.GUIDE, edgecolor="none", zorder=1, gid=f"track|{s}|{a}")
            if v > 0:
                _bar(ax, 0.0, float(v), y, facecolor=c, edgecolor="none", zorder=2, gid=f"fill|{s}|{a}")
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.6, len(axes) - 0.4)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", ".5", "1"])
        ax.set_yticks(ys)
        ax.set_yticklabels([LABELS[a] for a in axes] if i == 0 else [], linespacing=0.95)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_title(P.NAMES[s], pad=3)
    return fig


def main():
    fig = build(P.load())
    bad = L.lettering_problems(fig)
    if bad:
        print("XX lettering:", bad)
        return 1
    L.save(fig, NAME)
    print("wrote", NAME)
    return 0


if __name__ == "__main__":
    sys.exit(main())
