#!/usr/bin/env python3
"""F5: training cost per stack and algorithm. (a) median wall-clock hours (dot), range (line), log axis; (b) cost against
attainment: median hours per run (log) against the scenarios attained (some seed at least 50 at the final checkpoint), the
counts of the orderings table's profile (emit_v6_scoring.profile / profile_pas, so the panel and the table cannot differ).
Panel (b) labels every point with its stack and algorithm (small manual offsets, OFFS) because colour and marker alone made
the ten points hard to tell apart. The two panels are stacked (the labels need the width) and the figure is set at 0.8
textwidth, so the cropped PDF stays <= 297.6 pt wide and the 8 pt lettering prints at 8-12 pt.

    .venv/bin/python experiments/plot_v6_cost.py [--check]

Reads analysis/inputs/tables/walltime.json (written by walltime_v6.py). No outcome is plotted. pas (ProjectAirSim) has PPO and
TD3 rows (TD3 since 2026-10-21) and no steps/s (its meta.json files are not local); the TD3/PPO ratio is for the four stacks. 8 pt lettering only, no title
or caption inside the figure (the dot is the median and the line the range: the caption says so).
--check: all ten (stack, algo) entries present, medians inside their ranges, the throughput table rows (wherever they
sit, main.tex or supplementary.tex) equal walltime.json to the printed precision, and the TD3/PPO ratio of the medians per
stack printed; panel (b) carries exactly one label per point, no two labels overlap and no label covers a point; exit 1 on
any failure.
Writes opendiscovery_ai/figures/training_cost.{pdf,png}.
"""
import json
import os
from decimal import ROUND_HALF_UP, Decimal
import re
import sys

import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
from matplotlib.lines import Line2D

import figlib_v6 as L

sys.path.insert(0, os.path.join(L.ROOT, "analysis"))
import emit_v6_scoring as SC  # noqa: E402
import emit_v6_tables as ET  # noqa: E402

WALL = os.path.join(L.ROOT, "analysis", "inputs", "tables", "walltime.json")


def load():
    return json.load(open(WALL))


def problems(W):
    bad = []
    for sim, _ in L.SIMS:
        for al, _ in L.ALGOS:
            e = W.get(f"{sim}_{al}")
            if e is None:
                bad.append(f"missing {sim}_{al}")
            elif not (e["min_h"] <= e["median_h"] <= e["max_h"]):
                bad.append(f"{sim}_{al}: median outside range")
    return bad


ROW = re.compile(r"^(IsaacLab|Flightmare|gym-pybullet|CrazyFlow)\s*&\s*(PPO|TD3)\s*&\s*\$([\d.]+)\$\s*&\s*\$([\d.]+)\$--\$([\d.]+)\$"
                 r"\s*&\s*\$([\d{},]+)\$", re.M)
NAME = {"gym-pybullet": "gpb", "CrazyFlow": "cf", "Flightmare": "fm", "IsaacLab": "il"}


def per_s(v):
    """Transitions/s as whole numbers with thousands separators, rounded half up like the rubric figure (320.5 -> 321;
    format() rounds half to even and gave 320)."""
    return f"{int(Decimal(repr(float(v))).quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}"


def table_problems(W, tex):
    """The throughput table's rows against walltime.json (median, min, max to 2 decimals, steps/s with thousands)."""
    bad, seen = [], 0
    for m in ROW.finditer(tex):
        e = W[f"{NAME[m[1]]}_{m[2].lower()}"]
        seen += 1
        want = (f"{e['median_h']:.2f}", f"{e['min_h']:.2f}", f"{e['max_h']:.2f}",
                per_s(e['median_steps_per_s']).replace(",", "{,}"))
        if want != (m[3], m[4], m[5], m[6]):
            bad.append(f"throughput table {m[1]} {m[2]}: text {(m[3], m[4], m[5], m[6])} != walltime.json {want}")
    if seen != 8:
        bad.append(f"throughput table: {seen} rows found in main.tex + supplementary.tex, want 8")
    return bad


def ratios(W):
    return {sim: W[f"{sim}_td3"]["median_h"] / W[f"{sim}_ppo"]["median_h"] for sim, _ in L.SIMS4}


def attainment(W):
    """[(sim, algo, scenarios attained, scored scenarios, median hours)] from the same profile the orderings table prints."""
    C = ET.cells(ET.load())
    P = SC.profile(C, W)
    out = [(s, al, P[(s, al)][0], 8, P[(s, al)][3]) for s, _ in L.SIMS4 for al, _ in L.ALGOS]
    if SC.has_pas(C):
        for al in SC.pas_algos(C):
            if f"pas_{al}" in W:
                a, _, _, h, n = SC.profile_pas(C, W, al)
                out.append(("pas", al, a, n, h))
    return out


DODGE = 0.30      # points with the same attained count whose medians lie within 0.1 decade are offset vertically by this
NAME_FIG = "training_cost"
FIG_W, FIG_H = 4.2, 5.1                              # inches; the cropped PDF must stay <= 0.8 x 372 pt = 297.6 pt wide
LABEL_GID = "point-label"
PT_AREA = 3 * L.S_FILLED                              # scatter area (pt^2) of every point in both panels
# (dx, dy) in points from the point, and the label's horizontal alignment; the label's vertical centre sits at dy
OFFS = {("gpb", "ppo"): (-6, 0, "right"), ("cf", "ppo"): (6, 0, "left"), ("fm", "ppo"): (0, -9, "center"),
        ("pas", "ppo"): (6, 0, "left"), ("cf", "td3"): (0, 9, "right"), ("il", "ppo"): (6, 0, "left"),
        ("il", "td3"): (0, 8, "center"), ("gpb", "td3"): (14, 9, "right"), ("fm", "td3"): (0, -13, "center"),
        ("pas", "td3"): (-6, -3, "right")}           # fm TD3 moved below its point (2026-10-21) so as not to cover pas TD3; r73h: gpb TD3 sits above its point (the task-matrix hours put it
# 0.13 decade right of fm TD3, so its right-aligned label ran over fm and pas TD3). 2026-11-23: with the blind-floor attained counts (r97)
# gym-pybullet PPO and CrazyFlow PPO share a count of 7, and Flightmare PPO and ProjectAirSim PPO one of 6, so gym-pybullet PPO's label
# moved to the left of its point, ProjectAirSim PPO's to the right, and Flightmare PPO's below its point (the left-aligned label of the first
# ran over CrazyFlow PPO's point, the right-aligned label of the second over Flightmare PPO's)


def point_name(s, al):
    return f"{dict(L.SIMS)[s]} {dict(L.ALGOS)[al]}"


def draw_attainment(ax, A):
    pts = sorted(A, key=lambda r: (r[2], r[4]))
    ys = {}
    for i, r in enumerate(pts):
        same = [q for q in pts[:i] if q[2] == r[2] and abs(np.log10(q[4]) - np.log10(r[4])) < 0.1]
        ys[(r[0], r[1])] = r[2] + DODGE * len(same) * (1 if len(same) % 2 else -1) if same else r[2]
    for s, al, att, n, h in A:
        ax.scatter(h, ys[(s, al)], s=PT_AREA, marker=L.ALGO_MARKER[al], color=L.STACK_COLOR[s], zorder=3)
        dx, dy, ha = OFFS[(s, al)]
        ax.annotate(point_name(s, al), (h, ys[(s, al)]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    color=L.KEY, gid=LABEL_GID, annotation_clip=False)
    ax.set_xscale("log")
    ax.set_xlim(min(r[4] for r in A) / 1.8, max(r[4] for r in A) * 1.8)
    ax.set_ylim(-0.5, 8.5)
    ax.set_yticks(range(0, 9, 2))
    ax.set_xlabel("median hours (log scale)")
    ax.set_ylabel("scenarios attained (of 8)")
    ax.set_title("(b)", loc="left")


def label_problems(fig, A):
    """Panel (b): exactly one label per point (the stack and algorithm name of the point), every label inside the figure, no two
    labels overlapping and no label covering any point of the panel."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    labels = [t for t in fig.findobj(matplotlib.text.Annotation) if t.get_gid() == LABEL_GID]
    want = sorted(point_name(s, al) for s, al, *_ in A)
    bad = []
    if sorted(t.get_text() for t in labels) != want:
        bad.append(f"point labels {sorted(t.get_text() for t in labels)} != one per point {want}")
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in labels]
    fb = fig.bbox
    for name, b in boxes:
        if b.x0 < fb.x0 or b.x1 > fb.x1 or b.y0 < fb.y0 or b.y1 > fb.y1:
            bad.append(f"label {name!r} leaves the figure")
    for i, (n1, b1) in enumerate(boxes):
        for n2, b2 in boxes[i + 1:]:
            if b1.overlaps(b2):
                bad.append(f"labels {n1!r} and {n2!r} overlap")
    ax = next(a for a in fig.axes if a.get_title(loc="left") == "(b)")
    rad = 0.5 * np.sqrt(PT_AREA) * fig.dpi / 72           # marker half-width in pixels
    for coll in ax.collections:
        for x, y in coll.get_offsets():
            px, py = ax.transData.transform((x, y))
            for name, b in boxes:
                if b.x0 - rad < px < b.x1 + rad and b.y0 - rad < py < b.y1 + rad:
                    bad.append(f"label {name!r} covers a point at ({px:.0f}, {py:.0f}) px")
    return bad


def build(W):
    L.style()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(FIG_W, FIG_H), gridspec_kw={"height_ratios": [1.0, 1.1], "hspace": 0.4})
    y = 0
    ticks, labels = [], []
    for sim, name in L.SIMS:
        for al, aname in L.ALGOS:
            if f"{sim}_{al}" not in W:                    # pas TD3: not run
                continue
            e = W[f"{sim}_{al}"]
            col = L.STACK_COLOR[sim]
            ax.plot([e["min_h"], e["max_h"]], [y, y], color=col, lw=1.2, solid_capstyle="butt", zorder=2)
            ax.scatter(e["median_h"], y, s=3 * L.S_FILLED, marker=L.ALGO_MARKER[al], color=col, zorder=3)
            if e["median_steps_per_s"] is not None:
                ax.text(e["max_h"] * 1.12, y, f"{per_s(e['median_steps_per_s'])} transitions/s", va="center", color=L.KEY)
            ticks.append(y)
            labels.append(f"{name} {aname}")
            y -= 1
        y -= 0.5
    ax.set_xscale("log")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("wall-clock per run (hours, log scale)")
    ax.set_xlim(right=ax.get_xlim()[1] * 8)
    ax.set_title("(a)", loc="left")
    A = attainment(W)
    draw_attainment(bx, A)
    keys = [L.key_filled("median, PPO", L.ALGO_MARKER["ppo"]), L.key_filled("median, TD3", L.ALGO_MARKER["td3"]), Line2D([], [], color=L.KEY, lw=1.2, label="range")]
    fig.subplots_adjust(left=0.29, right=0.985, top=0.975, bottom=0.14)
    L.legend_rows(fig, [keys], ncol=3)
    fig._attainment = A
    return fig


def main(argv):
    W = load()
    bad = problems(W)
    if not bad:
        fig = build(W)
        bad += L.figure_problems(fig, NAME_FIG)
        bad += label_problems(fig, fig._attainment)
        plt.close(fig)
    tex = "".join(open(os.path.join(L.ROOT, "opendiscovery_ai", f), encoding="utf-8").read()
                  for f in ("main.tex", "supplementary.tex"))
    bad += table_problems(W, tex)
    if "--check" in argv:
        for b in bad:
            print("XX", b)
        if not bad:
            print("TD3/PPO median ratio:", {k: round(v, 1) for k, v in ratios(W).items()})
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(build(W), NAME_FIG)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
