#!/usr/bin/env python3
"""r100 (the PI 2026-11-23: panel b became a table, emit_il_recipe_lib_table.py): Figure 3, one panel, no panel letter.

  S3 under PPO with the shared recipe at 5, 10, 15 and 20 M transitions: the share of the stack's five or ten runs at or above 50 at
  each budget (the legend names each stack's number of runs). The x axis is categorical (r101, the PI 2026-11-24): four evenly spaced
  budget groups, labelled 5, 10, 15, 20, and inside each group the five stacks side by side in the fixed order gpb, cf, fm, il, pas, in
  their colour and in their own marker shape (circle, triangle, diamond, pentagon, inverted triangle; the square belongs to TD3
  elsewhere). The markers are 8 pt apart, more than a marker is wide plus 1 pt, so none touches another at print size. No lines join the
  points: five lines over the same 100 % would lie on top of each other, and lines between groups would suggest a trajectory the four
  budgets do not sample; the fixed order and the marker shapes let the eye follow a stack from group to group (markers 5 pt and up).

Values are read from analysis/inputs/tables/s3_budget.json (build_s3_budget.py, the source of the old table). load_recipes stays
here as the reader of the three SB3 recipe rows (plot_v6_levers.load_a rows A and B, load_d = row D, the matrix recipe) for the
table emitter analysis/inputs/emit_il_recipe_lib_table.py. Grammar of figlib_v6: hue = stack, 8 pt lettering, no title.

    .venv/bin/python experiments/plot_v6_budget_recipe.py          # write opendiscovery_ai/figures/budget_recipe.{pdf,png}
    .venv/bin/python experiments/plot_v6_budget_recipe.py --print  # also print every plotted value
    .venv/bin/python experiments/plot_v6_budget_recipe.py --check  # read every plotted value back from the figure and compare
"""
import argparse
import json
import os
import statistics
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402
import plot_v6_levers as V  # noqa: E402

NAME = "budget_recipe"
S3_JSON = os.path.join(L.ROOT, "analysis", "inputs", "tables", "s3_budget.json")
BUDGETS = ["5M", "10M", "15M", "20M"]
BUDGET_X = [5, 10, 15, 20]
STACKS = [k for k, _ in L.SIMS]
NAMES = dict(L.SIMS)
# row ids of plot_v6_levers: D = the matrix recipe, A = script recipe 128x64, B = script recipe 256x16 (read by the table emitter)
RECIPES = [("D", "shared recipe (matrix)"), ("A", "script recipe, 128×64"), ("B", "script recipe, 256×16")]
SCENS = list(L.SCEN_NAME)
ATTAIN = 50.0                                           # a run attains its scenario at a headline >= 50 (Section 3.6)


def load_s3(path=S3_JSON):
    """{stack: {budget: [values in seed order]}} from the budget table's own json."""
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for k in STACKS:
        cells = d["stacks"][k]["cells"]
        out[k] = {b: [cells[b]["seeds"][s] for s in sorted(cells[b]["seeds"], key=int)] for b in BUDGETS}
    return out


def load_recipes():
    """{(row, sc): [final values, seeds 1-5]} for rows D, A, B."""
    A, _t = V.load_a()
    D = V.load_d()
    out = {}
    for row, _lab in RECIPES:
        for sc in SCENS:
            fin = D[(sc, "final")] if row == "D" else A[(row, sc, "final")]
            out[(row, sc)] = [fin[s] for s in V.SEEDS if s in fin]
    return out


# layout, inches: the figure is the include's width, so 8 pt prints at 8 pt
FIG_W, FIG_H = 5.15, 1.75
A_BOX = (0.62, 0.52, 3.00, 1.18)           # left, bottom, width, height of the axes; the legend stands to the right of them
SLOT_PT = 8.0                               # distance between neighbouring stacks inside a budget group (pt): a marker is at most 6.3 pt across
XLIM = (-0.55, 3.55)                        # budget groups at 0..3 (categorical x axis)
A_W_PT = A_BOX[2] * 72.0
SLOT = SLOT_PT / (A_W_PT / (XLIM[1] - XLIM[0]))     # the same distance in group units
STACK_MARKER = {"gpb": "o", "cf": "^", "fm": "D", "il": "p", "pas": "v"}     # a shape per stack besides its colour; no square (TD3)
STACK_MS = {"gpb": 5.2, "cf": 5.6, "fm": 4.4, "il": 5.6, "pas": 5.6}         # pt; the diamond is drawn smaller (its size is its diagonal / 1.41)


def _box(b):
    return [b[0] / FIG_W, b[1] / FIG_H, b[2] / FIG_W, b[3] / FIG_H]


def share(v):
    """Share of the runs at or above 50 (0-100); NaN (no marker) for a budget with no scored run. ROTOR (E9): IL-R's 5 M point was not
    scored, and CrazyFlow per-rotor has no S3 budget run."""
    return 100.0 * sum(x >= ATTAIN for x in v) / len(v) if v else float("nan")


def n_runs(S3k):
    """The legend's run count: the most runs scored at any budget."""
    return max(len(v) for v in S3k.values())


def label(k, S3k):
    if n_runs(S3k) == 0:      # r12 (review r11): a stack with no run at the longer budgets gets no key entry; the caption names it
        return "_nolegend_"
    return f"{NAMES[k]}, {n_runs(S3k)} runs"          # CrazyFlow per-rotor: 0 runs (no S3 budget run at rotor level)


def shares(S3):
    """{stack: [share of runs at or above 50 at each budget, 0-100]}."""
    return {k: [share(S3[k][b]) for b in BUDGETS] for k in STACKS}


def build(S3):
    L.style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax_a = fig.add_axes(_box(A_BOX))

    # share of runs at or above 50 against budget, one line per stack
    sh = shares(S3)
    mid = (len(STACKS) - 1) / 2
    for g in (0.5, 1.5, 2.5):                                                   # light separators between the budget groups
        ax_a.axvline(g, color=L.GUIDE, lw=0.5, zorder=0)
    for i, k in enumerate(STACKS):
        ln, = ax_a.plot([g + (i - mid) * SLOT for g in range(len(BUDGETS))], sh[k], ls="none", marker=STACK_MARKER[k],
                        color=L.STACK_COLOR[k], ms=STACK_MS[k], mec=L.shade(L.STACK_COLOR[k], 0.35), mew=0.4,
                        label=label(k, S3[k]), zorder=3)
        ln.set_gid(f"a|{k}")
    ax_a.set_xticks(range(len(BUDGETS)))
    ax_a.set_xticklabels([b[:-1] for b in BUDGETS])
    ax_a.set_xlim(*XLIM)
    ax_a.set_xlabel("training budget (M transitions)", labelpad=1.5)
    ax_a.set_ylim(-12, 112)
    ax_a.set_yticks([0, 50, 100])
    ax_a.set_ylabel("S3 runs \u2265 50 (%)", labelpad=2)
    ax_a.axhline(50, color=L.GUIDE, lw=0.6, zorder=0)
    ax_a.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), handlelength=0.9, labelspacing=0.35, handletextpad=0.5)
    return fig


def read_back(fig):
    """{gid: data} of the artists: lines (x, y) and texts (string)."""
    out = {}
    for ln in fig.findobj(Line2D):
        g = ln.get_gid()
        if g:
            out[g] = (list(map(float, ln.get_xdata())), list(map(float, ln.get_ydata())))
    for t in fig.findobj(plt.Text):
        g = t.get_gid()
        if g:
            out[g] = t.get_text()
    return out


def overlap_problems(fig):
    """No two markers touch: every pair of plotted points is at least the larger marker's extent plus 1 pt apart, measured on the page (pt)."""
    ax = fig.axes[0]
    pts = []
    for ln in ax.lines:
        if ln.get_gid() and ln.get_gid().startswith("a|"):
            ext = ln.get_markersize() * (2 ** 0.5 if ln.get_marker() == "D" else 1.0)
            for x, y in zip(ln.get_xdata(), ln.get_ydata()):
                pts.append((ln.get_gid(), ext, ax.transData.transform((x, y)) * 72.0 / fig.dpi))
    bad = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            (ga, ea, pa), (gb, eb, pb) = pts[i], pts[j]
            d = float(((pa - pb) ** 2).sum() ** 0.5)
            if d < (ea + eb) / 2 + 1.0:
                bad.append(f"markers {ga} and {gb} are {d:.1f} pt apart, closer than {(ea + eb) / 2 + 1.0:.1f} pt")
    return bad[:5]


def check_figure(fig, S3):
    """Every plotted value read back from the figure's own artists against the budget json: the share per stack and budget, the legend
    run counts; no panel letter; the lettering. Problems."""
    bad = []
    got = read_back(fig)
    d = json.load(open(S3_JSON, encoding="utf-8"))
    for k in STACKS:
        cells = d["stacks"][k]["cells"]
        want = []
        for b in BUDGETS:
            v = [cells[b]["seeds"][x] for x in sorted(cells[b]["seeds"], key=int)]
            want.append(share(v))
        g = got.get(f"a|{k}")
        same = lambda a, b: (a != a and b != b) or abs(a - b) <= 1e-9  # noqa: E731  (NaN = no marker on both sides)
        if g is None or not all(same(a, b) for a, b in zip(g[1], want)) or len(g[1]) != 4:
            bad.append(f"{k}: {g and g[1]} != {want}")
        elif any(abs(x - (j + (STACKS.index(k) - (len(STACKS) - 1) / 2) * SLOT)) > 1e-9 for j, x in enumerate(g[0])):
            bad.append(f"{k}: x {g[0]} is not the fixed slot of {k} in each of the four budget groups")
    bad += overlap_problems(fig)
    labels = [t.get_text() for lg in fig.axes[0].get_children() if isinstance(lg, plt.matplotlib.legend.Legend) for t in lg.get_texts()]
    if labels != [label(k, S3[k]) for k in STACKS if label(k, S3[k]) != "_nolegend_"]:
        bad.append(f"legend {labels}")
    if len(fig.axes) != 1 or fig.texts:
        bad.append("the figure carries more than the one panel (axes or loose texts, no panel letter)")
    return bad + [f"lettering: {b}" for b in L.lettering_problems(fig)] + [f"size: {b}" for b in L.printed_size_problems(fig, NAME)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    S3 = load_s3()
    if a.print:
        for k in STACKS:
            print(k, {b: (round(statistics.mean(S3[k][b]), 1), sum(v >= 50 for v in S3[k][b]), len(S3[k][b])) for b in BUDGETS})
    fig = build(S3)
    bad = check_figure(fig, S3)
    if a.check:
        for b in bad:
            print("XX", b)
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("XX", bad)
        return 1
    L.save(fig, NAME)
    print("wrote", NAME)
    return 0


if __name__ == "__main__":
    sys.exit(main())
