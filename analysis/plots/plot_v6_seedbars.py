#!/usr/bin/env python3
"""The benchmark matrix seed by seed: one cell = five seed bars (final checkpoint), the best checkpoint as a tick where it differs,
the detected-pair leaders carried by the bold means of Table 3. Replaces the heat map and the seed-strip figure of the main text (chart review P1, 2026-11-01).

    .venv/bin/python experiments/plot_v6_seedbars.py [--check] [--tex opendiscovery_ai/supplementary.tex] [--no-generator]

Layout: (a) PPO and (b) TD3 side by side; rows S1.S8, the scenario name and its headline metric on the left (an asterisk on S5, S7
and S8, as on the heat map); columns GP CF FM IL PA in the matrix order. In each cell, five bars in seed order on a gray baseline (0 %) under a dotted guide
(100 %): the stack-coloured fill is the seed's final-checkpoint headline, and a zero seed keeps a hairline in the stack colour so it
reads as measured. A short black tick marks the seed's best-checkpoint headline where it differs from the final one. Course-reward rows
(S4, S6, S7) are tinted. The leading group of a row with a detected pair (plot_v6_heatmap.leaders: a stack with a value that no other
stack is detected ahead of) is not drawn here: Table 3 prints those means in bold (analysis/emit_main_matrix.py, same
leaders). A double dagger right of a row repeats the pairs block's mark (the detected pairs change at a redrawn evaluation seed).

Data: per-seed values from analysis/inputs/tables/figure_inputs/cells_per_seed.csv through figlib_v6.cells (as every seed figure);
the V6_MATRIX and V6_ORDERINGS blocks of --tex (default the supplement) through plot_v6_heatmap's parsers, the same blocks the heat map
read. --check reads every bar, tick, baseline, guide, mark, stripe and row label back from the figure's own artists (gids) and compares them with
the per-seed values, the block means (the mean of the five bars must equal the printed matrix mean) and the marks; with
the generator comparison of plot_v6_heatmap unless --no-generator; and the lettering and printed size. Exit 1 on any mismatch.
Writes opendiscovery_ai/figures/matrix_seedbars.{pdf,png} when run without --check.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402
import plot_v6_heatmap as H  # noqa: E402  (block parsers, leaders, the generator comparison)

NAME = "matrix_seedbars"
DEFAULT_TEX = H.DEFAULT_TEX
STACKS, SCENS, ALGOS = H.STACKS, H.SCENS, H.ALGOS
CODE = {"gpb": "GP", "cf": "CF", "fm": "FM", "il": "IL", "pas": "PA"}
STAR_ROWS = H.STAR_ROWS
PANEL_X = {"ppo": 0.0, "td3": 5.55}            # left edge of each panel in data units (a PPO cell is 1 x 1)
SX = {"ppo": 1.0, "td3": 0.5}                  # cell width per panel: (b) TD3 at half the width of (a), rows shared
BAR_W, BAR_GAP, BAR_H = 0.13, 0.045, 0.66      # data units
BAR_Y0 = (1 - BAR_H) / 2                       # bottom of a bar inside its cell
TICK_OVER = 0.02                               # the best tick overhangs its bar by this much on each side
RULE_X = (0.08, 0.92)                          # baseline and 100 % guide span this part of the cell width
RULE_LW = 0.4
FIG_W, FIG_H = 4.75, 4.80                      # inches (r76: 4.95 -> 4.75, the S5 TD3 dagger widens the crop); the tight crop must stay <= 372 pt wide for 8 pt print at textwidth
ZERO_LW = 0.6
STRIPE_PAD = 0.10                              # the course tint reaches this far beyond the five cells of a panel row
DAG_DX = 0.06                                  # the double dagger sits this far right of the PA cell of its panel row


def cell_x(algo, c):
    return PANEL_X[algo] + c * SX[algo]


def cell_y(i):
    return -(i + 1)


def bar_x(x0, k, sx=1.0):
    total = 5 * BAR_W + 4 * BAR_GAP
    return x0 + sx * ((1 - total) / 2 + k * (BAR_W + BAR_GAP))


def label_text(sc):
    return f"{L.SCEN_NAME[sc]}{'*' if sc in STAR_ROWS else ''}\n{L.SCEN_METRIC[sc]}"


def seeds_of(C):
    """{(sc, algo, stack): (final[5], best[5])} from figlib_v6.cells()."""
    return {(sc, algo, k): (C[(k, sc, algo, "final")], C[(k, sc, algo, "best")])
            for sc in SCENS for algo in ALGOS for k in STACKS if (k, sc, algo, "final") in C}


def draw_cell(ax, x0, y0, fin, best, col, tag, sx=1.0):
    bw = BAR_W * sx
    yb = y0 + BAR_Y0
    xs = [x0 + RULE_X[0] * sx, x0 + RULE_X[1] * sx]
    r, = ax.plot(xs, [yb, yb], color=L.KEY, lw=RULE_LW, zorder=1, solid_capstyle="butt")
    r.set_gid(f"base|{tag}")
    g, = ax.plot(xs, [yb + BAR_H] * 2, color=L.GUIDE, lw=RULE_LW, zorder=1, ls=(0, (1, 1.5)))
    g.set_gid(f"guide|{tag}")
    for k in range(5):
        x = bar_x(x0, k, sx)
        f = float(fin[k])
        if f > 0:
            b = Rectangle((x, yb), bw, BAR_H * f / 100.0, facecolor=col, edgecolor="none", zorder=2)
            ax.add_patch(b)
        else:
            b, = ax.plot([x, x + bw], [yb, yb], color=col, lw=ZERO_LW, zorder=2, solid_capstyle="butt")
        b.set_gid(f"bar|{tag}|{L.SEEDS[k]}")
        bv = float(best[k])
        if abs(bv - f) > 1e-9:
            yy = yb + BAR_H * bv / 100.0
            t, = ax.plot([x - TICK_OVER * sx, x + bw + TICK_OVER * sx], [yy, yy], color="black", lw=L.TICK_LW, zorder=3, solid_capstyle="butt")
            t.set_gid(f"best|{tag}|{L.SEEDS[k]}")


def build(labels, cells, orderings, S):
    """labels/cells/orderings: plot_v6_heatmap's parsed blocks; S: seeds_of(figlib_v6.cells())."""
    L.style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0.235, 0.105, 0.76, 0.835])
    for algo, (al, alab), letter in zip(ALGOS, L.ALGOS, "ab"):
        px, sx = PANEL_X[algo], SX[algo]
        pt = ax.text(px, 0.62, f"({letter}) {alab}", ha="left", va="bottom")
        pt.set_gid(f"panel|{algo}")
        for c, k in enumerate(STACKS):
            h = ax.text(px + (c + 0.5) * sx, 0.06, CODE[k], ha="center", va="bottom")
            h.set_gid(f"head|{algo}|{k}")
        for i, sc in enumerate(SCENS):
            y0 = cell_y(i)
            if sc in L.COURSE:
                st = Rectangle((px - STRIPE_PAD, y0 + 0.02), 5 * sx + 2 * STRIPE_PAD, 0.96, facecolor=L.STRIPE, edgecolor="none", zorder=0)
                st.set_gid(f"stripe|{sc}|{algo}")
                ax.add_patch(st)
            if orderings[(sc, algo)]["dagger"]:
                d = ax.text(px + 5 * sx + DAG_DX, y0 + 0.5, "\u2021", ha="left", va="center")     # right of the row's PA cell, in its panel
                d.set_gid(f"dag|{sc}|{algo}")
            for c, k in enumerate(STACKS):
                x0 = cell_x(algo, c)
                tag = f"{sc}|{algo}|{k}"
                if cells[(sc, algo, k)]["mean"] is None:
                    t = ax.text(x0 + 0.5 * sx, y0 + 0.5, "--", ha="center", va="center", color=L.KEY)
                    t.set_gid(f"na|{tag}")
                    continue
                fin, best = S[(sc, algo, k)]
                draw_cell(ax, x0, y0, fin, best, L.STACK_COLOR[k], tag, sx)
    for i, sc in enumerate(SCENS):
        t = ax.text(-0.23, cell_y(i) + 0.5, label_text(sc), ha="right", va="center", linespacing=1.0)   # r65: the gap in inches of r64
        t.set_gid(f"row|{sc}")
    ax.set_xlim(-0.05, PANEL_X["td3"] + 5 * SX["td3"] + 0.05)
    ax.set_ylim(-8.05, 0.0)
    ax.axis("off")
    keys = [Line2D([], [], color=L.KEY, lw=RULE_LW, label="0 %"),
            Line2D([], [], color=L.GUIDE, lw=RULE_LW, ls=(0, (1, 1.5)), label="100 %"),
            Line2D([], [], color="black", lw=L.TICK_LW, label="best checkpoint, where it differs"),
            Patch(color=L.STRIPE, label="course reward")]
    L.legend_stacks_first(fig, keys, ncol=4)
    return fig


# --------------------------------------------------------------------------------------------------------------- read back
def read_figure(fig):
    bars, best, rules, dag, rows, stripes, na, geo = {}, {}, {}, set(), {}, set(), set(), {}
    for a in fig.findobj(Rectangle):
        g = a.get_gid() or ""
        if g.startswith("bar|"):
            _, sc, algo, k, s = g.split("|")
            bars[(sc, algo, k, s)] = 100.0 * a.get_height() / BAR_H
            geo[("bar", sc, algo, k, s)] = (a.get_x(), a.get_y(), a.get_width(), mcolors.to_hex(a.get_facecolor()))
        elif g.startswith("stripe|"):
            _, sc, algo = g.split("|")
            stripes.add((sc, algo))
    for ln in fig.findobj(Line2D):
        g = ln.get_gid() or ""
        if g.startswith("bar|"):
            _, sc, algo, k, s = g.split("|")
            ys = ln.get_ydata()
            bars[(sc, algo, k, s)] = ("zero", float(ys[0]))
            geo[("bar", sc, algo, k, s)] = (float(ln.get_xdata()[0]), float(ys[0]), float(ln.get_xdata()[1]) - float(ln.get_xdata()[0]),
                                            mcolors.to_hex(ln.get_color()))
        elif g.startswith("base|") or g.startswith("guide|"):
            kind, sc, algo, k = g.split("|")
            ys = [float(v) for v in ln.get_ydata()]
            xs = [float(v) for v in ln.get_xdata()]
            rules[(kind, sc, algo, k)] = (xs[0], ys[0], xs[1] - xs[0], ys[1] - ys[0], mcolors.to_hex(ln.get_color()), ln.get_linestyle())
            geo[(kind, sc, algo, k)] = rules[(kind, sc, algo, k)]
        elif g.startswith("best|"):
            _, sc, algo, k, s = g.split("|")
            best[(sc, algo, k, s)] = float(ln.get_ydata()[0])
            geo[("best", sc, algo, k, s)] = (float(ln.get_xdata()[0]), float(ln.get_xdata()[1]))
    for t in fig.findobj(Text):
        g = t.get_gid() or ""
        if g.startswith("dag|"):
            _, sc, algo = g.split("|")
            if t.get_text() == "\u2021":
                dag.add((sc, algo))
                geo[("dag", sc, algo)] = tuple(float(v) for v in t.get_position())
        elif g.startswith("head|") or g.startswith("panel|"):
            geo[tuple(g.split("|"))] = (t.get_text(), *(float(v) for v in t.get_position()))
        elif g.startswith("row|"):
            rows[g[4:]] = t.get_text()
        elif g.startswith("na|"):
            _, sc, algo, k = g.split("|")
            na.add((sc, algo, k))
    return {"bars": bars, "best": best, "rules": rules, "dag": dag, "rows": rows, "stripes": stripes, "na": na,
            "geo": geo}


# the stack hues of the paper's grammar, spelled out here rather than read from figlib_v6.STACK_COLOR, so the check also notices a
# figure drawn in other colours
STACK_HUE = {"gpb": L.TABLEAU_BLUE, "cf": L.TABLEAU_ORANGE, "fm": L.TABLEAU_TEAL, "il": L.TABLEAU_PURPLE, "pas": L.TABLEAU_RED}


def _px(algo):
    return {"ppo": 0.0, "td3": 5.55}[algo]


def _sx(algo):
    return {"ppo": 1.0, "td3": 0.5}[algo]


def _expect_x(algo, c, k):
    """Left edge of seed k's bar in stack column c of the algo panel, from the layout numbers alone (independent of bar_x and
    cell_x, so a drawing change that moves bars, swaps columns or panels, or reverses the seed order is caught)."""
    return _px(algo) + _sx(algo) * (c + (1 - (5 * 0.13 + 4 * 0.045)) / 2 + k * (0.13 + 0.045))


def geometry_problems(got, cells):
    """Where every mark sits and what colour it is: bars at their seed's place in their stack's column of their
    algorithm's panel, on the cell's baseline, in the stack colour; the baseline and the dotted 100 % guide of every run cell; best
    ticks over their bar; the double dagger right of its panel row; column heads and panel titles."""
    bad, g = [], got["geo"]
    tol = 1e-9
    for (sc, algo, k), cell in sorted(cells.items()):
        if cell["mean"] is None:
            continue
        i, c = SCENS.index(sc), STACKS.index(k)
        yb = -(i + 1) + (1 - 0.66) / 2
        col = mcolors.to_hex(STACK_HUE[k])
        w = 0.13 * _sx(algo)
        for j, s in enumerate(L.SEEDS):
            x = _expect_x(algo, c, j)
            b = g.get(("bar", sc, algo, k, s))
            if b is None or abs(b[0] - x) > tol or abs(b[1] - yb) > tol or abs(b[2] - w) > tol or b[3] != col:
                bad.append(f"{sc} {algo} {k} seed {s}: bar at {b}, expected x {x:.4f} y {yb:.4f} in {col}")
            t = g.get(("best", sc, algo, k, s))
            if t is not None and (abs(t[0] - (x - 0.02 * _sx(algo))) > tol or abs(t[1] - (x + w + 0.02 * _sx(algo))) > tol):
                bad.append(f"{sc} {algo} {k} seed {s}: best tick at x {t}, not over its bar")
        x0 = _px(algo) + _sx(algo) * (c + 0.08)
        for kind, dy, hue, ls in (("base", 0.0, mcolors.to_hex(L.KEY), "-"), ("guide", 0.66, mcolors.to_hex(L.GUIDE), (0, (1, 1.5)))):
            r = g.get((kind, sc, algo, k))
            if r is None or any(abs(a - b) > tol for a, b in zip(r[:4], (x0, yb + dy, 0.84 * _sx(algo), 0.0))) or r[4] != hue:
                bad.append(f"{sc} {algo} {k}: {kind} line at {r}, expected x {x0:.4f} y {yb + dy:.4f} in {hue}")
            elif kind == "guide" and r[5] == "-":
                bad.append(f"{sc} {algo} {k}: the 100 % guide is not dotted")
    for (sc, algo) in got["dag"]:
        d = g.get(("dag", sc, algo))
        want = (_px(algo) + 5 * _sx(algo) + 0.06, -(SCENS.index(sc) + 1) + 0.5)
        if d is None or abs(d[0] - want[0]) > tol or abs(d[1] - want[1]) > tol:
            bad.append(f"{sc} {algo}: double dagger at {d}, not right of its panel row")
    for algo, letter, alab in (("ppo", "a", "PPO"), ("td3", "b", "TD3")):
        p = g.get(("panel", algo))
        if p is None or p[0] != f"({letter}) {alab}" or abs(p[1] - _px(algo)) > tol:
            bad.append(f"panel title {p} for {algo}")
        for c, k in enumerate(STACKS):
            h = g.get(("head", algo, k))
            if h is None or h[0] != CODE[k] or abs(h[1] - (_px(algo) + _sx(algo) * (c + 0.5))) > tol:
                bad.append(f"column head {h} for {algo} {k}")
    return bad


def check_figure(fig, cells, orderings, S, labels=None):
    bad = []
    got = read_figure(fig)
    bad += geometry_problems(got, cells)
    for i, sc in enumerate(SCENS):
        want = f"{L.SCEN_NAME[sc]}{'*' if sc in STAR_ROWS else ''}\n{L.SCEN_METRIC[sc]}"
        if got["rows"].get(sc) != want:
            bad.append(f"{sc}: row label {got['rows'].get(sc)!r} != {want!r}")
        if labels is not None:       # the block's own label names the same scenario and metric
            name, metric = H.row_label(sc, labels[sc]).split(" (", 1)
            if name.lower() != L.SCEN_NAME[sc].lower() or not metric.lower().startswith(L.SCEN_METRIC[sc].lower()):
                bad.append(f"{sc}: row label {want!r} does not name the block's {name} ({metric}")
    for (sc, algo, k), cell in sorted(cells.items()):
        tag = f"{sc} {algo} {k}"
        i = SCENS.index(sc)
        yb = cell_y(i) + BAR_Y0
        if cell["mean"] is None:
            if (sc, algo, k) not in got["na"]:
                bad.append(f"{tag}: not-run cell without '--'")
            if any(key[:3] == (sc, algo, k) for key in got["bars"]):
                bad.append(f"{tag}: bars drawn on a not-run cell")
            continue
        if (sc, algo, k) not in S:
            bad.append(f"{tag}: no per-seed values")
            continue
        fin, best = S[(sc, algo, k)]
        if abs(float(np.mean(fin)) - float(cell["mean"])) > 0.051:
            bad.append(f"{tag}: per-seed mean {np.mean(fin):.2f} != matrix block mean {cell['mean']}")
        for j, s in enumerate(L.SEEDS):
            key = (sc, algo, k, s)
            b = got["bars"].get(key)
            f = float(fin[j])
            if b is None:
                bad.append(f"{tag} seed {s}: no bar")
            elif isinstance(b, tuple):
                if f != 0 or abs(b[1] - yb) > 1e-9:
                    bad.append(f"{tag} seed {s}: zero hairline but the seed scores {f}")
            elif f <= 0 or abs(b - f) > 1e-6:
                bad.append(f"{tag} seed {s}: bar {b:.4f} != final {f}")
            bv = float(best[j])
            t = got["best"].get(key)
            if abs(bv - f) > 1e-9:
                if t is None:
                    bad.append(f"{tag} seed {s}: best {bv} differs from final {f} but no tick")
                elif abs(100.0 * (t - yb) / BAR_H - bv) > 1e-6:
                    bad.append(f"{tag} seed {s}: best tick at {100.0 * (t - yb) / BAR_H:.4f} != best {bv}")
            elif t is not None:
                bad.append(f"{tag} seed {s}: best tick drawn where best equals final")
    extra = {k[:3] for k in got["bars"]} - {k for k, c in cells.items() if c["mean"] is not None}
    if extra:
        bad.append(f"bars for cells outside the block: {sorted(extra)[:4]}")
    if any(isinstance(a, Rectangle) and (a.get_gid() or "").startswith(("out|", "slot|")) for a in fig.findobj(Rectangle)):
        bad.append("a leader frame or a seed slot is drawn; the leaders are Table 3's bold means, the range is the baseline and guide")
    runs = {k for k, c in cells.items() if c["mean"] is not None}
    for kind in ("base", "guide"):
        have = {key[1:] for key in got["rules"] if key[0] == kind}
        if have != runs:
            bad.append(f"{kind} lines {sorted(have ^ runs)[:4]} differ from the run cells")
    want_dag = {k for k, o in orderings.items() if o["dagger"]}
    if got["dag"] != want_dag:
        bad.append(f"double-dagger marks {sorted(got['dag'])} != block {sorted(want_dag)}")
    want_st = {(sc, a) for sc in L.COURSE for a in ALGOS}
    if got["stripes"] != want_st:
        bad.append(f"course stripes {sorted(got['stripes'])} != {sorted(want_st)}")
    return bad


def problems(fig, text, S, generator=True):
    try:
        labels, cells = H.parse_matrix(text)
        orderings = H.parse_orderings(text)
    except ValueError as e:
        return [f"block unreadable: {e}"]
    bad = H.consistency_problems(cells, orderings)
    bad += check_figure(fig, cells, orderings, S, labels)
    bad += L.figure_problems(fig, NAME)
    if generator:
        bad += H.generator_problems(text)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tex", default=DEFAULT_TEX, help="the tex file holding the V6_MATRIX and V6_ORDERINGS blocks")
    ap.add_argument("--no-generator", action="store_true", help="skip the in-process comparison with the two generators")
    a = ap.parse_args(argv)
    text = open(a.tex, encoding="utf-8").read()
    try:
        labels, cells = H.parse_matrix(text)
        orderings = H.parse_orderings(text)
    except ValueError as e:
        print(f"XX block unreadable: {e}")
        return 1
    S = seeds_of(L.cells())
    fig = build(labels, cells, orderings, S)
    bad = problems(fig, text, S, generator=not a.no_generator)
    if a.check:
        plt.close(fig)
        for b in bad:
            print("XX", b)
        got_best = sum(abs(a_ - b_) > 1e-9 for f, bst in S.values() for a_, b_ in zip(f, bst))
        print(f"{sum(c['mean'] is not None for c in cells.values())} cells x 5 seeds, {got_best} best ticks, "
              f"{sum(o['dagger'] for o in orderings.values())} double-dagger rows"
              + ("" if not a.no_generator else " (generator comparison skipped)"))
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    if not L.include_status(NAME)[2]:      # retired from the paper on 2026-11-06 (r72): never write a figure no tex file includes
        print(f"{NAME} is not included in main.tex or supplementary.tex (retired by plot_v6_matrixmean.py); nothing written")
        plt.close(fig)
        return 0
    L.save(fig, NAME)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
