#!/usr/bin/env python3
"""F1: the 64 cells seed by seed (final filled, best hollow, five seeds, trivial-policy floor), plus the 16 pas cells;
and the final-versus-best scatter of the cell means (a supplement figure: stack = colour and marker shape, algorithm = fill, PPO filled and
TD3 hollow, the cells over 20 points from the diagonal labelled).

ProjectAirSim (pas, fifth lane): PPO and TD3 (since 2026-10-21) on all eight scenarios (S4/S6/S7 from its course-reward arms); its
trivial-policy floor band is drawn like the other stacks' since 2026-10-22 (floor.csv holds its rows). A lane is left empty only
for a cell with no rows.

    .venv/bin/python experiments/plot_v6_matrix.py [--scatter] [--check]

Reads analysis/inputs/tables/figure_inputs/{cells_per_seed,floor}.csv only (built by build_figure_inputs.py).
All lettering is one 8 pt size, Helvetica or Arial, with no title or caption inside the figure (the journal's artwork rules).
--check: 64 cells (+16 pas cells) x 5 seeds x 2 rules present, every plotted mean equals the table cell (summary.json), the stack palette
stays distinguishable under three colour-vision deficiencies, both figures use 8 pt lettering only and print between 8 and
12 pt at their included width; exit 1 on any failure;
writes nothing.
Writes opendiscovery_ai/figures/matrix_seeds.{pdf,png}, or final_vs_best.{pdf,png} with --scatter.
"""
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figlib_v6 as L

LANE = 1.0           # vertical distance between the stack lanes of one scenario
NS = len(L.SIMS)     # lanes per scenario (the five stacks)
# Fig. 3 is included at 0.8 \\textwidth = 298 pt, so it is saved at that width (tight crop included) and 8 pt prints at 8 pt: a
# 3.9 in canvas, the scenario labels and a three-column legend inside it.
FIGSIZE = (3.9, 5.0)
ADJUST = dict(left=0.32, right=0.99, top=0.975, bottom=0.27)
GAP = 1.0            # extra distance between scenarios


def ypos(i, j):
    return -(i * (NS * LANE + GAP) + j * LANE)


def draw_panel(ax, C, F, algo, title, show_labels):
    mk = L.ALGO_MARKER[algo]                               # circle = PPO, square = TD3
    for i, (sc, _) in enumerate(L.SCEN):
        if sc in L.COURSE:
            ax.axhspan(ypos(i, NS - 1) - 0.6, ypos(i, 0) + 0.6, color=L.STRIPE, lw=0, zorder=0)
        for j, (sim, _) in enumerate(L.SIMS):
            y = ypos(i, j)
            col = L.STACK_COLOR[sim]
            if (sim, sc, algo, "final") not in C:      # a cell with no rows
                continue
            ax.plot([0, 100], [y, y], color=L.GUIDE, lw=0.5, zorder=1)
            fl = F.get((sim, sc), 0.0)
            if fl > 0:
                ax.fill_between([0, fl], y - 0.4, y + 0.4, color=L.FLOOR, lw=0, zorder=1)
            fin, best = C[(sim, sc, algo, "final")], C[(sim, sc, algo, "best")]
            for k in range(5):
                yk = y + (k - 2) * 0.12
                if abs(fin[k] - best[k]) > 1e-9:
                    ax.plot([fin[k], best[k]], [yk, yk], color=col, lw=L.LW_CONN, alpha=0.7, zorder=2)
                ax.scatter(best[k], yk, s=L.S_HOLLOW, marker=mk, facecolors="white", edgecolors=col, linewidths=0.6, zorder=3)
                ax.scatter(fin[k], yk, s=L.S_FILLED, marker=mk, color=col, zorder=4)
            ax.plot([np.mean(fin)] * 2, [y - 0.45, y + 0.45], color="black", lw=L.LW_MEAN, zorder=2.8)   # under the dots
    ax.set_xlim(-3, 103)
    ax.set_ylim(ypos(7, NS - 1) - 0.8, ypos(0, 0) + 0.8)
    ax.set_title(title, loc="left")
    ax.set_xlabel("episodes, per seed (%)")
    ax.set_xticks([0, 50, 100])
    ax.spines["left"].set_visible(False)
    ax.set_yticks([ypos(i, (NS - 1) / 2) for i in range(8)])
    ax.set_yticklabels([lab for _, lab in L.SCEN] if show_labels else [])
    ax.tick_params(axis="y", length=0)


def build(C, F):
    L.style()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"wspace": 0.10})
    draw_panel(axes[0], C, F, "ppo", "(a) PPO", True)
    draw_panel(axes[1], C, F, "td3", "(b) TD3", False)
    keys = [L.key_filled("final checkpoint"), L.key_hollow("best checkpoint"), *L.key_algos(),
            Line2D([], [], color="black", lw=L.LW_MEAN, label="mean (final)"),
            Patch(color=L.FLOOR, label="trivial-policy floor"), Patch(color=L.STRIPE, label="course reward")]
    L.legend_stacks_first(fig, keys, ncol=3, stack_ncol=3)
    fig.subplots_adjust(**ADJUST)
    return fig


# Final-vs-best scatter (r15, journal rule "colour must not be the only cue"): the stack is told apart by marker SHAPE as well as colour,
# the algorithm by fill (PPO filled, TD3 hollow: white face, coloured edge). The shapes avoid the square and keep clear of the
# figlib_v6 grammar's other uses of it (circle = PPO and square = TD3 in the figures where shape means the algorithm).
STACK_SHAPE = {"gpb": "o", "cf": "^", "fm": "D", "il": "v", "pas": "p"}
STACK_ABBR = {"gpb": "GP", "cf": "CF", "fm": "FM", "il": "IL", "pas": "PA"}
OUTLIER = 20.0       # a cell whose mean (best) differs from its mean (final) by more than this many points is labelled
S_PT = 20            # marker area, pt^2
HOLLOW_LW = 0.8
SCATTER_FIGSIZE = (3.1, 3.9)     # inches; saved width must stay within the article's include width of 0.62 \\textwidth = 231 pt
LABEL_PAD = 4.5      # pt between a point and its label


def scatter_points(C):
    """[(sim, scenario, algo, mean final, mean best)] of every drawn cell, in the figure's own order."""
    return [(sim, sc, al, float(np.mean(C[(sim, sc, al, "final")])), float(np.mean(C[(sim, sc, al, "best")])))
            for sim, _ in L.SIMS for al, _ in L.ALGOS for sc, _ in L.SCEN if (sim, sc, al, "final") in C]


def outliers(C):
    """The cells more than OUTLIER points from the diagonal, [(label, final, best)], computed from the data."""
    return [(f"{STACK_ABBR[sim]} {sc} {al.upper()}", x, y) for sim, sc, al, x, y in scatter_points(C) if abs(y - x) > OUTLIER]


def _disp(ax, x, y):
    px, py = ax.transData.transform((x, y))
    return float(px), float(py)


def _candidates():
    """(dx, dy, ha, va, leader) in points: beside the point first, then on rings 11 to 34 pt out, joined to it by a thin line."""
    out = []
    for ring, leader in ((LABEL_PAD, False), (11.0, True), (18.0, True), (26.0, True), (34.0, True)):
        d = ring if not leader else ring / 2 ** 0.5
        out += [(ring, 0, "left", "center", leader), (d, -d, "left", "top", leader), (d, d, "left", "bottom", leader),
                (-ring, 0, "right", "center", leader), (-d, d, "right", "bottom", leader), (-d, -d, "right", "top", leader),
                (0, ring, "center", "bottom", leader), (0, -ring, "center", "top", leader)]
    return out


def _box_dist(bb, mx, my):
    """Distance (display px) from the point (mx, my) to the box bb."""
    return float(np.hypot(max(bb.x0 - mx, 0.0, mx - bb.x1), max(bb.y0 - my, 0.0, my - bb.y1)))


def _own_is_nearest(bb, own, marks):
    """True when the label box is at least 1.5 times nearer to its own marker than to any other marker (a label with no leader must read as its point's)."""
    d = _box_dist(bb, *own)
    return all(1.5 * d < _box_dist(bb, mx, my) for mx, my in marks if (mx, my) != own)


def _place_labels(fig, ax, pts, labs):
    """Put each label beside its point: the first candidate place (_candidates) that overlaps no marker, no earlier label and no edge of
    the axes. The label texts carry gid "lab|<text>". Returns the Text objects."""
    r = fig.canvas.get_renderer()
    sc = fig.dpi / 72.0
    marks = [_disp(ax, x, y) for _, _, _, x, y in pts]
    rad = (S_PT ** 0.5) / 2 * 1.25 * sc + 0.5 * sc          # marker half-size plus a little air, display px
    placed, out = [], []
    for text, x, y in labs:
        done = None
        for dx, dy, ha, va, leader in _candidates():
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, gid=f"lab|{text}")
            bb = t.get_window_extent(r)
            ab = ax.get_window_extent(r)
            ok = bb.x0 >= ab.x0 and bb.x1 <= ab.x1 and bb.y0 >= ab.y0 and bb.y1 <= ab.y1
            ok = ok and not any(bb.x0 - rad < mx < bb.x1 + rad and bb.y0 - rad < my < bb.y1 + rad for mx, my in marks)
            ok = ok and not any(bb.overlaps(o) for o in placed)
            ok = ok and (leader or _own_is_nearest(bb, _disp(ax, x, y), marks))
            if ok:
                if leader:                                    # a thin line from the point to the label's anchor corner
                    ax.annotate("", xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                                arrowprops=dict(arrowstyle="-", lw=0.4, color=L.SYSTEM_GRAY, shrinkA=0, shrinkB=2.5), gid=f"leader|{text}")
                done = (t, bb)
                break
            t.remove()
        if done is None:
            raise RuntimeError(f"no free place for the label {text!r}")
        placed.append(done[1])
        out.append(done[0])
    return out


def build_scatter(C):
    L.style()
    fig, ax = plt.subplots(figsize=SCATTER_FIGSIZE)
    for sim, _ in L.SIMS:
        for al in L.ALGO_MARKER:
            have = [sc for sc, _ in L.SCEN if (sim, sc, al, "final") in C]
            xs = [np.mean(C[(sim, sc, al, "final")]) for sc in have]
            ys = [np.mean(C[(sim, sc, al, "best")]) for sc in have]
            col, mk = L.STACK_COLOR[sim], STACK_SHAPE[sim]
            if al == "ppo":                                  # filled: the stack's colour
                ax.scatter(xs, ys, s=S_PT, marker=mk, color=col, alpha=0.85, edgecolors="none", zorder=3)
            else:                                            # hollow: white face, coloured edge
                ax.scatter(xs, ys, s=S_PT, marker=mk, facecolors="white", edgecolors=col, linewidths=HOLLOW_LW, zorder=3)
    ax.plot([0, 100], [0, 100], color=L.SYSTEM_GRAY, lw=0.6)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_aspect("equal")
    ax.set_xlabel("mean, final checkpoint (%)")
    ax.set_ylabel("mean, best checkpoint (%)")
    handles = [Line2D([], [], marker=STACK_SHAPE[s], ls="", color=L.STACK_COLOR[s], markersize=4.5, label=n) for s, n in L.SIMS]
    handles += [L.key_filled("PPO: filled"), L.key_hollow("TD3: hollow")]
    # below the axes, two columns: the figure is included at 0.62 \\textwidth (231 pt) in the article, so the saved width (axes + tick labels,
    # no legend beside it) must not exceed that or the 8 pt lettering prints smaller than 8 pt
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout()
    fig.canvas.draw()                                        # the label placement reads the final layout
    _place_labels(fig, ax, scatter_points(C), outliers(C))
    return fig


def scatter_problems(fig, C):
    """Every cell drawn once (80 less the pending), the labels are exactly the cells more than OUTLIER from the diagonal, each beside
    its own point, 8 pt, clear of every marker and of the other labels, inside the axes; stack shapes differ; PPO filled, TD3 hollow."""
    bad = []
    ax = fig.axes[0]
    pts = scatter_points(C)
    want_n = 80 - len(L.pending()) * 1
    if len(pts) != want_n:
        bad.append(f"scatter draws {len(pts)} cells, expected {want_n}")
    n_drawn = sum(len(c.get_offsets()) for c in ax.collections)
    if n_drawn != len(pts):
        bad.append(f"scatter has {n_drawn} markers for {len(pts)} cells")
    if len(set(STACK_SHAPE.values())) != len(L.SIMS) or set(STACK_SHAPE) != {s for s, _ in L.SIMS}:
        bad.append("the five stacks do not have five different marker shapes")
    filled = [c for c in ax.collections if len(c.get_offsets())]
    for c in filled:
        fc = c.get_facecolor()
        hollow = len(fc) and tuple(fc[0][:3]) == (1.0, 1.0, 1.0)
        if hollow and tuple(c.get_edgecolor()[0][:3]) == (1.0, 1.0, 1.0):
            bad.append("a hollow marker has a white edge")
    if sum(1 for c in filled if tuple(c.get_facecolor()[0][:3]) == (1.0, 1.0, 1.0)) != len(L.SIMS) or len(filled) != 2 * len(L.SIMS):
        bad.append("expected five filled (PPO) and five hollow (TD3) marker groups")
    want = {t for t, _, _ in outliers(C)}
    labs = {t.get_gid(): t for t in ax.texts if (t.get_gid() or "").startswith("lab|")}
    if set(g[4:] for g in labs) != want:
        bad.append(f"labels {sorted(labs)} != cells over {OUTLIER:g} points from the diagonal {sorted(want)}")
    r = fig.canvas.get_renderer()
    ab = ax.get_window_extent(r)
    sc = fig.dpi / 72.0
    rad = (S_PT ** 0.5) / 2 * sc
    boxes = {g: t.get_window_extent(r) for g, t in labs.items()}
    for g, t in labs.items():
        if abs(t.get_fontsize() - L.FONT) > 1e-9:
            bad.append(f"{g}: font size {t.get_fontsize()}")
        bb = boxes[g]
        if not (bb.x0 >= ab.x0 and bb.x1 <= ab.x1 and bb.y0 >= ab.y0 and bb.y1 <= ab.y1):
            bad.append(f"{g}: outside the axes")
        leader_drawn = any((a.get_gid() or "") == "leader|" + g[4:] for a in ax.texts)
        own_pt = [(x, y) for sim, scn, al, x, y in pts if f"{STACK_ABBR[sim]} {scn} {al.upper()}" == g[4:]]
        if own_pt and not leader_drawn and not _own_is_nearest(bb, _disp(ax, *own_pt[0]), [_disp(ax, x, y) for *_, x, y in pts]):
            bad.append(f"{g}: another marker is nearer to the label than its own, and no leader line joins it to its point")
        for sim, scn, al, x, y in pts:
            mx, my = _disp(ax, x, y)
            if bb.x0 - rad < mx < bb.x1 + rad and bb.y0 - rad < my < bb.y1 + rad:
                own = f"{STACK_ABBR[sim]} {scn} {al.upper()}" == g[4:]
                bad.append(f"{g}: overlaps the marker of {sim} {scn} {al}" + (" (its own)" if own else ""))
    gs = sorted(boxes)
    for i, a_ in enumerate(gs):
        for b_ in gs[i + 1:]:
            if boxes[a_].overlaps(boxes[b_]):
                bad.append(f"labels {a_} and {b_} overlap")
    return bad


def check(C, F):
    bad = []
    want = 5 * 8 * 2 * 2                     # five stacks (pas TD3 since 2026-10-21) x 8 scenarios x 2 algorithms x 2 rules
    # ROTOR (2026-11-28): exactly the pending TD3 cells (figlib_v6.pending) have no entry and are not drawn
    pend = L.pending()
    missing = {k[:3] for k in ((s, sc, al, r) for s, _ in L.SIMS for sc, _ in L.SCEN for al, _ in L.ALGOS for r in ("final", "best"))
               if k not in C}
    if missing != pend:
        bad.append(f"cells without entries {sorted(missing)} are not the pending cells {sorted(pend)}")
    if len([k for k in C if len(k) == 4]) != want - 2 * len(pend):
        bad.append(f"expected {want - 2 * len(pend)} (cell, rule) entries, got {len([k for k in C if len(k) == 4])}")
    bad += L.check_means_against_summary(C)
    de = L.cvd_min_delta_e(list(L.STACK_COLOR.values()))
    if de < L.CVD_MIN_STACK:
        bad.append(f"stack palette min dE under colour-vision deficiency = {de:.1f} < {L.CVD_MIN_STACK:g}")
    for make, name in ((lambda: build(C, F), "matrix_seeds"), (lambda: build_scatter(C), "final_vs_best")):
        fig = make()
        bad += L.figure_problems(fig, name)
        if name == "final_vs_best":
            bad += scatter_problems(fig, C)
        plt.close(fig)
    return bad


def main(argv):
    C = L.cells()
    F = L.floor()
    bad = check(C, F)
    if "--check" in argv:
        for b in bad:
            print("XX", b)
        print("--check:", "FAIL" if bad else f"OK ({160 - 2 * len(L.pending())} cell-rules, means = table, 8 pt lettering, palette min dE "
              f"{L.cvd_min_delta_e(list(L.STACK_COLOR.values())):.1f})")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    if "--scatter" in argv:
        L.save(build_scatter(C), "final_vs_best")
    elif not L.include_status("matrix_seeds")[2]:    # retired from the main text on 2026-11-01 (r44, plot_v6_seedbars.py)
        print("matrix_seeds is not included in main.tex or supplementary.tex (retired by plot_v6_seedbars.py); nothing written; "
              "--scatter still writes final_vs_best")
    else:
        L.save(build(C, F), "matrix_seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
