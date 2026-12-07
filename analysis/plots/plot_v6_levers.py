#!/usr/bin/env python3
"""F7: IsaacLab PPO under three configurations plus the matched-update control, one panel (the four-library panel moved to the
supplement on 2026-10-17: it is plot_v6_library.py's figure, library_study.pdf, in Section S12). Heat map since r68 (figure review
2026-11-05, option 4-B): configurations are rows, scenarios are columns, one hue (the IsaacLab purple). Each cell is shaded by the
five-seed mean of the final-checkpoint headline in five steps of 20 points (lower edge inclusive) and prints the number of seeds
at or above 50 (ATTAIN, the attained threshold of Section 3.6) at the final checkpoint, with the count under the best-checkpoint
rule in brackets where it differs. Row D, the update-recipe control, is run on all eight scenarios: S1-S4 and S6 are the rows of
resultsV4/arms/il_ppo_128x64_mb256_ortho that stay current, S5, S7 and S8 are the task-reward retrain
resultsV4/arms/task_il_ppo_128x64_mb256_ortho (task_completion_rate), both read through analysis/check_prose_v6_ilmu.py's own
load. r73g: every S4-S8 cell is on the course or the task reward, so the dotted frame that marked the course reward is gone, and
the control's S7 is the arm's own (contact-free by construction) task completion, no longer read at a 0.15 m clearance. A
configuration not run on a scenario would print a dash ("not run"); since r71 no cell does.

    .venv/bin/python experiments/plot_v6_levers.py [--check] [--main opendiscovery_ai/supplementary.tex]

The configurations are read through analysis/emit_recipe_table.py's own build (the generator of Table 7), so the figure
cannot drift from it. 8 pt lettering only, no title or caption inside the figure, no panel letter. Included at the full text width.

--check recomputes everything from the payloads and reads the figure back from its own artists (the cell rectangles, the printed
numbers, the dashes, the dotted frames):
  (i)   every cell of rows A-C: the printed final count, the printed best count (where it differs) and the shade step equal those
        recomputed from the emitter's own per-seed values, and the shade step agrees with the final mean printed between
        %% V6_RECIPE_BEGIN and %% V6_RECIPE_END of the supplement (except within 0.05 of a step edge, where that table rounds);
  (ii)  the seeds behind every cell equal the emitter's n (its `n S6  A 5/5 ...` lines);
  (iii) row D: the drawn control values equal the two arms' per_seed.csv files (read with the csv module: the current rows of
        il_ppo_128x64_mb256_ortho on S1-S4/S6, the task arm on S5/S7/S8 under task_completion_rate); every cell of row D is checked as
        in (i) against those files, and no not-run dash is drawn anywhere;
  (iv)  no dotted frame is drawn anywhere (every S4-S8 cell is on a course or the task reward);
  and the cell geometry (each rectangle, number, row label and column head at its place from the layout numbers alone), the
  figure's lettering and printed size (8 pt at the width main.tex includes it at), and the library figure's own problems.
  Exit 1 on any mismatch.
Two figures (r90, the PI 2026-11-14: the main article shows the shared 5 M budget only):
  isaaclab_levers       main article: the 5 M rows, the matrix row first (MAIN_ROWS = D, A, B); the 20 M row is not drawn;
  isaaclab_levers_full  supplement: the rows A, B, D (FULL_ROWS); r15 (the PI 2026-11-30): the 20 M row C left it, as it left the
                        supplement's recipe table (R.SHOWN); load_a still reads row C for check_prose_v6's 20 M guards.
--check runs every check on both. Each figure is checked against the rows it must show and no others (row_problems), so a 20 M
row in the main figure, or a missing row in either, fails.
Writes opendiscovery_ai/figures/isaaclab_levers.{pdf,png} and isaaclab_levers_full.{pdf,png}.
"""
import argparse
import os
import re
import statistics
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
import matplotlib.colors as mcolors

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402
import plot_v6_library as P  # noqa: E402

sys.path.insert(0, os.path.join(L.ROOT, "analysis"))
import emit_recipe_table as R  # noqa: E402  (the generator of Table 7: loader, headline keys, rounding)
import check_prose_v6_ilmu as MU  # noqa: E402  (the control arm's loader, the one the prose check reads)

NAME = "isaaclab_levers"                                # the main article's figure (MAIN_ROWS)
NAME_FULL = "isaaclab_levers_full"                      # the supplement's figure (FULL_ROWS)
FIG_W, FIG_H = 5.0, 2.5                                 # inches, of the four-row figure; the cropped PDF must stay <= 372 pt (the \textwidth it is included at)
AX = (0.18, 0.2, 0.815, 0.62)                           # axes of the four-row figure in figure fractions: labels left of it, the legend under it
LEGEND_Y = 0.075                                        # the shade legend's anchor in the four-row figure (figure fraction)

# Configurations are rows. A-C are the recipe table's configurations (check_a); D is the shared-recipe control (check_d), run on
# CONTROL_SC only. M1 (the PI 2026-11-14): D is the matrix's IsaacLab PPO row (the shared update recipe) and A IsaacLab's script recipe.
# Labels as in the captions: script recipe at 128x64, reference recipe at 5 M and 20 M, the shared recipe of the matrix. ROWS is
# the supplement's order; the main article's figure draws MAIN_ROWS (below), the matrix row first and no 20 M row.
ROWS = [("A", "128\u00d764, 5 M\nscript recipe"), ("B", "256\u00d716, 5 M\nreference recipe"),
        ("C", "256\u00d716, 20 M\nreference recipe"), ("D", "128\u00d764, 5 M\nshared recipe")]
CONF = [("A", "128\u00d764\n5 M"), ("B", "256\u00d716\n5 M"), ("C", "256\u00d716\n20 M")]
CONTROL = ("D", "128\u00d764\nminibatch\n256, 5 M")
ROW_IDS = "".join(c for c, _ in ROWS)
FULL_ROWS = "ABD"                                       # r15: the supplement's figure, top to bottom, without the 20 M row (C)
MAIN_ROWS = "DAB"                                       # the main article's figure: the 5 M rows, the matrix row first; no 20 M row (C)
VARIANTS = ((NAME, MAIN_ROWS), (NAME_FULL, FULL_ROWS))


def layout(nrow):
    """(figure height in inches, axes rectangle, shade-legend anchor) for nrow rows: the cell height, the margins and the legend
    offsets of the four-row figure in inches, so a row less only shortens the figure."""
    row_in = AX[3] * FIG_H / len(ROWS)
    h = FIG_H - (len(ROWS) - nrow) * row_in
    return h, (AX[0], AX[1] * FIG_H / h, AX[2], nrow * row_in / h), LEGEND_Y * FIG_H / h


def rows_of(fig):
    """The row ids a figure was built with, top to bottom (FULL_ROWS for a figure built before the variants)."""
    return getattr(fig, "lever_rows", FULL_ROWS)
SC_HEAD = {"S1": "S1\nWaypoint", "S2": "S2\nRandom\nwaypoint", "S3": "S3\nFigure-8", "S4": "S4\nGates", "S5": "S5\nObstacles",
           "S6": "S6\nObstacle\ngates", "S7": "S7\nMaze", "S8": "S8\nPursuit"}
CONTROL_SC = MU.SCENS                                   # r71: all eight
TASK_SC = ("S5", "S7", "S8")                            # row D reads these from the task-reward arm
ARM_NAME, TASK_ARM_NAME = "il_ppo_128x64_mb256_ortho", "task_il_ppo_128x64_mb256_ortho"
ARM_V4 = os.path.join(MU.ROOT, "resultsV4", "arms", ARM_NAME)             # S1-S4/S6 rows (the S5/S7/S8 rows moved to resultsV4/reference)
TASK_ARM_V4 = os.path.join(MU.ROOT, "resultsV4", "arms", TASK_ARM_NAME)
TASK_METRIC = "task_completion_rate"
COLOR = L.STACK_COLOR["il"]
SEEDS = list(L.SEEDS)
RULES = ("final", "best")
ATTAIN = 50.0                                           # a seed attains its scenario at a headline >= 50 (Section 3.6)
BIN_W = 20.0                                            # shade step in points of five-seed mean, lower edge inclusive: [0,20) ... [80,100]
N_BIN = 5
BIN_WHITE = (0.85, 0.65, 0.45, 0.2, 0.0)                # fraction of white mixed into the purple at each step (the last is the purple)
BIN_COLORS = [mcolors.to_hex(L.shade(COLOR, -w)) for w in BIN_WHITE]
BIN_LABEL = ["mean 0\u201320 %", "20\u201340", "40\u201360", "60\u201380", "80\u2013100"]
CELL = (0.03, 0.05, 0.94, 0.9)                          # a cell's rectangle inside its unit square: x0, y0, width, height
COUNT_RE = re.compile(r"(\d+)(?: \((\d+)\))?")


def mean_bin(m):
    """Shade step of a five-seed mean: 0 for [0, 20) up to 4 for [80, 100]."""
    return min(int(m // BIN_W), N_BIN - 1)


def cell_summary(fin, best):
    """(mean of the final values or 0.0 when none, final count at or above ATTAIN, best count) of one cell. A seed without a best
    value counts at its final value, as in the recipe table."""
    fv = [fin[s] for s in SEEDS if s in fin]
    bv = [best.get(s, fin.get(s)) for s in SEEDS]
    nf = sum(1 for v in fv if v >= ATTAIN)
    nb = sum(1 for v in bv if v is not None and v >= ATTAIN)
    return (statistics.mean(fv) if fv else 0.0), nf, nb


def count_text(nf, nb):
    return f"{nf}" if nb == nf else f"{nf} ({nb})"


# --------------------------------------------------------------------------------------------------------------- data
def load_a(table=None):
    """{(col, sc, rule): {seed: value}} from the emitter's own Table (its build()), plus that Table. Raises R.Refuse."""
    t = table or R.build()
    A = {}
    for (col, sc), halves in t.cells.items():
        for rule in RULES:
            A[(col, sc, rule)] = {s: float(v[0]) for s, v in halves[rule].items()}
    return A, t


def load_d(arm_dir=None, task_dir=None):
    """{(sc, rule): {seed: value}} of the update-recipe control, in percent, from the two arms' per_seed.csv files (MU.load): S1-S4 and
    S6 from resultsV4/arms/il_ppo_128x64_mb256_ortho, S5/S7/S8 from resultsV4/arms/task_il_ppo_128x64_mb256_ortho."""
    arm_dir, task_dir = arm_dir or ARM_V4, task_dir or TASK_ARM_V4
    out = {}
    for rule in RULES:
        for sc in CONTROL_SC:
            d, name = (task_dir, TASK_ARM_NAME) if sc in TASK_SC else (arm_dir, ARM_NAME)
            out[(sc, rule)] = {s: float(v) for s, v in zip(MU.SEEDS, MU.load(d, rule, f"il_{sc}_ppo", name))}
    return out


def arm_rows(arm_dir=None, task_dir=None):
    """{(sc, rule): {seed: value}} read straight from the control's two arms' CSVs with the csv module, not through MU.load, so that
    check_d compares the figure with the files and not with the loader that drew it. A task-arm row must carry the task metric and
    reward, an old-arm row must not (the old-reward S5/S7/S8 rows no longer live in that file)."""
    import csv
    arm_dir, task_dir = arm_dir or ARM_V4, task_dir or TASK_ARM_V4
    out = {}
    for d, name, scs in ((arm_dir, ARM_NAME, [s for s in CONTROL_SC if s not in TASK_SC]), (task_dir, TASK_ARM_NAME, list(TASK_SC))):
        for rule, rel in (("final", "per_seed.csv"), ("best", os.path.join("v5rule", "per_seed.csv"))):
            for r in csv.DictReader(open(os.path.join(d, rel), newline="")):
                if r["arm"] == name and r["algo"] == "ppo" and r["sim"] == "il":
                    if r["scenario"] not in scs:
                        raise ValueError(f"{d} {rel}: scenario {r['scenario']} is not one of {scs}")
                    if (r["metric"] == TASK_METRIC) != (name == TASK_ARM_NAME) or (r["reward_mode"] == "task") != (name == TASK_ARM_NAME):
                        raise ValueError(f"{d} {rel} {r['cell']} s{r['seed']}: metric/reward {r['metric']}/{r['reward_mode']}")
                    out.setdefault((r["scenario"], rule), {})[r["seed"]] = float(r["value"])
    return out


def emitter_counts(t):
    """{(col, sc): (n_final, n_best)} parsed from the emitter's own n_table() text."""
    out = {}
    for line in R.n_table(t).splitlines():
        m = re.match(r"n (S\d)\s+(.*?)\s+\(final/best\)", line)
        for c, nf, nb in re.findall(r"([ABC]) (\d+)/(\d+)", m.group(2)):
            out[(c, m.group(1))] = (int(nf), int(nb))
    return out


# --------------------------------------------------------------------------------------------------------------- figure
def build(A, T=None, D=None, rows=None):
    """A: {(col, sc, rule): {seed: value}} for A-C; D: {(sc, rule): {seed: value}} for the control (None: row D carries no cells, only
    its dashes). rows: the row ids to draw, top to bottom (default FULL_ROWS; MAIN_ROWS for the main article). Returns the one-panel
    heat map. T (plot_v6_library.table()) is not drawn here: the four libraries are the supplement's library figure."""
    L.style()
    rows = FULL_ROWS if rows is None else rows
    labels = dict(ROWS)
    nrow = len(rows)
    fig_h, ax_rect, legend_y = layout(nrow)
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fig.lever_rows = rows
    ax = fig.add_axes(list(ax_rect))
    D = D or {}
    for i, (cid, lab) in enumerate((c, labels[c]) for c in rows):
        y0 = -(i + 1)
        h = ax.text(-0.12, y0 + 0.5, lab, ha="right", va="center", linespacing=1.0)
        h.set_gid(f"row|{cid}")
        for j, (sc, _name) in enumerate(L.SCEN):
            if cid == CONTROL[0]:
                if sc not in CONTROL_SC:
                    h = ax.text(j + 0.5, y0 + 0.5, "\u2013", ha="center", va="center", color=L.KEY)
                    h.set_gid(f"na|{sc}|{cid}")
                    continue
                if not D:
                    continue
                fin, best = D.get((sc, "final"), {}), D.get((sc, "best"), {})
            else:
                fin, best = A.get((cid, sc, "final"), {}), A.get((cid, sc, "best"), {})
            m, nf, nb = cell_summary(fin, best)
            r = Rectangle((j + CELL[0], y0 + CELL[1]), CELL[2], CELL[3], facecolor=BIN_COLORS[mean_bin(m)], edgecolor="none", zorder=1)
            r.set_gid(f"cell|{cid}|{sc}")
            ax.add_patch(r)
            h = ax.text(j + 0.5, y0 + 0.5, count_text(nf, nb), ha="center", va="center", color="black", zorder=3)
            h.set_gid(f"cnt|{cid}|{sc}")
    for j, (sc, _name) in enumerate(L.SCEN):
        h = ax.text(j + 0.5, 0.08, SC_HEAD[sc], ha="center", va="bottom", linespacing=1.0)
        h.set_gid(f"head|{sc}")
    ax.set_xlim(-0.05, len(L.SCEN) + 0.05)
    ax.set_ylim(-nrow - 0.05, 0.0)
    ax.axis("off")
    shades = [Patch(facecolor=c, edgecolor=L.GUIDE, lw=0.4, label=lab) for c, lab in zip(BIN_COLORS, BIN_LABEL)]
    keys = [Line2D([], [], ls="", marker="$4$", color="black", markersize=5, label="seeds at or above 50, final (best)")]
    if any(sc not in CONTROL_SC for sc, _ in L.SCEN):                         # the dash key only where a dash is drawn
        keys.append(Line2D([], [], ls="", marker="$\u2013$", color=L.KEY, markersize=5, label="not run"))
    lg = fig.legend(handles=shades, loc="lower center", ncol=5, handlelength=1.1, columnspacing=1.0, handletextpad=0.4,
                    bbox_to_anchor=(0.5, legend_y))
    fig.add_artist(lg)
    fig.legend(handles=keys, loc="lower center", ncol=len(keys), handlelength=1.1, columnspacing=1.0, handletextpad=0.4,
               bbox_to_anchor=(0.5, 0.0))
    return fig


# --------------------------------------------------------------------------------------------------------------- read back
def _bin_of_colour(rgba):
    """Step of the ramp a facecolor is, or None when it is not a ramp colour."""
    h = mcolors.to_hex(rgba)
    return BIN_COLORS.index(h) if h in BIN_COLORS else None


def read_cells(fig):
    """What the figure shows, read from its artists: {(row, sc): {"bin": step or None, "text": printed number, "xy": rectangle
    origin, "text_xy": number position}}, the set of (sc, row) not-run dashes, the set of scenarios with a dotted frame."""
    cells, na, course = {}, set(), set()
    for a in fig.findobj(Rectangle):
        g = a.get_gid() or ""
        if g.startswith("cell|"):
            _, cid, sc = g.split("|")
            cells.setdefault((cid, sc), {}).update(bin=_bin_of_colour(a.get_facecolor()), xy=(a.get_x(), a.get_y()),
                                                   wh=(a.get_width(), a.get_height()))
        elif g.startswith("course|"):
            course.add(g.split("|")[1])
    for t in fig.findobj(Text):
        g = t.get_gid() or ""
        if g.startswith("cnt|"):
            _, cid, sc = g.split("|")
            cells.setdefault((cid, sc), {}).update(text=t.get_text(), text_xy=tuple(t.get_position()))
        elif g.startswith("na|"):
            _, sc, cid = g.split("|")
            na.add((sc, cid))
    return cells, na, course


def expected_ac(t):
    """{(row, sc): (mean, nf, nb, n_final)} of rows A-C recomputed from the emitter's Table, read straight from t.cells,
    independently of load_a."""
    out = {}
    for cid, _ in CONF:
        for sc, _n in L.SCEN:
            halves = t.cells[(cid, sc)]
            fin = {s: float(v[0]) for s, v in halves["final"].items()}
            best = {s: float(v[0]) for s, v in halves["best"].items()}
            m, nf, nb = cell_summary(fin, best)
            out[(cid, sc)] = (m, nf, nb, len(fin))
    return out


def expected_d(rows):
    """The same for row D on CONTROL_SC, from the arms' files as read by arm_rows(), independently of load_d."""
    out = {}
    for sc in CONTROL_SC:
        fin, best = rows.get((sc, "final"), {}), rows.get((sc, "best"), {})
        m, nf, nb = cell_summary(fin, best)
        out[(CONTROL[0], sc)] = (m, nf, nb, len(fin))
    return out


def row_problems(fig, rows):
    """The figure shows exactly `rows`, in that order, and nothing else: its own record (rows_of), the row labels and the cells read
    back from its artists. The main article's figure must not carry the 20 M row; a row drawn that is not wanted, or a wanted row
    that is missing, is reported."""
    bad = []
    if rows_of(fig) != rows:
        bad.append(f"the figure was built with rows {rows_of(fig)!r}, expected {rows!r}")
    cells, _na, _course = read_cells(fig)
    drawn = {cid for cid, _sc in cells}
    labelled = {(t.get_gid() or "")[4:] for t in fig.findobj(Text) if (t.get_gid() or "").startswith("row|")}
    for what, got in (("cells", drawn), ("row labels", labelled)):
        if got != set(rows):
            bad.append(f"{what} drawn for rows {''.join(sorted(got))!r}, expected exactly {''.join(sorted(rows))!r}")
    return bad


def check_cells(fig, expected, table_cells=None, rows=ROW_IDS):
    """(i)/(iii): every expected cell of `rows` is drawn, with the printed count and the shade step the payload gives, and no cell
    of those rows is drawn without a payload. table_cells (parse_block of the supplement): the shade step must also agree with the
    table's printed final mean, except within 0.05 of a step edge where the table's rounding decides."""
    bad = []
    cells, _na, _course = read_cells(fig)
    for key, (m, nf, nb, _n) in sorted(expected.items()):
        cid, sc = key
        if cid not in rows:
            continue
        got = cells.get(key)
        if got is None or "bin" not in got or "text" not in got:
            bad.append(f"{cid} {sc}: cell not drawn")
            continue
        if got["bin"] != mean_bin(m):
            bad.append(f"{cid} {sc}: shade step {got['bin']} != step {mean_bin(m)} of the payload mean {m:.2f}")
        want = count_text(nf, nb)
        if got["text"] != want:
            bad.append(f"{cid} {sc}: printed seeds {got['text']!r} != {want!r} from the payload")
        if table_cells is not None and cid in "ABC":
            try:
                fm = float(table_cells[(sc, cid)][0])
            except (KeyError, ValueError):
                bad.append(f"{cid} {sc}: no mean in the main.tex block")
                continue
            near = min(abs(fm - e) for e in (20, 40, 60, 80)) <= 0.05 + 1e-9
            if not near and got["bin"] != mean_bin(fm):
                bad.append(f"{cid} {sc}: shade step {got['bin']} != step {mean_bin(fm)} of the printed table mean {fm}")
    for key in sorted(k for k in cells if k[0] in rows and k not in expected):
        bad.append(f"{key[0]} {key[1]}: a cell is drawn that has no payload")
    return bad


def check_marks(fig):
    """(iii)/(iv): a not-run dash on exactly the control row's scenarios outside CONTROL_SC, and nowhere else; no dotted frame at all
    (r73g: every S4-S8 cell is on a course or the task reward, so the marking is gone)."""
    bad = []
    _cells, na, course = read_cells(fig)
    want_na = {(sc, CONTROL[0]) for sc, _ in L.SCEN if sc not in CONTROL_SC}
    if na != want_na:
        bad.append(f"not-run dashes at {sorted(na)}, expected exactly {sorted(want_na)}")
    if course:
        bad.append(f"dotted course frames on {sorted(course)}; the marking is gone since r73g")
    return bad


def geometry_problems(fig):
    """Where every rectangle, number, row label and column head sits, from the layout numbers alone: row i (A..D from the top)
    and scenario j put the cell's rectangle at (j + 0.03, -(i + 1) + 0.05), 0.94 x 0.9, its number at the centre, the row label
    at x = -0.12, and each head over its column at j + 0.5 with the scenario's name. A swapped row or column, a shifted cell or a
    ramp colour out of place fails."""
    bad, tol = [], 1e-9
    scens = [s for s, _ in L.SCEN]
    order = rows_of(fig)                                                      # the rows this figure shows, top to bottom
    cells, _na, _course = read_cells(fig)
    for (cid, sc), c in cells.items():
        if cid not in order:
            bad.append(f"{cid} {sc}: a cell of a row this figure does not show")
            continue
        i, j = order.index(cid), scens.index(sc)
        x, y = j + 0.03, -(i + 1) + 0.05
        cx, cy = j + 0.5, -(i + 1) + 0.5
        if "xy" not in c or abs(c["xy"][0] - x) > tol or abs(c["xy"][1] - y) > tol or abs(c["wh"][0] - 0.94) > tol or abs(c["wh"][1] - 0.9) > tol:
            bad.append(f"{cid} {sc}: rectangle at {c.get('xy')} size {c.get('wh')}, expected ({x:.2f}, {y:.2f}) 0.94 x 0.9")
        if "text_xy" not in c or abs(c["text_xy"][0] - cx) > tol or abs(c["text_xy"][1] - cy) > tol:
            bad.append(f"{cid} {sc}: number at {c.get('text_xy')}, expected ({cx:.2f}, {cy:.2f})")
        if c.get("bin") is None:
            bad.append(f"{cid} {sc}: fill is not a step of the IsaacLab purple ramp")
    for t in fig.findobj(Text):
        g = t.get_gid() or ""
        if g.startswith("head|"):
            sc = g[5:]
            if abs(t.get_position()[0] - (scens.index(sc) + 0.5)) > tol or t.get_text() != SC_HEAD[sc]:
                bad.append(f"column head {t.get_text()!r} for {sc} not over its column")
        elif g.startswith("row|"):
            cid = g[4:]
            if cid not in order or abs(t.get_position()[1] - (-(order.index(cid) + 1) + 0.5)) > tol or t.get_text() != dict(ROWS)[cid]:
                bad.append(f"row label {t.get_text()!r} for {cid} not on its row")
    return bad


def parse_block(text):
    """{(sc, col): (final_mean_str, final_std_str, best_str)} from the V6_RECIPE block of main.tex ('--' kept as is)."""
    m = R.BLOCK_RE.search(text)
    if m is None:
        raise ValueError(f"{R.BEGIN} / {R.END} markers not found")
    label_sc = {v: k for k, v in R.E.MATRIX_LABEL.items()}
    label_sc.update({R._label(sc): sc for sc in R.SCEN})                      # r73g: S5's task-mode label ("completion"), beside the old one
    cell = re.compile(r"\\makecell\[r\]\{(.*?)\\\\\{\\scriptsize (.*?)\}\}")
    out = {}
    for line in m.group(2).splitlines():
        if not line.strip():
            continue
        head, *cells = [c.strip() for c in line.rstrip().rstrip("\\").rstrip().split(" & ")]
        sc = label_sc[head.strip()]
        for cid, c in zip(R.SHOWN, cells):                                # r15: the block has the columns R.SHOWN
            mm = cell.fullmatch(c)
            fin, best = mm.group(1), mm.group(2)
            if "$\\pm$" in fin:
                fm, fs = fin.split("$\\pm$")
            else:
                fm, fs = fin, "--"
            out[(sc, cid)] = (fm, fs, best)
    return out


def check_a(fig, t, table_cells, counts):
    """(i)+(ii) for rows A-C: the drawn cells against the emitter's per-seed values and the table block, and the emitter's n
    (counts: emitter_counts(t)) against the seeds behind each cell."""
    shown = "".join(c for c in "ABC" if c in rows_of(fig))                    # the main article's figure has no row C (20 M)
    exp = {k: v for k, v in expected_ac(t).items() if k[0] in shown}
    bad = []
    for (cid, sc), (_m, _nf, _nb, n) in sorted(exp.items()):
        want_n = counts.get((cid, sc))
        if want_n is None or want_n[0] != n:
            bad.append(f"{cid} {sc}: seeds behind the cell {n} != emitter n {want_n}")
    return bad + check_cells(fig, exp, table_cells, rows=shown)


def check_table(t, table_cells):
    """The payload's own final mean / std / best mean, rounded as the table rounds them, equal the block of the supplement."""
    bad = []
    for sc, _ in L.SCEN:
        for cid, *_ in CONF:
            if cid not in R.SHOWN:                                          # r15: the 20 M column left the block
                continue
            halves = t.cells[(cid, sc)]
            xs = {r: [float(v[0]) for s, v in sorted(halves[r].items())] for r in RULES}
            fm, fs = R.E.ms(xs["final"])
            got = (R.E.fmt_mean(fm), R.E.fmt(fm, fs).split("$\\pm$")[-1] if fm is not None else "--",
                   R.E.fmt_mean(R.E.ms(xs["best"])[0]))
            if (sc, cid) not in table_cells:
                bad.append(f"{cid} {sc}: no cell in the main.tex block")
            elif table_cells[(sc, cid)] != got:
                bad.append(f"{cid} {sc}: payload final mean/std/best mean {got} != main.tex {table_cells[(sc, cid)]}")
    return bad


def check_d(fig, D):
    """(iii) row D against the control's two arms as read by arm_rows() (D, the drawn values, must equal them): five seeds per cell,
    and the drawn cells on CONTROL_SC equal those recomputed from the files."""
    bad = []
    want = {k: v for k, v in arm_rows().items() if k[0] in CONTROL_SC}
    if D != want:
        bad.append("the control values drawn differ from the arms' per_seed.csv files")
    for sc in CONTROL_SC:
        for rule in RULES:
            if len(want.get((sc, rule), {})) != len(SEEDS):
                bad.append(f"D {sc} {rule}: the control arm has {len(want.get((sc, rule), {}))} seeds")
    return bad + check_cells(fig, expected_d(want), None, rows=CONTROL[0])


def problems(A, T, t, main_text, fig=None, D=None, rows=None, name=NAME):
    """Every check; returns the list of problems (empty = OK). D None: row D is not checked against the arm (synthetic tests).
    rows: the rows the figure must show (default: those it was built with, FULL_ROWS when it is built here); name: the file name its
    printed size is checked under."""
    bad = list(P.problems(T))
    own = fig is None
    fig = fig or build(A, T, D, rows)
    rows = rows_of(fig) if rows is None else rows
    try:
        try:
            cells = parse_block(main_text)
        except (ValueError, KeyError, AttributeError) as e:
            return bad + [f"main.tex block unreadable: {e!r}"]
        bad += check_table(t, cells)
        bad += check_a(fig, t, cells, emitter_counts(t))
        bad += row_problems(fig, rows)
        if D is not None:
            bad += check_d(fig, D)
        bad += check_marks(fig)
        bad += geometry_problems(fig)
        bad += L.figure_problems(fig, name)
    finally:
        if own:
            plt.close(fig)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--main", default=os.path.join(L.ROOT, "opendiscovery_ai", "supplementary.tex"), help="the tex file whose V6_RECIPE block --check compares with")
    a = ap.parse_args(argv)
    try:
        A, t = load_a()
    except R.Refuse as e:
        print(f"XX emit_recipe_table refuses: {e}")
        return 1
    T = P.table()
    D = load_d()
    text = open(a.main, encoding="utf-8").read()
    bad, figs = [], []
    for name, rows in VARIANTS:
        fig = build(A, T, D, rows)
        figs.append((name, rows, fig))
        bad += [f"{name}: {b}" for b in problems(A, T, t, text, fig=fig, D=D, rows=rows, name=name)]
    if a.check:
        for b in bad:
            print("XX", b)
        for name, rows, fig in figs:
            cells, na, _c = read_cells(fig)
            print(f"{name}: rows {rows} x {len(L.SCEN)} scenarios: {len(cells)} cells read back (shade step, printed seeds), "
                  f"{len(na)} not-run dashes")
            plt.close(fig)
        print(f"(the {len(L.LIB)} libraries are plot_v6_library.py's figure)")
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    for name, _rows, fig in figs:
        L.save(fig, name)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
