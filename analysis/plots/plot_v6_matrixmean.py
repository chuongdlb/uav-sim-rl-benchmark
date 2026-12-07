#!/usr/bin/env python3
"""The benchmark matrix as a shaded table: one cell per stack, scenario and algorithm, the five-seed mean and sample SD of the
final-checkpoint headline printed in the cell (the PI r72, 2026-11-06; replaces the seed-bar figure of plot_v6_seedbars.py).

    .venv/bin/python experiments/plot_v6_matrixmean.py [--check] [--tex opendiscovery_ai/supplementary.tex]

Layout, set in points at the printed size (1 data unit = 1 pt; 357 pt drawn, 372 pt = \\textwidth after the 0.1 in crop pad): columns S1.S8 with the
scenario name under each label; rows the five stacks in the matrix order, PPO above TD3. A cell is filled in its stack's own colour,
from a pale tint at 1 % to the stack colour at 100 %, linearly in CIELAB lightness and chroma, so a darker cell is a higher mean in
every row. A cell whose five seeds all score 0 is white with a grey border and a grey 0. Text in a cell is the mean and, in a lighter
ink, "±SD", both 8 pt; the ink turns white where the fill is dark (CIELAB L < 60). Every letter is 8 pt Helvetica (journal rule).

Marks (r98, the PI 2026-11-23: the heat map replaces Table 4 in the main article): a raised dagger after the number of an S5 or S6 cell
whose final mean is not 10 points above the stack's blind floor and that would otherwise read as a success, a raised double dagger on
ProjectAirSim S3 TD3 while tables/relabel5m.json holds five rl5m seeds at or above 50. Both come from emit_main_matrix.marks, the function
that sets them in the table rows, fed with the same detected-ahead stacks (emit_main_matrix.ahead) and the same per-seed finals.

Attained dot (r99, the PI 2026-11-23): a small filled dot in the top-left corner of every attained cell (some seed of the five at or above 50 at
the final checkpoint and, on S5 and S6, a five-seed mean at least 10 points above the stack's blind floor; blind_floor.attained_reliable_cell,
the rubric's own function), dark on a light fill, white on a dark one, with its key line under the two mark lines.

Data: per-seed values from analysis/inputs/tables/figure_inputs/cells_per_seed.csv through figlib_v6.cells (as every seed figure);
the V6_MATRIX block of --tex (default the supplement), whose mean and SD per cell must equal the seeds' (to the block's one decimal).
--check reads every cell, number, label and the key back from the figure's own artists (gids) and compares them with the seeds and
the block, the colours with the ramp, the places with the layout, plus lettering and printed size. Exit 1 on any mismatch.
Writes opendiscovery_ai/figures/matrix_mean.{pdf,png} when run without --check.
"""
import argparse
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.image import AxesImage
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.text import Text

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402
import plot_v6_heatmap as H  # noqa: E402  (block parsers)
sys.path.insert(0, os.path.join(L.ROOT, "analysis"))
import emit_main_matrix as EM  # noqa: E402  (marks(): the daggers of the paper's blind-floor rule, one source with the table rows)
import blind_floor as BF  # noqa: E402  (attained_reliable_cell: the paper's rule of "attained", the module the rubric uses)

NAME = "matrix_mean"
DEFAULT_TEX = H.DEFAULT_TEX
STACKS, SCENS, ALGOS = H.STACKS, H.SCENS, H.ALGOS
STACK_NAME = {"gpb": "gym-pybullet", "cf": "CrazyFlow", "fm": "Flightmare", "il": "IsaacLab", "pas": "ProjectAirSim"}
SCEN_SHORT = {"S1": "Waypoint", "S2": "Random\nwaypoint", "S3": "Figure-8", "S4": "Gates", "S5": "Obstacles",
              "S6": "Obstacle\ngates", "S7": "Maze", "S8": "Pursuit"}
ALGO_LABEL = {"ppo": "(a) PPO", "td3": "(b) TD3"}   # r12 (journal rule): panels lettered (a), (b)
# r12 (journal rule: no caption text inside artwork): the rotated figure draws no key lines; their text is in the caption
ROT_KEYS_IN_CAPTION = True

# layout, points
WPT = 357.0                          # drawing width: the tight crop adds 0.1 in each side, so 357 + 14.4 <= \textwidth (372 pt = 5.15 in): saved at print size
LAB_W = 54.0                         # label column (widest stack name 49 pt + 4 pt pad; r72 review NIT-1)
CW = (WPT - LAB_W) / 8               # scenario column, 37.75
RH = 17.0                            # row pitch
GAP = 2.2                            # gap between filled cells
PG = 16.0                            # gap between the PPO and TD3 blocks
HEAD = 30.0                          # header band
TOP = HEAD + 12.0                    # first row of the PPO block
KEY = 30.0
KEY3 = 3                            # key lines under the ramp: dagger, double dagger, attained dot
KEY2 = 12.0                          # pitch of each of the two mark lines of the key (one line per mark, left-aligned, so the key never
                                     # overhangs the drawing: a wider key would widen the saved PDF and shrink the 8 pt lettering)
FIG_H = TOP + 2 * 5 * RH + PG + KEY + 12.0 + KEY3 * KEY2
TABLE_BOTTOM = TOP + 2 * 5 * RH + PG      # lower edge of the last TD3 row
VARIANTS = ("full", "lean", "lean_nokey")  # full: the paper's figure; lean: no daggers, no ramp key, one attained line; lean_nokey: no text under the table
LEAN_KEY_Y = TABLE_BOTTOM + 7.0           # centre of the one key line of the lean variant, 7 pt under the last row
LEAN_H = {"lean": LEAN_KEY_Y + 6.0, "lean_nokey": TABLE_BOTTOM}


def fig_height(variant="full"):
    return FIG_H if variant == "full" else LEAN_H[variant]
DOT_R = 1.4                          # the attained dot of the standard orientation: 2.8 pt across, in the top-left corner of the fill
DOT_OFF = (3.2, 3.0)                 # centre of the dot from the fill's top-left corner
ROT_DOT_R = 2.0                      # the rotated heat map (the paper's figure): 4 pt across, so the dot survives a screen render; its cells are wide enough
ROT_DOT_OFF = (3.6, 3.3)             # (RCW wide): centre from the fill's top-left corner
ROT_PAIR_DX = -5.5                   # r15: the mean and ±SD of a rotated cell move left by this much to leave the right edge to "k/5"
ROT_DEC_DX = 1.5                     # r15: extra shift left of a one-decimal pair ("5.2 ±11.1"), the widest, so "k/5" still clears it
ROT_K_PAD = 1.5                      # r15: "k/5" (seeds at or above 50) is right-aligned this far inside the fill's right edge
ROT_K_GAP = 3.0                      # r15: least clear distance (pt, along x) between the ±SD and "k/5"
K_FLOOR = 50.0                       # a seed counts as a success from this headline value up (the rubric's 50)
DOT_INK = {False: "#333333", True: "#ffffff"}      # on a light / dark fill (same CIELAB L < 60 rule as the number)
MARK_UP = 2.8                        # a raised mark sits this many points above the number's line
ZERO_EDGE = "#d4d4d4"
ZERO_INK = "#a0a0a0"
DARK_L = 60.0                        # white ink below this CIELAB lightness
L_LO = 94.0                          # lightness of the palest tint (1 %)
INK = {False: ("#111111", "#333333"), True: ("#ffffff", "#f4f7fa")}     # (mean, SD) ink on a light / dark fill (r72 review NIT-2)

# the stack hues of the paper's grammar, spelled out here rather than read from figlib_v6.STACK_COLOR, so the check also notices a
# figure drawn in other colours
STACK_HUE = {"gpb": L.TABLEAU_BLUE, "cf": L.TABLEAU_ORANGE, "fm": L.TABLEAU_TEAL, "il": L.TABLEAU_PURPLE, "pas": L.TABLEAU_RED}


# --------------------------------------------------------------------------------------------------------------- colour
_M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_WP = np.array([0.95047, 1.0, 1.08883])


def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _gam(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def to_lab(rgb):
    xyz = _M @ _lin(rgb) / _WP
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def from_lab(lab):
    fy = (lab[0] + 16) / 116
    f = np.array([fy + lab[1] / 500, fy, fy - lab[2] / 200])
    xyz = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) / (24389 / 27)) * _WP
    return tuple(float(v) for v in _gam(np.linalg.inv(_M) @ xyz))


def ramp(hue, v):
    """(rgb, CIELAB lightness) of value v in (0, 100] on the stack hue: lightness from L_LO to the hue's own, chroma from 18 % to 100 %
    of the hue's, both linear in v."""
    end = to_lab(mcolors.to_rgb(hue))
    t = min(max(float(v), 0.0), 100.0) / 100.0
    c = 0.18 + 0.82 * t
    lt = L_LO + (end[0] - L_LO) * t
    return from_lab((lt, end[1] * c, end[2] * c)), lt


# --------------------------------------------------------------------------------------------------------------- data
def seeds_of(C):
    """{(sc, algo, stack): final[5]} from figlib_v6.cells()."""
    return {(sc, algo, k): C[(k, sc, algo, "final")] for sc in SCENS for algo in ALGOS for k in STACKS if (k, sc, algo, "final") in C}


SD_RE = re.compile(r"\$\\pm\$(-?\d+(?:\.\d+)?)")


def parse_sd(text):
    """{(sc, algo, stack): SD as printed in the V6_MATRIX block} for every run cell (the cell grammar of plot_v6_heatmap.parse_matrix)."""
    body = H.block(text, "MATRIX")
    out, sc = {}, None
    for line in body.splitlines():
        if not line.strip():
            continue
        line = re.sub(r"\\addlinespace\[[^\]]*\]", "", line).strip()
        line = re.sub(r"\\\\\s*$", "", line).strip()
        fields = [f.strip() for f in re.split(r"(?<!\\)&", line)]
        if fields[0]:
            sc = re.match(r"(S\d)\b", H.pretty_label(fields[0])).group(1)
        algo = fields[1].lower()
        for stack, raw in zip(STACKS, fields[2:]):
            mm = H.CELL_RE.fullmatch(raw)
            fin = re.sub(r"\\textbf\{(.*)\}", r"\1", mm.group("fin")) if mm else ""
            m = SD_RE.search(fin)
            if m:
                out[(sc, algo, stack)] = float(m.group(1))
    return out


def fmt(m, sd):
    """(mean text, SD text): whole numbers from a mean of 10 up, one decimal below it, so 0.8 does not print as "1" nor a 0.4 as the
    all-zero cell (r72 review NIT-4, r98 audit). The check reads the same function."""
    if m < 9.95:
        return f"{m:.1f}", f"\u00b1{sd:.1f}"
    return f"{m:.0f}", f"\u00b1{sd:.0f}"


def k_ok(fin):
    """Number of the seeds (of five) at or above K_FLOOR: the k of the "k/5" printed in a rotated cell."""
    return int(sum(float(v) >= K_FLOOR for v in fin))


def stats(fin):
    """(mean, sample SD over the five seeds, every seed exactly 0)."""
    a = np.asarray(fin, float)
    return float(a.mean()), float(a.std(ddof=1)), bool(np.all(a == 0.0))


GLYPH = {EM.DAGGER: "\u2020", EM.DDAGGER: "\u2021"}
PENDING_WORD = "pending"             # ROTOR (restructure 2026-11-28, decision b): the cell text of a TD3 cell without rotor-level data
KEY_DAGGER = "\u2020 a seed at or above 50, mean less than 10 points above the blind floor: not learned"       # D11 (2026-11-27): "attained" is "learned" in every displayed text
KEY_DDAGGER = "\u2021 five seeds track at 5 M with kills labeled as terminations"
KEY_ATTAINED = "\u2022 learned: a seed at or above 50; on S5 and S6 also a mean 10 points above the blind floor"      # the identifier keeps its name (D11 changes displayed text only)


def compute_marks(text, S):
    """{(sc, algo, stack): '\u2020' or '\u2021'} from emit_main_matrix.marks() over the supplement's matrix block (text), the per-seed
    finals S, the record of the relabel (refused unless five rl5m seeds are at or above 50: then no double dagger) and the stacks the
    V6_ORDERINGS block puts ahead of another."""
    cells, _metric = EM.parse(text)
    return {k: GLYPH[v] for k, v in EM.marks(cells, S, EM.relabel_ok(), {}).items()}


def attained_cells(S):
    """{(sc, algo, stack)} of the cells that are attained at the final checkpoint by the paper's rule: some seed of the five at or above
    50 and, on S5 and S6, a five-seed mean at least 10 points above the stack's blind floor (blind_floor.attained_reliable_cell, the
    function the rubric's counts go through; never re-implemented here)."""
    fl = BF.floors()
    return {k for k, v in S.items() if BF.attained_reliable_cell(v, k[2], k[0], fl=fl)[0]}


# --------------------------------------------------------------------------------------------------------------- geometry
def block_top(algo):
    return TOP + ALGOS.index(algo) * (5 * RH + PG)


def row_center(algo, j):
    return block_top(algo) + j * RH + RH / 2


def col_left(i):
    return LAB_W + i * CW


def _rect(**kw):
    return dict(boxstyle="round,pad=0,rounding_size=2.2", **kw)


def _extent(ax, t):
    """(left, right) end of the text t in data units (points) of ax."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    inv = ax.transData.inverted()
    return float(inv.transform((bb.x0, bb.y0))[0]), float(inv.transform((bb.x1, bb.y0))[0])


def _right_edge(ax, t):
    """Right end of the text t in data units (points) of ax."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    return float(ax.transData.inverted().transform((bb.x1, bb.y0))[0])


def build(cells, S, marks=None, attained=None, variant="full"):
    """cells: plot_v6_heatmap.parse_matrix's cells (a None mean is a not-run cell); S: seeds_of(figlib_v6.cells()); marks:
    compute_marks()'s {(sc, algo, stack): raised mark} (default none); attained: attained_cells()'s set, each member a dot in its
    fill's top-left corner (default none). variant: "full" (default, the paper's figure), "lean" (no daggers: marks are ignored; no ramp
    key; one key line, the attained dot's) or "lean_nokey" (as lean, no text under the table)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r} not in {VARIANTS}")
    lean = variant != "full"
    marks = {} if lean else (marks or {})
    attained = attained or set()
    L.style()
    fig_h = fig_height(variant)
    fig = plt.figure(figsize=(WPT / 72.27, fig_h / 72.27))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WPT)
    ax.set_ylim(fig_h, 0)
    ax.axis("off")
    for i, sc in enumerate(SCENS):
        cx = col_left(i) + CW / 2
        ax.text(cx, 9, sc, ha="center", va="center", fontweight="bold", gid=f"head|{sc}")
        ax.text(cx, 15.5, SCEN_SHORT[sc], ha="center", va="top", linespacing=0.95, gid=f"name|{sc}")
    for algo in ALGOS:
        ax.text(0, block_top(algo) - 6.5, ALGO_LABEL[algo], ha="left", va="center", fontweight="bold", gid=f"panel|{algo}")
        for j, k in enumerate(STACKS):
            yc = row_center(algo, j)
            ax.text(LAB_W - 4, yc, STACK_NAME[k], ha="right", va="center", gid=f"row|{algo}|{k}")
            for i, sc in enumerate(SCENS):
                x0, tag = col_left(i), f"{sc}|{algo}|{k}"
                if cells[(sc, algo, k)]["mean"] is None:
                    if cells[(sc, algo, k)].get("pending"):     # ROTOR (2026-11-28): a TD3 cell without rotor-level data
                        ax.text(x0 + CW / 2, yc, PENDING_WORD, ha="center", va="center", color=L.KEY, style="italic",
                                gid=f"pend|{tag}")
                        continue
                    ax.text(x0 + CW / 2, yc, "--", ha="center", va="center", color=L.KEY, gid=f"na|{tag}")
                    continue
                m, sd, zero = stats(S[(sc, algo, k)])
                if zero:
                    ax.add_patch(FancyBboxPatch((x0 + GAP / 2 + 0.3, yc - RH / 2 + GAP / 2 + 0.3), CW - GAP - 0.6, RH - GAP - 0.6,
                                                **_rect(fc="white", ec=ZERO_EDGE, lw=0.6), gid=f"cell|{tag}"))
                    z = ax.text(x0 + CW / 2, yc + 0.3, "0", ha="center", va="center", color=ZERO_INK, gid=f"zero|{tag}")
                    if (sc, algo, k) in marks:
                        z.set_x(x0 + CW / 2 - 2.0)
                        ax.text(_right_edge(ax, z) + 0.3, yc + 0.3 - MARK_UP, marks[(sc, algo, k)], ha="left", va="center",
                                color=ZERO_INK, gid=f"mark|{tag}")
                    continue
                fc, lt = ramp(L.STACK_COLOR[k], m)
                ax.add_patch(FancyBboxPatch((x0 + GAP / 2, yc - RH / 2 + GAP / 2), CW - GAP, RH - GAP, **_rect(fc=fc, ec="none"),
                                            gid=f"cell|{tag}"))
                ink, ink2 = INK[lt < DARK_L]
                if (sc, algo, k) in attained:
                    ax.add_patch(Circle((x0 + GAP / 2 + DOT_OFF[0], yc - RH / 2 + GAP / 2 + DOT_OFF[1]), DOT_R, fc=DOT_INK[lt < DARK_L],
                                        ec="none", gid=f"dot|{tag}"))
                mt, st = fmt(m, sd)
                dx = -2.5 if "." in mt else 1.5      # a one-decimal pair is wider; shift it so it stays inside the fill
                mean_t = ax.text(x0 + CW / 2 + dx, yc + 0.3, mt, ha="right", va="center", color=ink, gid=f"mean|{tag}")
                sd_t = ax.text(x0 + CW / 2 + dx + 0.5, yc + 0.3, st, ha="left", va="center", color=ink2, gid=f"sd|{tag}")
                if (sc, algo, k) in marks:           # the pair moves left by half the mark so the three read centred in the fill
                    for t in (mean_t, sd_t):
                        t.set_x(t.get_position()[0] - 3.2)
                    ax.text(_right_edge(ax, sd_t) + 0.3, yc + 0.3 - MARK_UP, marks[(sc, algo, k)], ha="left", va="center", color=ink,
                            gid=f"mark|{tag}")
    if lean:
        if variant == "lean":
            ax.text(0, LEAN_KEY_Y, KEY_ATTAINED, ha="left", va="center", gid="key|attained")
        return fig
    # key: one ramp per stack, stacked, 1-100 %; then the zero cell
    ky = FIG_H - KEY / 2 - 6 - 2 * KEY2
    kx, kw, kh = LAB_W + 2.4 * CW, 2.6 * CW, 12.0          # five 2.4 pt strips (r72 review NIT-3)
    xs = np.linspace(1, 100, 260)
    img = ax.imshow([[ramp(L.STACK_COLOR[k], v)[0] for v in xs] for k in STACKS], extent=(kx, kx + kw, ky + kh / 2, ky - kh / 2),
                    aspect="auto", interpolation="bilinear")
    img.set_gid("key|ramp")
    for val in (1, 50, 100):
        xx = kx + kw * (val - 1) / 99
        ax.plot([xx, xx], [ky + kh / 2, ky + kh / 2 + 2], color=L.KEY, lw=0.5)
        ax.text(xx, ky + kh / 2 + 3, f"{val}", ha="center", va="top", gid=f"key|tick|{val}")
    ax.text(kx - 5, ky, "Five-seed mean \u00b1 SD, %", ha="right", va="center", gid="key|label")
    ax.add_patch(FancyBboxPatch((kx + kw + 8, ky - kh / 2), 12, kh, **_rect(fc="white", ec=ZERO_EDGE, lw=0.6), gid="key|zero"))
    ax.text(kx + kw + 14, ky + 0.3, "0", ha="center", va="center", color=ZERO_INK, gid="key|zero0")
    ax.text(kx + kw + 24, ky, "all seeds 0", ha="left", va="center", gid="key|zerolabel")
    # the two raised marks, one line each under the ramp, left-aligned with the block labels
    y2 = ky + kh / 2 + 3 + 8 + 6
    ax.text(0, y2, KEY_DAGGER, ha="left", va="center", gid="key|dagger")
    ax.text(0, y2 + KEY2, KEY_DDAGGER, ha="left", va="center", gid="key|ddagger")
    ax.text(0, y2 + 2 * KEY2, KEY_ATTAINED, ha="left", va="center", gid="key|attained")
    return fig


# --------------------------------------------------------------------------------------------------------------- rotated layout
# the PI 2026-11-23 (preview): rows are the eight scenarios ("S1 Waypoint"), columns the five stacks; PPO above TD3, two stacked blocks,
# because two side-by-side blocks of five columns leave 27 pt per column, too narrow for "100 +-12" at 8 pt.
ORIENTS = ("standard", "rotated")
MARKS = ("none", "best", "detbest")
RLAB_W = 84.0                        # label column: "S2 Random waypoint" is 78 pt wide
RCW = (WPT - RLAB_W) / 5             # stack column, 54.6
RHDR = 16.0                          # the stack-name band over each block
RPG = 16.0                           # gap between the PPO and TD3 blocks
R_BLOCK = RHDR + 8 * RH
R_BOTTOM = 2 * R_BLOCK + RPG         # lower edge of the last TD3 row
R_KEY_Y = R_BOTTOM + 7.0
R_KEY_PITCH = 12.0
OUTLINE_INK = "#111111"
KEY_BEST = "bold, outlined: highest mean of the scenario within the algorithm"
KEY_DETBEST = "bold, outlined: detected ahead of another stack and behind none (detection rule)"
MARK_KEY = {"best": KEY_BEST, "detbest": KEY_DETBEST}
SC_LABEL = {sc: f"{sc} {SCEN_SHORT[sc].replace(chr(10), ' ')}" for sc in SCENS}


def rot_height(mark="none"):
    if ROT_KEYS_IN_CAPTION:
        return R_BOTTOM + 4.0
    return R_KEY_Y + 6.0 + (R_KEY_PITCH if mark != "none" else 0.0)


def rot_row_center(algo, i):
    return ALGOS.index(algo) * (R_BLOCK + RPG) + RHDR + i * RH + RH / 2


def rot_col_left(j):
    return RLAB_W + j * RCW


def best_cells(S, cells):
    """{(sc, algo, stack)}: per scenario and algorithm the stacks whose mean prints as the highest; none when every mean is 0.
    A tie is two means that print alike (fmt), so the marks never contradict the numbers read off the figure."""
    out = set()
    for sc in SCENS:
        for algo in ALGOS:
            ms = {k: stats(S[(sc, algo, k)])[0] for k in STACKS if cells[(sc, algo, k)]["mean"] is not None}
            top = max(ms.values())
            if top <= 0.0:
                continue
            out |= {(sc, algo, k) for k, m in ms.items() if fmt(m, 0.0)[0] == fmt(top, 0.0)[0]}
    return out


def detected_best_cells(text, S, cells):
    """{(sc, algo, stack)}: stacks the paper's detection rule (the V6_ORDERINGS pairs behind emit_main_matrix.ahead) puts ahead of at
    least one stack and that no pair puts behind another."""
    ah = EM.ahead(text)
    out = set()
    for (sc, algo), o in H.parse_orderings(text).items():
        beaten = {b for _, b in o["pairs"]}
        out |= {(sc, algo, a) for a in ah[(sc, algo)] - beaten}
    return out


def build_rot(cells, S, attained=None, mark="none", marked=None):
    """The rotated heat map (variant lean): rows scenarios, columns stacks, PPO block above TD3 block, one attained key line and, when
    mark is best/detbest, a second key line; marked cells (a set) get a bold mean and a 1 pt outline just outside the fill."""
    attained, marked = attained or set(), marked or set()
    L.style()
    fig_h = rot_height(mark)
    fig = plt.figure(figsize=(WPT / 72.27, fig_h / 72.27))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WPT)
    ax.set_ylim(fig_h, 0)
    ax.axis("off")
    for algo in ALGOS:
        y0 = ALGOS.index(algo) * (R_BLOCK + RPG)
        ax.text(0, y0 + 6.5, ALGO_LABEL[algo], ha="left", va="center", fontweight="bold", gid=f"panel|{algo}")
        for j, k in enumerate(STACKS):
            ax.text(rot_col_left(j) + RCW / 2, y0 + 6.5, STACK_NAME[k], ha="center", va="center", fontweight="bold", gid=f"head|{algo}|{k}")
        for i, sc in enumerate(SCENS):
            yc = rot_row_center(algo, i)
            ax.text(0, yc, SC_LABEL[sc], ha="left", va="center", gid=f"row|{algo}|{sc}")
            for j, k in enumerate(STACKS):
                x0, tag = rot_col_left(j), f"{sc}|{algo}|{k}"
                if cells[(sc, algo, k)]["mean"] is None:
                    if cells[(sc, algo, k)].get("pending"):     # ROTOR (2026-11-28): a TD3 cell without rotor-level data
                        ax.text(x0 + RCW / 2, yc, PENDING_WORD, ha="center", va="center", color=L.KEY, style="italic",
                                gid=f"pend|{tag}")
                        continue
                    ax.text(x0 + RCW / 2, yc, "--", ha="center", va="center", color=L.KEY, gid=f"na|{tag}")
                    continue
                m, sd, zero = stats(S[(sc, algo, k)])
                box = (x0 + GAP / 2, yc - RH / 2 + GAP / 2, RCW - GAP, RH - GAP)
                if zero:
                    ax.add_patch(FancyBboxPatch((box[0] + 0.3, box[1] + 0.3), box[2] - 0.6, box[3] - 0.6,
                                                **_rect(fc="white", ec=ZERO_EDGE, lw=0.6), gid=f"cell|{tag}"))
                    ax.text(x0 + RCW / 2, yc + 0.3, "0", ha="center", va="center", color=ZERO_INK, gid=f"zero|{tag}")
                    continue
                fc, lt = ramp(L.STACK_COLOR[k], m)
                ax.add_patch(FancyBboxPatch(box[:2], box[2], box[3], **_rect(fc=fc, ec="none"), gid=f"cell|{tag}"))
                ink, ink2 = INK[lt < DARK_L]
                if (sc, algo, k) in attained:
                    ax.add_patch(Circle((box[0] + ROT_DOT_OFF[0], box[1] + ROT_DOT_OFF[1]), ROT_DOT_R, fc=DOT_INK[lt < DARK_L], ec="none",
                                        gid=f"dot|{tag}"))
                mt, st = fmt(m, sd)
                dx = (-2.5 - ROT_DEC_DX if "." in mt else 1.5) + ROT_PAIR_DX     # a one-decimal pair is wider: it moves further left
                hit = (sc, algo, k) in marked
                ax.text(x0 + RCW / 2 + dx, yc + 0.3, mt, ha="right", va="center", color=ink, gid=f"mean|{tag}",
                        fontweight="bold" if hit else "normal")
                ax.text(x0 + RCW / 2 + dx + 0.5, yc + 0.3, st, ha="left", va="center", color=ink2, gid=f"sd|{tag}")
                ax.text(box[0] + box[2] - ROT_K_PAD, yc + 0.3, f"{k_ok(S[(sc, algo, k)])}/5", ha="right", va="center", color=ink2,
                        gid=f"k|{sc}|{algo}|{k}")
                if hit:       # outline centred 0.5 pt outside the fill, so its 1 pt stroke lies in the gap and never touches the number
                    ax.add_patch(FancyBboxPatch((box[0] - 0.5, box[1] - 0.5), box[2] + 1.0, box[3] + 1.0,
                                                boxstyle="round,pad=0,rounding_size=2.7", fc="none", ec=OUTLINE_INK, lw=1.0,
                                                gid=f"outline|{tag}"))
    if not ROT_KEYS_IN_CAPTION:
        ax.text(0, R_KEY_Y, KEY_ATTAINED, ha="left", va="center", gid="key|attained")
        if mark != "none":
            ax.text(0, R_KEY_Y + R_KEY_PITCH, MARK_KEY[mark], ha="left", va="center", gid="key|mark")
    return fig


# --------------------------------------------------------------------------------------------------------------- read back
def read_figure(fig):
    patches, texts, images = {}, {}, {}
    for p in fig.findobj(FancyBboxPatch):
        g = p.get_gid() or ""
        if g:
            patches[g] = (p.get_x(), p.get_y(), p.get_width(), p.get_height(), mcolors.to_hex(p.get_facecolor()),
                          mcolors.to_hex(p.get_edgecolor()) if p.get_linewidth() > 0 and p.get_edgecolor()[3] > 0 else None)
    for t in fig.findobj(Text):
        g = t.get_gid() or ""
        if g:
            x, y = t.get_position()
            texts[g] = (t.get_text(), float(x), float(y), mcolors.to_hex(t.get_color()), t.get_ha())
    dots = {}
    for d in fig.findobj(Circle):
        if d.get_gid():
            dots[d.get_gid()] = (float(d.center[0]), float(d.center[1]), float(d.get_radius()), mcolors.to_hex(d.get_facecolor()))
    for im in fig.findobj(AxesImage):
        if im.get_gid():
            images[im.get_gid()] = np.asarray(im.get_array())
    return {"patches": patches, "texts": texts, "images": images, "dots": dots}


def _hex(rgb):
    return mcolors.to_hex(rgb)


def _expect_left(i):
    """Left edge of scenario column i, from the layout numbers alone (54 pt label column, eight equal columns over 357 pt)."""
    return 54.0 + i * (357.0 - 54.0) / 8


def _expect_center_y(algo, j):
    """Centre of stack row j of the algo block: PPO block from 42 pt, rows 17 pt, TD3 block 5 rows + 16 pt lower."""
    return 42.0 + {"ppo": 0, "td3": 1}[algo] * (5 * 17.0 + 16.0) + j * 17.0 + 8.5


def _text_right(fig, tag):
    """Right end (points) of the number of cell tag: the SD, or the zero of an all-zero cell."""
    ax = fig.axes[0]
    for t in ax.texts:
        if t.get_gid() in (f"sd|{tag}", f"zero|{tag}"):
            return _right_edge(ax, t)
    return float("nan")


def check_figure(fig, cells, S, sds=None, marks=None, attained=None, variant="full"):
    """Every cell against the seeds (and the block's mean and SD when given), its colour against the ramp, its place against the
    layout; labels, heads and key. marks (when given): the raised marks the figure must carry, no more and no fewer, each after
    its own cell's number and inside its fill. attained (when given): the cells that carry the attained dot, no more and no fewer, each
    in its fill's top-left corner, in the number's ink, clear of the number and of the mark."""
    bad = []
    got = read_figure(fig)
    P, T = got["patches"], got["texts"]
    for i, sc in enumerate(SCENS):
        h, n = T.get(f"head|{sc}"), T.get(f"name|{sc}")
        cx = _expect_left(i) + (357.0 - 54.0) / 16
        if h is None or h[0] != sc or abs(h[1] - cx) > 1e-9:
            bad.append(f"column head {h} for {sc}")
        if n is None or n[0] != SCEN_SHORT[sc] or abs(n[1] - cx) > 1e-9:
            bad.append(f"scenario name {n} for {sc}")
    for algo in ALGOS:
        p = T.get(f"panel|{algo}")
        if p is None or p[0] != ALGO_LABEL[algo]:
            bad.append(f"block label {p} for {algo}")
        for j, k in enumerate(STACKS):
            r = T.get(f"row|{algo}|{k}")
            if r is None or r[0] != STACK_NAME[k] or abs(r[2] - _expect_center_y(algo, j)) > 1e-9:
                bad.append(f"row label {r} for {algo} {k}")
    for (sc, algo, k), cell in sorted(cells.items()):
        tag = f"{sc}|{algo}|{k}"
        name = f"{sc} {algo} {k}"
        i, j = SCENS.index(sc), STACKS.index(k)
        x_mid, y_mid = _expect_left(i) + (357.0 - 54.0) / 16, _expect_center_y(algo, j)
        if cell["mean"] is None:
            if cell.get("pending"):           # ROTOR: the word pending, no fill, no number, and no seeds for the cell
                pt = T.get(f"pend|{tag}")
                if pt is None or pt[0] != PENDING_WORD or f"cell|{tag}" in P or f"na|{tag}" in T or (sc, algo, k) in S:
                    bad.append(f"{name}: a pending cell must show '{PENDING_WORD}', no fill, and have no per-seed values")
                continue
            if f"na|{tag}" not in T or f"cell|{tag}" in P:
                bad.append(f"{name}: a not-run cell must show '--' and no fill")
            continue
        if (sc, algo, k) not in S:
            bad.append(f"{name}: no per-seed values")
            continue
        m, sd, zero = stats(S[(sc, algo, k)])
        if abs(m - float(cell["mean"])) > 0.051:
            bad.append(f"{name}: per-seed mean {m:.2f} != matrix block mean {cell['mean']}")
        if sds is not None and (sc, algo, k) in sds and abs(sd - sds[(sc, algo, k)]) > 0.051:
            bad.append(f"{name}: per-seed SD {sd:.2f} != matrix block SD {sds[(sc, algo, k)]}")
        c = P.get(f"cell|{tag}")
        if c is None:
            bad.append(f"{name}: no cell")
            continue
        if abs(c[0] + c[2] / 2 - x_mid) > 1e-6 or abs(c[1] + c[3] / 2 - y_mid) > 1e-6:
            bad.append(f"{name}: cell centred at ({c[0] + c[2] / 2:.2f}, {c[1] + c[3] / 2:.2f}), expected ({x_mid:.2f}, {y_mid:.2f})")
        if zero:
            z = T.get(f"zero|{tag}")
            if c[4] != "#ffffff" or c[5] != ZERO_EDGE or z is None or z[0] != "0" or z[3] != ZERO_INK:
                bad.append(f"{name}: every seed 0, but the cell is {c[4]} / {c[5]} with {z}")
            if f"mean|{tag}" in T or f"sd|{tag}" in T:
                bad.append(f"{name}: every seed 0, but a mean or SD is printed")
            continue
        if f"zero|{tag}" in T or c[4] == "#ffffff":
            bad.append(f"{name}: a seed scores above 0 (mean {m:.2f}) but the cell is drawn as all-zero")
        want, lt = ramp(STACK_HUE[k], m)
        if c[4] != _hex(want):
            bad.append(f"{name}: fill {c[4]} != {_hex(want)} for mean {m:.2f} on the {k} ramp")
        mt, st = T.get(f"mean|{tag}"), T.get(f"sd|{tag}")
        ink, ink2 = INK[lt < DARK_L]
        want_m, want_s = fmt(m, sd)            # one source of truth for the number format
        if mt is None or mt[0] != want_m or mt[3] != ink:
            bad.append(f"{name}: mean text {mt}, expected '{want_m}' in {ink}")
        if st is None or st[0] != want_s or st[3] != ink2:
            bad.append(f"{name}: SD text {st}, expected '{want_s}' in {ink2}")
        if mt is not None and st is not None and not (mt[1] < st[1] and abs(mt[2] - st[2]) < 1e-9 and mt[4] == "right" and st[4] == "left"):
            bad.append(f"{name}: mean and SD are not one line, mean left of SD")
    ax = fig.axes[0]
    ext = {t.get_gid(): _extent(ax, t) for t in ax.texts if t.get_gid()}
    for g, (x0, x1) in ext.items():                 # nothing overhangs the drawing: the saved PDF would widen and the 8 pt lettering shrink
        if x0 < -0.01 or x1 > WPT + 0.01:
            bad.append(f"{g}: text spans {x0:.1f}..{x1:.1f} pt, outside the drawing 0..{WPT:g}")
    for tag in (g.split("|", 1)[1] for g in P if g.startswith("cell|")):          # a cell's number (and mark) stays inside its fill
        c = P[f"cell|{tag}"]
        for kind in ("mean", "sd", "zero", "mark"):
            if f"{kind}|{tag}" in ext:
                x0, x1 = ext[f"{kind}|{tag}"]
                if x0 < c[0] + 1.0 - 1e-6 or x1 > c[0] + c[2] - 1.0 + 1e-6:
                    bad.append(f"{tag}: {kind} text spans {x0:.1f}..{x1:.1f}, fill {c[0]:.1f}..{c[0] + c[2]:.1f}")
    for kind in ("head", "name"):                   # neighbouring column heads and scenario names keep a gap
        for a_, b_ in zip(SCENS, SCENS[1:]):
            if f"{kind}|{a_}" in ext and f"{kind}|{b_}" in ext and ext[f"{kind}|{b_}"][0] - ext[f"{kind}|{a_}"][1] < 1.0:
                bad.append(f"{kind}s of {a_} and {b_} are closer than 1 pt")
    extra = {g.split("|", 1)[1] for g in P if g.startswith("cell|")} - {f"{sc}|{a}|{k}" for (sc, a, k), c in cells.items() if c["mean"] is not None}
    if extra:
        bad.append(f"cells drawn outside the block: {sorted(extra)[:4]}")
    if variant == "full":
        if "key|ramp" not in got["images"] or "key|zero" not in P or T.get("key|zerolabel", ("",))[0] != "all seeds 0":
            bad.append("the key (ramp, zero cell, 'all seeds 0') is incomplete")
        if T.get("key|dagger", ("",))[0] != KEY_DAGGER or T.get("key|ddagger", ("",))[0] != KEY_DDAGGER:
            bad.append("the key lacks the dagger and double dagger entries")
        if T.get("key|attained", ("",))[0] != KEY_ATTAINED:
            bad.append("the key lacks the attained entry")
    else:
        extra_key = [g for g in list(T) + list(P) + list(got["images"]) if g.startswith("key|") and g != "key|attained"]
        if extra_key or (variant == "lean") != ("key|attained" in T) or (variant == "lean" and T["key|attained"][0] != KEY_ATTAINED):
            bad.append(f"{variant}: key must be {'the attained line only' if variant == 'lean' else 'absent'}, found {sorted(extra_key)}")
        loose = [g for g in T if g.startswith("mark|")]
        if loose:
            bad.append(f"{variant}: no daggers expected, found {loose}")
    if attained is not None:
        bad += _dot_problems(fig, got, attained)
    if marks is not None:
        drawn = {g.split("|", 1)[1]: v for g, v in T.items() if g.startswith("mark|")}
        want = {f"{sc}|{a}|{k}": v for (sc, a, k), v in marks.items()}
        if {t: v[0] for t, v in drawn.items()} != want:
            bad.append(f"raised marks drawn {sorted((t, v[0]) for t, v in drawn.items())} != expected {sorted(want.items())}")
        for tag, v in drawn.items():
            c = P.get(f"cell|{tag}")
            num_t = T.get(f"sd|{tag}") or T.get(f"zero|{tag}")
            if c is None or num_t is None:
                bad.append(f"mark {tag}: no cell or number to follow")
                continue
            ext = _text_right(fig, tag)
            if not (v[1] > ext - 1e-6 and v[1] + 4.6 < c[0] + c[2]):
                bad.append(f"mark {tag}: at x={v[1]:.1f}, number ends {ext:.1f}, cell ends {c[0] + c[2]:.1f}: it collides or leaves the fill")
    return bad


def _expect_rot(algo, i, j):
    """(x centre, y centre) of the cell of scenario row i, stack column j in the rotated layout, from the layout numbers alone: 84 pt
    label column, five equal columns over 357 pt; PPO block from 0 (16 pt header, eight 17 pt rows), TD3 block 16 pt lower."""
    return 84.0 + j * (357.0 - 84.0) / 5 + (357.0 - 84.0) / 10, \
        {"ppo": 0, "td3": 1}[algo] * (16.0 + 8 * 17.0 + 16.0) + 16.0 + i * 17.0 + 8.5


def check_rot(fig, cells, S, sds=None, attained=None, mark="none", marked=None):
    """The rotated figure against the seeds, the block, the ramp and the layout; the marked cells carry a bold mean and an outline, no
    other cell does; every number stays clear of its fill's edge, dot and outline; the key lines are the attained line and (with a
    mark) the mark line, exactly."""
    bad = []
    got = read_figure(fig)
    P, T = got["patches"], got["texts"]
    for algo in ALGOS:
        p = T.get(f"panel|{algo}")
        if p is None or p[0] != ALGO_LABEL[algo]:
            bad.append(f"block label {p} for {algo}")
        for j, k in enumerate(STACKS):
            h = T.get(f"head|{algo}|{k}")
            if h is None or h[0] != STACK_NAME[k] or abs(h[1] - _expect_rot(algo, 0, j)[0]) > 1e-9:
                bad.append(f"column head {h} for {algo} {k}")
        for i, sc in enumerate(SCENS):
            r = T.get(f"row|{algo}|{sc}")
            if r is None or r[0] != f"{sc} {SCEN_SHORT[sc].replace(chr(10), ' ')}" or abs(r[2] - _expect_rot(algo, i, 0)[1]) > 1e-9:
                bad.append(f"row label {r} for {algo} {sc}")
    marked = marked if marked is not None else set()
    for (sc, algo, k), cell in sorted(cells.items()):
        tag, name = f"{sc}|{algo}|{k}", f"{sc} {algo} {k}"
        x_mid, y_mid = _expect_rot(algo, SCENS.index(sc), STACKS.index(k))
        if cell["mean"] is None:
            if cell.get("pending"):           # ROTOR: the word pending, no fill, no number, and no seeds for the cell
                pt = T.get(f"pend|{tag}")
                if pt is None or pt[0] != PENDING_WORD or f"cell|{tag}" in P or f"na|{tag}" in T or (sc, algo, k) in S:
                    bad.append(f"{name}: a pending cell must show '{PENDING_WORD}', no fill, and have no per-seed values")
                continue
            if f"na|{tag}" not in T or f"cell|{tag}" in P:
                bad.append(f"{name}: a not-run cell must show '--' and no fill")
            continue
        m, sd, zero = stats(S[(sc, algo, k)])
        if abs(m - float(cell["mean"])) > 0.051:
            bad.append(f"{name}: per-seed mean {m:.2f} != matrix block mean {cell['mean']}")
        if sds is not None and (sc, algo, k) in sds and abs(sd - sds[(sc, algo, k)]) > 0.051:
            bad.append(f"{name}: per-seed SD {sd:.2f} != matrix block SD {sds[(sc, algo, k)]}")
        c = P.get(f"cell|{tag}")
        if c is None:
            bad.append(f"{name}: no cell")
            continue
        if abs(c[0] + c[2] / 2 - x_mid) > 1e-6 or abs(c[1] + c[3] / 2 - y_mid) > 1e-6:
            bad.append(f"{name}: cell centred at ({c[0] + c[2] / 2:.2f}, {c[1] + c[3] / 2:.2f}), expected ({x_mid:.2f}, {y_mid:.2f})")
        o = P.get(f"outline|{tag}")
        if ((sc, algo, k) in marked) != (o is not None):
            bad.append(f"{name}: outline {'drawn' if o else 'missing'} but the cell is {'not ' if (sc, algo, k) not in marked else ''}marked")
        if o is not None and o[5] != OUTLINE_INK:
            bad.append(f"{name}: outline ink {o[5]}")
        if o is not None and not (abs(o[0] - (c[0] - 0.5)) < 1e-6 and abs(o[1] - (c[1] - 0.5)) < 1e-6 and abs(o[2] - (c[2] + 1.0)) < 1e-6
                                  and abs(o[3] - (c[3] + 1.0)) < 1e-6):
            bad.append(f"{name}: outline is not the fill grown by 0.5 pt on every side")
        if zero:
            z = T.get(f"zero|{tag}")
            if c[4] != "#ffffff" or c[5] != ZERO_EDGE or z is None or z[0] != "0" or z[3] != ZERO_INK:
                bad.append(f"{name}: every seed 0, but the cell is {c[4]} / {c[5]} with {z}")
            if f"mean|{tag}" in T or f"sd|{tag}" in T or o is not None:
                bad.append(f"{name}: every seed 0, but a mean, SD or outline is drawn")
            continue
        want, lt = ramp(STACK_HUE[k], m)
        if f"zero|{tag}" in T or c[4] == "#ffffff" or c[4] != _hex(want):
            bad.append(f"{name}: fill {c[4]} != {_hex(want)} for mean {m:.2f} on the {k} ramp")
        mt, st = T.get(f"mean|{tag}"), T.get(f"sd|{tag}")
        ink, ink2 = INK[lt < DARK_L]
        want_m, want_s = fmt(m, sd)
        if mt is None or mt[0] != want_m or mt[3] != ink:
            bad.append(f"{name}: mean text {mt}, expected '{want_m}' in {ink}")
        if st is None or st[0] != want_s or st[3] != ink2:
            bad.append(f"{name}: SD text {st}, expected '{want_s}' in {ink2}")
        if mt is not None and st is not None and not (mt[1] < st[1] and abs(mt[2] - st[2]) < 1e-9 and mt[4] == "right" and st[4] == "left"):
            bad.append(f"{name}: mean and SD are not one line, mean left of SD")
        kt = T.get(f"k|{tag}")                          # r15: seeds at or above 50, "k/5", in the SD's ink, right-aligned on the number's line
        want_k = f"{k_ok(S[(sc, algo, k)])}/5"
        if kt is None or kt[0] != want_k or kt[3] != ink2 or kt[4] != "right" or (st is not None and abs(kt[2] - st[2]) > 1e-9):
            bad.append(f"{name}: seed count text {kt}, expected '{want_k}' in {ink2}, right-aligned on the number's line")
    for g in T:
        if g.startswith("k|") and (tuple(g.split("|")[1:]) not in {(sc, a, k) for (sc, a, k), c in cells.items() if c["mean"] is not None}
                                   or f"zero|{g[2:]}" in T):
            bad.append(f"{g}: a seed count is drawn on a cell that is all-zero, pending or not run")
    ax = fig.axes[0]
    for t in ax.texts:                                  # weight: bold exactly on the marked cells' means
        g = t.get_gid() or ""
        if g.startswith("mean|"):
            tag = g.split("|", 1)[1]
            want_bold = tuple(tag.split("|")) in marked
            if (t.get_fontweight() in ("bold", 700)) != want_bold:
                bad.append(f"{tag}: mean is {'bold' if not want_bold else 'not bold'}, expected the opposite")
        elif g.startswith("sd|") and t.get_fontweight() not in ("normal", 400):
            bad.append(f"{g}: SD must stay regular")
    ext = {t.get_gid(): _extent(ax, t) for t in ax.texts if t.get_gid()}
    for g, (x0, x1) in ext.items():
        if x0 < -0.01 or x1 > WPT + 0.01:
            bad.append(f"{g}: text spans {x0:.1f}..{x1:.1f} pt, outside the drawing 0..{WPT:g}")
    for tag in (g.split("|", 1)[1] for g in P if g.startswith("cell|")):
        c = P[f"cell|{tag}"]
        for kind in ("mean", "sd", "zero", "k"):
            if f"{kind}|{tag}" in ext:
                x0, x1 = ext[f"{kind}|{tag}"]
                if x0 < c[0] + 1.0 - 1e-6 or x1 > c[0] + c[2] - 1.0 + 1e-6:
                    bad.append(f"{tag}: {kind} text spans {x0:.1f}..{x1:.1f}, fill {c[0]:.1f}..{c[0] + c[2]:.1f}")
        if f"k|{tag}" in ext and f"sd|{tag}" in ext and ext[f"k|{tag}"][0] - ext[f"sd|{tag}"][1] < ROT_K_GAP - 1e-6:
            bad.append(f"{tag}: seed count starts {ext[f'k|{tag}'][0]:.1f}, only {ext[f'k|{tag}'][0] - ext[f'sd|{tag}'][1]:.1f} pt after the SD "
                       f"(least {ROT_K_GAP} pt)")
    for algo in ALGOS:                                  # neighbouring column heads keep a gap; row labels stay left of the first column
        for a_, b_ in zip(STACKS, STACKS[1:]):
            if ext[f"head|{algo}|{b_}"][0] - ext[f"head|{algo}|{a_}"][1] < 4.0:
                bad.append(f"heads of {a_} and {b_} ({algo}) are closer than 4 pt")
        for sc in SCENS:
            if ext[f"row|{algo}|{sc}"][1] > RLAB_W - 4.0 + 1e-6:
                bad.append(f"row label {sc} ({algo}) reaches {ext[f'row|{algo}|{sc}'][1]:.1f}, within 4 pt of the first column")
    extra = {g.split("|", 1)[1] for g in P if g.startswith("cell|")} - {f"{sc}|{a}|{k}" for (sc, a, k), c in cells.items() if c["mean"] is not None}
    if extra:
        bad.append(f"cells drawn outside the block: {sorted(extra)[:4]}")
    keys = sorted(g for g in list(T) + list(P) + list(got["images"]) if g.startswith("key|"))
    if ROT_KEYS_IN_CAPTION:
        if keys:
            bad.append(f"rotated figure carries key lines {keys}; their text belongs in the caption")
    elif keys != (["key|attained"] if mark == "none" else ["key|attained", "key|mark"]):
        bad.append(f"rotated key lines {keys} for mark={mark}")
    elif T["key|attained"][0] != KEY_ATTAINED or (mark != "none" and T["key|mark"][0] != MARK_KEY[mark]):
        bad.append("rotated key text differs from the key constants")
    if attained is not None:
        bad += _dot_problems(fig, got, attained, want_r=ROT_DOT_R)
    return bad


def _box(ax, t):
    """(x0, x1, y0, y1) of the text t in data units (points) of ax, y0 the upper edge (the y axis points down)."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    inv = ax.transData.inverted()
    (xa, ya), (xb, yb) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
    return min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)


def _dot_problems(fig, got, attained, want_r=DOT_R):
    """The dots drawn are exactly the attained cells'; each sits in the top-left corner of its fill, wholly inside it, in the ink of the
    number (dark on a light fill, white on a dark one), and clear (1.5 pt, along x or along y) of the number and of the raised mark."""
    bad = []
    P, T, D = got["patches"], got["texts"], got["dots"]
    want = {f"dot|{sc}|{a}|{k}" for (sc, a, k) in attained}
    if set(D) != want:
        bad.append(f"attained dots drawn {sorted(set(D) - want)} extra, {sorted(want - set(D))} missing")
    ax = fig.axes[0]
    texts = {t.get_gid(): t for t in ax.texts if t.get_gid()}
    for g, (cx, cy, rr, col) in D.items():
        tag = g.split("|", 1)[1]
        c = P.get(f"cell|{tag}")
        if c is None:
            bad.append(f"dot {tag}: no cell")
            continue
        if abs(rr - want_r) > 1e-9:
            bad.append(f"dot {tag}: radius {rr:.2f} != {want_r}")
        if not (cx - rr >= c[0] + 1.0 - 1e-6 and cy - rr >= c[1] + 1.0 - 1e-6 and cx - c[0] < c[2] / 2 and cy - c[1] < c[3] / 2):
            bad.append(f"dot {tag}: centre ({cx:.1f}, {cy:.1f}) is not inside the top-left corner of the fill {c[0]:.1f}, {c[1]:.1f}")
        if f"mean|{tag}" not in T:
            bad.append(f"dot {tag}: the cell prints no number (an all-zero cell is never attained)")
            continue
        want_col = DOT_INK[INK[False][0] != T[f"mean|{tag}"][3]]
        if col != want_col or c[4] == "#ffffff":
            bad.append(f"dot {tag}: {col} on fill {c[4]}, expected {want_col}")
        for kind in ("mean", "sd", "mark", "k"):
            if f"{kind}|{tag}" in texts:
                x0, x1, y0, y1 = _box(ax, texts[f"{kind}|{tag}"])
                gx = max(x0 - (cx + rr), (cx - rr) - x1)
                gy = max(y0 - (cy + rr), (cy - rr) - y1)
                if max(gx, gy) < 1.5:
                    bad.append(f"dot {tag}: collides with the {kind} text (gap {gx:.1f} pt along x, {gy:.1f} pt along y)")
    return bad


def stale_problems(fig, path=None):
    """The committed PNG must be the figure this code draws from these inputs (r72 review NIT-5): render the same way L.save does and
    compare pixels. A missing file is a problem only when the paper includes the figure (default path) or an explicit path was named."""
    import io
    import matplotlib.image as mimg
    explicit = path is not None
    path = path or os.path.join(L.FIGDIR, f"{NAME}.png")
    if not os.path.exists(path):
        return [f"{path} missing"] if (explicit or L.include_status(NAME)[2]) else []
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    buf.seek(0)
    a, b = mimg.imread(buf), mimg.imread(path)
    if a.shape != b.shape or not np.array_equal(a, b):
        return [f"{path} is stale: it differs from the figure drawn now (re-run without --check)"]
    return []


def problems(fig, text, S, marks=None, attained=None, variant="full", orient="standard", mark="none", marked=None):
    try:
        _, cells = H.parse_matrix(text)
        sds = parse_sd(text)
    except (ValueError, AttributeError) as e:
        return [f"block unreadable: {e}"]
    if orient == "rotated":
        return check_rot(fig, cells, S, sds, attained, mark, marked) + L.figure_problems(fig, NAME)
    return check_figure(fig, cells, S, sds, marks, attained, variant) + L.figure_problems(fig, NAME)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tex", default=DEFAULT_TEX, help="the tex file holding the V6_MATRIX block")
    ap.add_argument("--variant", choices=VARIANTS, default="lean",
                    help="lean (default, the paper's figure since the PI chose it on 2026-11-23): no daggers, no ramp key, one attained key line; full: the r98-r99 figure; lean_nokey: no text under the table")
    ap.add_argument("--orient", choices=ORIENTS, default="rotated",
                    help="rotated (default, the paper's figure since the PI chose (c) on 2026-11-24): rows scenarios, columns stacks, PPO block above TD3 block; standard: rows stacks, columns S1..S8; rotated is lean only")
    ap.add_argument("--mark", choices=MARKS, default="detbest",
                    help="rotated only: best = bold and outline the highest mean of each scenario within each algorithm; detbest = the stacks the detection rule puts ahead of another and behind none")
    ap.add_argument("--out", default=None, help="output path (a .pdf/.png suffix is ignored: both are written); default opendiscovery_ai/figures/matrix_mean")
    a = ap.parse_args(argv)
    text = open(a.tex, encoding="utf-8").read()
    try:
        _, cells = H.parse_matrix(text)
    except ValueError as e:
        print(f"XX block unreadable: {e}")
        return 1
    S = seeds_of(L.cells())
    try:
        marks = {} if a.variant != "full" else compute_marks(text, S)
    except (ValueError, KeyError) as e:
        print(f"XX marks unreadable: {e}")
        return 1
    attained = attained_cells(S)
    marked = None
    if a.orient == "rotated":
        if a.variant != "lean":
            print("XX --orient rotated draws the lean variant only")
            return 1
        marked = {"none": set(), "best": lambda: best_cells(S, cells), "detbest": lambda: detected_best_cells(text, S, cells)}[a.mark]
        marked = marked() if callable(marked) else marked
        fig = build_rot(cells, S, attained, a.mark, marked)
    elif a.mark != "none" and a.mark != "detbest":
        print("XX --mark needs --orient rotated")
        return 1
    else:
        fig = build(cells, S, marks, attained, a.variant)
    bad = problems(fig, text, S, marks, attained, a.variant, a.orient, a.mark, marked)
    out = os.path.splitext(a.out)[0] if a.out else None
    if a.check:
        bad += stale_problems(fig, out + ".png" if out else None)
        plt.close(fig)
        for b in bad:
            print("XX", b)
        nz = sum(stats(v)[2] for v in S.values())
        print(f"{sum(c['mean'] is not None for c in cells.values())} cells, {nz} with every seed 0, marks {sorted(marks.items())}, {len(attained)} attained"
              + (f", {len(marked)} outlined" if marked else ""))
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    else:
        L.save(fig, NAME)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
