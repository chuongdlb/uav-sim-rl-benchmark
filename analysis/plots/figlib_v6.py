"""Shared grammar of the v6 data figures: order, palette, style, loaders, save. No data logic beyond reading the CSVs."""
import csv
import io
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def repo_root():
    d = os.environ.get("UAV_REPO") or os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):     # a directory in a clone, a file in a git worktree
        parent = os.path.dirname(d)
        if parent == d:
            raise RuntimeError("no .git marker above " + (os.environ.get("UAV_REPO") or __file__))
        d = parent
    return d


ROOT = repo_root()
IN = os.environ.get("FIG_IN") or os.path.join(ROOT, "analysis", "inputs", "tables", "figure_inputs")
SUMMARY = os.path.join(ROOT, "analysis", "inputs", "tables", "summary.json")
FIGDIR = os.environ.get("FIG_OUT") or os.path.join(ROOT, "opendiscovery_ai", "figures")

SIMS = [("gpb", "gym-pybullet"), ("cf", "CrazyFlow"), ("fm", "Flightmare"), ("il", "IsaacLab"),
        ("pas", "ProjectAirSim")]   # the matrix order; pas is the fifth stack (PPO and TD3)
SIMS4 = SIMS[:4]            # the four stacks with the full 64-cell matrix: the figures that have no pas data iterate these
ALGOS = [("ppo", "PPO"), ("td3", "TD3")]
# The scenario names, in ONE place: every figure label reads from here. They are the names of main.tex's scenario table,
# tab:scenarios (the PI 2026-10-28, "go" on the Fig. 1 alignment, item A); the generated supplement tables keep the lower-case
# set of analysis/inputs/emit_v6_tables.SCEN_NAME.
SCEN_NAME = {"S1": "S1 Waypoint", "S2": "S2 Random waypoint", "S3": "S3 Figure-8", "S4": "S4 Gates", "S5": "S5 Obstacles",
             "S6": "S6 Obstacle gates", "S7": "S7 Maze", "S8": "S8 Pursuit"}
SCEN_SHORT = SCEN_NAME
# the headline metric word under each name; S6 and S7 plot completion without contact
SCEN_METRIC = {"S1": "Reach", "S2": "Reach", "S3": "Track", "S4": "completion", "S5": "completion", "S6": "completion, no contact",
               "S7": "completion, no contact", "S8": "Catch"}
SCEN = [(sc, f"{SCEN_NAME[sc]}\n{SCEN_METRIC[sc]}") for sc in SCEN_NAME]
COURSE = ("S4", "S6", "S7")
TASK = ("S5", "S7", "S8")          # r73g: the task-reward arm's scenarios (kind "task" in cells_per_seed.csv)
SEEDS = ["1", "2", "3", "4", "5"]
# ---------------------------------------------------------------------------------------------------------------------------
# SYMBOL GRAMMAR (one for every v6 figure; every plot_v6_*.py takes its colours and shapes from this module, none writes a hex)
#   colour        = stack: gym-pybullet blue, CrazyFlow orange, Flightmare teal, IsaacLab purple, ProjectAirSim red (Tableau 10).
#   marker shape  = algorithm: circle = PPO, square = TD3. No other meaning may use a square. Variants inside IsaacLab (libraries,
#                   configurations; all PPO) keep the IsaacLab purple, in lightness steps (il_step), and take the other shapes in
#                   this order: matrix column / SB3 = circle, then triangle-up, diamond, pentagon, triangle-down, plus.
#   fill          = filled marker: the reported measure (final checkpoint, course reward, headline); hollow marker: its
#                   comparison (best checkpoint, harmonized reward, completion).
#   black tick    = final-checkpoint mean of a cell; systemGray3 band = trivial-policy floor; systemGray4 stripe = course
#                   scenarios (S4, S6, S7); systemGray5 hairline = row guide.
#                   Inside one figure no colour and no shape means two things (the one shared item is the matrix column = SB3).
#                   Exception, supplement recipe figure panel (a): fill = the S1 outcome of the run (flew / crashed early), keyed.
#   scene items   = Figure 1 and the schematic draw gate (indigo), checkpoint (yellow), goal / reference path / S8 target (brown)
#                   and obstacles: fixed obstacles one dark tone, randomized examples pale and outlined, moving obstacles one
#                   sage accent (SCENE_MOVING); none of them uses a stack colour.
# ---------------------------------------------------------------------------------------------------------------------------
# Stack colours: Tableau 10, Tableau's default categorical palette (the only place a stack hex colour is written). Flightmare takes
# Tableau's teal rather than its green: green #59A14F against ProjectAirSim red #E15759 is dE 0.9 under deuteranopia.
TABLEAU_BLUE = "#4E79A7"
TABLEAU_ORANGE = "#F28E2B"
TABLEAU_TEAL = "#76B7B2"
TABLEAU_PURPLE = "#B07AA1"
TABLEAU_RED = "#E15759"

# Scene, heat-map and neutral colours: Apple HIG system colors, iOS light appearance (the author's chosen scheme; unchanged)
SYSTEM_RED = "#FF3B30"       # Apple HIG system colors, iOS light
SYSTEM_YELLOW = "#FFCC00"    # Apple HIG system colors, iOS light
SYSTEM_GREEN = "#34C759"     # Apple HIG system colors, iOS light
SYSTEM_INDIGO = "#5856D6"    # Apple HIG system colors, iOS light
SYSTEM_BROWN = "#A2845E"     # Apple HIG system colors, iOS light
SYSTEM_GRAY = "#8E8E93"      # Apple HIG system colors, iOS light
SYSTEM_GRAY2 = "#AEAEB2"     # Apple HIG system colors, iOS light
SYSTEM_GRAY3 = "#C7C7CC"     # Apple HIG system colors, iOS light
SYSTEM_GRAY4 = "#D1D1D6"     # Apple HIG system colors, iOS light
SYSTEM_GRAY5 = "#E5E5EA"     # Apple HIG system colors, iOS light
SYSTEM_GRAY6 = "#F2F2F7"     # Apple HIG system colors, iOS light
SYSTEM_DARK_GRAY = "#636366"  # Apple HIG system colors (systemGray2 of the dark appearance): the darker grey, legend keys and neutral text

STACK_COLOR = {"gpb": TABLEAU_BLUE, "cf": TABLEAU_ORANGE, "fm": TABLEAU_TEAL, "il": TABLEAU_PURPLE, "pas": TABLEAU_RED}
# smallest pairwise CIE76 distance the stack palette must keep after simulating colour-vision deficiency (cvd_min_delta_e): the
# Tableau 10 palette's closest pair, Flightmare teal against IsaacLab purple, is 10.6 under deuteranopia (protanopia 22.7,
# tritanopia 55.1 for that pair; the next closest, gym-pybullet blue against IsaacLab purple, is 11.5 under protanopia); every
# figure also names the stack on its row or in its legend, so colour is never the only cue
CVD_MIN_STACK = 8.0
ALGO_MARKER = {"ppo": "o", "td3": "s"}            # circle = PPO, square = TD3, in every figure

# Steps of the IsaacLab purple: 0 is the matrix column (exactly TABLEAU_PURPLE); 1-3 are darker (mixed with black, used by the four
# libraries); 4-5 are lighter (mixed with white, used by the three configurations), so no step is shared by two meanings.
IL_STEPS = (0.0, 0.30, 0.55, 0.75, -0.30, -0.55)  # negative = fraction of white mixed in, positive = fraction of black


def shade(hex_colour, fraction):
    """The colour mixed toward black by `fraction` (toward white when negative; 0 returns it unchanged)."""
    rgb = [int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]
    if fraction >= 0:
        return "#%02X%02X%02X" % tuple(int(round(c * (1.0 - fraction))) for c in rgb)
    return "#%02X%02X%02X" % tuple(int(round(c + (255 - c) * -fraction)) for c in rgb)


def il_step(i):
    """Lightness step i (0 = the matrix column) of the IsaacLab purple: the one helper that makes every IsaacLab variant colour."""
    return shade(TABLEAU_PURPLE, IL_STEPS[i])


# libraries (F4) all run on IsaacLab, so they keep the IsaacLab hue in four lightness steps (SB3, step 0, is the matrix's own
# IsaacLab column and exactly TABLEAU_PURPLE) and are told apart by marker shape as well (never a square: that is TD3)
LIB = [("sb3", "SB3", "o", il_step(0)), ("rsl_rl", "RSL-RL", "^", il_step(1)),
       ("skrl", "skrl", "D", il_step(2)), ("rl_games", "rl-games", "p", il_step(3))]

# Scene items (Figure 1, schematic): none of them is a stack colour. r69 (the PI 2026-11-05, option V1): the indigo gate and
# yellow checkpoint clashed; a dark slate-blue gate, a muted orange checkpoint and a darker brown goal sit with Tableau 10
SCENE_GATE_SLATE = "#2F4B7C"
SCENE_CHECKPOINT_ORANGE = "#E8873A"
SCENE_GOAL_BROWN = "#7A5C3E"
SCENE_GATE = SCENE_GATE_SLATE
SCENE_CHECKPOINT = SCENE_CHECKPOINT_ORANGE
SCENE_GOAL = SCENE_GOAL_BROWN                      # goal, reference path, S8 target and its spawn region
SCENE_OBSTACLE_FIXED = "#4A4A4F"                   # fixed obstacles (S7 column, stump, hanging bar; S8 wall): one dark tone, drawn solid
SCENE_OBSTACLE_EXAMPLE = SYSTEM_GRAY4              # randomized example obstacles (S5, S6): pale fill, outlined by SCENE_REGION
SCENE_REGION = SYSTEM_DARK_GRAY                    # outline of a sampling region and of an example obstacle
SCENE_MOVING = "#6F8F72"                           # sage: S8 moving obstacles and their paths (no stack colour is green)
SCENE_FLOOR = SYSTEM_GRAY6

# One marker grammar for every figure (see the top of this block): filled = the reported measure, hollow = its comparison; one
# grey each for row guides, course scenarios and the trivial-policy floor; one neutral for legend keys and neutral text.
S_FILLED, S_HOLLOW = 7, 12          # scatter areas (pt^2)
LW_CONN, LW_MEAN = 0.5, 0.9
# r56 (external audit figure review 2026-11-02): the course stripe was systemGray6, which vanished in print; systemGray4 stays darker
# than the empty seed slot (systemGray5) and lighter than the trivial-policy floor (systemGray3). The best tick is 1.1 pt (was 0.6).
GUIDE, STRIPE, FLOOR, KEY = SYSTEM_GRAY5, SYSTEM_GRAY4, SYSTEM_GRAY3, SYSTEM_DARK_GRAY
TICK_LW = 1.1
NOT_RUN = SYSTEM_GRAY5              # a heat-map cell that was not run
HEAT_STOPS = [(0.0, SYSTEM_RED), (0.5, SYSTEM_YELLOW), (1.0, SYSTEM_GREEN)]     # heat map: red at 0 %, yellow at 50 %, green at 100 %


def key_filled(label, marker="o"):
    return Line2D([], [], marker=marker, ls="", color=KEY, markersize=3.2, label=label)


def key_hollow(label, marker="o"):
    return Line2D([], [], marker=marker, ls="", markerfacecolor="white", markeredgecolor=KEY, markersize=4.6, label=label)


def key_algos():
    """The algorithm keys: circle = PPO, square = TD3 (neutral grey, filled)."""
    return [key_filled("PPO", ALGO_MARKER["ppo"]), key_filled("TD3", ALGO_MARKER["td3"])]


def key_stacks(sims=None):
    return [Patch(color=STACK_COLOR[s], label=n) for s, n in (sims or SIMS)]


def legend_rows(fig, groups, ncol=4, bottom=0.0, columnspacing=1.4, labels=None, handler_map=None):
    """One legend under the axes: each group (stack colours, then marker keys) starts a new row and wraps at ncol. matplotlib
    fills columns first, so the groups are padded and transposed to read left to right. columnspacing (em) is narrower only where
    a legend would otherwise be wider than the panels. labels (optional): one list of texts per group, parallel to groups, for
    handles that carry no label of their own (a tuple handle draws two glyphs in one key); they are padded like the handles.
    handler_map is passed to the legend (HandlerTuple for tuple handles)."""
    rows, texts = [], []
    for gi, g in enumerate(groups):
        for i in range(0, len(g), ncol):
            rows.append(list(g[i:i + ncol]))
            if labels is not None:
                texts.append(list(labels[gi][i:i + ncol]))
    blank = Line2D([], [], color="none", label=" ")
    flat, flat_t = [], []
    for c in range(ncol):
        for k, r in enumerate(rows):
            flat.append(r[c] if c < len(r) else blank)
            if labels is not None:
                flat_t.append(texts[k][c] if c < len(r) else " ")
    kw = {} if labels is None else dict(labels=flat_t)
    if handler_map is not None:
        kw["handler_map"] = handler_map
    return fig.legend(handles=flat, loc="lower center", ncol=ncol, handlelength=1.3, columnspacing=columnspacing, labelspacing=0.4,
                      handletextpad=0.5, bbox_to_anchor=(0.5, bottom), **kw), len(rows)


def _row_major(handles, ncol):
    """matplotlib fills legend columns first; pad and transpose so the handles read left to right, row by row."""
    rows = [list(handles[i:i + ncol]) for i in range(0, len(handles), ncol)]
    blank = Line2D([], [], color="none", label=" ")
    return [r[c] if c < len(r) else blank for c in range(ncol) for r in rows]


def legend_stacks_first(fig, keys, ncol=3, bottom=0.0, sims=None, stack_ncol=None):
    """The stack colours on one first row, the marker keys on the rows below (wrapping at ncol). Two legends, so the stack
    row's column widths do not depend on the keys and all five stacks fit on one row. Returns (stack legend, key legend,
    number of rows). stack_ncol wraps the stack row (default: all stacks on one row)."""
    low, nrows = legend_rows(fig, [keys], ncol=min(ncol, len(keys)), bottom=bottom)
    renderer = fig.canvas.get_renderer()
    y1 = low.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y1
    gap = 0.4 * FONT / 72 / fig.get_figheight()          # the two legends' border pads overlap by one labelspacing
    stacks = key_stacks(sims)
    scol = stack_ncol or len(stacks)
    top = fig.legend(handles=_row_major(stacks, scol), loc="lower center", ncol=scol, handlelength=1.3, columnspacing=1.4,
                     labelspacing=0.4, handletextpad=0.5, bbox_to_anchor=(0.5, y1 - gap))
    return top, low, nrows + -(-len(stacks) // scol)


FONT = 8        # Discover AI artwork rules: Helvetica or Arial, 8-12 pt, minimal variance of type size within an illustration


def style():
    """One type size (FONT) for every piece of lettering: ticks, labels, panel labels, legends."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT, "xtick.labelsize": FONT,
        "ytick.labelsize": FONT, "legend.fontsize": FONT, "figure.titlesize": FONT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "legend.frameon": False, "figure.dpi": 150, "lines.linewidth": 0.8})


def lettering_problems(fig):
    """Every visible piece of text is FONT pt (so within the 8-12 pt range with no variance), and the figure carries no
    title: panel labels and axis labels only."""
    bad = []
    if fig._suptitle is not None and fig._suptitle.get_text().strip():
        bad.append(f"figure title {fig._suptitle.get_text()[:30]!r}")
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip() and abs(t.get_fontsize() - FONT) > 1e-6:
            bad.append(f"{t.get_text()[:30]!r} is {t.get_fontsize():g} pt")
    return bad[:8]


TEXTWIDTH_PT = 372.0        # \\textwidth of both documents (also \\linewidth and \\columnwidth where a figure uses them)
TEX_FILES = [os.path.join(ROOT, "opendiscovery_ai", "main.tex"), os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")]
_UNIT_PT = {"pt": 1.0, "bp": 72.27 / 72, "in": 72.27, "cm": 72.27 / 2.54, "mm": 72.27 / 25.4}
_INCLUDE_RE = re.compile(r"\\includegraphics(?P<star>\*)?\s*(?:\[(?P<opts>[^\]]*)\])?\s*\{(?P<path>[^}]*)\}")
_WIDTH_VALUE_RE = re.compile(r"^(?P<num>\d*\.?\d*)\s*(?P<unit>\\textwidth|\\linewidth|\\columnwidth|pt|bp|in|cm|mm)$")
_COMMENT_RE = re.compile(r"(?<!\\)((?:\\\\)*)%[^\n]*")      # a % is a comment unless an odd number of backslashes precede it ("\\%" is a line break and a comment)
# environments in which \linewidth and \columnwidth are NOT the 372 pt text width
_NARROW_ENVS = ("minipage", "subfigure", "tabular", "tabularx", "tabulary", "tabular*", "longtable", "array", "wrapfigure", "subfloat")
_ENV_RE = re.compile(r"\\(?P<kind>begin|end)\s*\{(?P<env>" + "|".join(re.escape(e) for e in _NARROW_ENVS) + r")\}|\\subfloat\b|\\parbox\b")
_noted = set()


def _split_opts(opts):
    """The comma-separated keys of an \\includegraphics option list, commas inside braces kept: [(key, value or None), ...]."""
    parts, depth, cur = [], 0, ""
    for ch in opts:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    out = []
    for part in parts:
        if not part.strip():
            continue
        k, eq, v = part.partition("=")
        out.append((k.strip(), v.strip() if eq else None))
    return out


def _narrow_spans(text):
    """[(start, end)] of the text inside the environments of _NARROW_ENVS (nesting kept), plus the position of every \\subfloat / \\parbox
    (the span from there to the end of the line)."""
    spans, stack = [], []
    for m in _ENV_RE.finditer(text):
        if m.group("kind") == "begin":
            stack.append((m.group("env"), m.end()))
        elif m.group("kind") == "end":
            for k in range(len(stack) - 1, -1, -1):
                if stack[k][0] == m.group("env"):
                    spans.append((stack[k][1], m.start()))
                    del stack[k:]
                    break
        else:
            eol = text.find("\n", m.end())
            spans.append((m.start(), len(text) if eol < 0 else eol))
    spans += [(st, len(text)) for _, st in stack]                    # an environment never closed
    return spans


def scan_includes(text):
    """([(stem, width in pt), ...], [(stem, reason), ...]) for every \\includegraphics in `text` (comments stripped).

    A width is read only from a width= option that is a fraction of \\textwidth (372 pt; a bare \\textwidth is 1.0), of \\linewidth or
    \\columnwidth (also 372 pt, but only outside minipage, subfigure, tabular and the like, where they are narrower), or an absolute
    length in pt, bp, in, cm or mm; braces around the value are fine. Every other include is a PROBLEM, never a guess: no width=
    (height only, no options), scale=, \\includegraphics*, \\hsize, \\dimexpr and any other expression, a relative width in a narrow
    environment, a path that is a macro argument."""
    text = _COMMENT_RE.sub(lambda m: m.group(1), text)
    narrow = _narrow_spans(text)
    widths, problems = [], []
    for m in _INCLUDE_RE.finditer(text):
        path = m.group("path").strip()
        stem = os.path.splitext(os.path.basename(path))[0]
        if "#" in path or "\\" in path:
            problems.append(("?", f"\\includegraphics path {path!r} is a macro: the figure cannot be identified"))
            continue
        why = None
        keys = _split_opts(m.group("opts") or "")
        kd = dict(keys)
        val = kd.get("width")
        if m.group("star"):
            why = "\\includegraphics* is not read"
        elif "scale" in kd:
            why = "scale= is not read"
        elif val is None:
            why = "no width= option (" + ("height only" if "height" in kd else "no size option") + ")"
        else:
            v = val.strip()
            while v.startswith("{") and v.endswith("}"):
                v = v[1:-1].strip()
            w = _WIDTH_VALUE_RE.match(v)
            if w is None or not (w.group("num") or w.group("unit").startswith("\\")):
                why = f"width={val} is not a fraction of \\textwidth or an absolute length"
            elif w.group("unit") in ("\\linewidth", "\\columnwidth") and any(a <= m.start() < b for a, b in narrow):
                why = f"width={val} uses {w.group('unit')} inside a minipage, subfigure, tabular or parbox, where it is not the text width"
            else:
                unit, num = w.group("unit"), w.group("num")
                widths.append((stem, (float(num) if num else 1.0) * TEXTWIDTH_PT if unit.startswith("\\") else float(num) * _UNIT_PT[unit]))
        if why:
            problems.append((stem, why))
    return widths, problems


def parse_include_widths(text):
    """{figure stem: [include width in pt, ...]} of the includes in `text` that scan_includes can read."""
    out = {}
    for stem, pt in scan_includes(text)[0]:
        out.setdefault(stem, []).append(pt)
    return out


def include_status(name, tex_files=None):
    """(width in pt or None, problems, included) for the figure `name` over the tex files (default TEX_FILES): the smallest width of
    its includes; a PROBLEM for every include of it that cannot be read (the check then fails instead of guessing) and for any include
    whose path is a macro; included False when no \\includegraphics names it at all."""
    widths, problems, found = [], [], False
    for path in (TEX_FILES if tex_files is None else tex_files):
        with open(path, encoding="utf-8") as f:
            w, p = scan_includes(f.read())
        base = os.path.basename(path)
        widths += [x for st, x in w if st == name]
        for st, why in p:
            msg = f"{name}: {base}: {why}"
            if st in (name, "?") and msg not in problems:
                problems.append(msg)
        found = found or any(st == name for st, _ in w) or any(st == name for st, _ in p)
    return (min(widths) if widths else None), problems, found


def include_widths(tex_files=None):
    """{figure stem: the smallest width the paper includes it at (pt)} of every readable include in main.tex and supplementary.tex
    (default TEX_FILES); a figure included at two widths takes the smaller, the stricter print-size test."""
    widths = {}
    for path in (TEX_FILES if tex_files is None else tex_files):
        with open(path, encoding="utf-8") as f:
            for stem, ws in parse_include_widths(f.read()).items():
                widths.setdefault(stem, []).extend(ws)
    return {k: min(v) for k, v in widths.items()}


def include_width(name, tex_files=None):
    """The width (pt) the figure `name` is included at; textwidth, with a note on stderr, for a figure that no \\includegraphics names.
    Raises ValueError when an include of it cannot be read (include_status lists them)."""
    w, problems, found = include_status(name, tex_files)
    if problems:
        raise ValueError("; ".join(problems))
    if w is not None:
        return w
    if name not in _noted:
        _noted.add(name)
        print(f"note: {name} is not included in main.tex or supplementary.tex; print size checked at textwidth ({TEXTWIDTH_PT:.0f} pt)",
              file=sys.stderr)
    return TEXTWIDTH_PT


def printed_size_problems(fig, name):
    """The printed type size is FONT x (width the figure is included at) / (width of the saved, tightly cropped PDF); it must
    stay inside the journal's 8-12 pt. A figure wider than its page width after the crop (an overhanging legend, long tick
    labels) prints smaller than FONT even though the points set in matplotlib are 8."""
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight")
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", buf.getvalue())
    width = float(m.group(1))
    try:
        inc = include_width(name)
    except ValueError as e:                  # fail closed: an include that cannot be read is a problem, never textwidth
        return [f"include width unreadable: {e}"]
    size = FONT * inc / width
    if 8.0 - 1e-6 <= size <= 12.0:
        return []
    return [f"{name}: 8 pt text prints at {size:.2f} pt (saved {width:.0f} pt wide, included at {inc:.0f} pt)"]


def figure_problems(fig, name):
    """Lettering (one 8 pt size, no title) and the printed size, together."""
    return lettering_problems(fig) + printed_size_problems(fig, name)


def read(name):
    with open(os.path.join(IN, name), newline="") as f:
        return list(csv.DictReader(f))


def cells(rows=None):
    """{(sim, sc, algo, rule): [five per-seed headline values, seed order]} for the paper's selection of sources
    (course arm on S4/S6/S7, harmonized elsewhere; with the task arm loaded, task on S5/S7/S8), plus {...: completion values} under the key (..., 'compl')."""
    rows = rows or read("cells_per_seed.csv")
    # r73g: when the inputs carry the task-reward arm (kind "task", the G3 fold), S5/S7/S8 are read from it (one reward per scenario)
    task_on = any(r["kind"] == "task" for r in rows)
    out = {}
    for r in rows:
        want = ("task" if (task_on and r["scenario"] in TASK) else "course" if r["scenario"] in COURSE else "harm")
        if r["kind"] != want:
            continue
        key = (r["sim"], r["scenario"], r["algo"], r["rule"])
        # M1: a seed whose design completion is not re-scored yet (IsaacLab PPO control, S3 seeds 4-5) carries no completion: None
        out.setdefault(key, {})[r["seed"]] = (float(r["head"]), None if r["compl"] == "" else float(r["compl"]))
    res = {}
    for k, v in out.items():
        assert sorted(v) == SEEDS, f"{k}: seeds {sorted(v)}"
        res[k] = [v[s][0] for s in SEEDS]
        res[k + ("compl",)] = [v[s][1] for s in SEEDS]
    return res


def pending(rows=None):
    """ROTOR (restructure 2026-11-28, decision b): {(sim, sc, algo)} of the TD3 cells that print as pending, emit_v6_tables.ROTOR_TD3_PENDING,
    when the inputs are rotor-mode (they carry the displaced CrazyFlow rows, kind attitude_*); the empty set otherwise. A pending cell
    has no row of its matrix kind, so cells() holds no key for it; a figure check accepts exactly these missing cells and no other."""
    rows = rows or read("cells_per_seed.csv")
    if not any(r["kind"].startswith("attitude_") for r in rows):
        return set()
    d = os.path.join(ROOT, "analysis", "inputs")
    if d not in sys.path:
        sys.path.insert(0, d)
    import emit_v6_tables as E
    return set(E.ROTOR_TD3_PENDING)


def floor():
    """{(sim, sc): max over the zero and random policy of the null headline} (0 when absent)."""
    out = {}
    for r in read("floor.csv"):
        k = (r["sim"], r["scenario"])
        out[k] = max(out.get(k, 0.0), float(r["value"]))
    return out


def check_means_against_summary(C):
    """Every plotted mean equals the table cell's mean (analysis/inputs/tables/summary.json). Returns problems."""
    S = json.load(open(SUMMARY))["cells"]
    bad = []
    for (sim, sc, al, rule), v in ((k[:4], v) for k, v in C.items() if len(k) == 4):
        want = S[f"{sim}_{sc}_{al}"][rule]["head"][0]
        if want is None or abs(float(np.mean(v)) - want) > 1e-6:
            bad.append(f"{sim}_{sc}_{al}/{rule}: figure mean {np.mean(v):.4f} != table {want}")
    return bad


def _lab(rgb):
    rgb = np.asarray(rgb, float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


# Machado, Oliveira, Fernandes 2009, severity 1.0 (rows act on linear RGB column vectors)
_CVD = {"deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
        "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
        "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}


def cvd_min_delta_e(hexes):
    """Smallest pairwise CIE76 distance between the colours after simulating each colour-vision deficiency."""
    rgb = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in hexes])
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    worst = 1e9
    for name, M in _CVD.items():
        sim = np.clip(lin @ np.array(M).T, 0, 1)
        srgb = np.where(sim <= 0.0031308, sim * 12.92, 1.055 * sim ** (1 / 2.4) - 0.055)
        labs = [_lab(c) for c in srgb]
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                worst = min(worst, float(np.linalg.norm(labs[i] - labs[j])))
    return worst


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
