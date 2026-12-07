#!/usr/bin/env python3
"""RQ3 rubric figure: which stack for which need, as a per-factor profile with NO combined score. Since 2026-11-01 (r45) the paper
prints the rubric as a table (analysis/emit_rubric_table.py), which formats every cell with the PANELS columns defined here.

    .venv/bin/python experiments/plot_v6_rubric.py [--check] [--rubric analysis/inputs/tables/rubric.json]

Reads analysis/inputs/tables/rubric.json (analysis/rubric_v6.py) and draws four stacked panels. Every panel has the five
stacks as rows in the fixed paper order (never sorted): (a) Outcomes and Cost, (b) Trust, (c) Modeled physics, (d) Deployment
(sensing, hardware path, command level, requirements). It also carries the cost information of the training-cost figure (hours,
ratio to the fastest stack, transitions per second); the hours are operational (shared hosts).

Cell grammar
  colored kinds   coverage (attained / 8, prints "a (r)", r = reliable) is colored on figlib's heat ramp (red 0, yellow .5, green 1;
                  more is better). Sample efficiency (the IQM of per-run SE, already 0-1, two decimals) is a quality too and uses
                  the same heat ramp on its value. contact_share (share of S5-S7 episodes within 0.15 m of an obstacle) and the reward,
                  checkpoint and evaluation-redraw levers (largest change of a five-seed cell mean, points / 100; the redraw since
                  2026-10-22, when ProjectAirSim's redraw made it five-stack) are MAGNITUDES, not quality: they use
                  one white-to-indigo ramp on the absolute 0-1 scale (indigo is no stack color, and the ramp stays at least
                  MIN_DE_GREY CIE76 units from the not-run grey at every value the data draws). The number is always printed.
  raw / yes-no    white cells with text: hours (1 decimal), ratio ("16x", one decimal below 10), transitions per second,
  / checklist     forgiveness steps, contract values, the contact lever (points), the IsaacLab-only library / recipe levers,
                  command level, release (version number), device. Checklists and yes/no factors are a glyph matrix: a filled
                  circle = present / true, an empty circle = absent / false, one short item label per column.
  not measured    a None value is a light-grey cell with "--" (never a 0, never a color). Sample efficiency is drawn for every
                  stack and algorithm, as "--" cells where rubric.json has no value (IsaacLab, ProjectAirSim; every cell if the
                  factor is absent). The IsaacLab-only column
                  is "--" for every stack but IsaacLab. Printed integers round half up.
  footnote marks  a raised "a" after ProjectAirSim's forgiveness steps: its worst scenario is the worst of S1-S3 only. The raised "b" after
                  ProjectAirSim's TD3 reward-and-termination value (r40: a one-seed harmonized-reward baseline) is gone since r41: the
                  2026-10-30 fold gave that baseline seeds 1-5, so no lever cell carries a mark.
  r40 (2026-10-29)  "Attained of 8 (reliable)" is the PPO column only (TD3 is not in the attained counts of this figure); forgiveness prints
                  one decimal on every stack (ProjectAirSim 20.5); the lever header is "Reward and termination".
                  The attained header carries an asterisk (the caption says the counts include S5, S7 and S8, the scenarios starred in the heat map).

Artist gids (the contract --check reads back; <key> = <factor>[.<item>], e.g. coverage, wallclock.median_h, sensing.IMU, se)
  per-algorithm factors   cell|<key>|<sim>|<algo>   dash|<key>|<sim>|<algo>
  per-stack factors       cell|<key>|<sim>          dash|<key>|<sim>      (the IsaacLab-only levers: key protocol_sensitivity.library_recipe)
  for each cell|... or dash|... Rectangle there is one more artist with the same tail:
      val|...   the Text printed in the cell   (a dash cell: val|... holds "--")
      mark|...  the Line2D glyph of a checklist or yes/no cell (filled marker = true, empty marker = false)
  note|<key>|<sim>   the footnote letter of a cell

--check builds the figure from --rubric, reads every cell, text, face color, dash, glyph and footnote back from the artists, compares
them with rubric.json and exits 1 on any mismatch (a colored value, a None without its dash, a glyph that disagrees with its bool,
a stray or missing cell). Without --check it writes opendiscovery_ai/figures/rubric.{pdf,png}.
"""
import argparse
import json
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.text import Text

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402

NAME = "rubric"
STACKS = [s for s, _ in L.SIMS]
STACK_NAME = dict(L.SIMS)
ALGOS = [a for a, _ in L.ALGOS]
ALGO_LABEL = {a: n for a, n in L.ALGOS}
DEFAULT_RUBRIC = os.path.join(L.ROOT, "analysis", "inputs", "tables", "rubric.json")

HEAT = mcolors.LinearSegmentedColormap.from_list("spectrum", L.HEAT_STOPS, N=256)           # coverage: more is better
MAGNITUDE = mcolors.LinearSegmentedColormap.from_list("magnitude", ["#FFFFFF", L.SYSTEM_INDIGO], N=256)   # a size, not a quality
MIN_DE_GREY = 5.0     # CIE76 distance every drawn magnitude color keeps from the not-run grey (tested on the real data)
GREY = L.NOT_RUN
GREY_TEXT = L.KEY
EDGE = "white"

# geometry, in inches (one data unit = one inch on every panel axes)
FIG_W = 4.96   # savefig(bbox_inches='tight') adds 0.1 in each side: 4.96 + 0.2 = 5.16 in = 372 pt = the text width, so 8 pt prints at 8 pt
LEFT = 0.82                  # room for the stack names
RIGHT = 0.02
AW = FIG_W - LEFT - RIGHT    # width every panel's columns are stretched to fill
ROW = 0.13                   # row height; 8 pt text is 0.111 in
LH = 0.108                   # height of one header line
GROUP_GAP = 0.045
PANEL_GAP = 0.11
MARK_SIZE = 3.4


# ------------------------------------------------------------------------------------------------------------ formatting
def rnd(v, nd):
    """v printed with nd decimals, rounding half up (Python's round() and format() round half to even: 20.5 -> 20)."""
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pts(v):
    """Points of a five-seed cell mean: one decimal below 10, whole points from 10."""
    one = rnd(v, 1)
    return one if float(one) < 10 else rnd(v, 0)


def fmt_cov(v):
    return f"{int(v[0])} ({int(v[1])})"


def fmt_ratio(v):
    return pts(v) + "x"


def fmt_pair(v):
    """The IsaacLab-only levers: (library, recipe) points -> '100 / 60'; a missing half prints '--'."""
    return " / ".join("--" if x is None else pts(x) for x in v)


def fmt_release(v):
    """The version number of the pinned release ('IsaacLab 6.1.14 on Isaac Sim 6.0.1' -> '6.1.14'); the row names the stack."""
    m = re.search(r"\d+(?:\.\d+)+", v)
    return m.group(0) if m else v


def fmt_yesno(v):
    return "yes" if v else "no"


# One column: a factor (and item) of rubric.json, per algorithm (algo given) or per stack (algo None).
#   kind  cov | heat | magnitude | text | glyph      scale  value -> 0-1 for the colored kinds      fmt  value -> printed text
class Col:
    def __init__(self, factor, kind, w, sub, item=None, algo=None, fmt=str, scale=None, always=False, rot=False, getter=None, note=None):
        self.factor, self.kind, self.w, self.sub, self.item, self.algo = factor, kind, w, sub, item, algo
        self.rot = rot
        self.getter, self.note = getter, note       # getter(rubric, sim) -> value | None; note(sim) -> footnote letter | None
        self.fmt, self.scale, self.always = fmt, scale, always

    @property
    def key(self):
        return self.factor + ("." + self.item if self.item else "")

    def gid(self, sim):
        return f"{self.key}|{sim}" + (f"|{self.algo}" if self.algo else "")


def raw(rubric, col, sim):
    """The rubric.json value behind one cell (None = not measured)."""
    if col.getter is not None:
        return col.getter(rubric, sim)
    f = rubric["factors"].get(col.factor)
    if f is None:
        return None
    v = f["values"].get(f"{sim}|{col.algo}" if col.algo else sim)
    if v is None or col.item is None:
        return v
    return v.get(col.item)


def pair(factor, kind, w, item=None, **kw):
    return [Col(factor, kind, w, ALGO_LABEL[a], item=item, algo=a, **kw) for a in ALGOS]


def group(label, cols, block, span=None):
    return {"label": label, "cols": cols, "block": block, "span": span}


def points_scale(v):
    return v        # reward and checkpoint are stored as points / 100


# Items of the checklists, in the order of their columns, with the short column label
SENSING = [("RGB", "RGB"), ("depth", "depth"), ("segmentation", "segm."), ("LiDAR", "LiDAR"), ("IMU", "IMU"),
           ("event camera", "event")]
HARDWARE = [("ROS 1", "ROS 1"), ("ROS 2", "ROS 2"), ("autopilot firmware in the loop (SITL)", "SITL"),
            ("autopilot firmware in the loop (HITL)", "HITL")]
COMPLETE = [("motor lag", "motor\nlag"), ("rotor dynamics", "rotor\ndyn."), ("drag", "drag"),
            ("gyroscopic (propeller)", "gyro-\nscopic"), ("ground effect", "ground\neffect"), ("contact physics", "contact\nphysics")]


def glyphs(factor, items, w, rot=False):
    return [Col(factor, "glyph", w, lab, item=it, rot=rot) for it, lab in items]


LEVER_SPAN = "Largest change of a five-seed\ncell mean (points)"


def library_recipe(rubric, sim):
    """(library, collection shape) moves of a stack's PPO cell, None when neither was run. IsaacLab PPO has both (the library lever and the
    recipe lever, reference against script recipe); Flightmare PPO has the collection shape alone (lever "shape", 16 x 512 against the
    matrix's 4 x 2048, S3 and S5), so its library half prints '--'."""
    f = rubric["factors"].get("protocol_sensitivity")
    v = f["values"].get(f"{sim}|ppo") if f else None
    if v is None:
        return None
    shape = v.get("recipe") if v.get("recipe") is not None else v.get("shape")
    if v.get("library") is None and shape is None:
        return None
    return (v.get("library"), shape)


def lever(name, label, kind, w, algos=ALGOS, notes=None):
    """notes {(sim, algo): letter}: a footnote mark on those cells (read at draw time, so an empty dict draws none)."""
    f = (lambda v: pts(float(Decimal(repr(v)) * 100))) if kind == "magnitude" else pts
    sc = points_scale if kind == "magnitude" else None
    return group(label, [Col("protocol_sensitivity", kind, w, ALGO_LABEL[a], item=name, algo=a, fmt=f, scale=sc, rot=True,
                             note=(lambda sim, a=a: notes.get((sim, a))) if notes is not None else None)
                         for a in algos], "Trust", span=LEVER_SPAN)


# ProjectAirSim's forgiveness is the worst of S1-S3 only (the random-policy probe ran on those); the other stacks cover S1-S8
FORGIVENESS_NOTE = {"pas": "a"}
# Footnote marks on the reward-and-termination lever. r40 marked ProjectAirSim TD3 "b" (a one-seed harmonized-reward baseline); the
# 2026-10-30 fold gave that baseline seeds 1-5, so since r41 no lever cell is marked.
REWARD_NOTE = {}

PANELS = [
    # (a) Outcomes and Cost
    [group("Attained of 8*\n(reliable), PPO", [Col("coverage", "cov", 0.66, "", algo="ppo", fmt=fmt_cov)], "Outcomes"),
     group("Sample\nefficiency", pair("se", "heat", 0.30, always=True, fmt=lambda v: rnd(v, 2), scale=lambda v: v), "Outcomes"),
     group("Contact\nshare", pair("contact_share", "magnitude", 0.30, fmt=lambda v: rnd(v, 2), scale=lambda v: v), "Outcomes"),
     group("Hours\n(operational)", pair("wallclock", "text", 0.35, item="median_h", fmt=lambda v: rnd(v, 1)), "Cost"),
     group("Ratio to\nfastest", pair("wallclock", "text", 0.30, item="ratio_to_fastest", fmt=fmt_ratio), "Cost"),
     group("Transitions\nper second", pair("wallclock", "text", 0.35, item="steps_per_s", fmt=lambda v: rnd(v, 0)), "Cost")],
    # (b) Trust (the library, recipe and physics levers, IsaacLab-only or not yet measured, are in the supplement's lever table)
    [group("Training\nrepeats", pair("reproducibility", "glyph", 0.22, item="train_deterministic", rot=True), "Trust"),
     group("Eval\nrepeats", pair("reproducibility", "glyph", 0.22, item="eval_deterministic", rot=True), "Trust"),
     group("Forgive-\nness", [Col("forgiveness", "text", 0.40, "steps", item="steps", fmt=lambda v: rnd(v, 1),
                                  note=lambda sim: FORGIVENESS_NOTE.get(sim))], "Trust"),
     lever("reward", "Reward and\ntermination", "magnitude", 0.30, notes=REWARD_NOTE), lever("checkpoint", "Check-\npoint", "magnitude", 0.24),
     lever("redraw", "Eval\nredraw", "magnitude", 0.24), lever("contact", "Contact\nrule", "text", 0.24),
     group("IsaacLab-only\nlevers\n(lib / rec)", [Col("protocol_sensitivity", "text", 0.62, "PPO", item="library_recipe", rot=True,
                                                       fmt=fmt_pair, getter=library_recipe)], "Trust", span=LEVER_SPAN)],
    # (c) Modeled physics
    [group("Physics-model completeness (as run here)", glyphs("completeness", COMPLETE, 0.42), "Modeled physics"),
     group("Thrust\nerror (%)", [Col("contract_match", "text", 0.42, "", item="thrust_pct", fmt=lambda v: f"{v:.2g}")], "Modeled physics"),
     group("Ang. acc.\nerror (%)", [Col("contract_match", "text", 0.44, "", item="angacc_pct", fmt=lambda v: f"{v:.2g}")], "Modeled physics"),
     group("Rotor\ntau (s)", [Col("contract_match", "text", 0.44, "", item="tau_s", fmt=lambda v: f"{v:.3g}")], "Modeled physics")],
    # (d) Deployment: sensing, hardware path, command level, requirements
    [group("Sensing\n(capability)", glyphs("sensing", SENSING, 0.17, rot=True), "Deployment"),
     group("Hardware\npath", glyphs("hardware_path", HARDWARE, 0.17, rot=True), "Deployment"),
     group("Command\nlevel", [Col("hardware_path", "text", 1.23, "", item="command level")], "Deployment"),
     group("Release", [Col("requirements", "text", 0.42, "", item="pinned release", fmt=fmt_release)], "Deployment"),
     group("Train\ndevice", [Col("requirements", "text", 0.45, "", item="training device in the benchmark")], "Deployment"),
     group("Sim\nserver", [Col("requirements", "glyph", 0.38, "", item="separate simulator server process")], "Deployment")],
]


def active_panels(rubric):
    """The panels with the groups whose factor is in the rubric (sample efficiency is always drawn, as dashes when absent)."""
    out = []
    for p in PANELS:
        gs = []
        for g in p:
            cols = [c for c in g["cols"] if c.always or c.factor in rubric["factors"]]
            if cols:
                gs.append({**g, "cols": cols})
        if gs:
            out.append(gs)
    return out


def cell_spec(rubric, col, sim):
    """What one cell must show: ('dash', None, None, None) or (kind, text, face, filled)."""
    v = raw(rubric, col, sim)
    if v is None:
        return ("dash", "--", GREY, None)
    if col.kind == "glyph":
        return ("glyph", "", "white", bool(v))
    if col.kind == "cov":
        return ("cell", col.fmt(v), HEAT(v[0] / 8.0), None)
    if col.kind == "heat":
        return ("cell", col.fmt(v), HEAT(min(max(col.scale(v), 0.0), 1.0)), None)
    if col.kind == "magnitude":
        x = col.scale(v)
        return ("cell", col.fmt(v), MAGNITUDE(min(max(x, 0.0), 1.0)), None)
    return ("cell", col.fmt(v), "white", None)


def text_colour(face):
    r, g, b = mcolors.to_rgb(face)
    return "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.45 else "white"


# ------------------------------------------------------------------------------------------------------------ the figure
def layout(groups):
    """x position and width (inches) of every column, columns stretched to fill AW, groups separated by GROUP_GAP."""
    ncol = sum(len(g["cols"]) for g in groups)
    gaps = GROUP_GAP * (len(groups) - 1)
    nominal = sum(c.w for g in groups for c in g["cols"])
    k = (AW - gaps) / nominal
    x, spans, pos = 0.0, [], []
    for g in groups:
        x0 = x
        for c in g["cols"]:
            pos.append((c, x, c.w * k))
            x += c.w * k
        spans.append((g, x0, x))
        x += GROUP_GAP
    return pos, spans, ncol


def sub_height(groups):
    """Height (in) of the sub-label row: lines of horizontal labels, or the longest rotated label."""
    h = 0.0
    for g in groups:
        for c in g["cols"]:
            if not c.sub:
                continue
            h = max(h, len(c.sub) * 0.062 + 0.065 if c.rot else (c.sub.count("\n") + 1) * LH)
    return h


def span_height(groups):
    """Height (in) of the row of spanning labels over runs of groups (0 when no group has one)."""
    n = max((g["span"].count("\n") + 1 for g in groups if g.get("span")), default=0)
    return n * LH + 0.04 if n else 0.0


def one_block(groups):
    return len({g["block"] for g in groups}) == 1


def header_height(groups):
    """(height in, lines of factor label, height of the sub-label row). A panel with one block carries the block name in the
    free corner above the stack names; a panel with two blocks gets a block row with a rule under each block."""
    nf = max(g["label"].count("\n") + 1 for g in groups)
    sh = sub_height(groups)
    return 0.03 + sh + nf * LH + span_height(groups) + (0.0 if one_block(groups) else LH + 0.03) + 0.03, nf, sh


def build(rubric):
    L.style()
    panels = active_panels(rubric)
    stacks = [s for s in rubric.get("stacks", STACKS)]
    heights = [header_height(gs)[0] for gs in panels]
    fig_h = sum(heights) + len(panels) * len(stacks) * ROW + PANEL_GAP * (len(panels) - 1) + 0.02
    fig = plt.figure(figsize=(FIG_W, fig_h))
    y_top = fig_h - 0.01
    for gs, hh in zip(panels, heights):
        y_top -= hh
        ax = fig.add_axes([LEFT / FIG_W, (y_top - len(stacks) * ROW) / fig_h, AW / FIG_W, len(stacks) * ROW / fig_h])
        draw_panel(ax, gs, rubric, stacks)
        y_top -= len(stacks) * ROW + PANEL_GAP
    return fig


def draw_panel(ax, groups, rubric, stacks):
    pos, spans, _ = layout(groups)
    n = len(stacks)
    ax.set_xlim(0, AW)
    ax.set_ylim(n * ROW, 0)                                   # row 0 on top
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([(i + 0.5) * ROW for i in range(n)])
    ax.set_yticklabels([STACK_NAME.get(s, s) for s in stacks])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.patch.set_visible(False)
    ax.add_line(Line2D([0, AW], [n * ROW, n * ROW], color=L.GUIDE, lw=0.6, clip_on=False))       # bottom rule, full width
    _, nf, sh = header_height(groups)
    for c, x0, w in pos:                                      # cells
        for i, sim in enumerate(stacks):
            kind, text, face, filled = cell_spec(rubric, c, sim)
            y0 = i * ROW
            gid = c.gid(sim)
            r = Rectangle((x0, y0), w, ROW, facecolor=face, edgecolor=EDGE, linewidth=0.8, zorder=1, clip_on=False)
            r.set_gid(("dash|" if kind == "dash" else "cell|") + gid)
            ax.add_patch(r)
            cx, cy = x0 + w / 2, y0 + ROW / 2
            if kind == "glyph":
                m = Line2D([cx], [cy], marker="o", ls="", markersize=MARK_SIZE, markeredgecolor=L.KEY,
                           markerfacecolor=L.KEY if filled else "none", markeredgewidth=0.8, zorder=3, clip_on=False)
                m.set_gid("mark|" + gid)
                ax.add_line(m)
                continue
            col = GREY_TEXT if kind == "dash" else (text_colour(face) if col_is_colored(c) else "black")
            t = ax.text(cx, cy - 0.005, text, ha="center", va="center", color=col, zorder=3, clip_on=False)
            t.set_gid("val|" + gid)
            if kind != "dash" and c.note and c.note(sim):
                n = ax.text(cx + 0.06 * len(text) / 2 + 0.015, cy - 0.045, c.note(sim), ha="left", va="center", color="black",
                            zorder=3, clip_on=False)
                n.set_gid("note|" + gid)
    sub_y = -0.03
    for c, x0, w in pos:                                      # sub labels (algorithm, item)
        if c.sub:
            ax.text(x0 + w / 2, sub_y, c.sub, ha="center", va="bottom", linespacing=0.9, clip_on=False,
                    rotation=90 if c.rot else 0)
    fy = sub_y - sh
    for g, a, b in spans:                                     # factor labels
        ax.text((a + b) / 2, fy, g["label"], ha="center", va="bottom", linespacing=0.9, clip_on=False)
    by = fy - nf * LH
    i = 0
    while i < len(spans):                                     # spanning labels (e.g. the lever groups), rule underneath
        sp = spans[i][0].get("span")
        j = i
        while sp and j + 1 < len(spans) and spans[j + 1][0].get("span") == sp:
            j += 1
        if sp:
            a, b = spans[i][1], spans[j][2]
            ax.text((a + b) / 2, by - 0.02, sp, ha="center", va="bottom", linespacing=0.9, clip_on=False)
            ax.add_line(Line2D([a, b], [by, by], color=L.KEY, lw=0.6, clip_on=False))
        i = j + 1
    by -= span_height(groups)
    if one_block(groups):
        ax.text(-LEFT + 0.03, by + 0.02, groups[0]["block"], ha="left", va="bottom", fontweight="bold", clip_on=False)
        return
    i = 0
    while i < len(spans):                                     # block labels over runs of equal block, with a rule underneath
        j = i
        while j + 1 < len(spans) and spans[j + 1][0]["block"] == spans[i][0]["block"]:
            j += 1
        a, b = spans[i][1], spans[j][2]
        ax.text((a + b) / 2, by - 0.02, spans[i][0]["block"], ha="center", va="bottom", fontweight="bold", clip_on=False)
        ax.add_line(Line2D([a, b], [by, by], color=L.KEY, lw=0.6, clip_on=False))
        i = j + 1


def col_is_colored(c):
    return c.kind in ("cov", "heat", "magnitude")


# ------------------------------------------------------------------------------------------------------------ read back
def read_figure(fig):
    """Everything --check compares, read from the artists: rectangles by gid, printed text, glyph fill."""
    rect, text, mark, note = {}, {}, {}, {}
    for a in fig.findobj(Rectangle):
        g = a.get_gid() or ""
        if g.startswith(("cell|", "dash|")):
            rect[g] = tuple(a.get_facecolor())
    for a in fig.findobj(Text):
        g = a.get_gid() or ""
        if g.startswith("val|"):
            text[g[4:]] = a.get_text()
        elif g.startswith("note|"):
            note[g[5:]] = a.get_text()
    for a in fig.findobj(Line2D):
        g = a.get_gid() or ""
        if g.startswith("mark|"):
            mark[g[5:]] = a.get_markerfacecolor() != "none"
    return rect, text, mark, note


def check_figure(fig, rubric):
    """Problems (empty = OK): every cell of rubric.json against what the figure shows."""
    rect, text, mark, note = read_figure(fig)
    bad, want, want_note = [], set(), {}
    grey = mcolors.to_rgba(GREY)
    stacks = rubric.get("stacks", STACKS)
    for groups in active_panels(rubric):
        for g in groups:
            for c in g["cols"]:
                for sim in stacks:
                    kind, shown, face, filled = cell_spec(rubric, c, sim)
                    gid, tag = c.gid(sim), c.gid(sim).replace("|", " ")
                    want.add(gid)
                    if kind == "dash":
                        if "dash|" + gid not in rect:
                            bad.append(f"{tag}: not measured but no dash cell")
                        elif not np.allclose(rect["dash|" + gid], grey):
                            bad.append(f"{tag}: dash cell is not grey")
                        if "cell|" + gid in rect:
                            bad.append(f"{tag}: not measured but a value cell is drawn")
                        if text.get(gid) != "--":
                            bad.append(f"{tag}: not measured, prints {text.get(gid)!r} not '--'")
                        continue
                    if "dash|" + gid in rect:
                        bad.append(f"{tag}: measured but drawn as a dash")
                    if "cell|" + gid not in rect:
                        bad.append(f"{tag}: cell missing")
                        continue
                    if kind == "glyph":
                        if mark.get(gid) is not filled:
                            bad.append(f"{tag}: glyph {'filled' if mark.get(gid) else 'empty'}, rubric says {filled}")
                        continue
                    if c.note and c.note(sim):
                        want_note[gid] = c.note(sim)
                    if text.get(gid) != shown:
                        bad.append(f"{tag}: prints {text.get(gid)!r}, rubric gives {shown!r}")
                    if c.kind in ("cov", "heat", "magnitude") and not np.allclose(rect["cell|" + gid], mcolors.to_rgba(face), atol=1e-6):
                        bad.append(f"{tag}: face colour does not encode the value")
                    if c.kind in ("text",) and not np.allclose(rect["cell|" + gid], mcolors.to_rgba("white")):
                        bad.append(f"{tag}: raw cell is colored")
    bad += contract_problems(fig, rubric, text, note, rect)
    if note != want_note:
        bad.append(f"footnote marks {sorted(note.items())} != rubric {sorted(want_note.items())}")
    drawn = {g.split("|", 1)[1] for g in rect} | set(text) | set(mark)
    for g in sorted(drawn - want):
        bad.append(f"{g.replace('|', ' ')}: drawn but not in rubric.json")
    return bad


def contract_problems(fig, rubric, text, note, rect):
    """The r40 contract, checked on its own (not through the Col list that draws it): TD3 is absent from the attained counts, no lever
    cell carries a footnote mark (r41: the b mark left with the one-seed baseline), forgiveness prints one decimal (20.5 for
    ProjectAirSim, from rubric.json), and the two headers read as specified."""
    bad = []
    f = rubric["factors"]
    if "coverage" in f:
        for g in list(text) + [k.split("|", 1)[1] for k in rect]:
            if g.startswith("coverage|") and g.endswith("|td3"):
                bad.append(f"{g.replace('|', ' ')}: TD3 is drawn in the attained counts")
    for g, t in note.items():
        if g.startswith("protocol_sensitivity."):
            bad.append(f"{g.replace('|', ' ')}: unexpected footnote mark {t!r}")
    if "forgiveness" in f:
        for sim, v in f["forgiveness"]["values"].items():
            want = str(Decimal(repr(float(v["steps"]))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
            got = text.get(f"forgiveness.steps|{sim}")
            if got != want or "." not in (got or ""):
                bad.append(f"forgiveness {sim}: prints {got!r}, one decimal of {v['steps']} is {want!r}")
    heads = {t.get_text() for t in fig.findobj(Text) if t.get_visible()}
    for need, present in (("Reward and\ntermination", "protocol_sensitivity" in f), ("Attained of 8*\n(reliable), PPO", "coverage" in f)):
        if present and need not in heads:
            bad.append(f"header {need!r} is not in the figure")
    if "Reward\nform" in heads:
        bad.append("the old header 'Reward form' is still in the figure")
    return bad


def problems(fig, rubric):
    return check_figure(fig, rubric) + L.figure_problems(fig, NAME)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rubric", default=DEFAULT_RUBRIC)
    a = ap.parse_args(argv)
    rubric = json.load(open(a.rubric, encoding="utf-8"))
    fig = build(rubric)
    bad = problems(fig, rubric)
    if a.check:
        rect = read_figure(fig)[0]
        plt.close(fig)
        for b in bad:
            print("XX", b)
        n_dash = sum(g.startswith("dash|") for g in rect)
        print(f"{len(rect) - n_dash} value cells, {n_dash} not-measured cells (dash)")
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    if not L.include_status(NAME)[2]:      # retired on 2026-11-01 (r45): the rubric is a table (analysis/emit_rubric_table.py)
        print(f"{NAME} is not included in main.tex or supplementary.tex (the rubric is a table now); nothing written")
        plt.close(fig)
        return 0
    L.save(fig, NAME)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
