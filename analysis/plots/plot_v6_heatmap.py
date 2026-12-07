#!/usr/bin/env python3
"""Heat map of the benchmark matrix with the detected-pair leaders outlined; replaces the matrix table and the detected-pairs table.

    .venv/bin/python experiments/plot_v6_heatmap.py [--check] [--tex opendiscovery_ai/supplementary.tex] [--no-generator]

Reads two generated blocks from --tex (default: the supplement, where they are moved to):
  %% V6_MATRIX_BEGIN ... %% V6_MATRIX_END       (analysis/emit_v6_tables.py)   cell colour and printed value = the final-checkpoint mean
  %% V6_ORDERINGS_BEGIN ... %% V6_ORDERINGS_END (analysis/emit_v6_scoring.py)  detected pairs per scenario and algorithm
Rows: S1.S8, PPO then TD3; a row label is the scenario name of figlib_v6.SCEN_NAME (the names of main.tex's scenario table,
tab:scenarios) with the metric of the block's row label. Columns: gym-pybullet, CrazyFlow, Flightmare, IsaacLab, ProjectAirSim. A not-run cell ("--") is grey
with "--". A thick dark outline marks every stack in the leading group of a row:
a stack with a value that no other stack is detected ahead of, in a row that has at least one detected pair. A "‡" after the row
label repeats the block's $^{\\ddagger}$ (the set of detected pairs differs at a redrawn evaluation seed).
After the mean, on the same line and in a lighter tone, each valued cell prints "k/5": the number of its five seeds whose final-checkpoint headline is at least 50 %, counted
from analysis/inputs/tables/figure_inputs/cells_per_seed.csv through figlib_v6.cells, the source of the other seed figures. The row
labels of S5, S7 and S8 carry an asterisk: the scenarios with a reward found to pay more for parking (S5) or doing nothing (S8) on the stacks checked, or that keeps its completion bonus after contact (S7) (the caption says so).

--check re-parses both blocks from --tex, reads values, k/5 counts, cell colours, grey cells, outlines, row labels and marks back from
the figure's own artists (gids), recounts every k from the per-seed values (whose mean must also equal the printed mean), and exits 1
on any mismatch. Unless --no-generator, it also regenerates both blocks in process from the generators'
own functions and compares them with --tex (the generators' own --check reads fixed paths; they are not changed).
Writes opendiscovery_ai/figures/matrix_heatmap.{pdf,png} when run without --check.
"""
import argparse
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from matplotlib.text import Text

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402

NAME = "matrix_heatmap"
DEFAULT_TEX = os.path.join(L.ROOT, "opendiscovery_ai", "supplementary.tex")

LETTER = {"GP": "gpb", "CF": "cf", "FM": "fm", "IL": "il", "PA": "pas"}   # the two-letter codes of the pairs block, in column order
STACKS = [s for s, _ in L.SIMS]                                         # gpb cf fm il pas
LETTER_OF = {v: k for k, v in LETTER.items()}
HEAD = {"gpb": "gym-\npybullet", "cf": "Crazy-\nFlow", "fm": "Flight-\nmare", "il": "Isaac-\nLab", "pas": "Project-\nAirSim"}
SCENS = [s for s, _ in L.SCEN]
ALGOS = ["ppo", "td3"]
WORDS = ("none", "all at floor", "all high")

CELL_W, CELL_H, GAP = 1.0, 1.0, 0.32       # data units; GAP is the extra height between scenario blocks
# Apple HIG system colors, iOS light: systemRed at 0 %, systemYellow at 50 %, systemGreen at 100 % (figlib_v6.HEAT_STOPS)
CMAP = mcolors.LinearSegmentedColormap.from_list("spectrum", L.HEAT_STOPS, N=256)
NORM = mcolors.Normalize(0.0, 100.0)
GREY = L.NOT_RUN             # systemGray5
GREY_TEXT = L.KEY
OUTLINE = "black"
STAR_ROWS = ()                          # r73g (H1): no flagged rows; S5/S7/S8 are on the task reward. Before: ("S5", "S7", "S8"), the earlier reward paid for parking or doing nothing
K_MIN = 50.0                            # a seed counts toward k when its final-checkpoint headline is at least this (%)


# --------------------------------------------------------------------------------------------------------------- parsing
def block(text, name):
    m = re.search(r"^%% V6_" + name + r"_BEGIN[^\n]*\n(.*?)^%% V6_" + name + r"_END", text, re.S | re.M)
    if m is None:
        raise ValueError(f"%% V6_{name}_BEGIN / %% V6_{name}_END not found")
    return m.group(1)


def pretty_label(raw):
    """'\\makecell[l]{S2 random waypoint\\\\(Reach\\%)}' -> 'S2 random waypoint (Reach %)' (a plain 'S2 random waypoint (Reach\\%)' too)."""
    m = re.fullmatch(r"\\makecell\[l\]\{(.*)\}", raw.strip())
    if m:
        raw = m.group(1).replace("\\\\", " ")
    s = raw.replace("\\ ", " ").replace("\\%", " %").replace("  ", " ")
    return re.sub(r"\s+\)", ")", s).strip()


def row_label(sc, label):
    """'S2 random waypoint (Reach %)' -> 'S2 Random waypoint (Reach %)': the name from figlib_v6.SCEN_NAME, the metric from the block."""
    _, metric = label.split(" (", 1)
    return f"{L.SCEN_NAME[sc]} ({metric}"


def wrap_label(label, star=False):
    """Scenario name (with "*" when star) first, the metric in brackets below it; 'completion, no contact' breaks after the comma, and a
    name longer than 14 characters breaks at its last space ('S2 Random\nwaypoint'): the label column is narrow since k/5 shares the
    mean's line."""
    name, metric = label.split(" (", 1)
    if len(name) > 14:
        a, b = name.rsplit(" ", 1)
        name = a + "\n" + b
    return name + ("*" if star else "") + "\n(" + metric.replace(", ", ",\n")


PENDING_CELL = r"\textit{pending}"      # == emit_v6_tables.PENDING_TEXT (checked in test_plot_v6_matrixmean)
CELL_RE = re.compile(r"\\makecell\[r\]\{(?P<fin>.*?)\\\\\{\\scriptsize (?P<best>.*)\}\}")
MEAN_RE = re.compile(r"(-?\d+(?:\.\d+)?)\$\\pm\$")
SECT_RE = re.compile(r"\$\^\{\\S\}\$")
DAG_RE = re.compile(r"\$\^\{\\ddagger\}\$")


def parse_matrix(text):
    """(labels {sc: pretty label}, cells {(sc, algo, stack): {'mean': '100.0'} | {'mean': None, 'sect': bool}}). Raises ValueError."""
    body = block(text, "MATRIX")
    labels, cells = {}, {}
    sc = None
    for line in body.splitlines():
        if not line.strip():
            continue
        line = re.sub(r"\\addlinespace\[[^\]]*\]", "", line).strip()
        line = re.sub(r"\\\\\s*$", "", line).strip()
        fields = [f.strip() for f in re.split(r"(?<!\\)&", line)]
        if len(fields) != 7:
            raise ValueError(f"matrix row with {len(fields)} fields: {line[:60]!r}")
        if fields[0]:
            label = pretty_label(fields[0])
            m = re.match(r"(S\d)\b", label)
            if m is None:
                raise ValueError(f"matrix row label {fields[0]!r}")
            sc = m.group(1)
            labels[sc] = label
        algo = fields[1].lower()
        if sc is None or algo not in ALGOS:
            raise ValueError(f"matrix row algorithm {fields[1]!r}")
        for stack, raw in zip(STACKS, fields[2:]):
            if raw == PENDING_CELL:      # ROTOR (restructure 2026-11-28, decision b): a TD3 cell without rotor-level data; no value
                cells[(sc, algo, stack)] = {"mean": None, "sect": False, "pending": True}
                continue
            mm = CELL_RE.fullmatch(raw)
            if mm is None:
                raise ValueError(f"{sc} {algo} {stack}: unreadable cell {raw[:50]!r}")
            fin = re.sub(r"\\textbf\{(.*)\}", r"\1", mm.group("fin"))
            if fin.startswith("--"):
                cells[(sc, algo, stack)] = {"mean": None, "sect": bool(SECT_RE.search(fin))}
                continue
            mean = MEAN_RE.match(fin)
            if mean is None:
                raise ValueError(f"{sc} {algo} {stack}: no final mean in {fin!r}")
            cells[(sc, algo, stack)] = {"mean": mean.group(1), "sect": False}
    want = {(s, a, k) for s in SCENS for a in ALGOS for k in STACKS}
    if set(cells) != want:
        raise ValueError(f"matrix block covers {len(cells)} of {len(want)} cells")
    return labels, cells


PAIR_RE = re.compile(r"(GP|CF|FM|IL|PA)\$>\$(GP|CF|FM|IL|PA)((?:\$\^\{\\S\}\$)?)")


def parse_orderings(text):
    """{(sc, algo): {'pairs': [(a, b), ...] as stack ids, 'dagger': bool, 'words': str | None}}. Raises ValueError."""
    body = block(text, "ORDERINGS")
    out = {}
    for line in body.splitlines():
        if not line.strip():
            continue
        line = re.sub(r"\\\\\s*$", "", line.strip()).strip()
        if line.startswith("\\multicolumn"):   # ROTOR (2026-11-28): the pending-cells marker line of the block
            continue
        fields = [f.strip() for f in re.split(r"(?<!\\)&", line)]
        if len(fields) != 4 or not re.fullmatch(r"S\d", fields[0]):
            raise ValueError(f"orderings row {line[:60]!r}")
        for algo, raw in zip(ALGOS, fields[2:]):
            dagger = bool(DAG_RE.search(raw))
            rest = SECT_RE.sub("", DAG_RE.sub("", raw)).strip()
            if rest in WORDS:
                out[(fields[0], algo)] = {"pairs": [], "dagger": dagger, "words": rest}
                continue
            toks = [t.strip() for t in rest.split(",")]
            pairs = []
            for t in toks:
                mm = PAIR_RE.fullmatch(t)
                if mm is None:
                    raise ValueError(f"{fields[0]} {algo}: unreadable pair {t!r} in {raw!r}")
                pairs.append((LETTER[mm.group(1)], LETTER[mm.group(2)]))
            out[(fields[0], algo)] = {"pairs": pairs, "dagger": dagger, "words": None}
    want = {(s, a) for s in SCENS for a in ALGOS}
    if set(out) != want:
        raise ValueError(f"orderings block covers {len(out)} of {len(want)} cells")
    return out


def leaders(cells, orderings):
    """{(sc, algo): set of stack ids}: the stacks with a value that no other stack is detected ahead of, for rows with a pair."""
    out = {}
    for (sc, algo), o in orderings.items():
        if not o["pairs"]:
            out[(sc, algo)] = set()
            continue
        valued = {k for k in STACKS if cells[(sc, algo, k)]["mean"] is not None}
        beaten = {b for _, b in o["pairs"]}
        out[(sc, algo)] = valued - beaten
    return out


def consistency_problems(cells, orderings):
    """Pairs must name stacks that have a value in the matrix block."""
    bad = []
    for (sc, algo), o in orderings.items():
        for a, b in o["pairs"]:
            for k in (a, b):
                if cells[(sc, algo, k)]["mean"] is None:
                    bad.append(f"{sc} {algo}: pair {LETTER_OF[a]}>{LETTER_OF[b]} names {k}, whose matrix cell is not run")
    return bad


# --------------------------------------------------------------------------------------------------------------- figure
def row_y(i, j):
    """Centre of row j (0 PPO, 1 TD3) of scenario i; row 0 on top."""
    return -(i * (2 * CELL_H + GAP) + j * CELL_H + CELL_H / 2)


def text_colour(face):
    r, g, b = mcolors.to_rgb(face)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b          # sRGB-weighted luminance of this cell's own face colour
    return "black" if lum > 0.45 else "white"


FIG_W_IN = 4.1
AX_LEFT_IN = 1.25                # room for the row names; the tight crop stays within 0.8 textwidth (297.6 pt)
AX_W_IN = 2.76                   # a cell is 39.8 pt wide: "100.0" and "5/5" (8 pt) side by side take 33 pt
ROW_PT = 13.0
UNIT_PT = AX_W_IN * 72 / 5       # points per data unit (one cell width)
K_GAP_PT = 2.5                   # between the mean and k/5
MEAN_W_PT, K_W_PT = 19.7, 11.0   # printed widths of "100.0" and "5/5" at 8 pt: the pair is centred in the cell as if the mean were 100.0
K_ALPHA = 0.75                   # k/5 is set apart from the mean by a lighter tone of the same colour


def seed_values(C):
    """{(sc, algo, stack): [five per-seed final-checkpoint headline values]} from figlib_v6.cells()."""
    return {(sc, algo, stack): v for (stack, sc, algo, rule), v in ((k[:4], v) for k, v in C.items() if len(k) == 4) if rule == "final"}


def n_high(values):
    return int(sum(v >= K_MIN for v in values))


def build(labels, cells, orderings, seeds=None):
    """seeds (see seed_values): when given, every valued cell prints k/5 beside its mean (same line, to its right)."""
    L.style()
    n_units = 16 * CELL_H + 7 * GAP
    ax_h_in = n_units * ROW_PT / 72
    top_in, bot_in = 0.36, 0.62
    fig = plt.figure(figsize=(FIG_W_IN, top_in + ax_h_in + bot_in))
    H = fig.get_figheight()
    ax = fig.add_axes([AX_LEFT_IN / FIG_W_IN, bot_in / H, AX_W_IN / FIG_W_IN, ax_h_in / H])
    ax.set_xlim(0, 5 * CELL_W)
    ax.set_ylim(-n_units, 0)
    ax.axis("off")
    lead = leaders(cells, orderings)
    for c, stack in enumerate(STACKS):
        ax.text((c + 0.5) * CELL_W, 0.12, HEAD[stack], ha="center", va="bottom", linespacing=0.95, clip_on=False)
    for i, sc in enumerate(SCENS):
        label = wrap_label(row_label(sc, labels[sc]), star=sc in STAR_ROWS)
        tl = ax.text(-27 / UNIT_PT, (row_y(i, 0) + row_y(i, 1)) / 2, label, ha="right", va="center", linespacing=1.0, clip_on=False)
        tl.set_gid(f"row|{sc}")
        for j, algo in enumerate(ALGOS):
            y = row_y(i, j)
            ax.text(-7.5 / UNIT_PT, y - 0.03, algo.upper(), ha="right", va="center", clip_on=False)
            if orderings[(sc, algo)]["dagger"]:
                t = ax.text(-6 / UNIT_PT, y + 0.02, "\u2021", ha="left", va="center", clip_on=False)
                t.set_gid(f"dag|{sc}|{algo}")
            for c, stack in enumerate(STACKS):
                cell = cells[(sc, algo, stack)]
                x0 = c * CELL_W
                if cell["mean"] is None:
                    face, shown, tcol = GREY, "--", GREY_TEXT
                else:
                    face, shown = CMAP(NORM(float(cell["mean"]))), cell["mean"]
                    tcol = text_colour(face)
                r = Rectangle((x0, y - CELL_H / 2), CELL_W, CELL_H, facecolor=face, edgecolor="white", linewidth=0.8, zorder=1)
                r.set_gid(f"cell|{sc}|{algo}|{stack}")
                ax.add_patch(r)
                has_k = seeds is not None and cell["mean"] is not None
                if has_k:      # mean right-aligned and k/5 left-aligned at fixed places: the pair is centred as a whole in the cell
                    pair_w = (MEAN_W_PT + K_GAP_PT + K_W_PT) / UNIT_PT
                    xm = x0 + (CELL_W - pair_w) / 2 + MEAN_W_PT / UNIT_PT
                    t = ax.text(xm, y - 0.03, shown, ha="right", va="center", color=tcol, zorder=3)
                    kt = ax.text(xm + K_GAP_PT / UNIT_PT, y - 0.03, f"{n_high(seeds[(sc, algo, stack)])}/5", ha="left", va="center",
                                 color=tcol, alpha=K_ALPHA, zorder=3)
                    kt.set_gid(f"k|{sc}|{algo}|{stack}")
                else:
                    t = ax.text(x0 + CELL_W / 2, y - 0.03, shown, ha="center", va="center", color=tcol, zorder=3)
                t.set_gid(f"val|{sc}|{algo}|{stack}")
                if cell["sect"]:
                    s = ax.text(x0 + CELL_W / 2 + 0.2, y + 0.02, "\u00a7", ha="left", va="center", color=GREY_TEXT, zorder=3)
                    s.set_gid(f"sect|{sc}|{algo}|{stack}")
                if stack in lead[(sc, algo)]:
                    inset = 0.03
                    box = dict(width=CELL_W - 2 * inset, height=CELL_H - 2 * inset, fill=False)
                    halo = Rectangle((x0 + inset, y - CELL_H / 2 + inset), edgecolor="white", linewidth=3.4, zorder=4, **box)
                    halo.set_gid(f"halo|{sc}|{algo}|{stack}")
                    ax.add_patch(halo)
                    o = Rectangle((x0 + inset, y - CELL_H / 2 + inset), edgecolor=OUTLINE, linewidth=1.7, zorder=5, **box)
                    o.set_gid(f"out|{sc}|{algo}|{stack}")
                    ax.add_patch(o)
    cax = fig.add_axes([(AX_LEFT_IN + 0.5 * CELL_W * AX_W_IN / 5) / FIG_W_IN, 0.38 / H, (AX_W_IN - CELL_W * AX_W_IN / 5) / FIG_W_IN, 0.075 / H])
    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    cb.outline.set_linewidth(0.4)
    cb.set_label("episodes, final checkpoint, mean of 5 seeds (%)", labelpad=2)
    cax.tick_params(length=2, width=0.5, pad=1)
    return fig


# --------------------------------------------------------------------------------------------------------------- read back
def read_figure(fig):
    """Everything the checks compare, read from the artists: values, face colours, texts, outlines, marks."""
    cell_face, val, out, sect, dag = {}, {}, set(), set(), set()
    val_col, kk, rows = {}, {}, {}
    for a in fig.findobj(Rectangle):
        g = a.get_gid() or ""
        if g.startswith("cell|"):
            _, sc, algo, stack = g.split("|")
            cell_face[(sc, algo, stack)] = tuple(a.get_facecolor())
        elif g.startswith("out|"):
            _, sc, algo, stack = g.split("|")
            out.add((sc, algo, stack))
    for a in fig.findobj(Text):
        g = a.get_gid() or ""
        if g.startswith("val|"):
            _, sc, algo, stack = g.split("|")
            val[(sc, algo, stack)] = a.get_text()
            val_col[(sc, algo, stack)] = mcolors.to_hex(a.get_color())
        elif g.startswith("k|"):
            _, sc, algo, stack = g.split("|")
            kk[(sc, algo, stack)] = a.get_text()
        elif g.startswith("row|"):
            rows[g[4:]] = a.get_text()
        elif g.startswith("sect|"):
            _, sc, algo, stack = g.split("|")
            sect.add((sc, algo, stack))
            assert a.get_text() == "\u00a7"
        elif g.startswith("dag|"):
            _, sc, algo = g.split("|")
            assert a.get_text() == "\u2021"
            dag.add((sc, algo))
    return {"face": cell_face, "val": val, "val_col": val_col, "out": out, "sect": sect, "dag": dag, "k": kk, "rows": rows}


def check_figure(fig, cells, orderings, seeds=None, labels=None):
    """Problems (empty = OK): printed values, cell colours, grey not-run cells, outlines, marks, all against the parsed blocks. With
    seeds (see seed_values) also every k/5 (recounted from the per-seed values, whose mean must equal the printed mean) and no k/5 on a
    not-run cell; with labels the row labels (the asterisk on exactly STAR_ROWS)."""
    bad = []
    got = read_figure(fig)
    if labels is not None:
        for sc in SCENS:
            want = wrap_label(row_label(sc, labels[sc]), star=sc in STAR_ROWS)
            if got["rows"].get(sc) != want:
                bad.append(f"{sc}: row label {got['rows'].get(sc)!r} != {want!r}")
            if got["rows"].get(sc, "").split("\n(")[0].endswith("*") != (sc in STAR_ROWS):
                bad.append(f"{sc}: asterisk {'missing' if sc in STAR_ROWS else 'present'} on the row label")
    if seeds is not None:
        for k, cell in sorted(cells.items()):
            tag = " ".join(k)
            if cell["mean"] is None:
                if k in got["k"]:
                    bad.append(f"{tag}: k/5 printed on a not-run cell")
                continue
            v = seeds.get(k)
            if v is None or len(v) != 5:
                bad.append(f"{tag}: no five per-seed values for k")
                continue
            if abs(float(np.mean(v)) - float(cell["mean"])) > 0.051:
                bad.append(f"{tag}: per-seed mean {np.mean(v):.2f} != printed mean {cell['mean']}")
            if got["k"].get(k) != f"{n_high(v)}/5":
                bad.append(f"{tag}: k printed {got['k'].get(k)!r} != {n_high(v)}/5 from the per-seed values")
        for k in sorted(set(got["k"]) - set(cells)):
            bad.append(f"{' '.join(k)}: k/5 for no cell")
    want_keys = set(cells)
    for name in ("face", "val"):
        if set(got[name]) != want_keys:
            bad.append(f"{name}: {len(got[name])} artists for {len(want_keys)} cells")
    grey = mcolors.to_rgba(GREY)
    for k, cell in sorted(cells.items()):
        if k not in got["face"] or k not in got["val"]:
            continue
        tag = " ".join(k)
        face, shown = got["face"][k], got["val"][k]
        if cell["mean"] is None:
            if shown != "--":
                bad.append(f"{tag}: not-run cell prints {shown!r}, not '--'")
            if not np.allclose(face, grey):
                bad.append(f"{tag}: not-run cell is not grey")
            if (k in got["sect"]) != cell["sect"]:
                bad.append(f"{tag}: section mark {k in got['sect']} != block {cell['sect']}")
        else:
            if shown != cell["mean"]:
                bad.append(f"{tag}: printed {shown!r} != block final mean {cell['mean']!r}")
            if not np.allclose(face, CMAP(NORM(float(cell["mean"]))), atol=1e-6):
                bad.append(f"{tag}: face colour does not encode {cell['mean']}")
            if np.allclose(face, grey):
                bad.append(f"{tag}: valued cell is grey")
            if k in got["sect"]:
                bad.append(f"{tag}: section mark on a valued cell")
            if got["val_col"].get(k) != mcolors.to_hex(text_colour(face)):
                bad.append(f"{tag}: text colour {got['val_col'].get(k)} breaks the contrast rule")
    lead = leaders(cells, orderings)
    want_out = {(sc, algo, k) for (sc, algo), s in lead.items() for k in s}
    for k in sorted(want_out - got["out"]):
        bad.append(f"{' '.join(k)}: leading-group outline missing")
    for k in sorted(got["out"] - want_out):
        bad.append(f"{' '.join(k)}: outline drawn but the stack is not in the leading group")
    for k in sorted(got["out"]):
        if cells.get(k, {}).get("mean") is None:
            bad.append(f"{' '.join(k)}: outline on a not-run cell")
    want_dag = {k for k, o in orderings.items() if o["dagger"]}
    if got["dag"] != want_dag:
        bad.append(f"double-dagger marks {sorted(got['dag'])} != block {sorted(want_dag)}")
    return bad


def generator_problems(text):
    """Regenerate MATRIX and ORDERINGS in process from the generators' own functions and compare with the blocks of `text`.
    The generators' --check reads fixed paths (main.tex / supplementary.tex), so it cannot be pointed at --tex; their functions can."""
    sys.path.insert(0, os.path.join(L.ROOT, "analysis"))
    import json
    import emit_v6_tables as E
    import emit_v6_scoring as S
    bad = []
    D = E.load()
    C = E.cells(D)
    want_m = E.BLOCKS["MATRIX"][1](C)
    S.check_complete(C)
    wall = json.load(open(S.WALL))
    try:
        e1 = json.load(open(S.E1_REPORT, encoding="utf-8"))
    except OSError:
        e1 = None
    # r76: as emit_v6_scoring.main does, with ProjectAirSim's redraw and, in task mode, the H3 bundle's redraw (the double dagger)
    want_o = S.blocks(C, wall, e1, S.pas_redraw_values(), h3=S.load_h3() if E._task_mode(C) else None)["ORDERINGS"][1]()
    for name, want in (("MATRIX", want_m), ("ORDERINGS", want_o)):
        try:
            have = block(text, name)
        except ValueError as e:
            bad.append(str(e))
            continue
        if have != want:
            bad.append(f"V6_{name} in --tex differs from the generator's output")
    return bad


def problems(fig, text, generator=True, seeds=None):
    try:
        labels, cells = parse_matrix(text)
        orderings = parse_orderings(text)
    except ValueError as e:
        return [f"block unreadable: {e}"]
    bad = consistency_problems(cells, orderings)
    bad += check_figure(fig, cells, orderings, seeds, labels)
    bad += L.figure_problems(fig, NAME)
    if generator:
        bad += generator_problems(text)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tex", default=DEFAULT_TEX, help="the tex file holding the V6_MATRIX and V6_ORDERINGS blocks")
    ap.add_argument("--no-generator", action="store_true", help="skip the in-process comparison with the two generators")
    a = ap.parse_args(argv)
    text = open(a.tex, encoding="utf-8").read()
    try:
        labels, cells = parse_matrix(text)
        orderings = parse_orderings(text)
    except ValueError as e:
        print(f"XX block unreadable: {e}")
        return 1
    seeds = seed_values(L.cells())
    fig = build(labels, cells, orderings, seeds)
    bad = problems(fig, text, generator=not a.no_generator, seeds=seeds)
    if a.check:
        plt.close(fig)
        for b in bad:
            print("XX", b)
        lead = leaders(cells, orderings)
        n_val = sum(c["mean"] is not None for c in cells.values())
        print(f"{n_val} valued cells, {len(cells) - n_val} not-run cells, {sum(len(v) for v in lead.values())} outlined, "
              f"{sum(o['dagger'] for o in orderings.values())} double-dagger rows"
              + ("" if not a.no_generator else " (generator comparison skipped)"))
        for sc in SCENS:
            print(sc, *(f"{al.upper()}:{','.join(LETTER_OF[k] for k in STACKS if k in lead[(sc, al)]) or '-'}" for al in ALGOS))
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    if not L.include_status(NAME)[2]:      # retired from the paper on 2026-11-01 (r44): never write a figure no tex file includes
        print(f"{NAME} is not included in main.tex or supplementary.tex (retired by plot_v6_seedbars.py); nothing written")
        plt.close(fig)
        return 0
    L.save(fig, NAME)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
