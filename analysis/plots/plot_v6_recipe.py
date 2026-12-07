#!/usr/bin/env python3
"""F-recipe: IsaacLab PPO under single and paired changes from the reference recipe (main.tex, fig:recipe).

    UAV_REPO=<repo root> .venv/bin/python experiments/plot_v6_recipe.py [--check] [--s1-csv PATH] [--s4-dir PATH]
        [--s4-extra PATH] [--allow-missing-s1] [--supp PATH]

A horizontal dot plot, one row per variant: the reference recipe first, then the single-setting changes at 5 M transitions,
a rule, then the paired changes, the 20 M run and the 2048-environment configuration. Panel (a) is S1 evaluation Reach (%)
per seed, from the evaluation-only re-score CSV (columns unit,cell,seed,reach_success_rate,completion_rate,mean_ep_steps);
panel (b) is S4 course completion (%) per seed at the final checkpoint, from the payloads grid_<cell>_s<seed>_F.json in
--s4-dir plus two variants (reference, 2048 configuration) that have no payload of their own and come from --s4-extra
(variant,seed,completion_rate; '#' lines are comments). One dot per seed with a small vertical offset by seed, so equal values
stay countable; the number of seeds n stands at the end of each row. In panel (a) marker fill is the S1 training outcome of the
run: filled = it flew, open = it crashed early (keyed "(a)"). Every dot of panel (b) is one filled marker, keyed "S4 run, final checkpoint (b)" (the S4 runs are separate
runs). The outcome is derived from
mean_ep_steps of the re-score CSV with the thresholds of the training-log rule (flies at 100 steps or more, crashes early
below 20), applied to the evaluation episode length; --check compares every derived outcome with the S1 outcome column of
Table S22 (the training-log reading). 8 pt lettering only, no title or caption inside the figure.

Default inputs are tracked in the repository under analysis/inputs/data/recipe_fig/.

Refuses: an S1 cell it does not know; a missing S1 CSV (unless --allow-missing-s1, which draws panel (a) empty); an S1 episode
length that is neither a flying nor a crashing one; an S4 payload whose scenario is not S4 or whose reward_mode is not course;
a payload of a cell it does not know.
--check: every plotted S4 value equals its payload (the payloads are re-read, not taken from the plotting path), every plotted
S1 value equals its CSV row, every outcome equals the S1 outcome column of Table S22, every S1 Reach equals the Reach column of
Table S22 where that is filled, the extra CSV rows equal the per-seed S4 values of Table S22, the variant order and the cell
sets are the fixed ones, the figure uses 8 pt lettering only and prints at 8-12 pt; exit 1 on failure.
Writes opendiscovery_ai/figures/recipe.{pdf,png}.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.transforms as mtransforms

import figlib_v6 as L

DATA = os.path.join(L.ROOT, "analysis", "inputs", "data", "recipe_fig")
DEFAULT_S4_DIR = os.path.join(DATA, "grid_payloads")
DEFAULT_S4_EXTRA = os.path.join(DATA, "recipe_s4_extra.csv")
DEFAULT_S1_CSV = os.path.join(DATA, "rs1_table.csv")

# Row order, top to bottom. Group 1: the reference recipe, then the single-setting changes at 5 M transitions. Group 2, below a
# rule: the paired changes, the reference trained for 20 M transitions, and the 2048-environment configuration.
SINGLE = ["reference", "no entropy", "value 1.0, grad 1.0", "orthogonal init", "2048 envs", "5 epochs x 4", "ELU",
          "reward norm", "24-step", "64-step"]
COMPOSITE = ["ELU + orthogonal", "2048 + reward norm", "20M", "2048 config"]
VARIANTS = SINGLE + COMPOSITE
FIXED_ORDER = ("reference", "no entropy", "value 1.0, grad 1.0", "orthogonal init", "2048 envs", "5 epochs x 4", "ELU",
               "reward norm", "24-step", "64-step", "ELU + orthogonal", "2048 + reward norm", "20M", "2048 config")
LABELS = {"reference": "reference recipe", "no entropy": "no entropy bonus", "value 1.0, grad 1.0": "value weight, grad norm 1.0",
          "orthogonal init": "orthogonal init.", "2048 envs": "2,048 environments", "5 epochs x 4": "5 epochs, 4 minibatches",
          "ELU": "ELU", "reward norm": "reward normalization", "24-step": "24-step rollouts", "64-step": "64-step rollouts",
          "ELU + orthogonal": "ELU + orthogonal init.", "2048 + reward norm": "2,048 envs. + reward norm.",
          "20M": "20 M transitions", "2048 config": "2,048 configuration"}
# the first cell of the variant's row in Table S22 of the supplement, for the cross-checks
S22_ROW = {"reference": "none (reference)", "no entropy": "no entropy bonus",
           "value 1.0, grad 1.0": "value-loss weight and gradient-norm limit 1.0", "orthogonal init": "orthogonal initialization",
           "2048 envs": "2{,}048 environments", "5 epochs x 4": "5 epochs of 4 minibatches", "ELU": "ELU activations",
           "ELU + orthogonal": "ELU and orthogonal initialization", "reward norm": "reward normalization",
           "2048 + reward norm": "2{,}048 environments and reward normalization", "24-step": "24-step rollouts",
           "64-step": "64-step rollouts"}
FLEW_MIN, CRASH_MAX = 100.0, 20.0      # steps: the thresholds of the training-log rule, applied to the evaluation episode length

S1_CELLS = {"R1": "reference", "R1c": "reference", "RA1": "no entropy", "RA2": "value 1.0, grad 1.0",
            "RA3b": "orthogonal init", "RA5": "2048 envs", "RA6": "5 epochs x 4", "RA3a": "ELU", "RA3": "ELU + orthogonal",
            "R2": "reward norm", "RAB": "2048 + reward norm", "RA4": "24-step", "RA7": "64-step", "C0": "2048 config"}
S4_CELLS = {"RBA1": "no entropy", "RBA3": "ELU + orthogonal", "RBA4": "24-step", "RBA5": "2048 envs", "RBA6": "5 epochs x 4",
            "RBAB": "2048 + reward norm", "RB1": "reward norm", "RB2": "20M"}
S4_EXTRA_VARIANTS = ("reference", "2048 config")
S1_COLUMNS = ["unit", "cell", "seed", "reach_success_rate", "completion_rate", "mean_ep_steps"]
DY = 0.14         # vertical offset per seed step from seed 3, in rows: five seeds (n = 5) span 0.56 row, so stacks never reach the next row
N_X = 1.16        # x of the "n = k" labels in axes fractions: clear of the dots at 100 %
GROUP_GAP = 0.9    # extra space between the single-change rows and the rest, in rows
KEY_COLOR = L.STACK_COLOR["il"]          # IsaacLab purple (Tableau 10); every dot is PPO, so a circle


class RecipeError(Exception):
    pass


# ---------------------------------------------------------------- loading

def _num(x, what):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise RecipeError(f"{what}: {x!r} is not a number")
    if not (0.0 <= v <= 100.0):
        raise RecipeError(f"{what}: {v} outside 0-100")
    return v


def outcome_from_steps(steps, what):
    """'F' (flew) from an episode length of at least FLEW_MIN steps, 'C' (crashed early) below CRASH_MAX; anything between is
    refused rather than guessed."""
    try:
        v = float(steps)
    except (TypeError, ValueError):
        raise RecipeError(f"{what}: mean_ep_steps {steps!r} is not a number")
    if v >= FLEW_MIN:
        return "F"
    if v < CRASH_MAX:
        return "C"
    raise RecipeError(f"{what}: mean_ep_steps {v} is neither a flying (>= {FLEW_MIN:g}) nor an early-crash (< {CRASH_MAX:g}) length")


def load_s1(path, allow_missing=False):
    """({variant: {seed: reach %}}, {variant: {seed: 'F'|'C'}}) from the re-score CSV, or ({}, {}) when it is absent and
    allow_missing."""
    if path is None or not os.path.isfile(path):
        if allow_missing:
            print(f"S1 CSV absent ({path}): panel (a) is drawn empty (--allow-missing-s1)")
            return {}, {}
        raise RecipeError(f"S1 CSV {path} does not exist (pass --allow-missing-s1 to draw panel (a) empty)")
    out, flags = {}, {}
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        miss = [c for c in S1_COLUMNS if c not in (rd.fieldnames or [])]
        if miss:
            raise RecipeError(f"S1 CSV lacks columns {miss}")
        for r in rd:
            cell = r["cell"].strip()
            if cell not in S1_CELLS:
                raise RecipeError(f"S1 CSV: unknown cell {cell!r}")
            try:
                seed = int(r["seed"])
            except ValueError:
                raise RecipeError(f"S1 CSV: cell {cell}: seed {r['seed']!r} is not an integer")
            v = _num(r["reach_success_rate"], f"S1 CSV {cell} s{seed} reach_success_rate")
            var = S1_CELLS[cell]
            if seed in out.setdefault(var, {}):
                raise RecipeError(f"S1 CSV: {var!r} seed {seed} appears twice (cell {cell})")
            out[var][seed] = v
            flags.setdefault(var, {})[seed] = outcome_from_steps(r["mean_ep_steps"], f"S1 CSV {cell} s{seed}")
    return out, flags


_FILE = re.compile(r"^grid_(?P<cell>[A-Za-z0-9]+)_s(?P<seed>\d+)_F\.json$")


def load_s4_payloads(s4_dir):
    """({variant: {seed: completion %}}, [(cell, seed) ignored]) from grid_<cell>_s<seed>_F.json."""
    out, ignored = {}, []
    files = sorted(glob.glob(os.path.join(s4_dir, "grid_*_F.json")))
    if not files:
        raise RecipeError(f"no grid_*_F.json payloads in {s4_dir}")
    for p in files:
        m = _FILE.match(os.path.basename(p))
        if not m:
            raise RecipeError(f"{os.path.basename(p)}: file name is not grid_<cell>_s<seed>_F.json")
        cell, seed = m["cell"], int(m["seed"])
        with open(p) as f:
            d = json.load(f)
        if cell in S4_CELLS:
            if d.get("scenario") != "S4":
                raise RecipeError(f"{os.path.basename(p)}: scenario {d.get('scenario')!r}, expected 'S4'")
            if d.get("reward_mode") != "course":
                raise RecipeError(f"{os.path.basename(p)}: reward_mode {d.get('reward_mode')!r}, expected 'course'")
            if "completion_rate" not in d:
                raise RecipeError(f"{os.path.basename(p)}: no completion_rate")
            var = S4_CELLS[cell]
            if seed in out.setdefault(var, {}):
                raise RecipeError(f"{var!r} seed {seed} appears twice")
            out[var][seed] = _num(d["completion_rate"], f"{os.path.basename(p)} completion_rate")
        elif cell in S1_CELLS:
            if d.get("scenario") == "S4":
                raise RecipeError(f"{os.path.basename(p)}: cell {cell} is an S1 cell but the payload says scenario S4")
            ignored.append((cell, seed))
        else:
            raise RecipeError(f"{os.path.basename(p)}: unknown cell {cell!r}")
    return out, ignored


def load_extra(path):
    """{variant: {seed: completion %}} from the extra CSV (variant,seed,completion_rate; '#' lines are comments)."""
    if not os.path.isfile(path):
        raise RecipeError(f"S4 extra CSV {path} does not exist")
    with open(path, newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    rd = csv.DictReader(lines)
    miss = [c for c in ("variant", "seed", "completion_rate") if c not in (rd.fieldnames or [])]
    if miss:
        raise RecipeError(f"S4 extra CSV lacks columns {miss}")
    out = {}
    for r in rd:
        var = r["variant"].strip()
        if var not in S4_EXTRA_VARIANTS:
            raise RecipeError(f"S4 extra CSV: variant {var!r} is not one of {S4_EXTRA_VARIANTS}")
        seed = int(r["seed"])
        if seed in out.setdefault(var, {}):
            raise RecipeError(f"S4 extra CSV: {var!r} seed {seed} appears twice")
        out[var][seed] = _num(r["completion_rate"], f"S4 extra CSV {var} s{seed}")
    return out


def load_s4(s4_dir, extra_path):
    pay, ignored = load_s4_payloads(s4_dir)
    ex = load_extra(extra_path)
    both = sorted(set(pay) & set(ex))
    if both:
        raise RecipeError(f"S4 variants {both} have a payload and an extra row")
    data = dict(pay)
    data.update(ex)
    return data, ignored


# ---------------------------------------------------------------- drawing

# included at 0.75 \\textwidth = 279 pt, so saved at that width (tight crop included): 8 pt prints at 8 pt or more
FIGSIZE = (3.75, 4.5)
ADJUST = dict(left=0.385, right=0.885, top=0.95, bottom=0.27, wspace=0.70)


def row_positions():
    """{variant: y} with y growing downward (the axes are inverted); a gap opens after the single-change group."""
    return {v: i + (GROUP_GAP if i >= len(SINGLE) else 0.0) for i, v in enumerate(VARIANTS)}


def build(s1, s4, flags=None):
    """Two panels sharing the rows. Every point carries a gid 'panel|variant|seed' for --check; in panel (a) the marker fill is the
    S1 outcome of that run (flags: {variant: {seed: 'F'|'C'}}); in panel (b) every dot is the same filled marker."""
    flags = flags or {}
    L.style()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    col = KEY_COLOR
    ypos = row_positions()
    for ax, panel, data, xlab in ((axes[0], "a", s1, "S1 evaluation Reach (%)"),
                                  (axes[1], "b", s4, "S4 completion (%)")):
        trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        for var in VARIANTS:
            y0 = ypos[var]
            ax.axhline(y0, color=L.GUIDE, lw=0.4, zorder=0)
            vals = data.get(var, {})
            for seed, v in sorted(vals.items()):
                y = y0 + (seed - 3) * DY
                fl = flags.get(var, {}).get(seed) if panel == "a" else "F"     # (b): separate runs, one neutral filled marker
                if fl == "F":
                    pt = ax.scatter(v, y, s=10, marker="o", color=col, zorder=3, clip_on=False)
                elif fl == "C":
                    pt = ax.scatter(v, y, s=10, marker="o", facecolors="white", edgecolors=col, linewidths=0.8, zorder=3,
                                    clip_on=False)
                else:
                    raise RecipeError(f"panel (a) {var} seed {seed}: no S1 outcome")
                pt.set_gid(f"{panel}|{var}|{seed}")
                pt.recipe_kind = fl
            if vals:
                ax.text(N_X, y0, f"n = {len(vals)}", transform=trans, va="center", ha="left")
            else:
                ax.text(0.5, y0, "not run", transform=trans, va="center", ha="center", color=L.KEY)
        rule = (ypos[SINGLE[-1]] + ypos[COMPOSITE[0]]) / 2
        ax.axhline(rule, color="black", lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(ypos[VARIANTS[-1]] + 0.6, -0.6)
        ax.set_xlabel(xlab.replace(" Reach", "\nReach"))        # two lines: the panels are narrow (the figure is saved at its include width)
        ax.set_title(f"({panel})", loc="left")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks([ypos[v] for v in VARIANTS])
    axes[0].set_yticklabels([LABELS[v] for v in VARIANTS])
    keys = [Line2D([], [], marker="o", ls="", color=col, markersize=3.6, label="flew on S1 (a)"),
            Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.8, markersize=3.6,
                   label="crashed early on S1 (a)"),
            Line2D([], [], marker="o", ls="", color=col, markersize=3.6, label="S4 run, final checkpoint (b)")]   # (b): every dot filled
    fig.subplots_adjust(**ADJUST)
    fig.legend(handles=keys, loc="lower center", ncol=1, handletextpad=0.4, bbox_to_anchor=(0.5, 0.0))
    return fig


def plotted(fig):
    """({(panel, variant, seed): x}, {(panel, variant, seed): marker kind 'F'|'C'|'N'}, y tick labels, {(panel, variant): n text})."""
    pts, kinds, ns = {}, {}, {}
    for ax, panel in zip(fig.axes, "ab"):
        for c in ax.collections:
            g = c.get_gid()
            if g:
                p, var, seed = g.split("|")
                pts[(p, var, int(seed))] = float(c.get_offsets()[0][0])
                kinds[(p, var, int(seed))] = c.recipe_kind
        for t in ax.texts:
            ns[(panel, t.get_text())] = t.get_position()
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    return pts, kinds, labels, ns


# ---------------------------------------------------------------- checks

def parse_s4_cell(cell):
    """The S4 column of a Table S22 row: '0 0 0' -> seeds 1-3; '100 on seeds 1--5$^{a}$' -> seeds 1-5; '--' -> {}."""
    cell = cell.strip()
    m = re.match(r"^(\d+(?:\.\d+)?) on seeds (\d+)--(\d+)", cell)
    if m:
        return {s: float(m[1]) for s in range(int(m[2]), int(m[3]) + 1)}
    if cell == "--":
        return {}
    toks = cell.split()
    if toks and all(re.fullmatch(r"\d+(?:\.\d+)?", t) for t in toks):
        return {i + 1: float(t) for i, t in enumerate(toks)}
    raise RecipeError(f"cannot parse S4 cell {cell!r} of Table S22")


def s22_rows(tex):
    """[cells] of the data rows of the table labelled stab:recipe."""
    i = tex.find("\\label{stab:recipe}")
    if i < 0:
        raise RecipeError("supplement has no \\label{stab:recipe}")
    j = tex.index("\\midrule", i)
    k = tex.index("\\bottomrule", j)
    body = tex[j:k].replace("\\midrule", "")
    rows = []
    for r in body.split("\\\\"):
        r = r.strip()
        if not r:
            continue
        rows.append([c.strip() for c in r.split("&")])
    return rows


def extra_vs_table_problems(extra, supp_path):
    bad = []
    try:
        with open(supp_path, encoding="utf-8") as f:
            rows = s22_rows(f.read())
        want = {}
        for cells in rows:
            if cells[0] == "none (reference)":
                want["reference"] = parse_s4_cell(cells[3])
            elif cells[0].startswith("2{,}048 environments, 24-step rollouts"):
                want["2048 config"] = parse_s4_cell(cells[3])
    except (RecipeError, OSError, ValueError) as e:
        return [f"Table S22 not readable: {e}"]
    for var in S4_EXTRA_VARIANTS:
        if var not in want:
            bad.append(f"Table S22 has no row for {var!r}")
        elif extra.get(var) != want[var]:
            bad.append(f"extra CSV {var!r} {extra.get(var)} != Table S22 {want[var]}")
    return bad


def s1_vs_table_problems(s1, flags, supp_path):
    """Every derived S1 outcome equals the F/C string of Table S22, and every S1 Reach equals the Reach column where it is
    filled (a \\pending cell is skipped). Variants without a row in the table are not compared."""
    try:
        with open(supp_path, encoding="utf-8") as f:
            rows = {c[0]: c for c in s22_rows(f.read())}
    except (RecipeError, OSError, ValueError) as e:
        return [f"Table S22 not readable: {e}"]
    bad = []
    for var, name in S22_ROW.items():
        cells = rows.get(name)
        if cells is None or var not in flags:
            continue
        word = {"fly": "F", "crash": "C"}          # Table S22 writes the S1 outcome in words
        out_toks = [word.get(t, t) for t in cells[1].split()]
        if all(t in ("F", "C") for t in out_toks):
            got = [flags[var].get(i + 1) for i in range(len(out_toks))]
            if got != out_toks or sorted(flags[var]) != list(range(1, len(out_toks) + 1)):
                bad.append(f"S1 outcome {var!r}: derived {''.join(map(str, got))} {sorted(flags[var])} != Table S22 {out_toks}")
        reach_toks = cells[2].split()
        if reach_toks and all(re.fullmatch(r"\d+(?:\.\d+)?", t) for t in reach_toks):
            got = [s1[var].get(i + 1) for i in range(len(reach_toks))]
            if got != [float(t) for t in reach_toks]:
                bad.append(f"S1 Reach {var!r}: CSV {got} != Table S22 {reach_toks}")
    return bad


def check_problems(fig, s1, flags, s4, s4_dir, extra_path, s1_csv, allow_missing_s1, supp_path):
    """Everything --check verifies. The payloads and CSVs are re-read here, independently of the plotting path."""
    bad = []
    pts, kinds, labels, ns = plotted(fig)
    if tuple(VARIANTS) != FIXED_ORDER:
        bad.append(f"variant order {VARIANTS} != the fixed order")
    if tuple(labels) != tuple(LABELS[v] for v in FIXED_ORDER):
        bad.append(f"y tick labels {labels} != the fixed order")
    if sorted(S4_CELLS) != sorted(["RBA1", "RBA3", "RBA4", "RBA5", "RBA6", "RBAB", "RB1", "RB2"]):
        bad.append(f"S4 cell set changed: {sorted(S4_CELLS)}")
    if sorted(S1_CELLS) != sorted(["R1", "R1c", "RA1", "RA2", "RA3b", "RA5", "RA6", "RA3a", "RA3", "R2", "RAB", "RA4",
                                   "RA7", "C0"]):
        bad.append(f"S1 cell set changed: {sorted(S1_CELLS)}")
    # S4: payloads re-read from disk
    expect = {}
    found_cells = set()
    for p in sorted(glob.glob(os.path.join(s4_dir, "grid_*_F.json"))):
        m = _FILE.match(os.path.basename(p))
        if not m or m["cell"] not in S4_CELLS:
            continue
        with open(p) as f:
            d = json.load(f)
        found_cells.add(m["cell"])
        if d.get("scenario") != "S4" or d.get("reward_mode") != "course":
            bad.append(f"{os.path.basename(p)}: scenario/reward_mode {d.get('scenario')}/{d.get('reward_mode')}")
        expect[("b", S4_CELLS[m["cell"]], int(m["seed"]))] = float(d["completion_rate"])
    for c in sorted(set(S4_CELLS) - found_cells):
        bad.append(f"S4 cell {c} has no payload in {s4_dir}")
    with open(extra_path, newline="") as f:
        ex_lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    extra = {}
    for r in csv.DictReader(ex_lines):
        expect[("b", r["variant"].strip(), int(r["seed"]))] = float(r["completion_rate"])
        extra.setdefault(r["variant"].strip(), {})[int(r["seed"])] = float(r["completion_rate"])
    got_b = {k: v for k, v in pts.items() if k[0] == "b"}
    for k, v in expect.items():
        if k not in got_b:
            bad.append(f"S4 {k[1]} s{k[2]}: payload value {v} not plotted")
        elif abs(got_b[k] - v) > 1e-9:
            bad.append(f"S4 {k[1]} s{k[2]}: plotted {got_b[k]} != payload {v}")
    for k in got_b:
        if k not in expect:
            bad.append(f"S4 {k[1]} s{k[2]}: plotted but no payload or extra row")
    # S1: CSV re-read, values and the outcome of the marker
    got_a = {k: v for k, v in pts.items() if k[0] == "a"}
    if os.path.isfile(s1_csv):
        exp_a, exp_f = {}, {}
        with open(s1_csv, newline="") as f:
            for r in csv.DictReader(f):
                if r["cell"].strip() in S1_CELLS:
                    k = (S1_CELLS[r["cell"].strip()], int(r["seed"]))
                    exp_a[("a",) + k] = float(r["reach_success_rate"])
                    exp_f[k] = outcome_from_steps(r["mean_ep_steps"], f"S1 CSV {k}")
        for k, v in exp_a.items():
            if k not in got_a:
                bad.append(f"S1 {k[1]} s{k[2]}: CSV value {v} not plotted")
            elif abs(got_a[k] - v) > 1e-9:
                bad.append(f"S1 {k[1]} s{k[2]}: plotted {got_a[k]} != CSV {v}")
        for k in got_a:
            if k not in exp_a:
                bad.append(f"S1 {k[1]} s{k[2]}: plotted but not in the CSV")
        # marker fill: panel (a) shows the S1 outcome of its run; every dot of panel (b) is the one neutral filled marker
        for k, kind in kinds.items():
            want = exp_f.get((k[1], k[2])) if k[0] == "a" else "F"
            if kind != want:
                bad.append(f"marker {k}: drawn {kind}, expected {want}")
    elif not allow_missing_s1:
        bad.append(f"S1 CSV {s1_csv} missing")
    elif got_a:
        bad.append("S1 panel has points but the CSV is absent")
    # n at the end of each row equals the number of dots
    for panel in "ab":
        for var in VARIANTS:
            n = len([1 for k in pts if k[0] == panel and k[1] == var])
            want = f"n = {n}" if n else "not run"
            if (panel, want) not in ns:
                bad.append(f"panel ({panel}) {var}: row end text {want!r} missing")
    bad += extra_vs_table_problems(extra, supp_path)
    bad += s1_vs_table_problems(s1, flags, supp_path)
    bad += L.figure_problems(fig, "recipe")
    return bad


# ---------------------------------------------------------------- main

def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--s1-csv", default=DEFAULT_S1_CSV)
    ap.add_argument("--s4-dir", default=DEFAULT_S4_DIR)
    ap.add_argument("--s4-extra", default=DEFAULT_S4_EXTRA)
    ap.add_argument("--allow-missing-s1", action="store_true")
    ap.add_argument("--supp", default=os.path.join(L.ROOT, "analysis", "inputs", "supp_moved_r14.tex"),   # r14: Table stab:recipe moved out of the supplement
                    help="supplement whose Table S22 the extra rows and the S1 columns are checked against")
    return ap.parse_args(argv)


def main(argv):
    a = parse_args(argv)
    try:
        s1, flags = load_s1(a.s1_csv, a.allow_missing_s1)
        s4, ignored = load_s4(a.s4_dir, a.s4_extra)
    except RecipeError as e:
        print("XX", e)
        return 1
    if ignored:
        by = {}
        for c, s in ignored:
            by.setdefault(c, []).append(s)
        print("ignored (S1 cells, not S4): " + ", ".join(f"{c} s{','.join(map(str, v))}" for c, v in sorted(by.items())))
    fig = build(s1, s4, flags)
    bad = check_problems(fig, s1, flags, s4, a.s4_dir, a.s4_extra, a.s1_csv, a.allow_missing_s1, a.supp)
    plt.close(fig)
    if a.check:
        for b in bad:
            print("XX", b)
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(build(s1, s4, flags), "recipe")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
