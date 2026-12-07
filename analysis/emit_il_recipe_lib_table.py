#!/usr/bin/env python3
"""emit_il_recipe_lib_table.py: the body rows of the main-text table "IsaacLab PPO under three recipes and four libraries" (r100).

the PI 2026-11-23: panel b of Figure 3 (IsaacLab recipes, one mark per seed) became a table of mean +- SD, six rows, S1-S8. The rows are
IsaacLab PPO, 5 M transitions, final checkpoint, five seeds (1-5):

  1  SB3, shared recipe (matrix)        row D of plot_v6_budget_recipe.load_recipes (plot_v6_levers.load_d): the matrix's IsaacLab PPO column
  2  SB3, script recipe                 row A (plot_v6_levers.load_a): 128 envs x 64 steps
  3  SB3, script recipe, 256x16         row B: the reference collection shape
  4  RSL-RL, own defaults               plot_v6_library.table key (rsl_rl, sc, 'final')
  5  skrl, own defaults                 (skrl, sc, 'final')
  6  rl-games, own defaults             (rl_games, sc, 'final')

A cell is `mean $\\pm$ SD`: the five-seed mean and the sample SD (n - 1), one decimal rounded half up; the highest mean of each scenario in bold (ties all bold, none on an all-zero column). Nothing is looked up by
hand: every number comes from the two loaders. The emitter REFUSES (exit 1, nothing printed) when a row has other than five seeds, when
row D differs from the matrix's own cells (figlib_v6.cells, an independent reader), when row 2 differs from the library study's SB3 row, or
when a number the paper prints (the heat map's IsaacLab PPO column; the library paragraph of Section 5.2.3) is not the table's.

    .venv/bin/python analysis/emit_il_recipe_lib_table.py                 # print the rows
    .venv/bin/python analysis/emit_il_recipe_lib_table.py --check MAIN.tex  # diff the block between the markers, exit 1 on drift

Markers in main.tex: `%% V6_IL_RECIPE_LIB_BEGIN` and `%% V6_IL_RECIPE_LIB_END` (a line starting with the marker; the rest of the line is free).
There is no --paste: the maintainer puts the block in.
"""
import argparse
import os
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.exists(os.path.join(ROOT, ".git")):                       # worktree: .git is a file, so exists(), not isdir()
    ROOT = os.path.dirname(ROOT)
EXP = os.path.join(ROOT, "experiments")
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_budget_recipe as B  # noqa: E402
import plot_v6_library as P  # noqa: E402
import plot_v6_levers as V  # noqa: E402

BEGIN, END = "%% V6_IL_RECIPE_LIB_BEGIN", "%% V6_IL_RECIPE_LIB_END"
SCENS = list(B.SCENS)                      # S1 ... S8
SEEDS = 5
# (label, source) in table order; source = ("recipe", row id) or ("lib", library key)
# maintainer 2026-11-28 (item 3): the first column is the wrench-level shared-recipe control (arms il_ppo_128x64_mb256_ortho and
# task_il_ppo_128x64_mb256_ortho), no longer the matrix's IsaacLab column (the matrix row is IL-R since the rotor restructure); its header
# reads "shared, body wrench" (the header line lives in main.tex outside the block: the maintainer's).
ROWS = [("SB3, shared recipe, body wrench", ("recipe", "D")),
        ("SB3, script recipe", ("recipe", "A")),
        ("SB3, script recipe, 256$\\times$16", ("recipe", "B")),
        ("RSL-RL, own defaults", ("lib", "rsl_rl")),
        ("skrl, own defaults", ("lib", "skrl")),
        ("rl-games, own defaults", ("lib", "rl_games"))]
GAP_AFTER = 3                              # a little space between the three SB3 rows and the three libraries

# What the paper prints, as (row index 0-5, scenario) -> (mean, SD or None). Rows 0 is the heat map's IsaacLab PPO column; the rest are the
# numbers of the "Update recipe", "Collection shape" and "Library" paragraphs of Section 5.2.3 (SD None = the text prints the mean only).
# the wrench-level shared-recipe means (the matrix's IsaacLab PPO column before the rotor restructure; now RQ2's control column)
SHARED_WRENCH_MEANS = {"S1": 0.0, "S2": 0.0, "S3": 40.0, "S4": 80.0, "S5": 63.0, "S6": 33.6, "S7": 0.0, "S8": 95.6}
TEXT_MEANS = {(1, "S4"): 0.0, (3, "S4"): 100.0, (4, "S4"): 80.0, (5, "S4"): 100.0,                  # S4 completion 0.0 vs 100.0, 80.0, 100.0
              (3, "S5"): 22.6, (1, "S5"): 4.0, (4, "S8"): 2.6, (1, "S8"): 32.8,                       # S5 22.6 vs 4.0; S8 2.6 vs 32.8
              (2, "S1"): 100.0, (2, "S2"): 100.0, (1, "S1"): 40.0, (1, "S2"): 60.0,                   # the 256x16 shape 100.0 on S1, S2; 128x64 two or three of five
              (1, "S3"): 0.0, (1, "S6"): 0.0, (1, "S7"): 0.0, (3, "S7"): 0.0, (4, "S7"): 0.0, (5, "S7"): 0.0}   # S7: no library completes a course
# gaps of the update-recipe paragraph: shared minus script, 80 on S4, 59.0 on S5, 33.6 on S6, 62.8 on S8
TEXT_GAPS = {"S4": 80.0, "S5": 59.0, "S6": 33.6, "S8": 62.8}


class EmitError(Exception):
    pass


def h1(x):
    """Half-up to one decimal, as the paper prints."""
    return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def load():
    """[(label, {sc: [five final values in seed order]})] for the six rows."""
    R = B.load_recipes()
    T = P.table()
    out = []
    for label, (kind, key) in ROWS:
        cells = {}
        for sc in SCENS:
            if kind == "recipe":
                v = list(R[(key, sc)])
            else:
                d = T.get((key, sc, "final"), {})
                v = [d[s] for s in sorted(d, key=int)]
                if sorted(d, key=int) != [str(i) for i in range(1, SEEDS + 1)]:
                    raise EmitError(f"{label} {sc}: seeds {sorted(d)} are not 1-{SEEDS}")
            if len(v) != SEEDS:
                raise EmitError(f"{label} {sc}: {len(v)} seeds, not {SEEDS}")
            cells[sc] = v
        out.append((label, cells))
    return out, T


def stats(v):
    return statistics.mean(v), statistics.stdev(v)


def problems(rows, T):
    """Every cross-check; a list of messages, empty when the table agrees with its other readers and with the paper's numbers."""
    bad = []
    mean = {(i, sc): stats(rows[i][1][sc])[0] for i in range(len(rows)) for sc in SCENS}
    # row D against the shared-recipe control's own two arms, read straight from their CSVs by plot_v6_levers.arm_rows (independent of
    # the loader that filled the row), and the wrench-level means the paper printed for that column
    A = V.arm_rows()
    for sc in SCENS:
        fin = sorted(float(v) for v in A[(sc, "final")].values())
        if sorted(rows[0][1][sc]) != fin:
            bad.append(f"shared-recipe row {sc}: {sorted(rows[0][1][sc])} != the control arms {fin}")
        if abs(mean[(0, sc)] - SHARED_WRENCH_MEANS[sc]) > 0.05:
            bad.append(f"shared-recipe row {sc}: mean {mean[(0, sc)]:.3f} != {SHARED_WRENCH_MEANS[sc]}")
    # row A against the library study's SB3 row (the same five script-recipe runs)
    for sc in SCENS:
        sb3 = sorted(T[("sb3", sc, "final")].values())
        if sorted(rows[1][1][sc]) != sb3:
            bad.append(f"script row {sc}: {sorted(rows[1][1][sc])} != library study SB3 {sb3}")
    for (i, sc), want in TEXT_MEANS.items():
        if abs(mean[(i, sc)] - want) > 0.05:
            bad.append(f"text number: {rows[i][0]} {sc} {mean[(i, sc)]:.3f} != {want}")
    for sc, want in TEXT_GAPS.items():
        if abs(mean[(0, sc)] - mean[(1, sc)] - want) > 0.05:
            bad.append(f"text gap on {sc}: {mean[(0, sc)] - mean[(1, sc)]:.3f} != {want}")
    return bad


def cell(v, bold=False):
    m, sd = stats(v)
    t = f"{h1(m)}$\\pm${h1(sd)}"
    return f"\\textbf{{{t}}}" if bold else t


def column_max(rows):
    """{scenario: the highest printed mean}; the PI 2026-11-23: the highest mean of each scenario is set in bold (ties all bold),
    none where every printed mean is 0.0."""
    out = {}
    for sc in SCENS:
        ms = [float(h1(stats(cells[sc])[0])) for _, cells in rows]
        out[sc] = max(ms) if max(ms) > 0 else None
    return out


SCEN_LABEL = {"S1": "S1 Waypoint", "S2": "S2 Random waypoint", "S3": "S3 Figure-8", "S4": "S4 Gates", "S5": "S5 Obstacles",
              "S6": "S6 Obstacle gates", "S7": "S7 Maze", "S8": "S8 Pursuit"}


def render(rows):
    """the PI 2026-11-23: the table is transposed, one row per scenario and one column per setting (the six rows above, in order);
    the best setting of each scenario, the highest printed mean, is set in bold (ties all bold, none where every mean is 0.0)."""
    top = column_max(rows)
    out = []
    for sc in SCENS:
        cells = [cell(c[sc], top[sc] is not None and float(h1(stats(c[sc])[0])) == top[sc]) for _, c in rows]
        out.append(f"{SCEN_LABEL[sc]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


def build():
    rows, T = load()
    bad = problems(rows, T)
    if bad:
        raise EmitError("\n".join(bad))
    return render(rows)


def block_of(text):
    """The lines between the markers, without the marker lines and without a trailing newline."""
    lines = text.splitlines()
    b = [i for i, ln in enumerate(lines) if ln.startswith(BEGIN)]
    e = [i for i, ln in enumerate(lines) if ln.startswith(END)]
    if len(b) != 1 or len(e) != 1 or e[0] < b[0]:
        raise EmitError(f"need exactly one {BEGIN} ... {END} block, found {len(b)} begin and {len(e)} end markers")
    return "\n".join(lines[b[0] + 1:e[0]])


def differences(want, have):
    w, h = want.splitlines(), have.splitlines()
    out = []
    for i in range(max(len(w), len(h))):
        a, b = (w[i] if i < len(w) else "<missing>"), (h[i] if i < len(h) else "<missing>")
        if a != b:
            out.append(f"line {i + 1}:\n  emitted: {a}\n  in tex : {b}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", metavar="MAIN_TEX", help="diff the block between the markers against the emitted rows; exit 1 on drift")
    a = ap.parse_args(argv)
    try:
        want = build()
        if a.check is None:
            print(want)
            return 0
        with open(a.check, encoding="utf-8", newline="") as f:
            have = block_of(f.read())
    except (EmitError, OSError) as e:
        print("XX", e)
        return 1
    d = differences(want, have)
    for x in d:
        print("XX", x)
    print("--check:", "FAIL" if d else "OK")
    return 1 if d else 0


if __name__ == "__main__":
    sys.exit(main())
