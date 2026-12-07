#!/usr/bin/env python3
"""The cell-mean readers of the main matrix (review 2026-11-01, r46: the text quotes cell means that the seed-bar figure cannot be read to).

RETIRED as a main-text table (2026-11-24): Table 4 of the main article became a heat map (experiments/plot_v6_matrixmean.py, Figure 3) and
the `%% V6_MAIN_MATRIX` block is gone from main.tex, so --check and --paste refuse. What stays is the module the heat map imports (parse,
ahead, marks, per_seed_finals, relabel_ok, seed_problems, DAGGER, DDAGGER, ...) and the row printer for the one-line final-only table.

    .venv/bin/python analysis/emit_main_matrix.py            # print the rows (two lines per cell: final, best in gray)
    .venv/bin/python analysis/emit_main_matrix.py --final-only [--out FILE]   # r98: one line per cell, never pasted
    .venv/bin/python analysis/emit_main_matrix.py --check    # refused: retired, the main matrix is a figure (exit 1)
    .venv/bin/python analysis/emit_main_matrix.py --paste    # refused: retired, the main matrix is a figure (exit 1)

Source: the `%% V6_MATRIX` block of supplementary.tex (written and checked against the data by analysis/emit_v6_tables.py), read with the
parser helpers of experiments/plot_v6_heatmap.py. Since r95 (the PI 2026-11-23) one row per scenario (figlib_v6.SCEN_NAME) in a PPO block and a TD3 block, one column per
stack; each cell is the final five-seed mean $\\pm$ SD as the supplement prints it (one decimal), with the best-checkpoint mean in
gray below; a not-run cell prints "--".
A cell is bold when its stack is detected ahead of at least one other stack in that scenario and algorithm at the final checkpoint (r97,
the PI 2026-11-23: the stacks A of the pairs A>B of the supplement's V6_ORDERINGS block, read by plot_v6_heatmap.parse_orderings, the exact
permutation test over the 5+5 per-seed final scores at p < 0.05 and a difference of the means of at least 10 points; the final value is
bold and the gray best mean never is). The gray line is black!70. On the rows S1, S3, S4, and S7 the cell prints the number of seeds at or above
50 in place of the SD ("80.0 (4/5)"), from the per-seed finals of tables/figure_inputs/cells_per_seed.csv (rubric_v6.load_cells), refused
unless the five seeds average to the printed mean. A raised dagger marks an S5 or S6 final mean that is not at least 10 points above the
stack's blind floor (blind_floor.py, the rule of "attained"), and a raised double dagger marks ProjectAirSim's S3 TD3 cell, whose value
stays 0.0: its kills were relabeled as terminations and five seeds tracked at 5 M (tables/relabel5m.json, refused unless its rl5m seeds
are all at or above 50).

--final-only (r98, the PI 2026-11-23: "one table of the final checkpoint with +- SD"): each cell is the final five-seed mean $\\pm$ SD on ONE
line, one decimal, on every row (no k/5 in place of the SD, no gray best line, bold off, so no detected-ahead stacks are read); the
raised daggers are the same marks as above, and a cell without one carries an invisible dagger so that the numbers of a column stay
aligned. It is a proposal and is not in either article.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def repo_root():
    d = HERE
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import plot_v6_heatmap as H  # noqa: E402  (block, CELL_RE, MEAN_RE, pretty_label, STAR_ROWS, STACKS, SCENS, ALGOS)
import figlib_v6 as L  # noqa: E402  (SCEN_NAME)
sys.path.insert(0, HERE)
import blind_floor as BF  # noqa: E402  (the rule of "attained" on S5 and S6)
import rubric_v6 as RV  # noqa: E402  (load_cells: the per-seed finals of the matrix)

MAIN = os.path.join(ROOT, "opendiscovery_ai", "main.tex")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
DASH = "--"
NUM_RE = re.compile(r"-?\d+\.\d")


def num(s):
    """A one-decimal value as the supplement prints it ('100.0', '92.6'), else ValueError; r95 keeps the decimal in the table."""
    if NUM_RE.fullmatch(s) is None:
        raise ValueError(f"not a one-decimal value: {s!r}")
    return s[:-2] if s.endswith(".0") else s


def unbold(s):
    return re.sub(r"\\textbf\{(.*?)\}", r"\1", s).strip()


def parse(text):
    """{(sc, algo, stack): (final, best) strings or None}, {sc: metric} from the supplement's V6_MATRIX block."""
    body = H.block(text, "MATRIX")
    cells, metric, sc = {}, {}, None
    for line in body.splitlines():
        if not line.strip():
            continue
        line = re.sub(r"\\addlinespace\[[^\]]*\]", "", line).strip()
        line = re.sub(r"\\\\\s*$", "", line).strip()
        fields = [f.strip() for f in re.split(r"(?<!\\)&", line)]
        if len(fields) != 7:
            raise ValueError(f"matrix row with {len(fields)} fields: {line[:60]!r}")
        if fields[0]:
            label = H.pretty_label(fields[0])
            m = re.match(r"(S\d)\b.*\((.*?) ?%\)$", label)
            if m is None:
                raise ValueError(f"matrix row label {fields[0]!r}")
            sc = m.group(1)
            metric[sc] = m.group(2)
        algo = fields[1].lower()
        if sc is None or algo not in H.ALGOS:
            raise ValueError(f"matrix row algorithm {fields[1]!r}")
        for stack, raw in zip(H.STACKS, fields[2:]):
            if raw == H.PENDING_CELL:        # ROTOR (restructure 2026-11-28, decision b): a pending TD3 cell, no value (as a not-run cell)
                cells[(sc, algo, stack)] = None
                continue
            mm = H.CELL_RE.fullmatch(raw)
            if mm is None:
                raise ValueError(f"{sc} {algo} {stack}: unreadable cell {raw[:50]!r}")
            fin, best = unbold(mm.group("fin")), unbold(mm.group("best"))
            if fin.startswith(DASH):
                cells[(sc, algo, stack)] = None
                continue
            mean = H.MEAN_RE.match(fin)
            if mean is None:
                raise ValueError(f"{sc} {algo} {stack}: no final mean in {fin!r}")
            sd = re.search(r"\$\\pm\$(-?\d+(?:\.\d+)?)", fin)
            if sd is None:
                raise ValueError(f"{sc} {algo} {stack}: no final SD in {fin!r}")
            cells[(sc, algo, stack)] = (mean.group(1), best, sd.group(1))
    want = {(s, a, k) for s in H.SCENS for a in H.ALGOS for k in H.STACKS}
    if set(cells) != want:
        raise ValueError(f"matrix block covers {len(cells)} of {len(want)} cells")
    return cells, metric


def ahead(text):
    """{(sc, algo): set of stack ids} that the supplement's V6_ORDERINGS block puts ahead of at least one other stack (the A of a pair A>B
    at the final checkpoint; r97). A scenario with no pair, 'none', 'all at floor' or 'all high', has none."""
    return {k: {a for a, _ in o["pairs"]} for k, o in H.parse_orderings(text).items()}


STACK_NAME = dict(L.SIMS)          # gpb -> gym-pybullet, ... (the row names of Figure 2)


COUNT_SC = ("S1", "S3", "S4", "S7")      # r97: the cell prints the seeds at or above 50 in place of the SD (seeds mostly 0 or 100)
DAGGER, DDAGGER = "$^{\\dagger}$", "$^{\\ddagger}$"
GRAY = "black!70"                         # r97: darker than the black!55 of r95
N_SEEDS = 5
RELABEL = os.path.join(HERE, "tables", "relabel5m.json")


def cell(c, bold, k=None, mark=""):
    """r73 (the PI 2026-11-11): one cell of the transposed table, final above and best below (the supplement's matrix layout). r97: the
    final value is bold when the stack is detected ahead, the gray best mean never is; k = (seeds at or above 50, seeds) replaces the SD;
    mark = the raised dagger of the cell."""
    if c is None:
        return DASH
    fin, best, sd = c
    for x in (fin, best, sd):
        num(x)                                       # refuses anything but a one-decimal value
    fin = f"{fin}$\\pm${sd}" if k is None else f"{fin} ({k[0]}/{k[1]})"      # r95: final mean and SD, one decimal; r97: S1, S3, S4, S7 print the seed count
    if bold:
        fin = f"\\textbf{{{fin}}}"
    return f"\\makecell[r]{{{fin}{mark}\\\\\\textcolor{{{GRAY}}}{{{best}}}}}"      # same 8 pt size (journal minimum); best in gray


def per_seed_finals(path=None):
    """{(sc, algo, stack): [the five per-seed final headlines]} from the matrix's per-seed table (rubric_v6.load_cells, the paper's selection)."""
    C = RV.load_cells(path or RV.CELLS)
    return {(sc, al, k): [float(r["head"]) for _, r in sorted(C[(k, sc, al, "final")].items(), key=lambda kv: int(kv[0]))]
            for sc in H.SCENS for al in H.ALGOS for k in H.STACKS if (k, sc, al, "final") in C}


def seed_problems(cells, seeds):
    """Cells whose per-seed finals are missing or do not average to the printed final mean (half up, one decimal)."""
    bad = []
    for key, c in cells.items():
        if c is None:
            continue
        v = seeds.get(key)
        if v is None or len(v) != N_SEEDS:
            bad.append(f"{key}: no five per-seed finals")
        elif abs(sum(v) / len(v) - float(c[0])) > 0.05 + 1e-9:
            bad.append(f"{key}: the seeds average {sum(v) / len(v):.3f}, the supplement prints {c[0]}")
    return bad


def relabel_ok(path=RELABEL):
    """True when the relabel record holds five seeds tracking the figure-8 at 5 M (every rl5m seed at or above 50) beside a matrix mean of 0.0."""
    import json
    c = json.load(open(path, encoding="utf-8"))["checkpoints"]["rl5m"]
    return len(c["values"]) == N_SEEDS and min(c["values"]) >= BF.ATTAIN and float(c["matrix_mean"]) == 0.0


def marks(cells, seeds, relabel, lead=None):
    """{(sc, algo, stack): raised mark}: the dagger on an S5 or S6 final mean not at least 10 points above the blind floor, on cells that
    would otherwise read as a success (a seed at or above 50, or bold; r97 maintainer: a dagger on a 0.0 cell says nothing), the double
    dagger on ProjectAirSim S3 TD3 when the relabel record holds (relabel True)."""
    out = {}
    fl = BF.floors()
    lead = lead or {}
    for (sc, al, k), c in cells.items():
        if c is None:
            continue
        v = seeds[(sc, al, k)]
        shows = max(v) >= BF.ATTAIN or k in lead.get((sc, al), ())
        if sc in BF.BLIND_SC and shows and not BF.clears_floor(v, k, sc, fl):
            out[(sc, al, k)] = DAGGER
    if relabel and cells.get(("S3", "td3", "pas")) is not None:
        out[("S3", "td3", "pas")] = DDAGGER
    return out


PHANTOM = "$^{\\phantom{\\dagger}}$"      # --final-only: an unmarked cell keeps the width of a dagger so right-aligned numbers line up


def cell_final_only(c, mark=""):
    """r98: one line, final mean and SD as the supplement prints them (one decimal); a not-run cell prints '--'."""
    if c is None:
        return DASH
    fin, _best, sd = c
    for x in (fin, sd):
        num(x)
    return f"{fin}$\\pm${sd}{mark or PHANTOM}"


SCRIPT_LABEL = "\\quad script recipe\\textsuperscript{a}"   # M1: IsaacLab PPO's own script recipe, under the IsaacLab PPO row


def script_row(summary_path=None):
    """M1 (the PI 2026-11-14): {sc: (final, best) strings} of IsaacLab PPO under its script-default recipe, from summary.json's
    il_ppo_script_cells (written by emit_v6_tables), one decimal as the supplement prints, or None when the matrix holds that recipe."""
    import json
    p = summary_path or os.path.join(ROOT, "analysis", "inputs", "tables", "summary.json")
    S = json.load(open(p, encoding="utf-8")).get("il_ppo_script_cells")
    if S is None:
        return None
    f = lambda x: f"{x:.1f}"                         # noqa: E731
    return {sc: (f(S[f"il_{sc}_ppo"]["final"]["head"][0]), f(S[f"il_{sc}_ppo"]["best"]["head"][0])) for sc in H.SCENS}


def rows(cells, metric, lead=None, script=None, seeds=None, relabel=False, final_only=False):
    """Body rows. r95 (the PI 2026-11-23, option "rotate the table, drop Figure 2"): the supplement's orientation, one block per
    algorithm, a row per scenario S1-S8 (figlib_v6.SCEN_NAME), a column per stack, so a cell has room for the final mean and SD and
    the best mean below it. lead: {(sc, algo): stack ids} to print in bold (default: none; r97: the stacks ahead of another, see ahead()).
    seeds: {(sc, algo, stack): five finals}, needed for the seed counts of S1, S3, S4, S7 and the daggers (r97); a cell without them is
    refused. relabel: the double dagger of ProjectAirSim S3 TD3. script is no longer drawn (r89). final_only (r98): one line per cell, the
    SD on every row, no bold, no gray line; the daggers stay (they need seeds)."""
    lead = lead or {}
    bad = seed_problems(cells, seeds or {})
    if bad:
        raise ValueError("per-seed finals do not match the matrix: " + "; ".join(bad[:4]))
    mk = marks(cells, seeds, relabel, lead) if seeds else {}
    out = []
    for ai, algo in enumerate(H.ALGOS):
        out.append(f"\\multicolumn{{{len(H.STACKS) + 1}}}{{@{{}}l}}{{\\textbf{{{algo.upper()}}}}} \\\\")
        for sc in H.SCENS:
            vals = []
            for k in H.STACKS:
                c = cells[(sc, algo, k)]
                if final_only:
                    vals.append(cell_final_only(c, mk.get((sc, algo, k), "")))
                    continue
                kk = None
                if c is not None and sc in COUNT_SC:
                    v = seeds[(sc, algo, k)]
                    kk = (sum(x >= BF.ATTAIN for x in v), len(v))
                vals.append(cell(c, k in lead.get((sc, algo), ()), kk, mk.get((sc, algo, k), "")))
            out.append(f"{L.SCEN_NAME[sc]} & " + " & ".join(vals) + " \\\\")
        if ai < len(H.ALGOS) - 1:
            out[-1] += "\\addlinespace[3pt]"
    return out


RETIRED = ("retired: the main matrix is a figure (Figure 3, experiments/plot_v6_matrixmean.py); main.tex holds no V6_MAIN_MATRIX block. "
           "The cell means are the supplement's V6_MATRIX block, checked by analysis/emit_v6_tables.py --check")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="retired: refused")
    g.add_argument("--paste", action="store_true", help="retired: refused")
    ap.add_argument("--main", default=MAIN, help="accepted for the old command lines; main.tex is not read")
    ap.add_argument("--supp", default=SUPP)
    ap.add_argument("--final-only", action="store_true", help="r98 proposal: one line per cell (final mean +- SD), never pasted")
    ap.add_argument("--out", help="write the printed rows to this file (with --final-only)")
    a = ap.parse_args(argv)
    if a.check or a.paste:
        print(f"REFUSE: {RETIRED}")
        return 1
    try:
        supp = open(a.supp, encoding="utf-8").read()
        if not relabel_ok():
            raise ValueError("tables/relabel5m.json no longer holds five seeds at or above 50 at 5 M: the double dagger is unfounded")
        # r89 (the PI 2026-11-14): the script-recipe reference row left Table 4; it stays in the supplement and Fig. isaaclab_levers
        R = rows(*parse(supp), lead=ahead(supp), seeds=per_seed_finals(), relabel=True, final_only=a.final_only)
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 1
    print("\n".join(R))
    if a.out:
        open(a.out, "w", encoding="utf-8").write("\n".join(R) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
