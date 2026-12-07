#!/usr/bin/env python3
"""Fill the 'S1 Reach (evaluation)' column of Table S22 (label stab:recipe) of the supplement from the re-score CSV.

    python analysis/emit_s22_reach.py --s1-csv PATH [--check SUPP_TEX | --paste SUPP_TEX]

PATH has the columns unit,cell,seed,reach_success_rate,completion_rate,mean_ep_steps. A cell it does not know is refused. A
table row takes the per-seed Reach values (percent, integers separated by spaces, seed order) of its cell(s):

    none (reference) R1 + R1c | no entropy bonus RA1 | value-loss weight and gradient-norm limit 1.0 RA2 | orthogonal
    initialization RA3b | 2048 environments RA5 | 5 epochs of 4 minibatches RA6 | ELU activations RA3a | ELU and orthogonal
    initialization RA3 | reward normalization R2 | 2048 environments and reward normalization RAB | 24-step rollouts RA4 |
    64-step rollouts RA7 | the 2048-environment configuration C0 (stays pending when C0 is not in the CSV)

The 20 M row and its 5 M line keep '--'. A row whose cell is not in the CSV stays pending. A row whose seeds are not exactly
1.n, n being the number of fly / crash words of its 'S1 outcome' column, is an error (the figures of a half-scored row are never
written).
No argument: print the cells it would write. --check compares with what the file holds (exit 1 on a difference, listing
them). --paste writes the file.
"""
import argparse
import csv
import os
import re
import sys

COLUMNS = ["unit", "cell", "seed", "reach_success_rate", "completion_rate", "mean_ep_steps"]
PENDING = "\\pending{pending}"
# first cell of a Table S22 row (exact text) -> CSV cells; the 2048-environment configuration row is matched by prefix
ROWS = {
    "none (reference)": ["R1", "R1c"],
    "no entropy bonus": ["RA1"],
    "value-loss weight and gradient-norm limit 1.0": ["RA2"],
    "orthogonal initialization": ["RA3b"],
    "2{,}048 environments": ["RA5"],
    "5 epochs of 4 minibatches": ["RA6"],
    "ELU activations": ["RA3a"],
    "ELU and orthogonal initialization": ["RA3"],
    "reward normalization": ["R2"],
    "2{,}048 environments and reward normalization": ["RAB"],
    "24-step rollouts": ["RA4"],
    "64-step rollouts": ["RA7"],
}
CONFIG_PREFIX = "2{,}048 environments, 24-step rollouts, ELU"
CONFIG_CELLS = ["C0"]
KEEP_DASH = ("none, trained for 20\\,M transitions", "\\quad the same runs at their 5\\,M checkpoint")
KNOWN_CELLS = {c for v in ROWS.values() for c in v} | set(CONFIG_CELLS)


class EmitError(Exception):
    pass


def load_csv(path):
    """{cell: {seed: reach %}}."""
    if not os.path.isfile(path):
        raise EmitError(f"S1 CSV {path} does not exist")
    out = {}
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        miss = [c for c in COLUMNS if c not in (rd.fieldnames or [])]
        if miss:
            raise EmitError(f"S1 CSV lacks columns {miss}")
        for r in rd:
            cell = r["cell"].strip()
            if cell not in KNOWN_CELLS:
                raise EmitError(f"unknown cell {cell!r}")
            try:
                seed = int(r["seed"])
                v = float(r["reach_success_rate"])
            except ValueError:
                raise EmitError(f"cell {cell}: bad seed or reach value ({r['seed']!r}, {r['reach_success_rate']!r})")
            if not 0.0 <= v <= 100.0:
                raise EmitError(f"cell {cell} s{seed}: reach {v} outside 0-100")
            if seed in out.setdefault(cell, {}):
                raise EmitError(f"cell {cell} seed {seed} appears twice")
            out[cell][seed] = v
    return out


def fmt(v):
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def row_cells(first):
    """CSV cells of a table row by its first cell: a list, [] for a row that keeps '--', None for a row that is not ours."""
    if first in ROWS:
        return ROWS[first]
    if first.startswith(CONFIG_PREFIX):
        return CONFIG_CELLS
    if first in KEEP_DASH:
        return []
    return None


def table_span(lines):
    """(first, last+1) line indices of the stab:recipe tabular's rows."""
    lab = next((i for i, ln in enumerate(lines) if "\\label{stab:recipe}" in ln), None)
    if lab is None:
        raise EmitError("no \\label{stab:recipe}")
    top = next(i for i in range(lab, len(lines)) if "\\midrule" in lines[i])
    end = next(i for i in range(top, len(lines)) if "\\end{tabular}" in lines[i])
    return top + 1, end


def split_row(line):
    m = re.match(r"^(.*?)(\s*\\\\)\s*$", line.rstrip("\n"))
    if not m or "&" not in m[1]:
        return None
    cells = m[1].split(" & ")
    return cells, m[2]


def expected(csvdata, cells, first, outcome):
    """The cell text a row should hold, or None when no data (stays pending). EmitError on a half-scored row."""
    have = {}
    for c in cells:
        for s, v in csvdata.get(c, {}).items():
            if s in have:
                raise EmitError(f"{first!r}: seed {s} is in two cells of {cells}")
            have[s] = v
    if not have:
        return None
    n = len(re.findall(r"\b(?:fly|crash)\b", outcome.split("(")[0]))      # the outcome column is written in words
    if sorted(have) != list(range(1, n + 1)):
        raise EmitError(f"{first!r}: CSV seeds {sorted(have)} != 1..{n} (the S1 outcome column has {n} seeds)")
    return " ".join(fmt(have[s]) for s in sorted(have))


def plan(lines, csvdata):
    """[(line index, row label, current cell, wanted cell or None)] for every row of the table; raises EmitError."""
    a, b = table_span(lines)
    out, errors = [], []
    for i in range(a, b):
        sp = split_row(lines[i])
        if not sp:
            continue
        cells, _ = sp
        first = cells[0].strip()
        rc = row_cells(first)
        if rc is None:
            continue
        if len(cells) != 4:
            errors.append(f"line {i + 1}: {len(cells)} columns, expected 4")
            continue
        cur = cells[2].strip()
        if not rc:
            want = "--"
        else:
            try:
                want = expected(csvdata, rc, first, cells[1])
            except EmitError as e:
                errors.append(str(e))
                continue
        out.append((i, first, cur, want))
    if errors:
        raise EmitError("; ".join(errors))
    mapped = {r[1] for r in out}
    missing = [k for k in list(ROWS) + list(KEEP_DASH) if k not in mapped]
    if missing or not any(r[1].startswith(CONFIG_PREFIX) for r in out):
        raise EmitError(f"table rows not found: {missing or ['2048-environment configuration']}")
    return out


def differences(pl):
    d = []
    for _, first, cur, want in pl:
        if want is None:
            if cur != PENDING:
                d.append(f"{first!r}: file holds {cur!r} but the CSV has no values (expected {PENDING})")
        elif cur != want:
            d.append(f"{first!r}: file holds {cur!r}, CSV gives {want!r}")
    return d


def apply(lines, pl):
    new = list(lines)
    for i, first, cur, want in pl:
        if want is None or cur == want:
            continue
        cells, tail = split_row(lines[i])
        cells[2] = want
        nl = "\n" if lines[i].endswith("\n") else ""
        new[i] = " & ".join(cells) + tail + nl
    return new


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--s1-csv", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", metavar="SUPP_TEX")
    g.add_argument("--paste", metavar="SUPP_TEX")
    a = ap.parse_args(argv)
    path = a.check or a.paste
    try:
        data = load_csv(a.s1_csv)
        if path is None:
            for c in sorted(data):
                print(c, " ".join(fmt(data[c][s]) for s in sorted(data[c])))
            return 0
        with open(path, encoding="utf-8", newline="") as f:
            lines = f.read().splitlines(keepends=True)
        pl = plan(lines, data)
    except (EmitError, OSError) as e:
        print("XX", e)
        return 1
    if a.check:
        d = differences(pl)
        for x in d:
            print("XX", x)
        print("--check:", "FAIL" if d else "OK", f"({sum(1 for r in pl if r[3] not in (None, '--'))} rows with values, "
              f"{sum(1 for r in pl if r[3] is None)} pending)")
        return 1 if d else 0
    new = apply(lines, pl)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("".join(new))
    changed = [r[1] for r in pl if r[3] is not None and r[2] != r[3]]
    print(f"--paste: {len(changed)} cells written to {path}; "
          f"{sum(1 for r in pl if r[3] is None)} rows stay pending")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
