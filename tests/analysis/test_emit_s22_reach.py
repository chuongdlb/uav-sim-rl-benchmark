"""emit_s22_reach.py: fills the 'S1 Reach (evaluation)' column of Table S22. --paste only ever runs on a copy under tmp_path."""
import hashlib
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_s22_reach as E  # noqa: E402

REPO = HERE
while not os.path.exists(os.path.join(REPO, ".git")):
    REPO = os.path.dirname(REPO)
REAL_SUPP = os.path.join(REPO, "analysis", "inputs", "supp_moved_r14.tex")   # r14: Table stab:recipe moved out of the supplement

# seeds per row: the number of F/C letters in the S1 outcome column of Table S22
ROW_CELLS = {"none (reference)": (["R1", "R1c"], 3), "no entropy bonus": (["RA1"], 3),
             "value-loss weight and gradient-norm limit 1.0": (["RA2"], 3), "orthogonal initialization": (["RA3b"], 3),
             "2{,}048 environments": (["RA5"], 3), "5 epochs of 4 minibatches": (["RA6"], 3), "ELU activations": (["RA3a"], 3),
             "ELU and orthogonal initialization": (["RA3"], 3), "reward normalization": (["R2"], 5),
             "2{,}048 environments and reward normalization": (["RAB"], 3), "24-step rollouts": (["RA4"], 5),
             "64-step rollouts": (["RA7"], 5)}


def full_rows():
    """cell,seed,reach rows for every cell of the table; C0 on its two seeds; reference split between R1 and R1c."""
    rows = []
    k = 0
    for label, (cells, n) in ROW_CELLS.items():
        for s in range(1, n + 1):
            cell = cells[0] if len(cells) == 1 else (cells[0] if s <= 2 else cells[1])
            rows.append((cell, s, float((k * 13 + s * 7) % 101)))
        k += 1
    rows += [("C0", 1, 0.0), ("C0", 2, 3.0)]
    return rows


def write_csv(path, rows):
    path.write_text("unit,cell,seed,reach_success_rate,completion_rate,mean_ep_steps\n"
                    + "".join(f"u,{c},{s},{r},0.0,99.5\n" for c, s, r in rows))
    return str(path)


@pytest.fixture
def work(tmp_path):
    supp = tmp_path / "supp.tex"
    shutil.copy(REAL_SUPP, supp)
    return tmp_path, str(supp)


def table_lines(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    a, b = E.table_span([ln + "\n" for ln in lines])
    return lines, a, b


def reach_cells(path):
    lines, a, b = table_lines(path)
    out = {}
    for ln in lines[a:b]:
        sp = E.split_row(ln)
        if sp:
            out[sp[0][0].strip()] = sp[0][2].strip()
    return out


def test_real_supp_has_all_the_rows_and_thirteen_pending_cells():
    cells = reach_cells(REAL_SUPP)
    assert [k for k, v in cells.items() if v == E.PENDING] and len([v for v in cells.values() if v == E.PENDING]) == 13
    for first in list(E.ROWS) + list(E.KEEP_DASH):
        assert first in cells
    assert [k for k in cells if k.startswith(E.CONFIG_PREFIX)]


def test_the_cell_map_equals_the_figure_scripts_map():
    sys.path.insert(0, os.path.join(REPO, "experiments"))
    import plot_v6_recipe as P
    s1 = {}
    for label, cells in list(E.ROWS.items()) + [("config", E.CONFIG_CELLS)]:
        for c in cells:
            s1[c] = label
    assert set(s1) == set(P.S1_CELLS)
    assert {c for c, v in P.S1_CELLS.items() if v == "reference"} == set(E.ROWS["none (reference)"])
    assert len(E.ROWS) + 1 == len(set(P.S1_CELLS.values()))


def test_paste_then_check_ok_and_only_the_reach_column_changes(work):
    tmp, supp = work
    before = open(supp, encoding="utf-8").read()
    csvp = write_csv(tmp / "s1.csv", full_rows())
    assert E.main(["--s1-csv", csvp, "--paste", supp]) == 0
    assert E.main(["--s1-csv", csvp, "--check", supp]) == 0
    after = open(supp, encoding="utf-8").read()
    assert E.PENDING not in reach_cells(supp).values()
    old, new = before.splitlines(), after.splitlines()
    assert len(old) == len(new)
    changed = [i for i in range(len(old)) if old[i] != new[i]]
    assert len(changed) == 13
    for i in changed:
        co, cn = old[i].split(" & "), new[i].split(" & ")
        assert len(co) == len(cn) == 4 and co[2] == E.PENDING and co[0] == cn[0] and co[1] == cn[1] and co[3] == cn[3]
        assert re.fullmatch(r"\d+(\.\d)?( \d+(\.\d)?)*", cn[2])


def test_values_are_in_seed_order_integers_and_the_reference_joins_r1_and_r1c(work):
    tmp, supp = work
    rows = [r for r in full_rows() if r[0] not in ("R1", "R1c")] + [("R1c", 3, 80.0), ("R1", 2, 90.0), ("R1", 1, 100.0)]
    csvp = write_csv(tmp / "s1.csv", rows)
    assert E.main(["--s1-csv", csvp, "--paste", supp]) == 0
    c = reach_cells(supp)
    assert c["none (reference)"] == "100 90 80"
    assert c["2{,}048 environments, 24-step rollouts, ELU, reward normalization, 5 epochs of 4 minibatches, no entropy bonus, "
             "value-loss weight and gradient-norm limit 1.0"] == "0 3"
    for first, (cells, n) in ROW_CELLS.items():
        assert len(c[first].split()) == n


def test_the_20m_row_and_its_5m_line_keep_dashes(work):
    tmp, supp = work
    csvp = write_csv(tmp / "s1.csv", full_rows())
    E.main(["--s1-csv", csvp, "--paste", supp])
    c = reach_cells(supp)
    for first in E.KEEP_DASH:
        assert c[first] == "--"


def test_config_row_stays_pending_without_c0(work, capsys):
    tmp, supp = work
    csvp = write_csv(tmp / "s1.csv", [r for r in full_rows() if r[0] != "C0"])
    assert E.main(["--s1-csv", csvp, "--paste", supp]) == 0
    c = reach_cells(supp)
    cfg = [v for k, v in c.items() if k.startswith(E.CONFIG_PREFIX)]
    assert cfg == [E.PENDING]
    assert E.main(["--s1-csv", csvp, "--check", supp]) == 0
    assert "12 rows with values, 1 pending" in capsys.readouterr().out


def test_a_cell_absent_from_the_csv_stays_pending(work):
    tmp, supp = work
    csvp = write_csv(tmp / "s1.csv", [r for r in full_rows() if r[0] != "RA7"])
    E.main(["--s1-csv", csvp, "--paste", supp])
    assert reach_cells(supp)["64-step rollouts"] == E.PENDING


def test_unknown_cell_refused_and_file_untouched(work, capsys):
    tmp, supp = work
    sha = hashlib.sha256(open(supp, "rb").read()).hexdigest()
    csvp = write_csv(tmp / "s1.csv", full_rows() + [("RA9", 1, 50.0)])
    assert E.main(["--s1-csv", csvp, "--paste", supp]) == 1
    assert "unknown cell 'RA9'" in capsys.readouterr().out
    assert hashlib.sha256(open(supp, "rb").read()).hexdigest() == sha


def test_wrong_seed_count_is_an_error_and_nothing_is_written(work, capsys):
    tmp, supp = work
    sha = hashlib.sha256(open(supp, "rb").read()).hexdigest()
    csvp = write_csv(tmp / "s1.csv", [r for r in full_rows() if not (r[0] == "RA4" and r[1] == 5)])
    assert E.main(["--s1-csv", csvp, "--paste", supp]) == 1
    assert "'24-step rollouts': CSV seeds [1, 2, 3, 4] != 1..5" in capsys.readouterr().out
    assert hashlib.sha256(open(supp, "rb").read()).hexdigest() == sha


def test_duplicate_seed_and_bad_values_refused(work, capsys):
    tmp, supp = work
    assert E.main(["--s1-csv", write_csv(tmp / "a.csv", full_rows() + [("RA1", 1, 5.0)]), "--paste", supp]) == 1
    assert "appears twice" in capsys.readouterr().out
    assert E.main(["--s1-csv", write_csv(tmp / "b.csv", [("RA1", 1, 120.0)]), "--paste", supp]) == 1
    assert "outside 0-100" in capsys.readouterr().out


def test_missing_csv_or_columns_refused(work, capsys):
    tmp, supp = work
    assert E.main(["--s1-csv", str(tmp / "nope.csv"), "--check", supp]) == 1
    (tmp / "c.csv").write_text("cell,seed\nRA1,1\n")
    assert E.main(["--s1-csv", str(tmp / "c.csv"), "--check", supp]) == 1
    assert "lacks columns" in capsys.readouterr().out


def test_check_fails_on_an_unfilled_file_and_lists_the_differences(work, capsys):
    tmp, supp = work
    csvp = write_csv(tmp / "s1.csv", full_rows())
    assert E.main(["--s1-csv", csvp, "--check", supp]) == 1
    out = capsys.readouterr().out
    assert out.count("XX") == 13 and "--check: FAIL" in out


def test_check_fails_on_a_tampered_cell(work, capsys):
    tmp, supp = work
    csvp = write_csv(tmp / "s1.csv", full_rows())
    E.main(["--s1-csv", csvp, "--paste", supp])
    txt = open(supp, encoding="utf-8").read()
    line = next(ln for ln in txt.splitlines() if ln.startswith("ELU activations &"))
    cells = line.split(" & ")
    cells[2] = "1 2 3"
    open(supp, "w", encoding="utf-8").write(txt.replace(line, " & ".join(cells)))
    capsys.readouterr()
    assert E.main(["--s1-csv", csvp, "--check", supp]) == 1
    out = capsys.readouterr().out
    assert "'ELU activations': file holds '1 2 3'" in out and out.count("XX") == 1


def test_check_fails_when_a_pending_row_has_numbers_in_the_file_but_not_in_the_csv(work, capsys):
    tmp, supp = work
    E.main(["--s1-csv", write_csv(tmp / "s1.csv", full_rows()), "--paste", supp])
    capsys.readouterr()
    assert E.main(["--s1-csv", write_csv(tmp / "s2.csv", [r for r in full_rows() if r[0] != "RA7"]), "--check", supp]) == 1
    assert "the CSV has no values" in capsys.readouterr().out


def test_paste_is_idempotent_and_overwrites_stale_numbers(work):
    tmp, supp = work
    csvp = write_csv(tmp / "s1.csv", full_rows())
    E.main(["--s1-csv", csvp, "--paste", supp])
    once = open(supp, "rb").read()
    E.main(["--s1-csv", csvp, "--paste", supp])
    assert open(supp, "rb").read() == once
    rows = [(c, s, 50.0 if (c, s) == ("RA1", 1) else r) for c, s, r in full_rows()]
    E.main(["--s1-csv", write_csv(tmp / "s2.csv", rows), "--paste", supp])
    assert reach_cells(supp)["no entropy bonus"].split()[0] == "50"


def test_non_integer_reach_is_printed_with_one_decimal():
    assert E.fmt(100.0) == "100" and E.fmt(33.6) == "33.6"


def test_no_mode_prints_the_cells_and_does_not_need_a_file(tmp_path, capsys):
    p = write_csv(tmp_path / "s1.csv", [("RA1", 2, 0.0), ("RA1", 1, 100.0)])
    assert E.main(["--s1-csv", p]) == 0
    assert "RA1 100 0" in capsys.readouterr().out


def test_missing_table_in_the_target_refused(tmp_path, capsys):
    (tmp_path / "x.tex").write_text("no table here\n")
    assert E.main(["--s1-csv", write_csv(tmp_path / "s1.csv", full_rows()), "--check", str(tmp_path / "x.tex")]) == 1
    assert "stab:recipe" in capsys.readouterr().out


def test_cli_runs_as_a_script_on_a_copy(work):
    tmp, supp = work
    csvp = write_csv(tmp / "s1.csv", full_rows())
    r = subprocess.run([sys.executable, os.path.join(HERE, "emit_s22_reach.py"), "--s1-csv", csvp, "--paste", supp],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "13 cells written" in r.stdout
    r = subprocess.run([sys.executable, os.path.join(HERE, "emit_s22_reach.py"), "--s1-csv", csvp, "--check", supp],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "--check: OK" in r.stdout


def test_paste_and_check_are_mutually_exclusive(work):
    tmp, supp = work
    with pytest.raises(SystemExit):
        E.main(["--s1-csv", write_csv(tmp / "s1.csv", full_rows()), "--check", supp, "--paste", supp])
