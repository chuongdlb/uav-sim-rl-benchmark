"""emit_il_recipe_lib_table.py: the six rows of the IsaacLab recipe/library table (r100). Real loaders (the sources are the test); the
drift tests patch the rows in memory and run --check only on files under tmp_path. Nothing here writes main.tex."""
import os
import statistics
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_il_recipe_lib_table as E  # noqa: E402

SCRIPT = os.path.join(HERE, "emit_il_recipe_lib_table.py")
SAVED = os.path.join(HERE, "r97_blocks", "il_recipe_lib.tex")
PY = sys.executable


@pytest.fixture(scope="module")
def world():
    rows, T = E.load()
    return rows, T


def test_six_rows_in_the_order_pi_asked_and_eight_cells_each(world):
    rows, _ = world
    assert [r[0] for r in rows] == ["SB3, shared recipe, body wrench", "SB3, script recipe", "SB3, script recipe, 256$\\times$16",
                                    "RSL-RL, own defaults", "skrl, own defaults", "rl-games, own defaults"]
    for _lab, cells in rows:
        assert list(cells) == [f"S{i}" for i in range(1, 9)] and all(len(v) == 5 for v in cells.values())


def test_the_paper_numbers_hold_and_the_checks_find_no_problem(world):
    rows, T = world
    assert E.problems(rows, T) == []
    m = {(i, sc): statistics.mean(rows[i][1][sc]) for i in range(6) for sc in E.SCENS}
    # the wrench-level shared-recipe control (the heat map's IsaacLab PPO column before the rotor restructure)
    assert [round(m[(0, sc)], 1) for sc in E.SCENS] == [0.0, 0.0, 40.0, 80.0, 63.0, 33.6, 0.0, 95.6]
    assert (m[(1, "S4")], m[(3, "S4")], m[(4, "S4")], m[(5, "S4")]) == (0.0, 100.0, 80.0, 100.0)
    assert (round(m[(3, "S5")], 1), round(m[(1, "S5")], 1)) == (22.6, 4.0)
    assert (round(m[(4, "S8")], 1), round(m[(1, "S8")], 1)) == (2.6, 32.8)


def test_cells_are_mean_pm_sample_sd_one_decimal_half_up():
    assert E.cell([0, 0, 100, 100, 0]) == "40.0$\\pm$54.8"                   # sample SD (n - 1): 54.77
    assert E.cell([100.0] * 5) == "100.0$\\pm$0.0"
    assert E.h1(0.25) == "0.3" and E.h1(0.05) == "0.1" and E.h1(2.65) == "2.7"     # half up, not banker's rounding
    assert E.cell([1, 2, 3, 4, 5]) == "3.0$\\pm$1.6"                          # sd = 1.5811


def test_rendered_rows_are_eight_scenarios_with_six_settings(world):
    rows, _ = world
    lines = E.render(rows).splitlines()
    assert len(lines) == 8 and [ln.split(" & ")[0] for ln in lines] == [E.SCEN_LABEL[sc] for sc in E.SCENS]
    for ln in lines:
        assert ln.endswith(" \\\\") and ln.count(" & ") == 6
    assert lines[0].split(" & ")[3] == "\\textbf{100.0$\\pm$0.0}"          # S1: the 256x16 setting is best

def test_a_drifted_matrix_value_is_refused(world):
    rows, T = world
    bad = [(rows[0][0], {**rows[0][1], "S3": [0.0] * 5})] + rows[1:]
    p = E.problems(bad, T)
    assert any("S3" in x and "!= 40.0" in x for x in p) and any("the control arms" in x for x in p)


def test_a_drifted_text_number_is_refused(world):
    rows, T = world
    skrl = dict(rows[4][1])
    skrl["S8"] = [5.0, 5.0, 5.0, 5.0, 5.0]
    bad = rows[:4] + [(rows[4][0], skrl)] + rows[5:]
    assert any("skrl, own defaults S8" in x and "2.6" in x for x in E.problems(bad, T))


def test_the_script_row_must_equal_the_library_study_sb3_row(world):
    rows, T = world
    script = dict(rows[1][1])
    script["S5"] = [4.0, 0.0, 0.0, 0.0, 0.0]
    bad = rows[:1] + [(rows[1][0], script)] + rows[2:]
    assert any("library study SB3" in x for x in E.problems(bad, T))


def test_the_saved_block_is_what_the_emitter_prints(world):
    assert open(SAVED, encoding="utf-8").read().rstrip("\n") == E.build()


def tex(tmp_path, body, begin=E.BEGIN, end=E.END):
    p = tmp_path / "main.tex"
    p.write_text(f"\\begin{{tabular}}{{l}}\n{begin} (generated)\n{body}\n{end}\n\\end{{tabular}}\n", encoding="utf-8")
    return str(p)


def run_check(path):
    return subprocess.run([PY, SCRIPT, "--check", path], capture_output=True, text=True)


def test_check_passes_on_the_emitted_block_and_fails_on_a_changed_cell(tmp_path):
    good = E.build()
    assert run_check(tex(tmp_path, good)).returncode == 0
    r = run_check(tex(tmp_path, good.replace("95.6$\\pm$1.7", "95.7$\\pm$1.7")))
    assert r.returncode == 1 and "95.7" in r.stdout and "--check: FAIL" in r.stdout


def test_check_fails_on_a_missing_or_double_marker(tmp_path):
    assert run_check(tex(tmp_path, E.build(), begin="%% V6_OTHER_BEGIN")).returncode == 1
    p = tmp_path / "two.tex"
    p.write_text(f"{E.BEGIN}\n{E.END}\n{E.BEGIN}\n{E.END}\n", encoding="utf-8")
    assert run_check(str(p)).returncode == 1


def test_print_mode_prints_the_rows():
    r = subprocess.run([PY, SCRIPT], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.rstrip("\n") == E.build()


def test_bold_marks_the_highest_mean_of_each_scenario_and_ties():
    rows = [("a", {sc: [10.0] * 5 for sc in E.SCENS}), ("b", {sc: [10.0] * 5 for sc in E.SCENS}), ("c", {sc: [0.0] * 5 for sc in E.SCENS})]
    rows[0][1]["S1"] = [50.0] * 5
    lines = E.render(rows).splitlines()
    s1, s2 = lines[0].split(" & "), lines[1].split(" & ")
    assert s1[1].startswith("\\textbf") and not s1[2].startswith("\\textbf")      # S1: setting a alone is best
    assert s2[1].startswith("\\textbf") and s2[2].startswith("\\textbf")          # S2: a tie is bold on both
    assert not any(c.startswith("\\textbf") for c in (s1[3], s2[3]))

def test_an_all_zero_column_has_no_bold():
    rows = [("a", {sc: [0.0] * 5 for sc in E.SCENS}), ("b", {sc: [0.0] * 5 for sc in E.SCENS})]
    assert "\\textbf" not in E.render(rows)
