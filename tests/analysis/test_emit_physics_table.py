"""emit_physics_table: the main-text drag table is built from the two drag arms, --check catches a drifted cell, and a detected row
is refused (the caption says none is). Fake arms in tmp_path; one test reads the real block read-only."""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_physics_table as E  # noqa: E402

PS = E.PS
GP = {"S1": ([100] * 5, [100, 100, 0, 100, 100]), "S3": ([0, 100, 0, 0, 0], [0, 100, 100, 0, 0]),
      "S4": ([100, 0, 100, 100, 100], [100, 0, 0, 0, 0]), "S8": ([38, 44, 38, 38, 36], [33, 41, 38, 36, 43])}
CF = {"S1": ([100, 0, 100, 100, 100], [100] * 5), "S3": ([100] * 5, [100] * 5),
      "S4": ([90, 100, 20, 100, 100], [100] * 5), "S8": ([77, 81, 76, 72, 70], [66, 70, 76, 86, 70])}


TASK_METRIC = "task_completion_rate"        # r73g: the S8 leg is read from the task arms, whose metric is the task completion


def write_arm(d, data, variant, scens=None):
    """The V3-arm layout (S1/S3/S4 under their own headline) or, with scens=("S8",), the task-arm layout."""
    os.makedirs(d, exist_ok=True)
    data = {sc: v for sc, v in data.items() if scens is None and sc != "S8" or scens is not None and sc in scens}
    with open(os.path.join(d, "per_seed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "physics_variant", "metric", "ckpt_rule", "seed", "value"])
        w.writeheader()
        for sc, (base, var) in data.items():
            for arm, vals in (("base", base), (variant, var)):
                for i, v in enumerate(vals, 1):
                    w.writerow(dict(scenario=sc, physics_variant=arm, metric=TASK_METRIC if sc == "S8" else PS.HEADLINE[sc], ckpt_rule=PS.RULE_KIND["final"],
                                    seed=str(i), value=str(float(v))))
    return d


def write_cells(path, rows, rule="final"):
    """A per_seed.csv in the resultsV4 layout: one row per (cell, seed), the columns the loader reads."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "scenario", "seed", "value", "metric", "ckpt_rule"])
        w.writeheader()
        for cell, sc, vals in rows:
            for i, v in enumerate(vals, 1):
                w.writerow(dict(cell=cell, scenario=sc, seed=str(i), value=str(float(v)), metric=PS.HEADLINE[sc], ckpt_rule=PS.RULE_KIND[rule]))


def write_host_A(tmp_path, data):
    """(host_A arm dir, matrix dir): the host_A arm holds only gpb_S*_ppo_gpb_drag_host_A rows (data[sc][1]); the matrix per_seed.csv holds
    gpb_S*_ppo (data[sc][0]) among other cells, one with a sixth seed, as resultsV4/per_seed.csv does."""
    host_A, mat = str(tmp_path / "host_A"), str(tmp_path / "matrix")
    for rule, rel in (("final", "per_seed.csv"), ("v5rule", os.path.join("v5rule", "per_seed.csv"))):
        write_cells(os.path.join(host_A, rel), [(f"gpb_{sc}_ppo_gpb_drag_host_A", sc, data[sc][1]) for sc in ("S1", "S3", "S4")], rule)
        write_cells(os.path.join(mat, rel), [(f"gpb_{sc}_ppo", sc, data[sc][0]) for sc in ("S1", "S3", "S4")]
                    + [("fm_S1_ppo", "S1", [7, 7, 7, 7, 7]), ("gpb_S2_ppo", "S1", [5, 5, 5, 5, 5])], rule)
    return host_A, mat


def build(tmp_path, g=GP, c=CF):
    host_A, mat = write_host_A(tmp_path, g)
    return E.arms(host_A, write_arm(str(tmp_path / "c"), c, "cf_drag_off"),
                  write_arm(str(tmp_path / "gt"), g, "gpb_drag", ("S8",)), write_arm(str(tmp_path / "ct"), c, "cf_drag_off", ("S8",)), mat)


@pytest.fixture
def arms(tmp_path):
    return build(tmp_path)


def test_rows_put_without_drag_first_on_both_stacks(arms):
    rows = E.rows(arms)
    assert rows[0] == "S1 Reach, control & 100 & 80 & 1.00 & 100 & 80 & 1.00 \\\\"
    assert rows[2] == "S4 completion & 80 & 20 & 0.21 & 100 & 82 & 0.44 \\\\"
    assert rows[3] == "S8 Catch & 38.8 & 38.2 & 0.88 & 73.6 & 75.2 & 0.69 \\\\"


def test_gym_pybullet_without_drag_is_the_matrix_rows_and_with_drag_the_host_A_cells(tmp_path):
    """The host_A arm carries no base rows: the 'without' mean is the matrix cell gpb_S*_ppo, the 'with' mean the host_A cell."""
    host_A, mat = write_host_A(tmp_path, GP)
    v = PS.load_host_A(host_A, mat, "final")
    assert v["S4"]["base"] == [float(x) for x in GP["S4"][0]] and v["S4"]["gpb_drag"] == [float(x) for x in GP["S4"][1]]
    assert sorted(v) == ["S1", "S3", "S4"]
    best = PS.load_host_A(host_A, mat, "v5rule")                     # the best checkpoint reads the v5rule files of both
    assert best["S3"]["base"] == [float(x) for x in GP["S3"][0]]


def test_the_host_A_loader_refuses_a_missing_cell_a_wrong_checkpoint_kind_a_duplicate_and_a_short_seed_set(tmp_path):
    host_A, mat = write_host_A(tmp_path, GP)
    p = os.path.join(host_A, "per_seed.csv")
    good = open(p, newline="").read()
    rows = good.splitlines(keepends=True)
    open(p, "w", newline="").write("".join(r for r in rows if "gpb_S3_ppo_gpb_drag_host_A" not in r))
    with pytest.raises(PS.Refuse, match="missing"):
        PS.load_host_A(host_A, mat)
    open(p, "w", newline="").write(good.replace("final_model", "v5rule_best_eval", 1))
    with pytest.raises(PS.Refuse, match="ckpt_rule"):
        PS.load_host_A(host_A, mat)
    open(p, "w", newline="").write(good + rows[1])
    with pytest.raises(PS.Refuse, match="duplicate"):
        PS.load_host_A(host_A, mat)
    open(p, "w", newline="").write("".join(r for r in rows if not r.startswith("gpb_S4_ppo_gpb_drag_host_A,S4,5,")))
    with pytest.raises(PS.Refuse, match="seeds"):
        PS.load_host_A(host_A, mat)
    open(p, "w", newline="").write(good)
    q = os.path.join(mat, "per_seed.csv")
    text = open(q, newline="").read()
    open(q, "w", newline="").write(text.replace("completion_rate", "reach_success_rate"))
    with pytest.raises(PS.Refuse, match="metric"):
        PS.load_host_A(host_A, mat)


def test_check_passes_on_the_block_and_fails_on_a_drifted_cell(arms):
    block = "\n".join(E.rows(arms)) + "\n"
    text = "x\n%% V6_PHYSICS_BEGIN (generated)\n" + block + "%% V6_PHYSICS_END\ny"
    assert E.check(text, arms) == []
    assert E.check(text.replace("& 73.6 &", "& 73.5 &"), arms)
    assert E.check("no block here", arms) == []          # r17g: retired from main.tex; without a block only the detection guard runs


def test_without_the_block_a_detected_row_still_fails(tmp_path):
    g = dict(GP)
    g["S4"] = ([100] * 5, [0, 0, 0, 0, 100])
    assert any("detected" in b for b in E.check("no block here", build(tmp_path, g)))


def test_a_detected_row_is_refused(tmp_path):
    g = dict(GP)
    g["S4"] = ([100] * 5, [0, 0, 0, 0, 100])               # 5 against 1 seed: p 0.048, 80 points
    A = build(tmp_path, g)
    text = "%% V6_PHYSICS_BEGIN\n" + "\n".join(E.rows(A)) + "\n%% V6_PHYSICS_END"
    assert any("detected" in b for b in E.check(text, A))


def test_s8_is_read_from_the_task_arms_and_refuses_the_old_headline(tmp_path):
    """The S8 leg must carry the task metric: a catch_success_rate S8 row (the old-reward arm) is refused."""
    g, mat = write_host_A(tmp_path, GP)
    c = write_arm(str(tmp_path / "c"), CF, "cf_drag_off")
    old = write_arm(str(tmp_path / "old"), {"S8": GP["S8"]}, "gpb_drag", ("S8",))
    text = open(os.path.join(old, "per_seed.csv")).read().replace(TASK_METRIC, PS.HEADLINE["S8"])
    open(os.path.join(old, "per_seed.csv"), "w").write(text)
    with pytest.raises(PS.Refuse):
        E.arms(g, c, old, write_arm(str(tmp_path / "ct"), CF, "cf_drag_off", ("S8",)), mat)
    # and the S1/S3/S4 arms no longer carry S8: an S8 row there is refused
    with pytest.raises(PS.Refuse):
        PS.load_fold(write_arm(str(tmp_path / "all"), GP, "gpb_drag", ("S1", "S3", "S4", "S8")), "final", "gpb_drag", scens=E.CURRENT_SCENS)


@pytest.mark.skipif(not os.path.isfile(os.path.join(E.GPB_TASK, "per_seed.csv")), reason="needs the folded drag arms")
def test_the_real_block_matches_the_arms():
    """r17g (page cut M4): the block left main.tex; --check on the real file then only asserts that no row of the arms is detected."""
    A = E.arms()
    text = open(E.MAIN, encoding="utf-8").read()
    assert E.BLOCK_RE.search(text) is None
    assert len(E.rows(A)) == 4 and E.check(text, A) == []
