"""Tests of emit_sim2sim_table.py on a fake resultsV4 tree (never the real one)."""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_sim2sim_table as T  # noqa: E402

FIELDS = ["cell", "sim", "scenario", "algo", "seed", "metric", "value", "ckpt_rule"]


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _rows(cell, sim, sc, vals, ckpt="final_model"):
    return [dict(cell=cell, sim=sim, scenario=sc, algo="ppo", seed=s, metric=T.METRIC[sc], value=v, ckpt_rule=ckpt)
            for s, v in zip(T.SEEDS, vals)]


@pytest.fixture
def r4(tmp_path):
    root = str(tmp_path / "resultsV4")
    _write(os.path.join(root, "per_seed.csv"),
           _rows("gpb_S4_ppo", "gpb", "S4", [0, 100, 0, 100, 100]) + _rows("fm_S4_ppo", "fm", "S4", [100] * 5))
    _write(os.path.join(root, "arms", "il_ppo_rotor_interface", "per_seed.csv"), _rows("il_S4_ppo_r", "il", "S4", [100] * 5))
    _write(os.path.join(root, "arms", "s2s_gpb_to_fm", "per_seed.csv"), _rows("s2s_gpb_to_fm_S4", "fm", "S4", [0, 100, 0, 100, 100]))
    _write(os.path.join(root, "arms", "s2s_fm_to_gpb", "per_seed.csv"), _rows("s2s_fm_to_gpb_S4", "gpb", "S4", [0, 0, 0, 3, 3]))
    _write(os.path.join(root, "arms", "s2s_ilr_to_fm", "per_seed.csv"), _rows("s2s_ilr_to_fm_S4", "fm", "S4", [97, 97, 33, 39, 100]))
    _write(os.path.join(root, "arms", "s2s_fm_to_il", "per_seed.csv"), _rows("s2s_fm_to_il_S4", "il", "S4", [100] * 5))
    return root


def test_perm_p_matches_the_exact_values_of_the_paper():
    assert T.perm_p([0, 0, 0, 0, 0], [100] * 5) == pytest.approx(2 / 252)
    assert T.perm_p([100] * 5, [100] * 5) == 1.0


def test_a_uniform_collapse_is_detected_lower(r4):
    c = T.cell("fm", "gpb", "S4", r4)
    assert c["cls"] == "LOWER" and c["tm"] == pytest.approx(1.2) and c["kind"] == "means"


def test_a_partial_loss_at_the_margin_is_detected(r4):
    c = T.cell("il", "fm", "S4", r4)
    assert c["tm"] == pytest.approx(73.2) and c["p"] == pytest.approx(12 / 252) and c["cls"] == "LOWER"


def test_a_zero_and_hundred_home_cell_is_a_counts_cell_and_not_detected(r4):
    c = T.cell("gpb", "fm", "S4", r4)
    assert c["kind"] == "counts" and c["cls"] == "" and (c["kh"], c["kt"]) == (3, 3)


def test_a_pair_not_evaluated_gives_no_cell(r4):
    assert T.cell("gpb", "il", "S4", r4) is None


def test_a_missing_seed_is_refused(r4):
    _write(os.path.join(r4, "arms", "s2s_fm_to_il", "per_seed.csv"), _rows("s2s_fm_to_il_S4", "il", "S4", [100] * 5)[:4])
    with pytest.raises(T.Refuse):
        T.cell("fm", "il", "S4", r4)


def test_s3_home_of_gpb_and_fm_is_the_20m_point_of_the_budget_arm(tmp_path):
    root = str(tmp_path / "r4")
    _write(os.path.join(root, "arms", "s3_budget", "per_seed.csv"),
           _rows("gpb_S3_ppo", "gpb", "S3", [0] * 5, "rl_5M") + _rows("gpb_S3_ppo", "gpb", "S3", [100] * 5, "rl_20M"))
    assert T.home("gpb", "S3", root) == [100.0] * 5


def test_the_s3_isaaclab_source_reads_the_20m_arms():
    assert T.arm_dir("il", "gpb", "S3") == "s2s_ilr20_to_gpb" and T.arm_dir("il", "gpb", "S4") == "s2s_ilr_to_gpb"


def test_a_missing_registered_pair_is_refused(r4):
    with pytest.raises(T.Refuse, match="S4 gpb->il"):
        T.collect(r4, expected={("S4", "gpb", "il")})
    assert ("S4", "fm", "gpb") in T.collect(r4, expected={("S4", "fm", "gpb")})


def test_every_registered_pair_is_expected():
    assert len(T.EXPECTED) == 48 and ("S3", "gpb", "fm") in T.EXPECTED
