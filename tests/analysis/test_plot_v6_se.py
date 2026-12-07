"""plot_v6_se: the supplement's sample-efficiency curves follow se.json exactly (synthetic se.json; one check on the tracked table)."""
import copy
import json
import os
import sys

import pytest
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib_v6 as L  # noqa: E402
import plot_v6_se as M  # noqa: E402

LADDER = [500000, 1000000, 2000000, 3500000, 5000000]


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def fake():
    agg = {}
    for i, sim in enumerate(("gpb", "cf")):
        for j, algo in enumerate(("ppo", "td3")):
            agg[f"{sim}_{algo}"] = {"curve": {str(s): {"mean": 10.0 * (k + 1) + i + j, "n": 40} for k, s in enumerate(LADDER)}}
    return {"ladder": LADDER, "by_stack_algo": agg}


def test_lines_are_the_curve_means_in_paper_order():
    se = fake()
    c = M.curves(se)
    assert list(c) == [("gpb", "ppo"), ("gpb", "td3"), ("cf", "ppo"), ("cf", "td3")]
    assert c[("cf", "td3")] == (LADDER, [12.0, 22.0, 32.0, 42.0, 52.0])
    fig = M.build(se)
    assert M.check_figure(fig, se) == []


def test_check_catches_a_wrong_point_and_a_missing_stack():
    se = fake()
    fig = M.build(se)
    wrong = copy.deepcopy(se)
    wrong["by_stack_algo"]["gpb_ppo"]["curve"]["2000000"]["mean"] = 99.0
    assert any("('gpb', 'ppo')" in b for b in M.check_figure(fig, wrong))
    more = copy.deepcopy(se)
    more["by_stack_algo"]["fm_ppo"] = se["by_stack_algo"]["gpb_ppo"]
    assert any("lines" in b for b in M.check_figure(fig, more))


def test_only_stacks_in_se_json_are_drawn_and_lettering_rules_hold():
    fig = M.build(fake())
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels == ["gym-pybullet", "CrazyFlow"]
    assert L.figure_problems(fig, M.NAME) == []
    assert fig._suptitle is None


def test_main_check_on_a_file(tmp_path, capsys):
    p = tmp_path / "se.json"
    p.write_text(json.dumps(fake()))
    assert M.main(["--check", "--se", str(p)]) == 0
    assert "--check: OK" in capsys.readouterr().out


def test_real_table_checks():
    assert M.main(["--check"]) == 0


def test_rotor_mode_draws_every_row_with_a_value_and_ends_at_the_matrix_mean():
    import json
    se = json.load(open(M.DEFAULT_SE))
    se = dict(se, by_stack_algo=json.load(open(M.DEFAULT_H3_SE))["aggregate"])
    mm = M.matrix_final_means()
    r = M.rotor_se(se, json.load(open(M.DEFAULT_ROTOR)), mm)
    C = M.curves(r)
    assert sorted(C) == sorted([("gpb", "ppo"), ("gpb", "td3"), ("cf", "ppo"), ("cf", "td3"), ("fm", "ppo"), ("fm", "td3"),
                                ("il", "ppo"), ("il", "td3"), ("pas", "ppo")])
    for k, (x, y) in C.items():
        assert abs(y[-1] - mm[k][0]) < 1e-9
    assert r["by_stack_algo"]["pas_ppo"]["n_runs"] == 39 and r["by_stack_algo"]["pas_ppo"]["curve"]["5000000"]["n"] == 40
