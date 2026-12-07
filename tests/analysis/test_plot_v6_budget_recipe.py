"""plot_v6_budget_recipe (Figure 3, one panel since r100): every plotted value read back from the figure's artists equals its json source;
a share-of-runs line per stack; the figure is 1.6-1.9 in tall, carries no title and no panel letter; load_recipes() (the reader of the table
emitter's three SB3 rows) still returns the matrix's IsaacLab PPO cells. Real inputs (no synthetic world: the sources are the test)."""
import json
import os
import statistics
import subprocess
import sys

import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_budget_recipe as B  # noqa: E402


@pytest.fixture(scope="module")
def world():
    S3 = B.load_s3()
    fig = B.build(S3)
    yield S3, fig
    B.plt.close("all")


def test_panel_a_shares_equal_the_budget_json(world):
    _, fig = world
    d = json.load(open(B.S3_JSON, encoding="utf-8"))
    got = B.read_back(fig)
    # ROTOR (2026-11-28): CrazyFlow per rotor has no S3 budget run (no share, drawn as NaN); IsaacLab is IL-R at 20 M with its 5 M point
    # scored on 2026-11-28 (was cf [100] x4, il [40, 100, 100, 100])
    expect = {"gpb": [20.0, 90.0, 100.0, 100.0], "fm": [0.0, 100.0, 100.0, 100.0], "il": [0.0, 80.0, 100.0, 100.0], "pas": [100.0] * 4}
    assert all(v != v for v in got["a|cf"][1])                              # not run: every CrazyFlow share is NaN
    for k in [s for s in B.STACKS if s != "cf"]:
        seeds = {b: [d["stacks"][k]["cells"][b]["seeds"][s] for s in sorted(d["stacks"][k]["cells"][b]["seeds"], key=int)] for b in B.BUDGETS}
        want = [100.0 * sum(v >= 50 for v in seeds[b]) / len(seeds[b]) for b in B.BUDGETS]
        assert got[f"a|{k}"][1] == pytest.approx(want), k
        assert want == pytest.approx(expect[k]), k                         # the counts of main.tex Section 5.2.2 (2/10, 9/10, 4/10, 0/5)
        mid = (len(B.STACKS) - 1) / 2
        assert got[f"a|{k}"][0] == pytest.approx([g + (B.STACKS.index(k) - mid) * B.SLOT for g in range(4)])    # categorical x: four groups, fixed slot per stack


def test_panel_a_legend_names_the_run_counts(world):
    _, fig = world
    lg = fig.axes[0].get_legend()
    # ROTOR: CrazyFlow per rotor has no budget run, IL-R five (was "CrazyFlow, 5 runs", "IsaacLab, 10 runs")
    # r12 (review r11): a stack with no long-budget run has no key entry (the caption names CrazyFlow)
    assert [t.get_text() for t in lg.get_texts()] == ["gym-pybullet, 10 runs", "Flightmare, 5 runs",
                                                     "IsaacLab, 5 runs", "ProjectAirSim, 5 runs"]


def test_panel_a_is_categorical_with_the_five_stacks_side_by_side_in_a_fixed_order(world):
    _, fig = world
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["5", "10", "15", "20"]
    assert list(ax.get_xticks()) == [0, 1, 2, 3]                    # four evenly spaced groups
    got = B.read_back(fig)
    for j in range(4):
        xs = [got[f"a|{k}"][0][j] for k in ["gpb", "cf", "fm", "il", "pas"]]
        assert xs == sorted(xs) and len(set(round(x, 6) for x in xs)) == 5      # fixed order inside every group
        assert max(xs) - min(xs) < 1.0                                # and the groups do not run into each other
    for k in B.STACKS:
        ln = [ln for ln in ax.lines if ln.get_gid() == f"a|{k}"][0]
        assert ln.get_linestyle() == "None"                           # no lines: five lines over the same 100 % would lie on top of each other
    ys = {k: got[f"a|{k}"][1][3] for k in B.STACKS if k != "cf"}  # ROTOR: CrazyFlow per rotor not run (NaN)
    assert set(ys.values()) == {100.0}                              # never moved in y


def test_no_two_markers_touch_at_print_size(world):
    _, fig = world
    assert B.overlap_problems(fig) == []
    ax = fig.axes[0]
    pts = {}
    for k in B.STACKS:
        ln = [ln for ln in ax.lines if ln.get_gid() == f"a|{k}"][0]
        pts[k] = (ax.transData.transform((ln.get_xdata()[3], 100))[0] * 72 / fig.dpi, ln.get_markersize() * (2 ** 0.5 if ln.get_marker() == "D" else 1))
    xs = sorted(v[0] for v in pts.values())
    assert min(b - a for a, b in zip(xs, xs[1:])) >= max(v[1] for v in pts.values()) + 1.0 - 1e-6      # centres a marker diameter + 1 pt apart


def test_overlap_check_notices_markers_that_touch(world, monkeypatch):
    S3, _ = world
    monkeypatch.setattr(B, "SLOT", 0.05)                              # about 2.6 pt apart
    assert B.overlap_problems(B.build(S3)) != []


def test_load_recipes_rows_d_a_b_are_the_matrix_and_the_script_recipes():
    R = B.load_recipes()
    assert [r for r, _l in B.RECIPES] == ["D", "A", "B"]
    # ROTOR (ruling 3, 2026-11-28): row D is the wrench-level shared-recipe control, read here from its two arms (plot_v6_levers.arm_rows),
    # no longer the matrix's IsaacLab column (IL-R)
    import plot_v6_levers as LV
    A = LV.arm_rows()
    for sc in B.SCENS:
        for row, _l in B.RECIPES:
            assert len(R[(row, sc)]) == 5
        assert sorted(R[("D", sc)]) == pytest.approx(sorted(float(v) for v in A[(sc, "final")].values())), sc
    assert statistics.mean(R[("D", "S3")]) == pytest.approx(40.0) and statistics.mean(R[("D", "S4")]) == pytest.approx(80.0)
    assert statistics.mean(R[("B", "S1")]) == pytest.approx(100.0) and statistics.mean(R[("A", "S1")]) == pytest.approx(40.0)


def test_panel_a_markers_are_big_and_shaped_per_stack(world):
    _, fig = world
    lines = {k: [ln for ln in fig.axes[0].lines if ln.get_gid() == f"a|{k}"][0] for k in B.STACKS}
    marks = {k: ln.get_marker() for k, ln in lines.items()}
    assert len(set(marks.values())) == 5 and "s" not in marks.values()      # five shapes, none the TD3 square
    assert all(5.0 <= ln.get_markersize() * (2 ** 0.5 if ln.get_marker() == "D" else 1) <= 6.5 for ln in lines.values())


def test_the_figure_is_one_panel_of_the_right_size_without_letters_or_titles(world):
    _, fig = world
    w, h = fig.get_size_inches()
    assert w == pytest.approx(5.15) and 1.6 <= h <= 1.9
    assert len(fig.axes) == 1 and fig.texts == []                    # no panel letter, no loose text
    assert L.lettering_problems(fig) == []
    assert L.printed_size_problems(fig, B.NAME) == []                # saved width within the 372 pt include: 8 pt prints at 8 pt
    assert not any(ax.get_title() for ax in fig.axes)


def test_check_notices_a_drifted_value(world):
    S3, fig = world
    assert B.check_figure(fig, S3) == []
    S2 = {k: {b: list(v) for b, v in d.items()} for k, d in S3.items()}
    S2["il"]["5M"] = [100.0] * len(S2["il"]["5M"])
    assert B.check_figure(B.build(S2), S3) != []


def test_the_script_checks():
    r = subprocess.run([sys.executable, os.path.join(EXP, "plot_v6_budget_recipe.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
