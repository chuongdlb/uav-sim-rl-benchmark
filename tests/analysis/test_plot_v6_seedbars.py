"""plot_v6_seedbars: every seed bar equals its per-seed final value, a tick marks each best value that differs, every run cell has its
baseline and dotted 100 % guide and no frame or slot, the double dagger and the course stripes sit where the blocks say; --check
reads all of it back and notices a drift. The leaders of the detected pairs are Table 3's bold means (test_emit_main_matrix). Synthetic blocks and seeds (no files), plus one end-to-end --check on the real inputs without the generator."""
import copy
import os
import subprocess
import sys

import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_seedbars as B  # noqa: E402
import test_plot_v6_heatmap as TH  # noqa: E402  (synthetic V6_MATRIX / V6_ORDERINGS blocks)


@pytest.fixture(autouse=True)
def _close():
    yield
    B.plt.close("all")


def world(seeds=None, cellsyn=None, notrun=()):
    """Synthetic seeds {(sc, algo, stack): (final, best)} and blocks whose means are the seeds' means."""
    S = {}
    for sc in B.SCENS:
        for algo in B.ALGOS:
            for k in B.STACKS:
                S[(sc, algo, k)] = ([0.0] * 5, [0.0] * 5)
    S.update(seeds or {})
    vals = {k: (None if k in notrun else f"{sum(f) / 5:.1f}") for k, (f, _) in S.items()}
    text = TH.matrix_text(vals) + "junk\n" + TH.orderings_text(cellsyn or {})
    labels, cells = B.H.parse_matrix(text)
    orderings = B.H.parse_orderings(text)
    fig = B.build(labels, cells, orderings, S)
    return S, cells, orderings, fig


SEEDS = {("S1", "ppo", "il"): ([100.0, 0.0, 100.0, 0.0, 0.0], [97.0, 0.0, 100.0, 0.0, 0.0]),
         ("S8", "ppo", "cf"): ([75.0, 80.0, 70.0, 72.0, 81.0], [75.0, 80.0, 70.0, 90.0, 81.0])}


def test_bars_ticks_and_hairlines_read_back():
    S, cells, orderings, fig = world(SEEDS)
    got = B.read_figure(fig)
    assert abs(got["bars"][("S1", "ppo", "il", "1")] - 100.0) < 1e-9
    assert got["bars"][("S1", "ppo", "il", "2")][0] == "zero"
    assert set(k for k in got["best"] if k[:3] == ("S1", "ppo", "il")) == {("S1", "ppo", "il", "1")}
    assert set(k for k in got["best"] if k[:3] == ("S8", "ppo", "cf")) == {("S8", "ppo", "cf", "4")}
    assert got["stripes"] == {(sc, a) for sc in L.COURSE for a in B.ALGOS}
    assert B.check_figure(fig, cells, orderings, S) == []


def test_a_drifted_seed_or_best_value_fails():
    S, cells, orderings, fig = world(SEEDS)
    for key, j, which, v in ((("S8", "ppo", "cf"), 2, 0, 71.0), (("S1", "ppo", "il"), 0, 1, 96.0), (("S1", "ppo", "il"), 3, 1, 50.0)):
        T = copy.deepcopy(S)
        T[key][which][j] = v
        assert B.check_figure(fig, cells, orderings, T), (key, j, which)


def test_a_block_mean_that_disagrees_with_the_seeds_fails():
    S, cells, orderings, fig = world(SEEDS)
    c2 = copy.deepcopy(cells)
    c2[("S8", "ppo", "cf")]["mean"] = "70.0"
    assert any("matrix block mean" in b for b in B.check_figure(fig, c2, orderings, S))


def test_the_dagger_follows_the_block_and_no_leader_frame_is_drawn():
    seeds = dict(SEEDS)
    seeds[("S3", "td3", "gpb")] = ([100.0] * 5, [100.0] * 5)
    syn = {("S3", "td3"): "GP$>$CF, GP$>$FM, GP$>$IL, GP$>$PA$^{\\ddagger}$"}
    S, cells, orderings, fig = world(seeds, syn)
    got = B.read_figure(fig)
    assert got["dag"] == {("S3", "td3")}
    assert not [a for a in fig.findobj(B.Rectangle) if (a.get_gid() or "").startswith(("out|", "slot|"))]
    assert B.check_figure(fig, cells, orderings, S) == []
    o2 = copy.deepcopy(orderings)
    o2[("S3", "td3")]["dagger"] = False
    assert any("double-dagger" in b for b in B.check_figure(fig, cells, o2, S))


def test_every_run_cell_has_a_baseline_and_a_dotted_guide_and_a_missing_one_fails():
    S, cells, orderings, fig = world(SEEDS, notrun={("S5", "td3", "pas")})
    got = B.read_figure(fig)
    runs = {k for k, c in cells.items() if c["mean"] is not None}
    for kind in ("base", "guide"):
        assert {key[1:] for key in got["rules"] if key[0] == kind} == runs
    assert got["rules"][("guide", "S1", "ppo", "il")][5] != "-" and got["rules"][("base", "S1", "ppo", "il")][5] == "-"
    assert B.check_figure(fig, cells, orderings, S) == []
    for ln in fig.findobj(B.Line2D):
        if (ln.get_gid() or "") == "guide|S2|ppo|cf":
            ln.set_gid("")
    assert any("guide" in b for b in B.check_figure(fig, cells, orderings, S))


def test_a_not_run_cell_has_no_bars():
    S, cells, orderings, fig = world(SEEDS, notrun={("S5", "td3", "pas")})
    got = B.read_figure(fig)
    assert ("S5", "td3", "pas") in got["na"] and not any(k[:3] == ("S5", "td3", "pas") for k in got["bars"])
    assert B.check_figure(fig, cells, orderings, S) == []


def test_the_real_figure_checks_without_the_generator():
    r = subprocess.run([sys.executable, os.path.join(EXP, "plot_v6_seedbars.py"), "--check", "--no-generator"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("mutate", ["seed_order", "columns", "panels", "lift", "colour", "rule_inset", "td3_width"])
def test_a_figure_drawn_in_the_wrong_place_or_colour_fails(monkeypatch, mutate):          # audit r44 F3
    seeds = dict(SEEDS)
    seeds[("S3", "td3", "gpb")] = ([100.0] * 5, [100.0] * 5)
    syn = {("S3", "td3"): "GP$>$CF, GP$>$FM, GP$>$IL, GP$>$PA"}
    bx, cx, y0 = B.bar_x, B.cell_x, B.BAR_Y0
    if mutate == "seed_order":
        monkeypatch.setattr(B, "bar_x", lambda x0, k, sx=1.0: bx(x0, 4 - k, sx))
    elif mutate == "columns":
        monkeypatch.setattr(B, "cell_x", lambda algo, c: B.PANEL_X[algo] + [1, 0, 2, 3, 4][c] * B.SX[algo])
    elif mutate == "panels":
        monkeypatch.setattr(B, "cell_x", lambda algo, c: B.PANEL_X["td3" if algo == "ppo" else "ppo"] + c * B.SX[algo])
    elif mutate == "lift":
        monkeypatch.setattr(B, "BAR_Y0", y0 + 0.05)
    elif mutate == "colour":
        monkeypatch.setitem(L.STACK_COLOR, "cf", "#888888")
    elif mutate == "rule_inset":
        monkeypatch.setattr(B, "RULE_X", (0.20, 0.92))
    elif mutate == "td3_width":                                                            # r65: (b) is half the width of (a)
        monkeypatch.setitem(B.SX, "td3", 1.0)
    S, cells, orderings, fig = world(seeds, syn)
    monkeypatch.undo()
    assert B.check_figure(fig, cells, orderings, S), mutate
