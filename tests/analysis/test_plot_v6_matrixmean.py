"""plot_v6_matrixmean: every cell prints its seeds' mean and sample SD on its stack's ramp colour, a cell whose seeds are all 0 is white
with a grey 0 and nothing else, every cell sits in its scenario column and stack row; --check reads all of it back and notices a drift.
Synthetic blocks and seeds (no files), plus one end-to-end --check on the real inputs."""
import copy
import os
import subprocess
import sys

import numpy as np
import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_matrixmean as M  # noqa: E402
import test_plot_v6_heatmap as TH  # noqa: E402  (synthetic V6_MATRIX block)


@pytest.fixture(autouse=True)
def _close():
    yield
    M.plt.close("all")


def world(seeds=None, notrun=()):
    """Synthetic seeds {(sc, algo, stack): final[5]} and a block whose means are the seeds' means."""
    S = {(sc, algo, k): [0.0] * 5 for sc in M.SCENS for algo in M.ALGOS for k in M.STACKS}
    S.update(copy.deepcopy(seeds or {}))
    vals = {k: (None if k in notrun else f"{sum(f) / 5:.1f}") for k, f in S.items()}
    text = TH.matrix_text(vals)
    _, cells = M.H.parse_matrix(text)
    fig = M.build(cells, S)
    return S, cells, fig, text


SEEDS = {("S1", "ppo", "il"): [100.0, 0.0, 100.0, 0.0, 0.0],
         ("S8", "ppo", "cf"): [75.0, 80.0, 70.0, 72.0, 81.0],
         ("S8", "td3", "cf"): [0.0, 0.0, 0.0, 0.0, 2.0],            # mean 0.4: tinted, not the all-zero white
         ("S3", "td3", "gpb"): [100.0, 99.0, 100.0, 98.0, 100.0]}


def test_numbers_colours_and_zero_cells_read_back():
    S, cells, fig, _ = world(SEEDS)
    got = M.read_figure(fig)
    T, P = got["texts"], got["patches"]
    assert T["mean|S1|ppo|il"][0] == "40" and T["sd|S1|ppo|il"][0] == "±55"
    assert T["mean|S8|td3|cf"][0] == "0.4" and T["sd|S8|td3|cf"][0] == "±0.9"     # rounds to 0: one decimal (NIT-4)
    assert P["cell|S8|td3|cf"][4] != "#ffffff"
    assert T["zero|S5|ppo|cf"][0] == "0" and P["cell|S5|ppo|cf"][4] == "#ffffff"
    assert "mean|S5|ppo|cf" not in T
    assert M.check_figure(fig, cells, S) == []


def test_the_ramp_is_monotone_in_lightness_and_ink_turns_white_on_dark_fills():
    for k in M.STACKS:
        lts = [M.ramp(M.STACK_HUE[k], v)[1] for v in (1, 25, 50, 75, 100)]
        assert all(a > b for a, b in zip(lts, lts[1:])), k
    S, cells, fig, _ = world(SEEDS)
    T = M.read_figure(fig)["texts"]
    assert T["mean|S3|td3|gpb"][3] == "#ffffff"         # blue at 99: dark fill
    assert T["mean|S8|td3|cf"][3] == "#111111"          # orange at 0.4: pale fill


def test_a_drifted_seed_or_block_value_fails():
    S, cells, fig, _ = world(SEEDS)
    for key, j, v in ((("S8", "ppo", "cf"), 2, 10.0), (("S1", "ppo", "il"), 0, 0.0), (("S5", "ppo", "cf"), 4, 3.0)):
        T = copy.deepcopy(S)
        T[key][j] = v
        assert M.check_figure(fig, cells, T), (key, j)
    c2 = copy.deepcopy(cells)
    c2[("S8", "ppo", "cf")]["mean"] = "70.0"
    assert any("matrix block mean" in b for b in M.check_figure(fig, c2, S))
    sds = {k: float(np.std(v, ddof=1)) for k, v in S.items()}
    assert M.check_figure(fig, cells, S, sds) == []
    sds[("S1", "ppo", "il")] = 50.0
    assert any("matrix block SD" in b for b in M.check_figure(fig, cells, S, sds))


def test_parse_sd_reads_the_block():
    _, _, _, text = world(SEEDS)
    sds = M.parse_sd(text)
    assert len(sds) == 80 and set(sds.values()) == {1.0}        # the synthetic block prints 1.0 everywhere


def test_a_not_run_cell_shows_a_dash_and_no_fill():
    S, cells, fig, _ = world(SEEDS, notrun={("S5", "td3", "pas")})
    got = M.read_figure(fig)
    assert "na|S5|td3|pas" in got["texts"] and "cell|S5|td3|pas" not in got["patches"]
    assert M.check_figure(fig, cells, S) == []


@pytest.mark.parametrize("mutate", ["columns", "rows", "blocks", "colour", "sd_ddof", "zero_rule"])
def test_a_figure_drawn_in_the_wrong_place_colour_or_number_fails(monkeypatch, mutate):
    if mutate == "columns":
        monkeypatch.setattr(M, "col_left", lambda i: M.LAB_W + [1, 0, 2, 3, 4, 5, 6, 7][i] * M.CW)
    elif mutate == "rows":
        monkeypatch.setattr(M, "row_center", lambda algo, j: M.block_top(algo) + [1, 0, 2, 3, 4][j] * M.RH + M.RH / 2)
    elif mutate == "blocks":
        monkeypatch.setattr(M, "block_top", lambda algo: M.TOP + (1 - M.ALGOS.index(algo)) * (5 * M.RH + M.PG))
    elif mutate == "colour":
        monkeypatch.setitem(L.STACK_COLOR, "cf", "#888888")
    elif mutate == "sd_ddof":
        monkeypatch.setattr(M, "stats", lambda fin: (float(np.mean(fin)), float(np.std(fin)), bool(np.all(np.asarray(fin) == 0))))
    elif mutate == "zero_rule":
        monkeypatch.setattr(M, "stats", lambda fin: (float(np.mean(fin)), float(np.std(fin, ddof=1)), bool(np.mean(fin) < 0.5)))
    S, cells, fig, _ = world(SEEDS)
    monkeypatch.undo()
    assert M.check_figure(fig, cells, S), mutate


def test_every_letter_is_8_pt_and_the_print_size_holds():
    S, cells, fig, _ = world(SEEDS)
    assert L.lettering_problems(fig) == []
    assert L.printed_size_problems(fig, M.NAME) == []


DAG, DDAG = "\u2020", "\u2021"
# r98 audit: only the cells the rule removes (a seed >= 50). ROTOR (2026-11-28): cf S5 TD3 is pending; IL-R S5 PPO (43.8, seeds 67 and 71,
# floor 37 + 10) joins; cf S6 PPO is the per-rotor 45.6 (a seed at 50, floor 43 + 10)
EXPECTED_DAGGERS = {("S5", "ppo", "fm"), ("S6", "ppo", "cf"), ("S5", "ppo", "il")}
EXPECTED_DDAGGER = {("S3", "td3", "pas")}


def test_raised_marks_follow_their_numbers_inside_the_fill_and_the_key_names_them():
    marks = {("S5", "ppo", "gpb"): DAG, ("S3", "td3", "pas"): DDAG, ("S6", "td3", "il"): DAG}
    S, cells, fig, _ = world(SEEDS)
    fig = M.build(cells, S, marks)
    T = M.read_figure(fig)["texts"]
    assert {g.split("|", 1)[1]: v[0] for g, v in T.items() if g.startswith("mark|")} == {f"{a}|{b}|{c}": v for (a, b, c), v in marks.items()}
    assert T["key|dagger"][0] == M.KEY_DAGGER and T["key|ddagger"][0] == M.KEY_DDAGGER
    assert M.check_figure(fig, cells, S, None, marks) == []
    assert any("raised marks" in b for b in M.check_figure(fig, cells, S, None, {**marks, ("S1", "ppo", "gpb"): DAG}))
    assert any("raised marks" in b for b in M.check_figure(fig, cells, S, None, {}))
    assert L.lettering_problems(fig) == []


def test_a_mark_that_collides_with_its_number_fails(monkeypatch):
    marks = {("S5", "ppo", "gpb"): DAG}
    S, cells, _, _ = world(SEEDS)
    monkeypatch.setattr(M, "_right_edge", lambda ax, t: -50.0 if str(t.get_gid()).startswith("sd|") else 1000.0)
    bad = M.build(cells, S, marks)
    monkeypatch.undo()
    assert any("collides" in b for b in M.check_figure(bad, cells, S, None, marks))


def test_the_marks_of_the_real_data():
    """The paper's blind-floor rule on the real matrix: three daggers (the cells the rule removes) and the double dagger of ProjectAirSim S3 TD3 (r98)."""
    text = open(M.DEFAULT_TEX, encoding="utf-8").read()
    marks = M.compute_marks(text, M.seeds_of(L.cells()))
    assert {k for k, v in marks.items() if v == DAG} == EXPECTED_DAGGERS
    assert {k for k, v in marks.items() if v == DDAG} == EXPECTED_DDAGGER
    assert len(marks) == 4


def test_the_real_figure_checks():
    r = subprocess.run([sys.executable, os.path.join(EXP, "plot_v6_matrixmean.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_fmt_keeps_one_decimal_below_ten_and_the_check_reads_the_same_function():
    assert M.fmt(0.8, 1.3) == ("0.8", "\u00b11.3")
    assert M.fmt(3.6, 5.7) == ("3.6", "\u00b15.7")
    assert M.fmt(9.94, 2.0) == ("9.9", "\u00b12.0")
    assert M.fmt(9.96, 2.0) == ("10", "\u00b12")
    assert M.fmt(40.0, 54.7) == ("40", "\u00b155")
    S, cells, fig, _ = world({("S8", "td3", "il"): [0.0, 0.0, 0.0, 0.0, 18.0]})      # mean 3.6, SD 8.05
    T = M.read_figure(fig)["texts"]
    assert T["mean|S8|td3|il"][0] == "3.6" and T["sd|S8|td3|il"][0] == "\u00b18.0"
    assert M.check_figure(fig, cells, S) == []


def test_a_key_line_that_overhangs_the_drawing_fails_and_the_real_one_fits():
    S, cells, fig, _ = world(SEEDS)
    ax = fig.axes[0]
    for g in ("key|dagger", "key|ddagger", "key|label", "key|zerolabel"):
        x0, x1 = M._extent(ax, next(t for t in ax.texts if t.get_gid() == g))
        assert 0 <= x0 and x1 <= M.WPT, g
    t = next(t for t in ax.texts if t.get_gid() == "key|ddagger")
    t.set_text(M.KEY_DDAGGER + " and a good many more words that run on past the right edge of the drawing")
    assert any("outside the drawing" in b for b in M.check_figure(fig, cells, S))


def test_a_number_that_leaves_its_fill_fails():
    S, cells, fig, _ = world(SEEDS)
    t = next(t for t in fig.axes[0].texts if t.get_gid() == "sd|S8|ppo|cf")
    t.set_text("\u00b1" + "9" * 12)
    assert any("S8|ppo|cf" in b for b in M.check_figure(fig, cells, S))


# ---------------------------------------------------------------------------------------------------- attained dot (r99)
# ROTOR (2026-11-28): cf per-rotor attains S2-S5, S7, S8 (S1 0; S6 45.6 under floor 43 + 10); IL-R S2, S4, S6, S8 (S5 43.8 under 37 + 10);
# gpb S8 spawn-fixed 36.2 (max seed 49) is not attained. TD3: CrazyFlow and IsaacLab are pending, so only gpb, fm, pas cells
EXPECTED_ATTAINED_PPO = {"gpb": 7, "cf": 6, "fm": 6, "il": 4, "pas": 6}
EXPECTED_ATTAINED_TD3 = {("S3", "gpb"), ("S3", "fm"), ("S4", "pas")}


def test_the_attained_set_of_the_real_data_is_the_rubrics():
    """The paper's counts: PPO 7/6/6/4/6 per stack (29; 30 before the rotor rows), TD3 at the final checkpoint 3 cells over the filled ones."""
    A = M.attained_cells(M.seeds_of(L.cells()))
    for k, n in EXPECTED_ATTAINED_PPO.items():
        assert sum(1 for (sc, a, s) in A if a == "ppo" and s == k) == n, k
    assert sum(1 for c in A if c[1] == "ppo") == 29
    assert {(sc, s) for (sc, a, s) in A if a == "td3"} == EXPECTED_ATTAINED_TD3


def test_a_seed_at_50_with_an_s5_mean_under_the_floor_gets_no_dot_and_the_same_seeds_on_s1_do():
    seeds = {("S5", "ppo", "gpb"): [50.0, 0.0, 0.0, 0.0, 0.0],        # mean 10, floor 22 (+10): a seed at 50 is not enough on S5
             ("S1", "ppo", "gpb"): [50.0, 0.0, 0.0, 0.0, 0.0],        # S1 has no floor rule: attained
             ("S6", "td3", "cf"): [60.0, 40.0, 40.0, 40.0, 40.0],     # mean 44, floor 43: seed >= 50 but under floor + 10
             ("S5", "td3", "il"): [90.0, 90.0, 90.0, 90.0, 90.0]}     # mean 90, floor 37: attained
    S, cells, _, _ = world(seeds)
    A = M.attained_cells(S)
    assert A == {("S1", "ppo", "gpb"), ("S5", "td3", "il")}
    fig = M.build(cells, S, None, A)
    D = M.read_figure(fig)["dots"]
    assert set(D) == {"dot|S1|ppo|gpb", "dot|S5|td3|il"}
    assert M.check_figure(fig, cells, S, None, None, A) == []
    assert any("dots drawn" in b for b in M.check_figure(fig, cells, S, None, None, A | {("S5", "ppo", "gpb")}))
    assert any("dots drawn" in b for b in M.check_figure(fig, cells, S, None, None, set()))


def test_dot_ink_follows_the_fill_and_the_dot_sits_in_the_top_left_corner():
    S, cells, _, _ = world(SEEDS)
    A = M.attained_cells(S)
    assert ("S3", "td3", "gpb") in A and ("S8", "ppo", "cf") in A
    fig = M.build(cells, S, None, A)
    got = M.read_figure(fig)
    D, P = got["dots"], got["patches"]
    assert D["dot|S3|td3|gpb"][3] == "#ffffff"          # blue at 99: dark fill
    assert D["dot|S8|ppo|cf"][3] == "#333333"           # orange at 76: light fill
    for g, (cx, cy, r, _c) in D.items():
        c = P["cell|" + g.split("|", 1)[1]]
        assert c[0] < cx < c[0] + c[2] / 2 and c[1] < cy < c[1] + c[3] / 2
        assert abs(2 * r - 2.8) < 1e-9
    assert got["texts"]["key|attained"][0] == M.KEY_ATTAINED
    assert M.check_figure(fig, cells, S, None, None, A) == []
    assert L.lettering_problems(fig) == [] and L.printed_size_problems(fig, M.NAME) == []


def test_a_dot_that_collides_with_a_number_or_leaves_its_fill_fails(monkeypatch):
    S, cells, _, _ = world(SEEDS)
    A = {("S8", "ppo", "cf")}
    monkeypatch.setattr(M, "DOT_OFF", (12.0, 8.0))                  # on top of the number
    bad = M.build(cells, S, None, A)
    assert any("collides" in b for b in M.check_figure(bad, cells, S, None, None, A))
    monkeypatch.setattr(M, "DOT_OFF", (0.2, 0.2))                   # across the fill's corner
    bad = M.build(cells, S, None, A)
    assert any("top-left corner" in b for b in M.check_figure(bad, cells, S, None, None, A))
    monkeypatch.undo()
    good = M.build(cells, S, None, A)
    D = M.read_figure(good)["dots"]
    assert M.check_figure(good, cells, S, None, None, A) == [] and len(D) == 1


def test_the_real_figure_draws_the_32_dots_clear_of_the_numbers_and_marks():
    text = open(M.DEFAULT_TEX, encoding="utf-8").read()
    S = M.seeds_of(L.cells())
    A = M.attained_cells(S)
    marks = M.compute_marks(text, S)
    assert len(A) == 32 and not (A & set(marks))                    # a dagger cell is never attained (38 before the rotor rows)
    _, cells = M.H.parse_matrix(text)
    fig = M.build(cells, S, marks, A)
    assert M.check_figure(fig, cells, S, M.parse_sd(text), marks, A) == []
    assert len(M.read_figure(fig)["dots"]) == 32


def test_the_rotated_heat_maps_dots_are_4_pt_and_clear_of_numbers_and_outlines():
    """The paper's figure (rotated): the attained dot is 4 pt across so it survives a screen render, and check_rot finds it clear of the numbers."""
    S, cells, _, _ = world(SEEDS)
    A = M.attained_cells(S)
    fig = M.build_rot(cells, S, A)
    D = M.read_figure(fig)["dots"]
    assert D and all(abs(2 * v[2] - 4.0) < 1e-9 for v in D.values())
    assert M.check_rot(fig, cells, S, None, A) == []


def test_rotated_cells_print_seeds_at_or_above_50_as_k_over_5_and_zero_cells_print_none():
    """r15: every non-zero cell of the rotated figure carries "k/5" (k seeds at or above 50), in the SD's ink, clear of the number; an
    all-zero cell carries none; the check reads each k/5 against the seeds."""
    S, cells, _, _ = world(SEEDS)
    A = M.attained_cells(S)
    fig = M.build_rot(cells, S, A)
    T = M.read_figure(fig)["texts"]
    assert T["k|S1|ppo|il"][0] == "2/5" and T["k|S8|ppo|cf"][0] == "5/5" and T["k|S8|td3|cf"][0] == "0/5"      # 0.4 mean: non-zero, no seed at 50
    assert T["k|S3|td3|gpb"][0] == "5/5" and T["k|S3|td3|gpb"][3] == T["sd|S3|td3|gpb"][3]
    assert "k|S5|ppo|cf" not in T and "zero|S5|ppo|cf" in T                                                     # all-zero cell: no k/5
    assert M.check_rot(fig, cells, S, None, A) == []
    T2 = copy.deepcopy(S)
    T2[("S1", "ppo", "il")] = [100.0, 60.0, 100.0, 0.0, 0.0]          # three seeds at 50 or above, same drawing: the check must object
    assert any("seed count" in b for b in M.check_rot(fig, cells, T2, None, A))


def test_k_over_5_counts_the_boundary_seed_as_a_success():
    assert M.k_ok([50.0, 49.9, 0.0, 100.0, 50.0]) == 3
