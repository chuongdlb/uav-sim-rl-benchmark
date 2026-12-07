import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib_v6 as L
import plot_v6_rubric as M

def fake():
    vals = {f"{s}|{a}": [4, 2] for s in M.STACKS for a in M.ALGOS}
    vals["pas|ppo"] = None                     # attained counts are PPO only (r40)
    return {"stacks": M.STACKS, "algos": M.ALGOS,
            "factors": {"coverage": {"block": "Outcomes", "kind": "colored", "values": vals, "note": ""}}}

def test_none_cells_are_gray_with_dashes():
    fig = M.build(fake())
    gids = [a.get_gid() for a in fig.findobj() if a.get_gid()]
    assert "dash|coverage|pas|ppo" in gids and "cell|coverage|pas|ppo" not in gids

def test_rows_keep_the_paper_order():
    fig = M.build(fake())
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels == ["gym-pybullet", "CrazyFlow", "Flightmare", "IsaacLab", "ProjectAirSim"]

def test_lettering_and_printed_size():
    fig = M.build(fake())
    assert L.figure_problems(fig, M.NAME) == []


# ----------------------------------------------------------------------------------------------- added tests
import copy
import json
import matplotlib.colors as mcolors

import pytest
import matplotlib.pyplot as plt


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


REAL = json.load(open(M.DEFAULT_RUBRIC))


def real_fig():
    return M.build(REAL)


def gids(fig):
    return {a.get_gid() for a in fig.findobj() if a.get_gid()}


def test_check_passes_on_the_real_rubric():
    fig = real_fig()
    assert M.check_figure(fig, REAL) == []
    assert M.problems(fig, REAL) == []


def test_check_catches_a_wrong_coverage_value():
    fig = M.build(fake())
    wrong = fake()
    wrong["factors"]["coverage"]["values"]["gpb|ppo"] = [7, 2]
    bad = M.check_figure(fig, wrong)
    assert any("coverage gpb ppo" in b for b in bad)


def test_check_catches_a_wrong_colored_value_in_a_real_factor():
    fig = real_fig()
    wrong = copy.deepcopy(REAL)
    wrong["factors"]["contact_share"]["values"]["cf|ppo"] = 0.5
    wrong["factors"]["protocol_sensitivity"]["values"]["fm|ppo"]["reward"] = 0.3
    bad = M.check_figure(fig, wrong)
    assert any("contact_share cf ppo" in b for b in bad)
    assert any("protocol_sensitivity.reward fm ppo" in b for b in bad)


def test_check_catches_a_none_without_its_dash():
    fig = M.build(fake())                       # pas|ppo is a dash in the figure
    wrong = fake()
    wrong["factors"]["coverage"]["values"]["pas|ppo"] = [3, 1]
    assert any("coverage pas ppo" in b for b in M.check_figure(fig, wrong))
    fig2 = M.build(wrong)                       # now a value is drawn where the rubric says None
    again = fake()
    assert any("coverage pas ppo" in b for b in M.check_figure(fig2, again))


def test_check_catches_a_glyph_that_disagrees_with_its_bool():
    fig = real_fig()
    wrong = copy.deepcopy(REAL)
    wrong["factors"]["sensing"]["values"]["gpb"]["LiDAR"] = True
    # M1 (2026-11-14): IsaacLab PPO training repeats bit for bit (eight archived runs), so its real mark is filled; the wrong value is False
    assert REAL["factors"]["reproducibility"]["values"]["il|ppo"]["train_deterministic"] is True
    wrong["factors"]["reproducibility"]["values"]["il|ppo"]["train_deterministic"] = False
    bad = M.check_figure(fig, wrong)
    assert any("sensing.LiDAR gpb" in b for b in bad)
    assert any("reproducibility.train_deterministic il ppo" in b for b in bad)


def test_glyph_fill_follows_the_bool():
    fig = real_fig()
    marks = {a.get_gid(): a for a in fig.findobj(M.Line2D) if (a.get_gid() or "").startswith("mark|")}
    assert marks["mark|sensing.IMU|il"].get_markerfacecolor() != "none"
    assert marks["mark|sensing.IMU|gpb"].get_markerfacecolor() == "none"
    assert marks["mark|hardware_path.autopilot firmware in the loop (SITL)|pas"].get_markerfacecolor() != "none"
    for al in ("ppo", "td3"):                   # pas TD3's training-repeat mark: open since 2026-10-22 (was a dash), like PPO's
        assert marks[f"mark|reproducibility.train_deterministic|pas|{al}"].get_markerfacecolor() == "none"


def test_every_none_is_a_dash_and_never_a_value_cell():
    fig = real_fig()
    g = gids(fig)
    n = 0
    for groups in M.active_panels(REAL):
        for grp in groups:
            for c in grp["cols"]:
                for sim in M.STACKS:
                    tail = c.gid(sim)
                    if M.raw(REAL, c, sim) is None:
                        n += 1
                        assert "dash|" + tail in g and "cell|" + tail not in g and "mark|" + tail not in g, tail
                    else:
                        assert ("cell|" + tail in g) and ("dash|" + tail not in g), tail
    # ROTOR (2026-11-28): 48: this figure is in neither tex file, and it draws a pending TD3 value (CrazyFlow, IsaacLab, gym-pybullet S8)
    # and the TD3 ratio to the fastest (its fastest spans a pending cell) as a dash like a value not measured; 10 before the restructure
    assert n == 46          # 46 since ProjectAirSim PPO sample efficiency is filled (2026-11-28, 47 before); 47 since the complete rotor redraw fills CrazyFlow PPO (48 before); 10 since Flightmare PPO's collection-shape lever is filled (r94 F, 2026-11-24: "-- / 20"); 11 since IsaacLab PPO's sample efficiency is filled (round 2, 2026-11-14); 12 since pas's contact share and contact lever are filled (2026-11-03); 16 since pas TD3's training-repeat mark is open (2026-10-22); 17 since pas's redraw lever and TD3
    #                         eval-repeat mark are filled (2026-10-22); 20 since sample efficiency
    #                         is measured on three stacks (2026-10-22); 26 before


def test_sample_efficiency_is_measured_on_the_cpu_stacks_and_a_dash_elsewhere():
    g = gids(real_fig())
    for s in M.STACKS:
        for a in M.ALGOS:
            # ROTOR: gym-pybullet and CrazyFlow TD3 are pending (a dash) since the restructure
            if (s, a) in (("gpb", "td3"), ("cf", "td3"), ("il", "td3"), ("pas", "td3")):        # pas PPO measured since 2026-11-28
                assert f"dash|se|{s}|{a}" in g and f"cell|se|{s}|{a}" not in g
            else:
                assert f"cell|se|{s}|{a}" in g and f"dash|se|{s}|{a}" not in g


def test_sample_efficiency_uses_the_heat_ramp_on_its_value_and_prints_two_decimals():
    fig = real_fig()
    face = {a.get_gid(): a.get_facecolor() for a in fig.findobj(M.Rectangle)}
    text = {t.get_gid(): t.get_text() for t in fig.findobj(M.Text)}
    v = REAL["factors"]["se"]["values"]["cf|ppo"]
    # ROTOR: per-rotor CrazyFlow 0.59 (0.84 attitude; 0.74 before H3), IL-R 0.17 (0.14 the wrench control); a 0.00 value is now
    # Flightmare TD3's (gym-pybullet TD3 is pending)
    assert text["val|se|cf|ppo"] == M.rnd(v, 2) == "0.59"
    assert text["val|se|il|ppo"] == "0.17"
    assert all(abs(x - y) < 1e-6 for x, y in zip(face["cell|se|cf|ppo"], M.HEAT(v)))
    assert all(abs(x - y) < 1e-6 for x, y in zip(face["cell|se|fm|td3"], M.HEAT(0.0038)))         # near 0 is red, not grey
    wrong = copy.deepcopy(REAL)
    wrong["factors"]["se"]["values"]["fm|ppo"] = 0.5
    assert any("se fm ppo" in b for b in M.check_figure(fig, wrong))


def test_sample_efficiency_dashes_are_drawn_even_without_a_rubric_factor():
    g = gids(M.build(fake()))
    assert "dash|se|gpb|ppo" in g and "dash|se|pas|td3" in g


def test_dash_cells_are_light_gray_with_a_dash_text():
    fig = real_fig()
    grey = mcolors.to_rgba(L.NOT_RUN)
    n = 0
    for a in fig.findobj(M.Rectangle):
        if (a.get_gid() or "").startswith("dash|"):
            n += 1
            assert all(abs(x - y) < 1e-6 for x, y in zip(a.get_facecolor(), grey))
    texts = [t for t in fig.findobj(M.Text) if (t.get_gid() or "").startswith("val|") and t.get_text() == "--"]
    assert n == len(texts) and n == 46                             # ROTOR: 47 (pending drawn as a dash; see above; 48 before the complete redraw); 10 before. 11 before Flightmare PPO's collection shape (2026-11-24); 12 before IsaacLab PPO's sample efficiency (2026-11-14); 16 before pas contact (2026-11-03); 17 before pas TD3's training mark, 20 before pas's redraw and
    #                                                                TD3 eval mark (2026-10-22)


def test_only_colored_kinds_are_colored_and_raw_cells_are_white():
    fig = real_fig()
    white = mcolors.to_rgba("white")
    colored = ("cell|coverage|", "cell|se|", "cell|contact_share|", "cell|protocol_sensitivity.reward|",
               "cell|protocol_sensitivity.checkpoint|", "cell|protocol_sensitivity.redraw|")   # redraw shaded since 2026-10-22
    for a in fig.findobj(M.Rectangle):
        g = a.get_gid() or ""
        if g.startswith("cell|") and not g.startswith(colored):
            assert all(abs(x - y) < 1e-6 for x, y in zip(a.get_facecolor(), white)), g


def test_magnitude_cells_are_never_red_or_green():
    fig = real_fig()
    n = 0
    for a in fig.findobj(M.Rectangle):
        g = a.get_gid() or ""
        if g.startswith(("cell|contact_share|", "cell|protocol_sensitivity.reward|", "cell|protocol_sensitivity.checkpoint|",
                         "cell|protocol_sensitivity.redraw|")):
            r, gr, b, _ = a.get_facecolor()
            n += 1
            assert b >= gr - 1e-6 and b >= r - 1e-6, g      # the indigo ramp is blue-dominant: no red or green cast
    assert n > 15


def test_coverage_prints_attained_and_reliable_and_colors_by_attained_over_8():
    fig = real_fig()
    face = {a.get_gid(): a.get_facecolor() for a in fig.findobj(M.Rectangle)}
    text = {t.get_gid(): t.get_text() for t in fig.findobj(M.Text)}
    assert text["val|coverage|gpb|ppo"] == "7 (3)"
    assert all(abs(x - y) < 1e-6 for x, y in zip(face["cell|coverage|gpb|ppo"], M.HEAT(7 / 8)))


def test_cost_cells_print_hours_one_decimal_and_ratio_as_x():
    text = {t.get_gid(): t.get_text() for t in real_fig().findobj(M.Text)}
    # ROTOR: CrazyFlow TD3 pending (33.2 before); PPO ratios against the IL-R median 0.493 h (cf 16x before)
    assert text["val|wallclock.median_h|cf|td3"] == "--" and text["val|wallclock.median_h|fm|td3"] == "21.8"
    assert text["val|wallclock.ratio_to_fastest|cf|ppo"] == "8.0x"
    assert text["val|wallclock.ratio_to_fastest|il|ppo"] == "1.0x"


def test_all_five_stacks_are_rows_of_every_panel_in_the_paper_order():
    fig = real_fig()
    assert len(fig.axes) == 4
    for ax in fig.axes:
        assert [t.get_text() for t in ax.get_yticklabels()] == ["gym-pybullet", "CrazyFlow", "Flightmare", "IsaacLab", "ProjectAirSim"]


def test_block_names_are_in_the_figure_and_there_is_no_title():
    fig = real_fig()
    words = {t.get_text() for t in fig.findobj(M.Text)}
    for b in ("Outcomes", "Cost", "Trust", "Modeled physics", "Deployment"):
        assert b in words
    assert fig._suptitle is None and all(not ax.get_title() for ax in fig.axes)


@pytest.mark.xfail(strict=True, reason="retired figure (2026-11-28): plot_v6_rubric is in neither main.tex nor supplementary.tex; the "
                   "rotor command-level text 'rotor thrusts, mixed to body thrust and torque' overlaps the IsaacLab version label; not re-laid out")
def test_no_two_texts_overlap():
    fig = real_fig()
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = [(t.get_text(), t.get_window_extent(rend)) for t in fig.findobj(M.Text)
             if t.get_visible() and t.get_text().strip()]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ta, a), (tb, b) = items[i], items[j]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            assert not (ox > 0.5 and oy > 0.5), f"{ta!r} overlaps {tb!r}"


def test_real_figure_lettering_and_printed_size():
    assert L.figure_problems(real_fig(), M.NAME) == []


def test_main_check_exits_zero_on_the_real_rubric(capsys):
    assert M.main(["--check"]) == 0
    assert "--check: OK" in capsys.readouterr().out


def test_main_check_on_a_minimal_rubric_file(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(fake()))
    assert M.main(["--check", "--rubric", str(p)]) == 0


# ----------------------------------------------------------------------------------------------- fix round 1
import numpy as np


def drawn_magnitudes():
    vals = [v for v in REAL["factors"]["contact_share"]["values"].values() if v is not None]
    for v in REAL["factors"]["protocol_sensitivity"]["values"].values():
        vals += [v[k] for k in ("reward", "checkpoint", "redraw") if v[k] is not None]      # redraw: a magnitude since 2026-10-22
    return vals


def texts(fig):
    return {t.get_gid(): t.get_text() for t in fig.findobj(M.Text) if t.get_gid()}


def test_r23_library_and_shape_levers_column_shows_isaaclab_and_flightmare():
    fig = real_fig()
    t, g = texts(fig), gids(fig)
    assert t["val|protocol_sensitivity.library_recipe|il"] == "100 / 60"
    assert "cell|protocol_sensitivity.library_recipe|il" in g
    # r94 F (2026-11-24): Flightmare PPO has the collection shape alone (16 x 512 against 4 x 2048 on S3 and S5, +20 points on S3)
    assert t["val|protocol_sensitivity.library_recipe|fm"] == "-- / 20"
    assert "cell|protocol_sensitivity.library_recipe|fm" in g
    for s in ("gpb", "cf", "pas"):
        assert f"dash|protocol_sensitivity.library_recipe|{s}" in g
        assert f"cell|protocol_sensitivity.library_recipe|{s}" not in g
        assert t[f"val|protocol_sensitivity.library_recipe|{s}"] == "--"


def test_r23_check_covers_the_library_recipe_column():
    fig = real_fig()
    wrong = copy.deepcopy(REAL)
    wrong["factors"]["protocol_sensitivity"]["values"]["il|ppo"]["library"] = 55.0
    assert any("library_recipe il" in b for b in M.check_figure(fig, wrong))
    wrong2 = copy.deepcopy(REAL)
    wrong2["factors"]["protocol_sensitivity"]["values"]["gpb|ppo"]["recipe"] = 10.0     # a stack that has no such lever
    assert any("library_recipe gpb" in b for b in M.check_figure(fig, wrong2))
    wrong3 = copy.deepcopy(REAL)
    wrong3["factors"]["protocol_sensitivity"]["values"]["fm|ppo"]["shape"] = 10.0       # Flightmare's collection shape moved
    assert any("library_recipe fm" in b for b in M.check_figure(fig, wrong3))


def test_r24_completeness_header_says_as_run_here():
    words = {t.get_text() for t in real_fig().findobj(M.Text)}
    assert "Physics-model completeness (as run here)" in words


# the lowest drawn magnitude is 0.0 (white); every drawn magnitude must stay this far from the not-run grey (CIE76, normal vision)
def _de(v, hexes=None):
    return float(np.linalg.norm(L._lab(mcolors.to_rgb(M.MAGNITUDE(v))) - L._lab(mcolors.to_rgb(L.NOT_RUN))))


def test_r25_magnitude_ramp_is_distinguishable_from_the_not_run_grey():
    vals = drawn_magnitudes()
    assert min(vals) == 0.0
    assert M.MIN_DE_GREY == 5.0
    for v in vals:
        assert _de(v) >= M.MIN_DE_GREY, (v, _de(v))
    # the pair the review flagged (values 0.18-0.26 against the grey) was dE 1-2 on the old white-to-grey ramp
    for v in (0.18, 0.198, 0.2, 0.256):
        assert _de(v) >= 9.0
    # colour-vision-deficient viewers: the lowest drawn value keeps the stack palette's own floor (figlib CVD_MIN_STACK = 8)
    low = mcolors.to_hex(M.MAGNITUDE(min(vals)))
    assert L.cvd_min_delta_e([low, L.NOT_RUN]) >= L.CVD_MIN_STACK


def test_r25_magnitude_hue_is_not_a_stack_hue_and_coverage_keeps_the_heat_ramp():
    end = mcolors.rgb_to_hsv(mcolors.to_rgb(M.MAGNITUDE(1.0)))[0] * 360
    stack = [mcolors.rgb_to_hsv(mcolors.to_rgb(c))[0] * 360 for c in L.STACK_COLOR.values()]
    assert min(min(abs(end - h), 360 - abs(end - h)) for h in stack) >= 25
    assert M.MAGNITUDE(1.0) != M.HEAT(1.0) and M.HEAT(0.0) == mcolors.LinearSegmentedColormap.from_list("x", L.HEAT_STOPS, N=256)(0.0)


def test_r26_lever_span_label():
    fig = real_fig()
    words = [t.get_text() for t in fig.findobj(M.Text)]
    assert words.count("Largest change of a five-seed\ncell mean (points)") == 1


def test_r27_integers_round_half_up():
    t = texts(real_fig())
    assert t["val|forgiveness.steps|pas"] == "18.8"                  # ROTOR: survival v3, the low end of the range (20.5 before; one decimal since r40)
    assert t["val|wallclock.steps_per_s|cf|ppo"] == "351"            # ROTOR: per rotor (311 before); half-up is the next line
    assert M.rnd(320.5, 0) == "321"
    assert M.rnd(0.125, 2) == "0.13" and M.rnd(2.5, 0) == "3" and M.rnd(9.96, 1) == "10.0"
    assert M.pts(9.96) == "10" and M.pts(9.94) == "9.9" and M.pts(0.0) == "0.0"


def test_r27_ratio_below_ten_has_one_decimal():
    t = texts(real_fig())
    # ROTOR: PPO ratios against the IL-R median (gpb 6.5x, pas 9.6x, cf 16x before); the TD3 ratios are pending (their fastest spans a
    # pending cell; gpb 4.9x, fm 3.7x before)
    assert t["val|wallclock.ratio_to_fastest|gpb|ppo"] == "3.6x" and t["val|wallclock.ratio_to_fastest|gpb|td3"] == "--"
    assert t["val|wallclock.ratio_to_fastest|fm|td3"] == "--" and t["val|wallclock.ratio_to_fastest|pas|ppo"] == "5.3x"
    assert t["val|wallclock.ratio_to_fastest|cf|ppo"] == "8.0x"


def test_r27_event_label_is_short():
    words = {t.get_text() for t in real_fig().findobj(M.Text)}
    assert "event" in words and "event cam." not in words


def test_r27_forgiveness_footnote_on_projectairsim_only():
    fig = real_fig()
    notes = {a.get_gid(): a.get_text() for a in fig.findobj(M.Text) if (a.get_gid() or "").startswith("note|")}
    assert notes == {"note|forgiveness.steps|pas": "a"}          # the r40 b mark left in r41 (pas TD3 harmonized side: seeds 1-5)
    r, _, _, n = M.read_figure(fig)
    assert n == {"forgiveness.steps|pas": "a"}
    fake_r = copy.deepcopy(REAL)
    assert M.check_figure(fig, fake_r) == []
    # a figure without the note no longer matches a rubric that asks for it, and the reverse
    saved = dict(M.FORGIVENESS_NOTE)
    try:
        M.FORGIVENESS_NOTE.clear()
        assert any("footnote" in b for b in M.check_figure(fig, REAL))
    finally:
        M.FORGIVENESS_NOTE.update(saved)


# ----------------------------------------------------------------------------------------------- r40 (2026-10-29)
def test_r40_attained_is_ppo_only_and_the_header_says_so():
    fig = real_fig()
    gids = {a.get_gid() for a in fig.findobj() if a.get_gid()}
    assert not any(g.startswith(("cell|coverage|", "dash|coverage|", "val|coverage|")) and g.endswith("|td3") for g in gids)
    assert sum(g.startswith("val|coverage|") and g.endswith("|ppo") for g in gids) == 5
    words = {t.get_text() for t in fig.findobj(M.Text)}
    assert "Attained of 8*\n(reliable), PPO" in words and "Attained of 8\n(reliable), PPO" not in words and "Attained of 8\n(reliable)" not in words


def test_r41_lever_header_and_no_lever_mark():
    """r40 marked ProjectAirSim's TD3 reward value "b" (a one-seed harmonized-reward baseline); the 2026-10-30 fold gave that baseline
    seeds 1-5, so no lever cell is marked and the value is unchanged (the harmonized side completes no course on any seed)."""
    fig = real_fig()
    words = {t.get_text() for t in fig.findobj(M.Text)}
    assert "Reward and\ntermination" in words and "Reward\nform" not in words
    notes = {a.get_gid(): a.get_text() for a in fig.findobj(M.Text) if (a.get_gid() or "").startswith("note|protocol_sensitivity")}
    assert notes == {} and M.REWARD_NOTE == {}
    assert texts(fig)["val|protocol_sensitivity.reward|pas|td3"] == "78"


def test_r40_forgiveness_prints_one_decimal_on_every_stack():
    t = texts(real_fig())
    got = {s: t[f"val|forgiveness.steps|{s}"] for s in M.STACKS}
    # ROTOR (survival v3, the low end of each stack's range): was gpb 16.8, cf 42.2, fm 19.2, il 13.3, pas 20.5
    assert got == {"gpb": "20.1", "cf": "20.1", "fm": "19.2", "il": "20.9", "pas": "18.8"}


def test_r40_check_catches_each_regression():
    fig = real_fig()
    assert M.check_figure(fig, REAL) == []
    # a TD3 attained column drawn again (a rubric-side change cannot hide it: the check reads the artists)
    saved = M.PANELS[0][0]
    try:
        M.PANELS[0][0] = M.group("Attained of 8*\n(reliable), PPO", M.pair("coverage", "cov", 0.40, fmt=M.fmt_cov), "Outcomes")
        assert any("TD3 is drawn in the attained counts" in b for b in M.check_figure(M.build(REAL), REAL))
    finally:
        M.PANELS[0][0] = saved
    # the r40 b mark drawn again (r41: no lever cell carries a mark)
    saved_n = dict(M.REWARD_NOTE)
    try:
        M.REWARD_NOTE[("pas", "td3")] = "b"
        assert any("unexpected footnote mark 'b'" in b for b in M.check_figure(M.build(REAL), REAL))
    finally:
        M.REWARD_NOTE.clear()
        M.REWARD_NOTE.update(saved_n)
    # forgiveness rounded to a whole number again
    wrong = copy.deepcopy(REAL)
    wrong["factors"]["forgiveness"]["values"]["pas"]["steps"] = 20.4
    assert any("forgiveness pas" in b and "'20.4'" in b for b in M.check_figure(fig, wrong))


def test_r27_docstring_is_current():
    d = M.__doc__
    assert "four stacked panels" in d and "five stacked panels" not in d and "(e)" not in d
    assert "physics-lever column" not in d and "physics lever" not in d.split("Cell grammar")[0]


def test_fix_round_figure_size_and_lettering():
    import io, re
    fig = real_fig()
    assert L.figure_problems(fig, M.NAME) == []
    assert min(t.get_fontsize() for t in fig.findobj(M.Text) if t.get_text().strip()) >= 8.0
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight")
    h = float(re.search(rb"/MediaBox\s*\[\s*0\s+0\s+[\d.]+\s+([\d.]+)", buf.getvalue()).group(1))
    assert h <= 0.62 * 700        # about 0.6 of the text block (about 700 pt tall)


def test_task4_isaaclab_only_column_is_hyphenated_and_labelled_ppo():
    fig = real_fig()
    words = [t.get_text() for t in fig.findobj(M.Text)]
    assert "IsaacLab-only\nlevers\n(lib / rec)" in words
    assert "IsaacLab\nonly levers\n(lib / rec)" not in words
    col = [c for p in M.PANELS for g in p for c in g["cols"] if c.item == "library_recipe"]
    assert len(col) == 1 and col[0].sub == "PPO"


def test_f18_attained_header_carries_the_scenario_asterisk_and_check_requires_it():
    fig = real_fig()
    heads = [t.get_text() for t in fig.findobj(M.Text) if t.get_text().startswith("Attained of 8")]
    assert heads == ["Attained of 8*\n(reliable), PPO"]
    assert M.check_figure(fig, REAL) == []
    saved = M.PANELS[0][0]
    try:
        M.PANELS[0][0] = M.group("Attained of 8\n(reliable), PPO", saved["cols"], "Outcomes")        # the header without the asterisk
        assert any("header" in b and "Attained" in b for b in M.check_figure(M.build(REAL), REAL))
    finally:
        M.PANELS[0][0] = saved
