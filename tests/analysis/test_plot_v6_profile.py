"""plot_v6_profile.py: every plotted value follows the rubric (nothing typed), the six axes and their formulas, the IsaacLab script-recipe
markers, --check against the committed json, the lettering of the figure and the labels not colliding."""
import copy
import json
import math
import os
import sys

import matplotlib
import pytest

matplotlib.use("Agg")
EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_profile as P  # noqa: E402

R = json.load(open(P.RUBRIC, encoding="utf-8"))
V = P.values(R)


def test_axes_are_the_six_in_the_fixed_order():
    assert [a for a, _ in P.AXES] == ["learned", "reliable", "speed", "stability", "physics", "routes"]
    assert [lab.replace("\n", " ") for _, lab in P.AXES] == ["Tasks learned", "Tasks reliable", "Training speed", "Checkpoint stability",
                                                              "Physics modeled", "Deployment routes, documented"]
    assert P.STACKS == ["gpb", "cf", "fm", "il", "pas"]


def test_values_equal_their_definitions_computed_from_the_rubric():
    F = R["factors"]
    for s in P.STACKS:
        att, rel = F["coverage"]["values"][f"{s}|ppo"]
        h = F["wallclock"]["values"][f"{s}|ppo"]["median_h"]
        chk = F["protocol_sensitivity"]["raw"][f"{s}|ppo"]["checkpoint"]["max_abs"]
        v = V["stacks"][s]
        assert v["learned"] == att / 8 and v["reliable"] == rel / 8
        assert v["speed"] == pytest.approx(min(1, max(0, 1 - math.log(h / 0.25) / math.log(20))))
        assert v["stability"] == pytest.approx(1 - chk / 100)
        assert v["physics"] == sum(bool(F["completeness"]["values"][s][t]) for t in
                                   ["motor lag", "rotor dynamics", "drag", "gyroscopic (propeller)", "contact physics"]) / 5
        assert v["routes"] == sum(bool(F["hardware_path"]["values"][s][t]) for t in P.ROUTES) / 4
        assert all(0.0 <= x <= 1.0 for x in v.values())


def test_the_real_values_follow_the_new_attained_rule_and_the_reading_of_the_table():
    # ROTOR (2026-11-28): CrazyFlow per rotor (was .875, .5, .04, .82) and IL-R (was .5, .125, .97, .97); the rest unchanged
    want = {"gpb": (.875, .375, .35, .80, .6, .25), "cf": (.75, .5, .08, .80, .8, 0.0), "fm": (.75, .625, .64, .91, .4, .25),
            "il": (.5, .25, .77, .94, .4, .25), "pas": (.75, .5, .22, .80, .4, 1.0)}
    for s, w in want.items():
        got = [V["stacks"][s][a] for a, _ in P.AXES]
        assert got == pytest.approx(list(w), abs=0.006), (s, got)


def test_speed_is_one_at_a_quarter_hour_zero_at_five_hours_and_clipped():
    assert P.speed(0.25) == pytest.approx(1.0) and P.speed(5.0) == pytest.approx(0.0, abs=1e-12)
    assert P.speed(0.1) == 1.0 and P.speed(20.0) == 0.0
    assert P.speed(math.sqrt(0.25 * 5.0)) == pytest.approx(0.5)


def test_a_changed_rubric_moves_the_values_nothing_is_typed():
    R2 = copy.deepcopy(R)
    R2["factors"]["coverage"]["values"]["cf|ppo"] = [8, 4]
    R2["factors"]["wallclock"]["values"]["il|ppo"]["median_h"] = 0.25
    R2["factors"]["completeness"]["values"]["fm"]["drag"] = True
    R2["factors"]["hardware_path"]["values"]["cf"]["ROS 2"] = True
    R2["factors"]["protocol_sensitivity"]["raw"]["gpb|ppo"]["checkpoint"]["max_abs"] = 50.0
    V2 = P.values(R2)
    assert V2["stacks"]["cf"]["learned"] == 1.0 and V2["stacks"]["il"]["speed"] == pytest.approx(1.0)
    assert V2["stacks"]["fm"]["physics"] == 0.6 and V2["stacks"]["cf"]["routes"] == 0.25 and V2["stacks"]["gpb"]["stability"] == 0.5


def test_isaaclab_script_recipe_markers_are_read_from_the_rubric_and_equal_note_c():
    assert V["script_recipe"] == {"learned": 3 / 8, "reliable": 0.0}                          # note c of Table 5: 3 (0)
    assert V["inputs"]["il_script_recipe"] == {"attained": 3, "reliable": 0}
    R2 = copy.deepcopy(R)
    R2["factors"]["coverage"]["script_recipe"]["il|ppo"] = [5, 2]
    assert P.values(R2)["script_recipe"] == {"learned": 5 / 8, "reliable": 2 / 8}


def test_check_compares_against_the_committed_values_json(tmp_path, capsys):
    assert P.main(["--check"]) == 0
    d = json.load(open(P.VALUES, encoding="utf-8"))
    assert d == json.loads(json.dumps(P.rounded(V)))
    d["stacks"]["cf"]["learned"] = 1.0
    p = tmp_path / "v.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    assert P.main(["--check", "--values", str(p)]) == 1
    assert P.main(["--check", "--values", str(tmp_path / "missing.json")]) == 1


def test_print_lists_every_plotted_value(capsys):
    P.main(["--print", "--check"])
    out = capsys.readouterr().out
    for s in P.STACKS:
        assert P.NAMES[s] in out
    assert "script recipe" in out and out.count("inputs") >= 5


def test_the_figure_has_five_outlined_polygons_a_light_fill_and_two_hollow_markers():
    fig = P.build(V)
    ax = [a for a in fig.axes if a.name == "polar"][0]
    lines = [l for l in ax.get_lines() if len(l.get_xdata()) == 7]
    assert len(lines) == 5 and [l.get_color() for l in lines] == [L.STACK_COLOR[s] for s in P.STACKS]
    fills = [c for c in ax.patches if c.get_alpha() is not None]
    assert len(fills) == 5 and all(c.get_alpha() <= 0.08 for c in fills)
    hollow = [l for l in ax.get_lines() if len(l.get_xdata()) == 1]
    assert len(hollow) == 2 and [l.get_ydata()[0] for l in hollow] == [3 / 8, 0.0]
    assert tuple(ax.get_ylim()) == (0.0, 1.0) and [x for x in ax.get_yticks() if x > 0] == [0.5, 1.0]   # the tick at 0 is the centre
    matplotlib.pyplot.close(fig)


def test_lettering_is_8_pt_with_no_title_and_the_labels_and_legends_do_not_collide():
    fig = P.build(V)
    assert L.lettering_problems(fig) == []
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip() and t.get_window_extent(r).width > 0:
            boxes.append((t.get_text().replace("\n", " "), t.get_window_extent(r)))
    for i, (a, ba) in enumerate(boxes):
        for b, bb in boxes[i + 1:]:
            assert not ba.overlaps(bb), f"{a!r} overlaps {b!r}"
    W, H = fig.canvas.get_width_height()
    for name, bx in boxes:
        assert bx.x0 >= -1 and bx.y0 >= -1 and bx.x1 <= W + 1 and bx.y1 <= H + 1, f"{name!r} is cut off"
    matplotlib.pyplot.close(fig)


def test_the_written_figure_passes_the_print_size_check_and_the_files_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "FIGDIR", str(tmp_path))
    vp = tmp_path / "values.json"
    assert P.main(["--values", str(vp)]) == 0
    assert (tmp_path / "profile.pdf").stat().st_size > 1000 and (tmp_path / "profile.png").stat().st_size > 1000
    assert json.load(open(vp, encoding="utf-8")) == json.loads(json.dumps(P.rounded(V)))


def test_the_profile_figure_draws_energy_bars_without_dots_or_labels():
    """the PI 2026-11-28: a grey 0-1 track per factor row, filled to the value in the stack's colour; no dot, stem or value label; a 0 shows the
    track only; a pending value (None) a hatched empty track. Five panels, six rows each."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    import plot_v6_profile_dots as D
    fig = D.build(V)
    pats = [p for ax in fig.axes for p in ax.patches if isinstance(p, FancyBboxPatch)]
    gids = [p.get_gid() for p in pats]
    rows = [(s, a) for s in P.STACKS for a, _ in P.AXES]
    assert len(fig.axes) == 5 and sum(g.startswith("track|") for g in gids) == len(rows) == 30
    fills = {g.split("|", 1)[1] for g in gids if g.startswith("fill|")}
    assert fills == {f"{s}|{a}" for s, a in rows if V["stacks"][s][a] > 0}
    assert "cf|routes" not in fills and V["stacks"]["cf"]["routes"] == 0.0          # a zero is the grey track only
    for p in pats:
        if p.get_gid().startswith("fill|"):
            s, a = p.get_gid().split("|")[1:]
            assert abs(p.get_width() - V["stacks"][s][a]) < 1e-9
    assert not any(ln.get_marker() not in (None, "None", "") for ax in fig.axes for ln in ax.lines)      # no dots
    assert not any(t.get_text() for ax in fig.axes for t in ax.texts)                                    # no value labels
    assert fig._suptitle is None
    V2 = {"stacks": {s: dict(V["stacks"][s]) for s in P.STACKS}}
    V2["stacks"]["il"]["speed"] = None
    g2 = [p.get_gid() for ax in D.build(V2).axes for p in ax.patches]
    assert "pending|il|speed" in g2 and "track|il|speed" not in g2 and "fill|il|speed" not in g2
    plt.close("all")
