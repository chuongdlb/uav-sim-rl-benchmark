"""plot_v6_scenarios: the 16-panel schematic (top and side view of eight scenarios) draws exactly the SPEC coordinates and heights, each SPEC
entry is traceable to the cited source, and --check notices when a drawn coordinate moves. No result data is read; the figure is rebuilt in
memory and nothing is written."""
import os
import re
import sys

import numpy as np
import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_scenarios as M  # noqa: E402

ROOT = L.ROOT


@pytest.fixture()
def fig():
    f = M.build()
    yield f
    M.plt.close(f)


def lines_of(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return fh.read().split("\n")


def test_check_passes_on_the_real_figure(fig):
    assert M.problems(fig) == []


def test_sixteen_equal_square_panels_each_with_a_start_marker(fig):
    assert [a.get_gid() for a in fig.axes] == M.panel_ids() and len(fig.axes) == 16
    pos0 = fig.axes[0].get_position()
    for ax in fig.axes:
        assert ax.get_position().width == pytest.approx(pos0.width) and ax.get_position().height == pytest.approx(pos0.height)
        assert ax.get_aspect() == 1.0 and ax.get_adjustable() == "datalim"
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        assert x1 - x0 == pytest.approx(y1 - y0)
        marks = [ln for ln in ax.lines if ln.get_gid() == "start"]
        assert len(marks) == 1, ax.get_gid()
        assert marks[0].get_marker() == "^"
        top = not ax.get_gid().endswith(".side")
        want = (M.V("start_xy")[0], M.V("start_xy")[1]) if top else (M.V("start_xy")[1], M.V("start_z"))
        assert (marks[0].get_xdata()[0], marks[0].get_ydata()[0]) == want


def test_titles_only_on_the_top_views(fig):
    for ax in fig.axes:
        assert bool(ax.get_title(loc="left")) == (not ax.get_gid().endswith(".side")), ax.get_gid()


def test_top_and_side_of_a_scenario_share_scale(fig):
    ids = M.panel_ids()
    for sc in M.ORDER:
        t, s = fig.axes[ids.index(sc)], fig.axes[ids.index(sc + ".side")]
        assert t.get_ylim() == pytest.approx(s.get_xlim())
        assert np.diff(t.get_ylim())[0] == pytest.approx(np.diff(s.get_ylim())[0])


def test_coordinates_round_trip_from_the_artists(fig):
    R = M.read_back(fig)
    for i, (x, y) in enumerate(M.V("S4.gates_xy")):
        for sc in ("S4", "S6"):
            g = R[sc][f"gate:{i}"]
            assert (g[0].mean(), g[1].mean()) == pytest.approx((x, y)) and g[0].max() - g[0].min() == pytest.approx(1.2)
    for i, (x, y, z) in enumerate(M.V("S7.checkpoints_xyz")):
        assert R["S7"][f"cp:{i}"][1] == pytest.approx((x, y)) and R["S7"][f"cp:{i}"][2] == pytest.approx(0.6)
    assert R["S1"]["goal"][0][0] == 4.0 and R["S1"]["goal"][1][0] == 4.5
    assert R["S5"]["goal"][0][0] == 4.0 and R["S5"]["goal"][1][0] == 4.5
    for pid, n in (("S7", 28), ("S5", 10), ("S6", 15), ("S8", 10), ("S7.side", 28), ("S5.side", 10), ("S6.side", 15), ("S8.side", 10)):
        assert sum(k.startswith("obs:") for k in R[pid]) == n, pid
    p = R["S3"]["path"]
    assert p[0].max() == pytest.approx(2.0, abs=1e-3) and p[1].max() == pytest.approx(1.5, abs=2e-2)


def test_heights_round_trip_from_the_side_views(fig):
    R = M.read_back(fig)
    assert (R["S1.side"]["goal"][0][0], R["S1.side"]["goal"][1][0]) == (4.5, 3.0)
    assert (R["S5.side"]["goal"][0][0], R["S5.side"]["goal"][1][0]) == (4.5, 3.0)
    assert R["S2.side"]["region"][1] == pytest.approx((1.0, 5.0)) and R["S2.side"]["region"][2] == pytest.approx((1.0, 3.5))
    assert R["S3.side"]["path"][1] == pytest.approx(np.full(401, 1.0))
    for sc in ("S4", "S6"):
        for i, (x, y) in enumerate(M.V("S4.gates_xy")):
            g = R[sc + ".side"][f"gate:{i}"]
            assert g[0] == pytest.approx([y, y]) and g[1] == pytest.approx([-0.1, 1.1])
    for sc in ("S5", "S6"):
        for k, v in R[sc + ".side"].items():
            if k.startswith("obs:"):
                assert v[2] == pytest.approx((0.0, 6.0))
    for i, (x, y, z) in enumerate(M.V("S7.checkpoints_xyz")):
        assert R["S7.side"][f"cp:{i}"][1] == pytest.approx((y, z))
    want = {"column": (0.0, 4.0), "stump": (0.0, 1.2), "bar": (2.5, 4.5)}
    for i, (x, y, r, kind) in enumerate(M.V("S7.obstacles")):
        v = R["S7.side"][f"obs:{i}:{kind}"]
        assert v[1] == pytest.approx((y - r, y + r)) and v[2] == pytest.approx(want[kind])
    assert R["S8.side"]["region"][2] == pytest.approx((0.5, 2.5))
    assert all(1.0 <= v[1][1] <= 3.0 for k, v in R["S8.side"].items() if k.startswith("obs:"))


def test_heights_are_drawn_not_written(fig):
    for ax in fig.axes:
        for t in ax.texts:
            assert not re.search(r"\bm$|^z\b", t.get_text()), (ax.get_gid(), t.get_text())


def _find(fig, pid, gid):
    ax = next(a for a in fig.axes if a.get_gid() == pid)
    for art in list(ax.lines) + list(ax.patches):
        if art.get_gid() == gid:
            return art
    raise KeyError(gid)


def test_check_notices_a_moved_gate(fig):
    g = _find(fig, "S4", "gate:2")
    g.set_xdata(np.asarray(g.get_xdata()) + 0.3)
    assert any("S4: gate 3" in b for b in M.problems(fig))


def test_check_notices_a_moved_side_view_height(fig):
    g = _find(fig, "S4.side", "gate:1")
    g.set_ydata(np.asarray(g.get_ydata()) + 0.2)
    _find(fig, "S7.side", "cp:3").center = (8.5, 2.0)
    _find(fig, "S1.side", "goal").set_ydata([2.5])
    bad = M.problems(fig)
    assert any("S4.side: gate 2" in b for b in bad) and any("S7.side: checkpoint 4" in b for b in bad)
    assert any("S1.side: goal" in b for b in bad)


def test_check_notices_a_changed_obstacle_extent_and_a_wrong_box(fig):
    _find(fig, "S7.side", "obs:12:stump").set_height(2.0)
    fig.axes[5].set_position([0.3, 0.3, 0.2, 0.2])
    bad = M.problems(fig)
    assert any("S7.side: obstacle 12 (stump)" in b for b in bad) and any("box differs" in b for b in bad)


def test_check_notices_a_moved_checkpoint_and_a_missing_start(fig):
    _find(fig, "S7", "cp:1").center = (-1.0, 4.5)
    _find(fig, "S2.side", "start").set_gid("not_the_start")
    bad = M.problems(fig)
    assert any("S7: checkpoint 2" in b for b in bad) and any("S2.side: start marker" in b for b in bad)


def test_check_notices_an_example_obstacle_inside_the_keep_out(fig):
    _find(fig, "S5", "obs:0").center = (0.3, 0.2)
    assert any("S5" in b and "keep-out" in b for b in M.problems(fig))


def test_check_notices_a_height_written_as_text(fig):
    fig.axes[0].text(1, 1, "3 m")
    assert any("height written as text" in b for b in M.problems(fig))


def test_check_follows_the_spec_dict(monkeypatch, fig):
    spec = dict(M.SPEC)
    spec["S1.goal_xy"] = ((4.0, 4.6), "test")
    monkeypatch.setattr(M, "SPEC", spec)
    assert any("S1: goal" in b for b in M.problems(fig))
    spec = dict(M.SPEC)
    spec["S1.goal_z"] = (3.5, "test")
    monkeypatch.setattr(M, "SPEC", spec)
    assert any("S1.side: goal" in b for b in M.problems(fig))


def test_lettering_is_one_8pt_size_and_prints_inside_8_to_12pt_at_full_width(fig):
    assert M.L.include_width(M.NAME) == 372.0
    assert L.lettering_problems(fig) == []
    assert L.printed_size_problems(fig, M.NAME) == []
    assert fig._suptitle is None


# The supplement is cited by anchor, not by line number: a tag names the one supplement line that starts with / contains the
# anchor phrase. ("in": the phrase occurs in the line; "row": the line starts with it.) Line numbers move whenever a figure or a
# table is inserted into the supplement; the anchors do not.
SUP_ANCHORS = {
    "canon": ("in", r"\paragraph{Canonical geometry.}"),
    "spec123": ("in", r"\paragraph{Scenario specifications.} \textbf{S1 (waypoint)}"),
    "spec4": ("in", r"\textbf{S4 (gates)}"),
    "spec5": ("in", r"\textbf{S5 (obstacles)}"),
    "spec6": ("in", r"\textbf{S6 (obstacle gates)}"),
    "spec7": ("in", r"\textbf{S7 (maze)}"),
    "spec8": ("in", r"\textbf{S8 (pursuit)}"),
    "geom1": ("row", r"S1 & fixed goal $("),
    "geom2": ("row", r"S2 & per-episode goal"),
    "geom3": ("row", r"S3 & figure-8"),
    "geom4": ("row", r"S4 & gates"),
    "geom5": ("row", r"S5 & fixed goal $("),
    "geom6": ("row", r"S6 & S4 gate sequence"),
    "geom7": ("row", r"S7 & checkpoints"),
    "geom8": ("row", r"S8 & moving target: start"),
    "resid5": ("row", r"S5 obstacles &"),
    "resid6": ("row", r"S6 obstacles &"),
    "resid7": ("row", r"S7 obstacles &"),
    "resid8": ("row", r"S8 obstacles &"),
    "target8": ("row", r"S8 target &"),
    "cross4": ("row", r"S4 gate passed &"),
}


def anchored(tag):
    """The one supplement line the tag names (asserts there is exactly one)."""
    kind, phrase = SUP_ANCHORS[tag]
    hits = [ln for ln in lines_of(M.SUP) if (phrase in ln if kind == "in" else ln.startswith(phrase))]
    assert len(hits) == 1, (tag, len(hits))
    return hits[0]


def test_every_spec_entry_names_a_file_and_a_place():
    cited = set()
    for k, (_, src) in M.SPEC.items():
        assert re.search(r"[\w./]+\.(tex|md|py):\d+", src) or re.search(r"supplementary\.tex\[\w+\]", src), k
        cited.update(re.findall(r"\[([a-z]+\d*)\]", src))
        assert not re.search(r"supplementary\.tex:\d", src), (k, "the supplement is cited by anchor tag, not by line number")
    assert cited, "no supplement tag cited"
    assert cited <= set(SUP_ANCHORS), cited - set(SUP_ANCHORS)
    assert set(SUP_ANCHORS) <= cited, set(SUP_ANCHORS) - cited      # every anchor is used by some entry
    for tag in SUP_ANCHORS:
        anchored(tag)


def test_spec_numbers_appear_on_the_cited_supplement_lines():
    assert "(0,0,0.5)" in anchored("canon")
    spec = anchored("spec123")
    assert "(4.0, 4.5, 3.0)" in spec and "(4.0, 4.5, 3.0)" in anchored("spec5")
    assert "x, y \\in [1, 5]" in spec and "z \\in [1, 3.5]" in spec
    assert "2\\sin\\Omega t" in spec and "1.5\\sin 2\\Omega t" in spec and "z = 1.0" in spec
    for x, y in M.V("S4.gates_xy"):
        assert f"({x}, {y}, 0.5)" in anchored("spec4"), (x, y)
    for x, y, z in M.V("S7.checkpoints_xyz"):
        assert f"({x}, {y}, {z})" in anchored("spec7"), (x, y, z)
    assert "$[-3, 3]^2$" in anchored("spec5") and "0.8\\,m clear" in anchored("spec5")
    assert "1.0\\,m clear" in anchored("spec6") and "15 cylindrical" in anchored("spec6")
    assert "x\\sim U(-4,4)$, $y\\sim U(-1,10)$" in anchored("geom6")
    assert "U(-3,3)^2$" in anchored("geom8") and "bounces at $\\pm5$" in anchored("geom8")
    assert "radius $U(0.3,0.6)$" in anchored("resid5") and "radius $U(0.2,0.4)$" in anchored("resid6")
    assert "amplitude $U(0.5,2)$" in anchored("resid8") and "radius $U(0.8,2.5)$" in anchored("resid8")


def test_height_sources_say_what_the_spec_draws():
    assert "$1.2 \\times 1.2$\\,m gates" in anchored("spec4") and M.V("S4.gate_height") == 1.2
    assert "|\\Delta z|<0.6$" in anchored("cross4") and M.V("S4.gate_z") == 0.5
    assert "6\\,m tall" in anchored("resid5") and "6\\,m tall" in anchored("resid6") and M.V("S5.cylinder_z") == (0.0, 6.0)
    r7 = anchored("resid7")
    assert "columns $z\\in[0,4]$, stumps $[0,1.2]$, bars $[2.5,4.5]$" in r7
    assert (M.V("S7.column_z"), M.V("S7.stump_z"), M.V("S7.bar_z")) == ((0.0, 4.0), (0.0, 1.2), (2.5, 4.5))
    assert "stumps $z<1.2$, bars $z>2.5$" in r7
    assert "altitude $U(0.5,2.5)$" in anchored("target8") and M.V("S8.target_z_range") == (0.5, 2.5)
    assert "$z\\sim U(1,3)$" in anchored("resid8") and M.V("S8.obstacle_z_range") == (1.0, 3.0)
    maze = lines_of(M.MAZE)
    assert "full height 0" in maze[5] and "0" in maze[5] and "0\u20131.2 m" in maze[6] and "2.5\u20134.5 m" in maze[7]
    gr = lines_of("crazyflow_envs/obstacle_gate_racing.py")
    assert "GATE_HEIGHT_HALF = 0.6" in gr[238]
    assert "infinite vertical pillars" in lines_of("crazyflow_envs/obstacle_nav.py")[4]


def test_s7_obstacles_equal_the_source_file():
    txt = "\n".join(lines_of(M.MAZE)[55:88])
    kinds = {"tall": "column", "stump": "stump", "hanging": "bar"}
    src = tuple((float(a), float(b), float(r), kinds[t]) for a, b, r, t in
                re.findall(r"\(\s*(-?[\d.]+),\s*(-?[\d.]+),\s*([\d.]+),\s*\"(\w+)\"\)", txt))
    assert len(src) == 28 and src == M.V("S7.obstacles")
    cp = re.findall(r"np\.array\(\[(-?[\d.]+),\s*(-?[\d.]+),\s*(-?[\d.]+)\]\)", "\n".join(lines_of(M.MAZE)[41:48]))
    assert tuple(tuple(map(float, c)) for c in cp) == M.V("S7.checkpoints_xyz")


def test_example_draws_are_deterministic():
    assert M.example_s5() == M.example_s5() and M.example_s6() == M.example_s6() and M.example_s2() == M.example_s2()
