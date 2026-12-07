"""plot_v6_scenarios_3d: the 3-D alternative draws the same SPEC as the 2-D schematic (it imports it), --check reads the geometry back from the
artists and notices when a gate, checkpoint, cylinder, start marker or height moves. No result data is read; the figure is rebuilt in memory."""
import io
import os
import re
import sys

import numpy as np
import pytest
from matplotlib.colors import to_rgba

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import plot_v6_scenarios as P  # noqa: E402
import plot_v6_scenarios_3d as M  # noqa: E402

L = M.L


@pytest.fixture()
def fig():
    f = M.build()
    yield f
    M.plt.close(f)


def _art(fig, sc, gid):
    ax = next(a for a in fig.axes if a.get_gid() == sc)
    for a in list(ax.lines) + list(ax.collections):
        if a.get_gid() == gid:
            return a
    raise KeyError(gid)


def test_it_uses_the_spec_of_the_2d_figure():
    assert M.P is P and M.V is P.V and M.ORDER is P.ORDER


def test_check_passes_on_the_real_figure(fig):
    assert M.problems(fig) == []


def test_eight_equal_panels_with_the_data_aspect_and_a_start_marker_each(fig):
    assert [a.get_gid() for a in fig.axes] == P.ORDER and len(fig.axes) == 8
    p0 = fig.axes[0].get_position()
    for ax in fig.axes:
        assert ax.get_position().width == pytest.approx(p0.width) and ax.get_position().height == pytest.approx(p0.height)
        span = np.array([np.diff(ax.get_xlim())[0], np.diff(ax.get_ylim())[0], np.diff(ax.get_zlim())[0]])
        ba = np.array(ax.get_box_aspect())
        assert ba / ba.max() == pytest.approx(span / span.max())
        starts = [a for a in ax.lines if a.get_gid() == "start"]
        assert len(starts) == 1 and starts[0].get_marker() == "^"
        assert [float(v[0]) for v in starts[0].get_data_3d()] == [0.0, 0.0, 0.5]


def test_solids_round_trip_from_the_artists(fig):
    R = M.read_back(fig)
    for sc in ("S4", "S6"):
        for i, (x, y) in enumerate(P.V("S4.gates_xy")):
            bx, by, bz = M.bbox(R[sc][f"gate:{i}"][1])
            assert bx == pytest.approx((x - 0.6, x + 0.6)) and by == pytest.approx((y, y)) and bz == pytest.approx((-0.1, 1.1))
    for i, (x, y, z) in enumerate(P.V("S7.checkpoints_xyz")):
        bx, by, bz = M.bbox(R["S7"][f"cp:{i}"][1])
        assert (bx, by, bz) == tuple(pytest.approx(v) for v in ((x - .6, x + .6), (y - .6, y + .6), (z - .6, z + .6)))
    want = {"column": (0.0, 4.0), "stump": (0.0, 1.2), "bar": (2.5, 4.5)}
    for i, (x, y, r, kind) in enumerate(P.V("S7.obstacles")):
        cx, cy, rr, bz = M.cylinder_geometry(R["S7"][f"obs:{i}:{kind}"][1])
        assert (cx, cy, rr) == pytest.approx((x, y, r)) and bz == pytest.approx(want[kind])
    for sc in ("S5", "S6"):
        cyl = [v for k, v in R[sc].items() if k.startswith("obs:")]
        assert len(cyl) == P.V(f"{sc}.n_obstacles") and all(M.cylinder_geometry(v[1])[3] == pytest.approx((0.0, 6.0)) for v in cyl)
    assert R["S3"]["path"][3] == pytest.approx(np.full(401, 1.0))
    assert [R["S1"]["goal"][k][0] for k in (1, 2, 3)] == [4.0, 4.5, 3.0]
    assert M.bbox(R["S2"]["region"][1])[2] == pytest.approx((1.0, 3.5))
    assert M.bbox(R["S8"]["region"][1])[2] == pytest.approx((0.5, 2.5))
    assert np.abs(R["S8"]["wall"][1]).max() == 5.0 and R["S8"]["wall"][3] == pytest.approx(np.zeros(5))


def test_check_notices_a_moved_gate_and_a_changed_gate_height(fig):
    g = _art(fig, "S4", "gate:1")
    g.set_verts([[(x + 0.3, y, z) for x, y, z in np.asarray(g._faces[0])]])
    h = _art(fig, "S6", "gate:2")
    h.set_verts([[(x, y, z + 0.2) for x, y, z in np.asarray(h._faces[0])]])
    bad = M.problems(fig)
    assert any("S4: gate 2" in b for b in bad) and any("S6: gate 3" in b for b in bad)


def test_check_notices_a_moved_checkpoint_sphere_and_a_wrong_obstacle_height(fig):
    c = _art(fig, "S7", "cp:2")
    c.set_verts(np.asarray(c._faces) + np.array([0.0, 0.0, 0.3]))
    o = _art(fig, "S7", "obs:12:stump")
    o.set_verts(np.asarray(o._faces) * np.array([1.0, 1.0, 2.0]))
    bad = M.problems(fig)
    assert any("S7: checkpoint 3" in b for b in bad) and any("S7: obstacle 12 (stump)" in b for b in bad)


def test_check_notices_a_missing_start_a_moved_goal_and_a_resized_box(fig):
    _art(fig, "S3", "start").set_gid("x")
    _art(fig, "S1", "goal").set_data_3d([4.0], [4.5], [2.5])
    fig.axes[4].set_position([0.1, 0.1, 0.2, 0.2])
    bad = M.problems(fig)
    assert any("S3: start marker" in b for b in bad) and any("S1: goal" in b for b in bad) and any("S5: panel differs" in b for b in bad)


def test_check_follows_the_spec_dict_of_the_2d_figure(monkeypatch, fig):
    spec = dict(P.SPEC)
    spec["S7.stump_z"] = ((0.0, 1.0), "test")
    monkeypatch.setattr(P, "SPEC", spec)
    assert any("S7: obstacle 12 (stump)" in b for b in M.problems(fig))


def test_example_draws_are_those_of_the_2d_figure(fig):
    R = M.read_back(fig)
    for sc, ex in (("S5", P.example_s5()), ("S6", P.example_s6())):
        for i, (x, y, r) in enumerate(ex):
            assert M.cylinder_geometry(R[sc][f"obs:{i}"][1])[:3] == pytest.approx((x, y, r))


def test_lettering_is_8pt_and_the_saved_page_is_372pt_wide(fig):
    assert L.lettering_problems(fig) == []
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    w = float(re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)", buf.getvalue()).group(1))
    assert w == pytest.approx(372.0, abs=0.01)
    assert not [t for t in fig.findobj(M.plt.Text) if t.get_visible() and t.get_text().strip() and abs(t.get_fontsize() - 8) > 1e-6]


def test_every_cylinder_is_drawn_once_with_only_camera_facing_quads(fig):
    R = M.read_back(fig)
    n = 0
    for sc in ("S5", "S6", "S7"):
        for k, v in R[sc].items():
            if k.startswith("obs:"):
                cx, cy, _, _ = M.cylinder_geometry(v[1])
                quads = v[1].reshape(-1, 4, 3)
                assert len(quads) == 8
                assert all(np.dot(q[:, :2].mean(axis=0) - (cx, cy), M.CAM[:2]) > 0 for q in quads)
                n += 1
    assert n == 10 + 15 + 28                                   # S5 + S6 + S7 cylinders (S5 has 10, S6 has 15)
    assert not [k for sc in ("S5", "S6", "S7") for k in R[sc] if k.startswith("cap:") and R[sc][k][2] != 1]


def test_check_notices_a_cylinder_drawn_with_its_far_half_too(fig):
    c = _art(fig, "S5", "obs:0")
    cx, cy, r, (z0, z1) = M.cylinder_geometry(np.asarray(c._faces).reshape(-1, 3))
    th = np.linspace(0, 2 * np.pi, 17)
    quads = [[(cx + r * np.cos(a), cy + r * np.sin(a), z0), (cx + r * np.cos(a), cy + r * np.sin(a), z1),
              (cx + r * np.cos(b), cy + r * np.sin(b), z1), (cx + r * np.cos(b), cy + r * np.sin(b), z0)] for a, b in zip(th[:-1], th[1:])]
    c.set_verts(quads)                                          # all 16 quads: same radius and height, but a double layer
    assert any("S5: obs:0 is not drawn once" in b for b in M.problems(fig))


def test_check_notices_a_wrong_radius_on_a_culled_cylinder(fig):
    c = _art(fig, "S6", "obs:3")
    f = np.asarray(c._faces).reshape(-1, 3)
    cx, cy, _, _ = M.cylinder_geometry(f)
    c.set_verts((np.asarray(c._faces) - np.array([cx, cy, 0.0])) * np.array([1.3, 1.3, 1.0]) + np.array([cx, cy, 0.0]))
    assert any("S6: cylinder" in b for b in M.problems(fig))


def test_grid_step_is_the_scale_bar_and_the_legend_fits(fig, monkeypatch):
    assert M.GRID_STEP == M.SCALE_CUE
    x0, y0, x1, y1 = M.LEGEND_BOX[0]
    assert x0 >= 0 and x1 <= 372.0 and y1 <= M.LEGEND_PT
    monkeypatch.setitem(M.GRID_STEP, "S6", 4.0)
    assert any("S6: grid step" in b for b in M.problems(fig))
    monkeypatch.setattr(M, "LEGEND_BOX", [np.array([-5.0, 0.0, 380.0, 40.0])])
    assert any("legend" in b for b in M.problems(fig))


def _key(fig, text):
    leg = fig.legends[0]
    return next(h for h, t in zip(leg.legend_handles, leg.get_texts()) if t.get_text() == text)


def test_legend_keys_match_the_drawing(fig):
    """Ten keys, and each is what is drawn: ONE fixed-obstacle key (no column / stump / hanging bar / wall key; the S7 obstacles and the S8
    wall are one tone), the sampling region a dashed outline, the example cylinders pale, one key for the moving obstacles and their paths."""
    leg = fig.legends[0]
    keys = {t.get_text(): h for h, t in zip(leg.legend_handles, leg.get_texts()) if t.get_text().strip()}
    assert len(keys) == 10
    assert not {"column", "stump", "hanging bar", "wall", "obstacle motion"} & set(keys)
    assert all(not (getattr(h, "get_hatch", lambda: None)() or "") for h in keys.values())
    D = M.drawn_colours(fig)
    fixed = to_rgba(M.C_OBS_FIXED, M.A_FIXED)
    assert tuple(keys["fixed obstacle, wall"].get_facecolor()) == pytest.approx(fixed)
    assert all(tuple(v) == pytest.approx(fixed) for k, v in D["S7"].items() if k.startswith("obs:")) and len(
        [k for k in D["S7"] if k.startswith("obs:")]) == 28
    assert tuple(D["S8"]["wall"]) == pytest.approx(to_rgba(M.C_OBS_FIXED))
    assert any(to_rgba(g.get_color()) == pytest.approx(to_rgba(M.C_OBS_FIXED)) for g in leg.findobj(M.Line2D))
    assert keys["sampling region"].get_facecolor()[3] == 0.0 and keys["sampling region"]._unscaled_dash_pattern[1] is not None
    assert D["S2"]["region"][3] == 0.0
    ex = tuple(keys["example obstacle"].get_facecolor())
    assert ex == pytest.approx(to_rgba(M.C_OBS_EX, M.A_EX))
    assert ex == pytest.approx(tuple(D["S5"]["obs:0"]))
    mv = keys["moving obstacle"]
    assert to_rgba(mv.get_color()) == pytest.approx(to_rgba(M.C_MOVING))
    assert to_rgba(mv.get_color()) == pytest.approx(tuple(D["S8"]["path:0"]))
    assert to_rgba(mv.get_markerfacecolor()) == pytest.approx(tuple(D["S8"]["obs:0"]))
    assert to_rgba(mv.get_markerfacecolor()) == pytest.approx(to_rgba(M.C_MOVING, M.A_MOVING))
    assert not {to_rgba(c) for c in (M.C_OBS_FIXED, M.C_MOVING)} & {to_rgba(c) for c in L.STACK_COLOR.values()}


def test_example_cylinders_carry_two_untagged_silhouette_edges(fig):
    ax = next(a for a in fig.axes if a.get_gid() == "S5")
    sil = [ln for ln in ax.lines if not ln.get_gid() and len(set(np.round(ln.get_data_3d()[0], 9))) == 1 and len(set(np.round(ln.get_data_3d()[2], 9))) == 2
           and tuple(ln.get_data_3d()[2]) == (0.0, 6.0)]
    assert len(sil) == 2 * 10
    assert all(to_rgba(ln.get_color()) == pytest.approx(to_rgba(L.SCENE_REGION)) for ln in sil)


def test_check_notices_a_recoloured_fixed_obstacle(fig):
    _art(fig, "S7", "obs:5:column").set_facecolor(to_rgba("#CC0000", M.A_FIXED))
    assert any("fixed obstacle" in b for b in M.problems(fig))


def test_check_notices_a_recoloured_wall_a_moving_obstacle_and_a_filled_region(fig):
    _art(fig, "S8", "wall").set_color("#CC0000")
    _art(fig, "S8", "obs:3").set_facecolor(to_rgba(M.C_OBS_EX, M.A_MOVING))
    _art(fig, "S8", "path:2").set_color("#CC0000")
    _art(fig, "S2", "region").set_facecolor(to_rgba(M.C_REGION, 0.14))
    bad = M.problems(fig)
    assert any("S8: the wall" in b for b in bad) and any("S8: a moving obstacle is" in b for b in bad)
    assert any("path is not" in b for b in bad) and any("S2: the sampling region is filled" in b for b in bad)


def test_check_notices_a_key_that_disagrees_with_its_drawing(fig):
    _key(fig, "example obstacle").set_facecolor(to_rgba("#CC0000", M.A_EX))
    _key(fig, "moving obstacle").set_markerfacecolor("#CC0000")
    _key(fig, "fixed obstacle, wall").set_facecolor(to_rgba("#CC0000", M.A_FIXED))
    bad = M.problems(fig)
    assert any("legend key 'example obstacle'" in b for b in bad) and any("legend key 'moving obstacle'" in b for b in bad)
    assert any("legend key 'fixed obstacle, wall' differs" in b for b in bad)


def test_check_notices_a_key_that_returns_to_the_old_per_kind_keys(fig):
    fig.legends[0].get_texts()[0].set_text("column")
    assert any("legend keys" in b for b in M.problems(fig))


def test_s7_checkpoint_numbers_are_inside_their_spheres(fig):
    ax = next(a for a in fig.axes if a.get_gid() == "S7")
    nums = {t.get_text(): t for t in ax.texts if t.get_text() in "12345"}
    assert sorted(nums) == ["1", "2", "3", "4", "5"]
    for i, (x, y, z) in enumerate(P.V("S7.checkpoints_xyz")):
        t = nums[str(i + 1)]
        assert t.get_position_3d() == pytest.approx((x, y, z)) and t.get_va() == "center"      # at the sphere's centre, not above it over the columns behind


def test_gate_numbers_carry_a_solid_white_halo(fig):
    for sc in ("S4", "S6"):
        ax = next(a for a in fig.axes if a.get_gid() == sc)
        nums = [t for t in ax.texts if t.get_text() in "1234"]
        assert len(nums) == 4
        for t in nums:
            pe = t.get_path_effects()[0]
            assert pe._gc["foreground"] == "white" and pe._gc["linewidth"] >= 2.5 and pe._gc.get("alpha", 1.0) == 1.0


def test_scale_labels_stand_right_of_their_bars_clear_of_the_start_marker(fig):
    for ax in fig.axes:
        bar = next(a for a in ax.lines if a.get_gid() == "scale")
        t = next(t for t in ax.texts if t.get_text().strip().endswith(" m"))
        assert t.get_ha() == "left" and t.get_position_3d()[0] == pytest.approx(max(bar.get_data_3d()[0]))


def test_fixed_obstacle_key_is_a_cylinder_icon_and_a_wall_line(fig):
    leg = fig.legends[0]
    assert any(isinstance(h, M.Rectangle) for h in leg.findobj(M.Rectangle)) and sum(isinstance(e, M.Ellipse) for e in leg.findobj(M.Ellipse)) >= 2
