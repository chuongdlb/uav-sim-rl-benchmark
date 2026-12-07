"""Every figure script passes its own --check, F1 fails when an input drifts from the table, F2 never shows S8."""
import csv
import os
import shutil
import subprocess
import sys

import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402

SCRIPTS = ["plot_v6_matrix.py", "plot_v6_gap.py", "plot_v6_course.py", "plot_v6_cost.py", "plot_v6_library.py",
           "plot_v6_curves_seeds.py"]


def run(script, *args, env=None):
    e = dict(os.environ, **(env or {}))
    return subprocess.run([sys.executable, os.path.join(EXP, script), *args], capture_output=True, text=True, env=e)


# r73h: the cost figure's overlapping label was moved (OFFS) and the course figure is checked against internal_supp.tex and the
# earlier-reward course arms, so no --check run is expected to fail any more.
# ROTOR (maintainer 2026-11-28, item 7): the course and cost figures are retired from the paper by the rotor restructure and left as they
# are; their checks and rendering tests are expected-pending (strict: an unexpected pass is reported)
RETIRED_COURSE = ("retired figure (maintainer 2026-11-28): plot_v6_course is no longer in the paper after the rotor restructure; "
                  "left unrebuilt, its check against the earlier rows is expected to fail")
RETIRED_COST = ("retired figure (maintainer 2026-11-28): plot_v6_cost is no longer in the paper after the rotor restructure; "
                "left unrebuilt, its check against the earlier rows is expected to fail")
XFAIL_R73G = {"plot_v6_course.py": RETIRED_COURSE, "plot_v6_cost.py": RETIRED_COST}


def _script_param(script):
    if script in XFAIL_R73G:
        return pytest.param(script, marks=pytest.mark.xfail(strict=True, reason=XFAIL_R73G[script]))
    return script


@pytest.mark.parametrize("script", [_script_param(x) for x in SCRIPTS])
def test_script_check_passes(script):
    r = run(script, "--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_matrix_check_fails_when_an_input_drifts_from_the_table(tmp_path):
    shutil.copytree(L.IN, tmp_path / "in")
    p = tmp_path / "in" / "cells_per_seed.csv"
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        if (r["kind"], r["rule"], r["sim"], r["scenario"], r["algo"], r["seed"]) == ("harm", "final", "gpb", "S1", "ppo", "1"):
            r["head"] = "99.0"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    r = run("plot_v6_matrix.py", "--check", env={"FIG_IN": str(tmp_path / "in")})
    assert r.returncode == 1 and "gpb_S1_ppo/final" in r.stdout


def test_gap_figure_leaves_s8_off():
    import plot_v6_gap as G
    assert G.SC == ["S1", "S2", "S3"]                                   # r73g: S5 left with the task reward (completion headline)


def test_all_figures_use_the_matrix_stack_order():
    import plot_v6_cost as K
    assert [s for s, _ in L.SIMS] == ["gpb", "cf", "fm", "il", "pas"]
    assert list(K.__dict__["L"].STACK_COLOR) == ["gpb", "cf", "fm", "il", "pas"]


ROWS = r"""IsaacLab     & PPO & $0.27$  & $0.22$--$1.05$  & $5{,}126$ \\
Flightmare   & PPO & $0.73$  & $0.45$--$2.93$  & $1{,}913$ \\
gym-pybullet & PPO & $1.77$  & $1.06$--$5.68$  & $783$ \\
CrazyFlow    & PPO & $4.46$  & $2.87$--$9.27$  & $311$ \\
IsaacLab     & TD3 & $5.94$  & $4.35$--$14.04$  & $234$ \\
Flightmare   & TD3 & $21.82$  & $12.69$--$49.75$  & $64$ \\
gym-pybullet & TD3 & $29.36$  & $14.71$--$61.76$  & $47$ \\
CrazyFlow    & TD3 & $33.24$  & $27.57$--$56.56$  & $42$ \\
"""                                        # the task-matrix cohort of walltime_v6.py (r73g, 2026-11-11); IsaacLab PPO = the
#                                            shared-recipe control since M1 (2026-11-14; 0.29, 0.22-0.75, 4,748 before), as in supplementary.tex


def test_throughput_table_rows_match_walltime():
    import json
    import plot_v6_cost as K
    W = K.load()
    assert K.table_problems(W, ROWS) == []
    bad = K.table_problems(W, ROWS.replace("$5{,}126$", "$5{,}127$"))
    assert len(bad) == 1 and "IsaacLab PPO" in bad[0]
    assert "want 8" in K.table_problems(W, ROWS.splitlines()[0])[0]


@pytest.mark.xfail(strict=True, reason=RETIRED_COURSE)
def test_course_figure_is_three_subpanels_of_ten_rows_with_one_set_of_row_labels():
    import matplotlib.pyplot as plt
    import plot_v6_course as C
    M = C.means()
    fig = C.build(M)
    try:
        axes = fig.axes
        assert len(axes) == 3                                               # S4 | S6 | S7; the completion panel is gone
        texts = [t.get_text() for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text().strip()]
        assert not any(t.startswith(("(a)", "(b)", "(c)")) for t in texts)  # no panel letter
        assert not any("completion (%)" in t for t in texts)
        assert [ax.get_title() for ax in axes] == ["S4\nGates", "S6\nObstacle gates", "S7\nMaze"]       # regular weight, no qualifier
        rows = [f"{name} {al}" for al in ("PPO", "TD3") for name in ("gym-pybullet", "CrazyFlow", "Flightmare", "IsaacLab", "ProjectAirSim")]
        # stack first, then algorithm; pas TD3 since 2026-10-21
        for ax in axes:
            hollow = [c for c in ax.collections if tuple(c.get_facecolor()[0][:3]) == (1.0, 1.0, 1.0)]
            assert len(hollow) == 10 and len(ax.collections) == 20          # 10 rows: a harmonized and a course point each
            assert list(ax.get_xticks()) == [0, 50, 100]
            assert ax.get_xlabel() == ""                                    # the x label is shared, one text below
        assert [t.get_text() for t in axes[0].get_yticklabels()] == rows    # row labels on the first subpanel ...
        assert axes[0].yaxis.get_tick_params()["labelleft"]
        assert not any(ax.yaxis.get_tick_params()["labelleft"] for ax in axes[1:])   # ... and on no other
        assert sum(t == C.XLABEL for t in texts) == 1
        assert L.figure_problems(fig, C.NAME_FIG) == []
        # r73g (H9): the figure moved to the internal supplement, which includes it at 0.8 textwidth; main.tex and the supplement no longer name it
        internal = os.path.join(L.ROOT, "opendiscovery_ai", "internal_supp.tex")
        assert L.include_width(C.NAME_FIG, [internal]) == 0.8 * L.TEXTWIDTH_PT
        assert L.include_status(C.NAME_FIG)[2] is False                          # not in the default TEX_FILES (main.tex, supplementary.tex)
        assert len(C.lanes()[0]) == 30                                       # 3 scenarios x 10 rows (pas TD3 since 2026-10-21)
        legend = fig.legends[0]                                              # r68: one key, the reward rule; rows name stack and algorithm
        assert [t.get_text() for t in legend.get_texts()] == [C.LEGEND_LABEL] and "course reward" in C.LEGEND_LABEL
    finally:
        plt.close(fig)


@pytest.mark.xfail(strict=True, reason=RETIRED_COURSE)
def test_course_every_arrow_is_on_its_row_and_the_one_leftward_arrow_has_no_head():
    import plot_v6_course as C
    from matplotlib.patches import ArrowStyle
    from matplotlib.text import Annotation
    M = C.means()
    fig = C.build(M)
    try:
        assert C.arrow_problems(fig) == []
        arrows = [a for ax in fig.axes for a in ax.texts if isinstance(a, Annotation) and a.arrow_patch is not None]
        assert all(a.xy[1] == a.xyann[1] for a in arrows)                    # every arrow lies on its row
        left = [a for a in arrows if a.xy[0] < a.xyann[0]]
        assert len(left) == 1                                                # IsaacLab PPO on S4: harmonized 20.1 -> course 12.5
        a = left[0]
        assert abs(a.xyann[0] - 100 * M[("harm", "il", "S4", "ppo")]["prog"] / 4) < 1e-9
        assert abs(a.xy[0] - 100 * M[("course", "il", "S4", "ppo")]["prog"] / 4) < 1e-9
        assert isinstance(a.arrow_patch.get_arrowstyle(), ArrowStyle.Curve)  # "-": a plain join, no head
        assert C.pt_per_unit() * abs(a.xy[0] - a.xyann[0]) - C.R_HOLLOW - C.R_FILLED < C.HEAD_PT   # the reason it has none
        assert C.arrow_headless(20.1, 12.5) and not C.arrow_headless(0.0, 90.0)
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


@pytest.mark.xfail(strict=True, reason=RETIRED_COURSE)
def test_course_check_fails_when_a_short_arrow_would_hide_under_its_markers(monkeypatch):
    import matplotlib.pyplot as plt
    import plot_v6_course as C
    M = C.means()
    monkeypatch.setattr(C, "arrow_headless", lambda h, c: False)            # mutation: every arrow edge to edge with a head, short ones included
    fig = C.build(M)
    try:
        bad = C.arrow_problems(fig)
        assert len(bad) >= 1 and all("keeps its head" in b for b in bad)
    finally:
        plt.close(fig)


def test_course_check_fails_when_a_plotted_progress_drifts_from_the_table(tmp_path):
    shutil.copytree(L.IN, tmp_path / "in")
    p = tmp_path / "in" / "cells_per_seed.csv"
    rows = list(csv.DictReader(open(p)))
    hit = 0
    for r in rows:
        if (r["kind"], r["rule"], r["sim"], r["scenario"], r["algo"], r["seed"]) == ("course", "final", "gpb", "S4", "ppo", "1"):
            r["prog"] = str(float(r["prog"]) + 1.0)
            hit += 1
    assert hit == 1
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    r = run("plot_v6_course.py", "--check", env={"FIG_IN": str(tmp_path / "in")})
    assert r.returncode == 1 and "gpb_S4_ppo/course: figure progress" in r.stdout


@pytest.mark.xfail(strict=True, reason=RETIRED_COST)
def test_cost_panel_b_has_exactly_one_label_per_point_and_the_check_sees_a_missing_or_overlapping_one():
    import matplotlib.pyplot as plt
    import matplotlib.text
    import plot_v6_cost as K
    W = K.load()
    A = K.attainment(W)
    fig = K.build(W)
    try:
        bx = fig.axes[1]
        points = sum(len(c.get_offsets()) for c in bx.collections)
        labels = [t for t in fig.findobj(matplotlib.text.Annotation) if t.get_gid() == K.LABEL_GID]
        assert points == len(A) == 10 and len(labels) == 10                 # pas TD3 since 2026-10-21
        want = {f"{dict(L.SIMS)[s]} {a.upper()}" for s, a, *_ in A}
        assert {t.get_text() for t in labels} == want and len(want) == 10   # each point named once: stack and algorithm
        assert K.label_problems(fig, A) == []
        assert L.figure_problems(fig, K.NAME_FIG) == []
        assert K.label_problems(fig, A[:-1])                                # a label with no point is reported
        labels[0].set_gid(None)                                              # a point left without its label is reported
        assert K.label_problems(fig, A)
        labels[0].set_gid(K.LABEL_GID)
        labels[0].xyann = labels[1].xyann                                    # same offset, other point: reported
        labels[0].xy = labels[1].xy
        bad = K.label_problems(fig, A)
        assert any("overlap" in b or "covers" in b for b in bad)
    finally:
        plt.close(fig)


def test_scatter_stacks_differ_by_shape_algorithms_by_fill_and_far_cells_are_labelled():
    """r15 (journal rule: colour is never the only cue): five stack shapes, PPO filled / TD3 hollow, the cells more than 20 points from
    the diagonal labelled from the data, all 80 cells drawn, no pending cells."""
    import plot_v6_matrix as P
    C = L.cells()
    assert L.pending() == set()
    assert len(set(P.STACK_SHAPE.values())) == 5 and "s" not in P.STACK_SHAPE.values()
    assert len(P.scatter_points(C)) == 80
    assert sorted(t for t, _, _ in P.outliers(C)) == ["CF S5 TD3", "CF S8 TD3", "PA S5 TD3"]
    fig = P.build_scatter(C)
    ax = fig.axes[0]
    faces = [tuple(c.get_facecolor()[0][:3]) for c in ax.collections if len(c.get_offsets())]
    assert sum(f == (1.0, 1.0, 1.0) for f in faces) == 5 and len(faces) == 10          # five hollow (TD3) and five filled (PPO) groups
    assert P.scatter_problems(fig, C) == []
    assert {t.get_text() for t in ax.texts if (t.get_gid() or "").startswith("lab|")} == {"CF S5 TD3", "CF S8 TD3", "PA S5 TD3"}
    P.plt.close(fig)
