"""Tests for the shared figure grammar: palette distinguishability, loaders, and the figure-vs-table cross-check."""
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figlib_v6 as L  # noqa: E402


def test_cvd_distance_is_zero_for_identical_colours_and_large_for_black_white():
    assert L.cvd_min_delta_e(["#123456", "#123456"]) == pytest.approx(0.0, abs=1e-6)
    assert L.cvd_min_delta_e(["#000000", "#FFFFFF"]) > 90


def test_stack_palette_is_distinguishable_under_three_deficiencies():
    # Tableau 10: the closest pair (Flightmare teal, IsaacLab purple) is 10.6 under deuteranopia; the floor is
    # L.CVD_MIN_STACK = 8 (it was 15 for the Okabe-Ito palette); every row and legend also names the stack
    assert L.cvd_min_delta_e(list(L.STACK_COLOR.values())) >= L.CVD_MIN_STACK


def test_stack_palette_values_and_grammar():
    assert L.STACK_COLOR == {"gpb": "#4E79A7", "cf": "#F28E2B", "fm": "#76B7B2", "il": "#B07AA1", "pas": "#E15759"}
    assert L.HEAT_STOPS == [(0.0, "#FF3B30"), (0.5, "#FFCC00"), (1.0, "#34C759")]
    assert (L.GUIDE, L.STRIPE, L.FLOOR, L.KEY, L.NOT_RUN) == ("#E5E5EA", "#D1D1D6", "#C7C7CC", "#636366", "#E5E5EA")
    assert L.ALGO_MARKER == {"ppo": "o", "td3": "s"}
    assert L.il_step(0) == "#B07AA1" == L.LIB[0][3]                          # the matrix column is exactly the Tableau purple
    assert all(m != "s" for _, _, m, _ in L.LIB)                              # the square is TD3's
    scene = {L.SCENE_GATE, L.SCENE_CHECKPOINT, L.SCENE_GOAL, L.SCENE_OBSTACLE_FIXED, L.SCENE_OBSTACLE_EXAMPLE, L.SCENE_REGION,
             L.SCENE_MOVING, L.SCENE_FLOOR}
    assert not scene & set(L.STACK_COLOR.values())                            # no scene item uses a stack colour
    assert L.cvd_min_delta_e([L.SCENE_GOAL, L.SCENE_GATE, L.SCENE_CHECKPOINT, L.SCENE_OBSTACLE_FIXED, L.SCENE_MOVING]) >= 12
    assert (L.SCENE_OBSTACLE_FIXED, L.SCENE_MOVING) == ("#4A4A4F", "#6F8F72")


def test_legend_rows_pads_labels_row_major_like_the_handles():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig = plt.figure()
    hs = [Line2D([], [], color=c) for c in "rgbcm"]
    leg, nrows = L.legend_rows(fig, [hs], ncol=3, labels=[["a", "b", "c", "d", "e"]])
    assert nrows == 2
    assert [t.get_text() for t in leg.get_texts()] == ["a", "d", "b", "e", "c", " "]     # columns first: rows read a b c / d e
    plt.close(fig)


def test_scenario_names_have_one_source():
    assert [L.SCEN_NAME[s] for s in L.SCEN_NAME] == ["S1 Waypoint", "S2 Random waypoint", "S3 Figure-8", "S4 Gates", "S5 Obstacles",
                                                     "S6 Obstacle gates", "S7 Maze", "S8 Pursuit"]
    assert dict(L.SCEN)["S6"].endswith("completion, no contact") and dict(L.SCEN)["S7"].endswith("completion, no contact")
    assert dict(L.SCEN)["S4"].endswith("completion")


def test_library_purple_steps_are_distinguishable():
    assert L.cvd_min_delta_e([c for *_, c in L.LIB]) >= 12


def test_stack_order_is_the_matrix_order():
    assert [s for s, _ in L.SIMS] == ["gpb", "cf", "fm", "il", "pas"]          # pas (ProjectAirSim) is the fifth stack
    assert [s for s, _ in L.SIMS4] == ["gpb", "cf", "fm", "il"]


def test_cells_loads_five_seeds_for_every_cell_and_rule():
    C = L.cells()
    keys = [k for k in C if len(k) == 4]
    # 5 stacks x 8 scenarios x 2 algorithms x 2 rules (pas TD3 since 2026-10-21; pas S4/S6/S7 come from its course-reward arms,
    # so the harmonized TD3 cells of S4/S6/S7, seed 1 alone until the 2026-10-30 fold, are not in the selection)
    # ROTOR (restructure 2026-11-28): the 17 pending TD3 cells (emit_v6_tables.ROTOR_TD3_PENDING) have no rows of their matrix kind
    assert len(L.pending()) == 17 and len(keys) == 5 * 8 * 2 * 2 - 2 * 17
    assert {k[:3] for k in ((s, sc, al, r) for s, _ in L.SIMS for sc, _ in L.SCEN for al, _ in L.ALGOS for r in ("final", "best"))
            if k not in C} == L.pending()
    assert all(len(C[k]) == 5 for k in keys)


def test_cross_check_flags_a_changed_value():
    C = L.cells()
    assert L.check_means_against_summary(C) == []
    k = ("gpb", "S1", "ppo", "final")
    C[k] = [v + 1.0 for v in C[k]]
    bad = L.check_means_against_summary(C)
    assert len(bad) == 1 and "gpb_S1_ppo/final" in bad[0]


def test_floor_only_s8():
    F = L.floor()
    assert {k for k, v in F.items() if v > 0} == {("gpb", "S8"), ("cf", "S8"), ("il", "S8"), ("pas", "S8")}   # pas since 2026-10-22


def test_lettering_check_flags_a_small_font_and_a_title():
    import matplotlib.pyplot as plt
    L.style()
    fig, ax = plt.subplots()
    ax.set_xlabel("ok")
    assert L.lettering_problems(fig) == []
    ax.set_ylabel("small", fontsize=5)
    fig.suptitle("A title")
    bad = L.lettering_problems(fig)
    assert any("5 pt" in b for b in bad) and any("figure title" in b for b in bad)
    plt.close(fig)


def test_printed_size_gate_flags_an_overhanging_artist():
    import matplotlib.pyplot as plt
    L.style()
    fig, ax = plt.subplots(figsize=(5.0, 2.0))
    ax.plot([0, 1], [0, 1])
    assert L.printed_size_problems(fig, "x") == []                       # 360 pt saved, set at 372 pt: prints near 8.3 pt
    ax.text(1.4, 0.5, "a long label hanging well past the right edge of the canvas", transform=ax.transAxes)
    bad = L.printed_size_problems(fig, "x")
    assert len(bad) == 1 and "prints at" in bad[0]
    plt.close(fig)


def test_include_widths_are_read_from_the_real_tex_files():
    """figure_problems reads each figure's width from its \\includegraphics line (r40): for every figure the real main.tex and
    supplementary.tex include as a .pdf, the reader parses every include (no problem) and returns the smallest width an independent,
    deliberately simple regex finds. No literal width is pinned here."""
    simple = {}
    for tex in ("main.tex", "supplementary.tex"):
        text = open(os.path.join(L.ROOT, "opendiscovery_ai", tex), encoding="utf-8").read()
        for w, name in re.findall(r"\\includegraphics\[width=([\d.]*)\\textwidth\]\{figures/([A-Za-z0-9_]+)\.pdf\}", text):
            simple.setdefault(name, []).append(float(w or 1.0) * L.TEXTWIDTH_PT)
    assert {"matrix_mean", "budget_recipe"} <= set(simple)   # r14: the recipe figure moved out of the supplement
    pdf_stems = set()
    for tex in L.TEX_FILES:
        pdf_stems |= set(re.findall(r"\\includegraphics\[[^\]]*\]\{figures/([A-Za-z0-9_]+)\.pdf\}", open(tex, encoding="utf-8").read()))
    for name in sorted(pdf_stems):
        w, problems, found = L.include_status(name)
        assert found and problems == [] and w is not None, (name, problems)       # every included figure parses
        if name in simple:
            assert w == pytest.approx(min(simple[name])), name
        assert L.include_width(name) == w
    assert not hasattr(L, "INCLUDE_PT")                                   # no hand-kept table is left to go stale


FAKE_TEX = r"""
\begin{figure}
\includegraphics[width=0.8\textwidth]{figures/alpha.pdf}
\includegraphics[width=\textwidth]{figures/beta.pdf}
\includegraphics[width=0.5\linewidth, keepaspectratio]{figures/dir/gamma.png}
\includegraphics[height=2cm, width=3in]{figures/delta.pdf}
\includegraphics[width=100pt]{figures/epsilon.pdf}
\includegraphics[width=0.6\textwidth]{figures/zeta.pdf}
\includegraphics[width=0.9\textwidth]{figures/zeta.pdf}
% \includegraphics[width=0.1\textwidth]{figures/commented.pdf}
\includegraphics[width={0.6\textwidth}]{figures/braced.pdf}
\includegraphics[width = {{ .7 \textwidth }} ]{figures/braced2.pdf}
50\% text \includegraphics[width=2.54cm]{figures/eta.pdf}
\end{figure}
"""


def test_include_width_parser_on_a_fake_tex(tmp_path):
    w, problems = L.scan_includes(FAKE_TEX)
    assert problems == []
    w = L.parse_include_widths(FAKE_TEX)
    assert w["alpha"] == [pytest.approx(0.8 * 372)] and w["beta"] == [pytest.approx(372.0)]
    assert w["gamma"] == [pytest.approx(186.0)]                                # \linewidth in a figure, a .png, a directory in the path
    assert w["delta"] == [pytest.approx(3 * 72.27)] and w["epsilon"] == [100.0]
    assert w["zeta"] == [pytest.approx(0.6 * 372), pytest.approx(0.9 * 372)]
    assert w["eta"] == [pytest.approx(72.27)]
    assert w["braced"] == [pytest.approx(0.6 * 372)] and w["braced2"] == [pytest.approx(0.7 * 372)]     # braces are accepted
    assert "commented" not in w
    f = tmp_path / "doc.tex"
    f.write_text(FAKE_TEX, encoding="utf-8")
    g = tmp_path / "doc2.tex"
    g.write_text(r"\includegraphics[width=0.3\textwidth]{figures/alpha.pdf}", encoding="utf-8")
    assert L.include_widths([str(f)])["zeta"] == pytest.approx(0.6 * 372)    # two widths in one file: the smaller
    assert L.include_width("alpha", [str(f), str(g)]) == pytest.approx(0.3 * 372)   # and across files


@pytest.mark.parametrize("line, why", [
    (r"\includegraphics[width=\hsize]{figures/bad.pdf}", "not a fraction"),
    (r"\includegraphics[width=\dimexpr\textwidth-2cm\relax]{figures/bad.pdf}", "not a fraction"),
    (r"\includegraphics[width=0.5\paperwidth]{figures/bad.pdf}", "not a fraction"),
    (r"\includegraphics[width=0.5\textwidth+1cm]{figures/bad.pdf}", "not a fraction"),
    (r"\includegraphics[scale=0.5]{figures/bad.pdf}", "scale="),
    (r"\includegraphics[width=0.5\textwidth,scale=0.9]{figures/bad.pdf}", "scale="),
    (r"\includegraphics*[width=0.5\textwidth]{figures/bad.pdf}", r"\includegraphics*"),
    (r"\includegraphics[height=3cm,keepaspectratio]{figures/bad.pdf}", "height only"),
    (r"\includegraphics{figures/bad.pdf}", "no size option"),
    (r"\begin{minipage}{0.5\textwidth}\includegraphics[width=\linewidth]{figures/bad.pdf}\end{minipage}", "minipage"),
    (r"\begin{subfigure}{0.5\textwidth}\includegraphics[width=\linewidth]{figures/bad.pdf}\end{subfigure}", "subfigure"),
    (r"\begin{tabular}{cc}a & \includegraphics[width=0.9\columnwidth]{figures/bad.pdf} \\ \end{tabular}", "tabular"),
    (r"\subfloat[a]{\includegraphics[width=\linewidth]{figures/bad.pdf}}", "minipage, subfigure"),
    (r"\parbox{3cm}{\includegraphics[width=\linewidth]{figures/bad.pdf}}", "minipage, subfigure"),
])
def test_unreadable_includes_fail_closed(tmp_path, line, why):
    f = tmp_path / "doc.tex"
    f.write_text("\\begin{figure}\n" + line + "\n\\end{figure}\n", encoding="utf-8")
    w, problems, found = L.include_status("bad", [str(f)])
    assert found and w is None and len(problems) == 1 and why in problems[0], problems
    with pytest.raises(ValueError):
        L.include_width("bad", [str(f)])


def test_unreadable_include_fails_the_figure_check_instead_of_falling_back(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    f = tmp_path / "doc.tex"
    f.write_text(r"\includegraphics[width=0.5\textwidth]{figures/ok.pdf}" "\n" r"\includegraphics[scale=0.4]{figures/bad.pdf}", encoding="utf-8")
    monkeypatch.setattr(L, "TEX_FILES", [str(f)])
    L.style()
    fig, ax = plt.subplots(figsize=(4.6, 2.0))
    ax.plot([0, 1], [0, 1])
    bad = L.printed_size_problems(fig, "bad")
    assert len(bad) == 1 and "unreadable" in bad[0] and "scale=" in bad[0]
    assert L.figure_problems(fig, "bad")                                  # the same through figure_problems
    plt.close(fig)


def test_a_figure_with_one_readable_and_one_unreadable_include_fails(tmp_path):
    f = tmp_path / "doc.tex"
    f.write_text(r"\includegraphics[width=0.5\textwidth]{figures/two.pdf}" "\n" r"\includegraphics[scale=1]{figures/two.pdf}", encoding="utf-8")
    w, problems, found = L.include_status("two", [str(f)])
    assert w == pytest.approx(186.0) and len(problems) == 1


def test_a_relative_width_outside_a_narrow_environment_is_fine_and_inside_it_is_not(tmp_path):
    f = tmp_path / "doc.tex"
    f.write_text("\\begin{minipage}{3cm}\\end{minipage}\n\\includegraphics[width=0.5\\linewidth]{figures/ok.pdf}\n"
                 "\\begin{minipage}{3cm}\n\\includegraphics[width=0.5\\textwidth]{figures/ok2.pdf}\n\\end{minipage}\n", encoding="utf-8")
    assert L.include_status("ok", [str(f)])[1] == []                       # the minipage closed before it
    assert L.include_status("ok2", [str(f)])[1] == []                      # \textwidth is 372 pt inside a minipage too


def test_a_macro_path_cannot_be_identified_and_fails_every_figure(tmp_path):
    f = tmp_path / "doc.tex"
    f.write_text("\\newcommand{\\fig}[1]{\\includegraphics[width=0.5\\textwidth]{#1}}\n\\includegraphics[width=0.5\\textwidth]{figures/ok.pdf}\n", encoding="utf-8")
    w, problems, found = L.include_status("ok", [str(f)])
    assert w == pytest.approx(186.0) and len(problems) == 1 and "macro" in problems[0]


def test_comment_stripping_keeps_an_escaped_percent_and_drops_a_real_comment(tmp_path):
    text = ("50\\% \\includegraphics[width=0.5\\textwidth]{figures/a.pdf}\n"          # \% is a percent sign, not a comment
            "\\\\% a comment after a line break \\includegraphics[width=0.1\\textwidth]{figures/b.pdf}\n"      # \\% : % IS a comment
            "\\includegraphics[width=0.2\\textwidth]{figures/c.pdf} % trailing \\includegraphics[width=0.3\\textwidth]{figures/d.pdf}\n")
    w = L.parse_include_widths(text)
    assert set(w) == {"a", "c"} and w["a"] == [pytest.approx(186.0)]


def test_a_figure_included_nowhere_falls_back_to_textwidth_with_a_note(tmp_path, capsys):
    f = tmp_path / "doc.tex"
    f.write_text(FAKE_TEX, encoding="utf-8")
    L._noted.discard("not_in_any_tex")
    assert L.include_width("not_in_any_tex", [str(f)]) == L.TEXTWIDTH_PT
    assert L.include_status("not_in_any_tex", [str(f)]) == (None, [], False)
    assert "not_in_any_tex is not included" in capsys.readouterr().err


def test_printed_size_uses_the_include_width_of_the_tex(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    f = tmp_path / "doc.tex"
    f.write_text("\n".join(r"\includegraphics[width=%s\textwidth]{figures/%s.pdf}" % (w, n)
                          for n, w in (("narrow", "0.5"), ("mid", "0.7"), ("wide", "1.0"))), encoding="utf-8")
    monkeypatch.setattr(L, "TEX_FILES", [str(f)])
    L.style()
    fig, ax = plt.subplots(figsize=(3.0, 2.0))                               # saves about 200 pt wide
    ax.plot([0, 1], [0, 1])
    assert L.printed_size_problems(fig, "mid") == []                         # 260 pt: prints near 10.4 pt
    bad_narrow, bad_wide = L.printed_size_problems(fig, "narrow"), L.printed_size_problems(fig, "wide")
    assert len(bad_narrow) == 1 and "included at 186 pt" in bad_narrow[0]    # about 7.4 pt: under the journal's 8
    assert len(bad_wide) == 1 and "included at 372 pt" in bad_wide[0]        # about 14.9 pt: over 12
    plt.close(fig)


def test_legend_stacks_first_wraps_the_stack_row_when_asked():
    import matplotlib.pyplot as plt
    L.style()
    fig = plt.figure(figsize=(3.0, 2.0))
    top, low, rows = L.legend_stacks_first(fig, [L.key_filled("a"), L.key_filled("b")], ncol=2, stack_ncol=3)
    assert rows == 1 + 2 and top._ncols == 3 and len(top.get_texts()) == 6        # five stacks, one blank pad in a 3 x 2 grid
    # matplotlib fills columns first: the padded, transposed handles read gym-pybullet CrazyFlow Flightmare / IsaacLab ProjectAirSim
    assert [t.get_text() for t in top.get_texts()] == ["gym-pybullet", "IsaacLab", "CrazyFlow", "ProjectAirSim", "Flightmare", " "]
    plt.close(fig)
