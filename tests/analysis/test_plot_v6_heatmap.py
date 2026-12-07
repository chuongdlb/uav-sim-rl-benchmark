"""plot_v6_heatmap: the heat map prints the matrix block's final means, greys the not-run cells, outlines the leading group of the
detected pairs and carries the double dagger; --check reads all of it back from the figure and notices when a block disagrees.

Synthetic blocks throughout (no files); one end-to-end test runs --check on the real main.tex and on a temporary supplement copy
with the two blocks appended, read-only.
"""
import os
import re
import subprocess
import sys

import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_heatmap as M  # noqa: E402

SC = M.SCENS
STK = M.STACKS
LET = M.LETTER_OF
DAG = r"$^{\ddagger}$"
SECT = r"$^{\S}$"


def matrix_text(vals, sect=(), labels=None):
    """V6_MATRIX block text. vals {(sc, algo, stack): mean string or None (not run)}; sect: keys of '--' cells that carry a section mark."""
    labels = labels or {s: f"{s} thing (Reach\\%)" for s in SC}
    rows = []
    for sc in SC:
        for algo in M.ALGOS:
            cs = []
            for k in STK:
                v = vals.get((sc, algo, k), "0.0")
                if v is None:
                    cs.append(r"\makecell[r]{--" + (SECT if (sc, algo, k) in sect else "") + r"\\{\scriptsize --}}")
                else:
                    cs.append(r"\makecell[r]{\textbf{" + v + r"$\pm$1.0}\\{\scriptsize 5.0}}")
            head = f"{labels[sc]:<30}" if algo == "ppo" else " " * 30
            tail = r" \\ \addlinespace[2pt]" if algo == "td3" and sc != "S8" else r" \\"
            rows.append(f"{head} & {algo.upper()} & " + " & ".join(cs) + tail)
    return "%% V6_MATRIX_BEGIN (generated)\n" + "\n".join(rows) + "\n%% V6_MATRIX_END\n"


def orderings_text(cellsyn):
    """V6_ORDERINGS block text. cellsyn {(sc, algo): raw cell string}; default 'none'."""
    rows = []
    for sc in SC:
        c = [cellsyn.get((sc, a), "none") for a in M.ALGOS]
        rows.append(f"{sc} & stressor & {c[0]} & {c[1]} \\\\")
    return "%% V6_ORDERINGS_BEGIN\n" + "\n".join(rows) + "\n%% V6_ORDERINGS_END\n"


def world(vals=None, sect=(), cellsyn=None):
    text = matrix_text(vals or {}, sect) + "junk\n" + orderings_text(cellsyn or {})
    labels, cells = M.parse_matrix(text)
    orderings = M.parse_orderings(text)
    fig = M.build(labels, cells, orderings)
    return text, labels, cells, orderings, fig


@pytest.fixture(autouse=True)
def _close():
    yield
    M.plt.close("all")


def test_value_round_trip_and_labels():
    vals = {("S1", "ppo", "gpb"): "100.0", ("S2", "td3", "cf"): "19.0", ("S8", "ppo", "pas"): "71.2", ("S5", "td3", "il"): "0.4"}
    text, labels, cells, orderings, fig = world(vals)
    assert cells[("S2", "td3", "cf")]["mean"] == "19.0" and cells[("S1", "ppo", "gpb")]["mean"] == "100.0"
    assert labels["S3"] == "S3 thing (Reach %)"
    got = M.read_figure(fig)
    assert len(got["val"]) == 80 and got["val"][("S8", "ppo", "pas")] == "71.2"
    for k, c in cells.items():
        assert got["val"][k] == c["mean"]
    assert M.check_figure(fig, cells, orderings) == []


def test_matrix_labels_of_the_real_generator_are_prettified():
    assert M.pretty_label(r"S2 random waypoint (Reach\%)") == "S2 random waypoint (Reach %)"
    assert M.pretty_label(r"S4 gates (completion\%)") == "S4 gates (completion %)"
    assert M.pretty_label(r"S6 obstacle gates (completion, no contact\%)") == "S6 obstacle gates (completion, no contact %)"
    assert M.pretty_label(r"\makecell[l]{S6 obstacle gates\\(completion, no contact\%)}") == "S6 obstacle gates (completion, no contact %)"


def test_row_label_takes_the_name_from_figlib_and_the_metric_from_the_block():
    assert M.row_label("S2", "S2 random waypoint (Reach %)") == "S2 Random waypoint (Reach %)"
    assert M.row_label("S6", "S6 obstacle gates (completion, no contact %)") == "S6 Obstacle gates (completion, no contact %)"
    assert M.row_label("S3", "S3 thing (Reach %)") == "S3 Figure-8 (Reach %)"


def test_figure_row_labels_are_the_scenario_table_names():
    vals = {("S1", "ppo", "gpb"): "100.0"}
    *_, fig = world(vals)
    texts = [t.get_text() for t in fig.axes[0].texts]
    for sc in M.SCENS:
        star = ""                                # r73g (H1): no asterisk on any row
        name = M.L.SCEN_NAME[sc]
        if len(name) > 14:                       # a long name breaks at its last space (k/5 shares the mean's line: narrow label column)
            name = name.rsplit(" ", 1)[0] + "\n" + name.rsplit(" ", 1)[1]
        assert any(t.startswith(name + star + "\n(") for t in texts), sc


def test_wrap_label_breaks_the_metric_under_the_name_and_after_the_comma():
    assert M.wrap_label("S2 random waypoint (Reach %)") == "S2 random\nwaypoint\n(Reach %)"            # a name over 14 characters breaks
    assert M.wrap_label("S6 obstacle gates (completion, no contact %)") == "S6 obstacle\ngates\n(completion,\nno contact %)"
    assert M.wrap_label("S1 Waypoint (Reach %)") == "S1 Waypoint\n(Reach %)"
    assert M.wrap_label("S5 Obstacles (Reach %)", star=True) == "S5 Obstacles*\n(Reach %)"


def test_not_run_cells_are_grey_with_dashes_and_section_mark():
    vals = {("S1", "td3", "pas"): None, ("S4", "ppo", "pas"): None, ("S6", "ppo", "pas"): None}
    text, labels, cells, orderings, fig = world(vals, sect={("S4", "ppo", "pas")})
    got = M.read_figure(fig)
    grey = M.mcolors.to_rgba(M.GREY)
    for k in vals:
        assert got["val"][k] == "--" and M.np.allclose(got["face"][k], grey)
    assert got["sect"] == {("S4", "ppo", "pas")}
    assert not M.np.allclose(got["face"][("S1", "ppo", "gpb")], grey)
    assert M.check_figure(fig, cells, orderings) == []


def test_text_colour_switches_with_the_cell_colour():
    # systemRed-systemYellow-systemGreen map: the red end is dark (white text), the yellow middle and the green end are light (black text)
    vals = {("S1", "ppo", "gpb"): "0.0", ("S1", "ppo", "cf"): "100.0", ("S1", "ppo", "fm"): "50.0"}
    _, _, cells, orderings, fig = world(vals)
    got = M.read_figure(fig)["val_col"]
    assert got[("S1", "ppo", "gpb")] == "#ffffff" and got[("S1", "ppo", "cf")] == "#000000" and got[("S1", "ppo", "fm")] == "#000000"
    for k, v in vals.items():
        want = "#000000" if M.text_colour(M.CMAP(M.NORM(float(v)))) == "black" else "#ffffff"
        assert got[k] == want, (k, v)


def test_leading_group_chain_only_the_head_is_outlined():
    # C>G, G>F, C>I, C>P: G and F are behind someone, I and P are behind C, so only C leads
    cellsyn = {("S3", "ppo"): "CF$>$GP, GP$>$FM, CF$>$IL, CF$>$PA"}
    _, _, cells, orderings, fig = world(cellsyn=cellsyn)
    assert M.leaders(cells, orderings)[("S3", "ppo")] == {"cf"}
    assert {k for k in M.read_figure(fig)["out"] if k[0] == "S3"} == {("S3", "ppo", "cf")}


def test_leading_group_includes_compared_stacks_no_pair_beats_and_skips_not_run():
    # G>I only; F has no pair but nobody is ahead of it; P is not run
    vals = {("S4", "ppo", "pas"): None}
    cellsyn = {("S4", "ppo"): f"GP$>$IL{SECT}"}
    _, _, cells, orderings, fig = world(vals, sect={("S4", "ppo", "pas")}, cellsyn=cellsyn)
    out = {k[2] for k in M.read_figure(fig)["out"] if k[:2] == ("S4", "ppo")}
    assert out == {"gpb", "cf", "fm"}                          # not il (beaten), not pas (not run)


def test_words_only_rows_have_no_outline():
    cellsyn = {("S1", "ppo"): "none", ("S1", "td3"): "all at floor", ("S3", "td3"): "all high", ("S7", "ppo"): f"none{SECT}"}
    _, _, cells, orderings, fig = world(cellsyn=cellsyn)
    assert M.read_figure(fig)["out"] == set()
    assert orderings[("S1", "td3")]["words"] == "all at floor" and orderings[("S1", "td3")]["pairs"] == []
    assert M.check_figure(fig, cells, orderings) == []


def test_two_leaders_and_pair_marks_parse():
    cellsyn = {("S8", "ppo"): "CF$>$GP, CF$>$FM, PA$>$GP, PA$>$FM, GP$>$FM", ("S6", "td3"): f"IL$>$GP{SECT}"}
    _, _, cells, orderings, fig = world(cellsyn=cellsyn)
    lead = M.leaders(cells, orderings)
    assert lead[("S8", "ppo")] == {"cf", "pas", "il"} and lead[("S6", "td3")] == {"cf", "fm", "il", "pas"}
    assert orderings[("S6", "td3")]["pairs"] == [("il", "gpb")]


def test_double_dagger_is_read_back_and_a_wrong_one_fails():
    cellsyn = {("S1", "ppo"): f"none{DAG}", ("S2", "td3"): f"CF$>$GP{DAG}"}
    text, _, cells, orderings, fig = world(cellsyn=cellsyn)
    assert M.read_figure(fig)["dag"] == {("S1", "ppo"), ("S2", "td3")}
    assert M.check_figure(fig, cells, orderings) == []
    other = M.parse_orderings(matrix_text({}) + orderings_text({("S1", "ppo"): "none", ("S2", "td3"): f"CF$>$GP{DAG}"}))
    bad = M.check_figure(fig, cells, other)
    assert len(bad) == 1 and "double-dagger" in bad[0]


def test_an_altered_block_value_fails_the_check():
    vals = {("S5", "ppo", "gpb"): "69.2"}
    _, _, cells, orderings, fig = world(vals)
    cells2 = {k: dict(v) for k, v in cells.items()}
    cells2[("S5", "ppo", "gpb")]["mean"] = "69.3"
    bad = M.check_figure(fig, cells2, orderings)
    assert any(b.startswith("S5 ppo gpb: printed '69.2' != block final mean '69.3'") for b in bad), bad
    # a not-run cell that the figure drew as a value
    cells3 = {k: dict(v) for k, v in cells.items()}
    cells3[("S5", "td3", "pas")] = {"mean": None, "sect": False}
    bad = M.check_figure(fig, cells3, orderings)
    assert any("S5 td3 pas: not-run cell prints" in b for b in bad) and any("not grey" in b for b in bad)


def test_a_missing_or_extra_outline_fails_the_check():
    cellsyn = {("S3", "ppo"): "CF$>$GP"}
    _, _, cells, orderings, fig = world(cellsyn=cellsyn)
    changed = M.parse_orderings(matrix_text({}) + orderings_text({("S3", "ppo"): "CF$>$GP, CF$>$FM, CF$>$IL, CF$>$PA"}))
    bad = M.check_figure(fig, cells, changed)
    assert any("S3 ppo il" not in b and "outline drawn but" in b for b in bad)       # fm, il, pas outlines now extra
    bad2 = M.check_figure(fig, cells, M.parse_orderings(matrix_text({}) + orderings_text({})))
    assert bad2 and all("outline drawn but" in b for b in bad2)


def test_a_pair_naming_a_not_run_stack_is_a_consistency_problem():
    vals = {("S4", "td3", "pas"): None}
    text = matrix_text(vals) + orderings_text({("S4", "td3"): "PA$>$GP"})
    labels, cells = M.parse_matrix(text)
    bad = M.consistency_problems(cells, M.parse_orderings(text))
    assert len(bad) == 1 and "S4 td3" in bad[0]


def test_unreadable_blocks_are_problems_not_crashes():
    fig = world()[4]
    assert M.problems(fig, "no markers here", generator=False)[0].startswith("block unreadable")
    broken = matrix_text({}).replace("TD3", "XYZ") + orderings_text({})
    assert M.problems(fig, broken, generator=False)[0].startswith("block unreadable")
    weird = matrix_text({}) + orderings_text({("S1", "ppo"): "A beats B"})
    assert M.problems(fig, weird, generator=False)[0].startswith("block unreadable")


def test_problems_is_empty_on_consistent_synthetic_blocks_and_lettering_holds():
    vals = {("S1", "td3", "pas"): None, ("S2", "ppo", "il"): "60.0", ("S3", "ppo", "cf"): "100.0"}
    text, _, _, _, fig = world(vals, cellsyn={("S3", "ppo"): "CF$>$GP", ("S1", "ppo"): f"none{DAG}"})
    assert M.problems(fig, text, generator=False) == []
    assert L.lettering_problems(fig) == []
    assert L.printed_size_problems(fig, M.NAME) == []
    assert fig._suptitle is None


REAL_MAIN = os.path.join(L.ROOT, "opendiscovery_ai", "main.tex")
REAL_SUPP = os.path.join(L.ROOT, "opendiscovery_ai", "supplementary.tex")


@pytest.mark.skipif(not os.path.exists(os.path.join(L.ROOT, "resultsV3")) and not os.path.isdir(os.path.join(L.ROOT, "analysis", "inputs", "tables")),
                    reason="generator inputs not present")
def test_end_to_end_on_the_real_supplement_and_a_copy(tmp_path):
    # the V6_MATRIX and V6_ORDERINGS blocks live in supplementary.tex (Tables S9.1 and S15.1) since the 2026-10-16 restructure
    env = dict(os.environ, FIG_OUT=str(tmp_path))
    script = os.path.join(EXP, "plot_v6_heatmap.py")
    supp_text = open(REAL_SUPP, encoding="utf-8").read()
    ok = subprocess.run([sys.executable, script, "--check", "--tex", REAL_SUPP], capture_output=True, text=True, env=env)
    assert ok.returncode == 0 and "--check: OK" in ok.stdout, ok.stdout + ok.stderr
    # the main text no longer holds the blocks, and the default --tex is the supplement
    gone = subprocess.run([sys.executable, script, "--check", "--tex", REAL_MAIN], capture_output=True, text=True, env=env)
    assert gone.returncode == 1 and "not found" in gone.stdout, gone.stdout + gone.stderr
    dflt = subprocess.run([sys.executable, script, "--check"], capture_output=True, text=True, env=env)
    assert dflt.returncode == 0 and "--check: OK" in dflt.stdout, dflt.stdout + dflt.stderr
    # the two blocks sit in different sections of the supplement (S9 and S15), so each is edited in place on its own
    blocks = re.search(r"^%% V6_MATRIX_BEGIN.*?^%% V6_MATRIX_END[^\n]*\n", supp_text, re.S | re.M).group(0)
    # a temporary copy of the supplement (the real files are never edited)
    supp = tmp_path / "supp_copy.tex"
    supp.write_text(supp_text, encoding="utf-8")
    ok2 = subprocess.run([sys.executable, script, "--check", "--tex", str(supp)], capture_output=True, text=True, env=env)
    assert ok2.returncode == 0 and "--check: OK" in ok2.stdout, ok2.stdout + ok2.stderr
    # one changed digit in the copied matrix block: the generator comparison fails (the figure follows the block, the block drifted)
    alt = tmp_path / "supp_altered.tex"
    # ROTOR (2026-11-28): CrazyFlow S2 PPO's best mean, per-rotor 80.6 (best seeds 100, 100, 100, 100, 3); 92.6 was the attitude S1 cell
    assert "{\\scriptsize 80.6}" in blocks
    alt.write_text(supp.read_text(encoding="utf-8").replace(blocks, blocks.replace("{\\scriptsize 80.6}", "{\\scriptsize 80.7}", 1)), encoding="utf-8")
    bad = subprocess.run([sys.executable, script, "--check", "--tex", str(alt)], capture_output=True, text=True, env=env)
    assert bad.returncode == 1 and "differs from the generator" in bad.stdout, bad.stdout + bad.stderr
    # a changed printed final mean: the figure is built from the block, so only the generator comparison catches it
    alt2 = tmp_path / "supp_altered2.tex"
    assert "40.0$\\pm$" in blocks                    # IsaacLab S3 PPO's final mean since M1 (S1 before; the spread after it changes with the std convention)
    alt2.write_text(supp.read_text(encoding="utf-8").replace(blocks, blocks.replace("40.0$\\pm$", "41.0$\\pm$", 1)), encoding="utf-8")
    bad2 = subprocess.run([sys.executable, script, "--check", "--tex", str(alt2)], capture_output=True, text=True, env=env)
    assert bad2.returncode == 1 and "V6_MATRIX" in bad2.stdout
    assert sorted(os.listdir(tmp_path)) == ["supp_altered.tex", "supp_altered2.tex", "supp_copy.tex"]     # --check wrote no figure


# ------------------------------------------------------------------------------------------------ r40: k/5 and the asterisks
def seeds_for(cells, per_seed):
    """{(sc, algo, stack): five per-seed values} for every valued cell; per_seed {(sc, algo, stack): list} overrides the default
    of five seeds all equal to the printed mean."""
    out = {}
    for k, c in cells.items():
        if c["mean"] is not None:
            out[k] = per_seed.get(k, [float(c["mean"])] * 5)
    return out


def world_k(vals, per_seed, sect=()):
    text, labels, cells, orderings, _ = world(vals, sect)
    seeds = seeds_for(cells, per_seed)
    fig = M.build(labels, cells, orderings, seeds)
    return text, labels, cells, orderings, seeds, fig


def test_k_over_5_counts_seeds_at_or_above_50_and_check_reads_it_back():
    vals = {("S1", "ppo", "gpb"): "60.0", ("S2", "td3", "cf"): "10.0"}
    ps = {("S1", "ppo", "gpb"): [100, 100, 100, 0, 0], ("S2", "td3", "cf"): [50, 0, 0, 0, 0]}      # 50 itself counts
    text, labels, cells, orderings, seeds, fig = world_k(vals, ps)
    got = M.read_figure(fig)["k"]
    assert got[("S1", "ppo", "gpb")] == "3/5" and got[("S2", "td3", "cf")] == "1/5" and got[("S3", "ppo", "il")] == "0/5"
    assert len(got) == 80
    assert M.check_figure(fig, cells, orderings, seeds, labels) == []


def test_check_catches_a_wrong_k_and_a_mean_that_is_not_the_per_seed_mean():
    vals = {("S1", "ppo", "gpb"): "60.0"}
    ps = {("S1", "ppo", "gpb"): [100, 100, 100, 0, 0]}
    text, labels, cells, orderings, seeds, fig = world_k(vals, ps)
    wrong = dict(seeds)
    wrong[("S1", "ppo", "gpb")] = [100, 100, 100, 100, 0]               # k would be 4 and the mean 80
    bad = M.check_figure(fig, cells, orderings, wrong, labels)
    assert any("S1 ppo gpb" in b and "k printed '3/5' != 4/5" in b for b in bad)
    assert any("S1 ppo gpb" in b and "per-seed mean" in b for b in bad)


def test_k_is_absent_on_a_not_run_cell_and_without_seeds():
    vals = {("S4", "ppo", "pas"): None}
    text, labels, cells, orderings, seeds, fig = world_k(vals, {})
    got = M.read_figure(fig)["k"]
    assert ("S4", "ppo", "pas") not in got and len(got) == 79
    *_, plain = world(vals)
    assert M.read_figure(plain)["k"] == {}                              # build() without seeds draws no k line


def test_k_lines_are_8_pt_like_the_rest_and_inside_their_cells():
    *_, fig = world_k({}, {})
    ks = [t for t in fig.findobj(M.Text) if (t.get_gid() or "").startswith("k|")]
    assert len(ks) == 80 and all(abs(t.get_fontsize() - L.FONT) < 1e-9 for t in ks)
    assert L.figure_problems(fig, M.NAME) == []


def test_no_row_carries_an_asterisk_and_check_reads_it():
    assert M.STAR_ROWS == ()                                            # r73g (H1): the flags are dropped
    text, labels, cells, orderings, seeds, fig = world_k({}, {})
    rows = M.read_figure(fig)["rows"]
    assert len(rows) == 8 and not any("*" in t for t in rows.values())
    assert M.check_figure(fig, cells, orderings, seeds, labels) == []
    saved = M.STAR_ROWS
    try:
        M.STAR_ROWS = ("S5", "S7", "S8")                                # a figure drawn with the old asterisks ...
        fig2 = M.build(labels, cells, orderings, seeds)
        M.STAR_ROWS = saved
        bad = M.check_figure(fig2, cells, orderings, seeds, labels)    # ... fails the check once the asterisks are gone again
        assert any("S8" in b and "row label" in b for b in bad) and any("S5" in b and "asterisk present" in b for b in bad)
    finally:
        M.STAR_ROWS = saved


def test_k_shares_the_mean_line_right_of_it_and_both_stay_in_their_cell():
    """r40 (2026-10-29): k/5 sits on the mean's line, left-aligned after the right-aligned mean, lighter, and clear of the cell edges."""
    *_, fig = world_k({("S1", "ppo", "gpb"): "100.0"}, {})
    ax = fig.axes[0]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    texts = {t.get_gid(): t for t in ax.texts if t.get_gid()}
    for sc, algo, stack in (("S1", "ppo", "gpb"), ("S3", "td3", "il"), ("S8", "ppo", "pas")):
        v, k = texts[f"val|{sc}|{algo}|{stack}"], texts[f"k|{sc}|{algo}|{stack}"]
        assert abs(v.get_position()[1] - k.get_position()[1]) < 1e-9          # the same line
        bv = v.get_window_extent(r).transformed(inv)
        bk = k.get_window_extent(r).transformed(inv)
        assert bv.x1 < bk.x0 and k.get_alpha() < 1.0 and v.get_alpha() in (None, 1.0)
        c = M.STACKS.index(stack)
        assert c + 0.04 < bv.x0 and bk.x1 < c + 1 - 0.04, (sc, algo, stack)        # clear of the cell edges (the outline sits at 0.03)
