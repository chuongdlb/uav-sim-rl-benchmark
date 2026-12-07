"""plot_v6_recipe.py: refusals, the S1/S4 mappings, --check (payload equality, Table S22 equality, order and cell sets), and a
positive control. Everything runs on small synthetic inputs under tmp_path; one test reads the worktree's real Table S22."""
import json
import os
import sys

import matplotlib.text
import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_recipe as P  # noqa: E402

LITERAL_ORDER = ["reference", "no entropy", "value 1.0, grad 1.0", "orthogonal init", "2048 envs", "5 epochs x 4", "ELU",
                 "reward norm", "24-step", "64-step", "ELU + orthogonal", "2048 + reward norm", "20M", "2048 config"]
S1_ALL = {"R1": "reference", "R1c": "reference", "RA1": "no entropy", "RA2": "value 1.0, grad 1.0", "RA3b": "orthogonal init",
          "RA5": "2048 envs", "RA6": "5 epochs x 4", "RA3a": "ELU", "RA3": "ELU + orthogonal", "R2": "reward norm",
          "RAB": "2048 + reward norm", "RA4": "24-step", "RA7": "64-step", "C0": "2048 config"}
S4_ALL = {"RBA1": "no entropy", "RBA3": "ELU + orthogonal", "RBA4": "24-step", "RBA5": "2048 envs", "RBA6": "5 epochs x 4",
          "RBAB": "2048 + reward norm", "RB1": "reward norm", "RB2": "20M"}

SUPP = r"""
\label{stab:recipe}
\begin{tabular}{llll}
\toprule
\textbf{a} & \textbf{b} & \textbf{c} & \textbf{d} \\
\midrule
none (reference) & fly fly fly & \pending{pending} & 0 0 0 \\
no entropy bonus & fly fly fly & \pending{pending} & 0 0 0 \\
\midrule
none, trained for 20\,M transitions & -- & -- & 95 17 88 \\
2{,}048 environments, 24-step rollouts, ELU, reward normalization, 5 epochs of 4 minibatches, no entropy bonus, value-loss weight and gradient-norm limit 1.0 & crash crash (seeds 1--2) & \pending{pending} & 100 on seeds 1--5$^{a}$ \\
\bottomrule
\end{tabular}
"""


def payload(scenario="S4", reward_mode="course", value=0.0):
    d = {"task": f"Isaac-Uav-{scenario}-X-v0", "scenario": scenario, "completion_rate": value, "reach_success_rate": 1.0}
    if reward_mode is not None:
        d["reward_mode"] = reward_mode
    return d


def write_s4(dirp, overrides=None, seeds=(1, 2, 3)):
    """All eight S4 cells; value = 10 * seed + index of the cell, so every plotted number is distinct."""
    dirp.mkdir(exist_ok=True)
    for k, cell in enumerate(S4_ALL):
        for s in seeds:
            v = float(10 * s + k)
            (dirp / f"grid_{cell}_s{s}_F.json").write_text(json.dumps(payload(value=v)))
    for name, d in (overrides or {}).items():
        (dirp / name).write_text(json.dumps(d))
    return dirp


def write_extra(path, rows=None):
    rows = rows if rows is not None else [("reference", s, 0) for s in (1, 2, 3)] + [("2048 config", s, 100) for s in range(1, 6)]
    path.write_text("# source: test\nvariant,seed,completion_rate\n" + "".join(f"{v},{s},{c}\n" for v, s, c in rows))
    return path


def write_s1(path, rows=None):
    """cell,seed,reach for every S1 cell, seeds 1-3 (R1 seeds 1-2 and R1c seed 3)."""
    if rows is None:
        rows = []
        for cell in S1_ALL:
            if cell == "R1":
                seeds = (1, 2)
            elif cell == "R1c":
                seeds = (3,)
            else:
                seeds = (1, 2, 3)
            for s in seeds:
                rows.append((cell, s, float((7 * s + len(cell)) % 101)))
    path.write_text("unit,cell,seed,reach_success_rate,completion_rate,mean_ep_steps\n"
                    + "".join(f"u,{c},{s},{r},0.0,100.0\n" for c, s, r in rows))
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    out = tmp_path / "figs"
    monkeypatch.setattr(L, "FIGDIR", str(out))
    supp = tmp_path / "supp.tex"
    supp.write_text(SUPP)
    d = write_s4(tmp_path / "grid")
    return dict(tmp=tmp_path, out=out, supp=str(supp), s4=str(d), extra=str(write_extra(tmp_path / "extra.csv")),
                s1=str(write_s1(tmp_path / "s1.csv")))


def argv(env, *more, s1=True):
    a = ["--s4-dir", env["s4"], "--s4-extra", env["extra"], "--supp", env["supp"], "--s1-csv", env["s1"]]
    return a + list(more)


def test_fixed_order_and_cell_maps_are_the_specified_ones():
    assert P.VARIANTS == LITERAL_ORDER
    assert P.S1_CELLS == S1_ALL
    assert P.S4_CELLS == S4_ALL
    # one row per variant, the reference first, the single-setting changes before the paired ones, 20 M and the 2048 configuration
    assert P.SINGLE[0] == "reference" and P.COMPOSITE[-2:] == ["20M", "2048 config"]
    assert set(P.SINGLE) | set(P.COMPOSITE) == set(LITERAL_ORDER)


def test_default_inputs_are_tracked_repo_paths_not_a_scratch_directory():
    for p in (P.DEFAULT_S1_CSV, P.DEFAULT_S4_DIR, P.DEFAULT_S4_EXTRA):
        assert p.startswith(os.path.join(L.ROOT, "analysis", "inputs", "data", "recipe_fig")), p
        assert "/private/tmp" not in p and os.path.exists(p), p


def test_positive_control_draws_and_check_passes(env, capsys):
    assert P.main(argv(env, "--check")) == 0
    assert "--check: OK" in capsys.readouterr().out
    assert P.main(argv(env)) == 0
    assert (env["out"] / "recipe.pdf").stat().st_size > 1000 and (env["out"] / "recipe.png").stat().st_size > 1000


def test_figure_content(env):
    s1, flags = P.load_s1(env["s1"])
    s4, _ = P.load_s4(env["s4"], env["extra"])
    fig = P.build(s1, s4, flags)
    pts, kinds, labels, ns = P.plotted(fig)
    assert labels == [P.LABELS[v] for v in LITERAL_ORDER]
    # S4 values are the payload values (value = 10 * seed + cell index) and the extra rows
    assert pts[("b", "no entropy", 2)] == 20.0 + 0
    assert pts[("b", "20M", 3)] == 30.0 + 7
    assert [pts[("b", "reference", s)] for s in (1, 2, 3)] == [0, 0, 0]
    assert sorted(k[2] for k in pts if k[:2] == ("b", "2048 config")) == [1, 2, 3, 4, 5]
    # variants without any S4 payload or row show no dot in (b), only the words "not run"
    assert not [k for k in pts if k[0] == "b" and k[1] in ("value 1.0, grad 1.0", "orthogonal init", "ELU", "64-step")]
    assert ("b", "not run") in ns and ("a", "n = 3") in ns
    # the reference is R1 and R1c together as one variant
    assert sorted(k[2] for k in pts if k[:2] == ("a", "reference")) == [1, 2, 3]
    # no title, only the two panel labels
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["(a)", "(b)"] and fig._suptitle is None
    # no vertical text anywhere
    assert all(t.get_rotation() == 0 for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip())
    # the dots of one row are offset vertically by seed, so five equal values are five visible dots
    ys = [c.get_offsets()[0][1] for c in fig.axes[0].collections if c.get_gid() and c.get_gid().startswith("a|reference|")]
    assert len(set(round(float(y), 6) for y in ys)) == len(ys)


def test_marker_fill_is_the_s1_outcome_in_panel_a_only(env):
    rows = [("R1", 1, 100), ("R1", 2, 100), ("R1c", 3, 100), ("RA4", 1, 0), ("RA4", 2, 0)]
    steps = {("RA4", 1): 599.0, ("RA4", 2): 7.0}
    p = env["tmp"] / "s1m.csv"
    p.write_text("unit,cell,seed,reach_success_rate,completion_rate,mean_ep_steps\n"
                 + "".join(f"u,{c},{s},{r},0,{steps.get((c, s), 599.0)}\n" for c, s, r in rows))
    s1, flags = P.load_s1(str(p))
    s4, _ = P.load_s4(env["s4"], env["extra"])
    fig = P.build(s1, s4, flags)
    _, kinds, _, _ = P.plotted(fig)
    assert kinds[("a", "24-step", 1)] == "F" and kinds[("a", "24-step", 2)] == "C"
    assert [v for k, v in kinds.items() if k[0] == "b"] and all(v == "F" for k, v in kinds.items() if k[0] == "b")
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["flew on S1 (a)", "crashed early on S1 (a)", "S4 run, final checkpoint (b)"]
    for ax in fig.axes:
        for c in ax.collections:
            g = c.get_gid()
            if g:
                white = tuple(c.get_facecolor()[0][:3]) == (1.0, 1.0, 1.0)
                assert white == (c.recipe_kind == "C"), g
                assert not (g.startswith("b|") and white)


def test_panel_a_point_without_an_s1_outcome_refused(env):
    s1, flags = P.load_s1(env["s1"])
    s4, _ = P.load_s4(env["s4"], env["extra"])
    del flags["ELU"][1]
    with pytest.raises(P.RecipeError):
        P.build(s1, s4, flags)


def test_outcome_rule_and_its_gap():
    assert P.outcome_from_steps(599.0, "x") == "F" and P.outcome_from_steps(100.0, "x") == "F"
    assert P.outcome_from_steps(7.0, "x") == "C" and P.outcome_from_steps(19.9, "x") == "C"
    for bad in (20.0, 60.0, 99.9):
        with pytest.raises(P.RecipeError):
            P.outcome_from_steps(bad, "x")
    with pytest.raises(P.RecipeError):
        P.outcome_from_steps("n/a", "x")


def test_ambiguous_episode_length_refused(env, capsys):
    env["tmp"].joinpath("s1.csv").write_text("unit,cell,seed,reach_success_rate,completion_rate,mean_ep_steps\nu,R1,1,100,0,50.0\n")
    assert P.main(argv(env)) == 1
    assert "neither a flying" in capsys.readouterr().out


def test_outcome_must_equal_table_s22(env, capsys):
    # the table says fly fly fly for the reference; a crashing length for seed 2 contradicts it
    write_s1(env["tmp"] / "s1.csv")
    txt = (env["tmp"] / "s1.csv").read_text().replace("u,R1,2,", "u,R1,2,", 1)
    lines = txt.splitlines()
    lines = [ln.replace(",0.0,100.0", ",0.0,7.0") if ln.startswith("u,R1,2,") else ln for ln in lines]
    (env["tmp"] / "s1.csv").write_text("\n".join(lines) + "\n")
    assert P.main(argv(env, "--check")) == 1
    assert "S1 outcome 'reference'" in capsys.readouterr().out


def test_reach_must_equal_table_s22_where_filled(env, capsys):
    open(env["supp"], "w").write(SUPP.replace(r"none (reference) & fly fly fly & \pending{pending}", "none (reference) & fly fly fly & 1 2 3"))
    assert P.main(argv(env, "--check")) == 1
    assert "S1 Reach 'reference'" in capsys.readouterr().out


def test_real_inputs_check_ok_against_the_real_table(capsys):
    assert P.main(["--check"]) == 0
    assert "--check: OK" in capsys.readouterr().out


def test_real_outcomes_match_the_text_counts():
    s1, flags = P.load_s1(P.DEFAULT_S1_CSV)
    fly = {v: sum(1 for x in f.values() if x == "F") for v, f in flags.items()}
    n = {v: len(f) for v, f in flags.items()}
    assert (fly["reference"], n["reference"]) == (3, 3)
    assert (fly["24-step"], n["24-step"]) == (2, 5) and (fly["64-step"], n["64-step"]) == (1, 5)
    assert fly["ELU"] == fly["ELU + orthogonal"] == fly["reward norm"] == fly["2048 + reward norm"] == 0
    assert (fly["2048 envs"], n["2048 envs"]) == (3, 3)
    assert "2048 config" not in flags


def test_s1_cell_mapping_reference_uses_r1_and_r1c_together(tmp_path):
    p = write_s1(tmp_path / "s1.csv", [("R1", 1, 100), ("R1", 2, 90), ("R1c", 3, 80)])
    assert P.load_s1(str(p))[0] == {"reference": {1: 100.0, 2: 90.0, 3: 80.0}}
    p = write_s1(tmp_path / "s1b.csv", [(c, 1, 5) for c in S1_ALL if c != "R1c"])
    got = P.load_s1(str(p))[0]
    assert {v: s[1] for v, s in got.items()} == {v: 5.0 for v in S1_ALL.values()}


def test_unknown_s1_cell_refused(env, capsys):
    write_s1(env["tmp"] / "s1.csv", [("R1", 1, 100), ("RA9", 1, 50)])
    assert P.main(argv(env)) == 1
    assert "unknown cell 'RA9'" in capsys.readouterr().out


def test_duplicate_s1_seed_refused(env, capsys):
    write_s1(env["tmp"] / "s1.csv", [("R1", 1, 100), ("R1c", 1, 50)])
    assert P.main(argv(env)) == 1
    assert "appears twice" in capsys.readouterr().out


def test_missing_s1_csv_refused_without_the_flag(env, capsys):
    os.remove(env["s1"])
    assert P.main(argv(env)) == 1
    assert "does not exist" in capsys.readouterr().out
    assert not (env["out"] / "recipe.pdf").exists()


def test_missing_s1_csv_with_the_flag_draws_panel_a_empty(env, capsys):
    os.remove(env["s1"])
    assert P.main(argv(env, "--allow-missing-s1", "--check")) == 0
    out = capsys.readouterr().out
    assert "panel (a) is drawn empty" in out and "--check: OK" in out
    fig = P.build(*P.load_s1(env["s1"], True)[:1], P.load_s4(env["s4"], env["extra"])[0])
    pts, _, _, _ = P.plotted(fig)
    assert not [k for k in pts if k[0] == "a"] and [k for k in pts if k[0] == "b"]


def test_non_s4_payload_of_an_s4_cell_refused(env, capsys):
    (env["tmp"] / "grid" / "grid_RB1_s2_F.json").write_text(json.dumps(payload(scenario="S1")))
    assert P.main(argv(env)) == 1
    assert "scenario 'S1', expected 'S4'" in capsys.readouterr().out


def test_wrong_reward_mode_refused(env, capsys):
    (env["tmp"] / "grid" / "grid_RBA3_s1_F.json").write_text(json.dumps(payload(reward_mode="dnorm")))
    assert P.main(argv(env)) == 1
    assert "reward_mode 'dnorm'" in capsys.readouterr().out
    (env["tmp"] / "grid" / "grid_RBA3_s1_F.json").write_text(json.dumps(payload(reward_mode=None)))
    assert P.main(argv(env)) == 1


def test_unknown_payload_cell_refused(env, capsys):
    (env["tmp"] / "grid" / "grid_ZZ9_s1_F.json").write_text(json.dumps(payload()))
    assert P.main(argv(env)) == 1
    assert "unknown cell 'ZZ9'" in capsys.readouterr().out


def test_s1_payloads_are_ignored_and_reported(env, capsys):
    for cell, s in (("R1", 1), ("RA5", 2), ("R2", 1)):
        (env["tmp"] / "grid" / f"grid_{cell}_s{s}_F.json").write_text(json.dumps(payload(scenario="S1", reward_mode=None)))
    assert P.main(argv(env, "--check")) == 0
    out = capsys.readouterr().out
    assert "ignored (S1 cells, not S4): R1 s1, R2 s1, RA5 s2" in out


def test_an_s1_cell_payload_claiming_s4_is_refused(env, capsys):
    (env["tmp"] / "grid" / "grid_RA5_s2_F.json").write_text(json.dumps(payload(scenario="S4")))
    assert P.main(argv(env)) == 1


def test_extra_variant_with_its_own_payload_refused(env, capsys):
    write_extra(env["tmp"] / "extra.csv", [("reference", 1, 0), ("2048 config", 1, 100), ("2048 config", 2, 100)])
    # an extra row may only name the two variants without a payload
    bad = write_extra(env["tmp"] / "extra2.csv", [("no entropy", 1, 0)])
    env["extra"] = str(bad)
    assert P.main(argv(env)) == 1
    assert "not one of" in capsys.readouterr().out


def test_tampered_plotted_value_fails_check_via_the_loader(env, monkeypatch, capsys):
    real = P.load_s4

    def tampered(d, e):
        data, ign = real(d, e)
        data["no entropy"][2] += 1.0
        return data, ign

    monkeypatch.setattr(P, "load_s4", tampered)
    assert P.main(argv(env, "--check")) == 1
    out = capsys.readouterr().out
    assert "no entropy s2: plotted 21.0 != payload 20.0" in out and "--check: FAIL" in out


def test_tampered_point_in_the_drawn_figure_fails_check(env, monkeypatch, capsys):
    real = P.build

    def tampered(s1, s4, flags=None):
        fig = real(s1, s4, flags)
        for c in fig.axes[1].collections:
            if c.get_gid() == "b|reward norm|3":
                c.set_offsets([[50.0, c.get_offsets()[0][1]]])
        return fig

    monkeypatch.setattr(P, "build", tampered)
    assert P.main(argv(env, "--check")) == 1
    assert "reward norm s3: plotted 50.0" in capsys.readouterr().out


def test_tampered_s1_point_fails_check(env, monkeypatch, capsys):
    real = P.build

    def tampered(s1, s4, flags=None):
        fig = real(s1, s4, flags)
        for c in fig.axes[0].collections:
            if c.get_gid() == "a|ELU|1":
                c.set_offsets([[99.0, c.get_offsets()[0][1]]])
        return fig

    monkeypatch.setattr(P, "build", tampered)
    assert P.main(argv(env, "--check")) == 1
    assert "S1 ELU s1" in capsys.readouterr().out


def test_payload_changed_after_plotting_is_caught(env, monkeypatch, capsys):
    real = P.build

    def rewrite(s1, s4, flags=None):          # the file on disk moves between load and check
        (env["tmp"] / "grid" / "grid_RB2_s1_F.json").write_text(json.dumps(payload(value=3.0)))
        return real(s1, s4, flags)

    monkeypatch.setattr(P, "build", rewrite)
    assert P.main(argv(env, "--check")) == 1
    assert "20M s1: plotted" in capsys.readouterr().out


def test_extra_rows_must_equal_table_s22(env, capsys):
    write_extra(env["tmp"] / "extra.csv", [("reference", 1, 0), ("reference", 2, 0), ("reference", 3, 1)]
                + [("2048 config", s, 100) for s in range(1, 6)])
    assert P.main(argv(env, "--check")) == 1
    assert "extra CSV 'reference'" in capsys.readouterr().out
    write_extra(env["tmp"] / "extra.csv", [("reference", s, 0) for s in (1, 2, 3)] + [("2048 config", s, 100) for s in range(1, 5)])
    assert P.main(argv(env, "--check")) == 1       # four seeds instead of five
    assert "extra CSV '2048 config'" in capsys.readouterr().out


def test_table_s22_row_missing_fails_check(env, capsys):
    open(env["supp"], "w").write(SUPP.replace("none (reference)", "none"))
    assert P.main(argv(env, "--check")) == 1
    assert "no row for 'reference'" in capsys.readouterr().out


def test_cell_set_checks(env, capsys):
    os.remove(env["tmp"] / "grid" / "grid_RB2_s1_F.json")
    os.remove(env["tmp"] / "grid" / "grid_RB2_s2_F.json")
    os.remove(env["tmp"] / "grid" / "grid_RB2_s3_F.json")
    assert P.main(argv(env, "--check")) == 1
    assert "S4 cell RB2 has no payload" in capsys.readouterr().out


def test_variant_order_check(env, monkeypatch, capsys):
    swapped = list(P.VARIANTS)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    monkeypatch.setattr(P, "VARIANTS", swapped)
    assert P.main(argv(env, "--check")) == 1
    assert "fixed order" in capsys.readouterr().out


def test_cell_map_change_fails_check(env, monkeypatch, capsys):
    m = dict(P.S1_CELLS)
    m["RA9"] = "ELU"
    monkeypatch.setattr(P, "S1_CELLS", m)
    assert P.main(argv(env, "--check")) == 1
    assert "S1 cell set changed" in capsys.readouterr().out


def test_lettering_and_printed_size_are_checked(env, monkeypatch, capsys):
    real = P.build

    def big(s1, s4, flags=None):
        fig = real(s1, s4, flags)
        fig.axes[0].set_xlabel("S1 evaluation Reach (%)", fontsize=11)
        return fig

    monkeypatch.setattr(P, "build", big)
    assert P.main(argv(env, "--check")) == 1
    assert "11 pt" in capsys.readouterr().out


def test_printed_size_in_range_for_the_real_layout(env):
    s1, flags = P.load_s1(env["s1"])
    s4, _ = P.load_s4(env["s4"], env["extra"])
    fig = P.build(s1, s4, flags)
    assert L.figure_problems(fig, "recipe") == []


@pytest.mark.parametrize("text,want", [("0 0 0", {1: 0.0, 2: 0.0, 3: 0.0}), ("100 on seeds 1--5$^{a}$", {s: 100.0 for s in range(1, 6)}),
                                       ("--", {}), ("95 17 88", {1: 95.0, 2: 17.0, 3: 88.0})])
def test_parse_s4_cell(text, want):
    assert P.parse_s4_cell(text) == want


def test_parse_s4_cell_refuses_garbage():
    with pytest.raises(P.RecipeError):
        P.parse_s4_cell("about 3")


def test_real_table_s22_agrees_with_the_extra_rows(tmp_path):
    supp = os.path.join(L.ROOT, "analysis", "inputs", "supp_moved_r14.tex")   # r14: the recipe table moved out of the supplement
    extra = P.load_extra(str(write_extra(tmp_path / "e.csv")))
    assert P.extra_vs_table_problems(extra, supp) == []


def test_n_labels_clear_the_dots_and_seed_stacks_stay_inside_their_row(env):
    """N20 (2026-10-30): the n labels sit well right of the dots at 100 %, and a five-seed stack does not reach the next row."""
    s1, flags = P.load_s1(env["s1"])
    s4, _ = P.load_s4(env["s4"], env["extra"])
    fig = P.build(s1, s4, flags)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ax = fig.axes[0]
    lo, hi = ax.get_ylim()
    pitch = ax.get_window_extent(r).height / abs(hi - lo) * 72 / fig.dpi        # points per row
    dot_pt = 10 ** 0.5                                                           # marker area 10 pt^2: diameter in points
    assert 4 * P.DY * pitch + dot_pt <= 0.9 * pitch, (P.DY, pitch)               # an n = 5 stack leaves a clear margin to the next row
    x100 = ax.transData.transform((100, 0))[0]
    for a in fig.axes[:2]:
        for t in a.texts:
            if t.get_text().startswith("n = "):
                gap = (t.get_window_extent(r).x0 - a.transData.transform((100, 0))[0]) * 72 / fig.dpi
                assert gap >= dot_pt / 2 + 3.5, gap                                # at least 3.5 pt of white between a dot at 100 and the label
