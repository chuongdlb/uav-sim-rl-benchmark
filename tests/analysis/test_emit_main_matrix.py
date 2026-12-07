"""emit_main_matrix, retired as a main-text table (2026-11-24: Table 4 became the heat map, main.tex has no V6_MAIN_MATRIX block): --check and
--paste refuse. What the heat map imports stays tested: the rows (r95: a PPO block and a TD3 block, a row per scenario S1-S8 named by
figlib_v6.SCEN_NAME, a column per stack; a cell is the final five-seed mean $\\pm$ SD with the best-checkpoint mean in gray below it, one
decimal kept), bold (the final value only, r97) for a stack detected ahead of at least one other stack at the final checkpoint, the seed count
(k/5) in place of the SD on S1, S3, S4 and S7, a darker gray line (black!70), a raised dagger on S5/S6 cells whose mean is not 10 points above
the blind floor and a double dagger on ProjectAirSim S3 TD3, the refusal of an incomplete or unreadable source and of a cell without its SD,
and --final-only. Synthetic blocks, plus one read of the real files."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_main_matrix as E  # noqa: E402

sys.path.insert(0, os.path.join(E.ROOT, "experiments"))
import test_plot_v6_heatmap as TH  # noqa: E402  (synthetic V6_MATRIX / V6_ORDERINGS blocks)

H = E.H


def cell(fin, best, bold=False, sd="0.0"):
    f = f"\\textbf{{{fin}$\\pm${sd}}}" if bold else f"{fin}$\\pm${sd}"
    return f"\\makecell[r]{{{f}\\\\{{\\scriptsize {best}}}}}"


def supp(override=None):
    """A V6_MATRIX block with every cell 0.0 / 0.0 (SD 0.0) except those in override {(sc, algo, stack): (fin, best[, sd])}."""
    override = override or {}
    lines = []
    for sc in H.SCENS:
        for algo in H.ALGOS:
            label = f"\\makecell[l]{{{sc} name\\\\(Reach\\%)}}" if algo == "ppo" else ""
            cells = []
            for k in H.STACKS:
                fin, best, *sd = override.get((sc, algo, k), ("0.0", "0.0"))
                cells.append(cell(fin, best, sd=sd[0] if sd else "0.0"))
            lines.append(f"{label} & {algo.upper()} & " + " & ".join(cells) + " \\\\")
    return "x\n%% V6_MATRIX_BEGIN (generated)\n" + "\n".join(lines) + "\n%% V6_MATRIX_END\ny"


def grid(rows):
    """{(sc, algo, stack): cell text} of the table (r95): a header row per algorithm, then one row per scenario (H.SCENS order, named by
    figlib_v6.SCEN_NAME) with one cell per stack in H.STACKS order."""
    out, algo = {}, None
    names = {v: s for s, v in E.L.SCEN_NAME.items()}
    for r in rows:
        r = r.replace("\\addlinespace[3pt]", "")
        if r.startswith("\\multicolumn"):
            algo = "ppo" if "PPO" in r else "td3"
            continue
        fields = r[:-len(" \\\\")].split(" & ")
        assert fields[0] in names, fields[0]
        assert len(fields) == 1 + len(H.STACKS), fields
        for k, c in zip(H.STACKS, fields[1:]):
            out[(names[fields[0]], algo, k)] = c
    return out


def two(fin, best, sd="0.0", mark=""):
    return f"\\makecell[r]{{{fin}$\\pm${sd}{mark}\\\\\\textcolor{{black!70}}{{{best}}}}}"


def kk(fin, best, k, mark="", bold=False):
    """A cell of an S1/S3/S4/S7 row: the seed count in place of the SD."""
    f = f"{fin} ({k}/5)"
    f = f"\\textbf{{{f}}}" if bold else f
    return f"\\makecell[r]{{{f}{mark}\\\\\\textcolor{{black!70}}{{{best}}}}}"


def seeds_of(cells, override=None):
    """Five per-seed finals for every run cell, all equal to the printed final mean, except the cells of `override`."""
    override = override or {}
    return {k: override.get(k, [float(c[0])] * 5) for k, c in cells.items() if c is not None}


def rows_of(text, **kw):
    """The printed rows of a synthetic supplement, with seeds equal to the printed means unless `seeds` says otherwise."""
    cells, metric = E.parse(text)
    return E.rows(cells, metric, **{"seeds": seeds_of(cells), **kw})


def test_rows_are_a_ppo_and_a_td3_block_with_a_row_per_scenario_and_final_over_best():
    cells, metric = E.parse(supp({("S1", "ppo", "cf"): ("80.0", "92.6", "44.7"), ("S4", "td3", "il"): ("39.8", "39.0", "54.5"),
                                  ("S2", "ppo", "gpb"): ("100.0", "99.0", "0.7")}))
    seeds = seeds_of(cells, {("S1", "ppo", "cf"): [0.0, 100.0, 100.0, 100.0, 100.0], ("S4", "td3", "il"): [100.0, 99.0, 0.0, 0.0, 0.0]})
    rows = E.rows(cells, metric, seeds=seeds)
    n = len(H.SCENS)
    assert len(rows) == 2 * (1 + n) == 18
    assert rows[0] == "\\multicolumn{6}{@{}l}{\\textbf{PPO}} \\\\" and rows[1 + n] == "\\multicolumn{6}{@{}l}{\\textbf{TD3}} \\\\"
    assert [r.split(" & ")[0] for r in rows[1:1 + n]] == [E.L.SCEN_NAME[sc] for sc in H.SCENS]
    assert [r.split(" & ")[0] for r in rows[2 + n:]] == [E.L.SCEN_NAME[sc] for sc in H.SCENS]
    assert all(r.count(" & ") == len(H.STACKS) for r in rows if not r.startswith("\\multicolumn"))
    g = grid(rows)
    assert len(g) == 80
    assert g[("S1", "ppo", "cf")] == kk("80.0", "92.6", 4)                           # S1: seeds at or above 50 in place of the SD
    assert g[("S4", "td3", "il")] == kk("39.8", "39.0", 2)
    assert g[("S2", "ppo", "gpb")] == two("100.0", "99.0", "0.7")                    # S2 keeps the SD
    assert g[("S8", "td3", "pas")] == two("0.0", "0.0")                              # one decimal kept: no ".0" stripping
    assert not any("$^{*}$" in r or "*" in r for r in rows)                          # r73g H1: no asterisk anywhere
    assert rows[n].endswith("\\\\\\addlinespace[3pt]") and rows[-1].endswith(" \\\\") and "addlinespace" not in rows[-1]
    assert "addlinespace" not in "".join(rows[:n] + rows[n + 1:-1])                  # only the last PPO row carries the gap
    assert "scriptsize" not in "".join(rows)                                         # one 8 pt size: the journal minimum


def test_seed_counts_replace_the_sd_on_s1_s3_s4_s7_only():
    rows = rows_of(supp())
    g = grid(rows)
    for (sc, algo, k), c in g.items():
        if sc in ("S1", "S3", "S4", "S7"):
            assert "(0/5)" in c and "$\\pm$" not in c, (sc, algo, k, c)
        else:
            assert "$\\pm$" in c and "/5)" not in c, (sc, algo, k, c)
    assert E.COUNT_SC == ("S1", "S3", "S4", "S7")


def test_the_seed_count_is_the_number_of_seeds_at_or_above_50():
    cells, metric = E.parse(supp({("S7", "ppo", "fm"): ("49.9", "0.0", "1.0")}))
    for vals, k in (([49.9] * 5, 0), ([50.0, 49.99, 50.01, 0.0, 100.0], 3), ([100.0] * 5, 5)):
        c = dict(cells)
        c[("S7", "ppo", "fm")] = (f"{sum(vals) / 5:.1f}", "0.0", "1.0")
        s = seeds_of(c, {("S7", "ppo", "fm"): vals})
        assert grid(E.rows(c, metric, seeds=s))[("S7", "ppo", "fm")].split("\\\\")[0].endswith(f"({k}/5)"), (vals, k)


def test_a_count_row_without_per_seed_finals_or_with_other_means_is_refused():
    cells, metric = E.parse(supp())
    for bad in ({}, {k: v for k, v in seeds_of(cells).items() if k != ("S1", "ppo", "gpb")},
                seeds_of(cells, {("S1", "ppo", "gpb"): [10.0] * 5})):
        try:
            E.rows(cells, metric, seeds=bad)
            assert False, "must refuse"
        except ValueError as e:
            assert "per-seed finals" in str(e)


def test_gray_line_is_black_70_and_never_bold():
    assert E.GRAY == "black!70"
    rows = rows_of(supp(), lead={(sc, a): set(E.H.STACKS) for sc in E.H.SCENS for a in E.H.ALGOS})
    assert "black!55" not in "".join(rows) and "black!70" in "".join(rows)
    for c in grid(rows).values():
        gray = c.split("\\textcolor{black!70}{")[1]
        assert "\\textbf" not in gray                                               # r97: the best mean is not bold
    assert all("\\textbf{" in c.split("\\\\")[0] for c in grid(rows).values())     # the final value is


def test_bold_marks_are_dropped_from_the_source_and_a_not_run_cell_prints_a_dash():
    s = supp({("S2", "ppo", "fm"): ("100.0", "100.0")}).replace(cell("100.0", "100.0"), cell("100.0", "\\textbf{100.0}", bold=True, sd="3.4"))
    s = s.replace(cell("0.0", "0.0") + " \\\\", "\\makecell[r]{--\\\\{\\scriptsize --}} \\\\", 1)
    g = grid(rows_of(s))
    assert g[("S1", "ppo", "pas")] == "--"
    assert g[("S2", "ppo", "fm")] == two("100.0", "100.0", "3.4")


def test_parse_returns_final_best_and_sd_strings_and_none_for_not_run():
    s = supp({("S3", "td3", "il"): ("12.3", "45.6", "7.8")}).replace(cell("0.0", "0.0") + " \\\\", "\\makecell[r]{--\\\\{\\scriptsize --}} \\\\", 1)
    cells, metric = E.parse(s)
    assert cells[("S3", "td3", "il")] == ("12.3", "45.6", "7.8") and cells[("S1", "ppo", "pas")] is None
    assert metric["S1"] == "Reach %" or metric["S1"].startswith("Reach")


def test_cell_prints_one_decimal_bold_wraps_the_final_value_only_and_refuses_other_forms():
    assert E.cell(("100.0", "90.6", "0.0"), False) == two("100.0", "90.6", "0.0")
    assert E.cell(("80.0", "92.6", "44.7"), True) == "\\makecell[r]{\\textbf{80.0$\\pm$44.7}\\\\\\textcolor{black!70}{92.6}}"
    assert E.cell(("80.0", "92.6", "44.7"), True, k=(4, 5)) == "\\makecell[r]{\\textbf{80.0 (4/5)}\\\\\\textcolor{black!70}{92.6}}"
    assert E.cell(("80.0", "92.6", "44.7"), False, mark=E.DAGGER) == two("80.0", "92.6", "44.7", "$^{\\dagger}$")
    assert E.cell(None, True) == "--"
    for bad in (("100.00", "90.6", "0.0"), ("100.0", "n/a", "0.0"), ("100.0", "90.6", "0.00"), ("100.0", "90.6", "")):   # not one-decimal
        try:
            E.cell(bad, False)
            assert False, f"{bad} must refuse"
        except ValueError:
            pass


def test_an_incomplete_or_unreadable_source_refuses(tmp_path):
    bad = supp().replace(" & TD3 & ", " & SAC & ", 1)
    try:
        E.parse(bad)
        assert False, "an unknown algorithm row must refuse"
    except ValueError:
        pass
    p = tmp_path / "supp.tex"
    p.write_text("no matrix here", encoding="utf-8")
    assert E.main(["--supp", str(p)]) == 1


def test_a_cell_missing_its_sd_is_refused(tmp_path):
    empty_sd = supp().replace("$\\pm$0.0", "$\\pm$", 1)                              # the SD after the sign is empty
    try:
        E.parse(empty_sd)
        assert False, "a cell with an empty SD must refuse"
    except ValueError as e:
        assert "no final SD" in str(e)
    no_pm = supp().replace("0.0$\\pm$0.0", "0.0", 1)                                   # no sign and no SD at all
    try:
        E.parse(no_pm)
        assert False, "a cell with no SD must refuse"
    except ValueError:
        pass
    for name, text in (("empty", empty_sd), ("nopm", no_pm)):
        p = tmp_path / f"{name}.tex"
        p.write_text(text, encoding="utf-8")
        assert E.main(["--supp", str(p)]) == 1                                                # the CLI refuses rather than prints


def test_the_real_block_matches_the_supplement():
    """Real files: the supplement's matrix block parses, the per-seed finals average to every printed mean (80 cells), and the printed
    block passes --check against a copy of main.tex with the emitted rows pasted in (the real main.tex is the maintainer's)."""
    supp_text = open(E.SUPP, encoding="utf-8").read()
    cells, _ = E.parse(supp_text)
    # ROTOR (2026-11-28): CrazyFlow S8 PPO is task_cf_motor_ppo, finals 91/91/92/94/94 (92.4, SD 1.5), best 87/87/88/90/87 (87.8); the
    # attitude row's 93.4 / 89.4 / 1.1 moved to RQ2. A pending TD3 cell parses as None
    assert cells[("S4", "ppo", "fm")] == ("100.0", "90.6", "0.0") and cells[("S8", "ppo", "cf")] == ("92.4", "87.8", "1.5")
    # fold-td3 (2026-11-29): the TD3 rotor cells are filled, so no cell parses as None
    assert cells[("S1", "td3", "cf")] == ("0.0", "0.0", "0.0") and cells[("S8", "td3", "gpb")] is not None
    assert not [k for k, v in cells.items() if v is None]
    assert E.seed_problems(cells, E.per_seed_finals()) == []
    assert E.relabel_ok()


def test_check_and_paste_are_retired_and_main_tex_holds_no_matrix_block(tmp_path, capsys):
    """The main matrix is a figure: --check and --paste refuse with the reason (exit 1), whatever the other arguments, and write nothing; main.tex
    holds no V6_MAIN_MATRIX block any more (the heat map reads the supplement's V6_MATRIX block)."""
    text = open(E.MAIN, encoding="utf-8").read()
    assert "V6_MAIN_MATRIX" not in text
    m = tmp_path / "main.tex"
    m.write_text(text, encoding="utf-8")
    for flag in ("--check", "--paste"):
        assert E.main([flag, "--main", str(m)]) == 1
        assert "retired: the main matrix is a figure" in capsys.readouterr().out
    assert m.read_text(encoding="utf-8") == text
    assert E.main(["--final-only", "--check"]) == 1


def test_the_orderings_block_gives_the_pairs_the_data_gives_on_all_16_rows():
    """Bold comes from the supplement's V6_ORDERINGS block while the counts and daggers come from the per-seed table; the two sources agree:
    the stacks ahead of another stack in the block are the A of the detected pairs recomputed from the five per-seed finals."""
    import emit_v6_scoring as S
    import emit_v6_tables as T
    C = T.cells(T.load())
    ah = E.ahead(open(E.SUPP, encoding="utf-8").read())
    assert len(ah) == 16
    for sc in H.SCENS:
        for al in H.ALGOS:
            assert {a for a, _ in S.detected_pairs(S.row_seeds(C, sc, al))} == ah[(sc, al)], (sc, al)


def bold_of(rows):
    """{(sc, algo, stack)} of the bold cells of the printed rows."""
    return {k for k, c in grid(rows).items() if "\\textbf{" in c}


def world(vals, pairs):
    text = TH.matrix_text(vals) + "junk\n" + TH.orderings_text(pairs)
    return text, rows_of(text, lead=E.ahead(text))


def test_a_stack_detected_ahead_of_another_is_bold_and_only_the_final_value():
    vals = {("S3", "td3", k): v for k, v in zip(E.H.STACKS, ("99.4", "50.0", "40.0", "30.0", "20.0"))}
    text, rows = world(vals, {("S3", "td3"): "GP$>$CF, GP$>$FM, GP$>$IL, GP$>$PA"})
    assert bold_of(rows) == {("S3", "td3", "gpb")}
    assert grid(rows)[("S3", "td3", "gpb")] == "\\makecell[r]{\\textbf{99.4 (5/5)}\\\\\\textcolor{black!70}{5.0}}"   # the gray best is not bold
    assert grid(rows)[("S3", "td3", "cf")] == kk("50.0", "5.0", 5)


def test_a_stack_that_is_beaten_but_also_ahead_of_another_is_bold_a_stack_only_beaten_is_not():
    """r97: bold is 'ahead of at least one other', not 'in the leading group': FM is beaten by CF but ahead of IL, so it is bold; IL is not."""
    vals = {("S5", "ppo", k): "50.0" for k in E.H.STACKS}
    text, rows = world(vals, {("S5", "ppo"): "CF$>$FM, FM$>$IL, CF$>$IL"})
    assert bold_of(rows) == {("S5", "ppo", "cf"), ("S5", "ppo", "fm")}


def test_a_stack_no_pair_names_as_ahead_is_not_bold_even_when_no_one_is_ahead_of_it():
    vals = {("S4", "ppo", k): "50.0" for k in E.H.STACKS}
    text, rows = world(vals, {("S4", "ppo"): "FM$>$IL, PA$>$IL, CF$>$IL"})
    assert bold_of(rows) == {("S4", "ppo", k) for k in ("cf", "fm", "pas")}            # GP is ahead of none, IL is beaten (the r96 rule bolded GP)


def test_rows_with_no_detected_pair_have_no_bold():
    vals = {("S1", "ppo", k): "100.0" for k in E.H.STACKS}
    for pairs in ({}, {("S1", "ppo"): "all at floor"}, {("S1", "ppo"): "none$^{\\ddagger}$"}):
        text, rows = world(vals, pairs)
        assert bold_of(rows) == set(), pairs


def test_ahead_reads_the_a_of_every_pair():
    text = TH.matrix_text({}) + "junk\n" + TH.orderings_text({("S3", "td3"): "GP$>$CF, PA$>$CF", ("S5", "ppo"): "GP$>$PA"})
    a = E.ahead(text)
    assert a[("S3", "td3")] == {"gpb", "pas"} and a[("S5", "ppo")] == {"gpb"} and a[("S1", "ppo")] == set()


def test_the_real_bold_cells_are_the_stacks_ahead_of_another_in_the_orderings_block():
    supp_text = open(E.SUPP, encoding="utf-8").read()
    ah = E.ahead(supp_text)
    rows = E.rows(*E.parse(supp_text), lead=ah, seeds=E.per_seed_finals())
    want = {(sc, a, k) for (sc, a), ks in ah.items() for k in ks}
    assert bold_of(rows) == want and 0 < len(want) < 80
    assert not any(bold_of(rows) & {(sc, a, k) for k in E.H.STACKS}
                   for (sc, a), o in E.H.parse_orderings(supp_text).items() if not o["pairs"])


# --- r97: the daggers
def marks_of(over, algo="ppo", relabel=False):
    """{(sc, algo, stack): raised mark} for synthetic final means `over` {(sc, algo, stack): mean string} (best 0.0, SD 1.0)."""
    cells, metric = E.parse(supp({k: (v, "0.0", "1.0") for k, v in over.items()}))
    g = grid(E.rows(cells, metric, seeds=seeds_of(cells), relabel=relabel))
    return {k: ("dd" if E.DDAGGER in c else "d" if E.DAGGER in c else "") for k, c in g.items()}


def test_the_floors_are_the_ones_the_paper_prints():
    fl = E.BF.floors()
    assert [fl[(s, "S5")] for s in E.H.STACKS] == [22.0, 37.0, 38.0, 37.0, 37.0]
    assert [fl[(s, "S6")] for s in E.H.STACKS] == [28.0, 44.0, 3.0, 20.0, 44.0]      # CrazyFlow's S6 floor is the per-rotor PID blind score, 44 (43 on the attitude interface)


def test_dagger_marks_an_s5_or_s6_final_mean_below_floor_plus_10():
    mk = marks_of({("S5", "ppo", "fm"): "47.9", ("S6", "ppo", "cf"): "52.9", ("S6", "ppo", "pas"): "53.9",
                   ("S5", "ppo", "gpb"): "31.9", ("S6", "td3", "il"): "30.0"})
    assert mk[("S5", "ppo", "fm")] == ""           # 47.9 - 38 = 9.9, but no seed at 50 and not bold: nothing reads as success
    assert mk[("S6", "ppo", "cf")] == "d"          # 52.9 - 43 = 9.9, seeds at 52.9
    assert mk[("S6", "ppo", "pas")] == "d"         # 53.9 - 44 = 9.9
    assert mk[("S5", "ppo", "gpb")] == ""          # 31.9 - 22 = 9.9, no seed at 50
    assert mk[("S6", "td3", "il")] == ""           # 30.0 - 20 = 10.0: exactly at the margin passes


def test_dagger_does_not_mark_a_cell_at_or_above_floor_plus_10():
    mk = marks_of({("S5", "ppo", "fm"): "48.0", ("S6", "ppo", "cf"): "54.0", ("S5", "ppo", "gpb"): "71.2"})
    assert mk[("S5", "ppo", "fm")] == mk[("S6", "ppo", "cf")] == mk[("S5", "ppo", "gpb")] == ""


def test_other_scenarios_never_carry_a_dagger_whatever_their_mean():
    mk = marks_of({(sc, a, k): "0.0" for sc in ("S1", "S2", "S3", "S4", "S7", "S8") for a in ("ppo", "td3") for k in E.H.STACKS})
    assert all(m == "" for (sc, a, k), m in mk.items() if sc not in ("S5", "S6"))
    assert all(m == "" for (sc, a, k), m in mk.items() if sc in ("S5", "S6"))        # a 0.0 cell reads as no success: no dagger


def test_the_double_dagger_marks_pas_s3_td3_only_and_keeps_the_value():
    mk = marks_of({}, relabel=True)
    assert [k for k, m in mk.items() if m == "dd"] == [("S3", "td3", "pas")]
    cells, metric = E.parse(supp())
    g = grid(E.rows(cells, metric, seeds=seeds_of(cells), relabel=True))
    assert g[("S3", "td3", "pas")] == kk("0.0", "0.0", 0, mark=E.DDAGGER)           # the value stays 0.0
    assert E.DDAGGER not in "".join(grid(E.rows(cells, metric, seeds=seeds_of(cells))).values())   # no relabel record, no mark


def test_the_double_dagger_needs_the_relabel_record_to_hold(tmp_path, monkeypatch):
    import json
    assert E.relabel_ok()
    d = json.load(open(E.RELABEL, encoding="utf-8"))
    d["checkpoints"]["rl5m"]["values"][0] = 49.0
    p = tmp_path / "relabel.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    assert E.relabel_ok(str(p)) is False
    monkeypatch.setattr(E, "relabel_ok", lambda path=None: False)
    assert E.main([]) == 1                                                            # refuses to print an unfounded mark


def test_dagger_marks_a_bold_cell_below_floor_plus_10_without_a_seed_at_50():
    cells, metric = E.parse(supp({("S5", "td3", "fm"): ("38.2", "0.0", "1.0")}))
    seeds = seeds_of(cells)
    mk = E.marks(cells, seeds, False, {("S5", "td3"): ("fm",)})
    assert mk[("S5", "td3", "fm")] == E.DAGGER
    assert ("S5", "td3", "fm") not in E.marks(cells, seeds, False, {})


# --- r98: --final-only, one line per cell
FO = ("S1", "S3", "S4", "S7")


def final_only_grid(over=None, relabel=False, lead=None, seeds=None):
    cells, metric = E.parse(supp(over))
    return grid(E.rows(cells, metric, seeds=seeds or seeds_of(cells), relabel=relabel, lead=lead or {}, final_only=True)), cells


def test_final_only_prints_mean_and_sd_on_one_line_on_every_row_without_bold_or_gray():
    g, cells = final_only_grid({("S1", "ppo", "cf"): ("80.0", "92.6", "44.7"), ("S4", "td3", "il"): ("39.8", "39.0", "54.5"),
                                ("S2", "ppo", "gpb"): ("100.0", "99.0", "0.7")},
                               lead={("S1", "ppo"): ("cf",), ("S2", "ppo"): ("gpb",)})
    assert len(g) == 80
    assert g[("S1", "ppo", "cf")].startswith("80.0$\\pm$44.7")                       # the SD on S1 too (no k/5)
    assert g[("S4", "td3", "il")].startswith("39.8$\\pm$54.5")
    assert g[("S2", "ppo", "gpb")].startswith("100.0$\\pm$0.7")
    for key, c in g.items():
        assert "$\\pm$" in c and "/5)" not in c, key                                  # SD on every row, no seed count
        assert "textbf" not in c and "makecell" not in c and "textcolor" not in c and "\\\\" not in c, key    # one line, no bold, no gray
    assert not any("best" in c for c in g.values())


def test_final_only_marks_keep_the_daggers_and_unmarked_cells_hold_their_width():
    seeds_over = {("S5", "td3", "fm"): ("38.2", "0.0", "1.0"), ("S3", "ppo", "gpb"): ("20.0", "20.0", "44.7")}
    cells, metric = E.parse(supp(seeds_over))
    seeds = seeds_of(cells, {("S5", "td3", "fm"): [38.2, 38.2, 38.2, 38.2, 38.2]})
    g, _ = final_only_grid(seeds_over, relabel=True, seeds=seeds, lead={("S5", "td3"): ("fm",)})
    assert g[("S5", "td3", "fm")] == f"38.2$\\pm$1.0{E.DAGGER}"                       # bold-less, the dagger as in the table
    assert g[("S3", "td3", "pas")] == f"0.0$\\pm$0.0{E.DDAGGER}"                      # the relabel double dagger, value unchanged
    assert g[("S1", "ppo", "gpb")] == f"0.0$\\pm$0.0{E.PHANTOM}"                      # unmarked: an invisible dagger keeps the column aligned
    assert E.DAGGER not in g[("S1", "ppo", "gpb")] and E.DDAGGER not in g[("S1", "ppo", "gpb")]


def test_final_only_a_not_run_cell_prints_a_dash():
    cells, metric = E.parse(supp())
    cells[("S5", "td3", "pas")] = None
    rows = E.rows(cells, metric, seeds=seeds_of(cells), final_only=True)
    assert grid(rows)[("S5", "td3", "pas")] == "--"


def test_final_only_still_refuses_seeds_that_do_not_match_the_block():
    cells, metric = E.parse(supp({("S2", "ppo", "gpb"): ("100.0", "99.0", "0.7")}))
    bad = seeds_of(cells, {("S2", "ppo", "gpb"): [0.0] * 5})
    try:
        E.rows(cells, metric, seeds=bad, final_only=True)
        raise AssertionError("no refusal")
    except ValueError:
        pass


def test_final_only_on_the_real_data_agrees_with_the_table_rows(tmp_path):
    """Real files: every cell's final mean and SD equal the two-line table's; the daggers sit on the same cells (6 + the double dagger)."""
    supp_text = open(E.SUPP, encoding="utf-8").read()
    cells, metric = E.parse(supp_text)
    seeds = E.per_seed_finals()
    kw = dict(lead=E.ahead(supp_text), seeds=seeds, relabel=True)
    two_line, one_line = grid(E.rows(cells, metric, **kw)), grid(E.rows(cells, metric, final_only=True, **kw))
    for key, c in cells.items():
        if c is None:                        # ROTOR: a pending TD3 cell
            continue
        fin, _best, sd = c
        assert one_line[key].startswith(f"{fin}$\\pm${sd}"), key
        assert (E.DAGGER in one_line[key]) == (E.DAGGER in two_line[key]) and (E.DDAGGER in one_line[key]) == (E.DDAGGER in two_line[key]), key
    # ROTOR (2026-11-28): cf S5 TD3 and il S6 TD3 are pending; IL-R S5 PPO (43.8 under floor 37 + 10) joins
    assert {k for k, c in one_line.items() if E.DAGGER in c} == {("S5", "ppo", "fm"), ("S6", "ppo", "cf"), ("S5", "ppo", "il"),
                                                               ("S5", "td3", "fm"), ("S5", "td3", "pas")}
    assert {k for k, c in one_line.items() if E.DDAGGER in c} == {("S3", "td3", "pas")}


def test_final_only_is_never_pasted_and_writes_its_out_file(tmp_path, capsys):
    assert E.main(["--final-only", "--paste"]) == 1
    out = tmp_path / "block.tex"
    assert E.main(["--final-only", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.count("\n") == 18 and "makecell" not in text and "textbf{PPO}" in text
