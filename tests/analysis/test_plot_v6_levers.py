"""plot_v6_levers: the one-panel heat map (configurations as rows, five-step purple shade of the five-seed mean, the count of
seeds at or above 50 printed, final with the best-checkpoint count in brackets) reads the same payloads as the recipe table, and
--check notices when it does not: a wrong printed count, a wrong shade step and a missing not-run cell are each reported.

Synthetic data throughout; the end-to-end tests read the real payload directories (read-only) and write nothing.
"""
import os
import random
import subprocess
import sys

import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_levers as M  # noqa: E402

R = M.R
SEEDS = M.SEEDS
ROWS = [c for c, _ in M.ROWS]
# r15 (the PI 2026-11-30): the supplement's figure and the recipe block dropped the 20 M row/column C (FULL_ROWS "ABD", R.SHOWN "AB").
# The synthetic tests below exercise the four-row figure and the three-column block, so the module runs them under the pre-r15
# settings (_four_rows); the real settings are kept here and checked by test_r15_supplement_figure_and_block_have_no_20m.
REAL_FULL_ROWS, REAL_SHOWN = M.FULL_ROWS, R.SHOWN


@pytest.fixture(scope="module", autouse=True)
def _four_rows():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "FULL_ROWS", "".join(ROWS))
        mp.setattr(R, "SHOWN", "ABC")
        yield


def fake_table(seed=0):
    """An emitter Table with synthetic per-seed values (no files)."""
    rnd = random.Random(seed)
    t = R.Table()
    for col, *_ in M.CONF:
        for sc, _ in L.SCEN:
            t.cells[(col, sc)] = {rule: {s: (float(rnd.choice([0, 0, 12.5, 37, 62, 100])), f"fake/{col}{sc}{rule}{s}") for s in SEEDS}
                                  for rule in M.RULES}
    return t


def fake_library(seed=1):
    rnd = random.Random(seed)
    return {(lib, sc, rule): {s: float(rnd.choice([0, 5, 40, 77, 100])) for s in SEEDS}
            for lib, *_ in L.LIB for sc, _ in L.SCEN for rule in M.RULES}


def fake_control(seed=2):
    """{(sc, rule): {seed: value}} for the control's scenarios (all eight since r71), with a best value above the final one in
    places."""
    rnd = random.Random(seed)
    out = {}
    for sc in M.CONTROL_SC:
        fin = {s: float(rnd.choice([0, 20, 55, 100])) for s in SEEDS}
        out[(sc, "final")] = fin
        out[(sc, "best")] = {s: max(v, float(rnd.choice([0, 60, 90]))) for s, v in fin.items()}
    return out


@pytest.fixture(scope="module")
def world():
    t = fake_table()
    A, _ = M.load_a(t)
    T = fake_library()
    D = fake_control()
    text = R.wrap(R.render_rows(t))
    fig = M.build(A, T, D)
    yield {"t": t, "A": A, "T": T, "D": D, "text": text, "fig": fig, "cells": M.parse_block(text)}
    M.plt.close(fig)


def fresh(world, A=None, D=None):
    return M.build(A if A is not None else world["A"], world["T"], D if D is not None else world["D"])


def test_every_cell_is_drawn_with_the_payloads_count_and_shade(world):
    cells, na, course = M.read_cells(world["fig"])
    assert len(cells) == 3 * 8 + 8                                    # rows A-C and, since r71, the control on all scenarios
    exp = M.expected_ac(world["t"])
    exp.update(M.expected_d(world["D"]))
    assert set(cells) == set(exp)
    for key, (m, nf, nb, _n) in exp.items():
        assert cells[key]["bin"] == min(int(m // 20), 4), key
        assert cells[key]["text"] == (str(nf) if nb == nf else f"{nf} ({nb})"), key
    assert na == set()                                                # r71: no not-run dash is left
    assert course == set()                                            # r73g: the dotted course frame is gone (every S4-S8 cell is course or task)


def test_printed_counts_come_from_the_threshold_of_section_3_6():
    assert M.ATTAIN == 50.0
    m, nf, nb = M.cell_summary({"1": 49.9, "2": 50.0, "3": 100.0}, {"1": 80.0, "2": 50.0})
    assert (nf, nb) == (2, 3) and abs(m - (49.9 + 50 + 100) / 3) < 1e-9
    assert M.count_text(2, 3) == "2 (3)" and M.count_text(2, 2) == "2"
    assert [M.mean_bin(x) for x in (0, 19.99, 20, 39.9, 40, 60, 80, 100)] == [0, 0, 1, 1, 2, 3, 4, 4]


def test_block_round_trip_and_check_a_passes(world):
    assert len(world["cells"]) == 24
    assert M.check_table(world["t"], world["cells"]) == []
    assert M.check_a(world["fig"], world["t"], world["cells"], M.emitter_counts(world["t"])) == []
    assert M.check_cells(world["fig"], M.expected_d(world["D"]), None, rows="D") == []
    assert M.check_marks(world["fig"]) == []


def _alter_cell(text, row_idx, col_idx, part, delta=0.1):
    """Text with one number of one cell of the V6_RECIPE block changed by delta: part 'best' = the \\scriptsize number, 'mean' = the
    first number. Only that cell's span is rewritten."""
    lines = text.splitlines(keepends=True)
    row = lines[1 + row_idx]
    cells = row.split(" & ")
    c = cells[1 + col_idx]
    if part == "best":
        i = c.index("{\\scriptsize ") + len("{\\scriptsize ")
        j = c.index("}", i)
    else:
        i = c.index("{") + 1
        j = c.index("$", i)
    c2 = c[:i] + f"{float(c[i:j]) + delta:.1f}" + c[j:]
    cells[1 + col_idx] = c2
    lines[1 + row_idx] = " & ".join(cells)
    return "".join(lines)


def test_a_deliberately_altered_table_value_is_reported(world):
    for part in ("best", "mean"):
        altered = _alter_cell(world["text"], 0, 0, part)         # S1, configuration A
        assert altered != world["text"]
        bad = M.check_table(world["t"], M.parse_block(altered))
        assert len(bad) == 1 and bad[0].startswith("A S1") and "main.tex" in bad[0], (part, bad)
    altered = _alter_cell(world["text"], 4, 2, "best")           # S5, configuration C
    bad = M.check_table(world["t"], M.parse_block(altered))
    assert len(bad) == 1 and bad[0].startswith("C S5")


def _cell_artists(fig, cid, sc):
    rect = next(a for a in fig.findobj(M.Rectangle) if a.get_gid() == f"cell|{cid}|{sc}")
    txt = next(a for a in fig.findobj(M.Text) if a.get_gid() == f"cnt|{cid}|{sc}")
    return rect, txt


def _seed_above_50(world, cid, sc):
    return next(s for s in SEEDS if world["A"][(cid, sc, "final")][s] >= 50)


def test_mutation_a_wrong_printed_count_is_reported(world):
    counts = M.emitter_counts(world["t"])
    cid, sc = next((c, s) for c in "ABC" for s, _ in L.SCEN if any(v >= 50 for v in world["A"][(c, s, "final")].values()))
    # (a) the drawn value changed: one seed that attains is drawn as 0 -> count and probably mean move
    A = {k: dict(v) for k, v in world["A"].items()}
    A[(cid, sc, "final")][_seed_above_50(world, cid, sc)] = 0.0
    fig = fresh(world, A=A)
    try:
        bad = M.check_a(fig, world["t"], world["cells"], counts)
    finally:
        M.plt.close(fig)
    assert any(b.startswith(f"{cid} {sc}: printed seeds") for b in bad), bad
    # (b) the printed text itself edited after drawing
    fig = fresh(world)
    try:
        _r, txt = _cell_artists(fig, cid, sc)
        txt.set_text("9")
        bad = M.check_a(fig, world["t"], world["cells"], counts)
    finally:
        M.plt.close(fig)
    assert len(bad) == 1 and bad[0].startswith(f"{cid} {sc}: printed seeds '9'"), bad
    # (c) a bracket dropped where the best-checkpoint count differs
    differ = [(c, s) for c in "ABC" for s, _ in L.SCEN if "(" in M.read_cells(world["fig"])[0][(c, s)]["text"]]
    if differ:
        c, s = differ[0]
        fig = fresh(world)
        try:
            _r, txt = _cell_artists(fig, c, s)
            txt.set_text(txt.get_text().split(" ")[0])
            bad = M.check_a(fig, world["t"], world["cells"], counts)
        finally:
            M.plt.close(fig)
        assert len(bad) == 1 and "printed seeds" in bad[0], bad


def test_mutation_a_wrong_colour_bin_is_reported(world):
    counts = M.emitter_counts(world["t"])
    for cid, sc in (("A", "S1"), ("C", "S8"), ("B", "S5")):
        fig = fresh(world)
        try:
            rect, _t = _cell_artists(fig, cid, sc)
            k = M.BIN_COLORS.index(M.mcolors.to_hex(rect.get_facecolor()))
            rect.set_facecolor(M.BIN_COLORS[(k + 1) % M.N_BIN])           # the next step of the ramp
            bad = M.check_cells(fig, M.expected_ac(world["t"]), None, rows="ABC")      # payload only, the table link is off
            geo = M.geometry_problems(fig)
        finally:
            M.plt.close(fig)
        assert any(b.startswith(f"{cid} {sc}: shade step") for b in bad), (cid, sc, bad)
        assert geo == []                                                    # a ramp colour out of place is the payload check's catch
    fig = fresh(world)
    try:
        rect, _t = _cell_artists(fig, "B", "S1")
        rect.set_facecolor(L.TABLEAU_BLUE)                                  # not the IsaacLab ramp at all
        assert any("not a step of the IsaacLab purple ramp" in b for b in M.geometry_problems(fig))
        assert any(b.startswith("B S1: shade step None") for b in M.check_a(fig, world["t"], world["cells"], counts))
    finally:
        M.plt.close(fig)
    fig = fresh(world)                                                      # the control row has no table: the payload alone decides
    try:
        rect, _t = _cell_artists(fig, "D", "S4")
        k = M.BIN_COLORS.index(M.mcolors.to_hex(rect.get_facecolor()))
        rect.set_facecolor(M.BIN_COLORS[(k + 2) % M.N_BIN])
        bad = M.check_cells(fig, M.expected_d(world["D"]), None, rows="D")
    finally:
        M.plt.close(fig)
    assert len(bad) == 1 and bad[0].startswith("D S4: shade step"), bad
    A = {k: dict(v) for k, v in world["A"].items()}                         # drawn from a mean in another step
    A[("C", "S3", "final")] = {s: 100.0 for s in SEEDS}
    A[("C", "S3", "best")] = {s: 100.0 for s in SEEDS}
    fig = fresh(world, A=A)
    try:
        bad = M.check_cells(fig, M.expected_ac(world["t"]), None, rows="ABC")
    finally:
        M.plt.close(fig)
    assert any(b.startswith("C S3: shade step") for b in bad), bad


def test_mutation_the_shade_must_also_agree_with_the_printed_table_mean(world):
    cells = dict(world["cells"])
    sc, cid = "S2", "B"
    fm, fs, best = cells[(sc, cid)]
    cells[(sc, cid)] = ("0.0" if float(fm) > 30 else "100.0", fs, best)     # the table says another step than the payload
    bad = M.check_cells(world["fig"], M.expected_ac(world["t"]), cells, rows="ABC")
    assert any(b.startswith("B S2: shade step") and "printed table mean" in b for b in bad), bad


def test_mutation_a_missing_not_run_cell_is_reported(world, monkeypatch):
    assert M.check_marks(world["fig"]) == []
    fig = fresh(world)                                                      # r71: a dash where the control ran is reported
    try:
        extra = fig.axes[0].text(6.5, -4 + 0.5, "\u2013")
        extra.set_gid("na|S7|D")
        assert any("not-run dashes" in b for b in M.check_marks(fig))
    finally:
        M.plt.close(fig)
    # the dash mechanism itself, on a control run on four scenarios (the pre-r71 arm)
    monkeypatch.setattr(M, "CONTROL_SC", ("S1", "S2", "S4", "S8"))
    D4 = {k: v for k, v in world["D"].items() if k[0] in M.CONTROL_SC}
    assert M.check_marks(fresh(world, D=D4)) == []
    for sc in ("S3", "S5", "S6", "S7"):
        fig = fresh(world, D=D4)
        try:
            dash = next(a for a in fig.findobj(M.Text) if a.get_gid() == f"na|{sc}|D")
            dash.remove()
            bad = M.check_marks(fig)
        finally:
            M.plt.close(fig)
        assert len(bad) == 1 and "not-run dashes" in bad[0] and f"'{sc}'" in bad[0], (sc, bad)
    fig = fresh(world, D=D4)                                                # and a dash where the control did run
    try:
        extra = fig.axes[0].text(1.5, -4 + 0.5, "\u2013")
        extra.set_gid("na|S2|D")
        assert any("not-run dashes" in b for b in M.check_marks(fig))
    finally:
        M.plt.close(fig)
    fig = fresh(world)                                                      # r73g: no dotted frame is drawn, and one that is is reported
    try:
        assert not any(a.get_gid() and a.get_gid().startswith("course|") for a in fig.findobj(M.Rectangle))
        assert M.check_marks(fig) == []
        fr = M.Rectangle((5, -4.02), 1.0, 4.04, fill=False)
        fr.set_gid("course|S6")
        fig.axes[0].add_patch(fr)
        assert any("dotted course frames" in b for b in M.check_marks(fig))
    finally:
        M.plt.close(fig)


def test_mutation_a_missing_cell_or_a_missing_seed_is_reported(world):
    counts = M.emitter_counts(world["t"])
    fig = fresh(world)
    try:
        rect, txt = _cell_artists(fig, "C", "S5")
        rect.remove()
        txt.remove()
        bad = M.check_a(fig, world["t"], world["cells"], counts)
    finally:
        M.plt.close(fig)
    assert any(b.startswith("C S5: cell not drawn") for b in bad), bad
    t2 = fake_table()                                                       # the emitter's n and the payload disagree
    del t2.cells[("C", "S5")]["final"]["3"]
    bad = M.check_a(world["fig"], t2, world["cells"], counts)
    assert any(b.startswith("C S5: seeds behind the cell 4 != emitter n (5, 5)") for b in bad), bad


def test_unreadable_block_is_a_problem_not_a_crash(world, monkeypatch):
    monkeypatch.setattr(M.P, "problems", lambda T: [])
    bad = M.problems(world["A"], world["T"], world["t"], "no markers here", fig=world["fig"])
    assert len(bad) == 1 and "unreadable" in bad[0]


def test_problems_is_empty_on_consistent_synthetic_data(world, monkeypatch):
    monkeypatch.setattr(M.P, "problems", lambda T: [])          # the library's own check reads the real summary.json
    assert M.problems(world["A"], world["T"], world["t"], world["text"], fig=world["fig"]) == []


def test_lettering_size_and_one_hue(world):
    assert L.lettering_problems(world["fig"]) == []
    assert L.printed_size_problems(world["fig"], M.NAME) == []
    assert M.COLOR == L.STACK_COLOR["il"] and M.BIN_COLORS[-1] == M.mcolors.to_hex(L.STACK_COLOR["il"])   # one hue, darkest step = the purple
    assert len(set(M.BIN_COLORS)) == M.N_BIN
    texts = [t.get_text() for t in world["fig"].texts] + [t.get_text() for ax in world["fig"].axes for t in ax.texts]
    assert sorted(x for x in texts if x.startswith("(")) == []           # one panel, no panel letter
    assert world["fig"]._suptitle is None


REAL = os.path.join(L.ROOT, "results", "campaign")


@pytest.mark.skipif(not os.path.isdir(REAL), reason="analysis/inputs/campaign not present")
def test_end_to_end_check_on_real_payloads_and_an_altered_main_tex(tmp_path):
    main = os.path.join(L.ROOT, "opendiscovery_ai", "supplementary.tex")
    env = dict(os.environ, FIG_OUT=str(tmp_path))                # nothing is written by --check; belt and braces
    # r73g: the supplement's pasted V6_RECIPE block lags the task-arm emit until the paste step, so the real check runs against a copy
    # of the supplement whose block is the emitter's own current rows
    text = open(main, encoding="utf-8").read()
    m = R.BLOCK_RE.search(text)
    assert m is not None
    text = text[:m.start(2)] + R.render_rows(R.build()) + text[m.end(2):]
    cur = tmp_path / "main_current.tex"
    cur.write_text(text, encoding="utf-8")
    ok = subprocess.run([sys.executable, os.path.join(EXP, "plot_v6_levers.py"), "--check", "--main", str(cur)], capture_output=True,
                        text=True, env=env)
    assert ok.returncode == 0 and "--check: OK" in ok.stdout, ok.stdout + ok.stderr
    m = R.BLOCK_RE.search(text)
    assert "{\\scriptsize 39.4}" in m.group(2)
    alt = tmp_path / "main_altered.tex"
    alt.write_text(text[:m.start(2)] + m.group(2).replace("{\\scriptsize 39.4}", "{\\scriptsize 39.5}", 1) + text[m.end(2):],
                   encoding="utf-8")
    bad = subprocess.run([sys.executable, os.path.join(EXP, "plot_v6_levers.py"), "--check", "--main", str(alt)], capture_output=True,
                         text=True, env=env)
    # r90: --check covers both figures, and each problem carries its figure's name
    assert bad.returncode == 1 and "XX isaaclab_levers: A S1" in bad.stdout and "XX isaaclab_levers_full: A S1" in bad.stdout, \
        bad.stdout + bad.stderr
    assert "--check: FAIL" in bad.stdout
    assert sorted(os.listdir(tmp_path)) == ["main_altered.tex", "main_current.tex"]


def test_cells_drawn_in_the_wrong_place_fail(world):                     # audit r44 F3
    assert M.geometry_problems(world["fig"]) == []
    fig = fresh(world)
    try:
        rect, txt = _cell_artists(fig, "A", "S1")
        rect.set_x(rect.get_x() + 1)                                       # a cell one column over
        txt.set_position((txt.get_position()[0], txt.get_position()[1] - 1))
        bad = M.geometry_problems(fig)
        assert any("A S1: rectangle" in b for b in bad) and any("A S1: number" in b for b in bad), bad
    finally:
        M.plt.close(fig)
    fig = fresh(world)
    try:
        lab = next(a for a in fig.findobj(M.Text) if a.get_gid() == "row|B")
        lab.set_text(dict(M.ROWS)["C"])                                     # rows B and C labelled the wrong way round
        assert any("row label" in b for b in M.geometry_problems(fig))
    finally:
        M.plt.close(fig)


# r46 (review 2026-11-01): column D, the matched-update control, read from its arm and checked against the arm's own CSVs
ARM_OK = os.path.isfile(os.path.join(M.ARM_V4, "per_seed.csv")) and os.path.isfile(os.path.join(M.TASK_ARM_V4, "per_seed.csv"))


@pytest.mark.skipif(not ARM_OK, reason="the control arms are not present")
def test_control_row_matches_its_arms_on_all_eight_with_the_task_arm_on_s5_s7_s8(world):
    D = M.load_d()
    assert sorted({sc for sc, _ in D}) == [s for s, _ in L.SCEN]                  # r71: all eight scenarios
    assert sum(D[("S4", "final")].values()) / 5 == 80.0                         # the 80-point S4 reading of the text
    assert all(v == 0.0 for rule in M.RULES for v in D[("S7", rule)].values())   # the task arm's own S7 completion (r73g)
    assert [D[("S5", "final")][s] for s in SEEDS] == [62.0, 71.0, 71.0, 78.0, 33.0]       # task_il_ppo_128x64_mb256_ortho, not the old reward
    assert [D[("S8", "final")][s] for s in SEEDS] == [97.0, 96.0, 97.0, 95.0, 93.0]
    fig = M.build(world["A"], world["T"], D)
    try:
        assert M.check_d(fig, D) == []
        assert M.check_marks(fig) == []
        assert M.geometry_problems(fig) == []
        assert L.printed_size_problems(fig, M.NAME) == []
        cells, na, _c = M.read_cells(fig)
        assert na == set()
        assert [cells[("D", sc)]["text"] for sc, _ in L.SCEN] == ["0", "0", "2", "4", "4", "0", "0", "5"]
        assert cells[("D", "S7")]["bin"] == 0 and cells[("D", "S8")]["bin"] == 4 and cells[("D", "S5")]["bin"] == 3
    finally:
        M.plt.close(fig)


@pytest.mark.skipif(not ARM_OK, reason="the control arms are not present")
def test_control_s5_drawn_from_anything_but_the_task_arm_is_reported(world):
    """The inverted guard of the old S7-at-the-clearance test: a control S5 not equal to the task arm's rows (here the old-reward
    S5 of the superseded V3 arm, 0 on every seed) is reported by check_d."""
    D = M.load_d()
    D[("S5", "final")] = {s: 0.0 for s in SEEDS}
    D[("S5", "best")] = {s: 0.0 for s in SEEDS}
    fig = M.build(world["A"], world["T"], D)
    try:
        bad = M.check_d(fig, D)
    finally:
        M.plt.close(fig)
    assert any("differ from the arms" in b for b in bad), bad
    assert any(b.startswith("D S5: printed seeds '0' != '4'") for b in bad), bad


def _copy_arms(tmp_path):
    import shutil
    a, t = tmp_path / "arm", tmp_path / "task"
    shutil.copytree(M.ARM_V4, a)
    shutil.copytree(M.TASK_ARM_V4, t)
    return a, t


@pytest.mark.skipif(not ARM_OK, reason="the control arms are not present")
def test_an_old_reward_row_in_the_task_arm_or_an_s5_row_in_the_old_arm_is_refused(tmp_path):
    a, t = _copy_arms(tmp_path)
    assert M.arm_rows(str(a), str(t)) == M.arm_rows()
    p = t / "per_seed.csv"
    p.write_bytes(p.read_bytes().replace(b",task_completion_rate,", b",reach_success_rate,", 1))
    with pytest.raises(ValueError, match="metric/reward"):
        M.arm_rows(str(a), str(t))
    p.write_bytes(p.read_bytes().replace(b",reach_success_rate,", b",task_completion_rate,", 1))
    q = a / "per_seed.csv"
    lines = q.read_bytes().split(b"\r\n")
    row = lines[1].replace(b",S1,", b",S5,", 1).replace(b"il_S1_ppo", b"il_S5_ppo", 1)
    q.write_bytes(b"\r\n".join(lines[:2] + [row] + lines[2:]))
    with pytest.raises(ValueError, match="is not one of"):
        M.arm_rows(str(a), str(t))


@pytest.mark.skipif(not ARM_OK, reason="the control arms are not present")
def test_control_row_drawn_wrong_is_reported(world):
    D = M.load_d()
    scaled = {k: {s: 100.0 * v for s, v in vals.items()} for k, vals in D.items()}       # a fraction-vs-percent slip
    fig = M.build(world["A"], world["T"], scaled)
    try:
        bad = M.check_d(fig, scaled)
        assert any("differ from the arms" in b for b in bad) and any(b.startswith("D S6: printed seeds") for b in bad), bad
    finally:
        M.plt.close(fig)
    moved = {k: dict(v) for k, v in D.items()}
    moved[("S4", "final")] = dict(moved[("S4", "final")])
    low = next(s for s, v in moved[("S4", "final")].items() if v < 50)
    moved[("S4", "final")][low] = 100.0                                                # one seed altered: the printed 4 becomes 5
    fig = M.build(world["A"], world["T"], moved)
    try:
        bad = M.check_d(fig, moved)
        assert any(b.startswith("D S4: printed seeds '5 (4)' != '4'") for b in bad), bad
    finally:
        M.plt.close(fig)


@pytest.mark.skipif(not ARM_OK, reason="the control arms are not present")
def test_control_row_with_a_seed_missing_from_the_arm_files_is_reported(world, monkeypatch):
    rows = M.arm_rows()
    rows[("S2", "final")] = {s: v for s, v in rows[("S2", "final")].items() if s != "3"}
    monkeypatch.setattr(M, "arm_rows", lambda: rows)
    D = M.load_d()
    D[("S2", "final")] = dict(rows[("S2", "final")])
    fig = M.build(world["A"], world["T"], D)
    try:
        assert any("D S2 final: the control arm has 4 seeds" in b for b in M.check_d(fig, D))
    finally:
        M.plt.close(fig)


def test_control_row_without_data_draws_no_cell_and_dashes_only_scenarios_not_run(monkeypatch):
    fake = fake_table()
    A, _ = M.load_a(fake)
    fig = M.build(A, fake_library())                                               # built without D
    try:
        cells, na, _c = M.read_cells(fig)
        assert not any(k[0] == "D" for k in cells) and na == set()                # r71: the control ran on all eight
    finally:
        M.plt.close(fig)
    monkeypatch.setattr(M, "CONTROL_SC", ("S1", "S2", "S4", "S8"))
    fig = M.build(A, fake_library())
    try:
        cells, na, _c = M.read_cells(fig)
        assert {sc for sc, _ in na} == {"S3", "S5", "S6", "S7"}
        assert any(h.get_label() == "not run" for lg in fig.legends for h in lg.legend_handles)
    finally:
        M.plt.close(fig)


# ------------------------------------------------------------------------------------------------------------------------------------
# r90, second amendment (the PI 2026-11-14): two figures. The main article's shows the shared 5 M budget only (the matrix row first,
# no 20 M row); the supplement's keeps the four rows.
def test_layout_of_four_rows_is_the_original_figure():
    h, ax, ly = M.layout(len(M.ROWS))
    assert h == M.FIG_H and ax == pytest.approx(M.AX) and ly == pytest.approx(M.LEGEND_Y)
    h3, ax3, _ = M.layout(3)
    assert h3 < h and ax3[3] * h3 / 3 == pytest.approx(M.AX[3] * M.FIG_H / 4)      # one row less, the same cell height


def test_main_figure_shows_the_5m_rows_matrix_first_and_no_20m_row(world, monkeypatch):
    monkeypatch.setattr(M.P, "problems", lambda T: [])
    assert M.MAIN_ROWS == "DAB" and "C" not in M.MAIN_ROWS and M.FULL_ROWS == "".join(ROWS)   # under _four_rows
    assert dict(M.VARIANTS) == {M.NAME: M.MAIN_ROWS, M.NAME_FULL: REAL_FULL_ROWS}               # r15: the real variant has no row C
    fig = M.build(world["A"], world["T"], world["D"], rows=M.MAIN_ROWS)
    try:
        cells, _na, _c = M.read_cells(fig)
        assert {cid for cid, _ in cells} == set("DAB") and len(cells) == 3 * len(L.SCEN)
        assert cells[("D", "S1")]["xy"][1] > cells[("A", "S1")]["xy"][1] > cells[("B", "S1")]["xy"][1]      # the matrix row on top
        assert not any("20 M" in t.get_text() for t in fig.findobj(M.Text))
        assert M.problems(world["A"], world["T"], world["t"], world["text"], fig=fig, rows=M.MAIN_ROWS) == []
        assert L.printed_size_problems(fig, M.NAME) == []
    finally:
        M.plt.close(fig)


def test_a_20m_row_in_the_main_figure_or_a_missing_row_is_reported(world, monkeypatch):
    monkeypatch.setattr(M.P, "problems", lambda T: [])
    bad = M.problems(world["A"], world["T"], world["t"], world["text"], fig=world["fig"], rows=M.MAIN_ROWS)   # four rows, 20 M among them
    assert any("expected 'DAB'" in b for b in bad) and any("expected exactly 'ABD'" in b for b in bad)
    short = M.build(world["A"], world["T"], world["D"], rows="DA")
    try:
        bad = M.problems(world["A"], world["T"], world["t"], world["text"], fig=short, rows=M.MAIN_ROWS)
        assert any("expected exactly 'ABD'" in b for b in bad)
        short.lever_rows = M.MAIN_ROWS                                     # a figure that misstates its rows is caught by its artists
        assert any("expected exactly 'ABD'" in b for b in M.row_problems(short, M.MAIN_ROWS))
    finally:
        M.plt.close(short)


def test_main_figure_rows_in_another_order_fail_the_geometry(world):
    fig = M.build(world["A"], world["T"], world["D"], rows="ABD")
    try:
        assert M.geometry_problems(fig) == []
        fig.lever_rows = M.MAIN_ROWS                                       # drawn script-first, said to be matrix-first
        assert M.geometry_problems(fig) != []
    finally:
        M.plt.close(fig)


def test_r15_supplement_figure_and_block_have_no_20m(monkeypatch):
    """r15: the supplement's figure shows rows A, B, D (no 20 M row C) and the recipe block columns A, B; --check passes on that pair."""
    assert REAL_FULL_ROWS == "ABD" and REAL_SHOWN == "AB"
    monkeypatch.setattr(M, "FULL_ROWS", REAL_FULL_ROWS)
    monkeypatch.setattr(R, "SHOWN", REAL_SHOWN)
    monkeypatch.setattr(M.P, "problems", lambda T: [])
    t = fake_table()
    A, _ = M.load_a(t)
    text = R.wrap(R.render_rows(t))
    assert {cid for _sc, cid in M.parse_block(text)} == set("AB")
    fig = M.build(A, fake_library(), fake_control(), REAL_FULL_ROWS)
    try:
        cells, _na, _c = M.read_cells(fig)
        assert {cid for cid, _ in cells} == set("ABD") and len(cells) == 3 * len(L.SCEN)
        assert M.problems(A, fake_library(), t, text, fig=fig, D=None, rows=REAL_FULL_ROWS, name=M.NAME_FULL) == []
    finally:
        M.plt.close(fig)
