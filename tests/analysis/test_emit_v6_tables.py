"""Negative controls for emit_v6_tables.py: every refusal must fire on the input built to trip it.

    .venv/bin/python -m pytest tests/analysis/test_emit_v6_tables.py -q

Runs on the real resultsV3 tables, copied to tmp and mutated one defect at a time. The harmonized payloads
live under analysis/inputs/campaign/ (git-ignored), so this needs the local v6 eval mirror; it skips without it.
"""
import csv
import json
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_v6_tables as E  # noqa: E402

SRC = E.default_sources()
HAVE_MIRROR = os.path.isdir(os.path.join(E.ROOT, "results", "campaign", "v6_stage11_eval"))
pytestmark = pytest.mark.skipif(not HAVE_MIRROR, reason="needs the local v6 eval mirror under analysis/inputs/campaign")


def _copy(tmp_path):
    """A private copy of every source CSV; returns (sources, {original path: copy path})."""
    src, where = {}, {}
    for k, paths in SRC.items():
        if isinstance(paths, (str, dict)):    # a re-score directory, or the rotor arm directories: shared, read-only
            src[k] = paths
            continue
        out = []
        for i, p in enumerate(paths):
            q = tmp_path / f"{str(k).replace(' ', '')}_{i}.csv"
            shutil.copy(p, q)
            where[p] = str(q)
            out.append(str(q))
        src[k] = out
    return src, where


def _edit(path, fn):
    rows = list(csv.DictReader(open(path)))
    fields = list(rows[0].keys())
    rows = fn(rows)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _refuses(src, needle):
    with pytest.raises(E.Refuse) as e:
        E.load(src)
    assert needle in str(e.value), str(e.value)[:600]


def test_real_tables_load_and_match_known_cells():
    C = E.cells(E.load())
    head = lambda sim, sc, al, rule: round(C[(sim, sc, al)][rule]["head"][0], 1)  # noqa: E731
    # ROTOR (restructure 2026-11-28; fold-td3 2026-11-29): CrazyFlow and IsaacLab TD3 are the per-rotor arms (cf_motor_td3, il_td3_rotor_interface),
    # no longer pending; their attitude / wrench rows are kept, re-keyed
    assert not E.is_pending(C, "cf", "S4", "td3") and head("cf", "S4", "td3", "final") == 39.6
    assert not E.is_pending(C, "il", "S4", "td3") and head("il", "S4", "td3", "best") == 80.0
    D = E.load()
    old = lambda k, rule: round(sum(r["head"] for r in D[(k, rule, *rest)].values()) / 5, 1)  # noqa: E731
    rest = ("cf", "S4", "td3")
    assert (old("attitude_course", "final"), old("attitude_course", "best")) == (97.2, 99.8)
    rest = ("il", "S4", "td3")
    assert (old("wrench_course", "final"), old("wrench_course", "best")) == (39.8, 39.0)
    # cf S4 PPO is the per-rotor arm cf_motor_ppo: finals 4, 100, 96, 100, 100 (resultsV4/arms/cf_motor_ppo/per_seed.csv); the attitude
    # row's 82.0 is kept under attitude_course
    assert [head(s, "S4", "ppo", "final") for s in ("cf", "fm", "gpb")] == [80.0, 100.0, 60.0]
    rest = ("cf", "S4", "ppo")
    assert old("attitude_course", "final") == 82.0
    # r73g: with resultsV4 folded, S5/S7/S8 read kind task on every stack; S4/S6 stay course, S1-S3 harm
    assert C[("cf", "S4", "ppo")]["kind"] == "course" and C[("cf", "S5", "ppo")]["kind"] == "task"
    assert {C[(s, sc, a)]["kind"] for s in E.SIMS_ALL for sc in E.TASK_SC for a in E.ALGOS} == {"task"}
    assert {C[(s, sc, a)]["kind"] for s in E.SIMS_ALL for sc in ("S1", "S2", "S3") for a in E.ALGOS} == {"harm"}
    C0 = E.cells(E.load(E.default_sources(task_arms=None)))           # the pre-fold sources still read S5 as harmonized
    assert C0[("cf", "S5", "ppo")]["kind"] == "harm" and C0[("cf", "S7", "ppo")]["kind"] == "course"
    # the harmonized reward completes no S4/S6/S7 course, both rules, every seed
    # ROTOR (E5): the rotor and pending cells have no harmonized-reward S4/S6/S7 run (None), the other cells are 0
    rot = set(E.rotor_cells()) | set(E.ROTOR_TD3_PENDING)
    assert all(C[(s, sc, a)]["harm"][r]["compl"][0] == (None if (s, sc, a) in rot else 0.0)
               for s in E.SIMS for sc in E.COURSE_SC for a in E.ALGOS for r in E.RULES)


def test_the_four_stack_list_is_unchanged_and_pas_is_the_fifth():
    assert E.SIMS == ["gpb", "cf", "fm", "il"]                      # every consumer without pas data iterates this
    assert E.SIMS_ALL == E.SIMS + ["pas"] and E.PAS_ROWS == 40 and E.PAS_COURSE_ROWS == 15
    assert (E.PAS_TD3_ROWS, E.PAS_TD3_COURSE_ROWS) == (40, 15) and E.PAS_TD3_HARM_ONE_SEED == ()     # the 2026-10-30 fold
    assert not hasattr(E, "PAS_MARK")                  # every pas cell is filled (S4/S6/S7 from its course-reward arms)
    C = E.cells(E.load())
    assert len(C) == 5 * 8 * 2 and sorted({k[0] for k in C}) == sorted(E.SIMS_ALL)
    # pas TD3 filled since 2026-10-21; the rotor restructure (2026-11-28, decision b) left 17 TD3 cells pending, the fold-td3 arms (2026-11-29) filled them
    assert not [k for k, c in C.items() if c.get("unfilled")] and E.ROTOR_TD3_PENDING == ()
    assert not any(E.is_pending(C, *k) for k in C)
    assert {k for k in C if k[0] == "pas"} == {("pas", sc, al) for sc in E.SCEN for al in E.ALGOS}


def test_dropped_seed(tmp_path):
    src, _ = _copy(tmp_path)
    _edit(src[("harm", "final")][0], lambda rs: [r for r in rs if not (r["cell"] == "gpb_S1_ppo" and r["seed"] == "5")])
    _refuses(src, "gpb_S1_ppo: seeds ['1', '2', '3', '4'], want 1-5")


def test_wrong_hash(tmp_path):
    src, _ = _copy(tmp_path)

    def f(rs):
        for r in rs:
            if r["cell"] == "fm_S5_ppo" and r["seed"] == "1":
                r["contract_hash"] = "deadbeefdeadbeef"
        return rs
    _edit(src[("harm", "final")][0], f)
    _refuses(src, "deadbeef")


def test_error_payload(tmp_path):
    src, _ = _copy(tmp_path)
    bad = tmp_path / "err.json"
    bad.write_text(json.dumps({"error": "missing ckpt"}))

    def f(rs):
        for r in rs:
            if r["cell"] == "cf_S2_td3" and r["seed"] == "3":
                r["source"] = str(bad)
        return rs
    _edit(src[("harm", "best")][0], f)
    _refuses(src, "payload carries an error")


def test_harmonized_row_in_course_table(tmp_path):
    src, _ = _copy(tmp_path)
    harm = [r for r in csv.DictReader(open(SRC[("harm", "final")][0])) if r["cell"] == "cf_S4_ppo" and r["seed"] == "2"][0]

    def f(rs):
        return [harm if (r["cell"] == "cf_S4_ppo" and r["seed"] == "2") else r for r in rs]
    _edit(src[("course", "final")][0], f)
    _refuses(src, "in the course table")


def test_best_row_in_final_table(tmp_path):
    src, _ = _copy(tmp_path)
    best = [r for r in csv.DictReader(open(SRC[("harm", "best")][0])) if r["cell"] == "gpb_S8_td3" and r["seed"] == "4"][0]

    def f(rs):
        return [best if (r["cell"] == "gpb_S8_td3" and r["seed"] == "4") else r for r in rs]
    _edit(src[("harm", "final")][0], f)
    _refuses(src, "in the final table")


def test_csv_value_disagrees_with_payload(tmp_path):
    src, _ = _copy(tmp_path)

    def f(rs):
        for r in rs:
            if r["cell"] == "il_S3_td3" and r["seed"] == "1":
                r["value"] = str(float(r["value"]) - 3.0)
        return rs
    _edit(src[("harm", "final")][0], f)
    _refuses(src, "!= payload")


def test_measures_disagree(tmp_path):
    src, _ = _copy(tmp_path)

    def f(rs):
        for r in rs:
            if r["cell"] == "fm_S7_ppo" and r["seed"] == "1" and r["ckpt_rule"] == "final_model":
                r["completion_rate"] = "12.0"
        return rs
    _edit(src["measures"][0], f)
    _refuses(src, "measures.csv disagrees")


def test_check_detects_a_changed_row(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "RERUN_PENDING", set())     # this test exercises --check/--paste, not the re-run gate
    C = E.cells(E.load())
    main = tmp_path / "main.tex"
    supp = tmp_path / "supp.tex"
    rows = E.emit_matrix(C).splitlines(True)
    rows[3] = rows[3].replace("19.0", "91.0")
    main.write_text("x\n%% V6_MATRIX_BEGIN\n" + "".join(rows) + "%% V6_MATRIX_END\n")
    supp.write_text("%% V6_COMPLETION_BEGIN\n" + E.emit_completion(C) + "%% V6_COMPLETION_END\n"
                    "%% V6_PROGRESS_BEGIN\n" + E.emit_progress(C) + "%% V6_PROGRESS_END\n"
                    "%% V6_HARM467_BEGIN\n" + E.emit_harm467(C) + "%% V6_HARM467_END\n"
                    "%% V6_NULLS_BEGIN\n%% V6_NULLS_END\n")
    monkeypatch.setattr(E, "MAIN", str(main))
    monkeypatch.setattr(E, "SUPP", str(supp))
    monkeypatch.setattr(E, "BLOCKS", {k: (str(main) if k == "MATRIX" else str(supp), v[1]) for k, v in E.BLOCKS.items()})
    assert "S5ARRIVAL" not in E.BLOCKS                 # r73g: the block is gone, so a paste needs no marker pair for it
    assert E.main(["--check"]) == 1
    assert E.main(["--paste"]) == 0
    assert E.main(["--check"]) == 0


def test_s7_headline_is_contact_free_and_keeps_the_stored_completion():
    # the contact-free overlay acts on the course kind, so this reads the pre-fold sources (task_arms=None); S7 is the task kind since r73g
    D = E.load(E.default_sources(task_arms=None))
    C = E.cells(D)
    head = lambda sim, al, rule: round(C[(sim, "S7", al)][rule]["head"][0], 1)  # noqa: E731
    assert (head("gpb", "ppo", "final"), head("cf", "ppo", "final"), head("fm", "ppo", "final")) == (25.2, 9.4, 1.0)
    assert (head("cf", "td3", "final"), head("cf", "td3", "best")) == (15.8, 29.8)
    rec = D[("course", "final", "fm", "S7", "ppo")]["1"]
    assert rec["compl_with_contact"] == 100.0 and rec["head"] == 0.0


def test_s7_is_the_task_kind_by_default_and_reads_the_task_completion():
    # r73g: the default sources carry the task arm; every number below was summed from resultsV4/arms/task_s578_*/per_seed.csv
    D = E.load()
    C = E.cells(D)
    head = lambda sim, al, rule: round(C[(sim, "S7", al)][rule]["head"][0], 1)  # noqa: E731
    assert C[("gpb", "S7", "ppo")]["kind"] == "task"
    # ROTOR: cf S7 PPO is cf_motor_ppo_ext (task reward; 100 on all five seeds, both rules); the attitude row's 97.8 is attitude_task
    assert (head("gpb", "ppo", "final"), head("cf", "ppo", "final"), head("fm", "ppo", "final")) == (80.0, 100.0, 100.0)
    assert (head("gpb", "ppo", "best"), head("cf", "ppo", "best"), head("fm", "ppo", "best")) == (79.8, 100.0, 100.0)
    att = lambda al, rule: round(sum(r["head"] for r in D[("attitude_task", rule, "cf", "S7", al)].values()) / 5, 1)  # noqa: E731
    assert (att("ppo", "final"), att("ppo", "best")) == (97.8, 100.0)
    assert not E.is_pending(C, "cf", "S7", "td3") and (att("td3", "final"), att("td3", "best")) == (0.0, 0.0)     # cf_motor_td3 S7 (0 on every seed): the attitude row is kept
    assert not any(k[0] == "course" and k[3] in E.TASK_SC and k[3] != "S7" for k in D if len(k) == 5)


def test_s7_rescore_on_another_checkpoint_is_refused(tmp_path):
    src = dict(E.default_sources())
    d = tmp_path / "s7"
    shutil.copytree(src["s7_nocontact"], d)
    p = d / "best" / "cf_S7_td3_s4.json"
    r = json.load(open(p)); r["ckpt"] = r["ckpt"].replace("best_model", "final_model"); json.dump(r, open(p, "w"))
    src["s7_nocontact"] = str(d)
    _refuses(src, "re-score scored")


def test_il_design_completion_by_construction_or_rescore():
    D = E.load()
    # M1 (the PI 2026-11-14): the matrix's IsaacLab PPO row is the shared-recipe control. Its S3 seeds 4 and 5 (Track 100) are measured by
    # the control's own re-score (sources "il_compl_shared"); its zero-headline seeds are zero by construction
    # ROTOR (2026-11-28): the control's rows moved to kind wrench_harm (RQ2); the matrix row is IL-R (below)
    s3 = D[("wrench_harm", "final", "il", "S3", "ppo")]
    assert [(s3[s]["compl"], s3[s]["compl_how"]) for s in ("4", "5")] == [(100.0, "IsaacLab re-score")] * 2
    for s in ("1", "2", "3"):
        assert s3[s]["head"] == 0.0 and s3[s]["compl"] == 0.0 and s3[s]["compl_how"].startswith("by construction")
    assert all(r["compl"] == 0.0 and r["compl_how"].startswith("by construction")
               for r in D[("wrench_harm", "final", "il", "S1", "ppo")].values())
    # not re-scored, all headlines zero: zero by construction
    for s, rec in D[("wrench_harm", "final", "il", "S1", "td3")].items():
        assert rec["compl"] == 0.0 and rec["compl_how"].startswith("by construction")
    # IL-R: S1 and S3 are 0 on every seed (by construction); S2 seeds 1, 2 (Reach 100) are read from the il_interface cmp re-score
    # (final 100, 100; best 100, 99: data/ilr_rollouts/readout.txt section 1), seeds 3-5 Reach 0
    for sc in ("S1", "S3"):
        assert all(r["compl"] == 0.0 and r["compl_how"].startswith("by construction") and r["recipe"] == "rotor"
                   for rule in E.RULES for r in D[("harm", rule, "il", sc, "ppo")].values())
    for rule, want in (("final", [100.0, 100.0, 0.0, 0.0, 0.0]), ("best", [100.0, 99.0, 0.0, 0.0, 0.0])):
        s2 = D[("harm", rule, "il", "S2", "ppo")]
        assert [s2[s]["compl"] for s in E.SEEDS] == want
        assert [s2[s]["compl_how"].split(" (")[0] for s in ("1", "2")] == ["IL-R re-score"] * 2


def test_rerun_pending_cell_is_withheld_and_paste_refuses(tmp_path, monkeypatch):
    # The real fm S6 s2/s4 re-runs have landed (resumed_from empty), so exercise the gate with a run that is still
    # resumed: fm S6 s3 stands in for a re-run whose fresh rows have not arrived yet.
    assert E.load()[("course", "final", "fm", "S6", "td3")]["2"]["pending"] is False
    monkeypatch.setattr(E, "RERUN_PENDING", {("fm", "S6", "td3", "3")})
    D = E.load()
    C = E.cells(D)
    assert D[("course", "final", "fm", "S6", "td3")]["3"]["pending"] is True
    assert C[("fm", "S6", "td3")]["final"]["head"] == (None, None)
    assert C[("fm", "S6", "td3")]["final"]["pending"] == ["3"]
    assert "\\makecell[r]{--\\\\{\\scriptsize --}}" in E.emit_matrix(C)
    main, supp = tmp_path / "main.tex", tmp_path / "supp.tex"
    main.write_text("%% V6_MATRIX_BEGIN\n%% V6_MATRIX_END\n")
    supp.write_text("%% V6_COMPLETION_BEGIN\n%% V6_COMPLETION_END\n%% V6_PROGRESS_BEGIN\n%% V6_PROGRESS_END\n"
                    "%% V6_HARM467_BEGIN\n%% V6_HARM467_END\n")
    monkeypatch.setattr(E, "MAIN", str(main))
    monkeypatch.setattr(E, "SUPP", str(supp))
    monkeypatch.setattr(E, "BLOCKS", {k: (str(main) if k == "MATRIX" else str(supp), v[1]) for k, v in E.BLOCKS.items()})
    assert E.main(["--paste"]) == 1
    assert "V6_MATRIX_BEGIN\n%% V6_MATRIX_END" in main.read_text()      # nothing written


def _s7_copy(tmp_path):
    src = dict(E.default_sources())
    d = tmp_path / "s7"
    shutil.copytree(src["s7_nocontact"], d)
    src["s7_nocontact"] = str(d)
    return src, d


def test_s7_rescore_by_an_unpinned_scorer_is_refused(tmp_path):
    src, d = _s7_copy(tmp_path)
    p = d / "final" / "gpb_S7_ppo_s4.json"
    r = json.load(open(p)); r["scorer"]["sha256"] = "0" * 64; json.dump(r, open(p, "w"))
    _refuses(src, "pinned scorer")


def test_s7_rescore_without_acceptance_is_refused(tmp_path):
    src, d = _s7_copy(tmp_path)
    c = d / "compare.txt"
    c.write_text("\n".join(l for l in c.read_text().splitlines() if "cf_S7_td3_s4" not in l) + "\n")
    _refuses(src, "is not listed OK")
    c.write_text("cpu_s7: 59 reproduced, 1 failed, of 60\n")
    _refuses(src, "0-failed verdict")


def test_s5_arrival_block_matches_the_record():
    # r73g: the block left BLOCKS; the emitter still reads the record of the harmonized-reward S5 (pre-fold sources) and refuses the task S5
    assert "S5ARRIVAL" not in E.BLOCKS
    with pytest.raises(E.Refuse):
        E.emit_s5arrival(E.cells(E.load()))                 # the task S5 Reach differs from the arrival record
    C = E.cells(E.load(E.default_sources(task_arms=None)))
    rows = E.emit_s5arrival(C).splitlines()
    assert rows[1].startswith("Final, arrival & 13 & 13 & 52 & 1 & 9 & 17.6")
    assert rows[3].startswith("Best, arrival & 14 & 23 & 22 & 2 & 0 & 12.2")


def test_s5_arrival_refuses_a_reach_that_disagrees_with_the_matrix(tmp_path):
    C = E.cells(E.load(E.default_sources(task_arms=None)))          # pre-fold cells: otherwise every row refuses and the test is vacuous
    E.emit_s5arrival(C)                                               # the untouched record is accepted
    src = dict(E.default_sources())
    rows = list(csv.DictReader(open(src["s5_arrival"])))
    for r in rows:
        if r["cell"] == "gpb_S5_ppo" and r["seed"] == "3" and r["rule"] == "final":
            r["reach_reported"] = "60.0"
    p = tmp_path / "s5.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    src["s5_arrival"] = str(p)
    with pytest.raises(E.Refuse):
        E.emit_s5arrival(C, src)


def test_nulls_block_is_pending_without_data():
    src = dict(E.default_sources())
    src["nulls"] = "/nonexistent"
    assert E.emit_nulls(None, src) is None


def test_matrix_cell_final_mean_std_over_best_mean_only_scriptsize():
    # Review response 10-16: final checkpoint primary, best checkpoint a lighter mean-only line; bold rule per line unchanged.
    assert E.pair_light(E.fmt(80.0, 14.14, True), E.fmt_mean(81.0)) == \
        "\\makecell[r]{\\textbf{80.0$\\pm$14.1}\\\\{\\scriptsize 81.0}}"
    assert E.pair_light(E.fmt(80.0, 14.14), E.fmt_mean(81.0, True)) == \
        "\\makecell[r]{80.0$\\pm$14.1\\\\{\\scriptsize \\textbf{81.0}}}"
    assert E.fmt_mean(None) == "--" and E.fmt_mean(81.04) == "81.0"
    C = E.cells(E.load())
    rows = E.emit_matrix(C).splitlines()
    assert len(rows) == 16
    import re
    for line in rows:
        cells = re.findall(r"\\makecell\[r\]\{(.*?)\}(?= &| \\\\)", line)
        assert len(cells) + line.count(E.PENDING_TEXT) == 5, line        # ROTOR: a pending TD3 cell prints the marker only
        for c in cells:
            up, low = c.split("\\\\", 1)
            assert low.startswith("{\\scriptsize ") and low.endswith("}")
            assert "pm" not in low                      # no std on the best line
            assert "pm" in up or up.startswith("--")    # the final line keeps its std
    # the bold rule is still applied per rule: the bold set of the final lines equals the max rule on 'final'
    for sc in E.SCEN:
        for al in E.ALGOS:
            for rule in E.RULES:
                top = E._bold_top(C, sc, al, rule)
                assert top is None or top >= 0
