"""The task kind of emit_v6_tables.py (r73a): risks 1, 6 and 7 of the G3 integration plan, on FAKE rows and payloads under tmp_path.

    .venv/bin/python -m pytest tests/analysis/test_emit_v6_tables_task.py -q

Needs no results mirror (test_emit_v6_tables.py does). Never names a real results path.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_v6_tables as E  # noqa: E402
import fold_v3  # noqa: E402

P = dict(E.TASK_PARAMS)


def _hash(sim, sc, al):
    want = fold_v3._want_for()
    assert callable(want), want
    return sorted(want(sim, sc, al))[0]


def _make(tmp_path, sim="cf", sc="S5", al="ppo", seed=1, rule="final", value=40.0, kind="task", payload_over=None, row_over=None):
    """(csv row dict, root) for a row of the given reward kind with its payload written under root."""
    mode = {"task": "task", "course": "course", "harm": "absclip" if sc in ("S3", "S8") else "dnorm"}[kind]
    ck = "final_model" if rule == "final" else ("v5rule_screen" if sim == "il" else "v5rule_best_eval")
    metric = E.TASK_METRIC if kind == "task" else ("completion_rate" if kind == "course" else E.headline(sc))
    root = str(tmp_path)
    src = f"payloads/{sim}_{sc}_{al}_s{seed}_{rule}.json"
    uav = "/x/uav_pas" if sim == "pas" else "/x/uav_v6"
    d = {"sim": sim, "scenario": sc, "algo": al, "eval_seed": 900, "episodes": 100, "n": 100, "reward_mode": mode,
         "uav_root": uav, "contract": {"protocol": "v6", "contract_hash": _hash(sim, sc, al)},
         E.TASK_METRIC: value, "reach_success_rate": value + 3.0 if kind == "task" else value, "catch_success_rate": value, "completion_rate": value,
         "contact_any_rate": 2.0, "progress_mean": 1.5, "progress_ge1_rate": 100.0}
    if kind == "task":
        d["course_params"] = dict(P)
        if sim != "il":
            d["completion_metric"] = E.TASK_COMPLETION_METRIC[sc]
            d["task_s8_evaluator_boundary_disagreements"] = 0
        else:
            d["train_reward_mode"] = "task"
    d.update(payload_over or {})
    d.setdefault(metric, value)
    os.makedirs(os.path.join(root, "payloads"), exist_ok=True)
    json.dump(d, open(os.path.join(root, src), "w"))
    r = {"cell": f"{sim}_{sc}_{al}", "sim": sim, "scenario": sc, "algo": al, "seed": str(seed), "metric": metric, "value": str(value),
         "protocol": "v6", "contract_hash": _hash(sim, sc, al), "uav_root": uav, "reward_mode": mode, "spawn_jitter": "0.1",
         "episodes": "100", "eval_seed": "900", "arm": "a", "ckpt_rule": ck, "chosen_ckpt": "c.zip", "train_num_envs": "4",
         "train_n_steps": "2048", "train_rollout": "8192", "train_reward_mode": mode, "source": src}
    r.update(row_over or {})
    return r, root


def test_constants_match_the_validators():
    chk = fold_v3._CHECKER if fold_v3._want_for() else None
    assert E.TASK_PARAMS == chk.TASK_PARAMS and tuple(E.TASK_SC) == chk.TASK_SCENARIOS


def _fold(root):
    """A fake root holding both task arms (the folded resultsV4/arms), empty files only."""
    for a in E.ALGOS:
        d = os.path.join(root, "resultsV4", "arms", f"task_s578_{a}")
        os.makedirs(d)
        open(os.path.join(d, "per_seed.csv"), "w").close()


def test_task_sources_are_on_by_default_when_resultsv4_holds_both_arms_and_inert_without(tmp_path):
    bare, folded, half = str(tmp_path / "bare"), str(tmp_path / "folded"), str(tmp_path / "half")
    os.makedirs(bare)
    _fold(folded)
    _fold(half)
    os.remove(os.path.join(half, "resultsV4", "arms", "task_s578_td3", "per_seed.csv"))         # one arm only: not folded
    d = E.default_sources(bare)                                       # r73g: a fake root without resultsV4 reads as before
    assert not [k for k in d if isinstance(k, tuple) and k[0] == "task"] and E._task_on(d) is False
    assert set(E.default_sources(half)) == set(d) and E._task_on(E.default_sources(half)) is False                               # both arms or none
    on = E.default_sources(folded)                                    # r73g: with resultsV4 present the task kind is on
    arms = os.path.join(folded, "resultsV4", "arms")
    assert on[("task", "final")] == [f"{arms}/task_s578_ppo/per_seed.csv", f"{arms}/task_s578_td3/per_seed.csv"]
    assert on[("task", "best")][1] == f"{arms}/task_s578_td3/v5rule/per_seed.csv" and E._task_on(on) is True
    real = E.default_sources()                                        # the real root has the fold: on by default
    assert E._task_on(real) is True
    assert real[("task", "final")][0].split(os.sep)[-3:] == ["arms", "task_s578_ppo", "per_seed.csv"]
    assert real[("harm", "final")][0].split(os.sep)[-2:] == ["resultsV3", "per_seed.csv"]          # the other kinds still read V3
    assert real[("course", "final")][0].split(os.sep)[-3] == "arms"
    none = E.default_sources(task_arms=None)                          # None is the explicit pre-fold source set
    # M1 (the PI 2026-11-14): the IsaacLab PPO shared-recipe control rides on the task arms (its S5/S7/S8 are task rows), so the explicit
    # pre-fold set has neither the task kind nor the control's sources
    m1 = {"il_shared_measures", "il_compl_shared", "rotor", "ilr_compl", "ilr_pins"}     # + the rotor arms (restructure 2026-11-28)
    assert E._il_shared_on(real) is True and E._il_shared_on(none) is False
    assert E._task_on(none) is False and {k: v for k, v in real.items()
                                           if not (isinstance(k, tuple) and k[0] in ("task", "il_shared")) and k not in m1} == none
    assert E.default_sources(task_arms="/x/arms")[("task", "final")] == ["/x/arms/task_s578_ppo/per_seed.csv", "/x/arms/task_s578_td3/per_seed.csv"]
    with pytest.raises(E.Refuse):
        E._task_on({("task", "final"): ["x"]})


# ---- risk 1: a task row must not load as harmonized ----------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["harm", "course"])
def test_task_row_is_refused_in_the_harmonized_and_course_tables(tmp_path, kind):
    r, root = _make(tmp_path)
    assert E.reward_kind(r) == "task"
    with pytest.raises(E.Refuse, match="task"):
        E._row(kind, "final", r, {}, root)


def test_task_row_is_refused_even_when_only_one_reward_field_says_task(tmp_path):
    r, root = _make(tmp_path, row_over={"train_reward_mode": "dnorm"})       # reward_mode task, train mode harmonized
    with pytest.raises(E.Refuse, match="task"):
        E._row("harm", "final", r, {}, root)
    r, root = _make(tmp_path, row_over={"reward_mode": "dnorm"})
    with pytest.raises(E.Refuse, match="task"):
        E._row("harm", "final", r, {}, root)


@pytest.mark.parametrize("kind", ["harm", "course"])
def test_harmonized_or_course_row_is_refused_in_the_task_table(tmp_path, kind):
    r, root = _make(tmp_path, kind=kind, sc="S4" if kind == "course" else "S5")
    with pytest.raises(E.Refuse, match="in the task table"):
        E._row("task", "final", r, {}, root)


def test_task_payload_in_a_harmonized_row_is_refused(tmp_path):
    """A row that says harmonized but whose payload is a task payload."""
    r, root = _make(tmp_path, kind="harm", sc="S5", payload_over={"reward_mode": "task", "train_reward_mode": "task"})
    with pytest.raises(E.Refuse, match="payload reward_mode"):
        E._row("harm", "final", r, {}, root)
    r, root = _make(tmp_path, kind="task", payload_over={"reward_mode": "dnorm", "train_reward_mode": "dnorm"})
    with pytest.raises(E.Refuse, match="payload reward_mode"):
        E._row("task", "final", r, {}, root)


def test_unchanged_kinds_still_load(tmp_path):
    r, root = _make(tmp_path, kind="harm", sc="S5")
    assert E._row("harm", "final", r, {}, root)["head"] == 40.0
    r, root = _make(tmp_path, kind="harm", sc="S8", payload_over={"catch_success_rate": 40.0})
    assert E._row("harm", "final", r, {}, root)["compl"] == 40.0


def test_task_row_loads_in_the_task_table(tmp_path):
    r, root = _make(tmp_path)
    rec = E._row("task", "final", r, {}, root)
    assert rec["head"] == rec["compl"] == 40.0 and rec["contact"] == 2.0
    r, root = _make(tmp_path, sc="S7", payload_over={"progress_mean": 3.2, "progress_ge1_rate": 100.0})
    rec = E._row("task", "final", r, {}, root)
    assert (rec["prog"], rec["ge1"]) == (3.2, 100.0)


@pytest.mark.parametrize("over,needle", [
    ({"course_params": {"K_P": 80.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 799.0}}, "task constants"),
    ({"completion_metric": "catch_0.5m_1.0s"}, "completion_metric"),
    ({"reach_success_rate": 10.0}, "S5 Reach"),
])
def test_task_payload_checks(tmp_path, over, needle):
    r, root = _make(tmp_path, payload_over=over)
    with pytest.raises(E.Refuse, match=needle):
        E._row("task", "final", r, {}, root)


def test_task_csv_value_must_match_the_payload_and_the_metric(tmp_path):
    r, root = _make(tmp_path, row_over={"value": "41.0"})
    with pytest.raises(E.Refuse, match="CSV value"):
        E._row("task", "final", r, {}, root)
    r, root = _make(tmp_path, row_over={"metric": "reach_success_rate"})
    with pytest.raises(E.Refuse, match="metric"):
        E._row("task", "final", r, {}, root)


def test_task_s7_needs_the_progress_fields(tmp_path):
    r, root = _make(tmp_path, sc="S7", payload_over={"progress_mean": None, "progress_ge1_rate": None})
    with pytest.raises(E.Refuse, match="progress"):
        E._row("task", "final", r, {}, root)


# ---- risk 7: the S8 catch IS the task completion --------------------------------------------------------------------------------
def test_isaaclab_s8_catch_must_equal_task_completion_exactly(tmp_path):
    r, root = _make(tmp_path, sim="il", sc="S8")
    assert E._row("task", "final", r, {}, root)["head"] == 40.0
    r, root = _make(tmp_path, sim="il", sc="S8", payload_over={"catch_success_rate": 41.0})
    with pytest.raises(E.Refuse, match="IsaacLab S8 Catch"):
        E._row("task", "final", r, {}, root)


def test_cpu_s8_catch_may_differ_only_by_the_recorded_boundary(tmp_path):
    r, root = _make(tmp_path, sim="fm", sc="S8", payload_over={"catch_success_rate": 41.0})
    with pytest.raises(E.Refuse, match="boundary"):
        E._row("task", "final", r, {}, root)
    r, root = _make(tmp_path, sim="fm", sc="S8", payload_over={"catch_success_rate": 41.0, "task_s8_evaluator_boundary_disagreements": 1})
    assert E._row("task", "final", r, {}, root)["head"] == 40.0
    r, root = _make(tmp_path, sim="fm", sc="S8", payload_over={"task_s8_evaluator_boundary_disagreements": None})
    with pytest.raises(E.Refuse, match="boundary"):
        E._row("task", "final", r, {}, root)
    r, root = _make(tmp_path, sim="fm", sc="S8", payload_over={"catch_success_rate": None})
    with pytest.raises(E.Refuse, match="catch_success_rate"):
        E._row("task", "final", r, {}, root)


# ---- risk 6: the s7_nocontact overlay never touches task S7 ----------------------------------------------------------------------
def _overlay_world(alias_task_to_course=False):
    seeds = E.SEEDS
    out = {}
    for rule in E.RULES:
        for al in E.ALGOS:
            course = {s: {"head": 0.0, "compl": 0.0, "prog": 0.0, "ge1": 0.0, "contact": None, "hash": "h", "source": "x"} for s in seeds}
            out[("course", rule, "il", "S7", al)] = course
            out[("task", rule, "il", "S7", al)] = (course if alias_task_to_course else
                                                   {s: {"head": 55.0, "compl": 55.0, "contact": 0.0, "hash": "h", "source": "y"}
                                                    for s in seeds})
            for sc in ("S1", "S2", "S3", "S5"):
                out[("harm", rule, "il", sc, al)] = {s: {"head": 0.0, "compl": None, "hash": "h", "source": "z"} for s in seeds}
    return out


def test_overlay_leaves_task_s7_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "SIMS", ["il"])
    out = _overlay_world()
    snap = {k: {s: dict(r) for s, r in v.items()} for k, v in out.items() if k[0] == "task"}
    probs = E._overlay(out, {"s7_nocontact": str(tmp_path), "il_compl": str(tmp_path)}, str(tmp_path))
    assert probs == []
    for k, v in out.items():
        if k[0] == "task":
            assert v == snap[k] and all("compl_with_contact" not in r for r in v.values())
        if k[0] == "course":
            assert all(r["compl_with_contact"] == 0.0 for r in v.values())       # the earlier S7 rows are the overlay's input


def test_overlay_refuses_to_leave_a_task_row_changed(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "SIMS", ["il"])
    out = _overlay_world(alias_task_to_course=True)          # a task row that is (wrongly) the same object as an overlaid course row
    probs = E._overlay(out, {"s7_nocontact": str(tmp_path), "il_compl": str(tmp_path)}, str(tmp_path))
    assert any("overlay changed a task row" in p for p in probs)


def test_task_kind_is_selected_only_when_task_rows_exist():
    assert E._has_task({("harm", "final", "il", "S5", "ppo"): {}}) is False
    assert E._has_task({("task", "final", "il", "S5", "ppo"): {}}) is True
    assert E.TASK_SC == ["S5", "S7", "S8"] and E.COURSE_SC == ["S4", "S6", "S7"] and E.HARM_SC == ["S1", "S2", "S3", "S5", "S8"]


def test_paste_is_allowed_with_task_arms_and_writes_only_the_marked_block(monkeypatch, tmp_path, capsys):
    """r73g (H5): --paste no longer refuses under task arms. A stubbed world: the only file it can touch is a scratch tex."""
    tex = tmp_path / "t.tex"
    tex.write_text("a\n%% V6_X_BEGIN (generated)\nold\n%% V6_X_END\nb\n", encoding="utf-8")
    monkeypatch.setattr(E, "load", lambda sources=None: {})
    monkeypatch.setattr(E, "cells", lambda D: {})
    monkeypatch.setattr(E, "BLOCKS", {"X": (str(tex), lambda C: "new\n")})
    assert E.main(["--paste", "--task-arms", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "groundwork" not in out and "pasted V6_X" in out
    assert tex.read_text(encoding="utf-8") == "a\n%% V6_X_BEGIN (generated)\nnew\n%% V6_X_END\nb\n"


def test_the_block_list_has_no_s5_arrival_and_harm467_pastes_into_the_internal_supplement():
    assert "S5ARRIVAL" not in E.BLOCKS
    assert os.path.basename(E.BLOCKS["HARM467"][0]) == "internal_supp.tex"


def _refusing_blocks(monkeypatch):
    """A world in which a block emitter refuses (the real case: emit_s5arrival under --task-arms, r73a audit m7)."""
    def boom(C):
        raise E.Refuse("Reach 75.0 != the matrix's")
    monkeypatch.setattr(E, "load", lambda sources=None: {})
    monkeypatch.setattr(E, "cells", lambda D: {})
    monkeypatch.setattr(E, "BLOCKS", {"X": (E.MAIN, boom)})


def test_task_arms_block_refusal_is_a_clean_exit_in_the_emit_path(monkeypatch, tmp_path, capsys):
    _refusing_blocks(monkeypatch)
    monkeypatch.setattr(E, "OUT", str(tmp_path / "out"))
    assert E.main(["--task-arms", str(tmp_path)]) == 1
    assert "REFUSE" in capsys.readouterr().out
    assert not os.path.exists(str(tmp_path / "out")), "nothing is written when a block refuses"


def test_task_arms_block_refusal_is_a_clean_exit_in_the_check_path(monkeypatch, tmp_path, capsys):
    _refusing_blocks(monkeypatch)
    assert E.main(["--check", "--task-arms", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "REFUSE  V6_X" in out and "block(s) differ" in out


# ---------------------------------------------------------------------------------------------------------------------------------------
# M1 (the PI 2026-11-14): the IsaacLab PPO shared-recipe control replaces the matrix cells; the script-default rows keep their values

def _il_shared_world(tmp_path, bad_measure=None):
    """A fake root with the control's two arms (per_seed.csv per rule, measures.csv in each arm's own format) for every (kind, scenario) of
    E.IL_SHARED, seeds 1-5, and an `out` already holding the script-recipe rows under script_<kind> (what load() moves them to).
    Control values are 50 + seed, script values 7. Never names a real results path."""
    import csv as _csv
    root = str(tmp_path)
    arm, tarm = os.path.join(root, "arm"), os.path.join(root, "tarm")
    per = {(a, rule): [] for a in (arm, tarm) for rule in E.RULES}
    meas = {arm: [], tarm: []}
    for kind, sc in sorted(E.IL_SHARED):
        a = tarm if kind == "task" else arm
        for rule in E.RULES:
            for s in E.SEEDS:
                v = 50.0 + int(s)
                over = {"ckpt": "/x/run/c.zip", "collision_rate_explicit": 12.0} if kind == "course" else None
                r, _ = _make(tmp_path, sim="il", sc=sc, seed=int(s), rule=rule, value=v, kind=kind, payload_over=over)
                per[(a, rule)].append(r)
                if a == arm:
                    meas[arm].append({"run": f"il_{sc}_ppo_s{s}_mu", "rule": rule, "scenario": sc, "seed": s, "headline": str(v),
                                      "chosen_ckpt": r["chosen_ckpt"]})
                else:
                    meas[tarm].append({"cell": r["cell"], "seed": s, "ckpt_rule": r["ckpt_rule"], "task_completion_rate": str(v),
                                       "source": r["source"]})
    if bad_measure:
        meas[arm][0]["headline"] = bad_measure
    for (a, rule), rows in per.items():
        d = a if rule == "final" else os.path.join(a, "v5rule")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "per_seed.csv"), "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for a, rows in meas.items():
        with open(os.path.join(a, "measures.csv"), "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    sources = {("il_shared", rule): [os.path.join(a if rule == "final" else os.path.join(a, "v5rule"), "per_seed.csv") for a in (arm, tarm)]
               for rule in E.RULES}
    sources["il_shared_measures"] = [os.path.join(arm, "measures.csv"), os.path.join(tarm, "measures.csv")]
    out = {("script_" + kind, rule, "il", sc, "ppo"): {s: {"head": 7.0, "compl": 7.0, "hash": "h", "source": "script"} for s in E.SEEDS}
           for kind, sc in E.IL_SHARED for rule in E.RULES}
    out[("harm", "final", "gpb", "S1", "ppo")] = {s: {"head": 99.0} for s in E.SEEDS}           # another stack's cell: untouched
    return out, sources, root


def test_il_shared_rows_replace_the_matrix_cells_and_the_script_rows_keep_their_values(tmp_path):
    out, sources, root = _il_shared_world(tmp_path)
    assert E._load_il_shared(out, sources, root) == []
    for kind, sc in E.IL_SHARED:
        for rule in E.RULES:
            m = out[(kind, rule, "il", sc, "ppo")]                                      # the matrix cell is now the control
            assert sorted(m) == list(E.SEEDS)
            assert all(m[s]["head"] == 50.0 + int(s) and m[s]["recipe"] == "shared" for s in E.SEEDS), (kind, sc, rule)
            sc_rows = out[("script_" + kind, rule, "il", sc, "ppo")]                    # the script recipe keeps its own values
            assert all(r["head"] == 7.0 and "recipe" not in r for r in sc_rows.values())
    assert out[("course", "final", "il", "S4", "ppo")]["1"]["contact"] == 12.0          # course measures rebuilt from the payload
    assert all(r["head"] == 99.0 for r in out[("harm", "final", "gpb", "S1", "ppo")].values())
    assert not any(k[2:] == ("il", "S7", "ppo") and k[0] == "course" for k in out)      # course S7 is not a control cell


def test_il_shared_refuses_a_measures_row_that_disagrees_and_a_missing_script_cell(tmp_path):
    out, sources, root = _il_shared_world(tmp_path / "a", bad_measure="13.0")
    probs = E._load_il_shared(out, sources, root)
    assert any("control measures.csv disagrees with per_seed.csv" in p for p in probs)
    assert any("seeds" in p and "want 1-5" in p for p in probs)                       # that seed then leaves its cell incomplete
    out, sources, root = _il_shared_world(tmp_path / "b")
    del out[("script_task", "best", "il", "S8", "ppo")]                                  # the script row must stay beside the control
    probs = E._load_il_shared(out, sources, root)
    assert probs == ["script_task/best il_S8_ppo: seeds [], want 1-5"]
