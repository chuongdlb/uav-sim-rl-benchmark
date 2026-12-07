"""C1: the `--kill_as_termination` label switch of the hub.

Pinned here:
  * flag OFF is byte-identical: the wrapper's reward, terminated, truncated and info keys equal those of a wrapper built without the argument, the info carries no new key, the wrapper holds no extra
    state, main hands TD3 exactly the reported constructor arguments and meta.json keeps its exact key set (the existing diag-switch tests also run unchanged);
  * flag ON: an env truncation BEFORE the env's own horizon is emitted as terminated=True, truncated=False; the timeout step stays a truncation; a termination stays one; the reward (the -30 included) is bit-equal to
    the flag-OFF reward on the same script; the counter counts the relabels;
  * the refusals (course/task reward, cf_vec, resume) and what meta.json records (only when set).
Runs without a simulator, on the scripted CrazyFlow-shaped S1 env of test_td3_diag_switches."""
import json
import os
import sys

import gymnasium as gym  # noqa: F401
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import ablation_train as at  # noqa: E402
import test_td3_diag_switches as dg  # noqa: E402
from test_td3_diag_switches import FakeCfS1, GOAL, START  # noqa: E402

T = 10                                          # the scripted env's own horizon


class Horizon10(FakeCfS1):
    _max_episode_steps = T


def ep(n, end, far=False, rng=None):
    rng = rng or np.random.default_rng(0)
    return dg._episode_script(rng, n, end, far)


def script_mixed():
    """kill (trunc) at step 4 far, termination at 5 near, timeout truncation at exactly T, kill (trunc) at 7 near, termination at 3 far, trunc at T+0 far."""
    rng = np.random.default_rng(3)
    s = []
    for n, end, far in ((4, "trunc", True), (5, "term", False), (T, "trunc", False), (7, "trunc", False), (3, "term", True), (T, "trunc", True)):
        s += ep(n, end, far, rng)
    return s


def run(env, n):
    env.reset()
    out = []
    for _ in range(n):
        _o, r, term, trunc, info = env.step(np.zeros(4, np.float32))
        out.append((r, term, trunc, dict(info)))
        if term or trunc:
            env.reset()
    return out


def wrapper(script, **kw):
    return at.HarmonizedReward(Horizon10(script), "cf", "S1", reward_mode=kw.pop("mode", "dnorm"), **kw)


# ------------------------------------------------------------------------------------------------------------------------------- the pure rule
@pytest.mark.parametrize("term,trunc,t,Tn,want", [
    (False, True, 4, 10, (True, False)),            # a kill before the horizon becomes a termination
    (False, True, 9, 10, (True, False)),
    (False, True, 10, 10, (False, True)),           # the timeout stays a truncation
    (False, True, 11, 10, (False, True)),
    (True, False, 4, 10, (True, False)),            # a termination stays one
    (True, True, 4, 10, (True, True)),              # both set: untouched (terminated wins downstream as before)
    (False, False, 4, 10, (False, False)),
])
def test_kill_flags_table(term, trunc, t, Tn, want):
    assert at.kill_flags(term, trunc, t, Tn) == want


# ------------------------------------------------------------------------------------------------------------------------------- OFF is byte-identical
@pytest.mark.parametrize("mode", ["dnorm", "absclip"])
def test_flag_off_is_bit_identical_to_a_wrapper_built_without_it(mode):
    s = script_mixed()
    a = run(wrapper(s, mode=mode), 60)
    b = run(wrapper(s, mode=mode, kill_as_termination=False), 60)
    assert [(x[0], x[1], x[2], sorted(x[3])) for x in a] == [(x[0], x[1], x[2], sorted(x[3])) for x in b]
    assert all("harm_kill_relabelled" not in x[3] for x in a + b)


def test_flag_off_leaves_the_envs_own_flags_untouched_and_holds_no_extra_state():
    s = script_mixed()
    w = wrapper(s)
    res = run(w, 40)
    own = [(bool(s[i % len(s)][2]), bool(s[i % len(s)][3])) for i in range(40)]
    assert [(x[1], x[2]) for x in res] == own
    assert w.kill_as_termination is False and w.n_kill_relabelled == 0 and not hasattr(w, "_k_t") and not hasattr(w, "_k_T")


def test_flag_off_reward_equals_the_reference_formula():
    s = script_mixed()
    got = [x[0] for x in run(wrapper(s), 40)]
    want = dg._replay_reference(s, 40, "dnorm", True)
    assert got == pytest.approx(want, abs=0, rel=0)


# ------------------------------------------------------------------------------------------------------------------------------- ON
def test_flag_on_relabels_a_pre_horizon_kill_and_keeps_the_timeout_a_truncation():
    s = script_mixed()
    res = run(wrapper(s, kill_as_termination=True), len(s))
    flags = [(x[1], x[2]) for x in res]
    own = [(bool(t), bool(r)) for (_p, _rpy, t, r) in s]
    ends = [i for i, (t, r) in enumerate(own) if t or r]
    assert [own[i] for i in ends] == [(False, True), (True, False), (False, True), (False, True), (True, False), (False, True)]
    # episodes: kill@4 (relabelled), term@5 (stays), timeout@T (stays truncation), kill@7 (relabelled), term@3 (stays), timeout@T far (stays truncation)
    assert [flags[i] for i in ends] == [(True, False), (True, False), (False, True), (True, False), (True, False), (False, True)]
    non_end = [i for i in range(len(s)) if i not in ends]
    assert all(flags[i] == (False, False) for i in non_end)


def test_flag_on_changes_no_reward_the_minus_30_included():
    s = script_mixed()
    off = run(wrapper(s), len(s))
    on = run(wrapper(s, kill_as_termination=True), len(s))
    assert [x[0] for x in on] == [x[0] for x in off]
    far_kill = [i for i, (p, _r, t, r) in enumerate(s) if r and not t and np.linalg.norm(np.asarray(p) - GOAL) > 0.5]
    assert far_kill and all(on[i][0] == off[i][0] and off[i][3]["harm_distance"] > 0.5 for i in far_kill)       # the -30 still fires on a relabelled far kill


def test_flag_on_counts_relabels_and_marks_the_step_info():
    s = script_mixed()
    w = wrapper(s, kill_as_termination=True)
    res = run(w, len(s))
    assert w.n_kill_relabelled == 2
    marked = [i for i, x in enumerate(res) if x[3].get("harm_kill_relabelled")]
    assert len(marked) == 2 and all(res[i][1] and not res[i][2] for i in marked)


def test_flag_on_counts_far_ends_by_the_envs_own_flags_as_before():
    s = script_mixed()
    off, on = wrapper(s), wrapper(s, kill_as_termination=True)
    run(off, len(s))
    run(on, len(s))
    for k in ("n_end_far", "n_end_far_terminated", "n_end_far_truncated", "n_terminal_penalty"):
        assert getattr(on, k) == getattr(off, k)


def test_flag_on_resets_its_step_counter_on_every_reset():
    s = ep(3, "trunc") * 4
    w = wrapper(s, kill_as_termination=True)
    res = run(w, 12)
    assert [x[1] for x in res if x[1] or x[2]] == [True] * 4 and w.n_kill_relabelled == 4


def test_flag_on_uses_the_envs_own_horizon():
    w = wrapper(ep(4, "trunc"), kill_as_termination=True)
    w.reset()
    assert w._k_T == T and w._k_t == 0


def test_flag_on_is_refused_with_the_course_and_task_rewards():
    for mode in ("course", "task"):
        with pytest.raises(ValueError, match="already emits every failure as a termination"):
            at.HarmonizedReward(Horizon10(ep(3, "trunc")), "cf", "S5" if mode == "task" else "S4", reward_mode=mode, kill_as_termination=True)


# ------------------------------------------------------------------------------------------------------------------------------- build_env and CLI
def test_build_env_threads_the_flag_and_defaults_off(monkeypatch):
    monkeypatch.setattr(at, "make_env", lambda *a, **k: Horizon10(script_mixed()))
    assert at._find_harmonized(at.build_env("cf", "S1", "td3", "dnorm", False, 1, 0)).kill_as_termination is False
    assert at._find_harmonized(at.build_env("cf", "S1", "td3", "dnorm", False, 1, 0, kill_as_termination=True)).kill_as_termination is True


BASE = dg.BASE


def test_cli_default_off_and_the_flag_alone_is_a_recipe_switch():
    a = at.parse_args(BASE)
    assert a.kill_as_termination is False and at.recipe_switches_set(a) is False and at.check_recipe_switch_args(a) is None
    b = at.parse_args(BASE + ["--kill_as_termination"])
    assert b.kill_as_termination is True and at.recipe_switches_set(b) is True and at.check_recipe_switch_args(b) is None


@pytest.mark.parametrize("argv,needle", [
    (["--sim", "cf", "--scenario", "S5", "--algo", "td3", "--reward_mode", "task", "--kill_as_termination"], "course and task"),
    (["--sim", "cf", "--scenario", "S4", "--algo", "td3", "--reward_mode", "course", "--kill_as_termination"], "course and task"),
    (BASE[:6] + ["--kill_as_termination", "--cf_vec", "--n_envs", "64"], "cf_vec"),
])
def test_cli_refusals(argv, needle):
    a = at.parse_args(argv + ["--out", "/nonexistent/x"])
    err = at.check_recipe_switch_args(a)
    assert err and needle in err


# ------------------------------------------------------------------------------------------------------------------------------- main(): the record, only when set
def _main_with_horizon(tmp_path, monkeypatch, extra, name="run"):
    monkeypatch.setattr(at, "course_horizon", lambda env, sim: T)
    return dg._main(tmp_path, monkeypatch, extra, name)


def test_main_default_meta_keeps_its_exact_key_set_and_td3_arguments(tmp_path, monkeypatch):
    kw, meta = _main_with_horizon(tmp_path, monkeypatch, [])
    rest, _noise = dg._strip(kw)
    assert rest == dg.MATRIX_TD3 and "recipe_switches" not in meta and sorted(meta) == dg.MATRIX_META_KEYS


def test_main_flag_on_records_what_flew_and_changes_no_td3_argument(tmp_path, monkeypatch):
    kw0, _ = _main_with_horizon(tmp_path, monkeypatch, [], name="a")
    kw, meta = _main_with_horizon(tmp_path, monkeypatch, ["--kill_as_termination"], name="b")
    assert dg._strip(kw)[0] == dg._strip(kw0)[0]
    assert sorted(set(meta) - {"recipe_switches"}) == dg.MATRIX_META_KEYS
    rs = meta["recipe_switches"]
    assert rs["errors"] == [] and rs["requested"] == {"td3_learning_rate": None, "td3_action_noise": None, "no_terminal_penalty": False, "kill_as_termination": True}
    live = rs["live"]
    assert live["train_kill_as_termination"] is True and live["eval_kill_as_termination"] is True
    assert isinstance(live["train_n_kill_relabelled"], int) and live["train_n_kill_relabelled"] >= 1          # the learn script holds truncated kills
    assert (live["train_n_end_far"], live["train_n_end_far_terminated"], live["train_n_end_far_truncated"]) == (3, 1, 2)       # counted on the env's own flags, as for the default


def test_main_other_switches_keep_their_exact_record_without_the_new_keys(tmp_path, monkeypatch):
    _kw, meta = _main_with_horizon(tmp_path, monkeypatch, ["--no_terminal_penalty"])
    rs = meta["recipe_switches"]
    assert "kill_as_termination" not in rs["requested"] and "train_kill_as_termination" not in rs["live"] and "train_n_kill_relabelled" not in rs["live"]


def test_main_refuses_to_resume_a_run_with_the_flag(tmp_path, monkeypatch):
    dg._stub_modules(monkeypatch)
    monkeypatch.setattr(at, "course_horizon", lambda env, sim: T)
    out = tmp_path / "r"
    (out / "ckpt").mkdir(parents=True)
    import zipfile
    with zipfile.ZipFile(out / "ckpt" / "rl_75000_steps.zip", "w") as z:
        z.writestr("data", "{}")
    (out / "evaluations.npz").write_bytes(b"segment 0")
    (out / "best_eval_model").mkdir()
    (out / "best_eval_model" / "best_model.zip").write_bytes(b"best 0")
    monkeypatch.setattr(sys, "argv", ["ablation_train.py", "--sim", "cf", "--scenario", "S1", "--algo", "td3", "--timesteps", "1500000", "--kill_as_termination", "--out", str(out)])
    with pytest.raises(SystemExit, match="never resumed"):
        at.main()
    assert not (out / "meta.json").exists() and (out / "evaluations.npz").read_bytes() == b"segment 0"


# ---- audit F7: the OFF info key set is pinned to a literal (a new info key on the OFF path would not be byte-identical)
OFF_INFO_KEYS = ["harm_distance", "harm_distance_pre", "harm_dnorm", "harm_tilt"]


@pytest.mark.parametrize("mode", ["dnorm", "absclip"])
def test_flag_off_info_key_set_is_a_literal_on_every_step_including_kills_and_timeouts(mode):
    res = run(wrapper(script_mixed(), mode=mode), 60)
    assert all(sorted(x[3]) == OFF_INFO_KEYS for x in res)


def test_flag_on_adds_exactly_one_key_and_only_on_a_relabelled_step():
    res = run(wrapper(script_mixed(), kill_as_termination=True), 60)
    assert all(sorted(k for k in x[3] if k != "harm_kill_relabelled") == OFF_INFO_KEYS for x in res)
    assert all(("harm_kill_relabelled" in x[3]) == (x[1] and not x[2] and "harm_kill_relabelled" in x[3]) for x in res)
    assert sum("harm_kill_relabelled" in x[3] for x in res) >= 2


# ------------------------------------------------------------------------------------------------------------- the record under a vec env whose envs live in child processes (the pas path)
class ChildProcVec:
    """The surface of SB3's SubprocVecEnv that the record reads: NO `envs` attribute (the audited defect: the record read venv.envs[0] and so wrote nothing on pas); get_attr asks the 'child' env, which resolves a name through
    its wrapper chain (SB3 2.x: env.get_wrapper_attr)."""
    def __init__(self, env):
        self._env = env
        self.asked = []

    def get_attr(self, name, indices=None):
        self.asked.append((name, indices))
        return [self._env.get_wrapper_attr(name)]


def _record(venv_train, venv_eval, flag=True):
    argv = dg.BASE + (["--kill_as_termination"] if flag else ["--no_terminal_penalty"])
    a = at.parse_args(argv)
    return at.recipe_switches_record(a, dg._fake_model() if hasattr(dg, "_fake_model") else _model(), venv_train, venv_eval)


def _model():
    import types
    return types.SimpleNamespace(learning_rate=1e-3, lr_schedule=lambda x: 1e-3, algo=None,
                                 actor=types.SimpleNamespace(optimizer=types.SimpleNamespace(param_groups=[{"lr": 1e-3}])),
                                 critic=types.SimpleNamespace(optimizer=types.SimpleNamespace(param_groups=[{"lr": 1e-3}])),
                                 action_noise=types.SimpleNamespace(_mu=np.zeros(4), _sigma=np.full(4, 0.1)))


def _flown(flag):
    w = wrapper(script_mixed(), kill_as_termination=flag)
    run(w, 40)
    return w


def test_the_record_reads_a_vec_env_without_envs_through_get_attr_and_equals_the_in_process_record():
    import types
    w_t, w_e = _flown(True), _flown(True)
    in_proc = _record(types.SimpleNamespace(envs=[w_t]), types.SimpleNamespace(envs=[w_e]))
    sub = ChildProcVec(w_t), ChildProcVec(w_e)
    child = _record(*sub)
    assert in_proc["errors"] == [] and child["errors"] == [], child["errors"]
    assert child == in_proc and child["live"]["train_n_kill_relabelled"] >= 1 and child["live"]["train_kill_as_termination"] is True
    assert sub[0].asked and all(i == [0] for _n, i in sub[0].asked)                                   # it asked the first env only


def test_the_record_with_the_flag_off_is_unchanged_on_either_vec_env_shape():                         # OFF identity: another switch keeps its exact record
    import types
    w = _flown(False)
    in_proc = _record(types.SimpleNamespace(envs=[w]), types.SimpleNamespace(envs=[w]), flag=False)
    child = _record(ChildProcVec(w), ChildProcVec(w), flag=False)
    assert in_proc["errors"] == [] and child == in_proc
    assert "train_kill_as_termination" not in child["live"] and "train_n_kill_relabelled" not in child["live"]


def test_a_vec_env_that_cannot_answer_is_recorded_as_an_error_not_a_silent_gap():
    class Mute:
        def get_attr(self, name, indices=None):
            raise AttributeError(name)
    rec = _record(Mute(), Mute())
    assert any("train env" in e for e in rec["errors"]) and any("eval env" in e for e in rec["errors"]) and "train_n_kill_relabelled" not in rec["live"]
