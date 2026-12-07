"""Tests of the two label switches of the staged trainers (labelflip/fm and labelflip/pas): with the switch off the trainer is the matrix trainer (the only matrix lines the staged trainer
removes are the planned signature/construction lines), the truth tables of the two pure switch functions, the behaviour of each switch on a scripted env, the reward is the same with the switch on and off,
and the argument guard and the label_switch record. Runs without a simulator."""
import difflib
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REF = {"fm": os.path.join(ROOT, "harness", "cpu", "trainers", "ablation_train.5270168c.py"), "pas": os.path.join(ROOT, "harness", "cpu", "trainers", "ablation_train.407ddf05.py")}
OUT = {"fm": os.path.join(HERE, "fm", "ablation_train.py"), "pas": os.path.join(HERE, "pas", "ablation_train.py")}
FLAG = {"fm": "kill_as_truncation", "pas": "kill_as_termination"}


def text(p):
    return open(p).read()

@pytest.mark.parametrize("kind", ["fm", "pas"])
def test_only_planned_lines_are_removed_from_the_matrix_trainer(kind):
    old, new = text(REF[kind]).splitlines(), text(OUT[kind]).splitlines()
    removed = [l[1:] for l in difflib.unified_diff(old, new, lineterm="", n=0) if l.startswith("-") and not l.startswith("---")]
    planned = {"fm": ['    def __init__(self, env, sim, scenario, reward_mode="dnorm"):',
                      "              gpb_fixed_target=False, spawn_jitter=0.0, env_factory=None):",
                      "    e = HarmonizedReward(e, sim, scenario, reward_mode=reward_mode)",
                      "                                 spawn_jitter=args.spawn_jitter)"],
               "pas": ['    def __init__(self, env, sim, scenario, reward_mode="dnorm", course_params=None):',
                       "              gpb_fixed_target=False, spawn_jitter=0.0, env_factory=None, course_params=None):",
                       "    e = HarmonizedReward(e, sim, scenario, reward_mode=reward_mode, course_params=course_params)",
                       "                                 spawn_jitter=args.spawn_jitter, course_params=course_params)"]}[kind]
    assert sorted(removed) == sorted(planned)


def load(kind):
    spec = importlib.util.spec_from_file_location(f"lf_{kind}", OUT[kind])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_kill_flags_truth_tables():
    pas, fm = load("pas"), load("fm")
    for term in (False, True):
        for trunc in (False, True):
            for t in (5, 10, 11):
                exp = (True, False) if (trunc and not term and t < 10) else (term, trunc)
                assert pas.kill_flags(term, trunc, t, 10) == exp
            exp = (False, True) if (term and not trunc) else (term, trunc)
            assert fm.kill_flags_trunc(term, trunc) == exp


import gymnasium as _gym  # noqa: E402


class StubEnv(_gym.Env):
    """Steps a scripted list of (terminated, truncated); the wrapper's measure is replaced so no simulator is needed."""
    def __init__(self, script):
        super().__init__()
        self.script, self.i = script, 0
        import gymnasium as gym
        import numpy as np
        self.observation_space = gym.spaces.Box(-1, 1, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

    def reset(self, **kw):
        self.i = 0
        return [0.0, 0.0, 0.0], {}

    def step(self, a):
        te, tr = self.script[self.i]
        self.i += 1
        return [0.0, 0.0, 0.0], 1.0, te, tr, {}


def wrapped(mod, kind, script, flag):
    import gymnasium as gym
    import numpy as np
    base = StubEnv(script)
    kw = {FLAG[kind]: flag}
    w = mod.HarmonizedReward(base, "pas" if kind == "pas" else "fm", "S3", reward_mode="absclip", **kw)
    mod.active_goal = lambda base, sim, scenario: np.zeros(3)
    w._measure = lambda obs: (1.0, 0.0, 0.0, 0.0, np.zeros(3))
    if kind == "pas":
        mod.course_horizon = lambda env, sim: 4
    return w


def run(w, n):
    w.reset()
    return [tuple(bool(x) for x in w.step(None)[2:4]) for _ in range(n)]


@pytest.mark.parametrize("flag", [False, True])
def test_fm_switch_relabels_terminations_only_and_off_changes_nothing(flag):
    fm = load("fm")
    script = [(False, False), (True, False), (False, False), (False, True)]
    w = wrapped(fm, "fm", script, flag)
    got = run(w, 4)
    assert got == ([(False, False), (False, True), (False, False), (False, True)] if flag else script)
    assert (w.n_kill_relabelled, w.n_end_env_terminated, w.n_end_env_truncated) == ((1, 1, 1) if flag else (0, 0, 0))


@pytest.mark.parametrize("flag", [False, True])
def test_pas_switch_relabels_pre_horizon_truncations_only_and_the_timeout_stays(flag):
    pas = load("pas")
    script = [(False, False), (False, True), (False, False), (False, True)]        # T = 4: step 2 is a kill, step 4 the timeout
    w = wrapped(pas, "pas", script, flag)
    got = run(w, 4)
    assert got == ([(False, False), (True, False), (False, False), (False, True)] if flag else script)
    assert w.n_kill_relabelled == (1 if flag else 0)


@pytest.mark.parametrize("kind", ["fm", "pas"])
def test_the_reward_is_the_same_with_the_switch_on_and_off(kind):
    mod = load(kind)
    script = [(False, False), (True, False) if kind == "fm" else (False, True), (False, False)]
    r = []
    for flag in (False, True):
        w = wrapped(mod, kind, script, flag)
        w.reset()
        r.append([w.step(None)[1] for _ in range(3)])
    assert r[0] == r[1]


@pytest.mark.parametrize("kind", ["fm", "pas"])
def test_args_guard_and_record(kind):
    mod = load(kind)
    ns = lambda **k: types.SimpleNamespace(**{"sim": kind, "scenario": "S3", "reward_mode": "absclip", "cf_vec": False, FLAG[kind]: True, **k})   # noqa: E731
    assert mod.check_label_switch_args(ns()) is None
    assert mod.check_label_switch_args(ns(scenario="S4")) and mod.check_label_switch_args(ns(reward_mode="course")) and mod.check_label_switch_args(ns(sim="gpb"))
    assert mod.check_label_switch_args(ns(**{FLAG[kind]: False})) is None and mod.label_switch_record(ns(**{FLAG[kind]: False}), None, None) is None
    # the record reads EVERY env of a DummyVecEnv-like object
    flagged = [wrapped(mod, kind, [(False, False)] * 3, True) for _ in range(2)]
    flagged[1].n_kill_relabelled = 7
    venv = types.SimpleNamespace(envs=flagged)
    rec = mod.label_switch_record(ns(), venv, venv)
    assert rec["errors"] == [] and rec["live"]["train_n_kill_relabelled"] == 7 and rec["live"]["train_n_kill_relabelled_per_env"] == [0, 7]
    assert rec["live"]["eval_flag"] == [True, True]
