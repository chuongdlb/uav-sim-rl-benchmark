"""Provenance of the task arm (gates.md section 5): meta records the mode and the five constants; the evaluator scores a task run in
task mode only and with the run's own constants; the matrix fold refuses a task payload; the evaluator's S8 hold agrees with the
wrapper's 30-step hold at the stacks' control periods."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "experiments"))
import ablation_train as AT      # noqa: E402
import ablation_eval as EV       # noqa: E402
import fold_v3 as F              # noqa: E402


def run_eval(tmp_path, monkeypatch, meta, reward_mode, extra=()):
    run = tmp_path / "run"
    (run / "best_model").mkdir(parents=True, exist_ok=True)
    ck = run / "final_model.zip"
    ck.write_bytes(b"x")
    if meta is not None:
        (run / "meta.json").write_text(json.dumps(meta))
    out = tmp_path / "o.json"
    monkeypatch.setattr(sys, "argv", ["ablation_eval.py", "--sim", "cf", "--scenario", "S8", "--algo", "ppo", "--ckpt", str(ck),
                                      "--reward_mode", reward_mode, "--out", str(out), *extra])
    EV.main()
    return json.loads(out.read_text())


GOOD = dict(reward_mode="task", course_params=dict(AT.TASK_DEFAULTS))


def test_a_task_checkpoint_scored_in_another_mode_is_refused(tmp_path, monkeypatch):
    rec = run_eval(tmp_path, monkeypatch, GOOD, "dnorm")
    assert "disagrees with --reward_mode" in rec["error"]


def test_a_non_task_checkpoint_scored_in_task_mode_is_refused(tmp_path, monkeypatch):
    rec = run_eval(tmp_path, monkeypatch, dict(reward_mode="dnorm"), "task")
    assert "disagrees with --reward_mode" in rec["error"]


def test_a_task_checkpoint_without_recorded_constants_is_refused(tmp_path, monkeypatch):
    rec = run_eval(tmp_path, monkeypatch, dict(reward_mode="task"), "task")
    assert "meta.json course_params" in rec["error"]
    partial = dict(reward_mode="task", course_params={"K_P": 80.0, "G": 200.0, "C": 500.0, "c_rem": 1.0})
    rec = run_eval(tmp_path, monkeypatch, partial, "task")
    assert "lack ['F']" in rec["error"]


def test_task_flags_that_disagree_with_the_runs_meta_are_refused(tmp_path, monkeypatch):
    rec = run_eval(tmp_path, monkeypatch, GOOD, "task", extra=("--course_F", "30"))
    assert "disagree with the run's meta" in rec["error"]


def test_the_fold_objective_separates_task_from_harmonized_and_course():
    assert F.objective_of(dict(reward_mode="task")) == "task"
    assert F.objective_of(dict(train_reward_mode="task", reward_mode="task")) == "task"
    assert F.objective_of(dict(reward_mode="course")) == "course"
    assert F.objective_of(dict(reward_mode="dnorm")) == "harmonized"
    ok, why = F.classify(dict(sim="cf", scenario="S8", algo="ppo", reward_mode="task", course_params=dict(AT.TASK_DEFAULTS)))
    assert not ok and "'task' payload" in why


def test_the_hub_cli_records_task_constants_and_refuses_overrides_of_the_shared_ones():
    ap = AT.build_parser()
    a = ap.parse_args(["--sim", "cf", "--scenario", "S8", "--algo", "ppo", "--seed", "1", "--reward_mode", "task", "--out", "x"])
    assert AT.course_params_from_args(a) == AT.TASK_DEFAULTS
    b = ap.parse_args(["--sim", "cf", "--scenario", "S4", "--algo", "ppo", "--seed", "1", "--reward_mode", "task", "--out", "x"])
    assert "defined for" in AT.course_params_from_args(b)


@pytest.mark.parametrize("sim,dt", [("gpb", 1.0 / 30.0), ("cf", 1.0 / 30.0), ("pas", 1.0 / 30.0), ("fm", 1.0 / 30.0)])
def test_the_evaluator_hold_reaches_1s_exactly_at_the_wrappers_30th_step(sim, dt):
    close = [0.3] * 30
    assert EV.max_hold_seconds(close, dt, 0.5) >= EV.CATCH_HOLD_S
    assert EV.max_hold_seconds(close[:29], dt, 0.5) < EV.CATCH_HOLD_S


# ------------------------------------------------------------------------------------------------ audit cde: SF1 constants, SF2 one headline key
@pytest.mark.parametrize("k,flag,v", [("K_P", "--course_K_P", "20"), ("G", "--course_G", "100"), ("C", "--course_C", "300"),
                                      ("c_rem", "--course_c_rem", "2"), ("F", "--course_F", "30")])
def test_each_task_constant_is_refused_on_the_hub_cli_and_in_the_evaluator_baseline(k, flag, v, tmp_path, monkeypatch):
    ap = AT.build_parser()
    a = ap.parse_args(["--sim", "cf", "--scenario", "S8", "--algo", "ppo", "--seed", "1", "--reward_mode", "task", flag, v, "--out", "x"])
    err = AT.course_params_from_args(a)
    assert isinstance(err, str) and "fixed" in err and k in err
    ok = ap.parse_args(["--sim", "cf", "--scenario", "S8", "--algo", "ppo", "--seed", "1", "--reward_mode", "task",
                        flag, str(AT.TASK_DEFAULTS[k]), "--out", "x"])
    assert AT.course_params_from_args(ok) == AT.TASK_DEFAULTS
    out = tmp_path / "o.json"
    monkeypatch.setattr(sys, "argv", ["ablation_eval.py", "--sim", "cf", "--scenario", "S8", "--algo", "ppo", "--baseline", "zero",
                                      "--reward_mode", "task", flag, v, "--out", str(out)])
    EV.main()
    assert "fixed" in json.loads(out.read_text())["error"]


def test_a_recorded_meta_with_a_retuned_constant_is_refused_by_the_evaluator(tmp_path, monkeypatch):
    rec = run_eval(tmp_path, monkeypatch, dict(reward_mode="task", course_params=dict(AT.TASK_DEFAULTS, F=30.0)), "task")
    assert "fixed" in rec["error"]


def test_the_cpu_evaluator_has_one_task_headline_that_counts_contact_even_on_the_final_checkpoint(tmp_path, monkeypatch):
    """S7 completion_rate has no contact test; task_completion_rate is the wrapper's own record (all checkpoints AND no contact)."""
    import gymnasium as gym
    sys.path.insert(0, HERE)
    import test_task_reward as TR
    T = 40
    import types
    torch_stub = types.ModuleType("torch"); torch_stub.set_num_threads = lambda n: None
    sb3_stub = types.ModuleType("stable_baselines3"); sb3_stub.PPO = sb3_stub.TD3 = object
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "stable_baselines3", sb3_stub)

    class Scripted(gym.Wrapper):
        def __init__(self, env, script):
            super().__init__(env); self.script, self.i = script, 0

        def reset(self, **kw):
            self.i = 0
            return self.env.reset(**kw)

        def step(self, a):
            s = self.script[min(self.i, len(self.script) - 1)]; self.i += 1
            return self.env.step(s)

    def run(sc, script):
        plant = TR.FakeTask("cf", sc, T=T)
        plant.CTRL_FREQ = 30
        if sc == "S8":
            AT.task_s8_counter_fix(plant, "cf")
        env = Scripted(AT.HarmonizedReward(plant, "cf", sc, reward_mode="task"), script)
        monkeypatch.setattr(EV, "build_env", lambda *a, **k: env)
        out = tmp_path / f"{sc}_{len(script)}.json"
        monkeypatch.setattr(sys, "argv", ["ablation_eval.py", "--sim", "cf", "--scenario", sc, "--algo", "ppo", "--baseline", "zero",
                                          "--reward_mode", "task", "--episodes", "2", "--spawn_jitter", "0", "--out", str(out)])
        EV.main()
        return json.loads(out.read_text())

    cps = [dict(pos=list(c)) for c in TR.CPS7]
    clean = run("S7", cps)
    assert clean["task_completion_rate"] == 100.0 and clean["completion_metric"] == "all_checkpoints_no_contact"
    # contact on the final checkpoint step: the plant's latch is set on the completing step (it does not end the episode natively)
    touch = run("S7", cps[:-1] + [dict(pos=list(TR.CPS7[-1]), collide=True)])
    assert touch["completion_rate"] == 100.0           # the old S7 key has no contact test ...
    assert touch["task_completion_rate"] == 0.0        # ... the task headline does
    assert run("S5", TR.to_goal5())["task_completion_rate"] == 100.0
    assert run("S8", [dict(pos=[2.8, 0.0, 0.5])] * 40)["task_completion_rate"] == 100.0


def test_the_cpu_evaluator_raises_when_its_s8_hold_and_the_wrappers_record_split_away_from_the_boundary(tmp_path, monkeypatch):
    import gymnasium as gym
    sys.path.insert(0, HERE)
    import test_task_reward as TR
    import types
    torch_stub = types.ModuleType("torch"); torch_stub.set_num_threads = lambda n: None
    sb3_stub = types.ModuleType("stable_baselines3"); sb3_stub.PPO = sb3_stub.TD3 = object
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "stable_baselines3", sb3_stub)

    class Scripted(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env); self.i = 0

        def reset(self, **kw):
            self.i = 0
            return self.env.reset(**kw)

        def step(self, a):
            self.i += 1
            o, r, term, trunc, info = self.env.step(dict(pos=[2.8, 0.0, 0.5]))
            if term:
                info["harm_k"] = 0              # a wrapper record that says "not caught" after a 1.0 s hold: the evaluator must stop
            return o, r, term, trunc, info

    plant = TR.FakeTask("cf", "S8", T=120)
    plant.CTRL_FREQ = 30
    AT.task_s8_counter_fix(plant, "cf")
    env = Scripted(AT.HarmonizedReward(plant, "cf", "S8", reward_mode="task"))
    monkeypatch.setattr(EV, "build_env", lambda *a, **k: env)
    monkeypatch.setattr(sys, "argv", ["ablation_eval.py", "--sim", "cf", "--scenario", "S8", "--algo", "ppo", "--baseline", "zero", "--reward_mode", "task",
                                      "--episodes", "1", "--spawn_jitter", "0", "--out", str(tmp_path / "o.json")])
    with pytest.raises(RuntimeError, match="evaluator hold"):
        EV.main()
