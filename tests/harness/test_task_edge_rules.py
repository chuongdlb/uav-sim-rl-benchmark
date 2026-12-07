"""Edge rules, rate checks and the float32 boundary of the task arm (audit s578 (a)/(b) SF1, SF2, SF4, SF5 and the S8 tie ruling).

One semantics on every stack, CPU and IsaacLab alike:
  * a contact, or an env termination that is not a completion, on the LAST clock step is a failure (terminated, -F), not a timeout;
  * on S7 a contact step pays no G, even if it passes a checkpoint (contact wins);
  * a contact on the step that completes S5 / S7 loses the completion (-F, no C); on S8 the Catch predicate has no contact clause, so the
    completion wins (C + c_rem*(T-t), no -F, task completion 1); a contact on any earlier S8 step still ends the episode as -F.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ablation_train as AT      # noqa: E402
import ablation_eval as EV       # noqa: E402
import test_task_reward as TR    # noqa: E402
import test_task_s8_counter as TS  # noqa: E402

P = dict(AT.TASK_DEFAULTS)
SIMS = TR.SIMS
CLOSE = [2.8, 0.0, 0.5]


# ------------------------------------------------------------------------------------------------ SF1: the hold is 1.0 s only at 30 Hz
@pytest.mark.parametrize("sim", SIMS)
def test_a_50hz_50_step_plant_is_refused_at_reset(sim):
    """A stale tree (the in-tree fm: SIM_DT 0.02, 50 catch steps) would pay C for a 0.6 s hold; its 50-step counter never fires first."""
    plant = TR.FakeTask(sim, "S8", ctrl_dt=0.02, catch_steps=50)
    AT.task_s8_counter_fix(plant, sim)
    with pytest.raises(RuntimeError, match="not 1.0 s"):
        AT.HarmonizedReward(plant, sim, "S8", reward_mode="task").reset()


@pytest.mark.parametrize("sim", SIMS)
def test_a_30hz_plant_whose_own_threshold_is_not_30_is_refused(sim):
    plant = TR.FakeTask(sim, "S8", catch_steps=50)
    AT.task_s8_counter_fix(plant, sim)
    with pytest.raises(RuntimeError, match="own catch threshold is 50"):
        AT.HarmonizedReward(plant, sim, "S8", reward_mode="task").reset()


def test_the_hubs_control_period_reader_is_the_evaluators():
    for sim in SIMS:
        plant = TR.FakeTask(sim, "S8")
        if sim == "gpb":
            plant.CTRL_TIMESTEP = 1.0 / 30.0
        assert AT.task_ctrl_dt(plant, sim) == EV.ctrl_dt(type("W", (), {"unwrapped": plant})(), sim)


# ------------------------------------------------------------------------------------------------ SF2: completion is the plant's latch
@pytest.mark.parametrize("sim", SIMS)
def test_float32_boundary_plant_stricter_than_the_wrapper_is_recorded_not_raised(sim):
    """The wrapper (float64) counts 30 close steps at d = 0.5 - 5e-10; the plant (float32 distance) does not: recorded, resynced, no raise."""
    env = TR.wrap(sim, "S8", T=200, native_offset=+1e-9)
    p = [3.0 - 0.5 + 5e-10, 0.0, 0.5]                     # d = 0.5 - 5e-10 from the target at (3, 0, 0.5)
    rows = TR.run(env, [dict(pos=p)] * 40)
    info = rows[29][3]
    assert info["harm_fp_boundary"] == 30 and info["harm_boundary_steps"] == 30 and not rows[29][1]     # one recorded split per boundary step
    assert env.fp_boundary_total >= 1 and info["harm_hold"] == 0                   # resynced to the plant's counter
    assert all(r[3]["harm_failure"] == 0.0 and r[3]["harm_completion"] == 0.0 for r in rows)


@pytest.mark.parametrize("sim", SIMS)
def test_float32_boundary_plant_looser_than_the_wrapper_completes_on_the_plants_latch(sim):
    """The plant counts 30 close steps at d = 0.5 + 5e-10; the wrapper does not. The plant's latch decides: C is paid, the step is recorded."""
    env = TR.wrap(sim, "S8", T=200, native_offset=-1e-9)
    p = [3.0 - 0.5 - 5e-10, 0.0, 0.5]
    rows = TR.run(env, [dict(pos=p)] * 40)
    r, term, trunc, info = rows[-1]
    assert len(rows) == 30 and term and info["harm_fp_boundary"] == 30 and info["harm_completion"] > 0 and info["harm_failure"] == 0.0
    assert info["harm_k"] >= info["harm_n"] and not info["harm_collided"]            # task_completion_rate counts it


@pytest.mark.parametrize("sim", SIMS)
def test_a_disagreement_away_from_the_boundary_still_raises(sim):
    env = TR.wrap(sim, "S8", T=200, native_offset=-0.2)      # the plant sees d = 0.4, the wrapper d = 0.6: no step near 0.5 m
    with pytest.raises(RuntimeError, match="disagree"):
        TR.run(env, [dict(pos=[3.0 - 0.6, 0.0, 0.5])] * 40)


# ------------------------------------------------------------------------------------------------ SF4: tests a wrong version passed
class AutoReset:
    """What SB3's DummyVecEnv does with one env: when the episode ends, reset it (the next step belongs to the next episode)."""
    def __init__(self, env):
        self.env = env

    def reset(self):
        return self.env.reset()

    def step(self, a):
        out = self.env.step(a)
        if out[2] or out[3]:
            self.env.reset()
        return out


@pytest.mark.parametrize("sim", SIMS)
def test_two_episodes_through_the_auto_reset_contact_latch_is_cleared(sim):
    v = AutoReset(TR.wrap(sim, "S5"))
    first = TR.run(v, [dict(pos=[0.1, 0.1, 0.5], collide=True)])
    assert first[-1][1] and first[-1][3]["harm_failure"] == -P["F"]
    second = TR.run(v, TR.to_goal5())
    assert all(r[3]["harm_failure"] == 0.0 for r in second) and second[-1][3]["harm_completion"] > 0 and len(second) == 10


@pytest.mark.parametrize("sim", SIMS)
def test_two_episodes_through_the_auto_reset_hold_count_restarts(sim):
    v = AutoReset(TR.wrap(sim, "S8", T=120))
    first = TR.run(v, [dict(pos=CLOSE)] * 20 + [dict(pos=CLOSE, kill=True)])
    assert first[-1][3]["harm_failure"] == -P["F"]
    second = TR.run(v, [dict(pos=CLOSE)] * 15)
    assert second[-1][3]["harm_hold"] == 15 and second[-1][3]["harm_completion"] == 0.0 and not second[-1][1]


def test_build_env_applies_the_s8_counter_fix_and_dies_without_it(monkeypatch):
    monkeypatch.setattr(AT, "make_env", lambda sim, sc, algo, *a: TR.FakeTask("cf", "S8"))
    e = AT.build_env("cf", "S8", "ppo", "task", False, 1, 0)
    assert AT.task_s8_counter_applied(e, "cf")
    monkeypatch.setattr(AT, "task_s8_counter_fix", lambda env, sim: env)       # the call removed
    with pytest.raises(RuntimeError, match="built without the catch-counter fix"):
        AT.build_env("cf", "S8", "ppo", "task", False, 1, 0)


@pytest.mark.parametrize("sim", ["gpb", "cf", "pas"])
def test_the_read_back_checks_the_hubs_own_wrapper_not_just_a_method_of_that_name(sim):
    plant = TR.FakeTask(sim, "S8")
    meth = AT.TASK_S8_COUNTER[sim][0]
    setattr(plant, meth, lambda: 0.0)                  # some other instance-level override of that name
    plant.task_s8_counter_fixed = True
    assert not AT.task_s8_counter_applied(plant, sim)
    plant2 = TR.FakeTask(sim, "S8")
    AT.task_s8_counter_fix(plant2, sim)
    assert AT.task_s8_counter_applied(plant2, sim)


@pytest.mark.parametrize("sim", SIMS)
def test_counter_equals_wrapper_equals_the_evaluators_max_hold_on_every_step(sim):
    rng = np.random.default_rng(11)
    dt = 1.0 / 30.0
    for ep in range(40):
        env = TS.built(sim)
        env.reset()
        base = env.unwrapped
        latch = AT.TASK_CATCH_ATTR[sim]
        dists, p_close = [], float(rng.uniform(0.6, 0.99))
        for t in range(1, 200):
            o, r, term, trunc, info = env.step(TS.CLOSE if rng.random() < p_close else TS.OUT)
            dists.append(info["harm_distance"])
            wrapper = info["harm_hold"] >= 30
            assert bool(getattr(base, latch)) == wrapper                                              # plant == wrapper
            assert (EV.max_hold_seconds(dists, dt, 0.5) >= EV.CATCH_HOLD_S) == wrapper                # evaluator == wrapper
            if term or trunc:
                break


# ------------------------------------------------------------------------------------------------ SF5: one semantics on every stack
@pytest.mark.parametrize("sim", SIMS)
@pytest.mark.parametrize("sc", ["S5", "S7", "S8"])
def test_a_failure_on_the_last_clock_step_is_terminated_with_F_not_a_timeout(sim, sc):
    """S5/S7: a contact on the last step. S8: the plant's own termination (gpb/cf/pas collision, fm crash) on the last step."""
    T = 12
    env = TR.wrap(sim, sc, T=T)
    last = dict(pos=[5.0, 5.0, 1.0], collide=True) if sc != "S8" else dict(pos=[0.1, 0.1, 0.5], kill=True)
    rows = TR.run(env, [dict(pos=[0.1, 0.1, 0.5])] * (env._c_T - 1) + [last])
    r, term, trunc, info = rows[-1]
    assert len(rows) == env._c_T and term and not trunc and info["harm_failure"] == -P["F"] and info["harm_completion"] == 0.0


@pytest.mark.parametrize("sim", SIMS)
def test_s7_a_contact_step_pays_no_G_even_when_it_passes_a_checkpoint(sim):
    env = TR.wrap(sim, "S7")
    rows = TR.run(env, [dict(pos=list(TR.CPS7[0]), collide=True)])
    r, term, trunc, info = rows[-1]
    assert term and info["harm_gate_event"] == 0.0 and info["harm_failure"] == -P["F"] and info["harm_k"] == 1


@pytest.mark.parametrize("sim", SIMS)
def test_s7_contact_on_the_completing_step_loses_the_completion(sim):
    env = TR.wrap(sim, "S7")
    rows = TR.run(env, [dict(pos=list(c)) for c in TR.CPS7[:-1]] + [dict(pos=list(TR.CPS7[-1]), collide=True)])
    r, term, trunc, info = rows[-1]
    assert term and info["harm_completion"] == 0.0 and info["harm_failure"] == -P["F"] and info["harm_gate_event"] == 0.0
    assert info["harm_collided"] and not (info["harm_k"] >= info["harm_n"] and not info["harm_collided"])     # task completion 0


@pytest.mark.parametrize("sim", SIMS)
def test_s8_the_completion_wins_a_tie_with_the_plants_own_termination(sim):
    """The 30th close step is also the step the plant ends the episode for another reason (kill): C is paid, no -F, task completion 1."""
    env = TR.wrap(sim, "S8", T=120)
    rows = TR.run(env, [dict(pos=CLOSE)] * 29 + [dict(pos=CLOSE, kill=True)])
    r, term, trunc, info = rows[-1]
    assert len(rows) == 30 and term and not trunc
    assert info["harm_completion"] > 0 and info["harm_failure"] == 0.0
    assert info["harm_k"] >= info["harm_n"] and not info["harm_collided"]


@pytest.mark.parametrize("sim", SIMS)
def test_s8_a_plant_termination_on_an_earlier_step_is_still_minus_F(sim):
    env = TR.wrap(sim, "S8", T=120)
    rows = TR.run(env, [dict(pos=CLOSE)] * 10 + [dict(pos=CLOSE, kill=True)])
    assert rows[-1][1] and rows[-1][3]["harm_failure"] == -P["F"] and rows[-1][3]["harm_completion"] == 0.0


def test_the_pure_functions_carry_the_s8_tie_and_the_last_step_rule():
    kw = dict(R_prev=3.0, R_post=0.0, k_pre=0, k_post=1, n=1, t=100, T=200, tilt=0.0, speed=0.0, clr=None, ended=True, p=P)
    won = AT.task_terms(contact=True, contact_wins=False, **kw)
    assert won["completion"] > 0 and won["failure"] == 0.0
    lost = AT.task_terms(contact=True, contact_wins=True, **kw)
    assert lost["completion"] == 0.0 and lost["failure"] == -P["F"]
    assert AT.task_flags(True, True, True, False, contact_wins=False) == (True, False)
    # an env termination on the last clock step (t == T) is a failure, not a timeout
    last = dict(kw, t=200, k_post=0, R_post=2.0)
    assert AT.task_terms(contact=False, env_term=True, **last)["failure"] == -P["F"]
    assert AT.task_terms(contact=False, env_term=False, **last)["failure"] == 0.0           # no termination: a real timeout
    assert AT.task_flags(True, False, False, True, env_term=True) == (True, False)
    assert AT.task_flags(True, False, False, True, env_term=False) == (False, True)


def test_the_course_methods_the_task_arm_leaves_alone_are_pinned_too():
    import hashlib, inspect
    src = inspect.getsource(AT.HarmonizedReward._course_reset) + inspect.getsource(AT.HarmonizedReward._course_step)
    assert hashlib.sha256(src.encode()).hexdigest() == "3d393ae47e0423927be072a4826c3d87ca70c93028f781abef2808c835926faa"


@pytest.mark.parametrize("sim", SIMS)
def test_one_boundary_step_does_not_license_a_later_real_disagreement(sim):
    """The tolerance is per step: step 1 sits exactly on the 0.5 m boundary (the plant, wrong by 0.2 m, splits from the wrapper there: allowed and
    recorded); step 2 is 0.6 m from the target, 0.1 m outside the band: the split raises. (It used to be absorbed, 'any earlier boundary step'.)"""
    env = TR.wrap(sim, "S8", T=200, native_offset=-0.2)
    with pytest.raises(RuntimeError, match="farther than"):
        TR.run(env, [dict(pos=[3.0 - 0.5, 0.0, 0.5]), dict(pos=[3.0 - 0.6, 0.0, 0.5])])
    env = TR.wrap(sim, "S8", T=200, native_offset=-0.2)
    rows = TR.run(env, [dict(pos=[3.0 - 0.5, 0.0, 0.5])])                    # the boundary step alone is recorded, not raised
    assert rows[0][3]["harm_fp_boundary"] == 1
