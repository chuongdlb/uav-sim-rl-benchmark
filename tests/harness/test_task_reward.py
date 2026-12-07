"""The `task` reward arm: S5 / S7 / S8 on synthetic info streams.

A scriptable fake env carries each stack's OWN attribute names, and the real HarmonizedReward wraps it. Every plant
here is built so that CONTACT DOES NOT END THE EPISODE NATIVELY (gpb S5, fm S5, every S7), which is the case the
review's B1 is about: a test on a plant that already ends on contact pays -F whether or not the wrapper works.
No simulator is needed.
"""
import os
import sys

import numpy as np
import pytest
import gymnasium as gym

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ablation_train as AT      # noqa: E402

P = dict(AT.TASK_DEFAULTS)
GOAL5 = np.array([6.0, 3.0, 1.5])
CPS7 = [np.array([2.0, 2.5, 1.5]), np.array([-1.5, 4.5, 2.0]), np.array([2.5, 6.5, 1.0]),
        np.array([-1.0, 8.5, 2.5]), np.array([1.5, 10.5, 1.5])]
SIMS = ("gpb", "cf", "pas", "fm")


class FakeTask(gym.Env):
    """sim in gpb/cf/pas/fm, scenario S5/S7/S8. action = dict(pos=[x,y,z], tgt=[x,y,z] (S8 target), collide=bool, kill=bool).
    Contact never ends the episode here. S8: `native` = 'fixed' (counter resets on exit), 'decay' (the deployed -1 on exit)
    or None (no native catch end); the native catch latch is under each stack's own name."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float64)
    action_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float64)

    def __init__(self, sim, sc, T=60, native="fixed", ctrl_dt=1.0 / 30.0, catch_steps=30):
        self.sim, self.sc, self.native = sim, sc, native
        if sim == "gpb":
            self.EPISODE_LEN_SEC, self.PYB_FREQ, self.PYB_STEPS_PER_CTRL = T / 30.0, 240, 8
            self.obstacle_positions, self.OBSTACLE_RADIUS = [np.array([5.0, 5.0, 0.0])], 0.3
            self._obs_xy = np.array([[5.0, 5.0]]); self._obs_radii = np.array([0.3]); self._obs_types = np.array([0])
        elif sim == "fm":
            self.EPISODE_LEN_SEC = T / 30.0
            self._obs_positions, self._obs_radii = np.array([[5.0, 5.0, 2.0]]), np.array([0.3])
            self._obs_types = np.array([0])
        else:
            self._max_episode_steps = T
            self._obs_positions, self._obs_radii = np.array([[5.0, 5.0, 0.75]]), np.array([0.3])
            self._obs_types = np.array([0])
        if sc == "S5":
            if sim == "gpb":
                self.target_position = GOAL5.copy()
            else:
                self.GOAL = GOAL5.copy()
        if sc == "S7":
            if sim == "gpb":
                self.checkpoints = [g.copy() for g in CPS7]
            elif sim == "fm":
                self.CHECKPOINTS = [g.astype(np.float32) for g in CPS7]
            else:
                self.CHECKPOINT_POSITIONS = [g.copy() for g in CPS7]
        # the rate and the plant's own catch threshold, under each stack's names (the hub refuses a plant whose 30 steps are not 1.0 s)
        if sim == "gpb":
            self.CTRL_TIMESTEP, self.CONSECUTIVE_CATCH_STEPS, self.consecutive_close_steps = ctrl_dt, catch_steps, 0
        elif sim == "fm":
            self.SIM_DT, self._catch_steps, self._consecutive_catch = ctrl_dt, catch_steps, 0
        else:
            self.CTRL_FREQ, self.CATCH_STEPS_REQUIRED, self.catch_steps = int(round(1.0 / ctrl_dt)), catch_steps, 0
        self.native_offset = 0.0         # metres added to the distance the PLANT tests (a float32 plant vs the wrapper's float64)
        self.T_env = AT.course_horizon(self, sim)

    # the plant's reward method (inert here): the hub's S8 fix shadows it on the INSTANCE, like on a real plant
    def _computeReward(self): return 0.0
    def _compute_reward(self): return 0.0

    def _k_attr(self):
        return {"gpb": "current_cp_index", "fm": "_current_checkpoint", "cf": "current_cp", "pas": "current_cp"}[self.sim]

    def _set_target(self, g):
        if self.sim == "gpb":
            self.target_position = np.asarray(g, dtype=np.float64)
        else:
            self._target_pos = np.asarray(g, dtype=np.float64)

    def _getDroneStateVector(self, i):
        s = np.zeros(20); s[0:3] = self.p; s[10:13] = self.v
        return s

    def _get_pos(self): return self.p.copy()
    def _get_vel(self): return self.v.copy()
    def _get_rpy(self): return np.zeros(3)

    def _obs(self):
        o = np.zeros(12); o[0:3] = self.p; o[6:9] = self.v
        return o

    def reset(self, seed=None, options=None):
        self.p = np.array([0.0, 0.0, 0.5]); self.v = np.zeros(3); self.t = 0; self.close = 0; self.caught = False
        setattr(self, AT.TASK_CONTACT_ATTR[self.sim], False)
        if self.sc == "S7":
            setattr(self, self._k_attr(), 0)
        if self.sc == "S8":
            self._set_target([3.0, 0.0, 0.5])
            setattr(self, AT.TASK_CATCH_ATTR[self.sim], False)
        return self._obs(), {}

    def step(self, a):
        prev = self.p.copy()
        self.p = np.asarray(a["pos"], dtype=np.float64); self.v = self.p - prev; self.t += 1
        if self.sc == "S7":
            k = getattr(self, self._k_attr())
            if k < len(CPS7) and np.linalg.norm(self.p - CPS7[k]) < 0.6:
                setattr(self, self._k_attr(), k + 1)
        if self.sc == "S8":
            if "tgt" in a:
                self._set_target(a["tgt"])
            tgt = self.target_position if self.sim == "gpb" else self._target_pos
            if np.linalg.norm(self.p - tgt) + self.native_offset < 0.5:
                self.close += 1
            else:
                self.close = 0 if self.native == "fixed" else max(0, self.close - 1)
            setattr(self, AT.TASK_S8_COUNTER_ATTR[self.sim], self.close)
            if self.native and self.close >= 30:
                setattr(self, AT.TASK_CATCH_ATTR[self.sim], True)
        if a.get("collide"):
            setattr(self, AT.TASK_CONTACT_ATTR[self.sim], True)
        term = bool(a.get("kill") or (self.sc == "S8" and self.native
                                      and getattr(self, AT.TASK_CATCH_ATTR[self.sim], False)))
        trunc = self.t >= self.T_env
        return self._obs(), 0.0, term, trunc, {}


def wrap(sim="gpb", sc="S5", **kw):
    offset = kw.pop("native_offset", 0.0)
    plant = FakeTask(sim, sc, **kw)
    plant.native_offset = offset
    if sc == "S8":
        AT.task_s8_counter_fix(plant, sim)
    env = AT.HarmonizedReward(plant, sim, sc, reward_mode="task")
    env.reset()
    return env


def run(env, actions):
    rows = []
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        rows.append((r, term, trunc, info))
        if term or trunc:
            break
    return rows


def to_goal5(n_before=0):
    """Straight line from the spawn to 0.4 m short of the goal in 10 steps (d < 0.5 on the last)."""
    g = GOAL5
    s = np.array([0.0, 0.0, 0.5])
    end = g - 0.4 * (g - s) / np.linalg.norm(g - s)
    return [dict(pos=list(s + (end - s) * (i + 1) / 10.0)) for i in range(10)]


# ------------------------------------------------------------------------------------------------ B1: wrapper-ended -F
@pytest.mark.parametrize("sim", SIMS)
@pytest.mark.parametrize("sc", ["S5", "S7"])
def test_first_contact_ends_the_episode_and_pays_F_on_a_plant_that_does_not_end(sim, sc):
    env = wrap(sim, sc)
    rows = run(env, [dict(pos=[0.1, 0.1, 0.5]), dict(pos=[0.2, 0.2, 0.5], collide=True), dict(pos=[0.3, 0.3, 0.5])])
    assert len(rows) == 2                                          # stopped at the first contact step
    r, term, trunc, info = rows[1]
    assert term and not trunc
    assert info["harm_env_terminated"] is False and info["harm_env_truncated"] is False     # the ENV did not end it
    assert info["harm_failure"] == -P["F"] and info["harm_completion"] == 0.0
    assert info["harm_collided"] is True


@pytest.mark.parametrize("sim", SIMS)
def test_contact_on_the_completing_step_pays_F_and_no_C_s5(sim):
    env = wrap(sim, "S5")
    acts = to_goal5()
    acts[-1] = dict(pos=acts[-1]["pos"], collide=True)
    rows = run(env, acts)
    r, term, trunc, info = rows[-1]
    assert len(rows) == 10 and term and not trunc
    assert info["harm_completion"] == 0.0 and info["harm_failure"] == -P["F"]


@pytest.mark.parametrize("sim", SIMS)
def test_contact_on_the_last_step_of_the_clock_is_still_a_failure(sim):
    env = wrap(sim, "S7", T=6)
    rows = run(env, [dict(pos=[0.1, 0.1, 0.5])] * 5 + [dict(pos=[0.2, 0.2, 0.5], collide=True)])
    r, term, trunc, info = rows[-1]
    assert len(rows) == 6 and term and not trunc and info["harm_failure"] == -P["F"]


def test_a_later_contact_latch_stays_latched_but_the_episode_is_already_over():
    env = wrap("gpb", "S5")
    rows = run(env, [dict(pos=[0.1, 0.1, 0.5], collide=True)])
    assert rows[0][1] is True


# ------------------------------------------------------------------------------------------------ S5
@pytest.mark.parametrize("sim", SIMS)
def test_s5_clean_arrival_pays_C_plus_c_rem_and_terminates(sim):
    env = wrap(sim, "S5")
    rows = run(env, to_goal5())
    r, term, trunc, info = rows[-1]
    T = env._c_T
    assert term and not trunc and len(rows) == 10
    assert info["harm_completion"] == P["C"] + P["c_rem"] * (T - 10)
    assert info["harm_failure"] == 0.0 and info["harm_gate_event"] == 0.0     # no G on S5
    assert abs(info["harm_R"]) == 0.0


@pytest.mark.parametrize("sim", SIMS)
@pytest.mark.parametrize("hold_d", [0.55, 0.7])
def test_s5_holding_outside_the_radius_never_completes_and_times_out(sim, hold_d):
    env = wrap(sim, "S5", T=40)
    s = np.array([0.0, 0.0, 0.5])
    spot = GOAL5 - hold_d * (GOAL5 - s) / np.linalg.norm(GOAL5 - s)
    rows = run(env, [dict(pos=list(spot))] * 60)
    r, term, trunc, info = rows[-1]
    assert trunc and not term and len(rows) == env._c_T      # gpb's own clock runs T+2 here (course_horizon)
    assert all(x[3]["harm_completion"] == 0.0 and x[3]["harm_failure"] == 0.0 for x in rows)


@pytest.mark.parametrize("sim", SIMS)
def test_s5_shaping_telescopes_to_K_P_times_the_start_distance(sim):
    env = wrap(sim, "S5")
    rows = run(env, to_goal5())
    d0 = float(np.linalg.norm(GOAL5 - np.array([0.0, 0.0, 0.5])))
    assert sum(x[3]["harm_shaping"] for x in rows) == pytest.approx(P["K_P"] * d0, rel=1e-9)


# ------------------------------------------------------------------------------------------------ S7
@pytest.mark.parametrize("sim", SIMS)
def test_s7_clean_course_pays_5G_plus_C_plus_c_rem(sim):
    env = wrap(sim, "S7")
    rows = run(env, [dict(pos=list(c)) for c in CPS7])
    r, term, trunc, info = rows[-1]
    assert term and not trunc and len(rows) == 5
    assert sum(x[3]["harm_gate_event"] for x in rows) == 5 * P["G"]
    assert info["harm_completion"] == P["C"] + P["c_rem"] * (env._c_T - 5)


@pytest.mark.parametrize("sim", SIMS)
def test_s7_contact_after_two_checkpoints_keeps_G_loses_C(sim):
    env = wrap(sim, "S7")
    rows = run(env, [dict(pos=list(CPS7[0])), dict(pos=list(CPS7[1])), dict(pos=[0.0, 5.0, 0.5], collide=True),
                     dict(pos=list(CPS7[2]))])
    assert len(rows) == 3
    assert sum(x[3]["harm_gate_event"] for x in rows) == 2 * P["G"]
    assert rows[-1][3]["harm_failure"] == -P["F"] and rows[-1][1] is True


# ------------------------------------------------------------------------------------------------ S8
@pytest.mark.parametrize("sim", SIMS)
def test_s8_hold_of_30_consecutive_steps_completes_on_step_30_and_the_plant_agrees(sim):
    env = wrap(sim, "S8")
    rows = run(env, [dict(pos=[2.8, 0.0, 0.5])] * 40)
    assert len(rows) == 30
    r, term, trunc, info = rows[-1]
    assert term and not trunc and info["harm_hold"] == 30
    assert info["harm_env_terminated"] is True                  # the (fixed) native counter ended it on the same step
    assert info["harm_completion"] == P["C"] + P["c_rem"] * (env._c_T - 30) and info["harm_failure"] == 0.0


@pytest.mark.parametrize("sim", SIMS)
def test_s8_a_break_at_29_resets_the_hold(sim):
    env = wrap(sim, "S8", T=120)
    acts = [dict(pos=[2.8, 0.0, 0.5])] * 29 + [dict(pos=[4.0, 0.0, 0.5])] + [dict(pos=[2.8, 0.0, 0.5])] * 2
    rows = run(env, acts)
    assert len(rows) == 32 and not rows[-1][1] and rows[-1][3]["harm_hold"] == 2


@pytest.mark.parametrize("sim", SIMS)
def test_s8_the_deployed_decaying_counter_trips_the_loud_assertion(sim):
    """29 close, 1 out, 2 close: the decaying native counter reaches 30 (28 + 2) while the consecutive hold is 2."""
    env = wrap(sim, "S8", T=120, native="decay")
    acts = [dict(pos=[2.8, 0.0, 0.5])] * 29 + [dict(pos=[4.0, 0.0, 0.5])] + [dict(pos=[2.8, 0.0, 0.5])] * 2
    with pytest.raises(RuntimeError, match="native counter and the 1.0 s consecutive hold disagree"):
        run(env, acts)


@pytest.mark.parametrize("sim", SIMS)
def test_s8_a_trailing_shadow_earns_zero_shaping_per_step(sim):
    env = wrap(sim, "S8", T=120, native=None)
    p = np.array([0.0, 0.0, 0.5]); tgt = np.array([3.0, 0.0, 0.5])
    rows = []
    for i in range(20):
        tgt = tgt + np.array([0.05, 0.0, 0.0])
        p = tgt - np.array([0.65, 0.0, 0.0])                   # keeps 0.65 m behind the live target
        _, r, term, trunc, info = env.step(dict(pos=list(p), tgt=list(tgt)))
        rows.append(info)
    assert all(abs(x["harm_shaping"]) < 1e-9 for x in rows[1:])


@pytest.mark.parametrize("sim", SIMS)
def test_s8_hover_while_the_target_walks_from_3m_to_1m_pays_exactly_2_K_P(sim):
    env = wrap(sim, "S8", T=120, native=None)
    env.env.p = np.array([0.0, 0.0, 0.5])
    tot = 0.0
    n = 40
    for i in range(n):
        tgt = [3.0 - 2.0 * (i + 1) / n, 0.0, 0.5]
        _, r, term, trunc, info = env.step(dict(pos=[0.0, 0.0, 0.5], tgt=tgt))
        tot += info["harm_shaping"]
    # R goes 3.0 -> 1.0 with the drone still: sum K_P (R_prev - R_post) = K_P * 2.0
    assert tot == pytest.approx(2.0 * P["K_P"], rel=1e-9)


# ------------------------------------------------------------------------------------------------ exactness and refusals
@pytest.mark.parametrize("sim", SIMS)
def test_terms_sum_to_the_reward_exactly(sim):
    env = wrap(sim, "S7")
    for a in [dict(pos=list(CPS7[0])), dict(pos=[0.0, 5.0, 0.5], collide=True)]:
        _, r, term, trunc, info = env.step(a)
        assert r == AT.course_sum(info["harm_course_terms"])
        if term:
            break


def test_task_terms_reduce_to_course_terms_without_contact():
    rng = np.random.default_rng(0)
    pc = dict(AT.COURSE_DEFAULTS)
    for _ in range(300):
        n = int(rng.integers(1, 6)); k0 = int(rng.integers(0, n)); k1 = int(rng.integers(k0, n + 1))
        t = int(rng.integers(1, 400)); T = int(rng.integers(max(t, 1), 500))
        args = (float(rng.uniform(0, 12)), float(rng.uniform(0, 12)), k0, k1, n, t, T, float(rng.uniform(0, 0.5)),
                float(rng.uniform(0, 4)), float(rng.choice([0.2, 0.8, 3.0])), )
        ended = bool(rng.integers(0, 2))
        assert AT.task_terms(*args, False, ended, pc) == AT.course_terms(*args, False, ended, pc)


def test_task_flags_reduce_to_course_flags_without_contact():
    for ended in (False, True):
        for completed in (False, True):
            for timeout in (False, True):
                assert AT.task_flags(ended, completed, False, timeout) == AT.course_flags(ended, completed, timeout)
    assert AT.task_flags(False, False, True, True) == (True, False)


def test_task_refuses_S4_S6_and_course_refuses_S5_S8():
    for sc in ("S4", "S6"):
        with pytest.raises(ValueError, match="task"):
            AT.HarmonizedReward(FakeTask("cf", "S5"), "cf", sc, reward_mode="task")
    for sc in ("S5", "S8"):
        with pytest.raises(ValueError, match="course"):
            AT.HarmonizedReward(FakeTask("cf", sc), "cf", sc, reward_mode="course")


def test_task_defaults_are_the_shared_constants():
    assert AT.TASK_DEFAULTS == {"K_P": 80.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 800.0}
    assert AT.task_params_resolved(None) == AT.TASK_DEFAULTS
    with pytest.raises(ValueError):
        AT.task_params_resolved({"bogus": 1})


def test_a_missing_contact_attribute_raises_instead_of_reading_no_contact():
    env = FakeTask("fm", "S5")
    delattr(env, "_collided") if hasattr(env, "_collided") else None
    with pytest.raises(RuntimeError, match="contact latch"):
        AT.task_collided(env, "fm", "S5")


def test_the_course_functions_are_unchanged():
    import hashlib, inspect
    src = "".join(inspect.getsource(getattr(AT, n)) for n in
                  ("course_targets", "course_collided", "course_horizon", "course_tail", "course_R", "course_terms",
                   "course_flags", "course_sum", "course_params_resolved", "course_params_of_run"))
    # pinned to the text on main at cef70cf2 (the course arm every S4 / S6 / S7 run trained and was replayed on)
    assert hashlib.sha256(src.encode()).hexdigest() == COURSE_FUNCS_SHA


COURSE_FUNCS_SHA = "97b092b074bdc01a0ca0f692dd093e5bfb94be6d30b24a956a95f309ccbf76b8"
