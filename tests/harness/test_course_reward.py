"""The `course` reward arm (spec §4.5), on synthetic info streams.

A scriptable fake env carries each stack's OWN attribute names (the ones course_targets /
completed_sequence read), and the real HarmonizedReward wraps it. Each action teleports the drone,
optionally with a contact or a kill, so every term can be driven exactly. No simulator is needed.
"""
import os
import subprocess
import sys
import types

import numpy as np
import pytest
import gymnasium as gym

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ablation_train as AT      # noqa: E402
import ablation_eval as EV       # noqa: E402

GATES4 = [np.array([1.2, 1.0, 0.5]), np.array([-1.5, 3.2, 0.5]), np.array([1.8, 5.8, 0.5]),
          np.array([-2.0, 8.5, 0.5])]
CPS7 = [np.array([2.0, 2.5, 1.5]), np.array([-1.5, 4.5, 2.0]), np.array([2.5, 6.5, 1.0]),
        np.array([-1.0, 8.5, 2.5]), np.array([1.5, 10.5, 1.5])]
P = dict(AT.COURSE_DEFAULTS)


class FakeCourse(gym.Env):
    """sim in gpb/cf/fm, scenario in S4/S6/S7. action = dict(pos=[x,y,z], collide=bool, kill=bool)."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float64)
    action_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float64)

    def __init__(self, sim, sc, end_on_complete=True, end_on_collision=True, T=60):
        self.sim, self.sc, self.end_on_complete, self.end_on_collision = sim, sc, end_on_complete, end_on_collision
        seq = CPS7 if sc == "S7" else GATES4
        # the stack's own names
        if sim == "gpb":
            self.EPISODE_LEN_SEC, self.PYB_FREQ, self.PYB_STEPS_PER_CTRL = T / 30.0, 240, 8
            if sc == "S7":
                self.checkpoints = [g.copy() for g in seq]
            else:
                self.gate_positions = [g.copy() for g in seq]
            self.obstacle_positions, self.OBSTACLE_RADIUS = [np.array([5.0, 5.0, 0.0])], 0.3
        elif sim == "fm":
            self.EPISODE_LEN_SEC, self.SIM_DT = T / 30.0, 1.0 / 30.0
            if sc == "S7":
                self.CHECKPOINTS = [g.astype(np.float32) for g in seq]
            else:
                self.GATE_POSITIONS = [g.astype(np.float32) for g in seq]
            self._obs_positions, self._obs_radii = np.array([[5.0, 5.0, 2.0]]), np.array([0.3])
        else:
            self._max_episode_steps = T
            if sc == "S7":
                self.CHECKPOINT_POSITIONS = [g.copy() for g in seq]
            else:
                self.gate_positions = [g.copy() for g in seq]
            self._obs_positions, self._obs_radii = np.array([[5.0, 5.0, 0.75]]), np.array([0.3])
        if sc == "S7":
            self._obs_xy = np.array([[5.0, 5.0]]); self._obs_radii = np.array([0.3])
            self._obs_types = np.array([0]); self._obs_positions = np.array([[5.0, 5.0, 2.0]])
        self.seq = seq
        self.T_env = AT.course_horizon(self, sim)

    # --- counter / latch under each stack's name ---
    def _get_k(self):
        return {("gpb", "S7"): "current_cp_index", ("fm", "S7"): "_current_checkpoint", ("cf", "S7"): "current_cp",
                ("gpb", "S4"): "current_target_gate", ("gpb", "S6"): "current_target_gate",
                ("fm", "S4"): "_current_gate", ("fm", "S6"): "_current_gate",
                ("cf", "S4"): "current_target_gate", ("cf", "S6"): "current_gate"}[(self.sim, self.sc)]

    def _latch(self):
        return {"gpb": "collided", "cf": "_collision_occurred", "fm": "_collided"}[self.sim]

    def _state(self):
        s = np.zeros(20); s[0:3] = self.p; s[10:13] = self.v
        return s

    def _getDroneStateVector(self, i): return self._state()
    def _get_pos(self): return self.p.copy()
    def _get_vel(self): return self.v.copy()
    def _get_rpy(self): return np.zeros(3)

    def _obs(self):
        o = np.zeros(12); o[0:3] = self.p; o[6:9] = self.v
        return o

    def reset(self, seed=None, options=None):
        self.p = np.array([0.0, 0.0, 0.5]); self.v = np.zeros(3); self.t = 0
        setattr(self, self._get_k(), 0); setattr(self, self._latch(), False)
        return self._obs(), {}

    def step(self, a):
        prev = self.p.copy()
        self.p = np.asarray(a["pos"], dtype=np.float64); self.v = self.p - prev; self.t += 1
        k = getattr(self, self._get_k()); n = len(self.seq)
        if k < n:
            g = self.seq[k]
            if self.sc == "S7":
                hit = np.linalg.norm(self.p - g) < 0.6
            else:
                hit = prev[1] < g[1] <= self.p[1] and abs(self.p[0] - g[0]) < 0.6 and abs(self.p[2] - g[2]) < 0.6
            if hit:
                setattr(self, self._get_k(), k + 1)
        if a.get("collide"):
            setattr(self, self._latch(), True)
        done = getattr(self, self._get_k()) >= n
        term = bool((done and self.end_on_complete) or a.get("kill")
                    or (a.get("collide") and self.sc == "S6" and self.end_on_collision))
        trunc = self.t >= self.T_env
        return self._obs(), 0.0, term, trunc, {}


def wrap(sim="cf", sc="S4", **kw):
    env = AT.HarmonizedReward(FakeCourse(sim, sc, **kw), sim, sc, reward_mode="course")
    env.reset()
    return env


def through(g):
    """Two steps that cross gate g's plane through its centre, in +y."""
    return [dict(pos=[g[0], g[1] - 0.3, g[2]]), dict(pos=[g[0], g[1] + 0.3, g[2]])]


def course_actions(sc):
    if sc == "S7":
        return [dict(pos=list(c)) for c in CPS7]
    out = []
    for g in GATES4:
        out += through(g)
    return out


def run(env, actions):
    rows = []
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        rows.append((r, term, trunc, info))
        if term or trunc:
            break
    return rows


# ------------------------------------------------------------------------------------------------ basics

@pytest.mark.parametrize("sim", ["gpb", "cf", "fm"])
@pytest.mark.parametrize("sc", ["S4", "S6", "S7"])
def test_every_step_decomposes_exactly(sim, sc):
    rows = run(wrap(sim, sc), course_actions(sc))
    for r, _, _, info in rows:
        t = info["harm_course_terms"]
        assert list(t) == list(AT.COURSE_TERMS)
        assert AT.course_sum(t) == r                  # same order, same arithmetic: exact
        for name in ("shaping", "gate_event", "completion", "failure"):
            assert info["harm_" + name] == t[name]
    assert rows[-1][3]["harm_k"] == (5 if sc == "S7" else 4)


def test_hovering_pays_zero_shaping():
    env = wrap("cf", "S4")
    rows = run(env, [dict(pos=[0.3, -0.2, 0.7])] + [dict(pos=[0.3, -0.2, 0.7])] * 40)
    assert all(info["harm_shaping"] == 0.0 for _, _, _, info in rows[1:])
    assert rows[0][3]["harm_shaping"] != 0.0         # the move itself is paid (the control)


def test_shaping_telescopes_to_the_course_length_flown():
    env = wrap("gpb", "S4")
    R0 = env._c_R
    rows = run(env, course_actions("S4"))
    total = sum(info["harm_shaping"] for _, _, _, info in rows)
    assert total == pytest.approx(P["K_P"] * (R0 - 0.0), rel=1e-12)


def test_a_pass_never_lowers_the_potential():
    """Triangle inequality: R(p, k+1) <= R(p, k) for the same position."""
    gates = np.asarray(GATES4); tail = AT.course_tail(gates)
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = rng.uniform(-3, 9, 3); k = int(rng.integers(0, 4))
        assert AT.course_R(p, k + 1, gates, tail) <= AT.course_R(p, k, gates, tail) + 1e-12


# ------------------------------------------------------------------------------------------- gate events

@pytest.mark.parametrize("sc", ["S4", "S6", "S7"])
def test_one_G_per_counter_increment(sc):
    rows = run(wrap("fm", sc), course_actions(sc))
    ks = [0] + [info["harm_k"] for _, _, _, info in rows]
    for (r, _, _, info), k0, k1 in zip(rows, ks[:-1], ks[1:]):
        assert info["harm_gate_event"] == P["G"] * (k1 - k0)
    assert sum(info["harm_gate_event"] for *_, info in rows) == P["G"] * ks[-1]


def test_out_of_order_pays_nothing():
    env = wrap("cf", "S4")
    rows = run(env, through(GATES4[1]))              # gate 2 first: the counter does not move
    assert all(info["harm_gate_event"] == 0.0 and info["harm_k"] == 0 for *_, info in rows)
    rows = run(env, [dict(pos=[0.0, 0.0, 0.5])] + through(GATES4[0]))
    assert [info["harm_gate_event"] for *_, info in rows] == [0.0, 0.0, P["G"]]


def test_oscillating_over_a_passed_gate_pays_one_G():
    env = wrap("gpb", "S4")
    g = GATES4[0]
    acts = through(g) + [dict(pos=[g[0], g[1] + s * 0.3, g[2]]) for s in (-1, 1) * 10]
    rows = run(env, acts)
    assert sum(info["harm_gate_event"] for *_, info in rows) == P["G"]


# ------------------------------------------------------------------------------ completion and absorbing

def test_completion_pays_C_plus_the_forfeited_alive_income():
    env = wrap("cf", "S4")
    rows = run(env, course_actions("S4"))
    r, term, _, info = rows[-1]
    t = info["harm_t"]
    assert term and info["harm_completion"] == P["C"] + P["c_rem"] * (info["harm_T"] - t)
    assert info["harm_failure"] == 0.0


def test_s6_collision_withholds_C_and_only_C():
    """Spec §3 as amended (7ab41a7, Q3): +C is withheld; the c_rem*(T-t) repayment and every G stay."""
    env = wrap("cf", "S6", end_on_collision=False)   # IL S6 semantics: contacts do not end the episode
    acts = [dict(pos=[0.1, 0.0, 0.5], collide=True)] + course_actions("S6")
    rows = run(env, acts)
    info = rows[-1][3]
    assert info["harm_collided"] and info["harm_k"] == 4
    assert info["harm_completion"] == P["c_rem"] * (info["harm_T"] - info["harm_t"])
    assert sum(i["harm_gate_event"] for *_, i in rows) == 4 * P["G"]
    clean = run(wrap("cf", "S6", end_on_collision=False), course_actions("S6"))[-1][3]
    # the collided run is one step longer (the contact step), so its repayment is c_rem smaller
    assert clean["harm_completion"] - info["harm_completion"] == pytest.approx(
        P["C"] + P["c_rem"] * (info["harm_t"] - clean["harm_t"]))


def test_s4_and_s7_ignore_the_collision_latch():
    rows = run(wrap("gpb", "S4"), [dict(pos=[0.1, 0.0, 0.5], collide=True)] + course_actions("S4"))
    assert rows[-1][3]["harm_completion"] > P["C"] - 1e-9


def test_completion_ends_the_episode_even_where_the_env_flies_on():
    """IsaacLab S6/S7 fly on after completing; in course mode the episode ends there on every stack
    (spec §3 "After completion", amended 5ac9931). The fake stands in for such an env."""
    env = wrap("fm", "S7", end_on_complete=False)
    rows = run(env, course_actions("S7") + [dict(pos=[3.0, 12.0, 1.5])] * 5)
    r, term, trunc, info = rows[-1]
    assert info["harm_k"] == 5 and term and not trunc
    assert not info["harm_env_terminated"]          # the env itself did not end it
    assert info["harm_completion"] > 0 and len(rows) == 5


# ---------------------------------------------------------------------- failure vs timeout vs success

def test_a_crash_before_the_horizon_is_a_failure():
    rows = run(wrap("cf", "S4"), [dict(pos=[0.0, 0.2, 0.5]), dict(pos=[0.0, 0.3, 0.5], kill=True)])
    assert rows[-1][1] and not rows[-1][2] and rows[-1][3]["harm_failure"] == -P["F"]
    assert rows[0][3]["harm_failure"] == 0.0


def test_a_truncating_kill_before_the_horizon_is_a_failure():
    """gpb and cf TRUNCATE on out-of-bounds and tilt: failure keys on 'ended before T', not on term vs trunc."""
    env = wrap("gpb", "S4")
    env.env.T_env = 5                                # the env truncates early (a stand-in for an oob kill)
    env._c_T = 50                                    # ...before the true horizon
    rows = run(env, [dict(pos=[0.0, 0.1 * i, 0.5]) for i in range(1, 10)])
    r, term, trunc, info = rows[-1]
    assert info["harm_env_truncated"] and not info["harm_env_terminated"] and info["harm_t"] < info["harm_T"]
    assert info["harm_failure"] == -P["F"]
    assert term and not trunc                        # emitted as a TERMINATION (spec §1, 5ac9931)


@pytest.mark.parametrize("sim", ["gpb", "cf", "fm"])
def test_a_timeout_is_not_a_failure(sim):
    env = wrap(sim, "S4")
    rows = run(env, [dict(pos=[0.0, 0.0, 0.5])] * 2000)
    r, term, trunc, info = rows[-1]
    assert trunc and not term and info["harm_t"] == info["harm_T"] and info["harm_failure"] == 0.0


def test_success_is_not_a_failure():
    rows = run(wrap("cf", "S7"), course_actions("S7"))
    assert rows[-1][1] and not rows[-1][2] and rows[-1][3]["harm_failure"] == 0.0


def test_a_crash_at_the_horizon_is_a_timeout():
    env = wrap("cf", "S4")
    rows = run(env, [dict(pos=[0.0, 0.0, 0.5])] * (env._c_T - 1) + [dict(pos=[0.0, 0.0, 0.5], kill=True)])
    r, term, trunc, info = rows[-1]
    assert info["harm_env_terminated"] and info["harm_t"] == info["harm_T"]
    assert trunc and not term and info["harm_failure"] == 0.0


def test_the_horizon_guard_fires_if_the_env_outlives_T():
    env = wrap("cf", "S4")
    env._c_T = 10                                    # a wrong T: the env's own clock runs to 60
    with pytest.raises(RuntimeError, match="did not end"):
        run(env, [dict(pos=[0.0, 0.0, 0.5])] * 20)


@pytest.mark.parametrize("ended,completed,timeout,want", [
    (False, False, False, (False, False)), (True, False, False, (True, False)),
    (True, False, True, (False, True)), (True, True, False, (True, False)), (False, True, False, (True, False)),
    (True, True, True, (True, False))])
def test_course_flags(ended, completed, timeout, want):
    assert AT.course_flags(ended, completed, timeout) == want


# ----------------------------------------------------------------------------------- per-stack plumbing

@pytest.mark.parametrize("L,T", [(20, 602), (30, 902), (35, 1052)])
def test_gpb_horizon_is_its_own_truncation_step(L, T):
    """The measured gpb episode lengths are 602 / 902 / 1052 (align_v6 payloads), not L*30."""
    e = types.SimpleNamespace(EPISODE_LEN_SEC=L, PYB_FREQ=240, PYB_STEPS_PER_CTRL=8)
    assert AT.course_horizon(e, "gpb") == T
    step_counter = 8 * (T - 1)                        # what _computeTruncated sees on step T
    assert step_counter / 240 > L and 8 * (T - 2) / 240 <= L


@pytest.mark.parametrize("L", [20.0, 30.0, 35.0])
def test_fm_horizon_is_its_own_truncation_step(L):
    e = types.SimpleNamespace(EPISODE_LEN_SEC=L, SIM_DT=1.0 / 30.0)
    T = AT.course_horizon(e, "fm")
    assert T * e.SIM_DT >= L and (T - 1) * e.SIM_DT < L


@pytest.mark.parametrize("sim", ["gpb", "cf", "fm"])
@pytest.mark.parametrize("sc", ["S4", "S6", "S7"])
def test_the_counter_is_the_one_the_evaluator_scores(sim, sc):
    env = FakeCourse(sim, sc); env.reset()
    setattr(env, env._get_k(), 3)
    assert AT.course_targets(env, sim, sc)[1] == EV.completed_sequence(env, sim, sc)[0] == 3
    assert len(AT.course_targets(env, sim, sc)[0]) == EV.completed_sequence(env, sim, sc)[1]


def test_a_missing_attribute_raises_not_falls_back():
    env = FakeCourse("cf", "S6"); env.reset()
    del env.current_gate
    with pytest.raises(AttributeError):
        AT.course_targets(env, "cf", "S6")


def test_course_is_refused_outside_S4_S6_S7_and_params_outside_course():
    for sc in ("S1", "S2", "S3", "S5", "S8"):
        with pytest.raises(ValueError):
            AT.HarmonizedReward(FakeCourse("cf", "S4"), "cf", sc, reward_mode="course")
    with pytest.raises(ValueError):
        AT.HarmonizedReward(FakeCourse("cf", "S4"), "cf", "S4", reward_mode="dnorm", course_params={"G": 1.0})
    with pytest.raises(ValueError):
        AT.course_params_resolved({"G": 1.0, "bogus": 2.0})


def test_cli_resolves_course_flags():
    ap = AT.build_parser()
    a = ap.parse_args(["--sim", "cf", "--scenario", "S6", "--algo", "ppo", "--out", "x",
                       "--reward_mode", "course", "--course_G", "150"])
    p = AT.course_params_from_args(a)
    assert p["G"] == 150.0 and p["C"] == P["C"] and p["F"] == P["F"]
    a = ap.parse_args(["--sim", "cf", "--scenario", "S5", "--algo", "ppo", "--out", "x", "--reward_mode", "course"])
    assert isinstance(AT.course_params_from_args(a), str)
    a = ap.parse_args(["--sim", "cf", "--scenario", "S4", "--algo", "ppo", "--out", "x", "--course_G", "1"])
    assert isinstance(AT.course_params_from_args(a), str)
    a = ap.parse_args(["--sim", "cf", "--scenario", "S4", "--algo", "ppo", "--out", "x"])
    assert AT.course_params_from_args(a) is None


# ---------------------------------------------------------- the dnorm / absclip paths are untouched

def _pre_arm_module():
    """ablation_train.py as it stood before the course arm (9248a65), from git."""
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True)
    if root.returncode != 0:
        pytest.skip("not in a git checkout")
    src = subprocess.run(["git", "show", "9248a65:training/common/ablation_train.py"], cwd=root.stdout.strip(),
                         capture_output=True, text=True)
    if src.returncode != 0:
        pytest.skip("commit 9248a65 not available")
    m = types.ModuleType("ablation_train_pre_arm")
    exec(compile(src.stdout, "ablation_train_pre_arm", "exec"), m.__dict__)
    return m


@pytest.mark.parametrize("rm", ["dnorm", "absclip"])
@pytest.mark.parametrize("sim,sc", [("cf", "S4"), ("gpb", "S6"), ("fm", "S7")])
def test_harmonized_modes_are_behaviour_identical_to_the_pre_arm_harness(rm, sim, sc):
    old = _pre_arm_module()
    rng = np.random.default_rng(3)
    acts = [dict(pos=list(rng.uniform([-2, -1, 0.2], [2, 9, 2.5]))) for _ in range(120)]
    outs = []
    for mod in (old, AT):
        env = mod.HarmonizedReward(FakeCourse(sim, sc, T=200), sim, sc, reward_mode=rm)
        env.reset()
        rec = []
        for a in acts:
            _, r, term, trunc, info = env.step(a)
            rec.append((r, term, trunc, sorted(info.items())))
            if term or trunc:
                env.reset()
        outs.append(rec)
    assert outs[0] == outs[1]


def test_a_step_that_starts_complete_pays_zero():
    """IsaacLab's course completion termination lands one step after the completing step (its _get_dones
    runs before the native counter advances); that step must not pay the lump again."""
    t = AT.course_terms(0.0, 0.0, 4, 4, 4, 300, 600, 0.3, 1.2, 0.2, False, True, P)
    assert all(v == 0.0 for v in t.values())
    live = AT.course_terms(0.5, 0.0, 3, 4, 4, 300, 600, 0.3, 1.2, 0.2, False, False, P)
    assert live["completion"] == P["C"] + P["c_rem"] * 300


# --------------------------------------------------- F is a magnitude like the others (spec §8, b0b84af)

def test_cli_resolves_course_F():
    ap = AT.build_parser()
    a = ap.parse_args(["--sim", "gpb", "--scenario", "S4", "--algo", "ppo", "--out", "x",
                       "--reward_mode", "course", "--course_K_P", "80", "--course_F", "400"])
    p = AT.course_params_from_args(a)
    assert p == dict(P, K_P=80.0, F=400.0)
    a = ap.parse_args(["--sim", "gpb", "--scenario", "S4", "--algo", "ppo", "--out", "x", "--course_F", "400"])
    assert isinstance(AT.course_params_from_args(a), str)
    assert P["F"] == 30.0                              # the default is unchanged: existing metas mean what they meant


def _stream(sim, sc, params, actions):
    env = AT.HarmonizedReward(FakeCourse(sim, sc), sim, sc, reward_mode="course", course_params=params)
    env.reset()
    return run(env, actions)


@pytest.mark.parametrize("sim", ["gpb", "cf", "fm"])
def test_F_moves_only_the_failure_term(sim):
    """A crash after gate 1, a completion and a timeout, at F 30 and F 400: every step and every term is the
    same except failure, which is -F on the crash step and 0 everywhere else."""
    crash = through(GATES4[0]) + [dict(pos=[1.2, 1.5, 0.5], kill=True)]
    cases = [crash, course_actions("S4"), [dict(pos=[0.0, 0.0, 0.5])] * 2000]
    for acts in cases:
        a, b = (_stream(sim, "S4", dict(K_P=80.0, F=F), acts) for F in (30.0, 400.0))
        assert len(a) == len(b)
        for (ra, ta, ua, ia), (rb, tb, ub, ib) in zip(a, b):
            assert (ta, ua) == (tb, ub)
            ca, cb = ia["harm_course_terms"], ib["harm_course_terms"]
            assert {k: v for k, v in ca.items() if k != "failure"} == {k: v for k, v in cb.items() if k != "failure"}
            assert ca["failure"] * (400.0 / 30.0) == cb["failure"]
            assert rb - ra == pytest.approx(cb["failure"] - ca["failure"], abs=1e-9)
    ended = _stream(sim, "S4", dict(K_P=80.0, F=400.0), crash)[-1][3]["harm_course_terms"]
    assert ended["failure"] == -400.0


def _pre_F_flag_module():
    """ablation_train.py at b0b84af: the course arm as the trial trained it, before --course_F."""
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True)
    if root.returncode != 0:
        pytest.skip("not in a git checkout")
    src = subprocess.run(["git", "show", "b0b84af:training/common/ablation_train.py"], cwd=root.stdout.strip(),
                         capture_output=True, text=True)
    if src.returncode != 0:
        pytest.skip("commit b0b84af not available")
    m = types.ModuleType("ablation_train_pre_F")
    exec(compile(src.stdout, "ablation_train_pre_F", "exec"), m.__dict__)
    return m


@pytest.mark.parametrize("sim", ["gpb", "cf", "fm"])
@pytest.mark.parametrize("sc", ["S4", "S6", "S7"])
@pytest.mark.parametrize("params", [None, {"K_P": 80.0}, {"K_P": 80.0, "F": 30.0}])
def test_course_at_F30_is_identical_to_the_pre_F_flag_harness(sim, sc, params):
    old = _pre_F_flag_module()
    rng = np.random.default_rng(5)
    acts = (course_actions(sc) + [dict(pos=list(rng.uniform([-2, -1, 0.2], [2, 9, 2.5])),
                                       collide=bool(rng.random() < 0.05), kill=bool(rng.random() < 0.02))
                                  for _ in range(150)])
    outs = []
    for mod in (old, AT):
        env = mod.HarmonizedReward(FakeCourse(sim, sc, T=200), sim, sc, reward_mode="course", course_params=params)
        env.reset()
        rec = []
        for a in acts:
            _, r, term, trunc, info = env.step(a)
            rec.append((r, term, trunc, sorted((k, v if not isinstance(v, dict) else sorted(v.items()))
                                               for k, v in info.items())))
            if term or trunc:
                env.reset()
        outs.append(rec)
    assert outs[0] == outs[1]


def test_course_params_of_run_reads_only_F_as_a_default():
    full = dict(K_P=80.0, G=200.0, C=500.0, c_rem=1.0, F=30.0)
    assert AT.course_params_of_run(full) == (full, None)
    p, note = AT.course_params_of_run({k: v for k, v in full.items() if k != "F"})
    assert p == full and "F read as 30.0" in note
    with pytest.raises(ValueError, match="only F may be absent"):
        AT.course_params_of_run({k: v for k, v in full.items() if k != "K_P"})


def _eval_payload(tmp_path, monkeypatch, meta_params, extra=()):
    """ablation_eval.main on a course run whose meta.json has these course_params, as far as the payload:
    build_env and the checkpoint load are stubbed, so the payload is written from the load failure."""
    import json
    run_dir = tmp_path / "gpb_S4_ppo_s1"
    (run_dir / "best_eval_model").mkdir(parents=True)
    (run_dir / "best_eval_model" / "best_model.zip").write_bytes(b"stub")
    (run_dir / "meta.json").write_text(json.dumps(dict(reward_mode="course", course_params=meta_params)))
    torch_stub = types.ModuleType("torch")
    torch_stub.set_num_threads = lambda n: None
    sb3_stub = types.ModuleType("stable_baselines3")

    class _Algo:
        @staticmethod
        def load(*a, **k):
            raise RuntimeError("stub: no checkpoint load in this test")
    sb3_stub.PPO = sb3_stub.TD3 = _Algo
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "stable_baselines3", sb3_stub)
    monkeypatch.setattr(EV, "build_env", lambda *a, **k: object())
    out = tmp_path / "eval.json"
    monkeypatch.setattr(sys, "argv", ["ablation_eval.py", "--sim", "gpb", "--scenario", "S4", "--algo", "ppo",
                                      "--ckpt", str(run_dir / "best_eval_model" / "best_model.zip"),
                                      "--reward_mode", "course", "--out", str(out), *extra])
    EV.main()
    return json.load(open(out))


def test_eval_reads_a_meta_without_F_as_30_and_says_so(tmp_path, monkeypatch):
    rec = _eval_payload(tmp_path, monkeypatch, dict(K_P=80.0, G=200.0, C=500.0, c_rem=1.0))
    assert rec["course_params"] == dict(K_P=80.0, G=200.0, C=500.0, c_rem=1.0, F=30.0)
    assert "F read as 30.0" in rec["course_F_note"] and "stub" in rec["error"]


def test_eval_keeps_a_complete_meta_as_written(tmp_path, monkeypatch):
    full = dict(K_P=80.0, G=200.0, C=500.0, c_rem=1.0, F=30.0)
    rec = _eval_payload(tmp_path, monkeypatch, full)
    assert rec["course_params"] == full and "course_F_note" not in rec


def test_eval_refuses_a_meta_missing_another_magnitude_or_a_disagreeing_F(tmp_path, monkeypatch):
    rec = _eval_payload(tmp_path, monkeypatch, dict(G=200.0, C=500.0, c_rem=1.0, F=30.0))
    assert "only F may be absent" in rec["error"] and "course_params" not in rec
    rec = _eval_payload(tmp_path / "b", monkeypatch, dict(K_P=80.0, G=200.0, C=500.0, c_rem=1.0),
                        extra=("--course_F", "400"))
    assert "disagree" in rec["error"]
