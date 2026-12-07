"""The task-mode S8 catch-counter fix.

The deployed gpb PPO / gpb TD3 / cf / pas plants update their catch counter INLINE in their own reward method and DECAY it by 1 on
every step outside 0.5 m. The decayed counter can reach 30 and end the episode before the drone has held 1.0 s consecutively. In task
mode the hub wraps that method on the instance and sets the counter to 0 on any step on which it did not increase (reset-on-exit),
copying no plant code. These tests drive fake plants whose reward method carries the deployed counter logic line for line, each under
its stack's own names, and they check:
  (a) 29 close, 1 out, 2 close: no catch, counter 2; 30 consecutive close: catch and termination on step 30, wrapper hold complete on
      the same step;
  (b) native catch step == wrapper 30-step hold on EVERY step, random close/out patterns, all four stacks (fm already resets natively);
  (c) the default path is untouched (no instance-level shadow of the method, the decay is still the decay);
  (d) a task-mode S8 env without the fix is refused; cf --cf_vec (the vectorised reward) is refused.
The same checks run against the real deployed plants on host_A in step 2 (probe script), where the simulators exist.
"""
import os
import sys

import numpy as np
import pytest
import gymnasium as gym

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ablation_train as AT      # noqa: E402

SIMS = ("gpb", "cf", "pas", "fm")


class FakeS8Plant(gym.Env):
    """A plant with the deployed S8 counter in the deployed place.
    gpb : DynamicPursuit{PPO,TD3}_env.py _computeReward l.550-557 / 483-489  (`<= 0.5`, consecutive_close_steps, catch_success)
    cf, pas : dynamic_pursuit.py _compute_reward l.366-372 / 371-377        (`< 0.5`, catch_steps, _caught)
    fm  : scenarios/dynamic_pursuit.py l.367-375 (resets to 0 on exit; `_consecutive_catch`, `_catch_done`) -- nothing to fix."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float64)
    action_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float64)
    CATCH_STEPS = 30

    def __init__(self, sim, T=400, ctrl_dt=1.0 / 30.0, catch_steps=30):
        self.sim = sim
        if sim == "gpb":
            self.CTRL_TIMESTEP, self.CONSECUTIVE_CATCH_STEPS = ctrl_dt, catch_steps
            self.EPISODE_LEN_SEC, self.PYB_FREQ, self.PYB_STEPS_PER_CTRL = T / 30.0, 240, 8
            self.consecutive_close_steps = 0; self.catch_success = False; self.obstacle_collision = False
            self.target_position = np.array([3.0, 0.0, 0.5])
        elif sim == "fm":
            self.EPISODE_LEN_SEC, self.SIM_DT, self._catch_steps = T / 30.0, ctrl_dt, catch_steps
            self._consecutive_catch = 0; self._catch_done = False
            self._target_pos = np.array([3.0, 0.0, 0.5])
        else:
            self._max_episode_steps = T
            self.CTRL_FREQ, self.CATCH_STEPS_REQUIRED = int(round(1.0 / ctrl_dt)), catch_steps
            self.catch_steps = 0; self._caught = False; self._collision_occurred = False
            self._target_pos = np.array([3.0, 0.0, 0.5])
        self.T_env = AT.course_horizon(self, sim)

    def _tgt(self):
        return self.target_position if self.sim == "gpb" else self._target_pos

    def _getDroneStateVector(self, i):
        s = np.zeros(20); s[0:3] = self.p
        return s

    def _get_pos(self): return self.p.copy()
    def _get_vel(self): return np.zeros(3)
    def _get_rpy(self): return np.zeros(3)

    def _obs(self):
        o = np.zeros(12); o[0:3] = self.p
        return o

    # ---- the deployed counter, each under its own method name -------------------------------------------------------------
    def _computeReward(self):                       # gpb
        dist = float(np.linalg.norm(self.p - self.target_position))
        if dist <= 0.5:
            self.consecutive_close_steps += 1
            if self.consecutive_close_steps >= self.CATCH_STEPS:
                self.catch_success = True
        else:
            self.consecutive_close_steps = max(0, self.consecutive_close_steps - 1)
        return 0.0

    def _compute_reward(self):                      # cf, pas
        dist = float(np.linalg.norm(self.p - self._target_pos))
        if dist < 0.5:
            self.catch_steps += 1
            if self.catch_steps >= self.CATCH_STEPS:
                self._caught = True
        else:
            self.catch_steps = max(0, self.catch_steps - 1)
        return 0.0

    def reset(self, seed=None, options=None):
        self.p = np.array([0.0, 0.0, 0.5]); self.t = 0
        if self.sim == "gpb":
            self.consecutive_close_steps = 0; self.catch_success = False
        elif self.sim == "fm":
            self._consecutive_catch = 0; self._catch_done = False
        else:
            self.catch_steps = 0; self._caught = False
        return self._obs(), {}

    def step(self, a):
        self.p = np.asarray(a, dtype=np.float64); self.t += 1
        if self.sim == "gpb":
            self._computeReward()
            term = self.catch_success
        elif self.sim == "fm":
            if np.linalg.norm(self.p - self._target_pos) < 0.5:
                self._consecutive_catch += 1
                if self._consecutive_catch >= self.CATCH_STEPS:
                    self._catch_done = True
            else:
                self._consecutive_catch = 0
            term = self._catch_done
        else:
            self._compute_reward()
            term = self._caught
        return self._obs(), 0.0, bool(term), self.t >= self.T_env, {}

    def counter(self):
        return {"gpb": "consecutive_close_steps", "cf": "catch_steps", "pas": "catch_steps", "fm": "_consecutive_catch"}[self.sim]


CLOSE, OUT = [2.8, 0.0, 0.5], [4.0, 0.0, 0.5]


def built(sim, fix=True, T=400):
    e = FakeS8Plant(sim, T=T)
    if fix:
        AT.task_s8_counter_fix(e, sim)
    return AT.HarmonizedReward(e, sim, "S8", reward_mode="task") if fix else e


def drive(env, pattern):
    rows = []
    for a in pattern:
        o, r, term, trunc, info = env.step(a)
        rows.append((term, trunc, info))
        if term or trunc:
            break
    return rows


@pytest.mark.parametrize("sim", SIMS)
def test_29_close_1_out_2_close_is_no_catch_and_counter_2(sim):
    env = built(sim)
    env.reset()
    rows = drive(env, [CLOSE] * 29 + [OUT] + [CLOSE] * 2)
    assert len(rows) == 32 and not rows[-1][0]
    base = env.unwrapped
    assert getattr(base, base.counter()) == 2 and rows[-1][2]["harm_hold"] == 2


@pytest.mark.parametrize("sim", SIMS)
def test_30_consecutive_catch_and_terminate_on_step_30_with_the_wrapper_hold_complete(sim):
    env = built(sim)
    env.reset()
    rows = drive(env, [CLOSE] * 40)
    assert len(rows) == 30
    term, trunc, info = rows[-1]
    assert term and info["harm_hold"] == 30 and info["harm_completion"] > 0
    assert info["harm_env_terminated"] is True


@pytest.mark.parametrize("sim", SIMS)
def test_native_catch_step_equals_the_wrapper_hold_on_every_step(sim):
    rng = np.random.default_rng(7)
    for ep in range(60):
        env = built(sim)
        env.reset()
        base = env.unwrapped
        latch = {"gpb": "catch_success", "cf": "_caught", "pas": "_caught", "fm": "_catch_done"}[sim]
        p_close = float(rng.uniform(0.6, 0.99))
        for t in range(1, 200):
            o, r, term, trunc, info = env.step(CLOSE if rng.random() < p_close else OUT)
            nat = bool(getattr(base, latch))
            assert nat == (info["harm_hold"] >= 30), (sim, ep, t)        # native latch and wrapper hold agree, every step
            if term or trunc:
                break


@pytest.mark.parametrize("sim", ["gpb", "cf", "pas"])
def test_the_unfixed_plant_decays_and_the_default_path_is_not_shadowed(sim):
    e = built(sim, fix=False)
    e.reset()
    meth = "_computeReward" if sim == "gpb" else "_compute_reward"
    assert meth not in e.__dict__                                  # no instance-level override on the default path
    for a in [CLOSE] * 29 + [OUT]:
        e.step(a)
    assert getattr(e, e.counter()) == 28                           # the deployed decay by 1 on exit, untouched


@pytest.mark.parametrize("sim", ["gpb", "cf", "pas"])
def test_the_fix_shadows_exactly_the_plants_own_reward_method(sim):
    e = FakeS8Plant(sim)
    AT.task_s8_counter_fix(e, sim)
    meth = "_computeReward" if sim == "gpb" else "_compute_reward"
    assert meth in e.__dict__ and e.task_s8_counter_fixed is True
    assert AT.task_s8_counter_applied(e, sim)


def test_a_task_mode_s8_env_without_the_fix_is_refused():
    for sim in SIMS:
        e = FakeS8Plant(sim)
        env = AT.HarmonizedReward(e, sim, "S8", reward_mode="task")
        with pytest.raises(RuntimeError, match="counter fix"):
            env.reset()


def test_fm_needs_no_override_and_is_marked_so():
    e = FakeS8Plant("fm")
    AT.task_s8_counter_fix(e, "fm")
    assert "_compute_reward" not in e.__dict__ and e.task_s8_counter_fixed is True


def test_the_fix_changes_only_the_counter_not_the_reward_value():
    e = FakeS8Plant("cf")
    e.reset()
    AT.task_s8_counter_fix(e, "cf")
    e.p = np.array(CLOSE)
    assert e._compute_reward() == 0.0 and e.catch_steps == 1
    e.p = np.array(OUT)
    assert e._compute_reward() == 0.0 and e.catch_steps == 0


def test_cf_vec_is_refused_in_task_mode():
    with pytest.raises(ValueError, match="cf_vec"):
        AT.build_env("cf", "S8", "ppo", "task", False, 1, 0, env_factory=lambda: FakeS8Plant("cf"))
