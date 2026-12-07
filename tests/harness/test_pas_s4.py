"""pas S4 (gate racing): the surface the hub, the evaluator and the validator rely on, pinned by LITERALS read off the
deployed v6 CrazyFlow file (host_A ~/uav_v6/crazyflow_envs/gate_racing.py, md5 c2ffcdb0...). Nothing here recomputes an
expected value from the module under test. Scripted FakeClient, no ProjectAirSim install.

Not proved here, proved by the lockstep oracle: that the two bases hand the class the same kinematics trace-for-trace.
"""
import importlib
import math
import sys

import numpy as np
import pytest

from test_pas_v6 import FakeClient, ROOT, _quat_rp   # noqa: F401  (test_pas_v6 puts ROOT and training/common on sys.path)

GATES = [(1.2, 1.0, 0.5), (-1.5, 3.2, 0.5), (1.8, 5.8, 0.5), (-2.0, 8.5, 0.5)]


@pytest.fixture(autouse=True)
def _s4_modules():
    globals()["gate_racing"] = importlib.import_module("projectairsim_envs.gate_racing")
    yield
    for k in [k for k in sys.modules if k == "projectairsim_envs" or k.startswith("projectairsim_envs.")]:
        del sys.modules[k]


def _fresh(seed=0):
    c = FakeClient()
    e = gate_racing.GateRacingEnv(client=c)
    e.reset(seed=seed)
    return e, c


def _at(c, x, y, z=0.5):
    c.kin["pos"] = np.array([x, y, z])


def _step(e, c, x, y, z=0.5):
    _at(c, x, y, z)
    return e.step(np.zeros(4))


# ---------------------------------------------------------------- constants, spaces, hub attributes
def test_literal_pins():
    C = gate_racing.GateRacingEnv
    assert C.EPISODE_LEN_SEC == 20.0 and C.GATE_PASS_RADIUS == 0.6
    assert [tuple(g) for g in C.GATE_POSITIONS] == GATES
    assert (C.XY_BOUND, C.Y_MAX, C.Z_MIN, C.Z_MAX, C.MAX_TILT) == (6.0, 12.0, 0.05, 3.0, 1.2)
    assert (C.GATE_WIDTH_HALF, C.GATE_HEIGHT_HALF, C.GATE_THICKNESS_HALF) == (0.6, 0.6, 0.2)
    assert (C.GATE_PASS_REWARD, C.SEQUENTIAL_BONUS, C.COMPLETION_BONUS, C.WRONG_ORDER_PENALTY) == (50.0, 30.0, 200.0, -10.0)
    assert (C.DISTANCE_REWARD_SCALE, C.PROXIMITY_BONUS_SCALE, C.VELOCITY_ALIGNMENT_SCALE) == (5.0, 3.0, 2.0)
    assert (C.HEIGHT_REWARD_SCALE, C.TILT_PENALTY_WEIGHT, C.ALIVE_REWARD, C.TIME_PENALTY) == (1.5, 1.0, 0.1, -0.02)


def test_spaces_horizon_and_hub_attributes():
    e, c = _fresh()
    assert e.observation_space.shape == (22,) and e.action_space.shape == (4,)
    assert e._max_episode_steps == 600
    assert [tuple(g) for g in e.gate_positions] == GATES and e.current_target_gate == 0 and e.gates_passed == 0
    obs, info = e.reset(seed=1)
    assert obs.shape == (22,) and obs.dtype == np.float32
    assert set(info) == {"gates_passed", "current_target_gate", "distance_to_gate", "completed"}
    assert not hasattr(e, "RANDOM_START_GATE_PROB")        # build_env's curriculum pin is a no-op, as on cf


def test_first_step_reward_is_the_documented_sum_at_the_spawn():
    """Spawn (0, 0, 0.5), gate 0 at (1.2, 1.0, 0.5): no improvement, proximity, forward progress, height, alive+time."""
    e, c = _fresh()
    _, r, term, trunc, _ = e.step(np.zeros(4))
    d = math.sqrt(1.2 ** 2 + 1.0 ** 2)
    want = (2.0 - d) * 3.0 + min((0.0 - (1.0 - 1.5)) * 0.5, 2.0) + (0.3 - 0.0) * 1.5 + 0.1 - 0.02
    assert r == pytest.approx(want) and not term and not trunc


def test_obs_layout_and_gate_state_is_not_zeroed():
    e, c = _fresh()
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    c.kin["vel"] = np.array([0.0, 1.0, 0.0])
    obs = e.step(np.zeros(4))[0]
    rel = np.array([1.2, 1.0, 0.0])
    d = float(np.linalg.norm(rel))
    assert np.allclose(obs[:12], [0, 0, 0.5, 0, 0, 0, 0, 1.0, 0, 0, 0, 0])
    assert np.allclose(obs[12:15], rel) and obs[15] == pytest.approx(d, abs=1e-6)
    assert obs[16] == 0.0 and obs[17] == 0.0                                    # gate 0, nothing passed
    assert np.allclose(obs[18:21], rel / (d + 1e-6), atol=1e-6) and obs[21] == pytest.approx(rel[1] / d, abs=1e-6)
    _step(e, c, 1.2, 0.7)
    _step(e, c, 1.2, 1.3)                                                       # gate 0 passed
    obs = e.step(np.zeros(4))[0]
    assert obs[16] == pytest.approx(1 / 3, abs=1e-6) and obs[17] == pytest.approx(0.25, abs=1e-6)   # idx/3, passed/4


# ---------------------------------------------------------------- the gate window
@pytest.mark.parametrize("prev,cur,want,why", [
    ((1.2, 0.7), (1.2, 1.3), 1, "fast crossing of the +y plane inside the window"),
    ((1.2, 0.95), (1.2, 1.01), 1, "slow crossing (prev < g <= cur)"),
    ((1.2, 0.7), (1.2, 0.99), 0, "stops short of the plane"),
    ((1.2, 1.3), (1.2, 0.7), 0, "crossing against +y"),
    ((1.2, 0.7), (1.81, 1.3), 0, "x outside the window (0.61 from the gate centre)"),
    ((1.2, 0.7), (1.79, 1.3), 1, "x inside the window (0.59)"),
    ((1.2, 0.7), (0.59, 1.3), 0, "x outside the window, other side"),
])
def test_gate_window_in_the_xy_plane(prev, cur, want, why):
    e, c = _fresh()
    _step(e, c, *prev)
    _step(e, c, *cur)
    assert e.gates_passed == want, why


@pytest.mark.parametrize("z,want", [(1.09, 1), (1.11, 0), (0.04, 1)])
def test_gate_window_in_z(z, want):
    """Gate z = 0.5, half-height 0.6: the window is z in (-0.1, 1.1). Its lower edge lies below the floor, so it
    never binds: a crossing at z = 0.04 still counts as a pass even though that step truncates the episode."""
    e, c = _fresh()
    _step(e, c, 1.2, 0.7, 0.6)
    _, _, term, trunc, _ = _step(e, c, 1.2, 1.3, z)
    assert e.gates_passed == want and trunc is (z < 0.05)


def test_the_first_step_cannot_pass_a_gate():
    """_prev_pos is None after reset: no crossing can be asserted on the first step, wherever the drone is."""
    e, c = _fresh()
    _step(e, c, 1.2, 1.3)
    assert e.gates_passed == 0 and e._prev_pos is not None


def test_a_wrong_order_pass_pays_50_minus_10_and_consumes_the_gate():
    e, c = _fresh()
    _step(e, c, -1.5, 2.9)
    _, r, *_ = _step(e, c, -1.5, 3.5)                      # gate 1 crossed while gate 0 is the target
    assert e.gates_passed == 0 and e.current_target_gate == 0 and e.gates_passed_flags == [False, True, False, False]
    assert r > 40.0 - 10.0 - 1.0 and r < 50.0 - 10.0 + 12.0
    # the deployed class never lets gate 1 count again: after gate 0 the target is gate 1 and it stays there
    _step(e, c, 1.2, 0.7)
    _step(e, c, 1.2, 1.3)
    assert e.gates_passed == 1 and e.current_target_gate == 1
    _step(e, c, -1.5, 2.9)
    _step(e, c, -1.5, 3.5)
    assert e.gates_passed == 1 and e.current_target_gate == 1


def test_four_gates_in_order_terminate_and_pay_the_completion_bonus():
    e, c = _fresh()
    rewards = []
    for i, (gx, gy, gz) in enumerate(GATES):
        _step(e, c, gx, gy - 0.3)
        _, r, term, trunc, info = _step(e, c, gx, gy + 0.3)
        rewards.append(r)
        assert info["gates_passed"] == i + 1 and info["current_target_gate"] == i + 1
        assert term is (i == 3) and not trunc
    assert info["completed"] is True
    assert all(r > 80.0 for r in rewards[:3]) and rewards[3] > 280.0         # 50 + 30 (+ 200 on the last)
    assert rewards[3] - rewards[2] > 150.0


def test_reset_clears_the_course_state():
    e, c = _fresh()
    _step(e, c, 1.2, 0.7)
    _step(e, c, 1.2, 1.3)
    assert e.gates_passed == 1
    e._initial_pos = np.array([0.3, -0.2, 0.5])
    e.reset(seed=2)
    assert (e.gates_passed, e.current_target_gate, e.gates_passed_flags) == (0, 0, [False] * 4)
    assert e._prev_pos is None
    assert e.prev_distance_to_gate == pytest.approx(math.sqrt((1.2 - 0.3) ** 2 + (1.0 + 0.2) ** 2))


# ---------------------------------------------------------------- truncation (S4 overrides the base rule)
@pytest.mark.parametrize("pos,want", [((6.1, 1.0, 0.5), True), ((-6.1, 1.0, 0.5), True), ((5.9, 1.0, 0.5), False),
                                      ((0.0, -2.1, 0.5), True), ((0.0, -1.9, 0.5), False),
                                      ((0.0, 12.1, 0.5), True), ((0.0, 11.9, 0.5), False),
                                      ((0.0, 1.0, 3.1), True), ((0.0, 1.0, 2.9), False),
                                      ((0.0, 1.0, 0.04), True), ((0.0, 1.0, 0.06), False),
                                      ((7.0, 1.0, 0.5), True)])
def test_bounds_are_the_s4_box_not_the_base_box(pos, want):
    e, c = _fresh()
    _at(c, *pos)
    assert e.step(np.zeros(4))[3] is want


def test_tilt_rule_is_combined_at_1_2():
    e, c = _fresh()
    for (roll, pitch), want in (((0.9, 0.9), True), ((1.1, 0.0), False), ((0.0, 1.1), False)):
        e.reset(seed=0)
        c.kin["pos"] = np.array([0.0, 0.0, 1.0])
        c.kin["quat_xyzw"] = _quat_rp(roll, pitch)
        assert e.step(np.zeros(4))[3] is want, (roll, pitch)


def test_time_limit_is_600_steps():
    e, c = _fresh()
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    for i in range(599):
        _, _, term, trunc, _ = e.step(np.zeros(4))
        assert not term and not trunc, i
    assert e.step(np.zeros(4))[3] is True and e.step_count == 600


# ---------------------------------------------------------------- what the hub reads
def test_hub_reads_the_gates_and_the_course_counter():
    import ablation_train as at
    e, c = _fresh()
    assert np.allclose(at.active_goal(e, "pas", "S4"), GATES[0])
    gates, k = at.course_targets(e, "pas", "S4")
    assert gates.shape == (4, 3) and np.allclose(gates, GATES) and k == 0
    e.current_target_gate = 4                                  # all passed: the active goal clamps at the last gate
    assert np.allclose(at.active_goal(e, "pas", "S4"), GATES[3])


def test_harmonized_and_course_wrappers_run_on_the_real_class():
    import ablation_train as at
    for mode in ("dnorm", "course"):
        c = FakeClient()
        e = gate_racing.GateRacingEnv(client=c)
        w = at.HarmonizedReward(e, "pas", "S4", reward_mode=mode)
        w.reset(seed=0)
        _, _, _, _, info = w.step(np.zeros(4))
        assert "harm_distance" in info
        if mode == "course":
            assert "harm_course_terms" in info and info["harm_T"] == 600
        assert "S4" not in at.AVOID_SCENARIOS and "harm_clearance" not in info
