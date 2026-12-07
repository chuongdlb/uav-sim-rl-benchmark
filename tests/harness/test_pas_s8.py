"""pas S8 (dynamic pursuit): the surface the hub, the evaluator and the validator rely on, pinned by LITERALS read off the
deployed v6 CrazyFlow file (host_A ~/uav_v6/crazyflow_envs/dynamic_pursuit.py, md5 ab1da3d0...). Nothing here recomputes an
expected value from the module under test. Scripted FakeClient, no ProjectAirSim install.

The survey's named trap is pinned first: `_update_target()` and `_update_dynamic_obstacles()` run INSIDE `_compute_obs`, so the
target advances once per observation (once at reset, once per step) and consumes np_random at every direction change. A
second obs computation anywhere desynchronises the target and the stream; the call-count test fails if one appears.
"""
import importlib
import math
import sys

import numpy as np
import pytest
from gymnasium.utils import seeding

from test_pas_v6 import FakeClient, ROOT, _quat_rp   # noqa: F401  (test_pas_v6 puts ROOT and training/common on sys.path)

DT = 1.0 / 30.0


@pytest.fixture(autouse=True)
def _s8_modules():
    globals()["dp"] = importlib.import_module("projectairsim_envs.dynamic_pursuit")
    yield
    for k in [k for k in sys.modules if k == "projectairsim_envs" or k.startswith("projectairsim_envs.")]:
        del sys.modules[k]


def _fresh(seed=0):
    c = FakeClient()
    e = dp.DynamicPursuitEnv(client=c)
    e.reset(seed=seed)
    return e, c


def _arena(e, target=(3.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0)):
    """Ten static obstacles far away and a target moving as told; the direction change pushed out of reach."""
    e._osc_defs = np.array([[50.0, 50.0, 1.0, 0, 0, 0, 0, 0]] * 5, dtype=float)
    e._circ_defs = np.array([[-50.0, -50.0, 1.0, 0.0, 0.4, 0.0]] * 5, dtype=float)
    e._target_pos = np.array(target, dtype=float)
    e._target_vel = np.array(vel, dtype=float)
    e._dir_change_steps = 100_000


def _hot(e, i, xyz):
    """Put oscillator i (static) at xyz."""
    e._osc_defs[i] = [xyz[0], xyz[1], xyz[2], 0, 0, 0, 0, 0]


# ---------------------------------------------------------------- constants, spaces, hub attributes
def test_literal_pins():
    C = dp.DynamicPursuitEnv
    assert C.EPISODE_LEN_SEC == 40.0 and (C.N_OSC, C.N_CIRC) == (5, 5)
    assert (C.TARGET_SPEED_MIN, C.TARGET_SPEED_MAX, C.TARGET_XY_BOUND) == (0.3, 0.8, 5.0)
    assert (C.DIR_CHANGE_MIN_SEC, C.DIR_CHANGE_MAX_SEC) == (3.0, 8.0)
    assert (C.CATCH_RADIUS, C.CATCH_STEPS_REQUIRED, C.OBS_RADIUS) == (0.5, 30, 0.3)
    assert (C.N_OBS_IN_SENSOR, C.N_DANGER, C.DIST_SCALE, C.VEL_SCALE) == (5, 6, 10.0, 3.0)
    assert (C.PURSUIT_WEIGHT, C.VEL_ALIGN_WEIGHT, C.CATCH_BONUS, C.COLLISION_PENALTY) == (10.0, 1.5, 200.0, -50.0)
    assert (C.NEAR_PENALTY, C.NEAR_THRESHOLD, C.ALIVE_REWARD, C.TIME_PENALTY) == (-1.0, 0.4, 0.05, -0.02)
    assert (C.XY_BOUND, C.Z_MIN, C.Z_MAX, C.MAX_TILT) == (7.0, 0.05, 5.0, 1.2)


def test_spaces_horizon_and_hub_attributes():
    e, c = _fresh()
    assert e.observation_space.shape == (55,) and e.action_space.shape == (4,)
    assert e._max_episode_steps == 1200                      # 40 s x 30 Hz
    obs, info = e.reset(seed=1)
    assert obs.shape == (55,) and obs.dtype == np.float32
    assert set(info) == {"target_dist", "catch_steps", "catch_progress", "min_obs_dist", "collision", "caught"}
    assert e._target_pos.shape == (3,) and e._dyn_obs_positions.shape == (10, 3)
    import ablation_train as at
    assert np.allclose(at.active_goal(e, "pas", "S8"), e._target_pos)          # the hub reads _target_pos, not _obs_positions
    assert not hasattr(e, "_obs_positions")                                    # S8 obstacles are _dyn_obs_positions


# ---------------------------------------------------------------- the target advances once per observation
def test_the_target_advances_exactly_once_per_obs_computation():
    e, c = _fresh()
    calls = []
    orig = e._update_target
    e._update_target = lambda: (calls.append(1), orig())[1]
    e.reset(seed=2)
    assert len(calls) == 1                                   # one at reset
    for k in range(1, 6):
        e.step(np.zeros(4))
        assert len(calls) == 1 + k                           # one per step: nothing else computes an observation


def test_reset_draw_order_then_one_update_before_the_first_obs():
    """The first six draws are the target start (x, y, z), the direction angle, the speed and the direction-change interval;
    the reset's own observation then advances the target one step."""
    seed = 7
    rng, _ = seeding.np_random(seed)
    sx, sy, sz = rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(0.5, 2.5)
    angle, speed = rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 0.8)
    rng.uniform(3.0, 8.0)
    e, c = _fresh(seed)
    v = np.array([math.cos(angle) * speed, math.sin(angle) * speed, 0.0])
    assert np.allclose(e._target_vel, v) and np.allclose(e._target_pos, np.array([sx, sy, sz]) + v * DT)


def test_field_ranges_over_many_resets():
    e, _ = _fresh()
    for seed in range(30):
        e.reset(seed=seed)
        o, r = e._osc_defs, e._circ_defs
        assert o.shape == (5, 8) and r.shape == (5, 6)
        assert np.all(np.abs(o[:, :2]) <= 4.0) and np.all((o[:, 2] >= 1.0) & (o[:, 2] <= 3.0))
        amp = np.hypot(o[:, 3], o[:, 4])
        assert np.all((amp >= 0.5) & (amp <= 2.0)) and np.all(o[:, 5] == 0.0)
        assert np.all((o[:, 6] >= 2 * np.pi * 0.3) & (o[:, 6] <= 2 * np.pi)) and np.all((o[:, 7] >= 0) & (o[:, 7] <= 2 * np.pi))
        assert np.all(np.abs(r[:, :2]) <= 3.0) and np.all((r[:, 2] >= 1.0) & (r[:, 2] <= 3.0))
        assert np.all((r[:, 3] >= 0.8) & (r[:, 3] <= 2.5)) and np.all((r[:, 4] >= 0.4) & (r[:, 4] <= 1.2))
        assert np.all((r[:, 5] >= 0) & (r[:, 5] <= 2 * np.pi))


def test_the_ranges_bind_at_both_ends():
    e, _ = _fresh()
    rows_o, rows_c = [], []
    for seed in range(80):
        e.reset(seed=seed)
        rows_o.append(e._osc_defs.copy())
        rows_c.append(e._circ_defs.copy())
    o, r = np.vstack(rows_o), np.vstack(rows_c)
    assert o[:, 0].min() < -3.6 and o[:, 0].max() > 3.6 and o[:, 2].min() < 1.1 and o[:, 2].max() > 2.9
    assert np.hypot(o[:, 3], o[:, 4]).min() < 0.6 and np.hypot(o[:, 3], o[:, 4]).max() > 1.9
    assert r[:, 3].min() < 0.9 and r[:, 3].max() > 2.4 and r[:, 4].min() < 0.5 and r[:, 4].max() > 1.1


def test_field_is_seeded_and_the_stream_keeps_advancing_between_resets():
    def run(seed):
        e, _ = _fresh(seed)
        a = (e._osc_defs.copy(), e._circ_defs.copy(), e._target_pos.copy())
        e.reset()
        return a, (e._osc_defs.copy(), e._circ_defs.copy(), e._target_pos.copy())
    (a1, b1), (a2, b2) = run(7), run(7)
    assert all(np.array_equal(x, y) for x, y in zip(a1, a2)) and all(np.array_equal(x, y) for x, y in zip(b1, b2))
    assert not np.array_equal(a1[0], b1[0]) and not np.array_equal(a1[0], run(8)[0][0])


# ---------------------------------------------------------------- target motion
def test_target_moves_by_velocity_over_30hz_and_bounces_at_5():
    e, c = _fresh()
    _arena(e, target=(0.0, 0.0, 1.0), vel=(0.6, -0.3, 0.0))
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    e.step(np.zeros(4))
    assert np.allclose(e._target_pos, [0.6 * DT, -0.3 * DT, 1.0])
    _arena(e, target=(4.99, -4.99, 1.0), vel=(0.6, -0.3, 0.0))
    e.step(np.zeros(4))
    assert e._target_pos[0] == 5.0 and e._target_vel[0] == -0.6                    # clamped and reflected
    assert e._target_pos[1] == pytest.approx(-4.99 - 0.3 * DT) and e._target_vel[1] == -0.3


@pytest.mark.parametrize("z0,want", [(0.2, 0.3), (3.4, 3.0), (1.5, 1.5)])
def test_target_z_is_clipped_to_0_3_to_3_0(z0, want):
    e, c = _fresh()
    _arena(e, target=(0.0, 0.0, z0))
    e.step(np.zeros(4))
    assert e._target_pos[2] == pytest.approx(want)


def test_a_new_direction_is_drawn_when_the_interval_runs_out():
    e, c = _fresh()
    _arena(e, target=(0.0, 0.0, 1.0), vel=(0.5, 0.0, 0.0))
    e._dir_change_steps = 1                                   # decrements to 0 -> redraw
    before = e._target_vel.copy()
    e.step(np.zeros(4))
    assert not np.array_equal(before, e._target_vel) and 0.3 <= np.linalg.norm(e._target_vel) <= 0.8
    assert 90 <= e._dir_change_steps <= 240                   # 3-8 s at 30 Hz


def test_a_redrawn_direction_comes_from_the_seeded_stream():
    """Two envs with the same seed redraw the same direction; a draw from the global generator would differ."""
    outs = []
    for _ in range(2):
        e, c = _fresh(seed=5)
        _arena(e, target=(0.0, 0.0, 1.0), vel=(0.5, 0.0, 0.0))
        e._dir_change_steps = 1
        e.step(np.zeros(4))
        outs.append((e._target_vel.copy(), e._dir_change_steps))
    assert np.array_equal(outs[0][0], outs[1][0]) and outs[0][1] == outs[1][1]


# ---------------------------------------------------------------- obstacles
def test_oscillator_and_orbiter_positions_follow_the_closed_forms_at_t_equals_step_over_30():
    e, c = _fresh()
    _arena(e)
    e._osc_defs[0] = [1.0, 2.0, 1.5, 0.8, -0.6, 0.0, 2.0, 0.5]
    e._circ_defs[0] = [-1.0, 0.5, 2.0, 1.2, 0.7, 0.3]
    for _ in range(9):
        e.step(np.zeros(4))
    t = 9 / 30.0                                              # step_count when the 9th obs is built
    s = math.sin(2.0 * t + 0.5)
    ang = 0.7 * t + 0.3
    assert np.allclose(e._dyn_obs_positions[0], [1.0 + 0.8 * s, 2.0 - 0.6 * s, 1.5])
    assert np.allclose(e._dyn_obs_positions[5], [-1.0 + 1.2 * math.cos(ang), 0.5 + 1.2 * math.sin(ang), 2.0])


@pytest.mark.parametrize("dz,hit", [(0.2, True), (0.299, True), (0.301, False), (0.5, False)])
def test_collision_is_the_3d_sphere_of_radius_0_3_and_ends_the_episode(dz, hit):
    e, c = _fresh()
    _arena(e)
    _hot(e, 0, (1.0, 0.0, 1.0))
    c.kin["pos"] = np.array([1.0, 0.0, 1.0 - dz])
    _, _, term, trunc, info = e.step(np.zeros(4))
    assert info["collision"] is hit and term is hit and not trunc


def test_collision_latches():
    e, c = _fresh()
    _arena(e)
    _hot(e, 0, (1.0, 0.0, 1.0))
    c.kin["pos"] = np.array([1.0, 0.0, 1.0])
    assert e.step(np.zeros(4))[2]
    c.kin["pos"] = np.array([-3.0, -3.0, 2.0])
    assert e.step(np.zeros(4))[2]


def test_the_sphere_is_not_a_pillar():
    e, c = _fresh()
    _arena(e)
    _hot(e, 0, (1.0, 0.0, 1.0))
    c.kin["pos"] = np.array([1.0, 0.0, 3.0])                  # directly above: a pillar would hit, a sphere does not
    assert e.step(np.zeros(4))[4]["collision"] is False


# ---------------------------------------------------------------- reward
def test_pursuit_shaping_and_alive_time_when_nothing_else_applies():
    e, c = _fresh()
    _arena(e, target=(3.0, 0.0, 1.0))
    e.prev_tgt_dist = 4.0
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    _, r, *_ = e.step(np.zeros(4))
    assert r == pytest.approx(min(30.0, max(-30.0, (4.0 - 3.0) * 10.0)) + 0.05 - 0.02)


def test_velocity_alignment_toward_the_target():
    e, c = _fresh()
    _arena(e, target=(3.0, 0.0, 1.0))
    e.prev_tgt_dist = 3.0
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    c.kin["vel"] = np.array([1.0, 0.0, 0.0])
    _, r, *_ = e.step(np.zeros(4))
    assert r == pytest.approx(1.5 * 1.0 + 0.03)               # aligned, speed above 0.1; no shaping at equal distance


def test_near_obstacle_penalty_inside_0_4_of_the_surface():
    e, c = _fresh()
    _arena(e, target=(3.0, 0.0, 1.0))
    _hot(e, 0, (0.0, 0.0, 1.5))
    e.prev_tgt_dist = 3.0
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])                  # centre 0.5 away, surface 0.2 away -> near, not a collision
    _, r, term, _, info = e.step(np.zeros(4))
    assert not term and info["collision"] is False and r == pytest.approx(-1.0 + 0.03)


def test_collision_step_pays_the_documented_sum():
    e, c = _fresh()
    _arena(e, target=(3.0, 0.0, 1.0))
    _hot(e, 0, (0.0, 0.0, 1.1))
    e.prev_tgt_dist = 3.0
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    _, r, term, *_ = e.step(np.zeros(4))
    assert term and r == pytest.approx(-1.0 - 50.0 + 0.03)


def test_catch_needs_30_steps_inside_0_5_pays_200_and_terminates_decaying_by_one_outside():
    e, c = _fresh()
    _arena(e, target=(1.0, 1.0, 1.0))
    rewards, terms = [], []
    for i in range(30):
        c.kin["pos"] = e._target_pos + np.array([0.1, 0.0, 0.0])
        _, r, term, _, info = e.step(np.zeros(4))
        rewards.append(r)
        terms.append(term)
    assert terms[:29] == [False] * 29 and terms[29] is True and info["caught"] is True and info["catch_steps"] == 30
    assert rewards[29] - rewards[28] > 190.0                              # the catch bonus lands on the 30th step
    e, c = _fresh()
    _arena(e, target=(1.0, 1.0, 1.0))
    for _ in range(5):
        c.kin["pos"] = e._target_pos.copy()
        e.step(np.zeros(4))
    assert e.catch_steps == 5
    c.kin["pos"] = np.array([-3.0, -3.0, 2.0])
    e.step(np.zeros(4))
    e.step(np.zeros(4))
    assert e.catch_steps == 3 and not e._caught


def test_reset_clears_a_completed_catch():
    e, c = _fresh()
    _arena(e, target=(1.0, 1.0, 1.0))
    for _ in range(30):
        c.kin["pos"] = e._target_pos.copy()
        e.step(np.zeros(4))
    assert e._caught
    _, info = e.reset(seed=6)
    assert info["caught"] is False and info["catch_steps"] == 0 and e._caught is False
    _arena(e, target=(-1.0, -1.0, 1.0))
    c.kin["pos"] = np.array([0.0, 0.0, 2.0])
    assert not e.step(np.zeros(4))[2]


def test_reset_clears_catch_collision_and_sets_prev_distance_from_the_spawn():
    e, c = _fresh()
    _arena(e)
    _hot(e, 0, (1.0, 0.0, 1.0))
    c.kin["pos"] = np.array([1.0, 0.0, 1.0])
    e.step(np.zeros(4))
    assert e._collision_occurred
    e._initial_pos = np.array([0.3, -0.2, 0.5])
    _, info = e.reset(seed=4)
    assert info["collision"] is False and info["caught"] is False and info["catch_steps"] == 0
    # prev_tgt_dist is taken from the target's START (before the reset observation moves it one step)
    start = e._target_pos - e._target_vel * DT
    assert e.prev_tgt_dist == pytest.approx(float(np.linalg.norm(start - e._initial_pos)))


# ---------------------------------------------------------------- truncation (base rule, XY 7)
@pytest.mark.parametrize("pos,want", [((7.1, 0.0, 1.0), True), ((6.9, 0.0, 1.0), False), ((0.0, -7.1, 1.0), True),
                                      ((0.0, 0.0, 5.1), True), ((0.0, 0.0, 4.9), False),
                                      ((0.0, 0.0, 0.04), True), ((0.0, 0.0, 0.06), False)])
def test_bounds(pos, want):
    e, c = _fresh()
    _arena(e)
    c.kin["pos"] = np.array(pos)
    assert e.step(np.zeros(4))[3] is want


def test_tilt_rule_is_combined_at_1_2():
    e, c = _fresh()
    for (roll, pitch), want in (((0.9, 0.9), True), ((1.1, 0.0), False), ((0.0, 1.1), False)):
        e.reset(seed=0)
        _arena(e)
        c.kin["pos"] = np.array([0.0, 0.0, 1.0])
        c.kin["quat_xyzw"] = _quat_rp(roll, pitch)
        assert e.step(np.zeros(4))[3] is want, (roll, pitch)


def test_time_limit_is_1200_steps():
    e, c = _fresh()
    _arena(e, target=(1.0, 1.0, 1.0))
    c.kin["pos"] = np.array([-3.0, -3.0, 1.0])
    for i in range(1199):
        _, _, term, trunc, _ = e.step(np.zeros(4))
        assert not term and not trunc, i
        e._target_pos[:] = [1.0, 1.0, 1.0]                    # keep the target put so the interval never matters
    assert e.step(np.zeros(4))[3] is True and e.step_count == 1200


# ---------------------------------------------------------------- observation layout (55)
def test_obs_layout_target_predicted_obstacles_danger_flight_state():
    e, c = _fresh()
    _arena(e, target=(2.0, 1.0, 1.5), vel=(0.3, 0.0, 0.0))
    for i, p in enumerate([(0.5, 0.0, 1.0), (0.0, 1.0, 1.0), (-1.5, 0.0, 1.0), (0.0, -2.0, 1.0), (1.0, 1.0, 2.0), (3.0, 3.0, 3.0)]):
        if i < 5:
            _hot(e, i, p)
        else:
            e._circ_defs[0] = [p[0], p[1], p[2], 0.0, 0.4, 0.0]
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    c.kin["vel"] = np.array([0.0, 0.6, 0.0])
    c.kin["ang_vel"] = np.array([0.0, 0.0, math.pi])
    obs = e.step(np.zeros(4))[0]
    tpos = np.array([2.0 + 0.3 * DT, 1.0, 1.5])
    rel = tpos - np.array([0.0, 0.0, 1.0])
    d = float(np.linalg.norm(rel))
    assert np.allclose(obs[:12], [0, 0, 1, 0, 0, 0, 0, 0.6, 0, 0, 0, math.pi], atol=1e-6)
    assert np.allclose(obs[12:15], rel / (d + 1e-6), atol=1e-6) and obs[15] == pytest.approx(d / 10.0, abs=1e-6)
    assert np.allclose(obs[16:19], [0.3 / 3.000001, 0, 0], atol=1e-6)
    assert obs[19] == pytest.approx(math.atan2(rel[1], rel[0]) / math.pi, abs=1e-6)
    pred = tpos + np.array([0.3, 0, 0]) - np.array([0.0, 0.0, 1.0])
    assert np.allclose(obs[20:23], pred / (float(np.linalg.norm(pred)) + 1e-6), atol=1e-6)
    # the five nearest obstacles by 3-D surface distance: centres at 0.5, 1.0, 1.5, 2.0 and sqrt(3)=1.73 -> order 0, 1, 2, 4, 3
    for slot, i in enumerate([0, 1, 2, 4, 3]):
        p = np.array([(0.5, 0.0, 1.0), (0.0, 1.0, 1.0), (-1.5, 0.0, 1.0), (0.0, -2.0, 1.0), (1.0, 1.0, 2.0)][i])
        rr = p - np.array([0.0, 0.0, 1.0])
        d3 = float(np.linalg.norm(rr))
        want = np.append(rr / (d3 + 1e-6), min(d3 / 10.0, 1.0))
        assert np.allclose(obs[23 + 4 * slot:27 + 4 * slot], want, atol=1e-6), slot
    surf = np.sort([0.5 - 0.3, 1.0 - 0.3, 1.5 - 0.3, math.sqrt(3) - 0.3, 2.0 - 0.3, math.sqrt(22) - 0.3])[:6]
    assert np.allclose(obs[43:49], np.exp(-np.clip(surf, 0, 10) * 2.0), atol=1e-5)
    speed_norm, vel_align, ang_norm = 0.6 / 3.0, float(np.dot(rel / (d + 1e-6), [0, 1, 0])), math.pi / (2 * math.pi)
    assert np.allclose(obs[49:55], [0.0, 1.0, speed_norm, d / 10.0, vel_align, ang_norm], atol=1e-5)      # nearest surface 0.2 < 0.4: near


def test_near_flag_and_catch_progress_in_the_flight_state():
    e, c = _fresh()
    _arena(e, target=(1.0, 1.0, 1.0))
    _hot(e, 0, (0.0, 0.0, 1.5))
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    obs = e.step(np.zeros(4))[0]
    assert obs[50] == 1.0 and obs[49] == 0.0                  # surface 0.2 < 0.4: near; catch_steps 0 when this obs is built


# ---------------------------------------------------------------- what the hub reads
def test_hub_wrapper_runs_absclip_on_the_real_class():
    import ablation_train as at
    c = FakeClient()
    e = dp.DynamicPursuitEnv(client=c)
    w = at.HarmonizedReward(e, "pas", "S8", reward_mode="absclip")
    w.reset(seed=0)
    _, _, _, _, info = w.step(np.zeros(4))
    assert "harm_distance" in info and "S8" not in at.AVOID_SCENARIOS and "harm_clearance" not in info
    # the hub's distance is to the CURRENT target position, the one the class advanced inside the observation
    assert info["harm_distance"] == pytest.approx(float(np.linalg.norm(e._target_pos - np.array(c.kin["pos"]))))
