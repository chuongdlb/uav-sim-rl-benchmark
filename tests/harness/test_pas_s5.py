"""pas S5 (obstacle navigation): the surface the hub, the evaluator and the validator rely on, pinned by LITERALS
read off the deployed v6 CrazyFlow file (host_A ~/uav_v6/crazyflow_envs/obstacle_nav.py, md5 bb06a4b3...). Nothing
here recomputes an expected value from the module under test. Scripted FakeClient, no ProjectAirSim install.

What this file does NOT prove, and the lockstep oracle must: that the obstacle FIELD sequence equals the
deployed class's under the same seed (this file pins the draw rules, the oracle pins the draws).
"""
import importlib
import math
import sys

import numpy as np
import pytest

from test_pas_v6 import FakeClient, ROOT, _quat_rp   # noqa: F401  (test_pas_v6 puts ROOT and training/common on sys.path)

GOAL = np.array([4.0, 4.5, 3.0])


@pytest.fixture(autouse=True)
def _s5_modules():
    g = globals()
    g["obstacle_nav"] = importlib.import_module("projectairsim_envs.obstacle_nav")
    g["rotations"] = importlib.import_module("projectairsim_envs.rotations")
    yield
    for k in [k for k in sys.modules if k == "projectairsim_envs" or k.startswith("projectairsim_envs.")]:
        del sys.modules[k]


def _env(**kw):
    c = FakeClient()
    return obstacle_nav.ObstacleNavEnv(client=c, **kw), c


def _park(e):
    """Every obstacle far away: nothing to collide with, nothing in the sensor."""
    e._obs_positions[:] = [100.0, 100.0, 0.75]
    e._obs_radii[:] = 0.3


def _fresh(seed=0):
    e, c = _env()
    e.reset(seed=seed)
    return e, c


# ---------------------------------------------------------------- constants (the deployed file's literals)
def test_literal_pins():
    C = obstacle_nav.ObstacleNavEnv
    assert C.EPISODE_LEN_SEC == 30.0 and C.REQUIRED_HOVER_STEPS == 30
    assert np.array_equal(C.GOAL, [4.0, 4.5, 3.0]) and C.GOAL_RADIUS == 0.3
    assert C.N_OBS == 10 and (C.OBS_RADIUS_MIN, C.OBS_RADIUS_MAX) == (0.3, 0.6) and C.OBS_XY_RANGE == (-3.0, 3.0)
    assert C.NEAR_THRESHOLD == 0.5 and C.N_OBS_IN_SENSOR == 5
    assert (C.DIST_SCALE, C.VEL_SCALE) == (10.0, 3.0)
    assert (C.DIST_REWARD_SCALE, C.NEAR_OBS_PENALTY, C.GOAL_BONUS, C.COLLISION_PENALTY) == (10.0, -2.0, 100.0, -50.0)
    assert (C.ALIVE_REWARD, C.TIME_PENALTY) == (0.05, -0.02)
    assert (C.XY_BOUND, C.Z_MIN, C.Z_MAX, C.MAX_TILT) == (8.0, 0.05, 5.0, 1.2)


def test_spaces_and_horizon():
    e, _ = _env()
    assert e.observation_space.shape == (40,) and e.action_space.shape == (4,)
    obs, info = e.reset(seed=0)
    assert obs.shape == (40,) and obs.dtype == np.float32
    assert e._max_episode_steps == 900          # 30 s x 30 Hz, not the base's 20 s
    assert set(info) == {"goal_dist", "min_obs_dist", "collision", "goal_reached", "hover_steps"}


# ---------------------------------------------------------------- the obstacle field
def test_field_draw_rules_hold_over_many_resets():
    e, _ = _env()
    for seed in range(25):
        e.reset(seed=seed)
        pos, rad = e._obs_positions, e._obs_radii
        assert pos.shape == (10, 3) and rad.shape == (10,)
        assert np.all(pos[:, 2] == 0.75)
        assert np.all((rad >= 0.3) & (rad <= 0.6))
        assert np.all(np.abs(pos[:, :2]) <= 3.0)
        assert np.all(np.linalg.norm(pos[:, :2] - e._initial_pos[:2], axis=1) >= 0.8)
        assert np.all(np.linalg.norm(pos[:, :2] - GOAL[:2], axis=1) >= 0.8)


def test_the_keepout_follows_the_jittered_spawn_not_the_origin():
    e, _ = _env()
    e._initial_pos = np.array([2.5, -2.5, 0.5])
    near_origin = 0
    for seed in range(40):
        e.reset(seed=seed)
        assert np.all(np.linalg.norm(e._obs_positions[:, :2] - [2.5, -2.5], axis=1) >= 0.8)
        near_origin += int(np.any(np.linalg.norm(e._obs_positions[:, :2], axis=1) < 0.8))
    assert near_origin > 0          # the origin is NOT kept clear when the spawn is elsewhere


def test_the_keepout_around_the_goal_is_0_8_m_when_the_goal_is_reachable():
    """The real goal (4, 4.5) lies outside the +-3 draw range, so its keep-out never bites there; move the goal
    onto the field (instance attribute) to prove the rule is in the class."""
    e, _ = _env()
    e._initial_pos = np.array([2.5, -2.5, 0.5])
    e.GOAL = np.array([0.0, 0.0, 3.0])
    dmin = 9.0
    for seed in range(60):
        e.reset(seed=seed)
        dmin = min(dmin, float(np.linalg.norm(e._obs_positions[:, :2], axis=1).min()))
    assert dmin >= 0.8
    e2, _ = _env()
    e2._initial_pos = np.array([2.5, -2.5, 0.5])
    e2.GOAL = np.array([0.0, 0.0, 3.0])
    e2.OBS_XY_RANGE = (-0.85, 0.85)         # a window that straddles the 0.8 radius: some draws are rejected, some kept
    kept = []
    for seed in range(60):
        e2.reset(seed=seed)
        kept += list(np.linalg.norm(e2._obs_positions[:, :2], axis=1)[np.linalg.norm(e2._obs_positions[:, :2], axis=1) < 99])
    assert kept and min(kept) >= 0.8


def test_field_is_seeded_and_the_stream_keeps_advancing_between_resets():
    def run(seed):
        e, _ = _env()
        a = e.reset(seed=seed) and e._obs_positions.copy()
        b = (e.reset(), e._obs_positions.copy())[1]
        return a, b
    (a1, b1), (a2, b2) = run(7), run(7)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)      # the whole episode sequence replays from one seed
    assert not np.array_equal(a1, b1)                             # a bare reset() continues the stream, not re-seeds
    assert not np.array_equal(a1, run(8)[0])


def test_unplaceable_field_is_padded_with_far_obstacles():
    e, _ = _env()
    e.OBS_XY_RANGE = (0.0, 0.0)             # every candidate sits on the spawn -> all rejected for 500 attempts
    e.reset(seed=0)
    assert np.all(e._obs_positions == [100.0, 100.0, 0.75]) and np.all(e._obs_radii == 0.3)


# ---------------------------------------------------------------- collision
def test_collision_is_the_xy_cylinder_it_latches_and_it_terminates():
    e, c = _fresh()
    _park(e)
    e._obs_positions[0] = [1.2, 0.0, 0.75]
    e._obs_radii[0] = 0.4
    c.kin["pos"] = np.array([1.0, 0.0, 0.5])            # 0.2 m from the axis, radius 0.4 -> inside
    _, _, term, trunc, info = e.step(np.zeros(4))
    assert term and not trunc and info["collision"] is True
    assert info["min_obs_dist"] == pytest.approx(-0.2)
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])            # flown clear: the latch holds
    _, _, term, _, info = e.step(np.zeros(4))
    assert term and info["collision"] is True


@pytest.mark.parametrize("x,hit", [(0.75, False), (0.799, False), (0.801, True), (1.2, True)])
def test_the_surface_is_the_collision_edge_with_no_margin(x, hit):
    """Obstacle axis at x = 1.2, radius 0.4: the surface faces the drone at x = 0.8 (0.799 is outside by 1 mm, 0.801 inside by 1 mm)."""
    e, c = _fresh()
    _park(e)
    e._obs_positions[0] = [1.2, 0.0, 0.75]
    e._obs_radii[0] = 0.4
    c.kin["pos"] = np.array([x, 0.0, 0.5])
    assert e.step(np.zeros(4))[4]["collision"] is hit


def test_the_pillar_is_infinite_in_z():
    e, c = _fresh()
    _park(e)
    e._obs_positions[0] = [1.2, 0.0, 0.75]               # a 1.5 m pillar by its centre height ...
    e._obs_radii[0] = 0.4
    c.kin["pos"] = np.array([1.0, 0.0, 4.5])             # ... still hit at 4.5 m
    assert e.step(np.zeros(4))[2]


def test_the_step_that_collides_pays_the_documented_sum():
    """clip(dist improvement x 10, -30, 30) + near penalty (-2) + collision (-50) + alive (0.05) + time (-0.02)."""
    e, c = _fresh()
    _park(e)
    e._obs_positions[0] = [1.2, 0.0, 0.75]
    e._obs_radii[0] = 0.4
    c.kin["pos"] = np.array([1.0, 0.0, 0.5])
    _, r, *_ = e.step(np.zeros(4))
    d0, d1 = math.sqrt(4.0 ** 2 + 4.5 ** 2 + 2.5 ** 2), math.sqrt(3.0 ** 2 + 4.5 ** 2 + 2.5 ** 2)
    assert r == pytest.approx(min(30.0, max(-30.0, (d0 - d1) * 10.0)) - 2.0 - 50.0 + 0.05 - 0.02)


# ---------------------------------------------------------------- goal and hover
def test_hover_terminates_on_the_30th_step_inside_the_goal_radius_and_pays_the_bonus_once():
    e, c = _fresh()
    _park(e)
    c.kin["pos"] = GOAL.copy()
    rewards, terms = [], []
    for _ in range(30):
        _, r, term, _, info = e.step(np.zeros(4))
        rewards.append(r)
        terms.append(term)
    assert terms[:29] == [False] * 29 and terms[29] is True and info["hover_steps"] == 30
    assert info["goal_reached"] is True and info["collision"] is False
    assert rewards[0] == pytest.approx(30.0 + 100.0 + 0.05 - 0.02)     # clipped shaping + first-arrival bonus
    assert rewards[1] == pytest.approx(0.05 - 0.02)                     # no repeat bonus, no shaping at rest


def test_hover_counter_decays_by_one_outside_the_radius():
    e, c = _fresh()
    _park(e)
    c.kin["pos"] = GOAL.copy()
    for _ in range(3):
        e.step(np.zeros(4))
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    e.step(np.zeros(4))
    assert e.step(np.zeros(4))[4]["hover_steps"] == 1


def test_reset_clears_hover_collision_and_goal_state():
    e, c = _fresh()
    _park(e)
    c.kin["pos"] = GOAL.copy()
    for _ in range(5):
        e.step(np.zeros(4))
    e._obs_positions[0] = [GOAL[0] + 0.1, GOAL[1], 0.75]       # now collide
    e._obs_radii[0] = 0.4
    e.step(np.zeros(4))
    assert e._collision_occurred and e._goal_reached and e.hover_steps > 0
    _, info = e.reset(seed=1)
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    assert info["hover_steps"] == 0 and info["collision"] is False and info["goal_reached"] is False
    _park(e)
    assert not e.step(np.zeros(4))[2]


# ---------------------------------------------------------------- truncation
@pytest.mark.parametrize("pos,want", [((9.0, 0.0, 1.0), True), ((-9.0, 0.0, 1.0), True), ((0.0, 8.5, 1.0), True),
                                      ((0.0, 0.0, 5.2), True), ((0.0, 0.0, 0.04), True),
                                      ((0.0, 0.0, 0.06), False), ((7.9, -7.9, 4.9), False)])
def test_bounds_truncate_with_z_min_0_05(pos, want):
    e, c = _fresh()
    _park(e)
    c.kin["pos"] = np.array(pos)
    assert e.step(np.zeros(4))[3] is want


def test_tilt_rule_is_combined_at_1_2():
    e, c = _fresh()
    for (roll, pitch), want in (((0.9, 0.9), True), ((1.1, 0.0), False), ((0.0, 1.1), False)):
        e.reset(seed=0)
        _park(e)
        c.kin["pos"] = np.array([0.0, 0.0, 1.0])
        c.kin["quat_xyzw"] = _quat_rp(roll, pitch)
        assert e.step(np.zeros(4))[3] is want, (roll, pitch)


def test_time_limit_is_900_steps():
    e, c = _fresh()
    _park(e)
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    for i in range(899):
        _, _, term, trunc, _ = e.step(np.zeros(4))
        assert not term and not trunc, i
    assert e.step(np.zeros(4))[3] is True and e.step_count == 900


# ---------------------------------------------------------------- observation layout (40)
def _field_obs():
    e, c = _fresh()
    _park(e)
    for i, (x, y, r) in enumerate([(1.0, 0.0, 0.4), (0.0, 2.0, 0.3), (-3.0, -3.0, 0.5), (3.0, 3.5, 0.5),
                                   (-2.0, 2.0, 0.3), (2.0, -2.0, 0.6)]):
        e._obs_positions[i] = [x, y, 0.75]
        e._obs_radii[i] = r
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    c.kin["vel"] = np.array([0.6, 0.0, 0.0])
    return e, c


def test_obs_layout_kin_goal_sensor_flight():
    e, c = _field_obs()
    obs = e.step(np.zeros(4))[0]
    assert np.allclose(obs[:12], [0, 0, 0.5, 0, 0, 0, 0.6, 0, 0, 0, 0, 0])
    gd = math.sqrt(4.0 ** 2 + 4.5 ** 2 + 2.5 ** 2)
    assert np.allclose(obs[12:15], np.array([4.0, 4.5, 2.5]) / (gd + 1e-6), atol=1e-6)
    assert obs[15] == pytest.approx(gd / 10.0, abs=1e-6)
    # sensor: nearest five by XY SURFACE distance, ascending: 0.6, 1.7, 2.228, 2.528, 3.743 (obstacle 0,1,5,4,2)
    for slot, (x, y) in enumerate([(1.0, 0.0), (0.0, 2.0), (2.0, -2.0), (-2.0, 2.0), (-3.0, -3.0)]):
        rel = np.array([x, y, 0.75]) - np.array([0.0, 0.0, 0.5])
        d3 = float(np.linalg.norm(rel))
        want = np.append(rel / (d3 + 1e-6), min(d3 / 10.0, 1.0))
        assert np.allclose(obs[16 + 4 * slot:20 + 4 * slot], want, atol=1e-6), slot
    # flight state: nearest surface 0.6 m (>= 0.5 -> not near), speed 0.6/3, min distance 0.6/2
    assert np.allclose(obs[36:40], [0.0, 0.0, 0.2, 0.3], atol=1e-6)


def test_sensor_ranks_by_xy_surface_distance_not_by_centre_distance():
    e, c = _fresh()
    _park(e)
    e._obs_positions[0] = [1.5, 0.0, 0.75]      # big: surface 0.9 m away, centre 1.52 m
    e._obs_radii[0] = 0.6
    e._obs_positions[1] = [0.0, 1.3, 0.75]      # slim: surface 1.0 m away, centre 1.32 m (closer centre, farther surface)
    e._obs_radii[1] = 0.3
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    obs = e.step(np.zeros(4))[0]
    big = np.array([1.5, 0.0, 0.25]) / (np.linalg.norm([1.5, 0.0, 0.25]) + 1e-6)
    slim = np.array([0.0, 1.3, 0.25]) / (np.linalg.norm([0.0, 1.3, 0.25]) + 1e-6)
    assert np.allclose(obs[16:19], big, atol=1e-6) and np.allclose(obs[20:23], slim, atol=1e-6)


def test_near_obstacle_flag_below_half_a_metre():
    e, c = _field_obs()
    c.kin["pos"] = np.array([1.0, 0.7, 0.5])             # 0.7 from the axis of obstacle 0, radius 0.4 -> 0.3
    obs = e.step(np.zeros(4))[0]
    assert obs[36] == 1.0 and obs[39] == pytest.approx(0.15, abs=1e-6)


def test_padded_sensor_slots_are_far_obstacles_not_zeros():
    e, c = _fresh()
    _park(e)
    obs = e.step(np.zeros(4))[0]
    assert obs.shape == (40,) and np.all(np.isfinite(obs)) and obs[36] == 0.0 and obs[39] == 1.0


# ---------------------------------------------------------------- what the hub reads
def test_hub_attributes_and_harmonized_wrapper_agree_with_the_field():
    """HarmonizedReward on the real S5 class: the Avoid clearance it logs is the XY surface distance to the field."""
    import ablation_train as at
    e, c = _env()
    assert np.allclose(at.active_goal(e, "pas", "S5"), GOAL)
    w = at.HarmonizedReward(e, "pas", "S5", reward_mode="dnorm")
    w.reset(seed=3)
    _, _, _, _, info = w.step(np.zeros(4))
    p = np.array(c.kin["pos"])
    want = float((np.linalg.norm(e._obs_positions[:, :2] - p[:2], axis=1) - e._obs_radii).min())
    assert info["harm_clearance"] == pytest.approx(want)
    assert at.min_clearance(p, e, "pas", "S5") == pytest.approx(want)
    assert "S5" in at.AVOID_SCENARIOS
