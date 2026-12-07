"""pas S7 (maze navigation): the surface the hub, the evaluator and the validator rely on, pinned by LITERALS read off the
deployed v6 CrazyFlow file (host_A ~/uav_v6/crazyflow_envs/maze_navigation.py, md5 de8585a5...). Nothing here recomputes an
expected value from the module under test. Scripted FakeClient, no ProjectAirSim install.

The class the hub builds for S7 is MazeNavigationV5Env: collision does NOT end the episode, only the 5th checkpoint does
(the base MazeNavigationEnv ends on contact). Porting or building the wrong one flips every S7 outcome; both are pinned.
"""
import importlib
import math
import sys

import numpy as np
import pytest

from test_pas_v6 import FakeClient, ROOT, _quat_rp   # noqa: F401  (test_pas_v6 puts ROOT and training/common on sys.path)

CPS = [(2.0, 2.5, 1.5), (-1.5, 4.5, 2.0), (2.5, 6.5, 1.0), (-1.0, 8.5, 2.5), (1.5, 10.5, 1.5)]
TABLE = ([(0.5, 1.5, 0.3), (-0.8, 2.0, 0.3), (1.8, 3.5, 0.3), (-1.8, 3.0, 0.3), (0.3, 5.0, 0.3), (-0.5, 5.5, 0.3),
          (2.0, 7.0, 0.3), (-2.0, 7.5, 0.3), (0.8, 9.0, 0.3), (-0.8, 9.5, 0.3), (1.5, 11.0, 0.3), (-1.5, 11.5, 0.3)],
         [(1.2, 2.0, 0.4), (-1.2, 3.5, 0.4), (2.2, 4.5, 0.4), (-2.2, 5.0, 0.4), (0.8, 6.5, 0.4), (-0.8, 7.0, 0.4),
          (1.8, 8.0, 0.4), (-1.8, 8.5, 0.4)],
         [(0.5, 3.0, 0.2), (-0.5, 4.0, 0.2), (1.5, 5.5, 0.2), (-1.5, 6.0, 0.2), (0.3, 7.5, 0.2), (-0.3, 8.0, 0.2),
          (1.0, 9.5, 0.2), (-1.0, 10.0, 0.2)])


@pytest.fixture(autouse=True)
def _s7_modules():
    globals()["mz"] = importlib.import_module("projectairsim_envs.maze_navigation")
    yield
    for k in [k for k in sys.modules if k == "projectairsim_envs" or k.startswith("projectairsim_envs.")]:
        del sys.modules[k]


def _fresh(seed=0, cls=None):
    c = FakeClient()
    e = (cls or mz.MazeNavigationV5Env)(client=c)
    e.reset(seed=seed)
    return e, c


def _field(e, rows):
    """Replace the maze by custom rows (x, y, r, type); mirrors _build_obstacles' arrays exactly."""
    e._obs_xy = np.array([[r[0], r[1]] for r in rows], dtype=float)
    e._obs_radii = np.array([r[2] for r in rows], dtype=float)
    e._obs_types = [r[3] for r in rows]
    z = {"tall": 2.0, "stump": 0.6, "hanging": 3.5}
    e._obs_positions = np.column_stack([e._obs_xy, [z[r[3]] for r in rows]])


def _clear(e):
    _field(e, [(100.0, 100.0, 0.3, "tall")])


def _step(e, c, x, y, z):
    c.kin["pos"] = np.array([x, y, z])
    return e.step(np.zeros(4))


# ---------------------------------------------------------------- constants, spaces, the fixed maze
def test_literal_pins():
    C = mz.MazeNavigationEnv
    assert C.EPISODE_LEN_SEC == 35.0 and [tuple(p) for p in C.CHECKPOINT_POSITIONS] == CPS and C.CHECKPOINT_RADIUS == 0.6
    assert (C.N_OBS_IN_SENSOR, C.N_DIRECTIONS, C.DIR_MAX_RANGE, C.DIST_SCALE, C.VEL_SCALE) == (5, 8, 3.0, 12.0, 3.0)
    assert (C.CHECKPOINT_REWARD, C.COMPLETION_BONUS, C.COLLISION_PENALTY, C.NEAR_PENALTY) == (30.0, 100.0, -50.0, -1.0)
    assert (C.NEAR_THRESHOLD, C.ALIVE_REWARD, C.TIME_PENALTY, C.DIST_SHAPING_SCALE) == (0.5, 0.0, -0.02, 3.0)
    assert (C.XY_BOUND, C.Y_MAX, C.Z_MIN, C.Z_MAX, C.MAX_TILT) == (6.0, 14.0, 0.05, 5.0, 1.2)


def test_the_hub_builds_the_v5_class_and_it_differs_from_the_base_only_in_termination():
    import ablation_train as at
    assert at.PAS_CLASSES["S7"] == "MazeNavigationV5Env" and at.PAS_MODULES["S7"] == "maze_navigation"
    assert mz.MazeNavigationV5Env.__mro__[1] is mz.MazeNavigationEnv
    own = {k for k in vars(mz.MazeNavigationV5Env) if not k.startswith("__")}
    assert own == {"_compute_terminated"}


def test_the_28_obstacles_are_the_deployed_table_in_order():
    e, _ = _fresh()
    want = ([(x, y, r, "tall") for x, y, r in TABLE[0]] + [(x, y, r, "stump") for x, y, r in TABLE[1]]
            + [(x, y, r, "hanging") for x, y, r in TABLE[2]])
    assert len(want) == 28 and e._obs_xy.shape == (28, 2) and e._obs_positions.shape == (28, 3)
    assert [(float(a), float(b), float(r), t) for (a, b), r, t in zip(e._obs_xy, e._obs_radii, e._obs_types)] == want
    assert np.allclose(e._obs_positions[:, 2], [2.0] * 12 + [0.6] * 8 + [3.5] * 8)


def test_spaces_horizon_and_reset_info():
    e, c = _fresh()
    assert e.observation_space.shape == (50,) and e.action_space.shape == (4,)
    assert e._max_episode_steps == 1050                      # 35 s x 30 Hz
    obs, info = e.reset(seed=1)
    assert obs.shape == (50,) and obs.dtype == np.float32
    assert set(info) == {"checkpoints_reached", "current_cp", "cp_dist", "min_obs_dist", "collision", "completed"}


# ---------------------------------------------------------------- which obstacle is solid at which altitude
@pytest.mark.parametrize("kind,z,solid", [("tall", 0.2, True), ("tall", 4.0, True), ("stump", 1.19, True),
                                          ("stump", 1.2, False), ("stump", 2.0, False), ("hanging", 2.5, False),
                                          ("hanging", 2.51, True), ("hanging", 1.0, False)])
def test_solid_band_by_altitude(kind, z, solid):
    e, c = _fresh()
    _field(e, [(1.0, 0.0, 0.3, kind)])
    _, _, term, trunc, info = _step(e, c, 1.0, 0.0, z)
    assert info["collision"] is solid


def test_collision_is_the_xy_surface_with_no_margin():
    e, c = _fresh()
    _field(e, [(1.0, 0.0, 0.3, "tall")])
    assert _step(e, c, 0.69, 0.0, 1.0)[4]["collision"] is False
    e2, c2 = _fresh()
    _field(e2, [(1.0, 0.0, 0.3, "tall")])
    assert _step(e2, c2, 0.71, 0.0, 1.0)[4]["collision"] is True


# ---------------------------------------------------------------- V5: collision does not end the episode
def test_v5_collision_pays_minus_50_latches_and_does_not_terminate():
    e, c = _fresh()
    _field(e, [(0.0, 0.0, 0.3, "tall")])
    d0 = math.sqrt(2.0 ** 2 + 2.5 ** 2 + 1.0 ** 2)             # [0, 0, 0.5] to checkpoint 0
    _, r, term, trunc, info = _step(e, c, 0.0, 0.0, 0.5)
    assert not term and not trunc and info["collision"] is True
    assert r == pytest.approx((d0 - d0) * 3.0 - 1.0 - 50.0 - 0.02)           # no shaping at rest, near, collision, time
    _, r2, term2, _, info2 = _step(e, c, 0.0, 0.0, 0.5)
    assert not term2 and info2["collision"] is True and r2 == pytest.approx(-51.02)          # still inside: paid again


def test_the_base_class_would_have_terminated_on_contact():
    e, c = _fresh(cls=mz.MazeNavigationEnv)
    _field(e, [(0.0, 0.0, 0.3, "tall")])
    assert _step(e, c, 0.0, 0.0, 0.5)[2] is True


def test_the_latch_survives_leaving_the_obstacle():
    e, c = _fresh()
    _field(e, [(0.0, 0.0, 0.3, "tall")])
    _step(e, c, 0.0, 0.0, 0.5)
    assert _step(e, c, 3.0, 0.0, 2.0)[4]["collision"] is True


# ---------------------------------------------------------------- checkpoints
def test_the_first_distance_baseline_is_the_hard_coded_origin_not_the_jittered_spawn():
    e, c = _fresh()
    e._initial_pos = np.array([0.3, -0.2, 0.55])
    e.reset(seed=3)
    assert e._prev_cp_dist == pytest.approx(math.sqrt(2.0 ** 2 + 2.5 ** 2 + 1.0 ** 2))


def test_a_checkpoint_is_reached_inside_0_6_in_3d_and_pays_30_without_alive_reward():
    e, c = _fresh()
    _clear(e)
    _, r, term, _, info = _step(e, c, 2.0, 2.5, 1.5)               # on checkpoint 0
    d0 = math.sqrt(2.0 ** 2 + 2.5 ** 2 + 1.0 ** 2)
    assert info["checkpoints_reached"] == 1 and info["current_cp"] == 1 and not term
    assert r == pytest.approx((d0 - 0.0) * 3.0 + 30.0 - 0.02)
    e2, c2 = _fresh()
    _clear(e2)
    assert _step(e2, c2, 2.0, 2.5, 1.5 - 0.61)[4]["checkpoints_reached"] == 0          # 0.61 away in z only
    e3, c3 = _fresh()
    _clear(e3)
    assert _step(e3, c3, 2.0, 2.5, 1.5 - 0.59)[4]["checkpoints_reached"] == 1


def test_five_checkpoints_in_order_terminate_and_the_last_adds_100():
    e, c = _fresh()
    _clear(e)
    rewards = []
    for i, (x, y, z) in enumerate(CPS):
        _, r, term, trunc, info = _step(e, c, x, y, z)
        rewards.append(r)
        assert info["checkpoints_reached"] == i + 1 and term is (i == 4) and not trunc
    assert info["completed"] is True
    assert all(r > 29.0 for r in rewards[:4]) and rewards[4] > 129.0
    assert rewards[4] > rewards[3] + 80.0                                     # the completion bonus (100) lands on the 5th


def test_skipping_ahead_does_not_count():
    e, c = _fresh()
    _clear(e)
    assert _step(e, c, *CPS[2])[4]["checkpoints_reached"] == 0               # checkpoint 2 first: not the current one


def test_reset_clears_the_course_and_collision():
    e, c = _fresh()
    _field(e, [(2.0, 2.5, 0.3, "tall")])
    _step(e, c, 2.0, 2.5, 1.5)
    assert e._collision_occurred and e.checkpoints_reached == 1
    _, info = e.reset(seed=2)
    assert info["checkpoints_reached"] == 0 and info["collision"] is False and e.cp_reached_flags == [False] * 5


# ---------------------------------------------------------------- truncation
@pytest.mark.parametrize("pos,want", [((6.1, 5.0, 1.0), True), ((5.9, 5.0, 1.0), False), ((0.0, -1.1, 1.0), True),
                                      ((0.0, -0.9, 1.0), False), ((0.0, 14.1, 1.0), True), ((0.0, 13.9, 1.0), False),
                                      ((0.0, 5.0, 5.1), True), ((0.0, 5.0, 4.9), False), ((0.0, 5.0, 0.04), True)])
def test_bounds_are_the_s7_box(pos, want):
    e, c = _fresh()
    _clear(e)
    assert _step(e, c, *pos)[3] is want


def test_tilt_rule_is_combined_at_1_2():
    e, c = _fresh()
    for (roll, pitch), want in (((0.9, 0.9), True), ((1.1, 0.0), False), ((0.0, 1.1), False)):
        e.reset(seed=0)
        _clear(e)
        c.kin["pos"] = np.array([0.0, 5.0, 1.0])
        c.kin["quat_xyzw"] = _quat_rp(roll, pitch)
        assert e.step(np.zeros(4))[3] is want, (roll, pitch)


def test_time_limit_is_1050_steps():
    e, c = _fresh()
    _clear(e)
    c.kin["pos"] = np.array([0.0, 5.0, 1.0])
    for i in range(1049):
        _, _, term, trunc, _ = e.step(np.zeros(4))
        assert not term and not trunc, i
    assert e.step(np.zeros(4))[3] is True and e.step_count == 1050


# ---------------------------------------------------------------- observation layout (50)
def test_obs_kin_checkpoint_sensor_and_flight_scalars():
    e, c = _fresh()
    _clear(e)
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    c.kin["vel"] = np.array([0.9, 0.0, 0.0])
    c.kin["ang_vel"] = np.array([0.0, 0.0, math.pi])
    obs = e.step(np.zeros(4))[0]
    rel = np.array([2.0, 2.5, 0.5])
    d = float(np.linalg.norm(rel))
    assert np.allclose(obs[:12], [0, 0, 1, 0, 0, 0, 0.9, 0, 0, 0, 0, math.pi], atol=1e-6)
    assert np.allclose(obs[12:15], rel / (d + 1e-6), atol=1e-6) and obs[15] == pytest.approx(d / 12.0, abs=1e-6)
    assert obs[16] == 0.0 and obs[17] == pytest.approx(1 / 1050, abs=1e-6)
    assert obs[38] == pytest.approx(0.9 / 3.0, abs=1e-6) and obs[39] == pytest.approx(0.5, abs=1e-6)
    assert obs[48] == 0.0 and obs[49] == 0.0                              # not near an obstacle, not within 0.8 of the checkpoint


def test_near_checkpoint_flag_inside_0_8():
    e, c = _fresh()
    _clear(e)
    assert _step(e, c, 2.0, 2.5, 0.8)[0][49] == 1.0                      # 0.7 away, not yet reached (0.7 > 0.6)


def test_progress_reads_checkpoints_reached_over_five():
    e, c = _fresh()
    _clear(e)
    _step(e, c, *CPS[0])
    assert e.step(np.zeros(4))[0][16] == pytest.approx(0.2, abs=1e-6)


def test_obstacle_sensor_lists_the_five_nearest_active_by_surface_distance_with_mid_height_positions():
    e, c = _fresh()
    rows = [(1.0, 0.0, 0.3, "tall"), (0.0, 2.0, 0.4, "tall"), (3.0, 0.0, 0.3, "tall"), (0.0, -2.5, 0.3, "tall"),
            (-3.5, 0.0, 0.3, "tall"), (0.0, 5.0, 0.3, "tall"), (0.5, 0.5, 0.4, "stump"), (0.0, -1.0, 0.2, "hanging")]
    _field(e, rows)
    c.kin["pos"] = np.array([0.0, 0.0, 1.5])                              # stump (z < 1.2) and hanging (z > 2.5) are inactive
    obs = e.step(np.zeros(4))[0]
    order = [0, 1, 3, 2, 4]                                              # surfaces 0.7, 1.6, 2.2, 2.7, 3.2
    for slot, i in enumerate(order):
        x, y, r, t = rows[i]
        rel = np.array([x, y, 2.0]) - np.array([0.0, 0.0, 1.5])
        d3 = float(np.linalg.norm(rel))
        want = np.append(rel / (d3 + 1e-6), min(d3 / 12.0, 1.0))
        assert np.allclose(obs[18 + 4 * slot:22 + 4 * slot], want, atol=1e-6), slot


def test_sensor_ranks_by_surface_distance_not_by_centre_distance_and_pads_missing_slots():
    e, c = _fresh()
    _field(e, [(1.4, 0.0, 0.4, "tall"), (0.0, 1.2, 0.15, "tall")])        # surfaces 1.0 and 1.05; centres 1.4 and 1.2
    c.kin["pos"] = np.array([0.0, 0.0, 2.0])
    obs = e.step(np.zeros(4))[0]
    rel0, rel1 = np.array([1.4, 0.0, 0.0]), np.array([0.0, 1.2, 0.0])
    assert np.allclose(obs[18:21], rel0 / (np.linalg.norm(rel0) + 1e-6), atol=1e-5)          # the big one first
    assert np.allclose(obs[22:25], rel1 / (np.linalg.norm(rel1) + 1e-6), atol=1e-5)
    assert np.allclose(obs[26:38], [0, 0, 0, 1.0] * 3)                                       # three padded slots


def test_directional_clearances_rays_hit_only_active_obstacles_ahead():
    e, c = _fresh()
    _field(e, [(2.0, 0.0, 0.4, "tall"), (0.0, 1.5, 0.3, "tall"), (-1.0, -1.0, 0.2, "tall"), (0.0, -2.0, 0.3, "hanging")])
    c.kin["pos"] = np.array([0.0, 0.0, 1.5])
    obs = e.step(np.zeros(4))[0]
    want = np.ones(8)
    want[0] = (2.0 - 0.4) / 3.0                                            # east (angle 0)
    want[2] = (1.5 - 0.3) / 3.0                                            # north (angle 90 deg)
    want[5] = (math.sqrt(2.0) - 0.2) / 3.0                                 # south-west (angle 225 deg): the rays are E, NE, N, NW, W, SW, S, SE
    assert np.allclose(obs[40:48], want, atol=1e-5)                        # the hanging bar to the south is inactive at z 1.5


def test_a_ray_that_just_misses_and_an_obstacle_behind_the_drone_do_not_count():
    e, c = _fresh()
    # east ray: obstacle 2.0 ahead but 0.35 off the ray with radius 0.3 -> a miss; an obstacle 0.5 BEHIND the drone on the
    # same ray (projection -0.5) -> skipped, not a zero clearance
    _field(e, [(2.0, 0.35, 0.3, "tall"), (-0.5, 0.0, 0.2, "tall")])
    c.kin["pos"] = np.array([0.0, 0.0, 1.5])
    obs = e.step(np.zeros(4))[0]
    assert obs[40] == 1.0                                                  # east: nothing on the ray
    assert obs[44] == pytest.approx((0.5 - 0.2) / 3.0, abs=1e-5)           # west (angle 180 deg): the obstacle IS ahead there


def test_hub_reads_the_checkpoints_the_stratified_clearance_and_the_collision_latch():
    import ablation_train as at
    e, c = _fresh()
    assert np.allclose(at.active_goal(e, "pas", "S7"), CPS[0])
    cps, k = at.course_targets(e, "pas", "S7")
    assert cps.shape == (5, 3) and np.allclose(cps, CPS) and k == 0
    e.current_cp = 9
    assert np.allclose(at.active_goal(e, "pas", "S7"), CPS[4])             # clamps at the last
    assert "S7" in at.AVOID_SCENARIOS and at.course_collided(e, "pas") is False
    _field(e, [(1.0, 0.0, 0.4, "stump")])
    # drone at z 2.0 above a stump: out of band, sqrt(max(h, 0)^2 + dz^2) with h = 1.0 - 0.4, dz = 2.0 - 1.2
    assert at.min_clearance(np.array([0.0, 0.0, 2.0]), e, "pas", "S7") == pytest.approx(math.sqrt(0.6 ** 2 + 0.8 ** 2))
    _field(e, [(1.0, 0.0, 0.3, "hanging")])
    assert at.min_clearance(np.array([0.0, 0.0, 1.5]), e, "pas", "S7") == pytest.approx(math.sqrt(0.7 ** 2 + 1.0 ** 2))
    _field(e, [(1.0, 0.0, 0.3, "tall")])
    assert at.min_clearance(np.array([0.0, 0.0, 1.5]), e, "pas", "S7") == pytest.approx(0.7)
    _step(e, c, 1.0, 0.0, 1.5)
    assert at.course_collided(e, "pas") is True


def test_harmonized_and_course_wrappers_run_on_the_real_class():
    import ablation_train as at
    for mode in ("dnorm", "course"):
        c = FakeClient()
        e = mz.MazeNavigationV5Env(client=c)
        w = at.HarmonizedReward(e, "pas", "S7", reward_mode=mode)
        w.reset(seed=0)
        _, _, _, _, info = w.step(np.zeros(4))
        assert "harm_clearance" in info                                    # S7 is an Avoid scenario
        if mode == "course":
            assert "harm_course_terms" in info and info["harm_T"] == 1050
