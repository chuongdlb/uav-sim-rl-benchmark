"""pas S6 (obstacle gate racing): the surface the hub, the evaluator and the validator rely on, pinned by LITERALS read
off the deployed v6 CrazyFlow file (host_A ~/uav_v6/crazyflow_envs/obstacle_gate_racing.py, md5 0606fdb5...). Nothing
here recomputes an expected value from the module under test. Scripted FakeClient, no ProjectAirSim install.

The things the survey flagged as silent-transcription risks are pinned by name: radius U(0.2, 0.4) (not 0.3), gate
thickness 0.25 (not S4's 0.2), the counter is `current_gate` (not `current_target_gate`), no wrong-order penalty
(S4 has one), the 1.0 m keep-out around the spawn AND every gate, and `_collision_occurred` ending the episode.
"""
import importlib
import math
import sys

import numpy as np
import pytest

from test_pas_v6 import FakeClient, ROOT, _quat_rp   # noqa: F401  (test_pas_v6 puts ROOT and training/common on sys.path)

GATES = [(1.2, 1.0, 0.5), (-1.5, 3.2, 0.5), (1.8, 5.8, 0.5), (-2.0, 8.5, 0.5)]


@pytest.fixture(autouse=True)
def _s6_modules():
    globals()["ogr"] = importlib.import_module("projectairsim_envs.obstacle_gate_racing")
    yield
    for k in [k for k in sys.modules if k == "projectairsim_envs" or k.startswith("projectairsim_envs.")]:
        del sys.modules[k]


def _fresh(seed=0):
    c = FakeClient()
    e = ogr.ObstacleGateRacingEnv(client=c)
    e.reset(seed=seed)
    return e, c


def _park(e):
    e._obs_positions[:] = [100.0, 100.0, 0.5]
    e._obs_radii[:] = 0.2


def _clear(seed=0):
    e, c = _fresh(seed)
    _park(e)
    return e, c


def _step(e, c, x, y, z=0.5):
    c.kin["pos"] = np.array([x, y, z])
    return e.step(np.zeros(4))


# ---------------------------------------------------------------- constants, spaces, hub attributes
def test_literal_pins():
    C = ogr.ObstacleGateRacingEnv
    assert C.EPISODE_LEN_SEC == 30.0 and [tuple(g) for g in C.GATE_POSITIONS] == GATES
    assert (C.GATE_PASS_RADIUS, C.GATE_WIDTH, C.GATE_DEPTH) == (0.6, 1.2, 0.5)
    assert C.N_OBS == 15 and (C.OBS_RADIUS_MIN, C.OBS_RADIUS_MAX) == (0.2, 0.4) and C.OBS_XY_RANGE == (-4.0, 4.0)
    assert C.N_OBS_IN_SENSOR == 3 and (C.DIST_SCALE, C.VEL_SCALE, C.TIME_SCALE_MAX) == (12.0, 3.0, 30.0)
    assert (C.DIST_REWARD_SCALE, C.VEL_ALIGN_SCALE) == (5.0, 2.0)
    assert (C.GATE_PASS_REWARD, C.SEQUENTIAL_BONUS, C.COMPLETION_BONUS, C.COLLISION_PENALTY) == (50.0, 30.0, 200.0, -50.0)
    assert (C.NEAR_OBS_PENALTY, C.NEAR_THRESHOLD, C.TIME_PENALTY, C.ALIVE_REWARD) == (-1.0, 0.4, -0.02, 0.05)
    assert (C.XY_BOUND, C.Y_MAX, C.Z_MIN, C.Z_MAX, C.MAX_TILT) == (6.0, 12.0, 0.05, 3.0, 1.2)
    assert (C.GATE_WIDTH_HALF, C.GATE_HEIGHT_HALF, C.GATE_THICKNESS_HALF) == (0.6, 0.6, 0.25)


def test_spaces_horizon_and_hub_attributes():
    e, c = _fresh()
    assert e.observation_space.shape == (48,) and e.action_space.shape == (4,)
    assert e._max_episode_steps == 900                       # 30 s x 30 Hz
    obs, info = e.reset(seed=1)
    assert obs.shape == (48,) and obs.dtype == np.float32
    assert set(info) == {"gates_passed", "current_gate", "gate_dist", "min_obs_dist", "collision", "completed"}
    assert not hasattr(e, "current_target_gate")             # S6 names its counter current_gate
    assert [tuple(g) for g in e.gate_positions] == GATES and e.current_gate == 0
    assert e._obs_positions.shape == (15, 3) and e._obs_radii.shape == (15,) and e._collision_occurred is False
    assert not hasattr(e, "RANDOM_START_GATE_PROB")


# ---------------------------------------------------------------- the obstacle field
def test_field_draw_rules_hold_over_many_resets():
    e, _ = _fresh()
    for seed in range(25):
        e.reset(seed=seed)
        pos, rad = e._obs_positions, e._obs_radii
        assert np.all(pos[:, 2] == 0.5) and np.all((rad >= 0.2) & (rad <= 0.4))       # r in U(0.2, 0.4), not 0.3
        assert np.all(np.abs(pos[:, 0]) <= 4.0) and np.all((pos[:, 1] >= -1.0) & (pos[:, 1] <= 10.0))
        forbidden = [e._initial_pos] + [np.array(g) for g in GATES]
        for f in forbidden:
            assert np.all(np.linalg.norm(pos[:, :2] - f[:2], axis=1) >= 1.0)


def test_the_draw_ranges_bind_at_both_ends():
    """A narrower range would still satisfy the bounds test above; the ranges must actually be used."""
    e, _ = _fresh()
    xs, ys, rs = [], [], []
    for seed in range(60):
        e.reset(seed=seed)
        xs += list(e._obs_positions[:, 0])
        ys += list(e._obs_positions[:, 1])
        rs += list(e._obs_radii)
    assert min(xs) < -3.7 and max(xs) > 3.7 and min(ys) < -0.7 and max(ys) > 9.7 and min(rs) < 0.22 and max(rs) > 0.38


def test_the_keepout_covers_the_gates_not_only_the_spawn():
    """Without the gate keep-out some obstacle would land within 1 m of a gate centre over enough resets."""
    e, _ = _fresh()
    dmin = 9.0
    for seed in range(60):
        e.reset(seed=seed)
        for g in GATES:
            dmin = min(dmin, float(np.linalg.norm(e._obs_positions[:, :2] - np.array(g[:2]), axis=1).min()))
    assert dmin >= 1.0
    assert dmin < 1.6        # the bound binds: obstacles do get that close, so a missing keep-out would show


def test_the_keepout_follows_the_jittered_spawn():
    e, _ = _fresh()
    e._initial_pos = np.array([3.0, 2.0, 0.5])
    near_origin = 0
    for seed in range(60):
        e.reset(seed=seed)
        assert np.all(np.linalg.norm(e._obs_positions[:, :2] - [3.0, 2.0], axis=1) >= 1.0)
        near_origin += int(np.any(np.linalg.norm(e._obs_positions[:, :2], axis=1) < 1.0))
    assert near_origin > 0


def test_field_is_seeded_and_the_stream_keeps_advancing_between_resets():
    def run(seed):
        e, _ = _fresh(seed)
        a = e._obs_positions.copy()
        e.reset()
        return a, e._obs_positions.copy()
    (a1, b1), (a2, b2) = run(7), run(7)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2) and not np.array_equal(a1, b1)
    assert not np.array_equal(a1, run(8)[0])


def test_unplaceable_field_is_padded_with_far_obstacles_of_radius_0_2():
    e, _ = _fresh()
    e.OBS_XY_RANGE = (0.0, 0.0)
    e.GATE_POSITIONS = [np.array([0.0, float(y), 0.5]) for y in range(-1, 11)]      # a gate every metre along x = 0
    e.reset(seed=0)
    assert np.all(e._obs_positions == [100.0, 100.0, 0.5]) and np.all(e._obs_radii == 0.2)


# ---------------------------------------------------------------- reward and gate logic
def test_first_step_reward_with_nothing_to_hit_is_alive_plus_time():
    e, c = _clear()
    _, r, term, trunc, _ = e.step(np.zeros(4))
    assert r == pytest.approx(0.05 - 0.02) and not term and not trunc


@pytest.mark.parametrize("prev,cur,want,why", [
    ((1.2, 0.7), (1.2, 1.3), 1, "fast crossing inside the window"),
    ((1.2, 0.95), (1.2, 1.01), 1, "slow crossing"),
    ((1.2, 0.7), (1.2, 0.99), 0, "stops short"),
    ((1.2, 1.3), (1.2, 0.7), 0, "wrong direction"),
    ((1.2, 0.7), (1.81, 1.3), 0, "x outside"),
    ((1.2, 0.7), (1.79, 1.3), 1, "x inside"),
])
def test_gate_window(prev, cur, want, why):
    e, c = _clear()
    _step(e, c, *prev)
    _step(e, c, *cur)
    assert e.gates_passed == want, why


@pytest.mark.parametrize("z,want", [(1.09, 1), (1.11, 0)])
def test_gate_window_in_z(z, want):
    e, c = _clear()
    _step(e, c, 1.2, 0.7, 0.6)
    _step(e, c, 1.2, 1.3, z)
    assert e.gates_passed == want


def test_the_first_step_cannot_pass_a_gate():
    e, c = _clear()
    _step(e, c, 1.2, 1.3)
    assert e.gates_passed == 0


def test_a_pass_pays_exactly_50_plus_30_and_the_last_adds_200():
    e, c = _clear()
    rewards = []
    for i, (gx, gy, gz) in enumerate(GATES):
        _step(e, c, gx, gy - 0.3)
        _, r, term, trunc, info = _step(e, c, gx, gy + 0.3)
        rewards.append(r)
        assert info["gates_passed"] == i + 1 and info["current_gate"] == i + 1
        assert term is (i == 3) and not trunc
    assert rewards[:3] == [pytest.approx(80.03)] * 3 and rewards[3] == pytest.approx(280.03)
    assert info["completed"] is True


def test_a_wrong_order_pass_pays_50_flat_and_consumes_the_gate_with_no_penalty():
    """S4 has a -10 wrong-order penalty; S6 does not. The gate is flagged and never counts again."""
    e, c = _clear()
    _step(e, c, -1.5, 2.9)
    _, r, *_ = _step(e, c, -1.5, 3.5)
    assert e.gates_passed == 0 and e.current_gate == 0 and e.gates_passed_flags == [False, True, False, False]
    d_prev, d_now = math.sqrt(2.7 ** 2 + 2.1 ** 2), math.sqrt(2.7 ** 2 + 2.5 ** 2)
    # distance to gate 0: step 1 moved from the spawn (1.562 m) to (-1.5, 2.9) ; step 2 to (-1.5, 3.5)
    d1 = math.sqrt((1.2 + 1.5) ** 2 + (1.0 - 2.9) ** 2)
    d2 = math.sqrt((1.2 + 1.5) ** 2 + (1.0 - 3.5) ** 2)
    assert r == pytest.approx(max(-3.0, min(3.0, d1 - d2)) * 5.0 + 50.0 + 0.03)


# ---------------------------------------------------------------- obstacles
@pytest.mark.parametrize("x,hit", [(0.64, False), (0.699, False), (0.701, True), (1.0, True)])
def test_the_surface_is_the_collision_edge_with_no_margin(x, hit):
    """Obstacle axis at (1.0, 0), radius 0.3: the surface faces the drone at x = 0.7."""
    e, c = _clear()
    e._obs_positions[0] = [1.0, 0.0, 0.5]
    e._obs_radii[0] = 0.3
    c.kin["pos"] = np.array([x, 0.0, 0.5])
    assert e.step(np.zeros(4))[4]["collision"] is hit


def test_collision_latches_terminates_and_pays_the_documented_sum():
    e, c = _clear()
    e._obs_positions[0] = [0.1, 0.0, 0.5]
    e._obs_radii[0] = 0.3                                    # the spawn itself is inside
    _, r, term, trunc, info = e.step(np.zeros(4))
    assert term and not trunc and info["collision"] is True and info["min_obs_dist"] == pytest.approx(-0.2)
    assert r == pytest.approx(0.0 - 1.0 - 50.0 + 0.03)       # no shaping at rest, near (-1), collision (-50), alive+time
    c.kin["pos"] = np.array([0.0, 0.0, 1.0])
    e._obs_positions[0] = [100.0, 100.0, 0.5]
    assert e.step(np.zeros(4))[2]                            # the latch holds


def test_the_pillar_is_infinite_in_z():
    e, c = _clear()
    e._obs_positions[0] = [1.0, 0.0, 0.5]
    e._obs_radii[0] = 0.3
    c.kin["pos"] = np.array([1.0, 0.0, 2.8])
    assert e.step(np.zeros(4))[2]


def test_near_penalty_is_minus_1_inside_0_4_of_the_surface():
    e, c = _clear()
    e._obs_positions[0] = [1.0, 0.0, 0.5]
    e._obs_radii[0] = 0.3
    c.kin["pos"] = np.array([0.35, 0.0, 0.5])               # surface distance 0.35 < 0.4
    near = e.step(np.zeros(4))[1]
    e2, c2 = _clear()
    e2._obs_positions[0] = [1.0, 0.0, 0.5]
    e2._obs_radii[0] = 0.3
    c2.kin["pos"] = np.array([0.25, 0.0, 0.5])              # surface distance 0.45 >= 0.4
    far = e2.step(np.zeros(4))[1]
    d0 = math.sqrt(1.2 ** 2 + 1.0 ** 2)

    def shaping(x):
        return max(-3.0, min(3.0, d0 - math.sqrt((1.2 - x) ** 2 + 1.0 ** 2))) * 5.0
    assert near == pytest.approx(shaping(0.35) - 1.0 + 0.03) and far == pytest.approx(shaping(0.25) + 0.03)


def test_reset_clears_the_course_and_collision_state_and_redraws_the_field():
    e, c = _clear()
    e._obs_positions[0] = [0.1, 0.0, 0.5]
    e._obs_radii[0] = 0.3
    e.step(np.zeros(4))
    assert e._collision_occurred
    before = e._obs_positions.copy()
    _, info = e.reset(seed=3)
    assert info["collision"] is False and info["gates_passed"] == 0 and e._prev_pos is None
    assert e._collision_occurred is False and not np.array_equal(before, e._obs_positions)


def test_reset_clears_the_gate_flags_so_a_gate_can_be_passed_again():
    e, c = _clear()
    _step(e, c, 1.2, 0.7)
    _step(e, c, 1.2, 1.3)
    assert e.gates_passed == 1 and e.gates_passed_flags[0]
    e.reset(seed=0)
    _park(e)
    assert e.gates_passed_flags == [False] * 4
    _step(e, c, 1.2, 0.7)
    _step(e, c, 1.2, 1.3)
    assert e.gates_passed == 1


# ---------------------------------------------------------------- truncation
@pytest.mark.parametrize("pos,want", [((6.1, 1.0, 0.5), True), ((5.9, 1.0, 0.5), False), ((0.0, -2.1, 0.5), True),
                                      ((0.0, 12.1, 0.5), True), ((0.0, 1.0, 3.1), True), ((0.0, 1.0, 2.9), False),
                                      ((0.0, 1.0, 0.04), True), ((7.0, 1.0, 0.5), True)])
def test_bounds_are_the_s6_box(pos, want):
    e, c = _clear()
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
    e, c = _clear()
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    for i in range(899):
        _, _, term, trunc, _ = e.step(np.zeros(4))
        assert not term and not trunc, i
    assert e.step(np.zeros(4))[3] is True and e.step_count == 900


# ---------------------------------------------------------------- observation layout (48)
def test_obs_layout_kin_gates_progress_obstacles():
    e, c = _clear()
    for i, (x, y, r) in enumerate([(0.8, 0.0, 0.3), (0.0, 1.5, 0.2), (-2.0, 0.0, 0.4), (0.0, -1.0, 0.25)]):
        e._obs_positions[i] = [x, y, 0.5]
        e._obs_radii[i] = r
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    c.kin["vel"] = np.array([0.0, 1.2, 0.0])
    obs = e.step(np.zeros(4))[0]
    assert np.allclose(obs[:12], [0, 0, 0.5, 0, 0, 0, 0, 1.2, 0, 0, 0, 0])
    rel = np.array([1.2, 1.0, 0.0])
    d = float(np.linalg.norm(rel))
    assert np.allclose(obs[12:15], rel / 12.000001, atol=1e-6) and obs[15] == pytest.approx(d / 12.0, abs=1e-6)
    assert np.allclose(obs[16:19], rel / (d + 1e-6), atol=1e-6)
    assert obs[19] == pytest.approx(float(np.dot(rel / (d + 1e-6), [0, 1, 0])), abs=1e-6)         # velocity alignment
    assert np.allclose(obs[20:23], 0.0)                                                            # pass_zone is zeros
    assert np.allclose(obs[23:25], [0.6, 0.25])                                                    # half width, half depth
    nrel = np.array([-1.5, 3.2, 0.0])
    nd = float(np.linalg.norm(nrel))
    assert np.allclose(obs[25:28], nrel / 12.000001, atol=1e-6) and obs[28] == pytest.approx(nd / 12.0, abs=1e-6)
    assert np.allclose(obs[29:32], nrel / (nd + 1e-6), atol=1e-6)
    assert obs[32] == 0.0 and obs[33] == pytest.approx(1 / 900, abs=1e-6)       # nothing passed; step_count is 1 when this obs is built
    # top-3 by XY SURFACE distance: (0.8, 0) r .3 -> 0.5 ; (0, -1) r .25 -> 0.75 ; (0, 1.5) r .2 -> 1.3 ; (-2, 0) r .4 -> 1.6
    order = [(0.8, 0.0, 0.3), (0.0, -1.0, 0.25), (0.0, 1.5, 0.2)]
    for slot, (x, y, r) in enumerate(order):
        rr = np.array([x, y, 0.5]) - np.array([0.0, 0.0, 0.5])
        d3 = float(np.linalg.norm(rr))
        want = np.append(rr / (d3 + 1e-6), min(d3 / 12.0, 1.0))
        assert np.allclose(obs[34 + 4 * slot:38 + 4 * slot], want, atol=1e-6), slot
    assert obs[46] == pytest.approx(0.5 / 2.0, abs=1e-6) and obs[47] == 0.0         # min surface 0.5 >= 0.4: not near


def test_sensor_ranks_by_xy_surface_distance_not_by_centre_distance():
    e, c = _clear()
    e._obs_positions[0] = [1.4, 0.0, 0.5]      # big: surface 1.0 m away, centre 1.4 m
    e._obs_radii[0] = 0.4
    e._obs_positions[1] = [0.0, 1.2, 0.5]      # slim: surface 1.05 m away, centre 1.2 m (nearer centre, farther surface)
    e._obs_radii[1] = 0.15
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    obs = e.step(np.zeros(4))[0]
    assert np.allclose(obs[34:37], [1.0, 0.0, 0.0], atol=1e-5) and np.allclose(obs[38:41], [0.0, 1.0, 0.0], atol=1e-5)


def test_time_norm_and_progress_and_near_flag():
    e, c = _clear()
    e._obs_positions[0] = [0.35, 0.0, 0.5]
    e._obs_radii[0] = 0.2                                      # surface 0.15 from the spawn -> near
    c.kin["pos"] = np.array([0.0, 0.0, 0.5])
    for _ in range(9):
        e.step(np.zeros(4))
    obs = e.step(np.zeros(4))[0]                              # step_count is 10 when the 10th obs is built
    assert obs[33] == pytest.approx(10 / 900, abs=1e-6) and obs[47] == 1.0 and obs[46] == pytest.approx(0.075, abs=1e-6)


# ---------------------------------------------------------------- what the hub reads
def test_hub_reads_the_gates_the_clearance_and_the_collision_latch():
    import ablation_train as at
    e, c = _fresh()
    assert np.allclose(at.active_goal(e, "pas", "S6"), GATES[0])
    gates, k = at.course_targets(e, "pas", "S6")
    assert gates.shape == (4, 3) and np.allclose(gates, GATES) and k == 0
    assert "S6" in at.AVOID_SCENARIOS
    w = at.HarmonizedReward(e, "pas", "S6", reward_mode="dnorm")
    w.reset(seed=3)
    _, _, _, _, info = w.step(np.zeros(4))
    p = np.array(c.kin["pos"])
    want = float((np.linalg.norm(e._obs_positions[:, :2] - p[:2], axis=1) - e._obs_radii).min())
    assert info["harm_clearance"] == pytest.approx(want)
    assert at.course_collided(e, "pas") is False
    e._obs_positions[0] = [p[0] + 0.1, p[1], 0.5]
    e._obs_radii[0] = 0.3
    e.step(np.zeros(4))
    assert at.course_collided(e, "pas") is True


def test_course_wrapper_runs_on_the_real_class_with_the_900_step_horizon():
    import ablation_train as at
    e, c = _fresh()
    w = at.HarmonizedReward(e, "pas", "S6", reward_mode="course")
    w.reset(seed=0)
    _, _, _, _, info = w.step(np.zeros(4))
    assert "harm_course_terms" in info and info["harm_T"] == 900
