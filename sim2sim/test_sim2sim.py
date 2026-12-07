import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim2sim as S

RNG = np.random.default_rng(0)


def test_every_rotor_stack_sends_the_same_action_to_the_same_thrust_fraction():
    for _ in range(200):
        a = RNG.uniform(-1.3, 1.3, 4)                # also outside the box: every map clips first
        u = S.u_of_action(a)
        assert np.allclose(S.thrust_fraction_gpb(a), u, atol=1e-12)
        assert np.allclose(S.thrust_fraction_fm(a), u, atol=1e-12)
        assert np.allclose(S.thrust_fraction_pas(a), u, atol=1e-12)
        assert np.all(np.abs(u) <= S.DC + 1e-12)       # per-rotor thrust stays in [0.2008, 1.7992] x hover


def test_hover_is_zero_action_and_the_band_is_the_contract():
    assert np.allclose(S.u_of_action(np.zeros(4)), 0.0)
    assert np.allclose(S.u_of_action(np.ones(4)), S.DC)
    assert np.allclose(S.u_of_action(-np.ones(4)), -S.DC)


def test_il_matrix_and_arm_r_commands_are_one_linear_map_and_the_inverse_is_exact_and_in_the_box():
    for _ in range(200):
        a = RNG.uniform(-1, 1, 4)
        m = S.il_moment_from_rotor(a)
        assert np.all(np.abs(m) <= 1 + 1e-12)
        assert np.allclose(S.il_rotor_from_moment(*m), a, atol=1e-12)
    # the other way round clamps when |c| + |r| + |p| + |y| leaves the box: the clamp is the only loss, so a pair with an IL-matrix source discloses it
    m = np.array([0.9, 0.5, 0.5, 0.5])
    assert np.max(np.abs(S.il_rotor_from_moment(*m))) > 1.0


def test_il_rotor_mixer_matches_the_il_interface_kit_if_present():
    p = os.path.join(HERE, "..", "il_interface", "il_interface.py")
    if not os.path.exists(p):
        pytest.skip("the il-interface kit is on its own branch")
    sys.path.insert(0, os.path.dirname(p))
    import il_interface as I
    for _ in range(50):
        c, r, pp, y = RNG.uniform(-1, 1, 4)
        assert np.allclose(S.il_rotor_from_moment(c, r, pp, y), I.equivalent_moment_action(c, r, pp, y), atol=1e-12)
    assert (S.IL_X, S.IL_Y, S.IL_S) == (I.X, I.Y, I.S)


def sig(x, y, s, lever=1.0, kappa=0.1):
    """Per-channel body-torque signature of an X mixer: rotor k at (x[k], y[k]) with spin s[k] (roll = lever*y, pitch = -lever*x, yaw = kappa*s)."""
    return np.array([[lever * y[k], -lever * x[k], kappa * s[k]] for k in range(4)])


def test_channel_map_finds_a_relabelled_x_layout_and_refuses_a_mirrored_spin():
    a = sig(S.IL_X, S.IL_Y, S.IL_S)
    perm = (2, 0, 3, 1)
    b = np.zeros((4, 3))
    for i in range(4):
        b[perm[i]] = a[i]                              # the same airframe with its rotors numbered differently
    q = S.find_channel_map(a, b)
    assert q is not None and all(np.allclose(a[i], b[q[i]]) for i in range(4))
    mirrored = a.copy(); mirrored[:, 2] *= -1          # same positions, opposite spin everywhere (a yaw-mirrored stack)
    assert S.find_channel_map(a, mirrored) is None
    assert S.find_channel_map(a, a) == (0, 1, 2, 3)


def test_the_il_s1_observation_is_a_pure_function_of_the_state_record():
    cs = S.CS(t=0.0, pos_w=np.array([1.0, 2.0, 3.0]), vel_w=np.array([0.5, 0.0, 0.0]), quat_xyzw=np.array([0, 0, 0, 1.0]), ang_vel_b=np.zeros(3), goal_w=np.array([4.0, 4.5, 3.0]))
    o = S.il_s1_obs(cs, hover_counter=0, required_hover_steps=30)
    assert o.shape == (26,) and o.dtype == np.float32
    assert np.allclose(o[0:3], cs.pos_w) and np.allclose(o[3:6], cs.vel_w)          # identity attitude: body = world
    assert np.allclose(o[12:15], [3.0, 2.5, 0.0])                                    # goal relative
    assert o[15] == pytest.approx(math.sqrt(3 ** 2 + 2.5 ** 2), rel=1e-6)
    cs2 = S.CS(t=0.0, pos_w=cs.pos_w, vel_w=cs.vel_w, quat_xyzw=np.array([0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]), ang_vel_b=np.zeros(3), goal_w=cs.goal_w)
    o2 = S.il_s1_obs(cs2, 0, 30)
    assert np.allclose(o2[3:6], [0.0, -0.5, 0.0], atol=1e-6)                          # yaw +90 deg: world +x is body -y
    assert o2[8] == pytest.approx(math.pi / 2, abs=1e-6)


def test_rule_matches_the_papers_numbers_and_the_signflip_test_cannot_reach_005_at_five_seeds():
    assert S.min_signflip_p(5) == 0.0625 > S.ALPHA
    assert S.signflip_p([-100.0] * 5) == 0.0625
    cls, diff, p = S.classify([100.0] * 5, [0.0] * 5)
    assert cls == "DETECTED_LOWER" and diff == -100.0 and p == pytest.approx(2 / 252)
    assert S.classify([100.0] * 5, [100.0, 100.0, 100.0, 100.0, 0.0])[0] == "NOT_DETECTED"
    assert S.classify([0.0] * 5, [100.0] * 5)[0] == "DETECTED_HIGHER"
    assert S.classify([0.0] * 5, [0.0] * 5)[0] == "NOT_DETECTED"


def test_what_the_rule_sees_on_a_saturated_cell():
    uniform, patterns = S.what_the_rule_sees([100.0] * 5)
    assert uniform is not None and 10 <= uniform <= 100
    assert patterns[0] == "DETECTED_LOWER" and patterns[5] == "NOT_DETECTED"
    u0, p0 = S.what_the_rule_sees([0.0] * 5)
    assert u0 is None                                  # a 0/100 cell at 0 has nothing to lose


def test_cf_motor_sends_the_same_action_to_the_same_thrust_fraction_and_never_clamps():
    """Amendment 4 step 0 (a): the cf_motor arm's map (training/common/cf_motor.py, the code that trained cf_motor_ppo / task_cf_motor_ppo) is the same DC / DD map as every rotor stack:
    thrust_i = (1 + u_i) W/4, u from the clipped action; the rotor-speed command is the inverse of crazyflow's quadratic thrust curve (here a curve of the same shape), and no thrust leaves the
    rotor's own [thrust_min, thrust_max] band (so there is nothing to clamp)."""
    import importlib.util
    root = HERE
    while not os.path.exists(os.path.join(root, ".git")):
        root = os.path.dirname(root)
    spec = importlib.util.spec_from_file_location("cf_motor_mod", os.path.join(root, "training", "common", "cf_motor.py"))
    cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
    assert (cm.DC, cm.DD) == (S.DC, S.DD)
    W = 0.04338 * 9.81
    curve = np.array([0.0214 * 0.0, 1.0e-5, 2.0e-9])
    for _ in range(300):
        a = RNG.uniform(-1.4, 1.4, 4)
        thr = cm.rotor_thrusts(a, W)
        assert np.allclose(thr / (W / 4.0) - 1.0, S.u_of_action(a), atol=1e-12)           # the same thrust fraction as gpb / fm / pas / IsaacLab arm R
        assert thr.min() >= (1 - S.DC) * W / 4.0 - 1e-12 and thr.max() <= (1 + S.DC) * W / 4.0 + 1e-12      # [0.2008, 1.7992] of hover: inside the rotor band, no clamp
        rpm = cm.thrust_to_rpm(thr, curve)
        assert np.allclose(cm.rpm_to_thrust(rpm, curve), thr, rtol=1e-9)                  # the rpm command inverts the curve exactly
