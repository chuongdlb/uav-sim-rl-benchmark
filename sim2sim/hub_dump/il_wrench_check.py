#!/usr/bin/env python3
"""IsaacLab actuation test: is the body wrench of the IsaacLab column what the paper says?

    python il_wrench_check.py --out payload.json          # the real run, in ~/source/il6-venv (Isaac Sim 6.0.1.0, IsaacLab 6.1.14)
    python il_wrench_check.py --selftest                  # the same checks on a numpy rigid body (no Isaac): the test of the test

The run builds the S1 environment exactly as the matrix did (Isaac-Uav-S1-Waypoint-v0 from ~/uav_v6/uav_envs, `v6_actuation.py`, few envs, headless) and checks, from
accelerations measured on the simulator (not from the commanded wrench), what the paper states. The pass criteria are fixed in README.md and in TOL below, before any run.

  C0  versions and provenance are recorded (isaacsim, isaaclab, torch, python_exe, uav_envs digest, v6_actuation.py sha); isaacsim and isaaclab must be the trained pair
  C1  contract: mass and composite J read back; T/W at a = 0, +1, -1 from the achieved vertical acceleration of a level drone at rest; alpha_x, alpha_y, alpha_z under full differential
  C2  force frame: collective only at roll 30, pitch 30, roll 60 -> the linear acceleration (gravity removed) lies along the BODY z axis
  C3  point of application: collective only (a = -1, 0, +1) on a level drone gives no angular acceleration (below 1% of the axis's full-differential alpha)
  C4  torque frame: pure roll / pitch / yaw torque at tilted attitudes gives an angular acceleration along the BODY axis (roll torque at roll 30 is run but cannot discriminate: body x is world x)
  C5  lag: the delivered wrench follows a first-order step with tau = 0.0649 s (read at the physics rate)
  H1  harness: the manual 240 Hz stepping used here reproduces `env.step` (real run only)

Everything is read as finite differences of root_lin_vel_w / root_ang_vel_b over 1-3 physics steps at 240 Hz, gravity removed by subtraction, with no drag or contact in the window.
The attitude is written through the IsaacLab root-state API and read back. Nothing in uav_envs, the hub or any training file is touched.

IsaacSim redirects Python stdout through its own logging and returns exit 0 on an unhandled exception: everything also goes to a trace file, and the payload is written
BEFORE the Kit app is closed.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

# ------------------------------------------------------------------------------------------------ the contract (the same constants as v6_actuation.py / experiments/v6_contract.py)
DC = 0.7992
DD = 0.1004
TAU_M = 0.0649
M_REF = 0.04338
J_REF = (2.5e-5, 2.8e-5, 4.9e-5)
ARM_REF = 0.05
KAPPA_REF = 0.00593893393599368
G_REF = 9.81
PHYS_DT = 1.0 / 240.0

# pass criteria: fixed before the first run (README.md)
TOL = dict(
    mass_rel=1e-3, J_rel=1e-3,              # read-back of the airframe
    tw=0.002,                               # T/W at a = 0, +1, -1
    alpha_rel=0.05,                         # alpha under full differential, against the contract target
    force_deg=2.0,                          # collective force along the body z axis
    torque_deg=3.0,                         # roll torque along the body x axis
    offset_frac=0.01,                       # angular acceleration from collective alone, as a fraction of the axis's full-differential alpha
    tau_rel=0.05,                           # first-order lag
    h1_vel=1e-5,                            # manual stepping against env.step and against itself, 10 x the float32 resolution at the compared velocities; the measured floor is 0
    linearity=0.02,                         # alpha at amplitude 0.05 and 0.10 (reported, not gating)
)
EXPECT_VERSIONS = dict(isaacsim="6.0.1.0", isaaclab="6.1.14")
SETTLE_STEPS = int(math.ceil(0.55 * 240))          # 0.55 s = 8.5 tau: the lag has settled to 2e-4 of its step
WINDOW = 3                                          # physics steps of a finite difference (12.5 ms): T/W, the force direction (C2), the first steps of a step response (C5)
LONG_WINDOW = 24                                    # 0.1 s: every ANGULAR acceleration (alpha, C3, C4). The 3-step angular finite difference scatters by +-100% (the PhysX TGS solver's per-step velocity noise).
                                                    # The window STARTS at step SETTLE_STEPS = 132 after the action (0.55 s = 8.5 tau, more than the 5 tau = 78 steps the delivered moment needs) and ends at step 156.
C4_AMP = (0.10, 0.10, 0.50)                         # torque amplitude of the C4 cases (roll, pitch, yaw), read settled over the 24-step window; yaw is larger because its authority is 12 times smaller
ALPHA_AMP = 0.10                                    # lateral probe amplitude: body torque is exactly linear in the action, the result is scaled back to full differential
ALPHA_AMP_LO = 0.05
LAG_STEPS = 120                                     # 0.5 s of the step response


def alpha_targets():
    """alpha (rad/s^2) under full differential on each axis: the contract's, from the constants (analysis/inputs/contract_dd1004/il.json: 60.4237, 53.9497, 5.1785)."""
    w = M_REF * G_REF
    trp = (ARM_REF / math.sqrt(2.0)) * w * DD
    tyw = KAPPA_REF * w * DD
    return (trp / J_REF[0], trp / J_REF[1], tyw / J_REF[2])


# ------------------------------------------------------------------------------------------------ geometry
def q_axis_angle(axis, deg):
    """Quaternion (w, x, y, z) of a rotation of `deg` degrees about world axis 0/1/2."""
    h = math.radians(deg) / 2.0
    q = np.zeros(4)
    q[0] = math.cos(h)
    q[1 + axis] = math.sin(h)
    return q


def q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def q_matrix(q):
    """Body -> world rotation matrix of a (w, x, y, z) quaternion; column k is body axis k in the world."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def chk(passed, **kw):
    d = dict(pass_=bool(passed))
    d.update(kw)
    return d


# ------------------------------------------------------------------------------------------------ the first-order fit
def fit_tau(y, y0, yinf, dt):
    """tau of y_k = yinf - (yinf - y0) exp(-k dt / tau), k = 1..n, by least squares on ln of the remaining fraction (points with more than 1% of the step left)."""
    y = np.asarray(y, float)
    k = np.arange(1, len(y) + 1)
    r = (yinf - y) / (yinf - y0)
    m = r > 0.01
    if m.sum() < 5:
        return float("nan")
    slope = np.polyfit(k[m] * dt, np.log(r[m]), 1)[0]
    return -1.0 / slope if slope < 0 else float("nan")


# ------------------------------------------------------------------------------------------------ the rig interface
class Rig:
    """What the checks need from a plant. State dicts hold float64 numpy arrays, one row per environment:
         lin_vel_w (n,3)  ang_vel_b (n,3)  quat_w (n,4)  pos_w (n,3)  thrust_f (n,3)  moment_f (n,3)   (the DELIVERED wrench: the lag filter's output handed to the simulator)
    reset(quats) places every drone at z = 4 m with the given attitude and zero velocity, trims the actuator filter at hover, and returns the quaternions READ BACK.
    set_action(a) takes (n,4) = [collective, mx, my, mz]; step() is ONE physics step at 240 Hz."""
    n = 4
    dt = PHYS_DT
    g = G_REF
    weight = M_REF * G_REF


def _assert_rest(rig, where):
    """The state read right after a reset must be at rest: a stale baseline (run 2: IsaacLab's root_ang_vel_b kept the previous case's last value) turns every difference into garbage."""
    st = rig.state()
    bad = max(float(np.abs(st["lin_vel_w"]).max()), float(np.abs(st["ang_vel_b"]).max()))
    if bad > 1e-6:
        raise RuntimeError(f"{where}: the state after a reset is not at rest (largest velocity {bad:.3e}): a stale baseline")


def _hold(rig, quats, action, settle, record):
    """reset -> action -> `settle` physics steps -> `record` more, returning the states at the start of the record window and after each step of it."""
    back = rig.reset(quats)
    _assert_rest(rig, "_hold")
    rig.set_action(np.tile(np.asarray(action, float), (rig.n, 1)))
    for _ in range(settle):
        rig.step()
    seq = [rig.state()]
    for _ in range(record):
        rig.step()
        seq.append(rig.state())
    return back, seq


def _levels(rig):
    return np.tile(np.array([1.0, 0, 0, 0]), (rig.n, 1))


# ------------------------------------------------------------------------------------------------ the checks
def c1_contract(rig, static):
    out = {}
    out["mass"] = chk(abs(static["mass"] - M_REF) <= TOL["mass_rel"] * M_REF, value=static["mass"], target=M_REF)
    jj = [abs(a - b) <= TOL["J_rel"] * b for a, b in zip(static["J"], J_REF)]
    out["J"] = chk(all(jj), value=list(static["J"]), target=list(J_REF))
    tw = {}
    runs = {}
    for name, a, want in (("hover", 0.0, 1.0), ("ceiling", 1.0, 1.0 + DC), ("floor", -1.0, 1.0 - DC)):
        _, seq = _hold(rig, _levels(rig), [a, 0, 0, 0], SETTLE_STEPS, LONG_WINDOW)
        runs[a] = seq
        az = (seq[WINDOW]["lin_vel_w"][:, 2] - seq[0]["lin_vel_w"][:, 2]) / (WINDOW * rig.dt)
        v = (az + rig.g) / rig.g
        tw[name] = chk(np.max(np.abs(v - want)) <= TOL["tw"], value=float(v.mean()), spread=float(v.max() - v.min()), target=want, tol=TOL["tw"],
                       k1=float(((seq[1]["lin_vel_w"][:, 2] - seq[0]["lin_vel_w"][:, 2]).mean() / rig.dt + rig.g) / rig.g),
                       k2=float(((seq[2]["lin_vel_w"][:, 2] - seq[0]["lin_vel_w"][:, 2]).mean() / (2 * rig.dt) + rig.g) / rig.g),
                       k24=float(((seq[LONG_WINDOW]["lin_vel_w"][:, 2] - seq[0]["lin_vel_w"][:, 2]).mean() / (LONG_WINDOW * rig.dt) + rig.g) / rig.g))
    out["TW"] = tw
    tgt = alpha_targets()
    al = {}
    meas = {}
    for k, ax in enumerate("xyz"):
        vals = {}
        for amp in (ALPHA_AMP, ALPHA_AMP_LO):
            a = [0.0, 0.0, 0.0, 0.0]
            a[1 + k] = amp
            _, seq = _hold(rig, _levels(rig), a, SETTLE_STEPS, LONG_WINDOW)
            vals[amp] = ((seq[LONG_WINDOW]["ang_vel_b"] - seq[0]["ang_vel_b"]) / (LONG_WINDOW * rig.dt) / amp,
                         (seq[WINDOW]["ang_vel_b"] - seq[0]["ang_vel_b"]) / (WINDOW * rig.dt) / amp)
        main, main3 = vals[ALPHA_AMP]
        alpha = float(main[:, k].mean())
        lin = abs(alpha - float(vals[ALPHA_AMP_LO][0][:, k].mean())) / abs(alpha)
        cross = float(np.max(np.abs(np.delete(main.mean(axis=0), k))))
        meas[ax] = alpha
        al[ax] = chk(abs(alpha / tgt[k] - 1.0) <= TOL["alpha_rel"], value=alpha, target=tgt[k], ratio=alpha / tgt[k], tol=TOL["alpha_rel"], window_steps=LONG_WINDOW,
                     alpha_3step_not_gating=float(main3[:, k].mean()), linearity_error=lin, linear_within=bool(lin < TOL["linearity"]), cross_axis_max=cross, spread=float(main[:, k].max() - main[:, k].min()))
    out["alpha"] = al
    out["pass_"] = bool(out["mass"]["pass_"] and out["J"]["pass_"] and all(v["pass_"] for v in tw.values()) and all(v["pass_"] for v in al.values()))
    return out, runs, meas


def c2_force_frame(rig):
    quats = np.stack([q_axis_angle(0, 30), q_axis_angle(1, 30), q_axis_angle(0, 60), np.array([1.0, 0, 0, 0])])
    names = ["roll30", "pitch30", "roll60", "level"]
    if rig.n != 4:
        raise RuntimeError("the force-frame check places four attitudes: it needs exactly 4 environments")
    back, seq = _hold(rig, quats, [1.0, 0, 0, 0], 0, WINDOW)
    res = {}
    for i, nm in enumerate(names):
        rot = q_matrix(back[i])
        a_nog = (seq[WINDOW]["lin_vel_w"][i] - seq[0]["lin_vel_w"][i]) / (WINDOW * rig.dt) + np.array([0, 0, rig.g])
        zb = rot[:, 2]
        res[nm] = dict(angle_to_body_z_deg=angle_deg(a_nog, zb), angle_to_world_z_deg=angle_deg(a_nog, [0, 0, 1]), angle_body_z_to_world_z_deg=angle_deg(zb, [0, 0, 1]),
                       accel_no_gravity=[float(x) for x in a_nog], norm_over_g=float(np.linalg.norm(a_nog) / rig.g))
    gated = ["roll30", "pitch30", "roll60"]
    ok = all(res[nm]["angle_to_body_z_deg"] <= TOL["force_deg"] for nm in gated)
    # the check must be able to tell the frames apart: in the three tilted attitudes body z and world z differ by 30, 30 and 60 degrees
    res["frames_distinguishable"] = bool(all(res[nm]["angle_body_z_to_world_z_deg"] > 20.0 for nm in gated))
    return chk(ok and res["frames_distinguishable"], tol_deg=TOL["force_deg"], attitudes=res)


def c3_point_of_application(rig, runs, meas):
    res = {}
    ok = True
    for a, seq in sorted(runs.items()):
        d3 = (seq[WINDOW]["ang_vel_b"] - seq[0]["ang_vel_b"]) / (WINDOW * rig.dt)
        d24 = (seq[LONG_WINDOW]["ang_vel_b"] - seq[0]["ang_vel_b"]) / (LONG_WINDOW * rig.dt)
        row = {}
        for k, ax in enumerate("xyz"):
            lim = TOL["offset_frac"] * abs(meas[ax])
            v3 = float(np.max(np.abs(d3[:, k])))
            v24 = float(np.max(np.abs(d24[:, k])))
            row[ax] = dict(accel_3step_not_gating=v3, accel_24step=v24, limit=lim, fraction_of_alpha=v24 / abs(meas[ax]))
            ok = ok and v24 <= lim
        res[f"a={a:+.0f}"] = row
    return chk(ok, limit_fraction=TOL["offset_frac"], runs=res)


def c4_torque_frame(rig):
    quats = np.stack([q_axis_angle(0, 30), q_axis_angle(1, 30), q_axis_angle(0, 60), np.array([1.0, 0, 0, 0])])
    names = ["roll30", "pitch30", "roll60", "level"]
    res = {}
    for axis, label in ((0, "roll_torque"), (1, "pitch_torque"), (2, "yaw_torque")):
        a = [0.0, 0.0, 0.0, 0.0]
        a[1 + axis] = C4_AMP[axis]                                 # one axis, collective at hover (a[0] = 0); the direction does not depend on the amplitude, the settled reading needs a moderate one
        back, seq = _hold(rig, quats, a, SETTLE_STEPS, LONG_WINDOW)
        row = {}
        for i, nm in enumerate(names):
            rot0 = q_matrix(seq[0]["quat_w"][i])                   # the attitude at the START of the window (the drone has turned about the commanded axis since the reset: that axis has not moved)
            dw_b = (seq[LONG_WINDOW]["ang_vel_b"][i] - seq[0]["ang_vel_b"][i]) / (LONG_WINDOW * rig.dt)
            dw_w = rot0 @ dw_b
            row[nm] = dict(angle_to_body_axis_deg=angle_deg(dw_b, np.eye(3)[axis]), angle_to_world_axis_deg=angle_deg(dw_w, np.eye(3)[axis]),
                           axes_separation_deg=angle_deg(rot0[:, axis], np.eye(3)[axis]), amplitude=C4_AMP[axis], accel_body=[float(x) for x in dw_b])
        res[label] = row
    # The case the maintainer named, a roll torque at roll 30, cannot tell the frames apart: a roll is a rotation about world x, so body x IS world x at any roll and a torque
    # about world x and about body x are the same vector. It is gated (it must hold) but it cannot fail a world-frame torque. The cases that can: a roll torque at pitch 30
    # (body x is 30 degrees from world x), a pitch torque at roll 30 (body y 30 degrees from world y) and a yaw torque at roll 30 (body z 30 degrees from world z).
    cases = (("roll_torque", "roll30", False), ("roll_torque", "pitch30", True), ("pitch_torque", "roll30", True), ("yaw_torque", "roll30", True))
    gate_rows, ok = {}, True
    for label, att, discriminating in cases:
        r = res[label][att]
        # the case can tell the frames apart only if the body axis is well away from the world axis at that attitude (the angular acceleration of a world-frame torque is further
        # turned by the anisotropic inertia, so its angle to either axis is not the separation)
        good = r["angle_to_body_axis_deg"] <= TOL["torque_deg"] and (not discriminating or r["axes_separation_deg"] > 20.0)
        gate_rows[f"{label}@{att}"] = dict(angle_to_body_axis_deg=r["angle_to_body_axis_deg"], angle_to_world_axis_deg=r["angle_to_world_axis_deg"],
                                           axes_separation_deg=r["axes_separation_deg"], discriminating=discriminating, pass_=bool(good))
        ok = ok and good
    worst = max(v["angle_to_body_axis_deg"] for v in gate_rows.values())
    return chk(ok, tol_deg=TOL["torque_deg"], worst_angle_to_body_axis_deg=worst, gated=gate_rows, runs=res,
               note="roll torque at roll 30 (the requested case) is gated but cannot fail a world-frame torque: body x is world x at any roll; the other three cases can")


def c5_lag(rig):
    rig.reset(_levels(rig))
    _assert_rest(rig, "c5_lag")
    rig.set_action(np.tile(np.array([1.0, 0, 0, 0]), (rig.n, 1)))
    s0 = rig.state()
    deliv, vel = [], []
    prev = s0["lin_vel_w"][:, 2].copy()
    acc = []
    for _ in range(LAG_STEPS):
        rig.step()
        s = rig.state()
        deliv.append(s["thrust_f"][:, 2].copy() / rig.weight)
        acc.append((s["lin_vel_w"][:, 2] - prev) / rig.dt)
        prev = s["lin_vel_w"][:, 2].copy()
    deliv, acc = np.array(deliv), np.array(acc)
    t_del = [fit_tau(deliv[:, i], 1.0, 1.0 + DC, rig.dt) for i in range(rig.n)]
    t_ach = [fit_tau((acc[:, i] + rig.g) / rig.g, 1.0, 1.0 + DC, rig.dt) for i in range(rig.n)]
    tau = float(np.mean(t_del))
    ok = bool(abs(tau / TAU_M - 1.0) <= TOL["tau_rel"] and max(abs(t / TAU_M - 1.0) for t in t_del) <= TOL["tau_rel"])
    tau_a = float(np.mean(t_ach))
    return chk(ok, tau=tau, target=TAU_M, ratio=tau / TAU_M, tol=TOL["tau_rel"], tau_per_env=[float(t) for t in t_del], first_step_fraction=float((deliv[0].mean() - 1.0) / DC),
               achieved=dict(tau=tau_a, ratio=tau_a / TAU_M, within_tol=bool(abs(tau_a / TAU_M - 1.0) <= TOL["tau_rel"]), gating=False,
                             note="the same fit on the achieved vertical acceleration (T/W - 1)/DC of the simulator; reported, not gating"))


def run_all(rig, static, extra=None):
    res = {}
    c1, runs, meas = c1_contract(rig, static)
    res["C1"] = c1
    res["C2"] = c2_force_frame(rig)
    res["C3"] = c3_point_of_application(rig, runs, meas)
    res["C4"] = c4_torque_frame(rig)
    res["C5"] = c5_lag(rig)
    for k, v in (extra or {}).items():
        res[k] = v
    return res


# ------------------------------------------------------------------------------------------------ the numpy rigid body (the test of the test; also --selftest)
class SimRig(Rig):
    """A rigid body with the v6 actuation law, integrated at 240 Hz (semi-implicit Euler, the order Isaac uses: forces at the step, velocity, then pose).
    The keyword arguments are the faults the checks must catch: force_frame / torque_frame 'world', force_offset (m, body frame, from the centre of mass), tau, dc, torque_scale."""

    def __init__(self, n=4, force_frame="body", torque_frame="body", force_offset=(0.0, 0.0, 0.0), tau=TAU_M, dc=DC, torque_scale=(1.0, 1.0, 1.0), mass=M_REF, J=J_REF):
        self.n, self.ff, self.tf, self.off, self.dc = n, force_frame, torque_frame, np.asarray(force_offset, float), dc
        self.mass, self.J = mass, np.asarray(J, float)
        self.c = math.exp(-PHYS_DT / tau)
        w = M_REF * G_REF
        self.mscale = np.array([(ARM_REF / math.sqrt(2.0)) * w * DD] * 2 + [KAPPA_REF * w * DD]) * np.asarray(torque_scale, float)
        self.weight = M_REF * G_REF
        self.g = G_REF
        self.reset(np.tile(np.array([1.0, 0, 0, 0]), (n, 1)))

    def static(self):
        return dict(mass=self.mass, J=tuple(self.J))

    def reset(self, quats):
        self.q = np.array(quats, float)
        self.pos = np.tile(np.array([0.0, 0.0, 4.0]), (self.n, 1))
        self.v = np.zeros((self.n, 3))
        self.w = np.zeros((self.n, 3))
        self.thrust_f = np.tile(np.array([0.0, 0.0, self.weight]), (self.n, 1))
        self.moment_f = np.zeros((self.n, 3))
        self.thrust_t = self.thrust_f.copy()
        self.moment_t = np.zeros((self.n, 3))
        return self.q.copy()

    def set_action(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        self.thrust_t = np.zeros((self.n, 3))
        self.thrust_t[:, 2] = self.weight * (1.0 + self.dc * a[:, 0])
        self.moment_t = self.mscale[None, :] * a[:, 1:4]

    def step(self):
        dt = self.dt
        self.thrust_f += (1.0 - self.c) * (self.thrust_t - self.thrust_f)
        self.moment_f += (1.0 - self.c) * (self.moment_t - self.moment_f)
        for i in range(self.n):
            rot = q_matrix(self.q[i])
            f_b = self.thrust_f[i]
            f_w = f_b if self.ff == "world" else rot @ f_b
            tq_b = self.moment_f[i] if self.tf == "body" else rot.T @ self.moment_f[i]
            tq_b = tq_b + np.cross(self.off, f_b)
            self.v[i] += (f_w / self.mass - np.array([0, 0, self.g])) * dt
            self.pos[i] += self.v[i] * dt
            Jw = self.J * self.w[i]
            self.w[i] += (tq_b - np.cross(self.w[i], Jw)) / self.J * dt
            ang = np.linalg.norm(self.w[i]) * dt
            if ang > 0:
                ax = self.w[i] / np.linalg.norm(self.w[i])
                dq = np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * ax])
                self.q[i] = q_mul(self.q[i], dq)
                self.q[i] /= np.linalg.norm(self.q[i])

    def state(self):
        return dict(lin_vel_w=self.v.copy(), ang_vel_b=self.w.copy(), quat_w=self.q.copy(), pos_w=self.pos.copy(), thrust_f=self.thrust_f.copy(), moment_f=self.moment_f.copy())


# ------------------------------------------------------------------------------------------------ the IsaacLab rig
def build_isaac_rig(num_envs, uav_root, device="cuda:0", log=print):
    """The S1 environment as the matrix built it, and a Rig over it. Imports are lazy: nothing above needs Isaac."""
    V6 = os.path.expanduser(uav_root)
    # the venv carries an editable finder that points uav_envs at another tree: drop it so the plant comes from V6 (the contract script's own guard)
    sys.meta_path = [f for f in sys.meta_path if "__editable___uav_envs" not in getattr(type(f), "__module__", "")]
    sys.path.insert(0, os.path.join(V6, "uav_envs"))
    from isaaclab.app import AppLauncher
    app = AppLauncher({"headless": True, "device": device}).app

    import importlib.metadata as md
    import torch
    import gymnasium as gym
    import uav_envs.s1_waypoint  # noqa: F401
    assert uav_envs.__file__.startswith(V6), f"WRONG TREE: {uav_envs.__file__}"
    import uav_envs.v6_actuation as v6a
    from uav_envs.v6_actuation import _np_view
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg("Isaac-Uav-S1-Waypoint-v0", device=device, num_envs=num_envs)
    cfg.max_tilt_deg = 1.0e6                     # probe only: env.step is used once (H1), at altitude, and nothing here may reset
    env = gym.make("Isaac-Uav-S1-Waypoint-v0", cfg=cfg)
    u = env.unwrapped
    env.reset()

    pkg_root = os.path.dirname(os.path.abspath(uav_envs.__file__))
    h = hashlib.sha256()
    for dp, dn, fn in sorted(os.walk(pkg_root)):
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        for f in sorted(fn):
            if f.endswith(".py"):
                p = os.path.join(dp, f)
                h.update(os.path.relpath(p, pkg_root).encode() + b"\0" + open(p, "rb").read() + b"\0")

    def ver(name):
        try:
            return md.version(name)
        except Exception as e:                   # noqa: BLE001
            return f"unreadable ({type(e).__name__})"

    meta = dict(
        isaacsim=ver("isaacsim"), isaaclab=ver("isaaclab"), torch=ver("torch"), python_exe=sys.executable, python=sys.version.split()[0],
        uav_envs_file=uav_envs.__file__, uav_envs_sha256=h.hexdigest(), v6_actuation_file=v6a.__file__,
        v6_actuation_sha256=hashlib.sha256(open(v6a.__file__, "rb").read()).hexdigest(),
        gpu=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), num_envs=num_envs,
        physics_dt=u.cfg.sim.dt, decimation=u.cfg.decimation, physics_handles_decimation=bool(getattr(u, "_physics_handles_decimation", False)),
        gravity=[float(x) for x in u.sim.cfg.gravity], robot_weight=float(u._robot_weight), lag_coef=float(u._v6_lag), moment_scale=[float(x) for x in u._v6_moment_scale],
        body_ids=[int(x) for x in (u._body_id if hasattr(u._body_id, "__iter__") else [u._body_id])],
    )
    assert not meta["physics_handles_decimation"], "this physics backend folds the decimation loop into one call: the 240 Hz stepping below is not available"
    assert abs(1.0 / meta["physics_dt"] - 240.0) < 1e-6, "physics rate is not 240 Hz"

    view = u._robot.root_physx_view
    m_np = _np_view(view.get_masses())
    root = int(np.argmax(m_np[0]))
    off = _np_view(u._robot.data.body_pos_w)[0] - _np_view(u._robot.data.root_pos_w)[0]
    jb = _np_view(view.get_inertias()).reshape(m_np.shape[0], -1, 9)[0]
    comp = np.array([jb[root, 0], jb[root, 4], jb[root, 8]])
    for b in range(m_np.shape[1]):
        if b == root:
            continue
        x, y, z = off[b]
        comp += m_np[0, b] * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
        comp += np.array([jb[b, 0], jb[b, 4], jb[b, 8]])
    static = dict(mass=float(m_np[0].sum()), J=tuple(float(x) for x in comp))
    meta["body_masses"] = [float(x) for x in m_np[0]]
    meta["link_offsets_from_root"] = [[float(c) for c in r] for r in off]

    ids = torch.arange(num_envs, dtype=torch.int32, device=u.device)

    # IsaacLab 6.1.14 stores quaternions as (x, y, z, w) (identity = (0, 0, 0, 1)); everything above this boundary is (w, x, y, z). The first run wrote (1, 0, 0, 0) as xyzw,
    # a 180 degree roll: the drone was upside down and every reading came out with the thrust pointing down (run1_quaternion_order/).
    def to_xyzw(q):
        return np.asarray(q, float)[:, [1, 2, 3, 0]]

    def to_wxyz(q):
        return np.asarray(q, float)[:, [3, 0, 1, 2]]

    def np64(x):
        return np.array(_np_view(x), dtype=np.float64).copy()

    class IsaacRig(Rig):
        n = num_envs
        dt = float(u.cfg.sim.dt)
        g = float(np.linalg.norm(np.array(meta["gravity"])))
        weight = float(u._robot_weight)
        supports_env_step = True

        def static(self):
            return static

        def _place(self, quats):
            q = torch.as_tensor(to_xyzw(quats).astype(np.float32), device=u.device)
            pose = torch.zeros(num_envs, 7, device=u.device)
            pose[:, :3] = u._terrain.env_origins + torch.tensor([0.0, 0.0, 4.0], device=u.device)
            pose[:, 3:] = q
            u._robot.reset(ids)
            u._robot.write_root_pose_to_sim(pose, ids)
            u._robot.write_root_velocity_to_sim(torch.zeros(num_envs, 6, device=u.device), ids)
            u._robot.write_joint_state_to_sim(torch.as_tensor(u._robot.data.default_joint_pos)[ids], torch.as_tensor(u._robot.data.default_joint_vel)[ids], None, ids)
            u.scene.write_data_to_sim()
            u.sim.forward()
            u.scene.update(dt=0.0)
            u._thrust_f[:] = 0.0
            u._thrust_f[:, 0, 2] = u._robot_weight
            u._moment_f[:] = 0.0
            u._thrust[:] = 0.0
            u._moment[:] = 0.0

        def reset(self, quats):
            quats = np.asarray(quats, float)
            self._place(quats)
            back = to_wxyz(np64(u._robot.data.root_quat_w))
            for i in range(num_envs):                     # the attitude is asserted by reading it back (a quaternion and its negative are the same attitude)
                assert abs(abs(float(np.dot(back[i], quats[i] / np.linalg.norm(quats[i])))) - 1.0) < 1e-5, f"attitude read back {back[i]}, wanted {quats[i]}"
            vel = np.concatenate([np64(u._robot.data.root_lin_vel_w), np64(u._robot.data.root_ang_vel_w)], axis=1)
            assert float(np.abs(vel).max()) < 1e-6, f"velocities not zero after the write: {vel}"
            return back

        def set_action(self, a):
            u._pre_physics_step(torch.as_tensor(np.asarray(a, np.float32), device=u.device))

        def step(self):
            u._apply_action()
            u.scene.write_data_to_sim()
            u.sim.step(render=False)
            u.scene.update(dt=u.physics_dt)

        def state(self):
            d = u._robot.data
            quat = to_wxyz(np64(d.root_quat_w))
            # the body-frame angular velocity is computed here from the world-frame one and the quaternion: IsaacLab's own `root_ang_vel_b` is a derived quantity that is NOT refreshed by the
            # teleport, so the first read after a reset returned the previous case's last value (run 2: pitch torque looked like it had a -x component equal to the previous roll run's)
            w_w = np64(d.root_ang_vel_w)
            w_b = np.stack([q_matrix(quat[i]).T @ w_w[i] for i in range(num_envs)])
            return dict(lin_vel_w=np64(d.root_lin_vel_w), ang_vel_b=w_b, quat_w=quat, pos_w=np64(d.root_pos_w),
                        thrust_f=u._thrust_f[:, 0, :].detach().cpu().numpy().astype(np.float64).copy(), moment_f=u._moment_f[:, 0, :].detach().cpu().numpy().astype(np.float64).copy())

        def env_step_once(self, a):
            u.episode_length_buf[:] = 0
            env.step(torch.as_tensor(np.asarray(a, np.float32), device=u.device))

        def close(self):
            env.close()
            app.close()

    return IsaacRig(), static, meta


def h1_stepper(rig):
    """The manual 240 Hz loop against `env.step` from the same state, over 8 physics steps (one env step) and over 96 (twelve), after a throw-away warm-up case.
    Run 3 showed a difference of 0.026 m/s at 8 steps; the diagnostics (run3_diagnostics/diag5) showed it is the first case after the environment is built (a one-off 0.025 m/s kick on the first step),
    and that after it the manual loop is bit-identical to itself (floor 0 over 3 repeats at 8, 48 and 96 steps) and to env.step. The bound is therefore 1e-5 (10 x the float32 resolution at the
    velocities compared, 6 m/s), not tuned to any observed difference; the manual-vs-manual floor is measured here too and reported."""
    a = np.tile(np.array([1.0, 0.3, -0.2, 0.1]), (rig.n, 1))
    q = np.stack([q_axis_angle(0, 30), q_axis_angle(1, 30), q_axis_angle(0, 60), np.array([1.0, 0, 0, 0])])

    def manual(nsub):
        rig.reset(q)
        rig.set_action(a)
        for _ in range(nsub):
            rig.step()
        return rig.state()

    def viaenv(k):
        rig.reset(q)
        for _ in range(k):
            rig.env_step_once(a)
        return rig.state()

    def d(s1, s2):
        return float(max(np.abs(s1["lin_vel_w"] - s2["lin_vel_w"]).max(), np.abs(s1["ang_vel_b"] - s2["ang_vel_b"]).max(), np.abs(s1["pos_w"] - s2["pos_w"]).max()))

    first = manual(8)                                      # the warm-up: the first case after the environment is built
    out = {}
    worst = 0.0
    for nsub, k in ((8, 1), (96, 12)):
        m1, m2, e1 = manual(nsub), manual(nsub), viaenv(k)
        out[f"{nsub}_steps"] = dict(manual_vs_manual_floor=d(m1, m2), manual_vs_env_step=d(m1, e1), velocity_scale=float(np.abs(m1["lin_vel_w"]).max()))
        worst = max(worst, d(m1, e1), d(m1, m2))
    out["first_case_vs_warm_manual_8_steps"] = d(first, manual(8))
    return chk(worst <= TOL["h1_vel"], bound=TOL["h1_vel"], worst_difference=worst, runs=out,
               note="floor = manual vs manual; the first case after the environment is built differs by a one-off kick (reported, not gating)")


def c0_record(meta):
    ok = all(meta.get(k) == v for k, v in EXPECT_VERSIONS.items())
    have = all(isinstance(meta.get(k), str) and meta[k] and "unreadable" not in meta[k] for k in ("isaacsim", "isaaclab", "torch", "python_exe", "uav_envs_sha256", "v6_actuation_sha256"))
    return chk(ok and have, expect=EXPECT_VERSIONS, **{k: meta.get(k) for k in ("isaacsim", "isaaclab", "torch", "python_exe", "uav_envs_sha256", "v6_actuation_sha256")})


# ------------------------------------------------------------------------------------------------ reporting
def lines(res):
    """One PASS/FAIL line per check, and the verdict."""
    out = []
    names = {"C0": "versions and provenance", "C1": "contract: mass, J, T/W, alpha", "C2": "force frame (collective along body z)", "C3": "point of application (no torque from collective)",
             "C4": "torque frame (roll torque along body x)", "C5": "lag (first order, tau = 0.0649 s)", "H1": "harness: manual stepping == env.step"}
    for k in ("C0", "C1", "C2", "C3", "C4", "C5", "H1"):
        if k not in res:
            continue
        v = res[k]
        det = ""
        if k == "C1":
            det = "  TW " + " ".join(f"{n}={res[k]['TW'][n]['value']:.4f}" for n in ("hover", "ceiling", "floor")) + "  alpha " + " ".join(f"{a}={res[k]['alpha'][a]['value']:.2f}({res[k]['alpha'][a]['ratio']:.3f})" for a in "xyz")
        elif k == "C2":
            det = "  angle to body z " + " ".join(f"{n}={res[k]['attitudes'][n]['angle_to_body_z_deg']:.2f}" for n in ("roll30", "pitch30", "roll60")) + " deg"
        elif k == "C3":
            det = "  worst fraction of alpha " + f"{max(r[a]['fraction_of_alpha'] for r in res[k]['runs'].values() for a in 'xyz'):.4f}"
        elif k == "C4":
            det = f"  worst angle to the body axis {v['worst_angle_to_body_axis_deg']:.2f} deg over {len(v['gated'])} cases (" + " ".join(f"{k}={g['angle_to_body_axis_deg']:.2f}(sep {g['axes_separation_deg']:.0f})" for k, g in v['gated'].items()) + ")"
        elif k == "C5":
            det = f"  tau {v['tau']:.5f} s (ratio {v['ratio']:.4f}); achieved-acceleration fit ratio {v['achieved']['ratio']:.4f} (not gating)"
        elif k == "H1":
            det = f"  worst difference {v['worst_difference']:.2e} (bound {v['bound']:.0e}); first-case kick {v['runs']['first_case_vs_warm_manual_8_steps']:.3f}"
        out.append(f"{k} {'PASS' if v['pass_'] else 'FAIL'}  {names[k]}{det}")
    allp = all(res[k]["pass_"] for k in res if isinstance(res[k], dict) and "pass_" in res[k])
    out.append(f"VERDICT {'PASS' if allp else 'FAIL'}")
    return out, allp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="payload JSON")
    ap.add_argument("--num_envs", type=int, default=4)
    ap.add_argument("--uav_root", default="~/uav_v6")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 of the process: CUDA_VISIBLE_DEVICES chooses the card")
    ap.add_argument("--selftest", action="store_true", help="run the checks on the numpy rigid body (no Isaac)")
    a = ap.parse_args(argv)
    trace = open((a.out or "/tmp/il_wrench_check.json") + ".trace", "w", buffering=1)

    def log(msg):
        trace.write(f"{msg}\n")
        print(msg, flush=True)

    try:
        if a.selftest:
            rig = SimRig(n=a.num_envs)
            static, meta = rig.static(), dict(selftest=True, isaacsim=EXPECT_VERSIONS["isaacsim"], isaaclab=EXPECT_VERSIONS["isaaclab"], torch="n/a", python_exe=sys.executable,
                                              uav_envs_sha256="n/a", v6_actuation_sha256="n/a")
            extra = {}
        else:
            log("building the S1 environment (Isaac Sim start-up takes about a minute)")
            rig, static, meta = build_isaac_rig(a.num_envs, a.uav_root, a.device, log)
            extra = {"H1": h1_stepper(rig)}
        log("running the checks")
        res = {"C0": c0_record(meta)}
        res.update(run_all(rig, static, extra))
        text, allp = lines(res)
        for ln in text:
            log(ln)
        payload = dict(verdict="PASS" if allp else "FAIL", meta=meta, tol=TOL, settle_steps=SETTLE_STEPS, window_steps=WINDOW, checks=res, lines=text)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(payload, f, indent=2, default=float)
            log(f"wrote {a.out}")
        if not a.selftest:
            log("closing")
            rig.close()
    except BaseException:
        import traceback
        trace.write(traceback.format_exc())
        trace.close()
        print(f"FAILED -- traceback written to {trace.name}", file=sys.stderr)
        raise SystemExit(2)
    trace.close()
    return 0 if allp else 1


if __name__ == "__main__":
    sys.exit(main())
