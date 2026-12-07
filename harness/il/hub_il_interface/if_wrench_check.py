#!/usr/bin/env python3
"""The wrench check of a command-interface arm: il_wrench_check.py (6f576ffa, byte copy in the hub) on the arm's interface. One Kit process, on the card the arm's lanes use.

    python if_wrench_check.py --interface rotor|native --out payload.json

rotor  (arm R, GATED: PASS or FAIL decides whether the arm may train). The check's commands [collective, roll, pitch, yaw] are sent as the equivalent per-rotor commands
       (`il_interface.equivalent_moment_action`): a collective is four equal rotor commands, a full roll/pitch/yaw differential is the +-1 sign pattern of the mixer. C1 T/W (1.0000, 1.7991, 0.2009
       within 0.002) and mass/J, C2, C3, C4, C5 (the lag) and H1 are as in il_wrench_check.py. ALPHA is read with the 96-step least-squares slope of the body rate (the window starts at step 132 =
       0.55 s = 8.5 tau after the step and ends at step 228) at amplitude 0.02 of the full differential (a larger one tumbles the drone through the window), within 5% of the il.json targets
       (60.42, 53.95, 5.18 rad/s^2). This estimator and tolerance are registered before any run (PREREG section 4): run 4 of il_wrench_check showed the 24-step endpoint estimator to depend on the
       phase of a 20 Hz roll/pitch rate oscillation; the slope over 96 steps averages it.
native (arm N, RECORDED, never gated). IsaacLab's shipped mapping (T/W = 1.9 (a0 + 1)/2, one scalar moment scale 0.01, no lag) breaks the vehicle contract on purpose. The same measurements are made
       and reported, against the contract targets and in absolute terms (T/W at a0 = -1, 0, +1; alpha per axis; the lag fit), with amplitudes small enough for the 400 rad/s^2 authority.
"""
import argparse
import gc
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import il_interface as I          # noqa: E402
import il_wrench_check as W       # noqa: E402

SLOPE_STEPS = 96
AMP_SLOPE = {"rotor": (0.02, 0.02, 0.10), "native": (0.002, 0.002, 0.01)}         # of the full differential, per axis (yaw's authority is 12 times smaller; native's is 6 times larger)
C4_AMP = {"rotor": (0.10, 0.10, 0.50), "native": (0.01, 0.01, 0.05)}
ALPHA_AMP = {"rotor": (0.10, 0.05), "native": (0.01, 0.005)}


class IfaceRig:
    """Delegates everything to the Isaac rig; `set_action` translates the check's [collective, roll, pitch, yaw] into the arm's own command (rotor: the equivalent four rotor commands)."""

    def __init__(self, rig, iface):
        self._rig, self._iface = rig, iface

    def __getattr__(self, name):
        return getattr(self._rig, name)

    def set_action(self, a):
        a = np.asarray(a, float)
        if self._iface == "rotor":
            a = np.stack([np.array(I.equivalent_moment_action(*row)) for row in a])
        self._rig.set_action(a)

    def env_step_once(self, a):
        """H1's env.step half: the same translation as `set_action` (smoke 2 found that without it the two halves of H1 were driven with different rotor commands)."""
        a = np.asarray(a, float)
        if self._iface == "rotor":
            a = np.stack([np.array(I.equivalent_moment_action(*row)) for row in a])
        return self._rig.env_step_once(a)


def alpha_slope(rig, iface, tgt):
    """alpha per axis from the least-squares slope of the body rate over SLOPE_STEPS steps starting at step 132, scaled to the full differential."""
    out, meas = {}, {}
    for k, ax in enumerate("xyz"):
        amp = AMP_SLOPE[iface][k]
        a = [0.0, 0.0, 0.0, 0.0]
        a[1 + k] = amp
        _, seq = W._hold(rig, W._levels(rig), a, W.SETTLE_STEPS, SLOPE_STEPS)
        t = np.arange(SLOPE_STEPS + 1) * rig.dt
        w = np.stack([s["ang_vel_b"][:, k] for s in seq])
        slopes = [float(np.polyfit(t, w[:, i], 1)[0]) for i in range(rig.n)]
        alpha = float(np.mean(slopes)) / amp
        cross = float(np.max(np.abs(np.stack([s["ang_vel_b"] for s in seq])[:, :, [j for j in range(3) if j != k]])))
        meas[ax] = alpha
        out[ax] = W.chk(abs(alpha / tgt[k] - 1.0) <= W.TOL["alpha_rel"], value=alpha, target=tgt[k], ratio=alpha / tgt[k], tol=W.TOL["alpha_rel"], estimator=f"least-squares slope over {SLOPE_STEPS} steps from step {W.SETTLE_STEPS}",
                        amplitude=amp, spread=float(max(slopes) - min(slopes)) / amp, cross_axis_rate_max=cross)
    return out, meas


def c1_arm(rig, static, iface):
    tgt = W.alpha_targets()
    c1, runs, _ = W.c1_contract(rig, static)               # mass, J, T/W and the thrust runs; its endpoint alpha is replaced below (kept as alpha_endpoint_not_gating)
    c1["alpha_endpoint_not_gating"] = c1.pop("alpha")
    al, meas = alpha_slope(rig, iface, tgt)
    c1["alpha"] = al
    c1["pass_"] = bool(c1["mass"]["pass_"] and c1["J"]["pass_"] and all(v["pass_"] for v in c1["TW"].values()) and all(v["pass_"] for v in al.values()))
    return c1, runs, meas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--interface", required=True, choices=["rotor", "native"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--uav_root", default="~/uav_v6")
    a = ap.parse_args(argv)
    iface = a.interface
    trace = open(a.out + ".trace", "w", buffering=1)

    def log(msg):
        trace.write(f"{msg}\n")
        print(msg, flush=True)

    try:
        W.ALPHA_AMP, W.ALPHA_AMP_LO = ALPHA_AMP[iface]
        W.C4_AMP = C4_AMP[iface]
        log("building the S1 environment (Isaac Sim start-up takes about a minute)")
        rig0, static, meta = W.build_isaac_rig(4, a.uav_root, "cuda:0", log)
        env = [o for o in gc.get_objects() if type(o).__name__ == "UavWaypointEnv"][0]
        I.install(type(env), iface, log)
        I.finish(env, iface)
        meta.update(I.diagnostics(env, iface))
        meta["il_interface_file"] = I.__file__
        rig = IfaceRig(rig0, iface)
        log("running the checks")
        res = {"C0": W.c0_record(meta), "H1": W.h1_stepper(rig)}
        c1, runs, meas = c1_arm(rig, static, iface)
        res["C1"] = c1
        res["C2"] = W.c2_force_frame(rig)
        res["C3"] = W.c3_point_of_application(rig, runs, meas)
        res["C4"] = W.c4_torque_frame(rig)
        res["C5"] = W.c5_lag(rig)
        text, allp = W.lines(res)
        gated = iface == "rotor"
        if not gated:
            text[-1] = "VERDICT RECORDED (arm N breaks the vehicle contract on purpose: reported, not gated)"
        for ln in text:
            log(ln)
        payload = dict(verdict=("PASS" if allp else "FAIL") if gated else "RECORDED", gated=gated, interface=iface, meta=meta, tol=W.TOL, checks=res, lines=text, check_pass_flags={k: v.get("pass_") for k, v in res.items()})
        with open(a.out, "w") as f:
            json.dump(payload, f, indent=2, default=float)
        log(f"wrote {a.out}")
        log("closing")
        rig0.close()
    except BaseException:
        import traceback
        trace.write(traceback.format_exc())
        trace.close()
        print(f"FAILED -- traceback written to {trace.name}", file=sys.stderr)
        raise SystemExit(2)
    trace.close()
    return 0 if (allp or not gated) else 1


if __name__ == "__main__":
    sys.exit(main())
