#!/usr/bin/env python3
"""The default-path proof, on the real env.step (PREREG section 3). One Kit process.

    python if_default_check.py --out payload.json

1. The S1 environment is built exactly as the matrix does (the hub trainer's path with the default `--interface moment` never calls `il_interface`; nothing is installed here either) and a fixed
   30-step control sequence is run from a fixed state TWICE: the difference is the determinism floor (the manual loop of il_wrench_check was bit-identical to itself, floor 0).
2. `il_interface.install(..., "rotor")` replaces the command map; the same sequence is replayed as the EQUIVALENT rotor commands (every command at most 0.2 in magnitude, so no rotor clamp binds): the matrix
   interface and the rotor interface are the same linear map before the clamp, and the state (position, velocity, attitude, body rate) after every step must agree within 1e-4 (float32 rounding of two summation orders).
PASS when the floor is at most 1e-6 and the difference at most max(1e-4, 100 x floor). Anything that makes the default path differ from the matrix is caught by part 1's reference being the unmodified code.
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

STEPS = 30


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--uav_root", default="~/uav_v6")
    a = ap.parse_args(argv)
    trace = open(a.out + ".trace", "w", buffering=1)
    try:
        rig, static, meta = W.build_isaac_rig(4, a.uav_root, "cuda:0", lambda m: trace.write(m + "\n"))
        env = [o for o in gc.get_objects() if type(o).__name__ == "UavWaypointEnv"][0]
        q = np.stack([W.q_axis_angle(0, 20), W.q_axis_angle(1, 20), np.array([1.0, 0, 0, 0]), W.q_axis_angle(0, -30)])
        rng = np.random.RandomState(0)
        seq = rng.uniform(-0.2, 0.2, size=(STEPS, 4, 4))

        def run(mapper):
            rig.reset(q)
            states = []
            for t in range(STEPS):
                rig.env_step_once(np.stack([mapper(row) for row in seq[t]]))
                s = rig.state()
                states.append(np.concatenate([s["pos_w"], s["lin_vel_w"], s["quat_w"], s["ang_vel_b"]], axis=1))
            return np.stack(states)

        rig.env_step_once(np.zeros((4, 4)))                     # warm-up: the first step after the environment is built carries a one-off kick (il_wrench_check run 3)
        ident = lambda row: np.asarray(row, float)               # noqa: E731
        s1, s2 = run(ident), run(ident)
        floor = float(np.abs(s1 - s2).max())
        # the identity proof (maintainer, 2026-11-24): for ALL EIGHT env classes, including the ones that INHERIT `_pre_physics_step` (S2 from S1, ...), the `v6_wrench` the method resolves is the matrix's before the
        # install and the interface's after it. `_pre_physics_step.__globals__` is the namespace of the module that DEFINES the method, which is where the patch goes: a skipped base class or an inherited method
        # cannot leave the matrix map silently in place.
        import importlib
        tasks = {"Isaac-Uav-S1-Waypoint-v0": "uav_envs.s1_waypoint", "Isaac-Uav-S2-RandomWaypoint-v0": "uav_envs.s2_random_waypoint", "Isaac-Uav-S3-Figure8-v0": "uav_envs.s3_figure8",
                 "Isaac-Uav-S4-GateRacing-v0": "uav_envs.s4_gate_racing", "Isaac-Uav-S5-ObstacleNav-v0": "uav_envs.s5_obstacle_nav", "Isaac-Uav-S6-ObstacleGateRacing-v0": "uav_envs.s6_obstacle_gate_racing",
                 "Isaac-Uav-S7-MazeNavigation-v0": "uav_envs.s7_maze_navigation", "Isaac-Uav-S8-DynamicPursuit-v0": "uav_envs.s8_dynamic_pursuit"}
        import gymnasium as gym
        classes = {}
        for t, m in tasks.items():
            importlib.import_module(m)
            emod, ecls = gym.spec(t).entry_point.split(":")
            classes[t] = getattr(importlib.import_module(emod), ecls)
        before = {t: c._pre_physics_step.__globals__["v6_wrench"] for t, c in classes.items()}
        assert all(f is not I.rotor_wrench and f is not I.native_wrench for f in before.values()), "the matrix map is not in place before the install"
        ident = {}
        for t, c in classes.items():
            I.install(c, "rotor", lambda m: trace.write(m + "\n"))
            f = c._pre_physics_step.__globals__["v6_wrench"]
            owner = next(k for k in c.__mro__ if "_pre_physics_step" in vars(k) and hasattr(sys.modules[k.__module__], "v6_wrench"))
            ident[t] = dict(patched=f is I.rotor_wrench, defining_class=f"{owner.__module__}.{owner.__name__}", inherits=owner is not c)
        ident_ok = all(v["patched"] for v in ident.values())
        # and the live env really calls it: the rotor command [1, 0, 0, 0] is T/W = 1 + DC/4 and a non-zero moment, the matrix command [1, 0, 0, 0] is T/W = 1 + DC and none
        import torch
        env._pre_physics_step(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4, device=env.device))
        tw = float(env._thrust[0, 0, 2]) / float(env._robot_weight)
        call_ok = abs(tw - (1.0 + I.DC * 0.25)) < 1e-6 and abs(float(env._moment[0, 0, 0])) > 1e-6
        s3 = run(lambda row: np.array(I.equivalent_moment_action(*row)))
        diff = float(np.abs(s1 - s3).max())
        bound = max(1e-4, 100 * floor)
        ok = floor <= 1e-6 and diff <= bound and ident_ok and call_ok
        inh = sorted(t.split("-")[2] for t, v in ident.items() if v["inherits"])
        line = (f"DEFAULT {'PASS' if ok else 'FAIL'}: determinism floor {floor:.2e} (<= 1e-6), moment vs equivalent rotor commands over {STEPS} env steps: max state difference {diff:.2e} (bound {bound:.1e}); "
                f"install identity {'OK' if ident_ok else 'FAILED'} for {len(ident)} env classes (inheriting the step: {', '.join(inh) or 'none'}); live call T/W {tw:.4f} (rotor [1,0,0,0] = {1.0 + I.DC * 0.25:.4f}, matrix would be {1.0 + I.DC:.4f})")
        print(line, flush=True)
        trace.write(line + "\n")
        json.dump(dict(pass_=ok, floor=floor, diff=diff, bound=bound, steps=STEPS, identity=ident, live_call_tw=tw, line=line), open(a.out, "w"), indent=2)
        rig.close()
    except BaseException:
        import traceback
        trace.write(traceback.format_exc())
        trace.close()
        print(f"FAILED -- traceback written to {trace.name}", file=sys.stderr)
        raise SystemExit(2)
    trace.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
