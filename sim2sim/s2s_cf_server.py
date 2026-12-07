"""CrazyFlow-source policy server (cf venv, CPU; SCIPY_ARRAY_API=1 JAX_PLATFORMS=cpu): one cf_motor PPO checkpoint and one shadow cf env per slot (s2s_cf_shadow). Protocol and message keys as s2s_il_server.py:
`act` carries the TARGET's state (pos (n,3), quat_xyzw (n,4), vel (n,3), ang_v (n,3) in the WORLD frame, goal (n,3) or None, `first`) and answers the policy's four actions (n,4) in the CrazyFlow rotor order."""
import os, pickle, struct, sys


def send(o):
    b = pickle.dumps(o, protocol=4); sys.stdout.buffer.write(struct.pack("<Q", len(b)) + b); sys.stdout.buffer.flush()


def recv():
    h = sys.stdin.buffer.read(8)
    if len(h) < 8:
        return None
    (n,) = struct.unpack("<Q", h); return pickle.loads(sys.stdin.buffer.read(n))


def main():
    real_out = sys.stdout; sys.stdout = sys.stderr
    init = recv()
    os.environ.setdefault("SCIPY_ARRAY_API", "1"); os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, init["uav_root"])
    import importlib
    import numpy as np
    import s2s_cf_shadow as C
    from stable_baselines3 import PPO
    MODS = {"S1": ("static_waypoint", "StaticWaypointEnv"), "S2": ("random_waypoint", "RandomWaypointEnv"), "S3": ("figure8", "Figure8Env"), "S4": ("gate_racing", "GateRacingEnv")}
    mod, cls = MODS[init["scenario"]]
    Shadow = C.make_shadow_class(getattr(importlib.import_module(f"crazyflow_envs.{mod}"), cls))
    n = int(init["n"])
    model = PPO.load(init["ckpt"], device="cpu")
    shadows = [Shadow() for _ in range(n)]
    shp = tuple(model.observation_space.shape)
    sys.stdout = real_out
    send({"ready": True, "obs_dim": int(np.prod(shp))})
    while True:
        m = recv()
        if m is None or m["cmd"] == "bye":
            break
        obs = np.zeros((n,) + shp, np.float32)
        for i in range(n):
            g = None if m.get("goal") is None else m["goal"][i]
            args = (m["pos"][i], m["quat_xyzw"][i], m["vel"][i], m["ang_v"][i])
            obs[i] = (C.reset_shadow(shadows[i], *args, goal=g, seed=7000 + i) if m["first"] else C.step_shadow(shadows[i], *args, goal=g)).reshape(shp)
        act, _ = model.predict(obs, deterministic=True)
        send({"action": np.asarray(act, np.float32).reshape(n, 4), "obs": obs})


if __name__ == "__main__":
    main()
