"""gpb policy server (gpb venv, CPU): one gpb PPO checkpoint and one shadow gpb env per parallel episode of the target evaluator.

Protocol on stdin/stdout, length-prefixed pickles (numpy only): the first message is the init dict {harness, uav_root, scenario, ckpt, n}; each later message is {cmd: "act", ...} or {cmd: "bye"}.
`act` carries, for the n slots, the state of the TARGET after the last control step -- pos (n,3), quat_xyzw (n,4), vel (n,3), ang_v (n,3) (world frame), the action applied in that step in the SOURCE's
channel order `prev_action` (n,4) (None at the first step), and `target` (n,3) (the target stack's active goal in the shared world frame, or None to keep the source's own) -- and answers the
source policy's actions (n,4) in [-1, 1] in the source's channel order. The observation of slot i is the shadow env's own (s2s_gpb_shadow.shadow_obs); nothing is transcribed.
"""
import os
import pickle
import struct
import sys


def send(o):
    b = pickle.dumps(o, protocol=4)
    sys.stdout.buffer.write(struct.pack("<Q", len(b)) + b)
    sys.stdout.buffer.flush()


def recv():
    h = sys.stdin.buffer.read(8)
    if len(h) < 8:
        return None
    (n,) = struct.unpack("<Q", h)
    return pickle.loads(sys.stdin.buffer.read(n))


def main():
    real_out = sys.stdout
    sys.stdout = sys.stderr                       # the plant prints a lot: keep the protocol channel clean
    sys.stdout.buffer  # noqa
    init = recv()
    sys.path.insert(0, init["harness"]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.environ["UAV_ROOT"] = init["uav_root"]
    import numpy as np
    import ablation_train as T
    import s2s_gpb_shadow as G
    from stable_baselines3 import PPO
    sc, n = init["scenario"], int(init["n"])
    rewmode = {"S1": "dnorm", "S2": "dnorm", "S3": "absclip", "S4": "course"}[sc]
    model = PPO.load(init["ckpt"], device="cpu")
    shadows = [T.build_env("gpb", sc, "ppo", rewmode, False, 7000 + i, 0, gpb_fixed_target=(sc == "S1"), spawn_jitter=0.0) for i in range(n)]
    for i, s in enumerate(shadows):
        s.reset(seed=7000 + i)
    sys.stdout = real_out
    shp = tuple(model.observation_space.shape)            # S3 declares (1, 24)
    send({"ready": True, "obs_dim": int(np.prod(shp))})
    first = True
    while True:
        m = recv()
        if m is None or m["cmd"] == "bye":
            break
        if m.get("prev_action") is None:          # first step of a rollout: every slot starts a fresh episode
            for i, sh in enumerate(shadows):
                sh.reset(seed=7000 + i)
        obs = np.zeros((n,) + shp, np.float32)
        for i in range(n):
            b = shadows[i].unwrapped
            if m.get("target") is not None:
                b.target_waypoint = np.asarray(m["target"][i], np.float32)
            st = dict(pos=m["pos"][i], quat=m["quat_xyzw"][i], vel=m["vel"][i], ang_v=m["ang_v"][i])
            st["rpy"] = np.array(b._getRpyFromQuat(st["quat"]) if hasattr(b, "_getRpyFromQuat") else __import__("pybullet").getEulerFromQuaternion(st["quat"]), float)
            if m.get("prev_action") is None:
                G.inject(shadows[i], dict(st, last_rpm=np.zeros(4)))
                obs[i] = np.asarray(b._computeObs(), np.float32).reshape(shp)
            else:
                obs[i] = np.asarray(G.shadow_obs(shadows[i], st, m["prev_action"][i]), np.float32).reshape(shp)
        act, _ = model.predict(obs, deterministic=True)
        act = np.asarray(act).reshape(n, 4)           # the gpb S4 env declares its action space as (1, 4): predict returns (n, 1, 4)
        if os.environ.get("S2S_DEBUG"):
            nstep = globals().setdefault("_dbg", [0]); nstep[0] += 1
            if nstep[0] <= 14:
                print("DBG step", nstep[0], "pos", np.round(m["pos"][0], 3), "vel", np.round(m["vel"][0], 3), "quat", np.round(m["quat_xyzw"][0], 3), "tgt", None if m.get("target") is None else np.round(m["target"][0], 2),
                      "act", np.round(act[0], 3), "obs[:12]", np.round(obs[0][:12], 3), file=sys.stderr, flush=True)
        send({"action": np.asarray(act, np.float32), "obs": obs})


if __name__ == "__main__":
    main()
