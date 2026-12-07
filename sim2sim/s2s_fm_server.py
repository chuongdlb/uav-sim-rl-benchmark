"""Flightmare-source policy server (fm venv, CPU): one fm PPO checkpoint and the numpy observation adapter s2s_fm_obs.FmObs, n slots. Protocol and message keys as s2s_il_server.py: `act` carries the TARGET's
state (pos (n,3), quat_xyzw (n,4), vel (n,3) and ang_v (n,3) in the world frame, goal (n,3) or None, `first`) and answers the policy's four actions (n,4) in the Flightmare channel order."""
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
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import numpy as np, torch
    torch.set_num_threads(1)
    import s2s_fm_obs as O
    from stable_baselines3 import PPO
    model = PPO.load(init["ckpt"], device="cpu")
    ad = O.FmObs(init["scenario"], int(init["n"]))
    sys.stdout = real_out
    send({"ready": True, "obs_dim": int(model.observation_space.shape[0])})
    while True:
        m = recv()
        if m is None or m["cmd"] == "bye":
            break
        obs = ad.observe(np.asarray(m["pos"], np.float64), np.asarray(m["quat_xyzw"], np.float64), np.asarray(m["vel"], np.float64), np.asarray(m["ang_v"], np.float64),
                         None if m.get("goal") is None else np.asarray(m["goal"], np.float64), first=bool(m["first"]))
        act, _ = model.predict(obs, deterministic=True)
        send({"action": np.asarray(act, np.float32).reshape(int(init["n"]), 4), "obs": obs})


if __name__ == "__main__":
    main()
