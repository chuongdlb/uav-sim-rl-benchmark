"""Check A for the Flightmare source (fm venv, UAV_ROOT=~/uav_v6, FLIGHTMARE_PATH set): replay real fm rollouts of a matrix checkpoint through s2s_fm_obs.FmObs, state rebuilt from the observation
alone (pos, quaternion from the Eigen ZYX triple, world velocity, world angular velocity = R body-w), and compare with the env's own observation every step."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--harness", required=True); ap.add_argument("--scenario", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--episodes", type=int, default=3); ap.add_argument("--out", default=None); a = ap.parse_args()
sys.path.insert(0, a.harness); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_train as T
import s2s_fm_obs as O
from stable_baselines3 import PPO
rewmode = {"S1": "dnorm", "S2": "dnorm", "S3": "absclip", "S4": "course"}[a.scenario]
env = T.build_env("fm", a.scenario, "ppo", rewmode, False, 900, 0, spawn_jitter=0.1)
model = PPO.load(a.ckpt, device="cpu")


def cs_from_obs(o):
    yaw, pitch, roll = [float(v) for v in o[3:6]]
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])
    # quaternion (x, y, z, w) from R
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0); w = 0.25 / s; x = (R[2, 1] - R[1, 2]) * s; y = (R[0, 2] - R[2, 0]) * s; z = (R[1, 0] - R[0, 1]) * s
    else:
        i = int(np.argmax(np.diag(R))); j = (i + 1) % 3; k = (i + 2) % 3
        s = 2.0 * np.sqrt(R[i, i] - R[j, j] - R[k, k] + 1.0)
        q = np.zeros(4); q[i] = 0.25 * s; q[3] = (R[k, j] - R[j, k]) / s; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s
        x, y, z, w = q
    return o[0:3].astype(np.float64), np.array([x, y, z, w]), o[6:9].astype(np.float64), R @ o[9:12].astype(np.float64)


res = []
for ep in range(a.episodes):
    obs, _ = env.reset(seed=900 + ep)
    ad = O.FmObs(a.scenario, 1)
    goal = None if a.scenario != "S2" else np.asarray(env.unwrapped._target, np.float64).reshape(1, 3)
    p, q, v, w = cs_from_obs(obs)
    got = ad.observe(p[None], q[None], v[None], w[None], goal, first=True)
    worst = float(np.max(np.abs(got[0] - obs))); n = 0
    while True:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        p, q, v, w = cs_from_obs(obs)
        got = ad.observe(p[None], q[None], v[None], w[None], goal)
        worst = max(worst, float(np.max(np.abs(got[0] - obs)))); n += 1
        if term or trunc:
            break
    res.append((worst, n)); print(f"episode {ep}: steps {n}, largest |obs difference| {worst:.3e}", flush=True)
ok = all(w <= 1e-4 for w, _ in res)
print("CHECK_A_FM", "PASS" if ok else "FAIL", a.scenario, res)
if a.out: json.dump(dict(scenario=a.scenario, ckpt=a.ckpt, episodes=res, ok=ok), open(a.out, "w"))
