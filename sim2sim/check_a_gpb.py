"""Check A for the gpb source (run in the gpb venv, UAV_ROOT=~/uav_v6, harness dir on sys.path): replay real gpb rollouts of a matrix checkpoint through the shadow, compare observations."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--harness", required=True); ap.add_argument("--scenario", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--episodes", type=int, default=3); ap.add_argument("--out", default=None)
a = ap.parse_args()
sys.path.insert(0, a.harness); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_train as T
import s2s_gpb_shadow as G
from stable_baselines3 import PPO
rewmode = {"S1": "dnorm", "S2": "dnorm", "S3": "absclip", "S4": "course"}[a.scenario]
def mk(seed):
    return T.build_env("gpb", a.scenario, "ppo", rewmode, False, seed, 0, gpb_fixed_target=(a.scenario == "S1"), spawn_jitter=0.1)
model = PPO.load(a.ckpt, device="cpu")
real, shadow = mk(900), mk(901)
res = []
for ep in range(a.episodes):
    worst, n = G.check_replay(real, shadow, lambda o: model.predict(o, deterministic=True)[0], steps=700, seed=900 + ep)
    res.append((worst, n)); print(f"episode {ep}: steps {n}, largest |obs difference| {worst:.3e}", flush=True)
ok = all(w <= 1e-5 for w, _ in res)
print("CHECK_A", "PASS" if ok else "FAIL", a.scenario, res)
if a.out: json.dump(dict(scenario=a.scenario, ckpt=a.ckpt, episodes=res, ok=ok), open(a.out, "w"))
