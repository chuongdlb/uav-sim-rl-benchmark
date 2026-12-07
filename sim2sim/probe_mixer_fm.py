"""Step 0 mixer probe for Flightmare (fm venv): from a fresh reset (jitter 0) hold the action 0.5 on channel i, 0 elsewhere, two control steps; channel i's signature = change of the BODY angular velocity
(obs[9:12]) in (roll, pitch, yaw) axes. Same procedure as probe_mixer_gpb.py."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--harness", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
sys.path.insert(0, a.harness)
import ablation_train as T
env = T.build_env("fm", "S1", "ppo", "dnorm", False, 900, 0, spawn_jitter=0.0)
sig = []
for i in range(4):
    obs, _ = env.reset(seed=900); w0 = np.asarray(obs[9:12], float)
    act = np.zeros(4, np.float32); act[i] = 0.5
    for _ in range(2):
        obs, *_ = env.step(act)
    sig.append((np.asarray(obs[9:12], float) - w0).tolist()); print(i, np.round(sig[-1], 5), flush=True)
json.dump(dict(signature_raw=sig), open(a.out, "w"), indent=1)
