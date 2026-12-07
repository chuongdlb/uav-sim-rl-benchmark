"""Step 0, mixer probe for gpb (gpb venv, UAV_ROOT=~/uav_v6): the signed body-torque signature of each action channel.
From a fresh reset (spawn jitter 0), hold the action 0.5 on channel i and 0 on the others for two control steps, read the change of the BODY angular velocity (the rotor lag makes it small and the sign
clean); channel i's signature = that change in (roll, pitch, yaw), scaled per axis. Same procedure for every channel; the result is compared with the IsaacLab mixer by sim2sim.find_channel_map."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--harness", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
sys.path.insert(0, a.harness); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_train as T
import sim2sim as S
env = T.build_env("gpb", "S1", "ppo", "dnorm", False, 900, 0, gpb_fixed_target=True, spawn_jitter=0.0)
b = env.unwrapped
sig = []
for i in range(4):
    env.reset(seed=900)
    s0 = np.asarray(b._getDroneStateVector(0), float)
    w0 = S.rotate_world_to_body(s0[3:7], s0[13:16])
    act = np.zeros(4); act[i] = 0.5
    for _ in range(2):
        env.step(act)
    s1 = np.asarray(b._getDroneStateVector(0), float)
    w1 = S.rotate_world_to_body(s1[3:7], s1[13:16])
    sig.append((w1 - w0).tolist())
    print(i, np.round(sig[-1], 5), flush=True)
sig = np.array(sig)
json.dump(dict(signature_raw=sig.tolist()), open(a.out, "w"), indent=1)
