"""Step 0 of the linear-thrust diagnostic (gpb venv; run once per tree via UAV_ROOT): hover, thrust step response and mixer signature of the gpb env S1 (jitter 0), printed as JSON.
  hover      zero action for 30 control steps: height change and the filtered rotor speed relative to hover rpm
  step       collective +0.25 on all four channels for 6 control steps: filtered thrust (rpm^2) after each control step as a fraction of the step to its target (1+u): the lag is first-order in rpm on the shipped plant and in thrust on the diagnostic one
  mixer      the body-rate change signature of 0.5 on one channel for 2 control steps (as probe_mixer_gpb.py)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.environ["UAV_ROOT"], "experiments", "multiseed_campaign")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_train as T
import sim2sim as S
env = T.build_env("gpb", "S1", "ppo", "dnorm", False, 900, 0, gpb_fixed_target=True, spawn_jitter=0.0)
b = env.unwrapped
out = {"UAV_ROOT": os.environ["UAV_ROOT"], "v6_actuation": sys.modules[type(b).__module__].__file__ if False else None}
env.reset(seed=900); z0 = float(b._getDroneStateVector(0)[2])
for _ in range(30): env.step(np.zeros(4, np.float32))
s = b._getDroneStateVector(0)
out["hover"] = dict(dz=float(s[2] - z0), rpm_over_hover=float(np.mean(b._v6_rpm_f[0]) / b.HOVER_RPM))
env.reset(seed=900)
frac = []
tgt = 1.0 + 0.7992 * 0.25
for k in range(6):
    env.step(np.full(4, 0.25, np.float32)); thr = float(np.mean(b._v6_rpm_f[0] ** 2) / b.HOVER_RPM ** 2)
    frac.append((thr - 1.0) / (tgt - 1.0))
out["step_fraction_of_thrust_step_after_each_control_step"] = frac
sig = []
for i in range(4):
    env.reset(seed=900); s0 = np.asarray(b._getDroneStateVector(0), float); w0 = S.rotate_world_to_body(s0[3:7], s0[13:16])
    a = np.zeros(4, np.float32); a[i] = 0.5
    for _ in range(2): env.step(a)
    s1 = np.asarray(b._getDroneStateVector(0), float); sig.append((S.rotate_world_to_body(s1[3:7], s1[13:16]) - w0).tolist())
sig = np.array(sig); out["mixer_signs"] = np.sign(sig).astype(int).tolist(); out["mixer_raw"] = sig.tolist()
print("RESULT", json.dumps(out))
