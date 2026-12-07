"""Check A for the cf_motor source and the cf state extraction (cf venv): real cf_motor rollouts (the matrix-protocol env of the arm: cf_motor_interface on the scenario class, spawn jitter 0.1) are replayed through
the shadow env with the state taken from the REAL env the way a foreign stack would give it (position, quaternion x,y,z,w, velocity, WORLD angular velocity = R body), and every observation is compared with the real
env's. Also prints the largest round-trip error of the frame conversion. UAV_ROOT = the deploy tree."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--scenario", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--episodes", type=int, default=3); ap.add_argument("--out", default=None)
a = ap.parse_args()
os.environ.setdefault("SCIPY_ARRAY_API", "1"); os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ["UAV_ROOT"]); sys.path.insert(0, os.path.join(os.environ["UAV_ROOT"], "training", "common"))
import importlib
import cf_motor
import s2s_cf_shadow as C
from stable_baselines3 import PPO
MODS = {"S1": ("static_waypoint", "StaticWaypointEnv"), "S2": ("random_waypoint", "RandomWaypointEnv"), "S3": ("figure8", "Figure8Env"), "S4": ("gate_racing", "GateRacingEnv")}
mod, cls = MODS[a.scenario]
K = getattr(importlib.import_module(f"crazyflow_envs.{mod}"), cls)
real = K(); cf_motor.cf_motor_interface(real)
sh = C.make_shadow_class(K)()
model = PPO.load(a.ckpt, device="cpu")
def state(e):
    q = e._get_quat(); return e._get_pos(), q, e._get_vel(), C.body_to_world(q, e._get_ang_vel())
res = []; rt = 0.0
for ep in range(a.episodes):
    rng = np.random.default_rng(ep)
    real._initial_pos = np.array([0.0, 0.0, 0.5]) + rng.uniform(-0.1, 0.1, 3) * np.array([1, 1, 0.0])
    obs, _ = real.reset(seed=900 + ep)
    goal = np.array(real._target_waypoint) if hasattr(real, "_target_waypoint") and a.scenario == "S2" else None
    so = C.reset_shadow(sh, *state(real), goal=goal, seed=900 + ep)
    worst = float(np.max(np.abs(so - obs))); n = 0
    while True:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr, info = real.step(act)
        p, q, v, w = state(real)
        rt = max(rt, float(np.max(np.abs(C.world_to_body(q, w) - real._get_ang_vel()))))
        so = C.step_shadow(sh, p, q, v, w, goal=goal)
        worst = max(worst, float(np.max(np.abs(so - obs)))); n += 1
        if te or tr:
            break
    res.append((worst, n)); print(f"episode {ep}: steps {n}, largest |obs difference| {worst:.3e}", flush=True)
ok = all(w <= 1e-4 for w, _ in res)
print("CHECK_A_CF", "PASS" if ok else "FAIL", a.scenario, res, "frame round-trip max error", rt)
if a.out: json.dump(dict(scenario=a.scenario, ckpt=a.ckpt, episodes=res, ok=ok, frame_roundtrip_max=rt), open(a.out, "w"))
