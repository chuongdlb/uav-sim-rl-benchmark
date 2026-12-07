"""Step 0 mixer probe for cf_motor (cf venv): from a fresh reset hold the action 0.5 on channel i (0 elsewhere) for two control steps and read the change of the BODY angular velocity (crazyflow's ang_vel is body-frame, measured)."""
import json, os, sys
import numpy as np
os.environ.setdefault("SCIPY_ARRAY_API", "1"); os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.environ["UAV_ROOT"]); sys.path.insert(0, os.path.join(os.environ["UAV_ROOT"], "training", "common"))
import cf_motor
from crazyflow_envs.static_waypoint import StaticWaypointEnv
env = StaticWaypointEnv(); cf_motor.cf_motor_interface(env)
sig = []
for i in range(4):
    env.reset(seed=0); w0 = env._get_ang_vel().copy()
    a = np.zeros(4, np.float32); a[i] = 0.5
    for _ in range(2): env.step(a)
    sig.append((env._get_ang_vel() - w0).tolist()); print(i, np.round(sig[-1], 5), flush=True)
json.dump(dict(signature_raw=sig), open(sys.argv[1], "w"), indent=1)
