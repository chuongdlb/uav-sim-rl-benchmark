"""Step 0 (cf_motor): the frame of crazyflow's `states.ang_vel` and the quaternion order, measured. Drive the cf_motor S1 env with a roll-then-yaw differential so the body tilts far, then step the SIM ONE PHYSICS STEP at a time and compare the quaternion change with both hypotheses: q2 = q1 (x) exp(w dt) (w in the BODY frame) and q2 = exp(w dt) (x) q1 (w in the WORLD frame). Prints the two residuals; the smaller one is the frame."""
import json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.environ["UAV_ROOT"]); sys.path.insert(0, os.path.join(os.environ["UAV_ROOT"], "training", "common"))
import importlib
import cf_motor
import jax.numpy as jnp
m = importlib.import_module("crazyflow_envs.static_waypoint")
env = m.StaticWaypointEnv(); cf_motor.cf_motor_interface(env); env.reset(seed=0)
sim = env._sim; W = env._cfm_weight; k = env._cfm_rpm2thrust
import cf_motor as CM
dt = 1.0 / sim.freq
res_body, res_world, n = [], [], 0
seq = [np.array([1, 1, -1, -1.0]) * 0.8] * 40 + [np.array([1, -1, 1, -1.0]) * 0.8] * 40 + [np.array([-1, 1, 1, -1.0]) * 0.8] * 40
tilt = 0.0
for a in seq:
    rpm = CM.action_to_rpm(a.astype(np.float32), W, k)
    sim.rotor_vel_control(jnp.asarray(rpm.reshape(1, 1, 4), dtype=jnp.float32))
    for _ in range(4):
        s1 = sim.data.states; q1 = np.asarray(s1.quat)[0, 0].astype(np.float64)
        sim.step(n_steps=1)
        s2 = sim.data.states; q2 = np.asarray(s2.quat)[0, 0].astype(np.float64); w = np.asarray(s2.ang_vel)[0, 0].astype(np.float64)
        r1, r2 = Rot.from_quat(q1), Rot.from_quat(q2); d = Rot.from_rotvec(w * dt)
        eb = (r1 * d).inv() * r2; ew = (d * r1).inv() * r2
        res_body.append(np.linalg.norm(eb.as_rotvec())); res_world.append(np.linalg.norm(ew.as_rotvec())); n += 1
        tilt = max(tilt, float(np.linalg.norm(Rot.from_quat(q2).as_rotvec())))
print("RESULT", json.dumps(dict(steps=n, max_tilt_rad=tilt, mean_residual_if_body=float(np.mean(res_body)), mean_residual_if_world=float(np.mean(res_world)), quat_order="x,y,z,w (scipy)", ang_vel_frame="body" if np.mean(res_body) < np.mean(res_world) else "world", sim_freq=int(sim.freq))))
