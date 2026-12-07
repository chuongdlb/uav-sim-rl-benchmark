"""The CrazyFlow (cf_motor plant, deployed ~/uav_cfmotor_ext/crazyflow_envs) observation as a function of a canonical state, BY CONSTRUCTION (runs in the cf venv, CPU, no simulator): the scenario's own env class is
subclassed so that it builds NO sim and reads its state from injected arrays (`_get_pos`, `_get_vel`, `_get_quat` x,y,z,w, `_get_rpy` = scipy xyz Euler of that quaternion, `_get_ang_vel` in the BODY frame --
measured, s2s_cf_frame_probe.py). Per control step, in the order of CrazyFlowBaseEnv.step (and the facade of shared_vec_env): step_count += 1, then the env's own observation, reward, termination, truncation and
info (which advance its counters). Nothing is transcribed. Check A (`check_a_cf.py`) replays real cf_motor rollouts through it."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot


def make_shadow_class(env_class):
    class Shadow(env_class):
        def _build_sim(self):
            from types import SimpleNamespace as NS            # the base __init__ reads only the airframe parameters of the sim (mass, gravity) for its thrust band
            self._sim = NS(data=NS(params=NS(mass=np.array([[0.04338]]), gravity_vec=np.array([[0.0, 0.0, -9.81]]))))

        def _get_pos(self):
            return np.array(self._inj["pos"], dtype=np.float64)

        def _get_vel(self):
            return np.array(self._inj["vel"], dtype=np.float64)

        def _get_quat(self):
            return np.array(self._inj["quat"], dtype=np.float64)

        def _get_rpy(self):
            return Rot.from_quat(self._get_quat()).as_euler("xyz")

        def _get_ang_vel(self):
            return np.array(self._inj["ang_body"], dtype=np.float64)

        def close(self):
            pass
    return Shadow


def world_to_body(quat_xyzw, w_world):
    return Rot.from_quat(np.asarray(quat_xyzw, np.float64)).inv().apply(np.asarray(w_world, np.float64))


def body_to_world(quat_xyzw, w_body):
    return Rot.from_quat(np.asarray(quat_xyzw, np.float64)).apply(np.asarray(w_body, np.float64))


def inject(sh, pos, quat_xyzw, vel, ang_world):
    sh._inj = dict(pos=np.asarray(pos, np.float64), vel=np.asarray(vel, np.float64), quat=np.asarray(quat_xyzw, np.float64), ang_body=world_to_body(quat_xyzw, ang_world))


def reset_shadow(sh, pos, quat_xyzw, vel, ang_world, goal=None, seed=0):
    """Episode start: the env's own `_on_reset` (per-episode counters), the spawn as `_initial_pos`, the goal of a random-waypoint scenario injected after it; returns the reset observation."""
    import gymnasium as gym
    gym.Env.reset(sh, seed=seed)
    sh._initial_pos = np.asarray(pos, np.float64).copy()
    inject(sh, pos, quat_xyzw, vel, ang_world)
    sh.step_count = 0
    sh._on_reset()
    if goal is not None and hasattr(sh, "_target_waypoint"):
        sh._target_waypoint = np.asarray(goal, np.float64).copy()
    return np.asarray(sh._compute_obs(), np.float32)


def step_shadow(sh, pos, quat_xyzw, vel, ang_world, goal=None):
    inject(sh, pos, quat_xyzw, vel, ang_world)
    if goal is not None and hasattr(sh, "_target_waypoint"):
        sh._target_waypoint = np.asarray(goal, np.float64).copy()
    sh.step_count += 1
    obs = np.asarray(sh._compute_obs(), np.float32)
    sh._compute_reward(); sh._compute_terminated(); sh._compute_truncated(); sh._compute_info()
    return obs
