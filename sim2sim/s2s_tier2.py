"""Tier 2 transfer models. `make_model(env, args)` is the hook the gpb/fm evaluator calls: the SOURCE policy (gpb, IsaacLab arm R, or Flightmare) runs in its own server process (its own venv); the TARGET
(gpb or Flightmare) supplies the canonical state; the source's four actions in the SOURCE channel order drive target channel q[i] (q: the measured signed permutation, step 0). The IsaacLab-target
policy of fm -> IsaacLab is `IlTargetPolicy` (the IsaacLab evaluator calls it)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2s_transfer import Server, il_moment_from_rotor_batch

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = {"gpb": "s2s_gpb_server.py", "il": "s2s_il_server.py", "ilm": "s2s_il_server.py", "fm": "s2s_fm_server.py", "cf": "s2s_cf_server.py"}
IL_X = (+1.0, -1.0, -1.0, +1.0)
IL_Y = (+1.0, +1.0, -1.0, -1.0)
IL_S = (+1.0, -1.0, +1.0, -1.0)


def rotor_from_wrench(a):
    """The exact inverse of the rotor -> wrench mixer: the matrix policy's wrench action [c, mx, my, mz], clamped to [-1, 1] as the IsaacLab env does, as four rotor commands in the IsaacLab channel order."""
    c, r, p, y = [float(v) for v in np.clip(np.asarray(a, np.float64).reshape(4), -1.0, 1.0)]
    return np.array([c + r * IL_Y[k] - p * IL_X[k] + y * IL_S[k] for k in range(4)])


def euler_zyx_to_quat(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0); w = 0.25 / s; x = (R[2, 1] - R[1, 2]) * s; y = (R[0, 2] - R[2, 0]) * s; z = (R[1, 0] - R[0, 1]) * s
    else:
        i = int(np.argmax(np.diag(R))); j = (i + 1) % 3; k = (i + 2) % 3
        s = 2.0 * np.sqrt(R[i, i] - R[j, j] - R[k, k] + 1.0)
        q = np.zeros(4); q[i] = 0.25 * s; q[3] = (R[k, j] - R[j, k]) / s; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s
        x, y, z, w = q
    return np.array([x, y, z, w]), R


class Tier2Model:
    def __init__(self, env, target, source, scenario, python, ckpt, channel_map, gpb_harness=None, uav_root=None, cf_uav_root=None):
        self.env, self.target, self.source, self.sc = env, target, source, scenario
        self.q = [int(x) for x in channel_map.split(",")]
        init = dict(ckpt=ckpt, scenario=scenario, n=1)
        self.steps = self.clamped = 0; self.max_abs = 0.0
        if source == "gpb":
            init.update(harness=gpb_harness, uav_root=uav_root)
        if source == "cf":
            init.update(uav_root=cf_uav_root or uav_root)
        self.srv = Server([python, os.path.join(HERE, SERVER[source])], init)
        self.prev = None

    def _state(self, obs):
        b = self.env.unwrapped
        if self.target == "gpb":
            s = np.asarray(b._getDroneStateVector(0), np.float64)
            pos, quat, vel, angw = s[0:3], s[3:7], s[10:13], s[13:16]
            first = int(b.step_counter) == 0
            goal = np.asarray(b.target_waypoint, np.float64) if (self.sc == "S2" and hasattr(b, "target_waypoint")) else None
        elif self.target == "cf":                                       # CrazyFlow: quaternion x, y, z, w, angular velocity in the BODY frame (measured) -> world
            import numpy as _np
            from scipy.spatial.transform import Rotation as _R
            pos, quat, vel = _np.asarray(b._get_pos(), _np.float64), _np.asarray(b._get_quat(), _np.float64), _np.asarray(b._get_vel(), _np.float64)
            angw = _R.from_quat(quat).apply(_np.asarray(b._get_ang_vel(), _np.float64))
            first = int(b.step_count) == 0
            goal = _np.asarray(b._target_waypoint, _np.float64) if (self.sc == "S2" and hasattr(b, "_target_waypoint")) else None
        else:                                                           # fm: the state comes from the observation alone
            o = np.asarray(obs, np.float64).ravel()
            quat, R = euler_zyx_to_quat(o[3], o[4], o[5])
            pos, vel, angw = o[0:3], o[6:9], R @ o[9:12]
            first = int(b._step_count) == 0
            goal = np.asarray(b._target, np.float64) if (self.sc == "S2" and hasattr(b, "_target")) else None
        return pos, quat, vel, angw, goal, first

    def predict(self, obs, deterministic=True):
        pos, quat, vel, angw, goal, first = self._state(obs)
        m = dict(cmd="act", pos=pos.reshape(1, 3), quat_xyzw=quat.reshape(1, 4), vel=vel.reshape(1, 3), ang_v=angw.reshape(1, 3))
        if self.source == "gpb":
            m.update(target=None if goal is None else goal.reshape(1, 3), prev_action=None if first else self.prev)
        else:
            m.update(goal=None if goal is None else goal.reshape(1, 3), first=first)
        self.srv.send(m)
        a_src = np.asarray(self.srv.recv()["action"], np.float64).reshape(4)
        self.prev = np.clip(a_src, -1, 1).astype(np.float32).reshape(1, 4)
        if self.source == "ilm":                                  # wrench action -> rotor commands (exact inverse), count the steps that leave the box
            rot = rotor_from_wrench(a_src); m = float(np.abs(rot).max())
            self.steps += 1; self.max_abs = max(self.max_abs, m); self.clamped += int(m > 1.0 + 1e-9)
            a_src = rot
        a = np.zeros(4, np.float32)
        for i in range(4):
            a[self.q[i]] = np.clip(a_src[i], -1.0, 1.0)
        return a.reshape(self.env.action_space.shape), None

    def stats(self):
        return dict(steps=self.steps, clamped_steps=self.clamped, clamp_fraction=(self.clamped / self.steps if self.steps else None), max_abs_rotor_command_before_clip=self.max_abs)

    def close(self):
        self.srv.close()


def make_model(env, args):
    if args.sim == "cf":
        return Tier2Model(env, args.sim, args.transfer_source, args.scenario, args.transfer_python, args.transfer_ckpt, args.transfer_map, getattr(args, "transfer_harness", None), getattr(args, "transfer_uav_root", None), getattr(args, "transfer_uav_root", None))
    return Tier2Model(env, args.sim, args.transfer_source, args.scenario, args.transfer_python, args.transfer_ckpt, args.transfer_map, getattr(args, "transfer_harness", None), getattr(args, "transfer_uav_root", None))


class IlTargetPolicy:
    """fm -> IsaacLab (matrix plant, rotor commands mixed): the IsaacLab evaluator's policy object. Source = a server (fm), source channel i drives IsaacLab channel q[i]; the four rotor commands are
    turned into the matrix body-wrench command by the exact map il_moment_from_rotor (inside the box, no clamp)."""
    def __init__(self, raw, source, python, ckpt, scenario, n, channel_map, gpb_harness=None, uav_root=None):
        self.raw, self.q, self.source = raw, [int(x) for x in channel_map.split(",")], source
        init = dict(ckpt=ckpt, scenario=scenario, n=n)
        if source == "gpb":
            init.update(harness=gpb_harness, uav_root=uav_root)
        if source == "cf":
            init.update(uav_root=uav_root)
        self.srv = Server([python, os.path.join(HERE, SERVER[source])], init)
        self.sc = scenario; self.prev = None

    def predict(self, obs, deterministic=True):
        try:
            first = int(self.raw.episode_length_buf.max()) == 0
        except Exception:
            first = False
        d = self.raw._robot.data; org = self.raw._terrain.env_origins
        g = (self.raw._target_w - org).detach().cpu().numpy().astype(np.float64) if (self.sc == "S2" and hasattr(self.raw, "_target_w")) else None
        m = dict(cmd="act", pos=(d.root_pos_w - org).detach().cpu().numpy().astype(np.float64), quat_xyzw=d.root_quat_w.detach().cpu().numpy().astype(np.float64),
                 vel=d.root_lin_vel_w.detach().cpu().numpy().astype(np.float64), ang_v=d.root_ang_vel_w.detach().cpu().numpy().astype(np.float64))
        if self.source == "gpb":
            m.update(target=g, prev_action=None if first else self.prev)
        else:
            m.update(goal=g, first=first)
        self.srv.send(m)
        a_src = np.clip(np.asarray(self.srv.recv()["action"], np.float64), -1.0, 1.0)
        self.prev = a_src.astype(np.float32)
        a_il = np.zeros_like(a_src)
        for i in range(4):
            a_il[:, self.q[i]] = a_src[:, i]
        return il_moment_from_rotor_batch(a_il).astype(np.float32), None
