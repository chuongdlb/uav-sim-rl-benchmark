"""IL-side (target) half of the gpb -> IsaacLab transfer: a policy object for the IsaacLab evaluator (`.predict(obs, deterministic)` like an SB3 model) that runs the gpb source policy in a server
subprocess (s2s_gpb_server.py, gpb venv) and maps its rotor actions onto the target's command.

Per control step: the target's state (position relative to the env origin, quaternion as x y z w, world velocity and angular velocity, the active goal) goes to the server, which returns the source
policy's four rotor actions in the SOURCE channel order; channel i of the source drives channel q[i] of the IsaacLab rotor order (the signed-permutation map `find_channel_map` found from the measured
mixer signatures, step 0), and the IsaacLab matrix plant takes the four rotor commands as the body-moment command through the exact map `il_moment_from_rotor` (always inside the box: no clamp).
"""
import pickle
import struct
import subprocess
import sys

import numpy as np

IL_X = (+1.0, -1.0, -1.0, +1.0)
IL_Y = (+1.0, +1.0, -1.0, -1.0)
IL_S = (+1.0, -1.0, +1.0, -1.0)


def il_moment_from_rotor_batch(a):
    """(n, 4) rotor commands in the IsaacLab channel order -> (n, 4) [collective, mx, my, mz]; the exact inverse of il_interface.equivalent_moment_action."""
    a = np.asarray(a, np.float64)
    y = np.array(IL_Y); x = np.array(IL_X); s = np.array(IL_S)
    return np.stack([a.mean(axis=1), (a * y).mean(axis=1), -(a * x).mean(axis=1), (a * s).mean(axis=1)], axis=1)


def to_il_order(a_src, q):
    """Source channel i -> IsaacLab channel q[i]."""
    out = np.zeros_like(a_src)
    for i in range(4):
        out[:, q[i]] = a_src[:, i]
    return out


class Server:
    def __init__(self, cmd, init):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr)
        self.send(init)
        r = self.recv()
        if not r or not r.get("ready"):
            raise RuntimeError("the policy server did not become ready")
        self.obs_dim = r["obs_dim"]

    def send(self, o):
        b = pickle.dumps(o, protocol=4)
        self.p.stdin.write(struct.pack("<Q", len(b)) + b)
        self.p.stdin.flush()

    def recv(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return None
        (n,) = struct.unpack("<Q", h)
        return pickle.loads(self.p.stdout.read(n))

    def close(self):
        try:
            self.send({"cmd": "bye"})
            self.p.wait(timeout=30)
        except Exception:
            pass


class TransferPolicy:
    def __init__(self, raw, server, channel_map, goal_from_env=True):
        self.raw, self.server, self.q = raw, server, tuple(channel_map)
        self.goal_from_env = goal_from_env
        self.prev = None
        self.steps = 0

    def state(self):
        d = self.raw._robot.data
        org = self.raw._terrain.env_origins
        pos = (d.root_pos_w - org).detach().cpu().numpy().astype(np.float64)
        quat = d.root_quat_w.detach().cpu().numpy().astype(np.float64)         # IsaacLab 6.1.14 stores (x, y, z, w) already (found by the first smoke: a w-first conversion flew the drone upside down)
        vel = d.root_lin_vel_w.detach().cpu().numpy().astype(np.float64)
        angv = d.root_ang_vel_w.detach().cpu().numpy().astype(np.float64)
        tgt = None
        if self.goal_from_env and hasattr(self.raw, "_target_w"):
            tgt = (self.raw._target_w - org).detach().cpu().numpy().astype(np.float64)
        return dict(pos=pos, quat_xyzw=quat, vel=vel, ang_v=angv, target=tgt)

    def predict(self, obs, deterministic=True):
        try:
            if int(self.raw.episode_length_buf.max()) == 0:      # the evaluator zeroes the phases at the start of every rollout
                self.prev = None
        except Exception:
            pass
        m = dict(self.state(), cmd="act", prev_action=self.prev)
        self.server.send(m)
        r = self.server.recv()
        a_src = np.clip(np.asarray(r["action"], np.float64), -1.0, 1.0)
        self.prev = a_src.astype(np.float32)
        self.steps += 1
        return il_moment_from_rotor_batch(to_il_order(a_src, self.q)).astype(np.float32), None
