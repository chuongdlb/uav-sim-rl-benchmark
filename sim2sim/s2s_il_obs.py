"""The IsaacLab (v6, deployed tree ~/uav_v6/uav_envs) observation of S1, S2 and S4 as a function of a canonical state, with the counters the env keeps (numpy, float32 like the env's tensors).
Transcribed from the DEPLOYED v6 env sources (not the older local copy: the deployed S1/S2 observation subtracts the terrain origin and clamps to +-10). Check A for this source is a replay of
real IsaacLab rollouts recorded in Kit (s2s_il_replay_check.py): this function must reproduce the env's own observation along them.

Order inside one control step, as in IsaacLab's DirectRLEnv.step: physics, _get_dones, _get_rewards (the counters below), then _get_observations: so `observe(cs, first=False)` updates the counters from the
state of this step and then returns the observation; `first=True` is the reset observation (counters at zero)."""
import math

import numpy as np

F = np.float32
S1_TARGET = np.array([4.0, 4.5, 3.0], F)
WAYPOINT_RADIUS = 0.3
REQUIRED_HOVER_STEPS = 30          # int(1.0 s / (sim.dt 1/240 * decimation 8))
GATES = np.array([[1.2, 1.0, 0.5], [-1.5, 3.2, 0.5], [1.8, 5.8, 0.5], [-2.0, 8.5, 0.5]], F)
GATE_W, GATE_T, GATE_H = 1.2, 0.5, 1.2
ARENA_X, Y_MAX, ARENA_Z, MAX_VEL, MAX_ANG = 6.0, 12.0, 3.0, 5.0, 10.0
MAX_EP_LEN = 600


def rpy_f32(q):
    """(n, 4) xyzw -> roll, pitch, yaw, each (n,), float32 (standard ZYX Euler, [-pi, pi])."""
    q = q.astype(np.float64)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll.astype(F), pitch.astype(F), yaw.astype(F)


def to_body(q, v):
    """(n, 4) xyzw, (n, 3) world vector -> body-frame vector R^T v, float32."""
    q = q.astype(np.float64); v = v.astype(np.float64)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                  np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                  np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)      # (n, 3, 3) body -> world
    return np.einsum("nji,nj->ni", r, v).astype(F)


class IlObs:
    def __init__(self, scenario, n):
        if scenario not in ("S1", "S2", "S3", "S4"):
            raise ValueError(scenario)
        self.sc, self.n = scenario, n
        self.reset_all()

    def reset_all(self):
        n = self.n
        self.hover = np.zeros(n, np.int32); self.success = np.zeros(n, bool)
        self.gate = np.zeros(n, np.int64); self.passed = np.zeros(n, np.int64); self.flags = np.zeros((n, len(GATES)), bool)
        self.t = np.zeros(n, np.int64)
        self.hist = np.zeros((self.n, 2, 4), F)          # S3: [a(n-1), a(n)] of the policy, clamped; the env's obs carries `_last_actions` = the action BEFORE the one just applied

    def push_action(self, a):
        """S3: record the policy's action of this step (call after observing, before the env steps); the next observation carries the one before it."""
        self.hist = np.stack([self.hist[:, 1], np.clip(np.asarray(a, F).reshape(self.n, 4), -1.0, 1.0)], axis=1)

    def observe(self, pos_local, quat_xyzw, vel_w, ang_w, goal_local=None, first=False):
        pos = pos_local.astype(F); vel = vel_w.astype(F)
        if first:
            self.reset_all()
        else:
            self.t += 1
            self._update(pos, quat_xyzw, vel, ang_w, goal_local)
        if self.sc == "S4":
            return self._obs_s4(pos, quat_xyzw, vel, ang_w)
        if self.sc == "S3":
            return self._obs_s3(pos, quat_xyzw, vel, ang_w)
        return self._obs_s1(pos, quat_xyzw, vel, ang_w, goal_local)

    # ---- counters (the env's _get_rewards)
    def _update(self, pos, q, vel, ang_w, goal):
        if self.sc == "S3":
            return
        if self.sc == "S4":
            self._gate_pass(pos)
            return
        tgt = self._goal(goal)
        lin_b = to_body(q, vel); ang_b = to_body(q, ang_w.astype(F))
        dist = np.linalg.norm(tgt - pos, axis=1)
        hovering = (dist < WAYPOINT_RADIUS) & (np.linalg.norm(lin_b, axis=1) < 1.0) & (np.linalg.norm(ang_b, axis=1) < 1.5)
        self.hover = np.where(hovering, self.hover + 1, 0).astype(np.int32)
        self.success |= (self.hover >= REQUIRED_HOVER_STEPS)

    def _gate_pass(self, pos):
        active = self.gate < len(GATES)
        idx = np.clip(self.gate, 0, len(GATES) - 1)
        g = GATES[idx]
        ok = active & (np.abs(pos[:, 0] - g[:, 0]) < GATE_W / 2) & (np.abs(pos[:, 1] - g[:, 1]) < GATE_T / 2) & (np.abs(pos[:, 2] - g[:, 2]) < GATE_H / 2)
        already = self.flags[np.arange(self.n), idx]
        passed = ok & ~already
        for i in np.where(passed)[0]:
            self.flags[i, idx[i]] = True; self.gate[i] += 1; self.passed[i] += 1

    def _goal(self, goal):
        if self.sc == "S1" or goal is None:
            return np.tile(S1_TARGET, (self.n, 1))
        return goal.astype(F)

    # ---- observations
    def _obs_s1(self, pos, q, vel, ang_w, goal):
        tgt = self._goal(goal)
        roll, pitch, yaw = rpy_f32(q)
        lin_b = to_body(q, vel); ang_b = to_body(q, ang_w.astype(F))
        goal_rel_b = to_body(q, tgt - pos)
        d = np.linalg.norm(tgt - pos, axis=1, keepdims=True).astype(F)
        gdir = (tgt - pos) / np.maximum(d, 1e-12)
        vel_align = (vel * gdir).sum(axis=1, keepdims=True).astype(F)
        hover_norm = np.clip(self.hover.astype(F) / REQUIRED_HOVER_STEPS, 0, 1)[:, None]
        at_goal = (d[:, 0] < WAYPOINT_RADIUS).astype(F)
        hovering = (self.hover > 0).astype(F)
        tilt = np.sqrt(roll ** 2 + pitch ** 2)
        flags = np.stack([(vel_align[:, 0] > 0.1).astype(F), at_goal, hovering, self.success.astype(F), (tilt > 0.5).astype(F), (np.linalg.norm(lin_b, axis=1) > 2.0).astype(F),
                          (pos[:, 2] < 0.5).astype(F), np.clip((np.abs(pos[:, 0]) > 8.0).astype(F) + (np.abs(pos[:, 1]) > 8.0).astype(F), 0, 1)], axis=1)
        obs = np.concatenate([pos, lin_b, np.stack([roll, pitch, yaw], 1), ang_b, goal_rel_b, d, vel_align, hover_norm, flags], axis=1)
        return np.nan_to_num(np.clip(obs, -10.0, 10.0)).astype(F)

    def _obs_s4(self, pos, q, vel, ang_w, _goal=None):
        roll, pitch, yaw = rpy_f32(q)
        ang = ang_w.astype(F)
        base = np.concatenate([np.stack([np.clip(pos[:, 0] / ARENA_X, -1, 1), np.clip(pos[:, 1] / Y_MAX, -1, 1), np.clip(pos[:, 2] / ARENA_Z, 0, 1)], 1),
                               np.clip(np.stack([roll, pitch, yaw], 1) / math.pi, -1, 1), np.clip(vel / MAX_VEL, -1, 1), np.clip(ang / MAX_ANG, -1, 1)], axis=1).astype(F)
        gi = np.zeros((self.n, 24), F)
        ng = len(GATES); maxd = 12.0
        tidx = np.clip(self.gate, 0, ng - 1); tpos = GATES[tidx]; active = self.gate < ng
        rel = tpos - pos; dist = np.linalg.norm(rel, axis=1); sd = np.maximum(dist, 0.1); direction = rel / sd[:, None]
        a3 = active[:, None]
        gi[:, 0:3] = np.where(a3, np.clip(rel / maxd, -1, 1), 0)
        gi[:, 3] = np.where(active, np.clip(dist / maxd, 0, 1), 0)
        gi[:, 4:7] = np.where(a3 & (dist > 0.1)[:, None], direction, 0)
        vm = np.linalg.norm(vel, axis=1); vdir = vel / np.maximum(vm, 0.1)[:, None]
        al = (vdir * direction).sum(axis=1)
        gi[:, 7] = np.where(active & (vm > 0.1), np.clip(al, -1, 1), 0)
        gi[:, 8] = self.gate.astype(F) / ng
        gi[:, 9] = self.passed.astype(F) / ng
        gi[:, 10] = (active & (dist < 2.0)).astype(F)
        gi[:, 11] = (active & (dist < 1.0)).astype(F)
        gi[:, 12] = np.clip((MAX_EP_LEN - self.t).astype(F) / MAX_EP_LEN, 0, 1)
        gi[:, 13] = np.where(active, np.clip((tpos[:, 1] - pos[:, 1]) / maxd, -1, 1), 0)
        gi[:, 14] = np.clip((0.5 - pos[:, 2]) / 2.0, -1, 1)
        gi[:, 15] = np.clip(vm / MAX_VEL, 0, 1)
        nidx = np.clip(self.gate + 1, 0, ng - 1); has_next = (self.gate + 1) < ng
        nrel = GATES[nidx] - pos
        gi[:, 16:19] = np.where(has_next[:, None], np.clip(nrel / maxd, -1, 1), 0)
        gi[:, 19] = np.clip(pos[:, 1] / GATES[-1, 1], -0.5, 1.5)
        tilt = np.sqrt(roll ** 2 + pitch ** 2)
        gi[:, 20] = np.clip(1.0 - tilt / math.pi, 0, 1)
        gi[:, 21] = np.clip(vel[:, 2] / 3.0, -1, 1)
        gi[:, 22] = np.clip(np.linalg.norm(ang, axis=1) / MAX_ANG, 0, 1)
        gi[:, 23] = np.where(active, np.clip(np.linalg.norm(rel[:, :2], axis=1) / maxd, 0, 1), 0)
        return np.nan_to_num(np.clip(np.concatenate([base, gi], axis=1), -10.0, 10.0)).astype(F)

    def _obs_s3(self, pos, q, vel, ang_w):
        """IsaacLab S3 (deployed s3_figure8/env.py): 24 numbers; the figure-8 reference at t = episode_length_buf * step_dt (counted here)."""
        t = self.t.astype(np.float64) / 30.0
        om = 2.0 * math.pi / 20.0
        tgt = np.stack([2.0 * np.sin(om * t), 1.5 * np.sin(2.0 * om * t), np.full_like(t, 1.0)], axis=1).astype(F)
        roll, pitch, yaw = rpy_f32(q)
        ang = ang_w.astype(F)
        nrm = np.linalg.norm(ang, axis=1, keepdims=True)
        ang_n = ang / np.clip(nrm, 1e-6, 2.0)
        rel = tgt - pos
        rel_clip = np.clip(rel / 6.0, -1, 1)
        dist = np.minimum(np.linalg.norm(rel, axis=1, keepdims=True), 6.0) / 6.0
        obs = np.concatenate([np.clip(pos[:, :2] / 6.0, -1, 1), np.clip(pos[:, 2:3] / 4.0, 0, 1), q.astype(F), np.clip(np.stack([roll, pitch], 1) / 1.2, -1, 1),
                              (np.clip(yaw, -math.pi, math.pi) / math.pi)[:, None], np.clip(vel[:, :2] / 4.0, -1, 1), np.clip(vel[:, 2:3] / 2.0, -1, 1), ang_n,
                              self.hist[:, 0], rel_clip, dist], axis=1)
        return np.nan_to_num(np.clip(obs, -10.0, 10.0)).astype(F)
