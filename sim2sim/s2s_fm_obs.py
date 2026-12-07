"""The Flightmare (v6, deployed ~/uav_v6/flightmare) observation of S1, S2 and S4 as a function of a canonical state, with the counters the scenario wrappers keep (numpy, float32). Transcribed from
flightmare_gym/scenarios/{static_waypoint, random_waypoint, gate_racing}.py and quadrotor_env.cpp getObs: base 12 = position, `eulerAngles(2, 1, 0)` of the body rotation (measured to be the principal ZYX solution, see eigen_euler_zyx),
world velocity, BODY angular velocity; then the scenario extras (7 numbers on S1/S2, 12 on S4). Check A is a replay of real Flightmare rollouts (s2s_fm_replay_check.py).

Order in the wrapper's step: counters first (step count, hover counter / gate crossing), then the observation of the same step; `first=True` is the reset observation."""
import numpy as np

F = np.float32
S1_TARGET = np.array([4.0, 4.5, 3.0], F)
SIM_DT = 1.0 / 30.0
EPISODE_LEN_SEC = 20.0
GATES = np.array([[1.2, 1.0, 0.5], [-1.5, 3.2, 0.5], [1.8, 5.8, 0.5], [-2.0, 8.5, 0.5]], F)
GATE_T_HALF, GATE_W_HALF, GATE_H_HALF = 0.2, 0.6, 0.6
RADIUS = 0.5
HOVER_S = {"S1": 1.0, "S2": 1.5}


def rot_from_quat_xyzw(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def eigen_euler_zyx(R):
    """The Flightmare build's `eulerAngles(2, 1, 0)` is the PRINCIPAL ZYX solution (yaw in (-pi, pi], pitch in [-pi/2, pi/2], roll in (-pi, pi]) -- found by the first check A, which disproved the
    [0, pi] first-angle branch of Eigen 3.3.7+/3.4 (the real observation holds yaw = -2e-4, not pi - 2e-4)."""
    yaw = np.arctan2(R[1, 0], R[0, 0])
    pitch = np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))
    roll = np.arctan2(R[2, 1], R[2, 2])
    return np.array([yaw, pitch, roll])


class FmObs:
    def __init__(self, scenario, n=1):
        if scenario not in ("S1", "S2", "S3", "S4"):
            raise ValueError(scenario)
        self.sc, self.n = scenario, n
        self.reset_all()

    def reset_all(self):
        n = self.n
        self.step_count = np.zeros(n, np.int64); self.hover = np.zeros(n, np.int64)
        self.gate = np.zeros(n, np.int64); self.passed = np.zeros(n, np.int64); self.flags = np.zeros((n, len(GATES)), bool)
        self.prev_pos = np.tile(np.array([0.0, 0.0, 0.5], F), (n, 1))

    def raw(self, pos, quat_xyzw, vel_w, ang_w):
        out = np.zeros((len(pos), 12), np.float64)
        for i in range(len(pos)):
            R = rot_from_quat_xyzw(quat_xyzw[i])
            out[i, 0:3] = pos[i]; out[i, 3:6] = eigen_euler_zyx(R); out[i, 6:9] = vel_w[i]; out[i, 9:12] = R.T @ np.asarray(ang_w[i], np.float64)
        return out.astype(F)

    def observe(self, pos, quat_xyzw, vel_w, ang_w, goal=None, first=False):
        raw = self.raw(np.asarray(pos, np.float64), quat_xyzw, np.asarray(vel_w, np.float64), ang_w)
        if first:
            self.reset_all()
            if self.sc == "S4":
                self.prev_pos = np.tile(np.array([0.0, 0.0, 0.5], F), (self.n, 1))
        else:
            self.step_count += 1
            self._update(raw, goal)
        return self._extend(raw, goal)

    def _target(self, goal):
        return np.tile(S1_TARGET, (self.n, 1)) if self.sc == "S1" or goal is None else np.asarray(goal, F)

    def _update(self, raw, goal):
        pos = raw[:, 0:3]
        if self.sc == "S3":
            return
        if self.sc == "S4":
            for i in range(self.n):
                for g in range(len(GATES)):
                    if self.flags[i, g]:
                        continue
                    gp = GATES[g]; py, cy = float(self.prev_pos[i, 1]), float(pos[i, 1])
                    crossed = (py < gp[1] - GATE_T_HALF and cy >= gp[1] + GATE_T_HALF) or (py < gp[1] and cy >= gp[1])
                    if crossed and abs(pos[i, 0] - gp[0]) < GATE_W_HALF and abs(pos[i, 2] - gp[2]) < GATE_H_HALF:
                        self.flags[i, g] = True
                        if g == self.gate[i]:
                            self.gate[i] += 1; self.passed[i] += 1
            self.prev_pos = pos.copy()
            return
        tgt = self._target(goal)
        dist = np.linalg.norm(pos - tgt, axis=1); vm = np.linalg.norm(raw[:, 6:9], axis=1); wm = np.linalg.norm(raw[:, 9:12], axis=1)
        tilt = np.minimum(wm / 5.0, 1.0)
        for i in range(self.n):
            if dist[i] <= RADIUS:
                if vm[i] < 0.4 and wm[i] < 0.8 and tilt[i] < 0.3:
                    self.hover[i] += 1
                else:
                    self.hover[i] = max(0, self.hover[i] - 1)
            else:
                self.hover[i] = 0

    def _extend(self, raw, goal):
        pos, vel = raw[:, 0:3], raw[:, 6:9]
        t_rem = (np.maximum(0.0, EPISODE_LEN_SEC - self.step_count * SIM_DT) / EPISODE_LEN_SEC).astype(F)
        if self.sc == "S3":
            t = self.step_count * SIM_DT
            om = 2.0 * np.pi / EPISODE_LEN_SEC
            tgt = np.stack([2.0 * np.sin(om * t), 1.5 * np.sin(2.0 * om * t), np.full(t.shape, 1.0)], axis=1)
            rel = tgt - pos; rc = np.clip(rel / 12.0, -1.0, 1.0); nd = np.minimum(np.linalg.norm(rel, axis=1) / 12.0, 1.0)
            extra = np.concatenate([rc, nd[:, None]], axis=1).astype(F)
        elif self.sc != "S4":
            tgt = self._target(goal); rel = (tgt - pos).astype(F); dist = np.linalg.norm(tgt - pos, axis=1).astype(F)
            inr = (dist <= RADIUS).astype(F); hp = np.minimum(self.hover * SIM_DT / HOVER_S[self.sc], 1.0).astype(F)
            extra = np.concatenate([rel, dist[:, None], inr[:, None], hp[:, None], t_rem[:, None]], axis=1)
        else:
            extra = np.zeros((self.n, 12), F)
            for i in range(self.n):
                cg = self.gate[i]
                gp = GATES[cg] if cg < len(GATES) else GATES[-1]
                rel = gp - pos[i]; d = float(np.linalg.norm(rel))
                nxt = GATES[min(cg + 1, len(GATES) - 1)]; reln = nxt - pos[i]
                vm = float(np.linalg.norm(vel[i]))
                va = float(np.dot(vel[i] / vm, rel / d)) if vm > 1e-6 and d > 1e-6 else 0.0
                extra[i] = [rel[0], rel[1], rel[2], d, 0.0, 0.0, reln[0], reln[1], reln[2], va, t_rem[i], 0.0]
        return np.concatenate([raw, extra], axis=1).astype(F)
