"""Stage 3 gpb-side transfer model: the IsaacLab MATRIX policy (body-wrench action [collective, mx, my, mz]) driving gpb. The env's own first step on a wrench action is clamp(-1, 1) (IsaacLab _pre_physics_step); the clamped
wrench action is then mapped to rotor commands by the exact inverse of the rotor -> wrench mixer (rotor_k = c + r Y_k - p X_k + y S_k), which can leave [-1, 1] when |c| + |r| + |p| + |y| > 1: such a step is counted as
a clamp step (the rotor command is then clipped at +-1, as gpb's own action clip does) and the fraction is recorded per run (`stats()`, written into the payload)."""
import numpy as np
from s2s_gpb_target import TransferModel

IL_X = (+1.0, -1.0, -1.0, +1.0)
IL_Y = (+1.0, +1.0, -1.0, -1.0)
IL_S = (+1.0, -1.0, +1.0, -1.0)


def rotor_from_wrench(a):
    c, r, p, y = [float(v) for v in np.clip(np.asarray(a, np.float64).reshape(4), -1.0, 1.0)]
    return np.array([c + r * IL_Y[k] - p * IL_X[k] + y * IL_S[k] for k in range(4)])


class TransferModel3(TransferModel):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.steps = 0; self.clamped = 0; self.max_abs = 0.0

    def predict(self, obs, deterministic=True):
        b = self.env.unwrapped
        s = np.asarray(b._getDroneStateVector(0), np.float64)
        goal = np.asarray(b.target_waypoint, np.float64).reshape(1, 3) if hasattr(b, "target_waypoint") else None
        first = int(b.step_counter) == 0
        self._send(dict(cmd="act", pos=s[0:3].reshape(1, 3), quat_xyzw=s[3:7].reshape(1, 4), vel=s[10:13].reshape(1, 3), ang_v=s[13:16].reshape(1, 3), goal=goal, first=first))
        a_wrench = np.asarray(self._recv()["action"], np.float64).reshape(4)
        rot = self.map_action(a_wrench)                          # rotor commands in the IsaacLab channel order
        a = np.array([rot[self.q[i]] for i in range(4)], np.float32)
        return a.reshape(self.env.action_space.shape), None

    def map_action(self, a_il):
        rot = rotor_from_wrench(a_il)
        self.steps += 1
        m = float(np.abs(rot).max()); self.max_abs = max(self.max_abs, m)
        if m > 1.0 + 1e-9:
            self.clamped += 1
        return np.clip(rot, -1.0, 1.0)

    def stats(self):
        return dict(steps=self.steps, clamped_steps=self.clamped, clamp_fraction=(self.clamped / self.steps if self.steps else None), max_abs_rotor_command_before_clip=self.max_abs)
