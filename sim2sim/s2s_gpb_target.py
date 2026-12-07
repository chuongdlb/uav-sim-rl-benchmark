"""gpb-side (target) half of the IsaacLab -> gpb transfer, for the gpb evaluator (gpb venv): a model object with `.predict(obs, deterministic)` that sends the gpb env's state to the IsaacLab policy server
(s2s_il_server.py in the il6 venv) and maps the returned rotor commands to gpb channels (gpb channel i takes IsaacLab channel q[i]; the map 3,2,1,0 is its own inverse). The policy ignores the gpb
observation: it sees the IsaacLab observation computed from the gpb state."""
import os, pickle, struct, subprocess, sys
import numpy as np


class TransferModel:
    def __init__(self, env, python, ckpt, scenario, channel_map, here):
        self.env = env; self.q = [int(x) for x in channel_map.split(",")]
        self.p = subprocess.Popen([python, os.path.join(here, "s2s_il_server.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr)
        self._send(dict(ckpt=ckpt, scenario=scenario, n=1))
        r = self._recv()
        if not r or not r.get("ready"):
            raise RuntimeError("the IsaacLab policy server did not become ready")

    def _send(self, o):
        b = pickle.dumps(o, protocol=4); self.p.stdin.write(struct.pack("<Q", len(b)) + b); self.p.stdin.flush()

    def _recv(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return None
        (n,) = struct.unpack("<Q", h); return pickle.loads(self.p.stdout.read(n))

    def predict(self, obs, deterministic=True):
        b = self.env.unwrapped
        s = np.asarray(b._getDroneStateVector(0), np.float64)
        goal = None
        if hasattr(b, "target_waypoint") and self.env_scenario_has_goal():
            goal = np.asarray(b.target_waypoint, np.float64).reshape(1, 3)
        first = int(b.step_counter) == 0
        self._send(dict(cmd="act", pos=s[0:3].reshape(1, 3), quat_xyzw=s[3:7].reshape(1, 4), vel=s[10:13].reshape(1, 3), ang_v=s[13:16].reshape(1, 3), goal=goal, first=first))
        a_il = np.asarray(self._recv()["action"], np.float64).reshape(4)
        a = np.array([a_il[self.q[i]] for i in range(4)], np.float32)
        return a.reshape(self.env.action_space.shape), None

    def env_scenario_has_goal(self):
        return True            # S1 and S2 read the goal; S4's adapter ignores it (its gates are the adapter's own, identical to gpb's)

    def close(self):
        try:
            self._send({"cmd": "bye"}); self.p.wait(timeout=30)
        except Exception:
            pass
