"""Task 6: hub 'pas' branches — pure attribute reads via mock envs (no sim). Proves active_goal,
extract_state, min_clearance and SpawnJitter accept 'pas' with cf-shaped attrs, and (via the full
gate) that the one-token tuple extensions don't regress the other sims."""
import sys
import types
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablation_train import SpawnJitter, active_goal, extract_state, min_clearance


def _mock(**kw):
    return types.SimpleNamespace(**kw)


def test_active_goal_pas_s1():
    env = _mock(TARGET_WAYPOINT=np.array([4.0, 4.5, 3.0]))
    assert np.allclose(active_goal(env, "pas", "S1"), [4.0, 4.5, 3.0])


def test_active_goal_pas_s3_time_source():
    env = _mock(step_count=60, CTRL_FREQ=30,
                _figure8_target=lambda t: (np.array([t, 0.0, 1.0]), None))
    assert np.allclose(active_goal(env, "pas", "S3"), [2.0, 0.0, 1.0])


def test_active_goal_pas_s4_and_s6_gate_index():
    env = _mock(gate_positions=np.array([[0, 0, 1.0], [2, 0, 1.0]]),
                current_target_gate=1, current_gate=0)
    assert np.allclose(active_goal(env, "pas", "S4"), [2, 0, 1.0])   # S4 -> current_target_gate
    assert np.allclose(active_goal(env, "pas", "S6"), [0, 0, 1.0])   # S6 -> current_gate


def test_extract_state_pas():
    env = _mock(_get_pos=lambda: np.array([1., 2., 3.]), _get_vel=lambda: np.array([.1, .2, .3]),
                _get_rpy=lambda: np.array([0.05, -0.02, 0.4]))
    pos, vel, roll, pitch = extract_state(env, None, "pas")
    assert np.allclose(pos, [1, 2, 3]) and roll == 0.05 and pitch == -0.02


def test_min_clearance_pas():
    env = _mock(_obs_positions=np.array([[1.0, 0.0, 0.0]]), _obs_radii=np.array([0.4]))
    assert abs(min_clearance(np.array([0., 0., 1.]), env, "pas") - 0.6) < 1e-9


class _PasStub(gym.Env):
    def __init__(self):
        self._initial_pos = np.array([0.0, 0.0, 0.5])
        self.action_space = gym.spaces.Box(-1, 1, (3,), np.float32)
        self.observation_space = gym.spaces.Box(-1, 1, (3,), np.float32)

    def reset(self, **k):
        return np.zeros(3, np.float32), {}

    def step(self, a):
        return np.zeros(3, np.float32), 0.0, False, False, {}


def test_spawn_jitter_pas_mutates_initial_pos():
    e = _PasStub()
    w = SpawnJitter(e, "pas", jitter=0.1, seed=0)
    before = e._initial_pos.copy()
    w.reset()
    assert not np.allclose(e._initial_pos, before)   # jitter applied to the teleport target
    assert e._initial_pos[2] >= 0.1                  # floor clamp
