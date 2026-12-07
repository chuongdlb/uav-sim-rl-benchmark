"""The companion distance measured against the goal active at the START of the step.

Several scenarios advance the active goal the moment the drone enters an acceptance
region WIDER than the 0.5 m reach threshold -- gpb S5 terminates at GOAL_RADIUS 0.8,
the S7 checkpoints use a 0.6 m capture radius on every sim, cf S6 a 0.6 m sphere,
il S6 a |dy| < 0.55 box. Measured against active_goal() after the step, the per-episode
minimum can then never fall below that radius, so Reach reports the env's progression
convention rather than flight quality. harm_distance_pre measures the closest approach
to the goal the drone was actually flying at.

It is recorded ALONGSIDE harm_distance, never in place of it, and must not perturb the
reward -- these tests pin both halves of that.
"""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_train import HarmonizedReward   # noqa: E402

GATE0 = np.array([0.0, 2.0, 1.0])
GATE1 = np.array([0.0, 9.0, 1.0])            # 7 m further on
ADVANCE_RADIUS = 0.6                          # wider than the 0.5 m reach threshold


class FakeGpbGateEnv(gym.Env):
    """Minimal gpb-shaped S6 env: advances its gate index at ADVANCE_RADIUS."""

    def __init__(self, track):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float64)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.gate_positions = [GATE0.copy(), GATE1.copy()]
        self.current_target_gate = 0
        # far away: S6 is an AVOID scenario, so min_clearance() runs every step;
        # keep the field clear of the 0.5 m band so no penalty perturbs the reward.
        self.obstacle_positions = np.array([[20.0, 20.0, 0.0], [25.0, 25.0, 0.0]])
        self.OBSTACLE_RADIUS = 0.3
        self._track = [np.asarray(p, dtype=np.float64) for p in track]
        self._i = 0
        self._pos = self._track[0].copy()

    def _getDroneStateVector(self, _n):
        s = np.zeros(20)
        s[0:3] = self._pos
        return s

    def reset(self, seed=None, options=None):
        self._i = 0
        self._pos = self._track[0].copy()
        self.current_target_gate = 0
        return self._pos.astype(np.float64), {}

    def step(self, action):
        self._i = min(self._i + 1, len(self._track) - 1)
        self._pos = self._track[self._i].copy()
        gate = self.gate_positions[min(self.current_target_gate, 1)]
        if np.linalg.norm(self._pos - gate) < ADVANCE_RADIUS:
            self.current_target_gate = min(self.current_target_gate + 1, 1)
        done = self._i >= len(self._track) - 1
        return self._pos.astype(np.float64), 0.0, done, False, {}


def _rollout(track):
    """Run the wrapper over a scripted position track; return the two distance lists."""
    env = HarmonizedReward(FakeGpbGateEnv(track), sim="gpb", scenario="S6",
                           reward_mode="dnorm")
    env.reset()
    post, pre, rewards = [], [], []
    for _ in range(len(track) - 1):
        _o, r, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
        post.append(info["harm_distance"])
        pre.append(info["harm_distance_pre"])
        rewards.append(r)
        if term or trunc:
            break
    return post, pre, rewards


# A straight run at gate 0: 1.0 m out, 0.7 m out, then 0.4 m out -- inside the 0.6 m
# acceptance radius, so the env flips to gate 1 on that same step.
APPROACH = [GATE0 + [0, -1.5, 0], GATE0 + [0, -1.0, 0], GATE0 + [0, -0.7, 0],
            GATE0 + [0, -0.4, 0]]


def test_post_step_distance_cannot_see_below_the_acceptance_radius():
    post, _pre, _r = _rollout(APPROACH)
    # The closest approach the headline metric can observe is the step BEFORE the
    # index advanced -- 0.7 m, which is outside the 0.5 m reach gate.
    assert min(post) == pytest.approx(0.7, abs=1e-9)
    assert min(post) > 0.5, "headline min would have to be >= the 0.6 m advance radius"


def test_pre_step_distance_records_the_real_closest_approach():
    _post, pre, _r = _rollout(APPROACH)
    assert min(pre) == pytest.approx(0.4, abs=1e-9)
    assert min(pre) < 0.5, "the drone did fly inside the reach gate of the goal it chased"


def test_the_two_metrics_disagree_only_where_the_index_advances():
    post, pre, _r = _rollout(APPROACH)
    assert post[:-1] == pytest.approx(pre[:-1])      # identical until the flip
    assert post[-1] > 6.0                            # post-flip: distance to gate 1
    assert pre[-1] == pytest.approx(0.4, abs=1e-9)


def test_identical_when_the_goal_never_advances():
    # Same wrapper, a track that stays well outside the acceptance radius: the
    # companion field must be exactly the headline field, i.e. purely additive.
    far = [GATE0 + [0, -5.0, 0], GATE0 + [0, -4.0, 0], GATE0 + [0, -3.0, 0]]
    post, pre, _r = _rollout(far)
    assert post == pytest.approx(pre)


def test_reward_is_untouched_by_the_added_measurement():
    # The reward must still be computed from the POST-step goal. Reconstruct the
    # alive+shaping terms for the final step by hand and compare.
    _post, _pre, rewards = _rollout(APPROACH)
    d0 = float(np.linalg.norm(APPROACH[0] - GATE0))          # dnorm denominator
    d_last = float(np.linalg.norm(APPROACH[-1] - GATE1))     # post-flip distance
    d_prev = float(np.linalg.norm(APPROACH[-2] - GATE0))
    dn, prev = d_last / d0, d_prev / d0
    prog = max(-2.0, min(2.0, prev - dn))
    alt = abs(float(APPROACH[-1][2] - GATE1[2])) / d0
    expect = (-0.3 * dn) + (5.0 * prog) + (-0.3 * alt) + 1.0 - 30.0   # terminal, d > 0.5
    assert rewards[-1] == pytest.approx(expect, abs=1e-6)


def test_field_is_present_on_every_step():
    _post, pre, _r = _rollout(APPROACH)
    assert len(pre) == len(APPROACH) - 1
    assert all(np.isfinite(p) for p in pre)
