"""--cf_vec hub integration: the pure-Python parts that can be checked without crazyflow/SB3.

  * PPO minibatch rule for the vectorised regime (IsaacLab's largest-pow2-divisor-capped-4096)
    and TD3 gradient_steps = n_envs -- and that BOTH fall back to the hub's historical values
    (256 / 1) when --cf_vec is off, so no existing invocation changes.
  * The new flags default off / inert.
  * build_env(env_factory=...) hands the injected env through the same wrapper chain.
  * shared_vec_env's pure helpers: attitude layout by crazyflow version, and the vectorised action
    mapping is bit-identical to CrazyFlowBaseEnv.step's per-env arithmetic.
"""
import importlib.util
import os
import sys

import numpy as np
import gymnasium as gym
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ablation_train as at  # noqa: E402


def _repo_root():
    d = os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):
        parent = os.path.dirname(d)
        assert parent != d, "no .git marker above the tests directory"
        d = parent
    return d


def _load_shared_vec_env():
    # By file path, bypassing crazyflow_envs/__init__.py (which imports jax at module level).
    path = os.path.join(_repo_root(), "crazyflow_envs", "shared_vec_env.py")
    spec = importlib.util.spec_from_file_location("shared_vec_env_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- PPO / TD3 constructor rules --------------------------------------------------------------

def test_ppo_batch_size_pow2_rule():
    assert at.ppo_batch_size(128 * 64) == 4096      # the campaign rollout: 8,192 -> cap
    assert at.ppo_batch_size(4 * 2048) == 4096      # CPU-path rollout would also cap (rule only)
    assert at.ppo_batch_size(64 * 16) == 1024       # exact power of two below the cap
    assert at.ppo_batch_size(100 * 64) == 256       # 6400 = 2^8 * 25 -> 256
    assert at.ppo_batch_size(7) == 1
    assert at.ppo_batch_size(1) == 1


def test_ppo_minibatch_is_inert_without_cf_vec():
    assert at.ppo_minibatch(False, 4, 2048) == 256
    assert at.ppo_minibatch(False, 128, 64) == 256
    assert at.ppo_minibatch(True, 128, 64) == 4096
    assert at.ppo_minibatch(True, 64, 16) == 1024
    # explicit override applies only under --cf_vec; 0 means "the rule"
    assert at.ppo_minibatch(True, 128, 64, override=256) == 256
    assert at.ppo_minibatch(True, 128, 64, override=0) == 4096
    assert at.ppo_minibatch(False, 128, 64, override=1024) == 256


def test_td3_gradient_steps_is_inert_without_cf_vec():
    assert at.td3_gradient_steps(False, 1) == 1
    assert at.td3_gradient_steps(False, 64) == 1
    assert at.td3_gradient_steps(True, 64) == 64
    assert at.td3_gradient_steps(True, 1) == 1


# --- CLI defaults -------------------------------------------------------------------------------

def test_cli_flags_default_off():
    args = at.build_parser().parse_args(
        ["--sim", "cf", "--scenario", "S1", "--algo", "ppo", "--out", "/tmp/x"])
    assert args.cf_vec is False
    assert args.cf_sim_device == "cuda"
    assert args.eval_freq_steps == 15_000      # the campaign cadence, unchanged
    assert args.ppo_batch_size == 0
    assert args.n_steps == 2048 and args.n_envs == 0 and args.device == "cpu"


def test_cli_cf_vec_parses():
    args = at.build_parser().parse_args(
        ["--sim", "cf", "--scenario", "S1", "--algo", "ppo", "--out", "/tmp/x",
         "--cf_vec", "--n_envs", "128", "--n_steps", "64", "--device", "cuda"])
    assert args.cf_vec and args.n_envs == 128 and args.n_steps == 64


# --- build_env(env_factory=...) ------------------------------------------------------------------

class _FakeCf(gym.Env):
    """Minimal stand-in exposing the hub-facing attrs of the cf S1 env."""
    TARGET_WAYPOINT = np.array([4.0, 4.5, 3.0])
    CTRL_FREQ = 30

    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (16,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (4,), np.float32)
        self._initial_pos = np.array([0.0, 0.0, 0.5])
        self._pos = self._initial_pos.copy()
        self.resets = 0

    def _get_pos(self): return self._pos.copy()
    def _get_vel(self): return np.zeros(3)
    def _get_rpy(self): return np.zeros(3)
    def _get_ang_vel(self): return np.zeros(3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        self._pos = self._initial_pos.copy()
        return np.zeros(16, np.float32), {}

    def step(self, action):
        self._pos = self._pos + np.array([0.1, 0.1, 0.0])
        return np.zeros(16, np.float32), 0.0, False, False, {}


def test_build_env_env_factory_wraps_injected_env():
    fake = _FakeCf()
    e = at.build_env("cf", "S1", "ppo", "dnorm", False, seed=1, rank=3, env_factory=lambda: fake)
    assert isinstance(e, at.HarmonizedReward)
    assert e.unwrapped is fake
    assert fake.resets == 1                      # the warm-up reset ran through the chain
    assert e._d0 is not None and e._d0 > 0       # and primed the reward wrapper's d0
    _, r, _, _, info = e.step(np.zeros(4, np.float32))
    assert "harm_distance" in info and np.isfinite(r)


# --- shared_vec_env pure helpers -----------------------------------------------------------------

def test_attitude_layout_by_version():
    sv = _load_shared_vec_env()
    assert sv.attitude_layout("0.0.2") == (0, 1, 2, 3)     # [thrust, roll, pitch, yaw] native
    assert sv.attitude_layout("0.0.9") == (0, 1, 2, 3)
    assert sv.attitude_layout("0.1.0") == (1, 2, 3, 0)     # reorder landed in 0.1.0
    assert sv.attitude_layout("0.3.2") == (1, 2, 3, 0)
    assert sv.attitude_layout("1.0.0") == (1, 2, 3, 0)


def test_map_actions_matches_base_env_arithmetic():
    sv = _load_shared_vec_env()
    low = np.array([0.0, -0.5, -0.5, -0.5], dtype=np.float32)
    high = np.array([0.6, 0.5, 0.5, 0.5], dtype=np.float32)
    rng = np.random.default_rng(0)
    acts = rng.uniform(-1.5, 1.5, size=(32, 4)).astype(np.float32)
    # the per-env path, verbatim from CrazyFlowBaseEnv.step
    ref = []
    for a in acts:
        a = np.clip(a, -1.0, 1.0).astype(np.float32)
        ref.append(low + (a + 1.0) * 0.5 * (high - low))
    ref = np.stack(ref)
    out = sv.map_actions(acts, low, high, (0, 1, 2, 3))
    assert out.dtype == np.float32
    assert np.array_equal(out, ref)                          # bit-identical, not just close
    out032 = sv.map_actions(acts, low, high, (1, 2, 3, 0))
    assert np.array_equal(out032, ref[:, [1, 2, 3, 0]])      # the 0.3.x remap
    assert np.all(out[:, 0] >= 0.0) and np.all(out[:, 0] <= 0.6)


# --- reviewer follow-ups: argument check, resume mismatch, the facade's guarded Sim ----------------

def _args(*extra):
    return at.build_parser().parse_args(["--sim", "cf", "--scenario", "S1", "--algo", "ppo", "--out", "/tmp/x", *extra])


def test_cf_vec_requires_explicit_world_count():
    assert at.check_cf_vec_args(_args()) is None                      # flag off: nothing to check
    assert "--n_envs" in at.check_cf_vec_args(_args("--cf_vec"))       # on, no world count -> error
    assert at.check_cf_vec_args(_args("--cf_vec", "--n_envs", "128")) is None
    bad = at.build_parser().parse_args(["--sim", "gpb", "--scenario", "S1", "--algo", "ppo", "--out", "/tmp/x", "--cf_vec"])
    assert "--sim cf" in at.check_cf_vec_args(bad)


class _Model:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_resume_mismatch_detects_topology_change():
    ppo_ckpt = _Model(n_steps=2048, batch_size=256)                   # a CPU-path checkpoint
    assert at.resume_mismatch(ppo_ckpt, "ppo", False, 4, 2048, 0) == {}
    bad = at.resume_mismatch(ppo_ckpt, "ppo", True, 128, 64, 0)       # relaunched as 128x64 --cf_vec
    assert bad == {"n_steps": (2048, 64), "batch_size": (256, 4096)}
    vec_ckpt = _Model(n_steps=64, batch_size=4096)
    assert at.resume_mismatch(vec_ckpt, "ppo", True, 128, 64, 0) == {}
    td3_ckpt = _Model(gradient_steps=1)
    assert at.resume_mismatch(td3_ckpt, "td3", False, 1, 2048, 0) == {}
    assert at.resume_mismatch(td3_ckpt, "td3", True, 64, 2048, 0) == {"gradient_steps": (1, 64)}


def test_guarded_sim_refuses_world_level_sim_mutation():
    sv = _load_shared_vec_env()

    class _Sim:
        data = "shared-data"

    class _Coord:
        n_worlds = 3
        _sim = _Sim()

    g = sv._GuardedSim(_Coord(), 1)
    assert g.data == "shared-data" and g.n_worlds == 3               # reads are served
    for call in (g.reset, g.build_default_data, lambda: g.attitude_control(None), lambda: g.step(16),
                 lambda: setattr(g, "data", "x"), g.render):
        with pytest.raises(RuntimeError):
            call()
    g.close()                                                          # a no-op, never closes the shared Sim
