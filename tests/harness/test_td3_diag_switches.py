"""The TD3 S1 diagnostic switches of the hub: --td3_learning_rate, --td3_action_noise,
--no_terminal_penalty. What is pinned here:

  * unset, every switch is the shared recipe: the harmonized reward is bit-identical to an independent copy of the formula every
    reported run trained on (including the -30 at a TRUNCATED end farther than 0.5 m, which the docstring states and the PREREG
    relies on), main hands TD3 exactly the reported constructor arguments, and meta.json has exactly the key set it had;
  * set, each switch changes its one thing and nothing else, and meta.json "recipe_switches" reads back what the run flew;
  * the refusals; and that the contract stamp cannot see the hub (so the meta record, not the hash, carries the arm).

main runs for real under stub torch / stable_baselines3 modules and a scripted CrazyFlow-shaped S1 env: no simulator, no SB3.
Every path is under pytest's tmp_path."""
import json
import math
import os
import sys
import types

import gymnasium as gym
import numpy as np
import pytest

HUB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HUB)
import ablation_train as at  # noqa: E402
import contract_stamp as cs  # noqa: E402

GOAL = np.array([4.0, 4.5, 3.0])
START = np.array([0.0, 0.0, 0.5])


class FakeCfS1(gym.Env):
    """CrazyFlow-shaped S1 env driven by a script of (pos, rpy, terminated, truncated) per step; the hub reads it through
    extract_state / active_goal exactly as it reads crazyflow_envs.StaticWaypointEnv."""
    TARGET_WAYPOINT = GOAL

    def __init__(self, script):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (16,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.script = script
        self.i = 0
        self.pos, self.rpy, self.vel = START.copy(), np.zeros(3), np.zeros(3)

    def _get_pos(self):
        return self.pos

    def _get_vel(self):
        return self.vel

    def _get_rpy(self):
        return self.rpy

    def reset(self, seed=None, options=None):
        self.pos, self.rpy, self.vel = START.copy(), np.zeros(3), np.zeros(3)
        return np.zeros(16, np.float32), {}

    def step(self, action):
        pos, rpy, term, trunc = self.script[self.i % len(self.script)]
        self.i += 1
        self.vel = (np.asarray(pos, float) - self.pos) * 30.0
        self.pos, self.rpy = np.asarray(pos, float), np.asarray(rpy, float)
        return np.zeros(16, np.float32), 0.0, bool(term), bool(trunc), {}


def reference_reward(d, alt_err, speed, tilt, prev_dn, denom, ended, penalty=True):
    """Independent copy of the harmonized v5 reward at commit 835be57c (ablation_train.py HarmonizedReward.step, non-course path),
    the reward every reported run trained on. Returns (reward, dn)."""
    dn = d / denom
    altn = alt_err / denom
    prog = 0.0 if prev_dn is None else max(-2.0, min(2.0, prev_dn - dn))
    cr = (-0.3 * dn) + (5.0 * prog) + (-0.3 * altn) + (-8.0 * tilt) + (-0.05 * speed) \
        + 1.0 + (10.0 if d < 0.5 else 0.0) + (5.0 if d < 0.2 else 0.0)
    if penalty and ended and d > 0.5:
        cr -= 30.0
    return cr, dn


def _episode_script(rng, n, end, far):
    """n steps from the start toward the goal with noise; the last step ends the episode (`end` in {'term', 'trunc'}),
    `far` or not (>0.5 m from the goal)."""
    out = []
    for k in range(n):
        last = k == n - 1
        if last:
            pos = GOAL + (np.array([2.0, -1.0, 0.5]) if far else np.array([0.1, -0.2, 0.05]))
        else:
            pos = START + (GOAL - START) * (k + 1) / (n + 1) + rng.normal(0, 0.2, 3)
        rpy = rng.normal(0, 0.15, 3)
        out.append((pos, rpy, last and end == "term", last and end == "trunc"))
    return out


def _run(env, n):
    env.reset()
    rs, infos = [], []
    for _ in range(n):
        _o, r, term, trunc, info = env.step(np.zeros(4, np.float32))
        rs.append(r)
        infos.append((term, trunc, info))
        if term or trunc:
            env.reset()
    return rs, infos


def _replay_reference(script, n, mode, penalty):
    """The reference reward over the same script, re-implementing the wrapper's d0 / prev bookkeeping."""
    pos, vel = START.copy(), np.zeros(3)
    d0 = max(float(np.linalg.norm(pos - GOAL)), 1e-3)
    denom = d0 if mode == "dnorm" else at.SCALE_ABS
    prev = float(np.linalg.norm(pos - GOAL)) / denom
    out = []
    for k in range(n):
        p, rpy, term, trunc = script[k % len(script)]
        p = np.asarray(p, float)
        vel = (p - pos) * 30.0
        pos = p
        d = float(np.linalg.norm(pos - GOAL))
        tilt = float(np.arccos(np.clip(np.cos(rpy[1]) * np.cos(rpy[0]), -1.0, 1.0)))
        r, prev = reference_reward(d, abs(pos[2] - GOAL[2]), float(np.linalg.norm(vel)), tilt, prev, denom, term or trunc, penalty)
        out.append(r)
        if term or trunc:
            pos, vel = START.copy(), np.zeros(3)
            d0 = max(float(np.linalg.norm(pos - GOAL)), 1e-3)
            denom = d0 if mode == "dnorm" else at.SCALE_ABS
            prev = float(np.linalg.norm(pos - GOAL)) / denom
    return out


def _script(seed=0):
    rng = np.random.default_rng(seed)
    s = []
    for end, far, n in (("trunc", True, 7), ("term", False, 5), ("trunc", False, 6), ("term", True, 4), ("trunc", True, 9)):
        s += _episode_script(rng, n, end, far)
    return s


# ------------------------------------------------------------------ the reward

@pytest.mark.parametrize("mode", ["dnorm", "absclip"])
def test_default_reward_is_the_reported_reward_bit_for_bit(mode):
    script = _script(1)
    env = at.HarmonizedReward(FakeCfS1(script), "cf", "S1", reward_mode=mode)
    got, _ = _run(env, len(script))
    want = _replay_reference(script, len(script), mode, penalty=True)
    assert got == want                                   # exact float equality, step by step


def test_the_minus_30_fires_on_a_truncated_far_end_under_the_default():
    script = _episode_script(np.random.default_rng(2), 6, "trunc", far=True)
    a = at.HarmonizedReward(FakeCfS1(script), "cf", "S1")
    b = at.HarmonizedReward(FakeCfS1(script), "cf", "S1", no_terminal_penalty=True)
    ra, ia = _run(a, 6)
    rb, _ = _run(b, 6)
    assert ia[-1][0] is False and ia[-1][1] is True       # truncated, not terminated
    assert ra[:-1] == rb[:-1] and ra[-1] == pytest.approx(rb[-1] - 30.0, abs=1e-9)
    assert (a.n_end_far, a.n_end_far_truncated, a.n_end_far_terminated, a.n_terminal_penalty) == (1, 1, 0, 1)


@pytest.mark.parametrize("mode", ["dnorm", "absclip"])
def test_no_terminal_penalty_drops_exactly_the_minus_30_and_nothing_else(mode):
    script = _script(3)
    env = at.HarmonizedReward(FakeCfS1(script), "cf", "S1", reward_mode=mode, no_terminal_penalty=True)
    got, _ = _run(env, len(script))
    assert got == _replay_reference(script, len(script), mode, penalty=False)
    with_pen = _replay_reference(script, len(script), mode, penalty=True)
    diff = [k for k, (x, y) in enumerate(zip(got, with_pen)) if x != y]
    # episodes of 7, 5, 6, 4, 9 steps end at indices 6, 11, 17, 21, 30; the far ends are 6 (trunc), 21 (term), 30 (trunc)
    assert diff == [6, 21, 30]
    assert all(got[k] - with_pen[k] == pytest.approx(30.0, abs=1e-9) for k in diff)


def test_counters_split_far_ends_by_the_envs_own_flags_and_count_only():
    script = _script(4)
    a = at.HarmonizedReward(FakeCfS1(script), "cf", "S1")
    b = at.HarmonizedReward(FakeCfS1(script), "cf", "S1", no_terminal_penalty=True)
    _run(a, len(script))
    _run(b, len(script))
    assert (a.n_end_far, a.n_end_far_terminated, a.n_end_far_truncated, a.n_terminal_penalty) == (3, 1, 2, 3)
    assert (b.n_end_far, b.n_end_far_terminated, b.n_end_far_truncated, b.n_terminal_penalty) == (3, 1, 2, 0)
    assert a.no_terminal_penalty is False and b.no_terminal_penalty is True


def test_course_reward_refuses_the_switch():
    with pytest.raises(ValueError, match="no -30"):
        at.HarmonizedReward(FakeCfS1(_script()), "cf", "S4", reward_mode="course", no_terminal_penalty=True)


def test_build_env_threads_the_switch_and_defaults_off(monkeypatch):
    monkeypatch.setattr(at, "make_env", lambda *a, **k: FakeCfS1(_script()))
    e0 = at.build_env("cf", "S1", "td3", "dnorm", False, 1, 0)
    e1 = at.build_env("cf", "S1", "td3", "dnorm", False, 1, 0, no_terminal_penalty=True)
    assert at._find_harmonized(e0).no_terminal_penalty is False
    assert at._find_harmonized(e1).no_terminal_penalty is True


# ------------------------------------------------------------------ CLI and refusals

BASE = ["--sim", "cf", "--scenario", "S1", "--algo", "td3", "--out", "/nonexistent/x"]


def test_defaults_are_unset_and_not_a_switch():
    a = at.parse_args(BASE)
    assert (a.td3_learning_rate, a.td3_action_noise, a.no_terminal_penalty) == (None, None, False)
    assert at.recipe_switches_set(a) is False and at.check_recipe_switch_args(a) is None


@pytest.mark.parametrize("extra", [["--td3_learning_rate", "3e-4"], ["--td3_action_noise", "0.3"], ["--no_terminal_penalty"]])
def test_each_switch_alone_parses_and_counts(extra):
    a = at.parse_args(BASE + extra)
    assert at.recipe_switches_set(a) is True and at.check_recipe_switch_args(a) is None


@pytest.mark.parametrize("argv,needle", [
    (["--sim", "cf", "--scenario", "S1", "--algo", "ppo", "--td3_learning_rate", "3e-4"], "TD3 settings"),
    (["--sim", "cf", "--scenario", "S1", "--algo", "ppo", "--td3_action_noise", "0.3"], "TD3 settings"),
    (BASE[:6] + ["--td3_learning_rate", "0"], "positive"),
    (BASE[:6] + ["--td3_learning_rate", "nan"], "positive"),
    (BASE[:6] + ["--td3_action_noise", "-0.1"], "positive"),
    (BASE[:6] + ["--td3_action_noise", "inf"], "positive"),
    (["--sim", "cf", "--scenario", "S4", "--algo", "td3", "--reward_mode", "course", "--no_terminal_penalty"], "course"),
    (BASE[:6] + ["--no_terminal_penalty", "--cf_vec", "--n_envs", "64"], "cf_vec"),
])
def test_refusals(argv, needle):
    a = at.parse_args(argv + ["--out", "/nonexistent/x"])
    err = at.check_recipe_switch_args(a)
    assert err and needle in err


def test_no_terminal_penalty_is_allowed_with_ppo_and_absclip():
    a = at.parse_args(["--sim", "cf", "--scenario", "S3", "--algo", "ppo", "--reward_mode", "absclip", "--no_terminal_penalty",
                       "--out", "/nonexistent/x"])
    assert at.check_recipe_switch_args(a) is None


def test_contract_stamp_cannot_see_the_hub(tmp_path):
    """The hash digests plant modules under UAV_ROOT; the hub (and so every switch) is outside it by construction. The arm is
    therefore carried by meta.json "recipe_switches", and the record check requires the matrix hash on every arm."""
    assert not "ablation_train".startswith(cs._PLANT_PREFIXES)
    root = tmp_path / "root"
    (root / "harness" / "cpu").mkdir(parents=True)
    a = cs.contract_stamp(str(root))
    at.parse_args(BASE + ["--no_terminal_penalty"])
    b = cs.contract_stamp(str(root))
    assert a["contract_hash"] == b["contract_hash"] and "ablation_train" not in a["modules"]


# ------------------------------------------------------------------ main() under stub SB3

# The shared recipe's TD3 constructor arguments (supplementary Table S18.1, ablation_train.py at 835be57c), seed and device aside.
MATRIX_TD3 = dict(policy="MlpPolicy", learning_rate=1e-3, buffer_size=300_000, learning_starts=10_000, batch_size=256, tau=0.005,
                  gamma=0.99, train_freq=(1, "step"), gradient_steps=1, policy_kwargs=dict(net_arch=[256, 256, 128]), verbose=0)
# meta.json keys of a default cf TD3 run (no --cf_vec, harmonized reward) written by the hub at 835be57c under this very harness
# (recorded 2026-10-23 by running the stub harness on `git show 835be57c:training/common/ablation_train.py`; the two hubs' metas
# were also equal value for value, timings aside). A real run adds best_eval_reward, from the evaluations.npz the stub never writes.
MATRIX_META_KEYS = sorted([
    "algo", "cf_vec", "contract", "crazyflow_version", "device", "eval_freq_steps", "gpb_fixed_target",
    "gradient_steps", "n_envs", "n_steps", "n_worlds", "obs_canon", "physics_variant", "plant_library", "ppo_batch_size",
    "python_exe", "resume_segments", "resumed_from", "reward_mode", "scenario", "seed", "self_check_deviation", "sim",
    "sim_device", "sim_kwargs", "sim_library", "spawn_jitter", "steps_per_s", "timesteps", "wall_clock_h"])
LEARN_SCRIPT = _script(5)


class _Noise:
    def __init__(self, mean, sigma):
        self._mu, self._sigma = mean, sigma


class _Opt:
    def __init__(self, lr):
        self.param_groups = [{"lr": lr}]


def _stub_modules(monkeypatch):
    calls = {}

    class TD3:
        def __init__(self, policy, env, **kw):
            calls["td3"] = dict(kw, policy=policy)
            self.env, self.learning_rate = env, kw["learning_rate"]
            self.lr_schedule = lambda _p: kw["learning_rate"]
            self.actor = types.SimpleNamespace(optimizer=_Opt(kw["learning_rate"]))
            self.critic = types.SimpleNamespace(optimizer=_Opt(kw["learning_rate"]))
            self.action_noise, self.gradient_steps = kw["action_noise"], kw["gradient_steps"]

        def learn(self, total_timesteps, callback=None, reset_num_timesteps=True):
            env = self.env.envs[0]
            env.reset()
            for _ in range(len(LEARN_SCRIPT)):          # drives the real reward wrapper through every scripted ending
                _o, _r, term, trunc, _i = env.step(np.zeros(4, np.float32))
                if term or trunc:
                    env.reset()

        def save(self, path):
            open(str(path) + ".zip", "wb").write(b"stub")

        @staticmethod
        def load(*a, **k):
            raise AssertionError("no resume in this test")

    class PPO(TD3):
        pass

    class DummyVecEnv:
        def __init__(self, fns):
            self.envs = [f() for f in fns]
            self.action_space = self.envs[0].action_space

    class _CB:
        def __init__(self, *a, **k):
            self.a, self.k = a, k

    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda n: None
    sb3 = types.ModuleType("stable_baselines3")
    sb3.TD3, sb3.PPO = TD3, PPO
    common = types.ModuleType("stable_baselines3.common")
    vec = types.ModuleType("stable_baselines3.common.vec_env")
    vec.DummyVecEnv = DummyVecEnv
    cbs = types.ModuleType("stable_baselines3.common.callbacks")
    cbs.EvalCallback = cbs.CheckpointCallback = cbs.CallbackList = _CB
    noise = types.ModuleType("stable_baselines3.common.noise")
    noise.NormalActionNoise = _Noise
    for name, mod in (("torch", torch), ("stable_baselines3", sb3), ("stable_baselines3.common", common),
                      ("stable_baselines3.common.vec_env", vec), ("stable_baselines3.common.callbacks", cbs),
                      ("stable_baselines3.common.noise", noise)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(at, "make_env", lambda *a, **k: FakeCfS1(LEARN_SCRIPT))
    return calls


def _main(tmp_path, monkeypatch, extra, name="run"):
    calls = _stub_modules(monkeypatch)
    out = tmp_path / name
    monkeypatch.setattr(sys, "argv", ["ablation_train.py", "--sim", "cf", "--scenario", "S1", "--algo", "td3", "--seed", "2",
                                      "--timesteps", "1500000", "--out", str(out), *extra])
    at.main()
    return calls["td3"], json.load(open(out / "meta.json"))


def _strip(kw):
    kw = dict(kw)
    noise = kw.pop("action_noise")
    for k in ("seed", "device"):
        kw.pop(k)
    return kw, noise


def test_main_default_is_the_shared_recipe_and_the_meta_keeps_its_key_set(tmp_path, monkeypatch):
    kw, meta = _main(tmp_path, monkeypatch, [])
    rest, noise = _strip(kw)
    assert rest == MATRIX_TD3
    assert type(kw["learning_rate"]) is float and kw["learning_rate"] == 1e-3
    assert np.array_equal(noise._mu, np.zeros(4)) and np.array_equal(noise._sigma, 0.1 * np.ones(4))
    assert kw["seed"] == 2 and kw["device"] == "cpu"
    assert "recipe_switches" not in meta
    assert sorted(meta) == MATRIX_META_KEYS


ARMS = {"lr3e-4": (["--td3_learning_rate", "3e-4"], 3e-4, 0.1, False),
        "noise0.3": (["--td3_action_noise", "0.3"], 1e-3, 0.3, False),
        "noterm": (["--no_terminal_penalty"], 1e-3, 0.1, True)}


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_main_each_switch_changes_its_one_argument_and_records_what_flew(tmp_path, monkeypatch, arm):
    extra, lr, sig, noterm = ARMS[arm]
    kw, meta = _main(tmp_path, monkeypatch, extra)
    rest, noise = _strip(kw)
    want = dict(MATRIX_TD3, learning_rate=lr)
    assert rest == want
    assert np.array_equal(noise._sigma, sig * np.ones(4)) and np.array_equal(noise._mu, np.zeros(4))
    assert sorted(set(meta) - {"recipe_switches"}) == MATRIX_META_KEYS
    rs = meta["recipe_switches"]
    assert rs["errors"] == []
    assert rs["requested"] == {"td3_learning_rate": 3e-4 if arm == "lr3e-4" else None,
                               "td3_action_noise": 0.3 if arm == "noise0.3" else None, "no_terminal_penalty": noterm}
    live = rs["live"]
    assert live["learning_rate"] == lr and live["lr_schedule_at_1"] == lr
    assert live["actor_lr"] == [lr] and live["critic_lr"] == [lr]
    assert live["action_noise"] == "_Noise" and live["action_noise_sigma"] == [sig] * 4 and live["action_noise_mu"] == [0.0] * 4
    assert live["train_no_terminal_penalty"] is noterm and live["eval_no_terminal_penalty"] is noterm
    # LEARN_SCRIPT has three far ends: one terminated, two truncated (the scripted CrazyFlow kills are truncations)
    assert (live["train_n_end_far"], live["train_n_end_far_terminated"], live["train_n_end_far_truncated"]) == (3, 1, 2)
    assert live["train_n_terminal_penalty"] == (0 if noterm else 3)


def test_main_refuses_a_switch_on_ppo_before_building_anything(tmp_path, monkeypatch):
    _stub_modules(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["ablation_train.py", "--sim", "cf", "--scenario", "S1", "--algo", "ppo",
                                      "--td3_learning_rate", "3e-4", "--out", str(tmp_path / "r")])
    with pytest.raises(SystemExit):
        at.main()
    assert not (tmp_path / "r").exists()


def test_main_refuses_to_resume_a_switched_run(tmp_path, monkeypatch):
    _stub_modules(monkeypatch)
    out = tmp_path / "r"
    (out / "ckpt").mkdir(parents=True)
    import zipfile
    with zipfile.ZipFile(out / "ckpt" / "rl_75000_steps.zip", "w") as z:
        z.writestr("data", "{}")
    (out / "evaluations.npz").write_bytes(b"segment 0")
    (out / "best_eval_model").mkdir()
    (out / "best_eval_model" / "best_model.zip").write_bytes(b"best 0")
    monkeypatch.setattr(sys, "argv", ["ablation_train.py", "--sim", "cf", "--scenario", "S1", "--algo", "td3",
                                      "--timesteps", "1500000", "--no_terminal_penalty", "--out", str(out)])
    with pytest.raises(SystemExit, match="never resumed"):
        at.main()
    assert not (out / "meta.json").exists()
    # refused before the resume block renames anything: the directory is exactly as found
    assert (out / "evaluations.npz").read_bytes() == b"segment 0" and not list(out.glob("evaluations_seg*.npz"))
    assert (out / "best_eval_model" / "best_model.zip").read_bytes() == b"best 0"
    assert not list((out / "best_eval_model").glob("best_model_seg*.zip"))


def test_record_is_none_for_a_default_run_and_reports_errors_instead_of_raising():
    a = at.parse_args(BASE)
    assert at.recipe_switches_record(a, None, None, None) is None
    b = at.parse_args(BASE + ["--td3_learning_rate", "3e-4"])
    rec = at.recipe_switches_record(b, object(), types.SimpleNamespace(envs=[object()]), None)
    assert rec["requested"]["td3_learning_rate"] == 3e-4 and len(rec["errors"]) == 3
    assert math.isfinite(rec["requested"]["td3_learning_rate"])
