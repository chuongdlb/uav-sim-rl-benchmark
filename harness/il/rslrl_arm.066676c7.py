"""The RSL-RL learner logic of the IsaacLab RL-library arm, WAVE 4 copy (../README.md sections 2a and 4): wave 1's
rslrl_arm.py (ebfbc8bc, still staged unchanged for skrl, which imports it) with exactly these changes --
  - learn_classified(runner, iterations, init_at_random_ep_len): the flag is an argument with no default (the PI: OFF on
    S3 only, whose target is a function of the episode clock and whose drone spawns at phase 0);
  - the Counting wrapper records first_step_ep_len_max: the env's episode_length_buf max at the wrapper's first step,
    before stepping -- the clock the first rollout starts from, after learn() has or has not randomized it -- and
    first_step_ep_len_changed: whether that buffer differs from the one learn_classified snapshotted just before
    learn() (the flag's own effect: learn() replaces the buffer only when init_at_random_ep_len is True; S5/S6/S7
    randomize the clock themselves on reset, so first_step_ep_len_max > 1 alone does not test the flag there);
  - classify(err, health, final_ok): the arm's one status rule (rl-games' rlg_arm.classify, v6-train 10-05): a healthy
    actor without a finite final checkpoint is an "error", never "diverged" (wave 1's trainer made it "diverged");
  - export_pilot calls each TorchScript policy PILOT_CALLS = 3 times and compares every output (the evaluator calls it
    hundreds of times; TorchScript's profiling executor may run an optimized graph from the 2nd call on).
Kept out of the generated trainer so that it can be exercised on CPU without IsaacSim (cpu_selftest_rslrl.py) and read
in one place.

Imported by train_v6_isaac_rslrl.py (new venv) and train_v6_isaac_sb3_smoke.py (il6-venv). Module level is stdlib
only; torch / tensordict are imported inside the functions that need them, so the ladder arithmetic is testable
anywhere.
"""
import json
import math
import os

SB3_PPO_LADDER = 20          # the reported IsaacLab trainer: _ckpts = 20 for PPO (course_arm/train_v6_isaac_sb3.py)
SMOKE_SEED = 20261004
# RSL-RL "defaults": IsaacLab 6.1.14's own quadcopter task config (QuadcopterPPORunnerCfg), host_A ~/source/IsaacLab3
QUAD_CFG = "/<home-A>/source/IsaacLab3/source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter/agents/rsl_rl_ppo_cfg.py"
QUAD_CFG_MD5 = "9e35bacf"
QUAD_CFG_MODULE = "_quadcopter_rsl_rl_ppo_cfg"


# ----------------------------------------------------------------------------------------------- agent config
def load_cfg_module(path=QUAD_CFG, md5_8=QUAD_CFG_MD5, name=QUAD_CFG_MODULE):
    """Load the library's own agent-config file by path, md5-pinned, as a module registered in sys.modules BEFORE it
    executes: its @configclass runs dataclasses, which on Python 3.12 reads sys.modules[cls.__module__].__dict__;
    unregistered, that lookup is None and the class body fails (AttributeError -- wave 1 stopped on it, 2026-10-04
    11:36, smoke S1). Removed again if the file fails to execute."""
    import hashlib
    import importlib.util
    import sys
    with open(path, "rb") as f:
        got = hashlib.md5(f.read()).hexdigest()[:8]
    if got != md5_8:
        raise ValueError(f"{path} md5 {got}, want {md5_8}")
    if name in sys.modules:
        raise ValueError(f"module name {name} is already in sys.modules")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def protocol_cfg(agent_cfg, *, num_envs, n_steps, timesteps, seed, device, rsl_rl_version, handle_deprecated):
    """The library defaults with the protocol's data shape and the v6 action box set on top; then IsaacLab's own
    version shim (handle_deprecated_rsl_rl_cfg), as IsaacLab's rsl_rl train.py applies it."""
    agent_cfg.num_steps_per_env = n_steps
    agent_cfg.max_iterations = math.ceil(timesteps / (num_envs * n_steps))
    agent_cfg.seed = seed       # recorded only: rsl-rl 5.0.1 reads no seed; the run seed reaches torch/numpy/random
                                # through env_cfg.seed (IsaacLab configure_seed at env creation), as for SB3
    agent_cfg.device = device
    agent_cfg.clip_actions = 1.0
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    agent_cfg.save_interval = 1     # every iteration reaches runner.save; install_ladder_save keeps the ladder + final
    agent_cfg.experiment_name = "uav_v6_rslrl"
    return handle_deprecated(agent_cfg, rsl_rl_version)


# ----------------------------------------------------------------------------------------------- checkpoint ladder
def sb3_ladder_calls(timesteps, num_envs, n_steps, n_ckpts=SB3_PPO_LADDER):
    """Vec-env steps at which the reported SB3 trainer saved its PPO ladder.

    save_freq = max(timesteps // (num_envs * n_ckpts), 1) vec-env steps (CheckpointCallback: n_calls % save_freq);
    SB3 PPO collects ceil(timesteps / rollout) full rollouts of n_steps vec-env steps each."""
    save_freq = max(timesteps // (num_envs * n_ckpts), 1)
    total_calls = math.ceil(timesteps / (num_envs * n_steps)) * n_steps
    return [save_freq * k for k in range(1, total_calls // save_freq + 1)]


def ladder_iterations(timesteps, num_envs, n_steps, n_ckpts=SB3_PPO_LADDER):
    """RSL-RL iterations whose saved policy has had exactly as many PPO updates as each SB3 ladder checkpoint.

    SB3 saves at vec-env step c inside rollout ceil(c / n_steps), i.e. after floor((c - 1) / n_steps) updates.
    RSL-RL's model_<it>.pt is saved after the update of iteration it, i.e. after it + 1 updates."""
    its = [(c - 1) // n_steps - 1 for c in sb3_ladder_calls(timesteps, num_envs, n_steps, n_ckpts)]
    if any(i < 0 for i in its) or len(set(its)) != len(its):
        raise ValueError(f"ladder does not map onto distinct RSL-RL iterations: {its}")
    return its


def install_ladder_save(runner, ladder_its, final_it):
    """With save_interval = 1 RSL-RL calls runner.save every iteration; keep only the ladder and the final policy."""
    keep = set(ladder_its) | {final_it}
    lib_save = runner.save
    saved = []

    def save(path, infos=None):
        it = int(os.path.basename(path)[len("model_"):-len(".pt")])
        if it in keep:
            lib_save(path, infos)
            if it not in saved:
                saved.append(it)

    runner.save = save
    return saved


# ----------------------------------------------------------------------------------------------- episode ends
class RawDones:
    """Records the (terminated, truncated) pair the env hands its library wrapper, at the wrapper's own call."""

    def __init__(self, gym_env):
        self.term = self.trunc = None
        inner = gym_env.step

        def step(actions):
            out = inner(actions)
            self.term = out[2].detach().clone().bool()
            self.trunc = out[3].detach().clone().bool()
            return out

        gym_env.step = step


def counting_wrapper(base):
    """Subclass of the RSL-RL vec-env wrapper that counts what the LEARNER receives: the wrapper's `dones` and
    extras["time_outs"] (RSL-RL bootstraps rewards += gamma * V(s_t) * time_outs), checked step by step against the
    env's own (terminated, truncated) as captured where the wrapper reads them. The key is removed from the
    persistent extras dicts before every step, so `steps_with_time_outs` counts steps on which the wrapper set it."""
    import torch

    class Counting(base):
        def __init__(self, env, **kw):
            super().__init__(env, **kw)
            self.raw = RawDones(self.env)
            self._last_extras = None
            self.counts = dict(steps=0, steps_with_time_outs=0, dones=0, time_outs=0, terminated=0, truncated=0,
                               overlap=0, time_outs_mismatch_steps=0, dones_mismatch_steps=0,
                               first_step_ep_len_max=None, first_step_ep_len_changed=None)

        def step(self, actions):
            if self.counts["first_step_ep_len_max"] is None:      # before stepping: the first rollout's clock
                buf = torch.as_tensor(self.unwrapped.episode_length_buf)
                self.counts["first_step_ep_len_max"] = int(buf.max())
                pre = getattr(self, "pre_learn_ep_len", None)     # set by learn_classified; None in the smoke
                self.counts["first_step_ep_len_changed"] = (None if pre is None
                                                            else not torch.equal(pre.to(buf.device), buf))
            for d in (self._last_extras, getattr(self.unwrapped, "extras", None)):
                if isinstance(d, dict):
                    d.pop("time_outs", None)
            obs, rew, dones, extras = super().step(actions)
            self._last_extras = extras
            term, trunc = self.raw.term, self.raw.trunc
            dn = dones.bool()
            c = self.counts
            c["steps"] += 1
            c["dones"] += int(dn.sum())
            c["terminated"] += int(term.sum())
            c["truncated"] += int(trunc.sum())
            c["overlap"] += int((term & trunc).sum())            # SB3: terminal, no bootstrap; RSL-RL: bootstraps
            c["dones_mismatch_steps"] += int(not torch.equal(dn, term | trunc))
            if "time_outs" in extras:
                to = extras["time_outs"].bool()
                c["steps_with_time_outs"] += 1
                c["time_outs"] += int(to.sum())
                c["time_outs_mismatch_steps"] += int(not torch.equal(to, trunc))
            return obs, rew, dones, extras

    return Counting


# ----------------------------------------------------------------------------------------------- smoke
def smoke_actions(n_envs, n_act, steps):
    """The fixed action sequence every smoke twin replays, seeded, built on the CPU: uniform on [-1, 1] on the even
    envs (they crash within ~20 steps: terminations), the neutral action on the odd envs (near-hover, they live to
    the horizon: time-out truncations), so both ways an episode can end go through each wrapper."""
    import numpy as np
    import torch
    g = torch.Generator().manual_seed(SMOKE_SEED)
    a = torch.rand((steps, n_envs, n_act), generator=g) * 2.0 - 1.0
    a[:, 1::2, :] = 0.0
    return a.numpy().astype(np.float32)


# ----------------------------------------------------------------------------------------------- training
def install_trace(runner):
    """Per-iteration trace (losses, learning rate, action std, rolling reward / length) beside the TensorBoard log."""
    rows = []
    lib_log = runner.logger.log

    def log(**kw):
        out = lib_log(**kw)
        std = kw.get("action_std")
        lg = runner.logger
        rew, ln = list(getattr(lg, "rewbuffer", []) or []), list(getattr(lg, "lenbuffer", []) or [])
        row = dict(it=int(kw["it"]), learning_rate=float(kw["learning_rate"]))
        row.update({f"loss_{k}": float(v) for k, v in (kw.get("loss_dict") or {}).items()})
        if std is not None:
            row.update(mean_std=float(std.float().mean()), min_std=float(std.float().min()))
        row.update(mean_reward=(sum(rew) / len(rew)) if rew else None,
                   mean_episode_length=(sum(ln) / len(ln)) if ln else None)
        rows.append(row)
        return out

    runner.logger.log = log
    return rows


def actor_health(policy):
    """Finite parameters and a positive, finite action std. RSL-RL's default std is a raw ("scalar") parameter, so
    it can be driven to <= 0, after which log-probs are NaN (validation is disabled) and the actor goes non-finite."""
    import torch
    bad = [n for n, p in policy.named_parameters() if not bool(torch.isfinite(p).all())]
    dist = getattr(policy, "distribution", None)
    std = None
    if dist is not None and hasattr(dist, "std_param"):
        std = dist.std_param.detach()
    elif dist is not None and hasattr(dist, "log_std_param"):
        std = dist.log_std_param.detach().exp()
    std_min = float(std.min()) if std is not None else None
    ok = not bad and (std_min is None or (math.isfinite(std_min) and std_min > 0.0))
    return dict(ok=bool(ok), nonfinite_params=bad, std_min=std_min)


def learn_classified(runner, iterations, init_at_random_ep_len):
    """runner.learn as IsaacLab's train.py calls it, except that init_at_random_ep_len is the caller's (wave 4: False on
    S3 only); any exception is caught and returned with the actor's health."""
    buf = getattr(getattr(runner.env, "unwrapped", None), "episode_length_buf", None)
    if buf is not None and hasattr(runner.env, "counts"):     # the clock learn() starts from (first_step_ep_len_changed)
        runner.env.pre_learn_ep_len = buf.detach().clone()
    try:
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=bool(init_at_random_ep_len))
        err = None
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    return err, actor_health(runner.alg.get_policy())


def classify(err, health, final_ok=True):
    """The run status, one rule for the trainer, the self-test and the launcher's meta check (PRE-REGISTERED, the PI;
    the same rule as rl-games' rlg_arm.classify, without its pilot clause -- RSL-RL drops no policy on the pilot: a
    non-finite pilot difference fails export_check, and the lane stops):
      "diverged" -- the actor ends non-finite or with std <= 0. A recorded result: the wave continues, the final is not
                    scored (export_policies exports no unhealthy final), the finite pre-divergence ladder goes to the
                    best rule.
      "error"    -- any other failure, and the lane stops: an exception with a healthy actor, or a healthy actor without
                    a finite final checkpoint (final_ok False: model_<final>.pt missing or not finite). Never
                    "diverged".
      "ok"       -- otherwise.
    final_ok is export_policies' final["ok"]; the trainer classifies before the export (final_ok True) and after it."""
    if not health["ok"]:
        return "diverged"
    return "error" if (err or not final_ok) else "ok"


# ----------------------------------------------------------------------------------------------- export
def save_jit(runner, path):
    """Deterministic TorchScript policy, as RSL-RL's own export_policy_to_jit builds it (MLPModel.as_jit)."""
    import torch
    torch.jit.save(torch.jit.script(runner.alg.get_policy().as_jit().to("cpu")), path)


def export_policies(runner, out, ladder_its, final_it, rollout, algo="ppo"):
    """ckpt/<algo>_<(it+1)*rollout>_steps.pt for every ladder iteration (the evaluator's best-rule screen reads this
    name unchanged), final_model.pt (TorchScript) and final_model_state.pt (the RSL-RL checkpoint). The final
    iteration is NOT put on the ladder: the screen adds final_model.pt itself, as it does for SB3.
    Every entry carries `updates` (PPO updates behind the policy): fold the two libraries' ladders by update count,
    never by file name -- SB3 names count vec-env steps at save time, these count transitions consumed.
    Used for diverged runs too: missing or non-finite checkpoints are listed, never exported."""
    import shutil
    ckpt = os.path.join(out, "ckpt")
    os.makedirs(ckpt, exist_ok=True)
    rec = dict(ladder=[], nonfinite=[], missing=[])
    for it in ladder_its:
        m = os.path.join(out, f"model_{it}.pt")
        if not os.path.exists(m):
            rec["missing"].append(it)
            continue
        runner.load(m)
        h = actor_health(runner.alg.get_policy())
        steps = (it + 1) * rollout
        if not h["ok"]:
            rec["nonfinite"].append(dict(it=it, **h))
            continue
        p = os.path.join(ckpt, f"{algo}_{steps}_steps.pt")
        save_jit(runner, p)
        rec["ladder"].append(dict(it=it, updates=it + 1, steps=steps, model=m, path=p))
    m = os.path.join(out, f"model_{final_it}.pt")
    fin = dict(it=final_it, updates=final_it + 1, steps=(final_it + 1) * rollout, model=m)
    if not os.path.exists(m):                          # training stopped before the last iteration (diverged)
        rec["final"] = dict(fin, ok=False, missing=True)
        return rec
    runner.load(m)
    h = actor_health(runner.alg.get_policy())
    fin.update(health=h, ok=h["ok"])
    if h["ok"]:
        fin["path"] = os.path.join(out, "final_model.pt")
        save_jit(runner, fin["path"])
        shutil.copy(m, os.path.join(out, "final_model_state.pt"))
    rec["final"] = fin
    return rec


PILOT_CALLS = 3     # each TorchScript policy is called this many times: the profiling executor may run an optimized
                    # graph from the 2nd/3rd call on, and the evaluator calls it hundreds of times


def export_pilot(runner, pairs, obs, device, obs_key="policy"):
    """Every exported TorchScript policy against RSL-RL's own deterministic policy at the same weights, on the env's
    current observations plus seeded Gaussian perturbations of them (sigma 0.1 / 1 / 10, ten draws each). It steps no
    env. Each policy is called PILOT_CALLS times and every output compared. Returns the max |difference| over all pairs
    and calls; any non-finite difference counts as inf."""
    import torch
    from tensordict import TensorDict
    g = torch.Generator().manual_seed(SMOKE_SEED)
    x0 = torch.nan_to_num(obs.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)   # a diverged env's obs
    xs = [x0] + [x0 + s * torch.randn(x0.shape, generator=g) for s in (0.1, 1.0, 10.0) for _ in range(10)]
    x = torch.cat(xs).to(device)
    worst = 0.0
    for model_path, jit_path in pairs:
        runner.load(model_path)
        pol = runner.get_inference_policy(device=device)
        jit = torch.jit.load(jit_path, map_location=device)
        jit.eval()
        with torch.inference_mode():
            a = pol(TensorDict({obs_key: x}, batch_size=[x.shape[0]]))
            bs = [jit(x) for _ in range(PILOT_CALLS)]
        d = torch.cat([(a.float() - b.float()).abs().flatten() for b in bs])
        worst = max(worst, float(d.max()) if bool(torch.isfinite(d).all()) else math.inf)
    return worst


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
