"""The skrl learner logic of the IsaacLab RL-library arm, WAVE 4 copy (../README.md section 8.7, "Run status"): wave 2's
skrl_arm.py (../../wave2/skrl_arm.py, 27379f0c, frozen with wave 2's results) with exactly these changes --
  - classify(err, health, pilot_finite, final_ok): the arm's one status rule (rl-games' rlg_arm.classify, v6-train
    10-05): a healthy agent without a finite final checkpoint is an "error", never "diverged" (wave 2's trainer made it
    "diverged"; no wave 2 run was affected: all ended "ok");
  - drop_nonfinite withdraws a FINITE final when the pilot drops only ladder entries: the run is "diverged", and a
    diverged run's final is never scored (final_model.pt / final_model_state.pt deleted, final["withdrawn"] says why;
    the raw checkpoint stays), so the launcher's diverged branch and the best screen agree with the trainer;
  - export_pilot_each calls each trace PILOT_CALLS = 3 times and compares every output (the evaluator calls it hundreds
    of times; TorchScript's profiling executor may run an optimized graph from the 2nd call on).
Wave 2's text follows.

The skrl learner logic of the IsaacLab RL-library arm (wave 2), kept out of the generated trainer so that it can be
exercised on CPU without IsaacSim (cpu_selftest_skrl.py) and read in one place.

Imported by train_v6_isaac_skrl.py (the new skrl venv). Module level is stdlib only; torch / gymnasium / yaml / skrl
are imported inside the functions that need them, so the config and ladder arithmetic are testable anywhere. The
ladder arithmetic, the smoke action sequence and write_json are wave 1's (rslrl_arm.py, staged beside this file and
md5-pinned), so both waves save the same 20 update counts and replay the same smoke actions.

skrl 2.1.0 facts this module relies on (file:line in skrl 2.1.0; README section 2):
  - envs/wrappers/torch/isaaclab_envs.py:22 stores config.torch.key at construction; its first reset() calls
    env.reset(seed=<that key>) (L85), so the key must be the run seed BEFORE wrapping (D1, the PI);
  - utils/runner/torch/runner.py:34-41 deep-copies its cfg, set_seed(cfg["seed"]) (L37), remaps the yaml's
    state_preprocessor to observation_preprocessor (L95-107) and clip_predicted_values to value_clip (L87-94);
  - agents/torch/ppo/ppo.py:313-326 runs the update inside post_interaction when _rollout % rollouts == 0;
    ppo.py:49-57 GAE with not_done = ~terminated (time_limit_bootstrap False); ppo.py:455-465 steps KLAdaptiveLR
    once per LEARNING EPOCH on that epoch's mean minibatch KL (5 steps per update);
  - resources/preprocessors/torch/running_standard_scaler.py: eval-mode forward is
    clamp((x - mean.float()) / (sqrt(var.float()) + eps), -clip, clip), buffers float64;
  - models/torch/gaussian.py:84-101: mean_actions = the net's output (clip_mean_actions False), log_std clamped to
    [min_log_std, max_log_std] before exp; the shared model (utils/model_instantiators/torch/shared.py) is
    net_container -> policy_layer (mean) / value_layer, plus log_std_parameter.
"""
import copy
import hashlib
import json
import math
import os

# skrl "defaults": IsaacLab 6.1.14's own quadcopter task config, host_A ~/source/IsaacLab3 at ffff603
SKRL_CFG = "/<home-A>/source/IsaacLab3/source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter/agents/skrl_ppo_cfg.yaml"
SKRL_CFG_MD5 = "d41f8a5d"
SKRL_VERSION = "2.1.0"


# ----------------------------------------------------------------------------------------------- agent config
def load_cfg(path=SKRL_CFG, md5_8=SKRL_CFG_MD5):
    """The library's own agent config, md5-pinned, parsed exactly as skrl's Runner.load_cfg_from_yaml and IsaacLab's
    resolver parse it (yaml.safe_load). Raises on a wrong md5 or an empty parse (Runner.load_cfg_from_yaml would
    return {} and log, which a trainer must never train on)."""
    import yaml
    with open(path, "rb") as f:
        raw = f.read()
    got = hashlib.md5(raw).hexdigest()[:8]
    if got != md5_8:
        raise ValueError(f"{path} md5 {got}, want {md5_8}")
    cfg = yaml.safe_load(raw.decode())
    if not isinstance(cfg, dict) or not cfg.get("agent"):
        raise ValueError(f"{path} parsed to {type(cfg).__name__} without an agent block")
    return cfg


def iterations(timesteps, num_envs, n_steps):
    return math.ceil(timesteps / (num_envs * n_steps))


def protocol_cfg(cfg, *, num_envs, n_steps, timesteps, seed, out):
    """A deep copy of the library defaults with the protocol's data shape, the run seed and the overrides skrl needs to
    run inside this trainer (README section 2, M2). Every other value stays as the yaml ships it. Returns the copy;
    the input is never modified."""
    c = copy.deepcopy(cfg)
    c["seed"] = int(seed)
    c["agent"]["rollouts"] = int(n_steps)
    c["trainer"]["timesteps"] = iterations(timesteps, num_envs, n_steps) * int(n_steps)   # skrl counts env steps
    c["trainer"]["close_environment_at_exit"] = False     # else Kit closes before export, pilot and meta (IsaacLab
                                                           # sets it too, train.py)
    c["trainer"]["disable_progressbar"] = True
    exp = c["agent"]["experiment"]
    out = os.path.abspath(out)
    exp["directory"], exp["experiment_name"] = os.path.dirname(out), os.path.basename(out)   # experiment_dir == out
    exp["checkpoint_interval"] = 0                        # the ladder hook writes the checkpoints
    return c


# ----------------------------------------------------------------------------------------------- ladder
def ladder_updates(timesteps, num_envs, n_steps):
    """PPO update counts of the 20 SB3-matched ladder checkpoints: wave 1's iterations + 1 (RSL-RL's model_<it>.pt
    holds it + 1 updates), so all three libraries' ladders sit at the same update counts: 30, 61, 91, ... 610."""
    import rslrl_arm
    return [it + 1 for it in rslrl_arm.ladder_iterations(timesteps, num_envs, n_steps)]


def install_hooks(agent, ladder, final_update, rollouts, raw_dir, rolling=None):
    """Wraps the agent's post_interaction (where skrl runs the update) and track_data. After every update: one trace
    row (losses, learning rate and action std as skrl tracked them for that update; the rolling mean return and length
    of the last 100 finished episodes from `rolling`, the counting wrapper's -- skrl writes its own episode statistics
    straight into tracking_data, not through track_data, and clears them at every TensorBoard write);
    after the ladder updates and the final one: agent.save(raw_dir/agent_<updates>.pt), skrl's own checkpoint format
    (models, optimizer, preprocessors). Nothing here runs a forward pass, so training is untouched. Returns
    (saved update counts, trace rows)."""
    keep = set(ladder) | {int(final_update)}
    os.makedirs(raw_dir, exist_ok=True)
    saved, trace, last = [], [], {}
    lib_track = agent.track_data
    lib_post = agent.post_interaction

    def track_data(tag, value):
        last[tag] = value
        return lib_track(tag, value)

    def post_interaction(*, timestep, timesteps):
        before = agent._rollout
        out = lib_post(timestep=timestep, timesteps=timesteps)
        if agent.training and agent._rollout != before and agent._rollout % rollouts == 0:
            u = agent._rollout // rollouts

            def f(tag):
                v = last.get(tag)
                return None if v is None else float(v)
            mr, ml = rolling() if rolling is not None else (None, None)
            trace.append(dict(update=u, timestep=int(timestep) + 1, policy_loss=f("Loss / Policy loss"),
                              value_loss=f("Loss / Value loss"), learning_rate=f("Learning / Learning rate"),
                              mean_std=f("Policy / Standard deviation"), mean_reward=mr, mean_episode_length=ml))
            if u in keep:
                agent.save(os.path.join(raw_dir, f"agent_{u}.pt"))
                saved.append(u)
        return out

    agent.track_data = track_data
    agent.post_interaction = post_interaction
    return saved, trace


# ----------------------------------------------------------------------------------------------- env boundary
def clamp_wrapper():
    """A gymnasium.Wrapper class between skrl's IsaacLab wrapper and the IsaacLab env:
      - clamps actions to the v6 box [-1, 1] (skrl's policy has clip_actions False, its library default; RSL-RL's
        wrapper clamps at the same place and SB3 clips to its Box(-1, 1));
      - records the env's own (terminated, truncated) of every step, where skrl's wrapper reads them;
      - records the seed every reset() receives (D1: the first must be the run seed);
      - raises on a non-finite observation (reset or step) or reward from the env: a plant fault, classified "error" and the lane
        stops (skrl itself does not check, and would otherwise train on it and look "diverged").
    The env's single_action_space / action_space are set to Box(-1, 1), as RSL-RL's _modify_action_space does; skrl
    sizes its policy and memory from single_action_space."""
    import gymnasium as gym
    import torch

    class ClampActions(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            u = env.unwrapped
            shape = u.single_action_space.shape
            u.single_action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=shape)
            u.action_space = gym.vector.utils.batch_space(u.single_action_space, u.num_envs)
            self.term = self.trunc = None
            self.reset_seeds = []

        def reset(self, *, seed=None, options=None):
            self.reset_seeds.append(seed)
            out = self.env.reset(seed=seed, options=options)
            if not bool(torch.isfinite(out[0]["policy"]).all()):
                raise RuntimeError("env reset returned a non-finite observation")
            return out

        def step(self, actions):
            out = self.env.step(torch.clamp(actions, -1.0, 1.0))
            obs, rew = out[0]["policy"], out[1]
            if not (bool(torch.isfinite(obs).all()) and bool(torch.isfinite(rew).all())):
                raise RuntimeError(f"env returned a non-finite observation or reward ({int((~torch.isfinite(obs)).sum())} "
                                   f"obs, {int((~torch.isfinite(rew)).sum())} reward elements)")
            self.term = out[2].detach().clone().bool().view(-1)
            self.trunc = out[3].detach().clone().bool().view(-1)
            return out

    return ClampActions


def counting_wrapper(base):
    """Subclass of skrl's IsaacLabWrapper that counts what the AGENT receives, step by step, against the env's own
    flags captured by the clamp wrapper underneath it. skrl's GAE (time_limit_bootstrap False) uses
    not_done = ~terminated: a truncated-not-terminated step bootstraps V(next episode's first obs) and carries the
    next episode's lambda-trace back; an overlap step (terminated and truncated) is terminal. It also keeps the return
    (the env's reward, before skrl's x0.01 shaper) and length of the last 100 finished episodes, as RSL-RL's logger
    does, for the per-update trace (rolling())."""
    import collections
    import torch

    class Counting(base):
        def __init__(self, env):
            super().__init__(env)
            self.key_at_wrap = self._seed
            self.counts = dict(steps=0, terminated=0, truncated=0, overlap=0, gae_cut=0, gae_carry=0,
                               flags_mismatch_steps=0)
            self._ret = self._len = None
            self.episodes = collections.deque(maxlen=100)

        def rolling(self):
            if not self.episodes:
                return None, None
            return (sum(r for r, _ in self.episodes) / len(self.episodes),
                    sum(n for _, n in self.episodes) / len(self.episodes))

        def step(self, actions):
            obs, rew, term, trunc, info = super().step(actions)
            t, tr = term.view(-1).bool(), trunc.view(-1).bool()
            c = self.counts
            c["steps"] += 1
            c["terminated"] += int(t.sum())
            c["truncated"] += int(tr.sum())
            c["overlap"] += int((t & tr).sum())
            c["gae_cut"] += int(t.sum())                     # not_done = 0: GAE stops at the boundary
            c["gae_carry"] += int((tr & ~t).sum())           # time-out: bootstraps the next episode, trace carried
            raw = self._env
            c["flags_mismatch_steps"] += int(not (torch.equal(t, raw.term) and torch.equal(tr, raw.trunc)))
            r = rew.view(-1).detach().double()
            if self._ret is None:
                self._ret, self._len = torch.zeros_like(r), torch.zeros_like(r)
            self._ret += r
            self._len += 1
            done = t | tr
            if bool(done.any()):
                self.episodes.extend(zip(self._ret[done].tolist(), self._len[done].tolist()))
                self._ret[done] = 0.0
                self._len[done] = 0.0
            return obs, rew, term, trunc, info

    return Counting


# ----------------------------------------------------------------------------------------------- training
def run_classified(runner):
    """runner.run() as IsaacLab's skrl train.py calls it; any exception is caught and returned."""
    try:
        runner.run()
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def _log_std(policy):
    for n, p in policy.named_parameters():
        if n.endswith("log_std_parameter"):
            return p
    raise AttributeError("policy has no log_std_parameter")


def action_std(policy):
    """The std skrl's GaussianMixin samples with: exp(clamp(log_std_parameter, min_log_std, max_log_std))."""
    import torch
    ls = _log_std(policy).detach()
    if policy._g_clip_log_std:
        ls = torch.clamp(ls, min=policy._g_min_log_std, max=policy._g_max_log_std)
    return ls.exp()


def agent_health(agent):
    """Finite model parameters and finite preprocessor statistics; the log-std at its floor is flagged, not failed
    (skrl clips it, so the std cannot reach <= 0 the way RSL-RL's raw std can)."""
    import torch
    mods = {"policy": agent.policy}
    if agent.value is not None and agent.value is not agent.policy:
        mods["value"] = agent.value
    bad = [f"{k}.{n}" for k, m in mods.items() for n, p in m.named_parameters() if not bool(torch.isfinite(p).all())]
    for name in ("observation_preprocessor", "state_preprocessor", "value_preprocessor"):
        m = agent.checkpoint_modules.get(name)
        if m is not None:
            bad += [f"{name}.{n}" for n, b in m.named_buffers() if not bool(torch.isfinite(b).all())]
    ls = _log_std(agent.policy).detach()
    floor = getattr(agent.policy, "_g_min_log_std", -20.0)
    std = action_std(agent.policy)
    return dict(ok=not bad, nonfinite=bad, log_std_at_floor=[int(i) for i in torch.nonzero(ls <= floor).view(-1)],
                std=[float(x) for x in std.cpu()])


def classify(err, health, pilot_finite=True, final_ok=True):
    """The run status, one rule for the trainer, the self-test and the launcher's meta check (PRE-REGISTERED, the PI; the
    same rule as rl-games' rlg_arm.classify):
      "diverged" -- non-finite parameters or preprocessor statistics at the end of training; or, with a healthy agent,
                    non-finite actions on the export-pilot inputs of ANY exported policy, ladder or final. A recorded
                    result: the lane continues, the final is never scored (drop_nonfinite withdraws a finite final's
                    export, so a diverged run has no final_model.pt), best screens the finite ladder that remains.
      "error"    -- any other failure, and the lane stops: an exception with a healthy agent (including the env's own
                    non-finite output), or a healthy agent without a finite final checkpoint (final_ok False). Never
                    "diverged".
      "ok"       -- otherwise.
    final_ok is export_policies' final["ok"] before the pilot; the trainer classifies before the export (final_ok True),
    after it, and after the pilot (pilot_finite)."""
    if not health["ok"]:
        return "diverged"
    if err or not final_ok:
        return "error"
    return "ok" if pilot_finite else "diverged"


# ----------------------------------------------------------------------------------------------- export
def export_module(agent, with_scaler=True):
    """A plain nn.Module rebuilt from the trained agent, on the CPU: the FROZEN observation scaler (eval-mode
    RunningStandardScaler: clamp((x - mean) / (sqrt(var) + eps), -clip, clip), mean/var cast to float32 as skrl
    does), the shared net_container and the policy head -> the mean action. The action std is a buffer beside it
    (action_std), for the sampled diagnostic. with_scaler=False is the negative control."""
    import torch
    import torch.nn as nn
    pol = agent.policy
    pre = agent.checkpoint_modules.get("observation_preprocessor")

    class SkrlPolicyExport(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = copy.deepcopy(pol.net_container).cpu()
            self.head = copy.deepcopy(pol.policy_layer).cpu()
            if pre is not None and with_scaler:
                self.register_buffer("obs_mean", pre.running_mean.detach().float().cpu().clone())
                self.register_buffer("obs_var", pre.running_variance.detach().float().cpu().clone())
                self.eps, self.clip = float(pre.epsilon), float(pre.clip_threshold)
                self.scaled = True
            else:
                self.scaled = False
            self.register_buffer("action_std", action_std(pol).float().cpu().clone())

        def forward(self, x):
            if self.scaled:
                x = torch.clamp((x - self.obs_mean) / (torch.sqrt(self.obs_var) + self.eps),
                                min=-self.clip, max=self.clip)
            return self.head(self.net(x))

    m = SkrlPolicyExport()
    m.eval()
    return m


def save_trace(agent, path, n_obs, with_scaler=True):
    """torch.jit.trace of export_module on CPU (skrl's shared model is a text-templated class with a _shared_output
    cache, so it is rebuilt rather than scripted)."""
    import torch
    m = export_module(agent, with_scaler=with_scaler)
    ex = torch.zeros((2, n_obs), dtype=torch.float32)
    with torch.no_grad():
        t = torch.jit.trace(m, ex, check_trace=False)
    torch.jit.save(t, path)


def export_policies(agent, out, raw_dir, ladder, final_update, rollout, n_obs, algo="ppo"):
    """ckpt/<algo>_<updates*rollout>_steps.pt for every ladder update (the evaluator's best-rule screen reads wave
    1's naming unchanged), final_model.pt (trace) and final_model_state.pt (skrl's own checkpoint of the final
    update). Every entry carries `updates`; fold by update count, never by file name. Diverged runs too: missing or
    non-finite checkpoints are listed, never exported."""
    import shutil
    ckpt = os.path.join(out, "ckpt")
    os.makedirs(ckpt, exist_ok=True)
    rec = dict(ladder=[], nonfinite=[], missing=[])
    for u in ladder:
        m = os.path.join(raw_dir, f"agent_{u}.pt")
        if not os.path.exists(m):
            rec["missing"].append(u)
            continue
        agent.load(m)
        h = agent_health(agent)
        if not h["ok"]:
            rec["nonfinite"].append(dict(updates=u, **h))
            continue
        p = os.path.join(ckpt, f"{algo}_{u * rollout}_steps.pt")
        save_trace(agent, p, n_obs)
        rec["ladder"].append(dict(updates=u, steps=u * rollout, model=m, path=p))
    m = os.path.join(raw_dir, f"agent_{final_update}.pt")
    fin = dict(updates=int(final_update), steps=int(final_update) * rollout, model=m)
    if not os.path.exists(m):
        rec["final"] = dict(fin, ok=False, missing=True)
        return rec
    agent.load(m)
    h = agent_health(agent)
    fin.update(health=h, ok=h["ok"])
    if h["ok"]:
        fin["path"] = os.path.join(out, "final_model.pt")
        save_trace(agent, fin["path"], n_obs)
        shutil.copy(m, os.path.join(out, "final_model_state.pt"))
    rec["final"] = fin
    return rec


def pilot_inputs(obs, seed):
    """The env's current observations plus 30 seeded Gaussian perturbations of them (sigma 0.1 / 1 / 10, ten each),
    as wave 1; non-finite entries of a diverged env's observations are zeroed."""
    import torch
    g = torch.Generator().manual_seed(seed)
    x0 = torch.nan_to_num(obs.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
    return torch.cat([x0] + [x0 + s * torch.randn(x0.shape, generator=g) for s in (0.1, 1.0, 10.0) for _ in range(10)])


def agent_mean(agent, x):
    """skrl's own deterministic action: agent.act in eval mode, outputs["mean_actions"] (what skrl's trainer.eval
    steps the env with when stochastic_evaluation is False). The shared model's _shared_output cache is cleared
    afterwards (the policy role sets it; only the value role clears it)."""
    import torch
    was = agent.training
    agent.enable_training_mode(False)
    agent.enable_models_training_mode(False)
    try:
        with torch.no_grad():
            _, outputs = agent.act(x, None, timestep=0, timesteps=1)
        return outputs["mean_actions"]
    finally:
        if hasattr(agent.policy, "_shared_output"):
            agent.policy._shared_output = None
        agent.enable_training_mode(was)


PILOT_CALLS = 3     # each trace is called this many times: TorchScript's profiling executor may run an optimized graph
                    # from the 2nd/3rd call on, and the evaluator calls it hundreds of times


def export_pilot_each(agent, pairs, obs, device, seed):
    """Every trace against skrl's agent.act mean action at the same weights (pairs = (skrl checkpoint, trace)), on
    pilot_inputs. Steps no env. Each trace is called PILOT_CALLS times and every output compared. One max |difference|
    per pair; a non-finite difference (non-finite actions from the agent or the trace) counts as inf."""
    import torch
    x = pilot_inputs(obs, seed).to(device)
    out = []
    for raw, jit_path in pairs:
        agent.load(raw)
        a = agent_mean(agent, x)
        jit = torch.jit.load(jit_path, map_location=device)
        jit.eval()
        with torch.no_grad():
            bs = [jit(x) for _ in range(PILOT_CALLS)]
        d = torch.cat([(a.float() - b.float()).abs().flatten() for b in bs])
        out.append(float(d.max()) if bool(torch.isfinite(d).all()) else math.inf)
    return out


def export_pilot(agent, pairs, obs, device, seed):
    """The max over export_pilot_each (0.0 for no pairs)."""
    return max(export_pilot_each(agent, pairs, obs, device, seed), default=0.0)


def drop_nonfinite(export, out, diffs):
    """After the pilot: a policy whose pilot actions are non-finite is not a policy. Its export is deleted and it
    moves to export["nonfinite"] (reason "pilot"); if it is the final, final_model.pt / final_model_state.pt are
    deleted and the final is not ok. Entries are export["ladder"] then the final (if ok), in pilot order. Returns
    True if anything was dropped: the run is then "diverged" (classify), and a diverged run's final is never scored,
    so a FINITE final is withdrawn too (its export deleted, final["withdrawn"] says why; the raw checkpoint stays). The
    launcher's diverged branch then finds no final and the best screen sees the remaining ladder only."""
    entries = list(export["ladder"]) + ([export["final"]] if export["final"].get("ok") else [])
    dropped = False
    for e, d in zip(entries, diffs):
        if d != math.inf:
            continue
        dropped = True
        if e is export["final"]:
            for f in ("final_model.pt", "final_model_state.pt"):
                if os.path.exists(os.path.join(out, f)):
                    os.remove(os.path.join(out, f))
            export["final"] = dict(e, ok=False, pilot_nonfinite=True)
            export["final"].pop("path", None)
        else:
            os.remove(e["path"])
            export["ladder"].remove(e)
            export["nonfinite"].append(dict(updates=e["updates"], reason="pilot"))
    if dropped and export["final"].get("ok"):
        for f in ("final_model.pt", "final_model_state.pt"):
            if os.path.exists(os.path.join(out, f)):
                os.remove(os.path.join(out, f))
        e = dict(export["final"], ok=False,
                 withdrawn="diverged run (the pilot dropped ladder updates); a diverged run's final is not scored")
        e.pop("path", None)
        export["final"] = e
    return dropped


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)
