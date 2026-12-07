"""The rl-games learner logic of the IsaacLab RL-library arm (wave 3), kept out of the generated trainer so that it can
be exercised on CPU without IsaacSim (cpu_selftest_rlg.py) and read in one place. Design: ../wave34/README.md, section 8.

Imported by train_v6_isaac_rlg.py (the new rl-games venv). Module level is stdlib only; torch / gymnasium / yaml /
rl_games are imported inside the functions that need them, so the config and ladder arithmetic are testable anywhere.
The ladder arithmetic and the smoke action sequence are wave 1's (rslrl_arm.py, staged beside this file and
md5-pinned), so every library saves the same 20 update counts and replays the same smoke actions.

Facts from the fork this module relies on (isaac-sim/rl_games, branch python3.11 at 6b3534f, version 1.6.1):
  - torch_runner.Runner.load deep-copies the yaml and load_config seeds torch / CUDA / numpy / random with
    params.seed; run({"train": True}) builds A2CAgent and calls train();
  - common/a2c_common.ContinuousA2CBase.train (the loop a2c_continuous runs; A2CBase.train is an empty stub and the
    discrete agent's loop is DiscreteA2CBase.train):
    update_epoch() (epoch_num += 1), then train_epoch() (horizon_length steps, then the update), then
    self.frame += batch, then write_stats(...), which ends with algo_observer.after_print_stats(frame, epoch_num,
    total_time) -- its ONLY observer call in this loop -- before the score_to_win and max_epochs checks. So the observer
    sees epoch k once, right after its update. Its `frame` argument is read BEFORE the increment (k - 1 epochs of
    frames); the trace records algo.frame (k epochs) instead;
  - play_steps adds gamma * V(s_t) * time_outs to the shaped reward when value_bootstrap is set (V of the obs the action
    was taken from, denormalized); discount_values cuts the GAE trace at every done (dones = terminated | truncated);
  - algos_torch/models.ModelA2CContinuousLogStd.Network: norm_obs (RunningMeanStd, eval formula
    clamp((x - mean.float()) / sqrt(var.float() + eps), -5, 5)) -> a2c_network (A2CBuilder.Network, separate False:
    actor_cnn (empty) -> flatten(1) -> actor_mlp -> mu -> mu_act; fixed sigma = log-std parameter);
  - A2CBase.save(fn) writes fn + ".pth" (model incl. running_mean_std / value_mean_std, optimizer, epoch, frame);
    torch_ext.load_checkpoint loads it with weights_only=False;
  - players.PpoPlayerContinuous.get_action(obs, is_deterministic=True) returns rescale_actions(low, high,
    clamp(mu, -1, 1)), which on IsaacLab's Box(-clip_actions, clip_actions) = Box(-1, 1) is clamp(mu, -1, 1).
"""
import copy
import hashlib
import json
import math
import os

# rl-games "defaults": IsaacLab 6.1.14's own quadcopter task config, host_A ~/source/IsaacLab3 at ffff603
RLG_CFG = ("/<home-A>/source/IsaacLab3/source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter/agents/"
           "rl_games_ppo_cfg.yaml")
RLG_CFG_MD5 = "9b29666d"
RLG_WRAPPER = "/<home-A>/source/IsaacLab3/source/isaaclab_rl/isaaclab_rl/rl_games/rl_games.py"
RLG_WRAPPER_MD5 = "cb513b52"
RLG_VERSION = "1.6.1"
FORK_COMMIT = "6b3534f29568158e9e29ec8bf83cc88fce5f0cae"    # isaac-sim/rl_games, branch python3.11
# the scene size the yaml's minibatch_size was written for (quadcopter_env_cfg.py:59, num_envs=4096): its 24,576 is
# 4 minibatches of a 4,096 x 24 rollout, and the protocol keeps that COUNT, as for RSL-RL and skrl
ISAACLAB_QUAD_NUM_ENVS = 4096


# ----------------------------------------------------------------------------------------------- agent config
def load_cfg(path=RLG_CFG, md5_8=RLG_CFG_MD5):
    """The library's own agent config, md5-pinned, parsed as IsaacLab's rl_games train.py parses it: its registry loader
    (isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry) uses yaml.full_load."""
    import yaml
    with open(path, "rb") as f:
        raw = f.read()
    got = hashlib.md5(raw).hexdigest()[:8]
    if got != md5_8:
        raise ValueError(f"{path} md5 {got}, want {md5_8}")
    cfg = yaml.full_load(raw.decode())
    if not isinstance(cfg, dict) or not isinstance((cfg.get("params") or {}).get("config"), dict):
        raise ValueError(f"{path} parsed to {type(cfg).__name__} without params.config")
    return cfg


def iterations(timesteps, num_envs, n_steps):
    return math.ceil(timesteps / (num_envs * n_steps))


def default_minibatches(cfg, num_envs=ISAACLAB_QUAD_NUM_ENVS):
    c = cfg["params"]["config"]
    batch = num_envs * int(c["horizon_length"])
    if batch % int(c["minibatch_size"]):
        raise ValueError(f"the yaml's minibatch_size {c['minibatch_size']} does not divide its batch {batch}")
    return batch // int(c["minibatch_size"])


def protocol_cfg(cfg, *, num_envs, n_steps, timesteps, seed, device, out):
    """A deep copy of the library defaults with the protocol's data shape, the run seed and the overrides of README
    section 8.3. Every other value stays as the yaml ships it. Returns the copy; the input is never modified."""
    c = copy.deepcopy(cfg)
    p, k = c["params"], c["params"]["config"]
    nmb = default_minibatches(cfg)
    rollout = int(num_envs) * int(n_steps)
    if rollout % nmb:
        raise ValueError(f"rollout {rollout} is not divisible into the yaml's {nmb} minibatches")
    it = iterations(timesteps, num_envs, n_steps)
    p["seed"] = int(seed)
    k["horizon_length"] = int(n_steps)
    k["num_actors"] = int(num_envs)                  # IsaacLab's train.py: env.unwrapped.num_envs
    k["minibatch_size"] = rollout // nmb
    k["max_epochs"] = it                             # epoch k = k updates = k * rollout transitions
    k["device"] = k["device_name"] = device          # the env's device, as IsaacLab's train.py sets it
    k["score_to_win"] = float("inf")                 # rl-games stops once the mean training return passes it
    k["save_frequency"] = 0                          # the library's periodic files: off (the ladder hook saves)
    k["save_best_after"] = it + 1                    # the library's best-by-training-return file: never
    out = os.path.abspath(out)
    k["train_dir"], k["full_experiment_name"] = os.path.dirname(out), os.path.basename(out)   # experiment_dir = out
    return c


# ----------------------------------------------------------------------------------------------- ladder
def ladder_updates(timesteps, num_envs, n_steps):
    """Update counts of the 20 SB3-matched ladder checkpoints (wave 1's iterations + 1): 30, 61, 91, ... 610."""
    import rslrl_arm
    return [it + 1 for it in rslrl_arm.ladder_iterations(timesteps, num_envs, n_steps)]


def _mean(xs):
    import torch
    xs = [torch.as_tensor(x).detach().float().mean() for x in (xs or [])]
    return float(torch.stack(xs).mean()) if xs else None


def ladder_observer(base):
    """A subclass of IsaacAlgoObserver (IsaacLab's own, so its logging is unchanged), built as
    ladder_observer(IsaacAlgoObserver)(ladder, final_update, raw_dir). after_print_stats runs right after epoch k's
    update: one trace row (losses, KL, learning rate, action std, rl-games' 100-game reward and length meters), and at
    the ladder epochs and the final one algo.save(raw_dir/agent_<k>) (rl-games' own checkpoint, agent_<k>.pth).
    rl-games' save retries 5 times and then raises (torch_ext.safe_filesystem_op), which ends training with an error;
    an update is listed in `saved` only if its .pth then exists and is non-empty, otherwise in `save_missing`.
    Nothing here runs a forward pass, so training is untouched (the self-test's hook-on / hook-off twin)."""
    import inspect

    class LadderObserver(base):
        def __init__(self, ladder, final_update, raw_dir):
            super().__init__()
            self.keep = set(ladder) | {int(final_update)}
            self.raw_dir = raw_dir
            self.saved, self.save_missing, self.trace, self._stats = [], [], [], {}

        def after_init(self, algo):
            super().after_init(algo)
            os.makedirs(self.raw_dir, exist_ok=True)
            lib_ws = algo.write_stats
            sig = inspect.signature(lib_ws)

            def write_stats(*a, **kw):
                b = sig.bind(*a, **kw).arguments
                self._stats = dict(a_loss=_mean(b.get("a_losses")), c_loss=_mean(b.get("c_losses")),
                                   entropy=_mean(b.get("entropies")), kl=_mean(b.get("kls")),
                                   last_lr=float(b["last_lr"]) if b.get("last_lr") is not None else None)
                return lib_ws(*a, **kw)
            algo.write_stats = write_stats

        def after_print_stats(self, frame, epoch_num, total_time):
            super().after_print_stats(frame, epoch_num, total_time)
            al = self.algo
            std = al.model.a2c_network.sigma.detach().exp()
            gr = al.game_rewards.get_mean() if al.game_rewards.current_size > 0 else None
            gl = al.game_lengths.get_mean() if al.game_lengths.current_size > 0 else None
            self.trace.append(dict(update=int(epoch_num), frame=int(al.frame), **self._stats,
                                   mean_std=float(std.mean()), min_std=float(std.min()),
                                   mean_reward=None if gr is None else float(gr[0]),
                                   mean_episode_length=None if gl is None else float(gl)))
            if int(epoch_num) in self.keep:
                p = os.path.join(self.raw_dir, f"agent_{int(epoch_num)}")
                al.save(p)
                ok = os.path.isfile(p + ".pth") and os.path.getsize(p + ".pth") > 0
                (self.saved if ok else self.save_missing).append(int(epoch_num))

    return LadderObserver


# ----------------------------------------------------------------------------------------------- env boundary
def finite_wrapper():
    """A gymnasium.Wrapper between IsaacLab's RlGamesVecEnvWrapper and the IsaacLab env:
      - records the env's own (terminated, truncated) of every step, where the rl-games wrapper reads them;
      - records the seed every reset() receives (rl-games resets unseeded: [None]);
      - raises on a non-finite observation (reset or step) or reward from the env: a plant fault, classified "error"
        (rl-games does not check; a NaN action reaching the env would otherwise train on as a "diverged" run).
    It does not clamp: RlGamesVecEnvWrapper clamps actions to +-clip_actions (1.0, the yaml) before env.step and
    exposes Box(-1, 1) to rl-games; the env's own spaces are left as the library path leaves them."""
    import gymnasium as gym
    import torch

    class FiniteEnv(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            self.term = self.trunc = None
            self.reset_seeds = []

        def reset(self, *, seed=None, options=None):
            self.reset_seeds.append(seed)
            out = self.env.reset(seed=seed, options=options)
            if not bool(torch.isfinite(out[0]["policy"]).all()):
                raise RuntimeError("env reset returned a non-finite observation")
            return out

        def step(self, actions):
            out = self.env.step(actions)
            obs, rew = out[0]["policy"], out[1]
            if not (bool(torch.isfinite(obs).all()) and bool(torch.isfinite(rew).all())):
                raise RuntimeError(f"env returned a non-finite observation or reward ({int((~torch.isfinite(obs)).sum())} "
                                   f"obs, {int((~torch.isfinite(rew)).sum())} reward elements)")
            self.term = out[2].detach().clone().bool().view(-1)
            self.trunc = out[3].detach().clone().bool().view(-1)
            return out

    return FiniteEnv


def counting_wrapper(base):
    """Subclass of IsaacLab's RlGamesVecEnvWrapper that counts what rl-games RECEIVES, step by step, against the env's
    own flags captured by the finite wrapper underneath: dones (rl-games cuts the GAE trace on them) and
    extras["time_outs"] (it adds gamma * V(s_t) * time_outs to the reward). The key is removed from the env's
    persistent extras before every step, so steps_with_time_outs counts steps on which the wrapper set it.
    first_step_ep_len_max: the env's episode_length_buf max at the first step, before stepping (the clock the first
    rollout starts from; rl-games itself never randomizes it)."""
    import torch

    class Counting(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.init_counts()

        def init_counts(self):
            self.counts = dict(steps=0, steps_with_time_outs=0, dones=0, time_outs=0, terminated=0, truncated=0,
                               overlap=0, time_outs_mismatch_steps=0, dones_mismatch_steps=0,
                               first_step_ep_len_max=None)

        def step(self, actions):
            u = self.unwrapped
            if isinstance(getattr(u, "extras", None), dict):
                u.extras.pop("time_outs", None)
            c = self.counts
            if c["first_step_ep_len_max"] is None:
                c["first_step_ep_len_max"] = int(torch.as_tensor(u.episode_length_buf).max())
            obs, rew, dones, extras = super().step(actions)
            term, trunc = self.env.term.to(dones.device), self.env.trunc.to(dones.device)
            dn = dones.bool().view(-1)
            c["steps"] += 1
            c["dones"] += int(dn.sum())
            c["terminated"] += int(term.sum())
            c["truncated"] += int(trunc.sum())
            c["overlap"] += int((term & trunc).sum())        # bootstrapped by rl-games (time_outs = truncated)
            c["dones_mismatch_steps"] += int(not torch.equal(dn, term | trunc))
            if "time_outs" in extras:
                to = extras["time_outs"].bool().view(-1).to(dn.device)
                c["steps_with_time_outs"] += 1
                c["time_outs"] += int(to.sum())
                c["time_outs_mismatch_steps"] += int(not torch.equal(to, trunc))
            return obs, rew, dones, extras

    return Counting


def register_env(vec_env, gpu_env_cls):
    """IsaacLab's train.py registration, verbatim in effect: the rl-games vecenv type and the 'rlgpu' env config."""
    from rl_games.common import env_configurations, vecenv
    vecenv.register("IsaacRlgWrapper",
                    lambda config_name, num_actors, **kwargs: gpu_env_cls(config_name, num_actors, **kwargs))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: vec_env})


# ----------------------------------------------------------------------------------------------- training
def run_classified(runner):
    """runner.run as IsaacLab's rl_games train.py calls it; any exception is caught and returned."""
    try:
        runner.run({"train": True, "play": False, "sigma": None})
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def agent_health(algo):
    """Finite model parameters and finite normalizer statistics (running_mean_std, value_mean_std are buffers of the
    model). The std is exp(sigma) of a fixed log-std parameter, so it cannot reach <= 0; a non-finite one is caught as
    a non-finite parameter."""
    import torch
    m = algo.model
    bad = [n for n, p in m.named_parameters() if not bool(torch.isfinite(p).all())]
    bad += [n for n, b in m.named_buffers() if b.is_floating_point() and not bool(torch.isfinite(b).all())]
    std = m.a2c_network.sigma.detach().exp()
    return dict(ok=not bad, nonfinite=bad, std=[float(x) for x in std.cpu()])


def classify(err, health, pilot_finite=True, final_ok=True):
    """The run status, one rule for the trainer, the self-test and the launcher's meta check (PRE-REGISTERED, the PI):
      "diverged" -- non-finite parameters or normalizer statistics at the end of training; or, with a healthy agent,
                    non-finite actions on the export-pilot inputs of ANY exported policy, ladder or final. A recorded
                    result: the lane continues, the final is never scored (drop_nonfinite withdraws a finite final's
                    export, so a diverged run has no final_model.pt), best screens the finite ladder that remains.
      "error"    -- any other failure, and the lane stops: an exception with a healthy agent (including the env's own
                    non-finite output), or a healthy agent without a finite final checkpoint (final_ok False: a missing
                    agent_<final>.pth -- training ended before the final update, or its save failed -- or one that does
                    not load finite). Never "diverged".
      "ok"       -- otherwise.
    final_ok is export_policies' final["ok"] before the pilot; the trainer classifies before the export (final_ok True),
    after it, and after the pilot (pilot_finite)."""
    if not health["ok"]:
        return "diverged"
    if err or not final_ok:
        return "error"
    return "ok" if pilot_finite else "diverged"


# ----------------------------------------------------------------------------------------------- export
def export_module(model, with_norm=True):
    """A plain nn.Module rebuilt from the trained ModelA2CContinuousLogStd.Network, on the CPU: the FROZEN observation
    RunningMeanStd in rl-games' eval formula (mean / var cast to float32 as rl-games casts them), actor_cnn (empty,
    asserted) -> flatten(1) -> actor_mlp -> mu -> mu_act: the mean action. The action std exp(sigma) is a buffer beside
    it (action_std), for the sampled diagnostic. with_norm=False is the negative control."""
    import torch
    import torch.nn as nn
    net = model.a2c_network
    if not (isinstance(net.actor_cnn, nn.Sequential) and len(net.actor_cnn) == 0):
        raise ValueError("export: the network has a CNN; this arm's export covers the MLP policy only")
    for flag, want in (("separate", False), ("has_rnn", False), ("fixed_sigma", True), ("is_continuous", True)):
        if bool(getattr(net, flag)) != want:
            raise ValueError(f"export: a2c_network.{flag} is {getattr(net, flag)}, the export assumes {want}")
    rms = getattr(model, "running_mean_std", None) if model.normalize_input else None

    class RlGamesPolicyExport(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = copy.deepcopy(net.actor_mlp).cpu()
            self.mu = copy.deepcopy(net.mu).cpu()
            self.mu_act = copy.deepcopy(net.mu_act).cpu()
            if rms is not None and with_norm:
                self.register_buffer("obs_mean", rms.running_mean.detach().float().cpu().clone())
                self.register_buffer("obs_var", rms.running_var.detach().float().cpu().clone())
                self.eps = float(rms.epsilon)
                self.normed = True
            else:
                self.normed = False
            self.register_buffer("action_std", net.sigma.detach().exp().float().cpu().clone())

        def forward(self, x):
            if self.normed:
                x = torch.clamp((x - self.obs_mean) / torch.sqrt(self.obs_var + self.eps), min=-5.0, max=5.0)
            return self.mu_act(self.mu(self.mlp(x.flatten(1))))

    m = RlGamesPolicyExport()
    m.eval()
    return m


def save_trace(model, path, n_obs, with_norm=True):
    import torch
    m = export_module(model, with_norm=with_norm)
    with torch.no_grad():
        t = torch.jit.trace(m, torch.zeros((2, n_obs), dtype=torch.float32), check_trace=False)
    torch.jit.save(t, path)


def load_weights(model, ckpt):
    """rl-games' own checkpoint (agent_<k>.pth) into the model: weights incl. both normalizers."""
    from rl_games.algos_torch import torch_ext
    model.load_state_dict(torch_ext.load_checkpoint(ckpt)["model"])


def export_policies(algo, out, raw_dir, ladder, final_update, rollout, n_obs, algo_name="ppo"):
    """ckpt/<algo>_<updates*rollout>_steps.pt for every ladder update (the evaluator's screen reads wave 1's naming),
    final_model.pt (trace) and final_model_state.pth (rl-games' own checkpoint of the final update). Every entry carries
    `updates`; fold by update count, never by file name. Diverged runs too: missing or non-finite checkpoints are
    listed, never exported."""
    import shutil
    ckpt = os.path.join(out, "ckpt")
    os.makedirs(ckpt, exist_ok=True)
    rec = dict(ladder=[], nonfinite=[], missing=[])
    for u in ladder:
        m = os.path.join(raw_dir, f"agent_{u}.pth")
        if not os.path.exists(m):
            rec["missing"].append(u)
            continue
        load_weights(algo.model, m)
        h = agent_health(algo)
        if not h["ok"]:
            rec["nonfinite"].append(dict(updates=u, **h))
            continue
        p = os.path.join(ckpt, f"{algo_name}_{u * rollout}_steps.pt")
        save_trace(algo.model, p, n_obs)
        rec["ladder"].append(dict(updates=u, steps=u * rollout, model=m, path=p))
    m = os.path.join(raw_dir, f"agent_{final_update}.pth")
    fin = dict(updates=int(final_update), steps=int(final_update) * rollout, model=m)
    if not os.path.exists(m):
        rec["final"] = dict(fin, ok=False, missing=True)
        return rec
    load_weights(algo.model, m)
    h = agent_health(algo)
    fin.update(health=h, ok=h["ok"])
    if h["ok"]:
        fin["path"] = os.path.join(out, "final_model.pt")
        save_trace(algo.model, fin["path"], n_obs)
        shutil.copy(m, os.path.join(out, "final_model_state.pth"))
    rec["final"] = fin
    return rec


def pilot_inputs(obs, seed):
    """The env's current observations plus 30 seeded Gaussian perturbations of them (sigma 0.1 / 1 / 10, ten each),
    as waves 1-2; non-finite entries of a diverged env's observations are zeroed."""
    import torch
    g = torch.Generator().manual_seed(seed)
    x0 = torch.nan_to_num(obs.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
    return torch.cat([x0] + [x0 + s * torch.randn(x0.shape, generator=g) for s in (0.1, 1.0, 10.0) for _ in range(10)])


def make_player(runner, env_info):
    """rl-games' own player for the resolved params, as IsaacLab's rl_games play.py builds it: env_info supplied (no
    env of its own), batch dimension on."""
    runner.params["config"]["env_info"] = env_info
    player = runner.create_player()
    player.has_batch_dimension = True
    return player


PILOT_CALLS = 3     # the trace is called this many times per policy: TorchScript's profiling executor may run an
                    # optimized graph from the 2nd/3rd call on, and the evaluator calls it hundreds of times


def export_pilot_each(player, pairs, obs, device, seed):
    """Every trace against rl-games' own PpoPlayerContinuous restored from the same checkpoint (pairs = (agent_<k>.pth,
    trace)), on pilot_inputs; steps no env. The trace is called PILOT_CALLS times and every output is compared. Two
    differences per call, the max over all reported: the unclamped mean (the player's model 'mus', eval mode) against
    trace(x), and the player's deterministic action get_action(x, True) -- clamp(mu) on the +-1 box -- against
    clamp(trace(x), -1, 1), the action the evaluator takes. A non-finite difference counts as inf.
    A RuntimeError from the player counts as inf only when the trace's own outputs are non-finite (a non-finite policy:
    the player's forward samples Normal(mu, mu * 0 + sigma), and torch.normal refuses a NaN std instead of returning
    NaN actions). Otherwise it is re-raised (a CUDA OOM or an API error on a healthy policy is an error, never a
    divergence); so is any exception from the trace itself."""
    import torch
    x = pilot_inputs(obs, seed).to(device)
    out = []
    for raw, jit_path in pairs:
        player.restore(raw)
        player.model.eval()
        jit = torch.jit.load(jit_path, map_location=device)
        jit.eval()
        with torch.no_grad():
            bs = [jit(x) for _ in range(PILOT_CALLS)]
        try:
            with torch.no_grad():
                res = player.model({"is_train": False, "prev_actions": None, "obs": player._preproc_obs(x),
                                    "rnn_states": None})
                act = player.get_action(x, is_deterministic=True)
        except RuntimeError:
            if all(bool(torch.isfinite(b).all()) for b in bs):
                raise
            out.append(math.inf)
            continue
        d = torch.cat([t for b in bs for t in ((res["mus"].float() - b.float()).abs().flatten(),
                                               (act.float() - torch.clamp(b.float(), -1.0, 1.0)).abs().flatten())])
        out.append(float(d.max()) if bool(torch.isfinite(d).all()) else math.inf)
    return out


def drop_nonfinite(export, out, diffs):
    """After the pilot: a policy whose pilot actions are non-finite is not a policy. Its export is deleted and it moves
    to export["nonfinite"] (reason "pilot"); if it is the final, final_model.pt / final_model_state.pth are deleted and
    the final is not ok. Entries are export["ladder"] then the final (if ok), in pilot order. Returns True if anything
    was dropped: the run is then "diverged" (classify), and a diverged run's final is never scored, so a FINITE final
    is withdrawn too (its export deleted, final["withdrawn"] says why; raw/agent_<final>.pth stays). The launcher's
    diverged branch then finds no final and the best screen sees the remaining ladder only."""
    entries = list(export["ladder"]) + ([export["final"]] if export["final"].get("ok") else [])
    dropped = False
    for e, d in zip(entries, diffs):
        if d != math.inf:
            continue
        dropped = True
        if e is export["final"]:
            for f in ("final_model.pt", "final_model_state.pth"):
                if os.path.exists(os.path.join(out, f)):
                    os.remove(os.path.join(out, f))
            export["final"] = dict(e, ok=False, pilot_nonfinite=True)
            export["final"].pop("path", None)
        else:
            os.remove(e["path"])
            export["ladder"].remove(e)
            export["nonfinite"].append(dict(updates=e["updates"], reason="pilot"))
    if dropped and export["final"].get("ok"):
        for f in ("final_model.pt", "final_model_state.pth"):
            if os.path.exists(os.path.join(out, f)):
                os.remove(os.path.join(out, f))
        e = dict(export["final"], ok=False,
                 withdrawn="diverged run (the pilot dropped ladder updates); a diverged run's final is not scored")
        e.pop("path", None)
        export["final"] = e
    return dropped


def json_safe(obj):
    """A JSON-safe copy of a config that may hold objects (rl-games puts its reward shaper and observer in it)."""
    return json.loads(json.dumps(obj, default=lambda o: f"<{type(o).__name__}>"))


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)
