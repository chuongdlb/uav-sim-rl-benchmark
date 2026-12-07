"""SB3 IsaacLab evaluator — computes the SAME headline metric as ablation_eval.py
(track_success_rate / mean_track_err / reach_success_rate) so IL cells drop straight into
agg_ext.py alongside the CPU sims.

Per-step physical distance d = ||figure8_target - drone_pos|| (identical quantity to the CPU
sims' `harm_distance`). Runs `--episodes` parallel IsaacLab envs = that many episodes in one
episode-length rollout (deterministic policy). Per env: ep_mean = mean d over its first episode,
ep_min = min d. track_success_rate = %(ep_mean < thresh); reach_success_rate = %(ep_min < thresh).

Usage:
  OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 python eval_v5_isaac_sb3.py \
    --task Isaac-Uav-S3-Figure8-v0 --ckpt <run>/final_model.zip --episodes 100 \
    --reach_thresh 0.5 --out <run>/eval.json

  Null-policy control (no checkpoint loaded; --ckpt, if given, only picks the run whose env to rebuild):
    ... --task Isaac-Uav-S1-Waypoint-v0 --algo td3 --baseline zero --episodes 100 --out null.json
"""
import re
import argparse, glob, hashlib, json, os, importlib


def _scorer_stamp():
    """Which evaluator wrote this payload, by CONTENT. The contract stamp fingerprints the plant, never
    the scorer: the 11f/11g IsaacLab payloads were attributed to the deployed eb25c04 blob only by the
    ABSENCE of the `baseline` key (mid-audit 2026-09-27 A-F12, stage 11 end audit B-F10). Read ONCE, at
    import, before Kit starts: it is the file that ran. Never raises."""
    p = os.path.abspath(__file__)
    try:
        with open(p, "rb") as fh:
            return {"path": p, "sha256": hashlib.sha256(fh.read()).hexdigest()}
    except Exception as e:                       # noqa: BLE001
        return {"path": p, "sha256": None, "error": f"{type(e).__name__}: {e}"}


_SCORER = _scorer_stamp()

# --- v6: resolve `uav_envs` to the SHADOW TREE -------------------------------------------------
# uav_envs is an EDITABLE install whose finder hard-codes the canonical tree. Editable finders sit
# on sys.meta_path, consulted BEFORE sys.path, so adding the shadow tree to sys.path is not enough
# and would fail SILENTLY by evaluating the wrong envs. Drop the finder, then assert.
import sys as _sys
_V6 = os.path.expanduser("~/uav_v6")
_sys.meta_path = [f for f in _sys.meta_path
                  if "__editable___uav_envs" not in getattr(type(f), "__module__", "")]
_sys.path.insert(0, os.path.join(_V6, "uav_envs"))
_sys.path.insert(0, os.path.expanduser("~/uav/experiments/multiseed_campaign"))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--algo", choices=["ppo", "td3"], default="ppo")
parser.add_argument("--ckpt", default=None, help="single checkpoint. Exclusive with --ckpt_dir.")
parser.add_argument("--ckpt_dir", default=None,
                    help="Directory of periodic checkpoints (<run>/ckpt/, ~10 per run) plus "
                         "<run>/final_model.zip. Screens every checkpoint, selects the best by "
                         "mean reward, then re-rolls a FRESH episode set for the reported "
                         "metrics. Closes the asymmetry in which IsaacLab alone was scored at "
                         "the FINAL 5M checkpoint while gpb/cf/fm each got a best-by-EvalCallback "
                         "checkpoint -- against our own finding that final-epoch policies retain "
                         "only 43-69%% of peak.")
parser.add_argument("--select_by", choices=["reward", "headline"], default="reward",
                    help="Screening criterion for --ckpt_dir. 'reward' ranks candidates by mean "
                         "episode return (the default, and what every existing result used). "
                         "'headline' ranks by the scenario's own reported metric -- Catch for S8, "
                         "Track for S3, Reach otherwise. On S8 the two are NOT monotone together: "
                         "return and Catch correlate +0.39..+0.67 on PPO but negatively on four of "
                         "five TD3 seeds, so a return-ranked winner can catch nothing. Ranking on "
                         "the metric that gets reported removes that mismatch.")
parser.add_argument("--screen_stride", type=int, default=1,
                    help="Screen every Nth checkpoint (the newest and final_model are always kept). "
                         "A TD3 run writes 80 checkpoints; at ~17 s each a full screen costs ~23 min "
                         "per cell, which is the only reason to subsample.")
parser.add_argument("--episodes", type=int, default=100, help="== num parallel envs")
parser.add_argument("--reach_thresh", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=900)
parser.add_argument("--spawn_jitter", type=float, default=0.1,
                    help="Uniform +/- spawn perturbation (m) at eval. Default 0.1 matches fm's "
                         "native C++ jitter. Without it the fixed-geometry scenarios "
                         "(S1/S3/S4/S7) yield IDENTICAL episodes under a deterministic policy "
                         "-- effective sample size 1, not --episodes. Pass 0.0 to reproduce the "
                         "original (degenerate) campaign evaluation.")
parser.add_argument("--num_obstacles", type=int, default=None,
                    help="override cfg.num_obstacles -- MUST match the training override (S6: 15)")
# --- platform-adapted env settings -------------------------------------------------
# These MUST match the values the policy was trained under. They are read automatically
# from the run's meta.json ("env_overrides"), which train_v5_isaac_sb3.py writes; the
# flags below only exist to override that. Evaluating a moment_scale=0.001 policy on the
# shipped 0.01 drone puts it on a 10x twitchier airframe than the one it learned -- it
# crashes instantly and scores 0, which reads as "the policy never learned".
parser.add_argument("--moment_scale", type=float, default=None)
parser.add_argument("--thrust_to_weight", type=float, default=None)
parser.add_argument("--max_tilt_deg", type=float, default=None)
parser.add_argument("--min_height", type=float, default=None)
parser.add_argument("--no_meta", action="store_true",
                    help="do NOT inherit env_overrides from the run's meta.json")
parser.add_argument("--framework", choices=["sb3", "rl_games"], default="sb3",
                    help="Which library's checkpoint to load. The METRICS are identical either "
                         "way -- rollout() below is the single definition and is never forked. "
                         "Only the policy loader differs (see RlGamesPolicy). This is what makes "
                         "the RQ3 library factorial an apples-to-apples comparison: if the two "
                         "arms were scored by two evaluators, any gap could be the evaluators.")
parser.add_argument("--baseline", choices=["none", "zero", "hover", "random"], default="none",
                    help="trivial-policy control, as in ablation_eval.py: zero/hover = zero action "
                         "(exact hover under the v6 contract), random = uniform on the action box. "
                         "No checkpoint is loaded. --ckpt, if given, only locates the run whose "
                         "meta.json env_overrides to rebuild; --ckpt_dir is refused.")
parser.add_argument("--s2s_dump", default=None, help="record the first 8 envs of the first rollout (sim2sim check A of the IsaacLab source)")
DUMP = []
def _dump_step(obs, action):
    import numpy as _np
    d = raw._robot.data; org = raw._terrain.env_origins
    g = (raw._target_w - org) if hasattr(raw, "_target_w") else None
    DUMP.append(dict(pos=_np.asarray((d.root_pos_w - org)[:8].detach().cpu()), quat=_np.asarray(d.root_quat_w[:8].detach().cpu()), vel=_np.asarray(d.root_lin_vel_w[:8].detach().cpu()),
                     ang=_np.asarray(d.root_ang_vel_w[:8].detach().cpu()), goal=None if g is None else _np.asarray(g[:8].detach().cpu()), obs=_np.asarray(obs)[:8].copy(),
                     action=None if action is None else _np.asarray(action)[:8].copy(), t=_np.asarray(raw.episode_length_buf[:8].detach().cpu())))
def _dump_write():
    import numpy as _np, pickle as _pk
    if args.s2s_dump and DUMP:
        _pk.dump(DUMP, open(args.s2s_dump, "wb"))
import atexit as _atexit; _atexit.register(_dump_write)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True

if args.baseline != "none":
    if args.ckpt_dir:
        raise SystemExit("eval: --baseline loads no checkpoint, so there is nothing to screen; "
                         "pass --ckpt only to rebuild that run's env")
elif bool(args.ckpt) == bool(args.ckpt_dir):
    raise SystemExit("eval: pass exactly one of --ckpt or --ckpt_dir")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
rec = dict(task=args.task, ckpt=args.ckpt, framework=args.framework, algo=args.algo,
           episodes=args.episodes, reach_thresh=args.reach_thresh,
           spawn_jitter=args.spawn_jitter, baseline=args.baseline,
           scorer=_SCORER)                     # before the early returns: a hollow payload names it too
if args.ckpt and not os.path.exists(args.ckpt):
    rec["error"] = "missing ckpt"; json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit
if args.ckpt_dir and not os.path.isdir(args.ckpt_dir):
    rec["error"] = "missing ckpt_dir"; json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import numpy as np
import gymnasium as gym
from isaaclab_rl.sb3 import Sb3VecEnvWrapper
from stable_baselines3 import PPO, TD3

SUBMOD = {
    "Isaac-Uav-S1-Waypoint-v0": "uav_envs.s1_waypoint",
    "Isaac-Uav-S2-RandomWaypoint-v0": "uav_envs.s2_random_waypoint",
    "Isaac-Uav-S3-Figure8-v0": "uav_envs.s3_figure8",
    "Isaac-Uav-S4-GateRacing-v0": "uav_envs.s4_gate_racing",
    "Isaac-Uav-S5-ObstacleNav-v0": "uav_envs.s5_obstacle_nav",
    "Isaac-Uav-S6-ObstacleGateRacing-v0": "uav_envs.s6_obstacle_gate_racing",
    "Isaac-Uav-S7-MazeNavigation-v0": "uav_envs.s7_maze_navigation",
    "Isaac-Uav-S8-DynamicPursuit-v0": "uav_envs.s8_dynamic_pursuit",
}
if args.task not in gym.registry and args.task in SUBMOD:
    importlib.import_module(SUBMOD[args.task])
import uav_envs as _uav_envs
assert _uav_envs.__file__.startswith(_V6), (
    f"WRONG TREE: uav_envs resolved to {_uav_envs.__file__}, not the v6 shadow tree under {_V6}")
print(f"[v6] uav_envs={os.path.dirname(_uav_envs.__file__)}", flush=True)

spec = gym.spec(args.task)
mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
EnvCfg = getattr(importlib.import_module(mod_name), cls_name)
env_cfg = EnvCfg()
env_cfg.scene.num_envs = args.episodes

# ---------------------------------------------------------------------------------
# Rebuild the env the policy was TRAINED on, not the shipped one.
# meta.json sits in the run dir: <run>/final_model.zip or <run>/ckpt/ -> <run>/meta.json
ENV_KEYS = ("moment_scale", "thrust_to_weight", "max_tilt_deg", "min_height", "num_obstacles")
applied = {}
# meta.json lives at the RUN ROOT, but the checkpoint's depth below it differs by framework:
#     sb3       <run>/final_model.zip  |  <run>/ckpt/            -> 0-1 levels
#     rl_games  <run>/<name>_<ts>/nn/*.pth                       -> 2 levels
# so WALK UP to the meta.json marker instead of hard-coding a depth. (Counting directories is
# the failure the project notes calls out: a fixed number of .parent hops lands on a directory that
# EXISTS but is the wrong one, and nothing errors.)
_start = (os.path.abspath(args.ckpt_dir.rstrip("/")) if args.ckpt_dir
          else os.path.dirname(os.path.abspath(args.ckpt)) if args.ckpt
          else None)
# --baseline with no --ckpt: there is no run, so no meta.json -- the shipped env plus CLI overrides.
# Never fall back to the working directory: a meta.json that happens to sit there is the wrong run.
meta_path = ""                          # os.path.exists("") is False
if _start is not None:
    run_dir = _start
    for _ in range(4):
        if os.path.exists(os.path.join(run_dir, "meta.json")):
            break
        parent = os.path.dirname(run_dir)
        if parent == run_dir:
            break
        run_dir = parent
    if not os.path.exists(os.path.join(run_dir, "meta.json")):
        run_dir = _start                # no marker found: fall back, then behave as before
    meta_path = os.path.join(run_dir, "meta.json")
META = {}
if not args.no_meta and os.path.exists(meta_path):
    META = _meta = json.load(open(meta_path))
    for k, v in (META.get("env_overrides") or {}).items():
        if v is not None:
            applied[k] = v
    if META.get("num_obstacles") is not None:
        applied["num_obstacles"] = META["num_obstacles"]

for k in ENV_KEYS:                      # explicit CLI wins over meta.json
    v = getattr(args, k, None)
    if v is not None:
        applied[k] = v

for k, v in applied.items():
    setattr(env_cfg, k, v)
rec["env_overrides"] = applied
rec["env_overrides_source"] = ("none" if not applied
                               else "meta.json+cli" if os.path.exists(meta_path) else "cli")
print(f"[eval] env overrides applied: {applied or '{}'}  (meta: {meta_path})")

try: env_cfg.sim.device = args.device
except Exception: pass
try: env_cfg.seed = args.seed
except Exception: pass

# ---- the course reward arm (S4/S6/S7) ---------------------------------
# A course run is scored on the objective it trained on: the course reward (so mean_reward and checkpoint
# screening rank it) AND the course episode ends (completion ends S6/S7; failures terminate). Both come from
# il_course_arm.py, the module the trainer uses, installed on the env CLASS before gym.make and before
# install_spawn_jitter captures _reset_idx. Harmonized runs are untouched: they keep the native-reward path.
if args.no_meta and os.path.exists(meta_path) and json.load(open(meta_path)).get("reward_mode") == "task":
    rec["error"] = "--no_meta would score a task checkpoint on the native reward: a task run is scored in task mode only"
    json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit
REWARD_MODE = META.get("reward_mode")
COURSE_PARAMS = None
if REWARD_MODE == "course":
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import il_course_arm
    from isaaclab.utils.math import euler_xyz_from_quat
    if "course_params" not in META:
        rec["error"] = "course eval needs the run's meta.json course_params"
        json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit
    try:            # every magnitude recorded, except F on a meta from before the F flag (spec §8)
        _run_params, _f_note = il_course_arm.course_params_of_run(META["course_params"])
    except ValueError as e:
        rec["error"] = str(e)
        json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit
    if _f_note:
        rec["course_F_note"] = _f_note
    _emod, _ecls = spec.entry_point.split(":")
    _EnvClass = getattr(importlib.import_module(_emod), _ecls)
    _course_rewards, COURSE_PARAMS = il_course_arm.install_course(
        _EnvClass, any(k in args.task for k in ("-S5-", "-S6-", "-S7-")), _run_params, euler_xyz_from_quat)
    _orig_rewards = _EnvClass._get_rewards

    def _course_get_rewards(self, _o=_orig_rewards, _c=_course_rewards):
        _o(self)                         # the native reward for its side effects only (counters, _col_count)
        return _c(self)
    _EnvClass._get_rewards = _course_get_rewards
    rec["reward_mode"] = "course"
    rec["course_params"] = COURSE_PARAMS
    print(f"[course] installed from {il_course_arm.__file__} params={COURSE_PARAMS}", flush=True)

if REWARD_MODE == "task":
    # The task arm (S5/S7/S8): scored on the objective it trained on, with the run's OWN
    # constants, through il_task_arm (which imports il_course_arm unedited). A non-task run keeps the paths above and below unchanged.
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import il_task_arm
    from isaaclab.utils.math import euler_xyz_from_quat
    if "course_params" not in META:
        rec["error"] = "task eval needs the run's meta.json course_params"
        json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit
    try:
        _run_params = il_task_arm.task_params_of_run(META["course_params"])
    except ValueError as e:
        rec["error"] = str(e)
        json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit
    if not any(k in args.task for k in il_task_arm.TASK_TASKS):
        rec["error"] = f"task eval is defined for S5/S7/S8 only, not {args.task}"
        json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit
    _emod, _ecls = spec.entry_point.split(":")
    _EnvClass = getattr(importlib.import_module(_emod), _ecls)
    _task_rewards, COURSE_PARAMS = il_task_arm.install_task(
        _EnvClass, il_task_arm._scenario(args.task), _run_params, euler_xyz_from_quat)
    _orig_rewards = _EnvClass._get_rewards

    def _task_get_rewards(self, _o=_orig_rewards, _c=_task_rewards):
        if "-S7-" in args.task:          # S7 cross-check: the port's contact (computed in _get_dones) vs the native reward's own col_pen
            _before = self._episode_sums["obstacle"].clone()
        _o(self)                         # the native reward for its side effects only (counters, _col_count)
        _r = _c(self)
        if "-S7-" in args.task:
            # a native contact step adds col_pen (-50) to the obstacle sum, a near step at most -1/30: delta <= -25 is a contact step
            _nat = (self._episode_sums["obstacle"] - _before) <= -25.0
            if not hasattr(self, "_task_native_mismatch_t"):
                self._task_native_mismatch_t = torch.zeros((), dtype=torch.long, device=self.device)
                self._task_native_steps_t = torch.zeros((), dtype=torch.long, device=self.device)
            self._task_native_mismatch_t = self._task_native_mismatch_t + (_nat != self._task_last_contact).sum()
            self._task_native_steps_t = self._task_native_steps_t + _nat.sum()
        return _r
    _EnvClass._get_rewards = _task_get_rewards
    rec["reward_mode"] = "task"
    rec["course_params"] = COURSE_PARAMS
    print(f"[task] installed from {il_task_arm.__file__} params={COURSE_PARAMS}", flush=True)

_iface = META.get("interface", "moment")          # the interface the policy was TRAINED under (meta.json); the evaluator cannot drift from it
if _iface != "moment":
    rec["interface"] = _iface
    import sys as _sys_i
    _here_i = os.path.dirname(os.path.abspath(__file__))
    if _here_i not in _sys_i.path:
        _sys_i.path.insert(0, _here_i)
    import il_interface
    _emod_i, _ecls_i = spec.entry_point.split(":")
    il_interface.install(getattr(importlib.import_module(_emod_i), _ecls_i), _iface, lambda m: print(m, flush=True))
gym_env = gym.make(args.task, cfg=env_cfg, render_mode=None)
if _iface != "moment":
    il_interface.finish(gym_env.unwrapped, _iface)
raw = gym_env.unwrapped
env = Sb3VecEnvWrapper(gym_env)
# v6: restore the action space the env actually honours. Benign for PPO (which clips) and severe
# for TD3 (which SCALES tanh output to the bounds), so an evaluation that leaves it at +/-100 does
# not measure the same policy the v6 launcher trained.
import gymnasium.spaces as _spaces
env.action_space = _spaces.Box(low=-1.0, high=1.0, shape=env.action_space.shape, dtype=np.float32)
print(f"[v6] action_space={env.action_space}", flush=True)
ALGO = PPO if args.algo == "ppo" else TD3


def install_spawn_jitter(raw_env, jitter, seed):
    """Perturb the drone spawn by U(-j, +j) m per axis on every reset.

    We re-stamp the pose AFTER the env's own _reset_idx has run, jittering whatever pose it
    wrote. (An earlier version recomputed the pose from default_root_state on the assumption
    that "every uav_envs scenario writes its spawn the same way" -- it does not: S3 and S4
    override it, and recomputing silently threw their scenario spawn away. See below.)

    WHY: fm jitters its spawn natively in C++ (+/-0.1 m); gpb/cf/il spawn at a fixed pose.
    On the fixed-geometry scenarios a deterministic policy therefore produces N IDENTICAL
    episodes -- the campaign eval.json files record std_reward == 0.0 exactly. See
    ablation_train.SpawnJitter for the CPU-sim counterpart.
    """
    if jitter <= 0.0:
        return
    orig_reset_idx = raw_env._reset_idx
    gen = torch.Generator(device=raw_env.device)
    gen.manual_seed(int(seed))

    def _patched(env_ids):
        orig_reset_idx(env_ids)                       # writes the nominal pose + obstacles
        ids = torch.arange(raw_env.num_envs, device=raw_env.device) if (
            env_ids is None or len(env_ids) == raw_env.num_envs) else env_ids
        # Jitter the pose the env ACTUALLY wrote -- do not recompute it.
        #
        # The old code rebuilt the pose from default_root_state + env_origins, on the claim that
        # "every uav_envs scenario writes its spawn the same way". That is FALSE for the two
        # scenarios that override it in _reset_idx:
        #     s3_figure8    : default_root[:, :3] = start_pos   (the figure-8 start, z = 1.0)
        #     s4_gate_racing: default_root[:, :3] = start
        # For those, recomputing from default_root_state DISCARDED the scenario spawn and dropped
        # the drone back at the bare Crazyflie articulation default (z ~ 0.5) -- i.e. S3 was
        # evaluated half a metre below the figure-8 plane it was trained on.
        #
        # Reading the pose back is safe: Articulation.write_root_link_pose_to_sim() writes
        # _data.root_link_pose_w immediately ("we need to do this here since tensors are not set
        # into simulation until step"), so it is this reset's pose, not last step's.
        pose = torch.as_tensor(raw_env._robot.data.root_link_pose_w)[ids].clone()   # (n, 7) pos + quat, world
        d = (torch.rand((len(ids), 3), generator=gen, device=raw_env.device) * 2.0 - 1.0) * jitter
        pose[:, :3] += d
        pose[:, 2] = torch.clamp(pose[:, 2], min=0.1)   # fm's floor clamp
        raw_env._robot.write_root_pose_to_sim(pose, ids)

    raw_env._reset_idx = _patched


install_spawn_jitter(raw, args.spawn_jitter, args.seed)

N = args.episodes
dev = raw.device

def active_goal_w():
    """World-frame position of the goal currently active.

    Split out of active_distance() so the rollout can capture it BEFORE stepping.
    S6 advances its gate index at |dy| < 0.55 and S7 its checkpoint index at a 0.6 m
    capture radius -- both WIDER than the 0.5 m reach threshold -- so a distance
    measured after the step is to a gate the drone has not flown at yet, and the
    per-episode minimum can never fall below that acceptance radius.
    """
    # same goal chain as install_v5 in train_v5_isaac_sb3.py
    if hasattr(raw, "_target_w"):
        tgt = raw._target_w
    elif hasattr(raw, "_gate_positions"):
        idx = raw._current_target_gate.clamp(0, raw._num_gates - 1)
        tgt = raw._gate_positions[idx] + raw._terrain.env_origins   # LOCAL gate -> WORLD (S4)
    elif hasattr(raw, "_gate_pos"):
        # S6 obstacle-gate-racing: LOCAL shared (G,3) gate tensor, index on _cur_gate
        idx = raw._cur_gate.clamp(0, raw._num_gates - 1)
        tgt = raw._gate_pos[idx] + raw._terrain.env_origins
    elif hasattr(raw, "_cp_positions"):
        # S7 maze: LOCAL shared (C,3) checkpoint tensor, active index on _cur_cp
        idx = raw._cur_cp.clamp(0, raw._num_checkpoints - 1)
        tgt = raw._cp_positions[idx] + raw._terrain.env_origins
    elif hasattr(raw, "_figure8_target"):
        t = raw.episode_length_buf.float() * raw.step_dt
        tgt_local, _ = raw._figure8_target(t)
        tgt = tgt_local + raw._terrain.env_origins
    elif hasattr(raw, "_target_pos"):
        tgt = raw._target_pos + raw._terrain.env_origins
    else:
        raise RuntimeError("eval: no goal representation on env")
    return tgt


def active_distance():
    pos = torch.as_tensor(raw._robot.data.root_pos_w)
    return torch.linalg.norm(active_goal_w() - pos, dim=1)


def course_progress():
    """(index of the goal currently chased, total goals) or None.

    Reach only asks whether the drone ever came within 0.5 m of SOME goal; it says
    nothing about how much of a multi-gate course was flown. The index below is the
    env's own progress counter -- the same state it terminates on -- so completion
    is read off the environment rather than inferred from distance.
    """
    if hasattr(raw, "_current_target_gate"):
        return raw._current_target_gate, int(raw._num_gates)          # S4
    if hasattr(raw, "_cur_gate"):
        return raw._cur_gate, int(raw._num_gates)                     # S6
    if hasattr(raw, "_cur_cp"):
        return raw._cur_cp, int(raw._num_checkpoints)                 # S7
    return None

def rollout(model):
    """One deterministic pass: N parallel envs = N episodes. Returns the headline metrics.

    Called once per candidate checkpoint when screening, and then ONCE MORE on a fresh
    episode set for the checkpoint that wins -- so the reported numbers are never the same
    draws the selection maximised over.
    """
    dsum = torch.zeros(N, device=dev)
    dcnt = torch.zeros(N, device=dev)
    dmin = torch.full((N,), float("inf"), device=dev)
    dmin_pre = torch.full((N,), float("inf"), device=dev)   # vs the goal active at step START
    prog0 = course_progress()
    gmax = torch.zeros(N, device=dev) if prog0 is not None else None   # furthest goal index reached
    rsum = torch.zeros(N, device=dev)
    # Collision counter, where the env keeps one. S5/S6 maintain `_col_count` as a persistent
    # per-env tensor (reset in _reset_idx, incremented on the rising edge of contact, and used by
    # _get_dones to terminate at max_collisions). S7/S8 compute clearance but keep no counter, and
    # S4 has no obstacles -- for those this stays None and is reported as such, never as zero.
    colmax = (torch.zeros(N, device=dev)
              if isinstance(getattr(raw, "_col_count", None), torch.Tensor) else None)
    # Task arm: the port's contact source (the one training ended episodes on) and its completion, read after each step BEFORE the
    # auto-reset's effect on the live latch (il_task_arm keeps this step's copy). None for every other reward mode.
    t_contact = torch.zeros(N, dtype=torch.bool, device=dev) if REWARD_MODE == "task" else None
    t_done = torch.zeros(N, dtype=torch.bool, device=dev) if REWARD_MODE == "task" else None
    active = torch.ones(N, dtype=torch.bool, device=dev)
    run = torch.zeros(N, device=dev)             # current consecutive steps with d<thresh
    hold_best = torch.zeros(N, device=dev)       # longest such run per env

    obs = env.reset()
    # IsaacLab randomizes episode phases on full reset (training-stability trick); zero them
    # so every parallel env runs one FULL first episode. Time-length-sensitive metrics
    # (catch hold) would otherwise be computed on randomly truncated episodes.
    raw.episode_length_buf.zero_()
    if args.s2s_dump and not DUMP:
        _dump_step(obs, None)
    if hasattr(raw, "_cp_positions") and hasattr(raw, "_obs_z_range"):
        # S7: evaluate on the SAME canonical fixed maze the cells were trained on
        # (mid-eval resets may re-randomize other envs; only each env's first episode counts)
        rows, rr, zz = [], [], []
        ZB = {0: (0.0, 4.0), 1: (0.0, 1.2), 2: (2.5, 4.5)}
        XYRT = [(0.5, 1.5, 0.3, 0), (-0.8, 2.0, 0.3, 0), (1.8, 3.5, 0.3, 0), (-1.8, 3.0, 0.3, 0),
                (0.3, 5.0, 0.3, 0), (-0.5, 5.5, 0.3, 0), (2.0, 7.0, 0.3, 0), (-2.0, 7.5, 0.3, 0),
                (0.8, 9.0, 0.3, 0), (-0.8, 9.5, 0.3, 0), (1.5, 11.0, 0.3, 0), (-1.5, 11.5, 0.3, 0),
                (1.2, 2.0, 0.4, 1), (-1.2, 3.5, 0.4, 1), (2.2, 4.5, 0.4, 1), (-2.2, 5.0, 0.4, 1),
                (0.8, 6.5, 0.4, 1), (-0.8, 7.0, 0.4, 1), (1.8, 8.0, 0.4, 1), (-1.8, 8.5, 0.4, 1),
                (0.5, 3.0, 0.2, 2), (-0.5, 4.0, 0.2, 2), (1.5, 5.5, 0.2, 2), (-1.5, 6.0, 0.2, 2),
                (0.3, 7.5, 0.2, 2), (-0.3, 8.0, 0.2, 2), (1.0, 9.5, 0.2, 2), (-1.0, 10.0, 0.2, 2)]
        for x, y, r, t in XYRT:
            lo, hi = ZB[t]
            rows.append([x, y, (lo + hi) / 2.0]); rr.append(r); zz.append([lo, hi])
        raw._obs_pos[:] = torch.tensor(rows, device=raw.device)
        raw._obs_radii[:] = torch.tensor(rr, device=raw.device)
        raw._obs_z_range[:] = torch.tensor(zz, device=raw.device)

    max_len = int(raw.max_episode_length)
    for _ in range(max_len + 2):
        action, _ = model.predict(obs, deterministic=True)
        tgt_pre = active_goal_w().clone()          # goal active BEFORE this step
        obs, _r, done, _infos = env.step(action)
        if args.s2s_dump and len(DUMP) <= max_len:
            _dump_step(obs, action)
        r_t = torch.as_tensor(np.asarray(_r), device=dev, dtype=torch.float32)
        rsum = torch.where(active, rsum + r_t, rsum)
        # DirectRLEnv.step resets the done envs BEFORE it returns, so in task mode (episodes now END on reach / catch / completion)
        # the live state is the NEXT episode's: read this step's distance, counter, contact and completion from the port's own copies.
        d = raw._task_last_dist if REWARD_MODE == "task" else active_distance()
        dsum = torch.where(active, dsum + d, dsum)
        dcnt = torch.where(active, dcnt + 1.0, dcnt)
        dmin = torch.where(active, torch.minimum(dmin, d), dmin)
        d_pre = torch.linalg.norm(tgt_pre - torch.as_tensor(raw._robot.data.root_pos_w), dim=1)
        dmin_pre = torch.where(active, torch.minimum(dmin_pre, d_pre), dmin_pre)
        if gmax is not None:
            gi = (raw._task_last_k if REWARD_MODE == "task" else course_progress()[0]).float()
            gmax = torch.where(active, torch.maximum(gmax, gi), gmax)
        if colmax is not None:
            # max, not last: _col_count is zeroed by _reset_idx, so reading it after an env has
            # finished would report the successor episode's count (zero) for the one that ended.
            colmax = torch.where(active, torch.maximum(colmax, raw._col_count.float()), colmax)
        if t_contact is not None:
            t_contact = t_contact | (active & raw._task_last_contact)
            t_done = t_done | (active & raw._task_last_completed & (True if "-S8-" in args.task else ~raw._task_last_contact))
        below = active & (d < args.reach_thresh)
        run = torch.where(below, run + 1.0, torch.zeros_like(run))
        hold_best = torch.maximum(hold_best, run)
        done_t = torch.as_tensor(np.asarray(done), device=dev, dtype=torch.bool)
        active = active & (~done_t)
        if not bool(active.any()):
            break

    ep_mean = (dsum / dcnt.clamp(min=1.0)).cpu().numpy()
    ep_min = dmin.cpu().numpy()
    ep_min_pre = dmin_pre.cpu().numpy()
    if gmax is not None:
        gm = gmax.cpu().numpy(); ngoals = prog0[1]
        completed = gm >= ngoals
        if REWARD_MODE == "course" and colmax is not None:
            # S6 is all_gates_no_collision on the CPU stacks; this evaluator's completion had no collision
            # test. Course mode ANDs it in (spec §4.3, 5ac9931). The reported v6 IL S6 rows keep the old
            # predicate (0 % everywhere, so no numeric effect), disclosed in the spec.
            completed = completed & (colmax.cpu().numpy() == 0)
        if REWARD_MODE == "task":
            completed = t_done.cpu().numpy()                      # S7: every checkpoint AND no contact (the port's own record)
        course = dict(progress_n_targets=ngoals,                 # ablation_eval.py's name
                      progress_mean=float(np.mean(gm)),          # ablation_eval.py's name
                      n_goals=ngoals, mean_goals_reached=float(np.mean(gm)),
                      median_goals_reached=float(np.median(gm)),
                      max_goals_reached=float(np.max(gm)),
                      course_completion_rate=round(100.0 * float(completed.sum()) / N, 2),
                      completion_rate=round(100.0 * float(completed.sum()) / N, 2),
                      any_goal_rate=round(100.0 * float((gm >= 1).sum()) / N, 2))
    else:
        course = {}
    if REWARD_MODE == "task":
        _c = round(100.0 * float(t_done.sum()) / N, 2)
        if gmax is None:                                          # S5 / S8: completion is the port's own, contact-free by construction
            course = dict(completion_rate=_c, course_completion_rate=None)
        course["completion_rate_nocontact"] = course.get("completion_rate", _c)
        course["contact_any_rate"] = round(100.0 * float(t_contact.sum()) / N, 2)
        # ONE headline key for task runs on every stack: completion with no contact under the training latch, the port's own record
        course["task_completion_rate"] = _c
    ep_rew = rsum.cpu().numpy()
    finite = np.isfinite(ep_min)
    track_reach = int((ep_mean < args.reach_thresh).sum())
    # Survival-gated Track, matching ablation_eval.py's TRACK_HORIZON_FRAC = 0.95. A tracker that
    # holds a tight error for 30 steps and then falls out of the sky is not tracking the figure-8.
    _TRACK_HORIZON_FRAC = 0.95
    _ep_steps = dcnt.cpu().numpy()
    _survived = _ep_steps >= _TRACK_HORIZON_FRAC * float(max_len)
    track_reach_gated = int(((ep_mean < args.reach_thresh) & _survived).sum())
    reach = int((ep_min[finite] < args.reach_thresh).sum())
    finite_pre = np.isfinite(ep_min_pre)
    reach_pre = int((ep_min_pre[finite_pre] < args.reach_thresh).sum())
    hold_s = (hold_best * float(raw.step_dt)).cpu().numpy()
    CATCH_HOLD_S = 1.0   # harmonized S8 catch: hold d<thresh >= 1.0 s (matches ablation_eval.py)
    if REWARD_MODE == "task":
        # The Reach / Catch headlines must see the reach and the hold that END the episode (they read the pre-reset distance now). A
        # completion that the distance record cannot see means the evaluator is reading the wrong state: stop, never print a zero.
        _tc = 100.0 * float(t_done.sum()) / N
        _catch = 100.0 * float((hold_s >= CATCH_HOLD_S).sum()) / N
        _reach = 100.0 * float(reach) / N
        if "-S8-" in args.task and abs(_catch - _tc) > 1e-9:
            raise RuntimeError(f"task S8: catch_success_rate {_catch} != task_completion_rate {_tc}: the Catch predicate has no contact clause "
                               f"and the completion wins a tie, so they are equal; a difference means the hold is read from the wrong state")
        if "-S5-" in args.task and _reach < _tc - 1e-9:
            raise RuntimeError(f"task S5: reach_success_rate {_reach} < task_completion_rate {_tc}: the distance is read from the wrong state")
    return dict(
        track_success_rate=round(100.0 * track_reach / N, 2),
        track_success_rate_gated=round(100.0 * track_reach_gated / N, 2),
        track_horizon_frac=_TRACK_HORIZON_FRAC,
        mean_track_err=float(np.mean(ep_mean)),
        reach_success_rate=round(100.0 * reach / N, 2),
        mean_min_dist=float(np.mean(ep_min[finite])) if finite.any() else None,
        reach_success_rate_pre=round(100.0 * reach_pre / N, 2),
        mean_min_dist_pre=float(np.mean(ep_min_pre[finite_pre])) if finite_pre.any() else None,
        **course,
        median_track_err=float(np.median(ep_mean)),
        catch_success_rate=round(100.0 * float((hold_s >= CATCH_HOLD_S).sum()) / N, 2),
        catch_hold_s=CATCH_HOLD_S, step_dt=float(raw.step_dt),
        mean_hold_s=float(np.mean(hold_s)),
        mean_ep_steps=float(np.mean(dcnt.cpu().numpy())),
        collisions_per_ep=(colmax.cpu().numpy().tolist() if colmax is not None else None),
        max_ep_steps=int(max_len),
        # --- the SAME quantities under ablation_eval.py's names -----------------------------
        # This evaluator measured episode length, course progress and completion all along, but
        # under its own vocabulary (mean_ep_steps / mean_goals_reached / course_completion_rate).
        # Any cross-simulator analysis keyed on the CPU stacks' names therefore read the IsaacLab
        # column as absent rather than as different -- a whole column silently dropping out of a
        # four-way comparison, with no error anywhere. The native names are kept so existing
        # payloads and readers stay valid; these are aliases, never a second measurement.
        mean_ep_len=float(np.mean(dcnt.cpu().numpy())),
        track_horizon_steps=int(max_len),
        # Gated at 0.95 of the horizon, matching ablation_eval.gated_count -- NOT strict equality.
        # IsaacLab truncates one step before the nominal cap (every S1/S2 episode ends at 599 of
        # 600, S5 at 899 of 900), so `>= max_len` is identically 0.0 for every run no matter how
        # the policy behaves, and a reader comparing columns would read IsaacLab as "never survives
        # the horizon" while it survives every episode. The CPU evaluator already carries the same
        # constant for the same reason -- its comment reads "healthy trackers run 599/600".
        frac_full_horizon=round(100.0 * float(_survived.sum()) / N, 2),
        min_ep_len=int(_ep_steps.min()),
        median_ep_len=float(np.median(_ep_steps)),
        mean_reward=float(np.mean(ep_rew)),
        std_reward=float(np.std(ep_rew)),   # 0.0 here means the episodes are DEGENERATE
        n=N,
    )


DEV = getattr(args, "device", "cuda:0")


class RlGamesPolicy:
    """rl-games checkpoint behind SB3's .predict() -- the ONLY library-specific code here.

    rollout() above is the metric definition. Forking it for rl-games would let the two arms'
    metrics drift apart, and then any measured gap could be the evaluator rather than the
    library -- the exact failure v5_core.py exists to prevent on the reward side. So the
    library difference is confined to this shim and nothing downstream can tell them apart.

    *** clip_actions MUST BE FALSE. This is not a style choice -- it is a correctness trap that
    already cost me a false finding. ***
    The env advertises `action_space = Box(-100, 100, (4,))`, but `_pre_physics_step` clamps to
    [-1,1] itself, and training fed it through RlGamesVecEnvWrapper(clip_actions=1.0), which
    CLIPS to [-1,1] and passes the value straight through. rl-games' player, however, ends
    get_action() with

        rescale_actions(actions_low, actions_high, clamp(mu, -1, 1))     # when clip_actions=True

    which maps the clipped action onto the declared +/-100 box -- MULTIPLYING EVERY ACTION BY 100.
    The env then clamps that back to +/-1, so every action collapses to its SIGN: a smooth policy
    is turned into BANG-BANG control. The drone still lurches goalward (min_dist 6.5 -> 2.8 m) but
    can never settle inside 0.5 m, so the cell scores a clean, plausible, entirely fake 0% reach.
    That is what "rl-games cannot solve S1" looked like before this probe. Clamp; never rescale.

    Faithfulness to how the policy was TRAINED:
      * deterministic action = mu, clamped to [-1,1] -- exactly RlGamesVecEnvWrapper's clip.
      * obs are already clamped to [-10,10] inside the env's _get_observations, so training's
        clip_obs=10.0 was a no-op and the SB3 and rl-games arms see the identical observation.
      * normalize_input was FALSE in training, so there is no obs scaler to restore. It is read
        back from meta.json rather than assumed -- if a future run enables it, restore() below
        loads the saved running_mean_std instead of silently evaluating on raw obs.

    The network is rebuilt from meta.json (net_arch/activation/normalize_*) plus the same
    space block the trainer used. Any mismatch cannot pass silently: restore() does a STRICT
    load_state_dict and raises.
    """

    def __init__(self, ckpt, meta, obs_space, act_space, device):
        from rl_games.algos_torch.players import PpoPlayerContinuous
        params = {
            "seed": int(meta.get("seed", 1)),
            "algo": {"name": "a2c_continuous"},
            "model": {"name": "continuous_a2c_logstd"},
            "network": {
                "name": "actor_critic",
                "separate": False,
                "space": {"continuous": {
                    "mu_activation": "None", "sigma_activation": "None",
                    "mu_init": {"name": "default"},
                    "sigma_init": {"name": "const_initializer", "val": 0.0},
                    "fixed_sigma": True,
                }},
                "mlp": {"units": list(meta.get("net_arch", [256, 256, 128])),
                        "activation": meta.get("activation", "tanh"),
                        "initializer": {"name": "default"}},
            },
            "config": {
                "name": "eval",
                "env_name": "rlgpu",
                "device": str(device),
                "device_name": str(device),
                "normalize_input": bool(meta.get("normalize_input", False)),
                "normalize_value": bool(meta.get("normalize_value", False)),
                "clip_actions": False,   # see the header -- True rescales to the +/-100 box (x100)
                "reward_shaper": {"scale_value": 1.0},
                # Supplying env_info short-circuits BasePlayer's own env creation -- we already
                # built the env above and drive it ourselves, exactly as the SB3 path does.
                "env_info": {"observation_space": obs_space, "action_space": act_space,
                             "agents": 1, "value_size": 1},
            },
        }
        self.player = PpoPlayerContinuous(params)
        self.player.env = None              # BasePlayer.restore() dereferences self.env
        self.player.restore(ckpt)           # strict: architecture drift raises right here
        self.player.has_batch_dimension = True   # else get_action() unsqueezes our batch of N
        self.player.model.eval()
        self.device = device

    def predict(self, obs, deterministic=True):
        obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            a = self.player.get_action(obs_t, is_deterministic=bool(deterministic))
            # clip_actions=False above, so get_action() hands back raw mu. Clip it exactly as
            # RlGamesVecEnvWrapper(clip_actions=1.0) did during training -- and do NOT rescale.
            a = torch.clamp(a, -1.0, 1.0)
        return a.detach().cpu().numpy(), None


class BaselinePolicy:
    """Trivial-policy control with no checkpoint, mirroring ablation_eval.py --baseline.

    zero/hover: action 0 every step, which is exact hover under the v6 contract. random: uniform on
    the action box, seeded from --seed. Only the policy is replaced; env construction, spawn jitter,
    the episode loop and every metric are rollout()'s, so the number is comparable with the trained
    rows. The 2026-09-19 null baseline (gates.md) did the same by hand in a /tmp copy.
    """

    def __init__(self, action_space, kind, seed):
        self.kind = kind
        self.low = np.asarray(action_space.low, dtype=np.float32)
        self.high = np.asarray(action_space.high, dtype=np.float32)
        if self.low.ndim > 1:           # a batched box: one row per env, every row the same
            self.low, self.high = self.low[0], self.high[0]
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, deterministic=True):
        n = np.asarray(obs).shape[0]
        if self.kind == "random":
            a = self.rng.uniform(self.low, self.high, size=(n,) + self.low.shape)
            return a.astype(np.float32), None
        return np.zeros((n,) + self.low.shape, dtype=np.float32), None


def load_policy(path):
    """Return something with .predict(obs, deterministic=True) -> (action, _)."""
    if args.baseline != "none":
        return BaselinePolicy(env.action_space, args.baseline, args.seed)
    if args.framework == "rl_games":
        return RlGamesPolicy(path, META, env.observation_space, env.action_space, DEV)
    return ALGO.load(path, device=DEV)


def _ckpt_step(p):
    """Training step encoded in <algo>_<steps>_steps.zip; -1 if absent (sorts first)."""
    m = re.search(r"_(\d+)_steps\.zip$", os.path.basename(p))
    return int(m.group(1)) if m else -1


def _headline_key():
    """The metric this scenario actually reports, matched to the task id."""
    t = args.task
    if REWARD_MODE == "task":
        return "task_completion_rate"                    # one key for S5 / S7 / S8 task runs
    if "DynamicPursuit" in t or "S8" in t:
        return "catch_success_rate"
    if "Figure8" in t or "S3" in t:
        return "track_success_rate"
    return "reach_success_rate"


def candidates():
    """Every checkpoint worth screening, for either framework."""
    if args.framework == "rl_games":
        # rl-games writes <run>/<name>_<ts>/nn/*.pth (periodic + last). No final_model.zip.
        return sorted(glob.glob(os.path.join(args.ckpt_dir, "**", "nn", "*.pth"), recursive=True))
    cands = sorted(glob.glob(os.path.join(args.ckpt_dir, "*.zip")),
                   key=lambda p: _ckpt_step(p))
    if args.screen_stride > 1 and len(cands) > 2:
        # Keep every Nth, and always the newest -- a policy that peaks in the last stride
        # would otherwise be invisible to the screen.
        keep = cands[::args.screen_stride]
        if cands[-1] not in keep:
            keep.append(cands[-1])
        cands = keep
    final = os.path.join(os.path.dirname(os.path.abspath(args.ckpt_dir.rstrip("/"))), "final_model.zip")
    if os.path.exists(final):
        cands.append(final)
    return cands


if args.ckpt or args.baseline != "none":
    chosen = args.ckpt
    metrics = rollout(load_policy(chosen))
else:
    cands = candidates()
    if not cands:
        rec["error"] = "no checkpoints in ckpt_dir"
        json.dump(rec, open(args.out, "w"), indent=2); print(rec); raise SystemExit
    hkey = _headline_key()
    screened = []
    for c in cands:
        s = rollout(load_policy(c))
        screened.append((s["mean_reward"], s.get(hkey) or 0.0, c))
        print(f"[screen] {os.path.basename(c):<28} mean_reward={s['mean_reward']:9.2f} "
              f"{hkey.replace('_success_rate','')}={s.get(hkey) or 0.0:5.1f}% "
              f"ep_steps={s.get('mean_ep_steps', -1):6.1f}", flush=True)
    # Rank on the requested criterion; ties on the headline break on return, which is the
    # right order (a policy that scores the same but earns more is the steadier one).
    if args.select_by == "headline":
        best = max(screened, key=lambda t: (t[1], t[0]))
    else:
        best = max(screened, key=lambda t: t[0])
    best_reward, best_headline, chosen = best
    print(f"[select] best = {os.path.basename(chosen)} by {args.select_by} "
          f"(mean_reward={best_reward:.2f}, {hkey}={best_headline:.1f}); "
          f"re-rolling fresh episodes for the reported metrics", flush=True)
    metrics = rollout(load_policy(chosen))
    # `mean_reward` stays rounded (every existing reader shows it); `mean_reward_full` is the value
    # the screen actually ranked. Rounded to 2 dp alone, two screen picks could not be reproduced from
    # their payloads -- il_S7_td3_s1 and il_S1_ppo_s2 (stage 11 end audit B-F6).
    rec["screened"] = [{"ckpt": os.path.basename(c), "mean_reward": round(r, 2),
                        "mean_reward_full": float(r), hkey: h}
                       for r, h, c in screened]
    rec["screen_best_mean_reward"] = round(best_reward, 2)
    rec["screen_best_mean_reward_full"] = float(best_reward)
    rec["screen_best_headline"] = best_headline
    rec["select_by"] = args.select_by
    rec["screen_n_candidates"] = len(screened)

rec["ckpt"] = chosen
if args.baseline != "none":
    # A baseline payload must never read as a scored checkpoint to anything that keys on `ckpt`.
    rec["ckpt"] = None
    rec["baseline_env_from"] = chosen   # the run whose env was rebuilt; its weights were NOT loaded
rec.update(metrics)
if COURSE_PARAMS is not None and REWARD_MODE == "task":
    rec.update(il_task_arm.task_diagnostics(raw))
    if hasattr(raw, "_task_native_mismatch_t"):      # S7: must be 0 (the training latch IS the contact the native reward charged)
        rec["task_s7_contact_native_mismatch"] = int(raw._task_native_mismatch_t.item())
        rec["task_s7_native_contact_steps"] = int(raw._task_native_steps_t.item())
    _bad = {k: rec.get(k) for k in ("task_k_mismatch", "task_s7_pred_mismatch", "task_s8_hold_mismatch", "task_s7_contact_native_mismatch")
            if k in rec and (isinstance(rec[k], bool) or not isinstance(rec[k], int) or rec[k] != 0)}
    if _bad:     # the cross-checks are recorded AND enforced: a non-zero (or unavailable) one means the port and the env disagree
        raise RuntimeError(f"task eval: cross-check counters that must be 0 are not: {_bad}")
    import hashlib as _hl
    rec["il_task_arm_sha256"] = _hl.sha256(open(il_task_arm.__file__, "rb").read()).hexdigest()
    rec["il_course_arm_sha256"] = _hl.sha256(open(il_task_arm.IC.__file__, "rb").read()).hexdigest()
elif COURSE_PARAMS is not None:
    rec.update(il_course_arm.course_diagnostics(raw))

# Provenance. These payloads carried `task` but not sim/scenario/eval_seed/uav_root, so one could
# not be identified from its own contents -- the same class of gap as the null crazyflow_version.
rec["sim"] = "il"
_m = re.match(r"Isaac-Uav-(S\d)-", args.task)
rec["scenario"] = _m.group(1) if _m else None
rec["eval_seed"] = args.seed
rec["uav_root"] = _V6
_dump_write()
rec["episodes"] = args.episodes
# NOT measured here, and said so rather than omitted: this rollout tracks no termination reason,
# so there is nothing to report. An absent key reads as "no collisions" to a careless reader; an
# explicit null does not.
# Collisions, where the env keeps a counter. This previously wrote an unconditional None with the
# note "not tracked by the IsaacLab rollout" -- accurate about the rollout, misleading about
# IsaacLab: S5 and S6 DO track contact (`_col_count`, incremented on the rising edge of
# `min_clr < collision_distance`, terminating the episode at `max_collisions`). The evaluator simply
# never read it, and the note read as a property of the simulator rather than a gap in this file.
# That matters exactly where it is most needed: il S5 and S6 both score 0.0, and without this there
# is no way to say whether IsaacLab crashes there or parks -- the same distinction that separates
# CrazyFlow S5 (real contact) from Flightmare S5 (parks) on the CPU stacks.
# Pop from `rec`, not `metrics`: rec.update(metrics) has already run above, so popping the
# source would leave the raw 100-element per-episode array in the payload.
_cpe = rec.pop("collisions_per_ep", None)
if _cpe:
    _arr = np.asarray(_cpe, dtype=float)
    rec["collision_rate"] = round(100.0 * float((_arr > 0).sum()) / len(_arr), 2)
    rec["collision_rate_explicit"] = rec["collision_rate"]
    rec["mean_collisions_per_ep"] = round(float(_arr.mean()), 3)
    rec["collision_rate_note"] = "contacts from env._col_count (rising-edge, max over episode)"
else:
    # S4 has no obstacles; S7/S8 compute clearance but keep no counter. Absent, NOT zero -- an
    # absent key reads as "no collisions" to a careless reader; an explicit null does not.
    rec["collision_rate"] = None
    rec["collision_rate_explicit"] = None
    rec["collision_rate_note"] = "this scenario's env keeps no contact counter -- absent, not zero"

# The reward mode the checkpoint was TRAINED under. The CPU evaluator takes --reward_mode and
# records it; this one has no such concept, so its payloads carried no reward mode at all -- the key
# was absent, not null. Reward mode is per-CELL in this protocol (absclip on S8, and on S3 except
# gym-pybullet; dnorm elsewhere), so a payload that does not name it cannot be checked against the
# protocol from its own contents. It is read from the run's own meta.json, never re-derived from the
# scenario: re-deriving would restate the rule the field exists to verify, and would agree with itself
# even for a run launched with the wrong flag.
#
# The meta.json is the one at the RUN ROOT found by walking up (meta_path, above). This used to look
# beside the chosen checkpoint, which misses whenever a screen picks a periodic checkpoint under
# <run>/ckpt/ -- 35 of the 40 v5-rule IsaacLab PPO payloads carried null (audit 2026-09-16 F3).
#
# The training SHAPE is copied too. The contract hash fingerprints the plant, not the collection, so
# the 128x64 and 256x16 IsaacLab PPO arms share one hash per scenario; without these fields a payload
# cannot say which arm it scored (audit 2026-09-16 F2).
rec["train_reward_mode"] = None
rec["train_reward_mode_source"] = "meta.json not found at the run root"
try:
    _meta_p = meta_path
    if os.path.exists(_meta_p):
        with open(_meta_p) as _fh:
            _meta = json.load(_fh)
        rec["train_reward_mode"] = _meta.get("reward_mode")
        rec["train_reward_mode_source"] = _meta_p
        for _k in ("algo", "seed", "num_envs", "n_steps", "batch_size", "timesteps"):
            rec["train_" + _k] = _meta.get(_k)
except Exception as _e:
    rec["train_reward_mode_source"] = "unreadable: %s" % type(_e).__name__

# v6 provenance: fingerprint the plant actually imported, so this payload can never be mistaken
# for a v5 one. Same stamp the CPU stacks write.
try:
    from contract_stamp import contract_stamp
    rec["contract"] = contract_stamp(_V6)
except Exception as _e:
    rec["contract"] = {"error": f"{type(_e).__name__}: {_e}"}
json.dump(rec, open(args.out, "w"), indent=2)
print(f"[IL/{args.task}] track_success={rec['track_success_rate']:.0f}% "
      f"mean_track_err={rec['mean_track_err']:.2f}m reach={rec['reach_success_rate']:.0f}%")
import sys as _sys
_sys.stdout.flush(); _sys.stderr.flush()
os._exit(0)
