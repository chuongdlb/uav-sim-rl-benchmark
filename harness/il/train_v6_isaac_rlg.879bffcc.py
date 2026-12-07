"""IsaacLab **SB3 PPO/TD3** trainer with harmonized v5 reward.

TD3 (added 2026-07-12, Wave B): completes the harmonized TD3 matrix's missing
IsaacLab column. Mirrors ablation_train.py's TD3 constructor exactly (lr 1e-3,
buffer 300K, learning_starts 10K, batch 256, tau 0.005, NormalActionNoise 0.1,
net [256,256,128]); the one IsaacLab-appropriate deviation is vectorized collection
(--num_envs, recommended 64) with gradient_steps=num_envs, preserving the CPU sims'
1-gradient-step-per-transition ratio (the same gs=n_env convention Flightmare TD3
uses, documented in tab:deviations). Checkpoint protocol stays final-at-budget +
periodic, consistent with the IL PPO column.

Harmonizes IsaacLab with the CPU sims (gpb/cf/fm), which all train via Stable-Baselines3
PPO in ablation_train.py. This replaces the skrl trainer (train_v5_isaac.py) so the RL
*implementation* is identical across all four simulators — removing skrl-vs-SB3 as a confound.

What is harmonized (identical to the CPU sims' SB3 PPO):
  algorithm      = SB3 PPO
  reward         = v5 (installed at env level, byte-identical formula to train_v5_isaac.py)
  policy net     = MlpPolicy, net_arch=[256,256,128], activation=Tanh
  optimizer      = lr 3e-4, gamma 0.99, gae_lambda 0.95, clip 0.2, ent_coef 0.01,
                   vf_coef 0.5, max_grad_norm 0.5, n_epochs 10, seed=<cell>

Simulator-appropriate (IsaacLab is a massively-parallel GPU sim; env count is an intrinsic
characteristic, not a confound):
  num_envs       = many (default 4096) via IsaacLab's GPU pipeline
  n_steps        = 16 per env  (rollout = num_envs*n_steps)
  batch_size     = largest power-of-two divisor of the rollout, capped at 4096
  total_timesteps= default 40M env-steps (~=CPU PPO update-count parity; documented for review)

Usage (headless, one GPU per cell):
  OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 \
    python train_v5_isaac_sb3.py --task Isaac-Uav-S3-Figure8-v0 --seed 1 \
    --num_envs 4096 --timesteps 40000000 --reward_mode absclip --out runs/il_S3_ppo_s1
"""
import argparse, glob, json, os, importlib
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--algo", choices=["ppo", "td3"], default="ppo")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--timesteps", type=int, default=40_000_000, help="SB3 total_timesteps (env-steps)")
parser.add_argument("--n_steps", type=int, default=16, help="PPO rollout length per env")
# --- platform-adapted env settings (IsaacLab-specific; disclosed in tab:deviations) --------
# IsaacLab's native action is a RAW BODY WRENCH: moment = moment_scale * a[1:], applied with no
# inner loop. At the shipped moment_scale=0.01 N.m on a Crazyflie (I ~ 1.4e-5) that is 714 rad/s^2:
# one 33 ms control step = 22 deg of tilt, two steps clear the 80 deg kill switch. Measured under
# SB3's own PPO init (Gaussian std=1.0) a random policy survives 4.5 steps = 0.15 s of a 30 s
# episode, versus 14.4 (gpb) / 35.8 (cf) / 95.4 (fm). PPO never collects a usable trajectory.
# These knobs let each IsaacLab cell be tuned to a flyable envelope.
parser.add_argument("--moment_scale", type=float, default=None,
                    help="override cfg.moment_scale (torque authority, N.m). Shipped: 0.01")
parser.add_argument("--thrust_to_weight", type=float, default=None,
                    help="override cfg.thrust_to_weight. Shipped: 1.9")
parser.add_argument("--max_tilt_deg", type=float, default=None,
                    help="override cfg.max_tilt_deg (tilt kill switch). Shipped: 80. No other "
                         "simulator has a tilt termination at all.")
parser.add_argument("--min_height", type=float, default=None,
                    help="override cfg.min_height (floor kill switch, m). Shipped: 0.1")
parser.add_argument("--ortho_init", action="store_true",
                    help="orthogonal policy init (SB3 default; the other sims use it, IL did not)")
parser.add_argument("--batch_size", type=int, default=0, help="0 = auto (largest pow2 divisor of rollout, capped 4096)")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--spawn_jitter", type=float, default=0.0,
                    help="per-axis spawn perturbation in metres, at TRAINING. v6 trains and evaluates on the same distribution.")
parser.add_argument("--reward_mode", choices=["dnorm", "absclip", "course", "task"], default="absclip")
# The course reward arm, S4/S6/S7 only (il_course_arm.py beside this
# file). The magnitudes are part of the objective and go into meta.json; defaults = COURSE_DEFAULTS.
# `--reward_mode task` is the same Eq. 2 on S5/S7/S8 (il_task_arm.py beside this
# file, which imports il_course_arm and leaves it byte-identical): the --course_* flags then default to TASK_DEFAULTS.
for _k in ("K_P", "G", "C", "c_rem", "F"):
    parser.add_argument(f"--course_{_k}", type=float, default=None)
parser.add_argument("--native", action="store_true", help="skip v5 harmonization (debug)")
parser.add_argument("--num_obstacles", type=int, default=None,
                    help="override cfg.num_obstacles (S6 harmonized cells: 15 -- the deployed "
                         "native cfg default is 8; cross-sim geometry control)")
parser.add_argument("--out", required=True)
parser.add_argument("--smoke_steps", type=int, default=0,
                    help="smoke only: step the wrapped env this many times on a fixed seeded action sequence, "
                         "write <out>/smoke_<framework>.npz and exit; no training")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True

os.makedirs(args.out, exist_ok=True)
SENT = args.out + ".sentinel"
def note(m):
    with open(SENT, "a") as f:
        f.write(str(m) + "\n"); f.flush()
open(SENT, "w").close()
note(f"START rlg-{args.algo} task={args.task} seed={args.seed} num_envs={args.num_envs} "
     f"ts={args.timesteps} n_steps={args.n_steps} mode={args.reward_mode}")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
note("app_launched")

# --- v6: resolve  to the SHADOW TREE, not the canonical one -------------------------
# uav_envs is an EDITABLE install whose finder hard-codes ~/source/uav_envs_il6/uav_envs -- the tree
# backing the reported column. Editable finders sit on sys.meta_path, which is consulted BEFORE
# sys.path, so adding the shadow tree to sys.path is not enough and would fail SILENTLY by training
# the old envs. Drop the finder, then assert where uav_envs actually came from.
import sys as _sys
_V6 = os.path.expanduser("~/uav_v6")
_sys.meta_path = [f for f in _sys.meta_path
                  if "__editable___uav_envs" not in getattr(type(f), "__module__", "")]
_sys.path.insert(0, os.path.join(_V6, "uav_envs"))
import uav_envs as _uav_envs
assert _uav_envs.__file__.startswith(_V6), (
    f"WRONG TREE: uav_envs resolved to {_uav_envs.__file__}, not the v6 shadow tree under {_V6}")
note(f"uav_envs={os.path.dirname(_uav_envs.__file__)}")

import torch
import numpy as np
import gymnasium as gym
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab_rl.sb3 import Sb3VecEnvWrapper
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.callbacks import CheckpointCallback


class PrunedCheckpointCallback(CheckpointCallback):
    """CheckpointCallback that retains only the newest few replay-buffer snapshots.

    SB3 writes one buffer per checkpoint and never removes the previous one, but a resume
    only ever loads the newest. TD3 here takes 80 checkpoints at ~140 MB of buffer each,
    so a single cell retained ~11 GB to keep ~140 MB useful; across this project's run
    trees that reached 584 GB before it was noticed. Two are kept, not one, so a crash
    landing mid-write of the newest still leaves a loadable predecessor -- the failure
    that cost il_S8_td3_s4 its restart after the 2026-08-22 power cut.
    """

    def __init__(self, *a, keep_buffers=2, **kw):
        super().__init__(*a, **kw)
        self.keep_buffers = keep_buffers

    def _on_step(self):
        out = super()._on_step()
        if self.save_replay_buffer and self.n_calls % self.save_freq == 0:
            import glob, re
            pat = os.path.join(self.save_path,
                               f"{self.name_prefix}_replay_buffer_*_steps.pkl")
            found = []
            for p in glob.glob(pat):
                m = re.search(r"_(\d+)_steps\.pkl$", p)
                if m:
                    found.append((int(m.group(1)), p))
            for _, p in sorted(found)[:-self.keep_buffers]:
                try:
                    os.remove(p)
                except OSError:
                    pass
        return out
from stable_baselines3.common.noise import NormalActionNoise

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
note(f"in_registry={args.task in gym.registry}")

SCALE_ABS = 5.0
# S7 canonical FIXED maze (== crazyflow_envs.maze_navigation._OBSTACLE_DEFS; pre-registered
# 2026-07-09). (x, y, r, type); type 0 tall / 1 stump / 2 hanging; il-native z-bands.
S7_CANON_XYRT = [
    (0.5, 1.5, 0.3, 0), (-0.8, 2.0, 0.3, 0), (1.8, 3.5, 0.3, 0), (-1.8, 3.0, 0.3, 0),
    (0.3, 5.0, 0.3, 0), (-0.5, 5.5, 0.3, 0), (2.0, 7.0, 0.3, 0), (-2.0, 7.5, 0.3, 0),
    (0.8, 9.0, 0.3, 0), (-0.8, 9.5, 0.3, 0), (1.5, 11.0, 0.3, 0), (-1.5, 11.5, 0.3, 0),
    (1.2, 2.0, 0.4, 1), (-1.2, 3.5, 0.4, 1), (2.2, 4.5, 0.4, 1), (-2.2, 5.0, 0.4, 1),
    (0.8, 6.5, 0.4, 1), (-0.8, 7.0, 0.4, 1), (1.8, 8.0, 0.4, 1), (-1.8, 8.5, 0.4, 1),
    (0.5, 3.0, 0.2, 2), (-0.5, 4.0, 0.2, 2), (1.5, 5.5, 0.2, 2), (-1.5, 6.0, 0.2, 2),
    (0.3, 7.5, 0.2, 2), (-0.3, 8.0, 0.2, 2), (1.0, 9.5, 0.2, 2), (-1.0, 10.0, 0.2, 2),
]
S7_ZBANDS = {0: (0.0, 4.0), 1: (0.0, 1.2), 2: (2.5, 4.5)}


def install_s7_canon_field(env, ids):
    """Overwrite the just-reset envs' obstacle tensors with the canonical fixed maze
    (LOCAL frame). Fails loudly if the deployed env's obstacle count != 28."""
    if not hasattr(env, "_s7_canon_pos"):
        rows, rr, zz = [], [], []
        for x, y, r, t in S7_CANON_XYRT:
            lo, hi = S7_ZBANDS[t]
            rows.append([x, y, (lo + hi) / 2.0]); rr.append(r); zz.append([lo, hi])
        env._s7_canon_pos = torch.tensor(rows, device=env.device)
        env._s7_canon_r = torch.tensor(rr, device=env.device)
        env._s7_canon_z = torch.tensor(zz, device=env.device)
        assert env._obs_pos.shape[1] == len(S7_CANON_XYRT), \
            f"S7 env has {env._obs_pos.shape[1]} obstacles, canonical is {len(S7_CANON_XYRT)}"
    env._obs_pos[ids] = env._s7_canon_pos
    env._obs_radii[ids] = env._s7_canon_r
    env._obs_z_range[ids] = env._s7_canon_z


def install_v5(EnvClass, reward_mode, avoid=False, course_params=None, task_scenario=None):
    """Monkeypatch _get_rewards/_reset_idx to the harmonized v5 reward (GPU tensors).
    Byte-identical to train_v5_isaac.py so SB3 and skrl runs share one reward.

    avoid=True (S5/S6/S7 Avoid group): adds the canonical clearance penalty
    (-2.0 while min XY surface clearance < 0.5 m, infinite-cylinder semantics) AND
    calls the ORIGINAL _get_rewards first, discarding its return -- the S5 env
    updates its collision/success termination flags (self._collided,
    self._episode_success, ...) inside _get_rewards, so replacing it outright would
    silently disable collision termination. Reach tasks keep the original replace-
    outright path, byte-identical to the completed S1-S4/S8 runs."""
    orig_rewards = EnvClass._get_rewards
    orig_reset = EnvClass._reset_idx
    def _reset_idx(self, env_ids):
        orig_reset(self, env_ids)
        if not hasattr(self, "_v5_d0"):
            self._v5_d0 = torch.ones(self.num_envs, device=self.device)
            self._v5_prev = torch.ones(self.num_envs, device=self.device)
            self._v5_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        ids = self._robot._ALL_INDICES if env_ids is None else env_ids
        self._v5_fresh[ids] = True
        if hasattr(self, "_cp_positions") and hasattr(self, "_obs_z_range"):
            # S7: replace the native random field with the canonical FIXED maze
            install_s7_canon_field(self, ids)
    def _get_rewards(self):
        # ALWAYS call the native reward for its SIDE EFFECTS, discarding the return. Restricting
        # this to the avoid group (S5/S6/S7) froze the other envs' state machines for the whole of
        # training, and the frozen state is READ BACK AS OBSERVATION:
        #   S1 - _hover_counter / _first_reach / _episode_success feed three observation channels
        #        (hover_norm, hovering, success_flag). All three sat at zero for 5M steps.
        #   S4 - _check_gate_passing() lives inside the native _get_rewards, so the gate index never
        #        advanced: the v5 goal chain reads _gate_positions[_current_target_gate], so the
        #        REWARD target stayed gate 1, six observation channels stayed frozen, and
        #        _get_dones' success term (_gates_passed >= _num_gates) never fired. S4 trained as
        #        "fly to gate 1 and hover" while eval flew all four gates.
        #   S8 - _catch_counter never advanced, freezing the catch_progress channel.
        # The evaluator does NOT patch _get_rewards, so at eval these counters run normally. The
        # defect is therefore a train/eval OBSERVATION MISMATCH, not merely a dead channel.
        # S2, S3 and S5 have no such state, so this is a no-op there. Matches the canonical
        # train_v5_isaac_sb3_il6s4.py, which is what runs_il6s4fix / runs_il6s8fix were trained on.
        _ = orig_rewards(self)   # side effects only: gate/catch/hover/collision/success flags
        if course_rewards is not None:        # course arm: the counters above are the post-step state
            return course_rewards(self)
        pos = torch.as_tensor(self._robot.data.root_pos_w)
        vel = torch.as_tensor(self._robot.data.root_lin_vel_b)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, _ = euler_xyz_from_quat(quat)
        if hasattr(self, "_target_w"):
            tgt = self._target_w
        elif hasattr(self, "_gate_positions"):
            idx = self._current_target_gate.clamp(0, self._num_gates - 1)
            tgt = self._gate_positions[idx] + self._terrain.env_origins   # LOCAL gate -> WORLD (S4)
        elif hasattr(self, "_gate_pos"):
            # S6 obstacle-gate-racing: gates stored LOCAL on a shared (G,3) tensor,
            # active index on _cur_gate (verified 2026-07-08)
            idx = self._cur_gate.clamp(0, self._num_gates - 1)
            tgt = self._gate_pos[idx] + self._terrain.env_origins
        elif hasattr(self, "_cp_positions"):
            # S7 maze: checkpoints stored LOCAL on a shared (C,3) tensor, active on _cur_cp
            idx = self._cur_cp.clamp(0, self._num_checkpoints - 1)
            tgt = self._cp_positions[idx] + self._terrain.env_origins
        elif hasattr(self, "_figure8_target"):
            t = self.episode_length_buf.float() * self.step_dt
            tgt_local, _ = self._figure8_target(t)
            tgt = tgt_local + self._terrain.env_origins
        elif hasattr(self, "_target_pos"):
            # S8 dynamic pursuit: env advances a local-frame moving target each step
            tgt = self._target_pos + self._terrain.env_origins
        else:
            raise RuntimeError("v5: no goal representation on env")
        d = torch.linalg.norm(tgt - pos, dim=1)
        if not hasattr(self, "_v5_d0"):
            self._v5_d0 = torch.ones(self.num_envs, device=self.device)
            self._v5_prev = torch.ones(self.num_envs, device=self.device)
            self._v5_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        fresh = self._v5_fresh
        self._v5_d0 = torch.where(fresh, d.clamp(min=1e-3), self._v5_d0)
        denom = self._v5_d0 if reward_mode == "dnorm" else torch.full_like(self._v5_d0, SCALE_ABS)
        dn = d / denom
        altn = (pos[:, 2] - tgt[:, 2]).abs() / denom
        speed = torch.linalg.norm(vel, dim=1)
        tilt = torch.arccos(torch.clamp(torch.cos(pitch) * torch.cos(roll), -1.0, 1.0))
        prev = torch.where(fresh, dn, self._v5_prev)
        prog = torch.clamp(prev - dn, -2.0, 2.0)
        self._v5_prev = dn
        self._v5_fresh = torch.zeros_like(fresh)
        # The -30 terminal penalty must fire on the env's ACTUAL termination, exactly as the
        # CPU harness does (`if (term or trunc) and d > 0.5: cr -= 30.0` in ablation_train_v5).
        #
        # This used to re-implement the crash test as `z < 0.1 | tilt > 1.3963 (80 deg)`, which
        # matches the env kill ONLY in S1/S2/S5. S3/S4/S6/S7/S8 kill at 69-86 deg and also on
        # collisions / arena bounds, so for them `crashed` was never True and DYING WAS FREE.
        # In S6/S7 that was fatal: an untrained policy pays -8*tilt (~ -4/step) while it flails,
        # so "flip and die at 6 steps" strictly beat learning to hover (+0.7/step) -- and PPO
        # duly converged to suicide (ep_len 14.6 -> 6.0, monotonically). The -30 is what forces
        # the agent to stabilise; it has to key off the real termination or it forces nothing.
        #
        # DirectRLEnv.step() populates reset_terminated/reset_time_outs from _get_dones() at
        # line 391, immediately BEFORE calling _get_rewards() at 393 -- so these are this step's
        # true flags, not last step's.
        done = self.reset_terminated | self.reset_time_outs
        r = (-0.3 * dn) + (5.0 * prog) + (-0.3 * altn) + (-8.0 * tilt) + (-0.05 * speed) + 1.0 \
            + 10.0 * (d < 0.5).float() + 5.0 * (d < 0.2).float() - 30.0 * ((done & (d > 0.5)).float())
        if avoid:
            # canonical clearance: min over obstacles of XY surface distance.
            # S7 (mixed-height maze) is z-band aware (pre-registered 2026-07-09):
            # in-band -> signed XY surface dist; out-of-band -> sqrt(max(h,0)^2 + dz^2).
            pos_local = pos - self._terrain.env_origins
            h = torch.linalg.norm(self._obs_pos[:, :, :2] - pos_local[:, :2].unsqueeze(1),
                                  dim=-1) - self._obs_radii
            if hasattr(self, "_obs_z_range"):
                z = pos_local[:, 2].unsqueeze(1)
                dz = torch.clamp(self._obs_z_range[:, :, 0] - z, min=0.0) \
                    + torch.clamp(z - self._obs_z_range[:, :, 1], min=0.0)
                eff = torch.where(dz > 0, torch.sqrt(torch.clamp(h, min=0.0) ** 2 + dz ** 2), h)
            else:
                eff = h
            clr = eff.min(dim=1).values
            r = r - 2.0 * (clr < 0.5).float()
        if hasattr(self, "_episode_sums"):
            if "distance" in self._episode_sums:
                self._episode_sums["distance"] += r
        return r
    EnvClass._reset_idx = _reset_idx
    EnvClass._get_rewards = _get_rewards
    course_rewards = None
    if reward_mode == "course":
        # after the v5 _reset_idx (S7 canonical maze) is in place, so the course reset wraps it
        import il_course_arm
        course_rewards, _ = il_course_arm.install_course(EnvClass, avoid, course_params, euler_xyz_from_quat)
    elif reward_mode == "task":
        import il_task_arm
        course_rewards, _ = il_task_arm.install_task(EnvClass, task_scenario, course_params, euler_xyz_from_quat)

spec = gym.spec(args.task)
mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
EnvCfg = getattr(importlib.import_module(mod_name), cls_name)
env_cfg = EnvCfg()
env_cfg.scene.num_envs = args.num_envs
try: env_cfg.sim.device = args.device
except Exception: pass
try: env_cfg.seed = args.seed
except Exception: pass
# Defect 6: the harmonised S6 obstacle field is 15 cylinders; the deployed IsaacLab cfg ships 8.
# Leaving that to a queue line is how it got missed -- the count is a piece of cross-simulator
# scenario GEOMETRY, not a per-run knob, so the task decides it and an explicit flag can still win.
# The evaluator inherits it through meta.json's env_overrides, so training and eval cannot drift.
if args.num_obstacles is None and "-S6-" in args.task:
    args.num_obstacles = 15
    note("num_obstacles defaulted to the harmonised 15 for S6")
if args.num_obstacles is not None:
    env_cfg.num_obstacles = args.num_obstacles
    note(f"num_obstacles override -> {args.num_obstacles}")
for _k in ("moment_scale", "thrust_to_weight", "max_tilt_deg", "min_height"):
    _v = getattr(args, _k)
    if _v is not None:
        setattr(env_cfg, _k, _v)
        note(f"env override {_k} -> {_v}")

emod, ecls = spec.entry_point.split(":")
EnvClass = getattr(importlib.import_module(emod), ecls)
AVOID = any(k in args.task for k in ("-S5-", "-S6-", "-S7-"))
COURSE_PARAMS = None
TASK_SCENARIO = None
_course_given = {k: getattr(args, f"course_{k}") for k in ("K_P", "G", "C", "c_rem", "F")
                 if getattr(args, f"course_{k}") is not None}
if args.reward_mode == "course":
    sys_path_here = os.path.dirname(os.path.abspath(__file__))
    import sys as _sys_c
    if sys_path_here not in _sys_c.path:
        _sys_c.path.insert(0, sys_path_here)
    import il_course_arm
    if args.native:
        raise SystemExit("--reward_mode course cannot run --native")
    if not any(k in args.task for k in il_course_arm.COURSE_TASKS):
        raise SystemExit(f"--reward_mode course is defined for S4/S6/S7 only, not {args.task}")
    COURSE_PARAMS = il_course_arm.course_params_resolved(_course_given)
    note(f"il_course_arm={il_course_arm.__file__}")
elif args.reward_mode == "task":
    sys_path_here = os.path.dirname(os.path.abspath(__file__))
    import sys as _sys_c
    if sys_path_here not in _sys_c.path:
        _sys_c.path.insert(0, sys_path_here)
    import il_course_arm          # the unchanged course meta block runs for task too (course_params, il_course_arm_sha256)
    import il_task_arm
    if args.native:
        raise SystemExit("--reward_mode task cannot run --native")
    if not any(k in args.task for k in il_task_arm.TASK_TASKS):
        raise SystemExit(f"--reward_mode task is defined for S5/S7/S8 only, not {args.task}")
    TASK_SCENARIO = il_task_arm._scenario(args.task)
    COURSE_PARAMS = il_task_arm.task_params_resolved(_course_given)
    note(f"il_task_arm={il_task_arm.__file__} scenario={TASK_SCENARIO}")
elif _course_given:
    raise SystemExit(f"--course_* flags need --reward_mode course or task (got {args.reward_mode})")
if not args.native:
    install_v5(EnvClass, args.reward_mode, avoid=AVOID, course_params=COURSE_PARAMS, task_scenario=TASK_SCENARIO)
    note(f"v5_installed avoid={AVOID} reward_mode={args.reward_mode} course_params={COURSE_PARAMS}")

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

gym_env = gym.make(args.task, cfg=env_cfg, render_mode=None)
if args.reward_mode == "task" and TASK_SCENARIO == "S8":
    # gates.md: the 30-step hold is 1.0 s only at the env's 30 Hz control rate; refuse anything else loudly.
    _raw = gym_env.unwrapped
    if abs(float(_raw.step_dt) - 1.0 / 30.0) > 1e-9 or float(_raw.cfg.catch_radius) != 0.5 or int(_raw.cfg.required_catch_steps) != 30:
        raise SystemExit(f"task S8: step_dt={_raw.step_dt} catch_radius={_raw.cfg.catch_radius} "
                         f"required_catch_steps={_raw.cfg.required_catch_steps}; the 30-step hold is 1.0 s only at 30 Hz / 0.5 m")
install_spawn_jitter(gym_env.unwrapped, args.spawn_jitter, args.seed)
note(f"spawn_jitter={args.spawn_jitter}")
# ===== rl-games learner (generated by make_v6_rlg_trainer.py; the env above is the deployed SB3 trainer's) =====
if args.algo != "ppo":
    raise SystemExit("the rl-games arm is PPO only")
import hashlib as _hl_g, importlib.metadata as _md_g, inspect as _insp_g, json as _json_g, time as _time_g
import sys as _sys_a
_here_a = os.path.dirname(os.path.abspath(__file__))
if _here_a not in _sys_a.path:
    _sys_a.path.insert(0, _here_a)
import rslrl_arm as arm_r
import rlg_arm as arm
RLG_ARM_SHA256 = _hl_g.sha256(open(arm.__file__, "rb").read()).hexdigest()
RSLRL_ARM_SHA256 = _hl_g.sha256(open(arm_r.__file__, "rb").read()).hexdigest()   # ladder arithmetic, smoke actions
RLG_VERSION = _md_g.version("rl-games")
_du_g = _json_g.loads(_md_g.distribution("rl-games").read_text("direct_url.json") or "{}")
RLG_COMMIT = (_du_g.get("vcs_info") or {}).get("commit_id")
if (RLG_VERSION, RLG_COMMIT) != (arm.RLG_VERSION, arm.FORK_COMMIT):
    raise SystemExit(f"rl-games {RLG_VERSION} @ {RLG_COMMIT}, this arm pins {arm.RLG_VERSION} @ {arm.FORK_COMMIT}")
import rl_games as _rlg_mod
from rl_games.common.algo_observer import IsaacAlgoObserver
from rl_games.torch_runner import Runner
from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper
_wrap_md5 = _hl_g.md5(open(_insp_g.getsourcefile(RlGamesVecEnvWrapper), "rb").read()).hexdigest()[:8]
if _wrap_md5 != arm.RLG_WRAPPER_MD5:
    raise SystemExit(f"IsaacLab's rl_games wrapper md5 {_wrap_md5}, the arm was audited on {arm.RLG_WRAPPER_MD5}")
RLG_CFG, RLG_CFG_MD5 = arm.RLG_CFG, arm.RLG_CFG_MD5
# the library's defaults, verbatim (md5-pinned yaml), with the protocol's data shape, the run seed and the overrides of
# README section 8.3 -- the code path cpu_selftest_rlg.py runs on the same file
DEFAULTS = arm.load_cfg(RLG_CFG, RLG_CFG_MD5)
_resolve = lambda: arm.protocol_cfg(DEFAULTS, num_envs=args.num_envs, n_steps=args.n_steps,  # noqa: E731
                                    timesteps=args.timesteps, seed=args.seed, device=args.device, out=args.out)
agent_cfg = _resolve()
rollout = args.num_envs * args.n_steps
ITERATIONS = arm.iterations(args.timesteps, args.num_envs, args.n_steps)
LADDER = arm.ladder_updates(args.timesteps, args.num_envs, args.n_steps)
FINAL_UPDATE = ITERATIONS
_k_g = agent_cfg["params"]["config"]
note(f"rl-games {RLG_VERSION} @ {RLG_COMMIT[:8]} epochs={_k_g['max_epochs']} horizon={_k_g['horizon_length']} "
     f"minibatch={_k_g['minibatch_size']} ladder={LADDER} final={FINAL_UPDATE} defaults={RLG_CFG} ({RLG_CFG_MD5}) "
     f"arm={RLG_ARM_SHA256[:12]}")

# IsaacLab's rl_games train.py reads these from the yaml's params.env (clip_observations absent -> inf)
_penv_g = agent_cfg["params"]["env"]
CLIP_OBS = _penv_g.get("clip_observations", float("inf"))
CLIP_ACTIONS = _penv_g.get("clip_actions", float("inf"))
OBS_GROUPS = _penv_g.get("obs_groups")
CONCATE = _penv_g.get("concate_obs_groups", True)
RL_DEVICE = _k_g["device"]
_fin = arm.finite_wrapper()(gym_env)        # records the env's own flags; raises on non-finite env output
env = arm.counting_wrapper(RlGamesVecEnvWrapper)(_fin, RL_DEVICE, CLIP_OBS, CLIP_ACTIONS, OBS_GROUPS, CONCATE)
if env.unwrapped.num_envs != _k_g["num_actors"]:
    raise SystemExit(f"env has {env.unwrapped.num_envs} envs, the agent config {_k_g['num_actors']} actors")
ENV_INFO = env.get_env_info()
N_OBS = int(np.prod(ENV_INFO["observation_space"].shape))
note(f"action_space={ENV_INFO['action_space']} observation_space={ENV_INFO['observation_space']} clip_obs={CLIP_OBS} "
     f"clip_actions={CLIP_ACTIONS} rl_device={RL_DEVICE} is_finite_horizon={env.unwrapped.cfg.is_finite_horizon}")
note("env_wrapped")
arm.register_env(env, RlGamesGpuEnv)


def _agent_facts(a):
    return dict(horizon_length=a.horizon_length, num_actors=a.num_actors, batch_size=a.batch_size,
                minibatch_size=a.minibatch_size, num_minibatches=a.num_minibatches, mini_epochs=a.mini_epochs_num,
                max_epochs=a.max_epochs, schedule_type=a.schedule_type, value_bootstrap=a.value_bootstrap,
                normalize_advantage=a.normalize_advantage, e_clip=a.e_clip, clip_value=a.clip_value,
                critic_coef=a.critic_coef, bounds_loss_coef=a.bounds_loss_coef, grad_norm=a.grad_norm, gamma=a.gamma,
                tau=a.tau, save_freq=a.save_freq, save_best_after=a.save_best_after,
                actions_low=[float(x) for x in a.actions_low.cpu()], actions_high=[float(x) for x in a.actions_high.cpu()],
                experiment_dir=a.experiment_dir)


if args.smoke_steps > 0:
    _A = arm_r.smoke_actions(args.num_envs, int(np.prod(ENV_INFO["action_space"].shape)), args.smoke_steps)
    _rec = {k: [] for k in ("obs", "rew", "raw_term", "raw_trunc", "dones", "time_outs", "has_time_outs")}
    # the first reset, unseeded, BEFORE any Runner exists (Runner.load re-seeds the global generators): the same global
    # stream the SB3 twin's first reset draws from
    _o0 = env.reset()
    _rec["obs"].append(_o0["obs"].detach().cpu().numpy().astype(np.float32))
    for _t in range(args.smoke_steps):
        _o, _r, _d, _ex = env.step(torch.as_tensor(_A[_t], device=RL_DEVICE))
        _has = "time_outs" in _ex
        _rec["obs"].append(_o["obs"].detach().cpu().numpy().astype(np.float32))
        _rec["rew"].append(_r.view(-1).detach().cpu().numpy().astype(np.float32))
        _rec["raw_term"].append(_fin.term.cpu().numpy())
        _rec["raw_trunc"].append(_fin.trunc.cpu().numpy())
        _rec["dones"].append(_d.view(-1).bool().cpu().numpy())
        _rec["has_time_outs"].append(np.bool_(_has))
        _rec["time_outs"].append(_ex["time_outs"].view(-1).bool().cpu().numpy() if _has
                                 else np.zeros(args.num_envs, bool))
    np.savez_compressed(os.path.join(args.out, "smoke_rlg.npz"), actions=_A,
                        **{k: np.stack(v) for k, v in _rec.items()})
    # The runner path end to end at the initial weights: Runner from the resolved config (it deep-copies), the agent
    # IsaacLab's run() would build, rl-games' own checkpoint, the traced export, the export pilot against rl-games' own
    # player. Catches an API mismatch here, before any training.
    _obs0 = arm.ladder_observer(IsaacAlgoObserver)([], 0, os.path.join(args.out, "raw"))
    _runner = Runner(_obs0)
    _runner.load(agent_cfg)
    _runner.reset()
    _agent = _runner.algo_factory.create(_runner.algo_name, base_name="run", params=_runner.params)
    _m0 = os.path.join(args.out, "raw", "agent_0")
    _agent.save(_m0)
    _j0 = os.path.join(args.out, "init_policy.pt")
    arm.save_trace(_agent.model, _j0, N_OBS)
    _player = arm.make_player(_runner, ENV_INFO)
    _diff = arm.export_pilot_each(_player, [(_m0 + ".pth", _j0)], _o["obs"], RL_DEVICE, arm_r.SMOKE_SEED)[0]
    arm.write_json(os.path.join(args.out, "smoke_rlg.json"), dict(
        export_max_abs_diff=_diff, ladder_updates=LADDER, final_update=FINAL_UPDATE, counts=env.counts,
        is_finite_horizon=bool(env.unwrapped.cfg.is_finite_horizon), reset_seeds=_fin.reset_seeds,
        rlg_version=RLG_VERSION, rlg_commit=RLG_COMMIT, rlg_file=_rlg_mod.__file__, wrapper_md5=_wrap_md5,
        rlg_arm_sha256=RLG_ARM_SHA256, rslrl_arm_sha256=RSLRL_ARM_SHA256, agent_cfg=arm.json_safe(agent_cfg),
        cfg_intact=agent_cfg == _resolve(), runner_seed=_runner.seed, agent=_agent_facts(_agent),
        action_space=str(ENV_INFO["action_space"]), std=arm.agent_health(_agent)["std"]))
    note(f"SMOKE_WRITTEN rl_games steps={args.smoke_steps} export_max_abs_diff={_diff} counts={env.counts}")
    import sys as _sys_s
    _sys_s.stdout.flush(); _sys_s.stderr.flush()
    os._exit(0)

# Fresh runs only: a crashed run is re-run from scratch into a new WAVE_DIR, never resumed.
RAW = os.path.join(args.out, "raw")
if os.path.exists(RAW) or os.path.exists(os.path.join(args.out, "meta.json")):
    raise SystemExit(f"{args.out} already holds a run")
OBSERVER = arm.ladder_observer(IsaacAlgoObserver)(LADDER, FINAL_UPDATE, RAW)
runner = Runner(OBSERVER)
runner.load(agent_cfg)                    # deep-copies; seeds torch / CUDA / numpy / random with params.seed
runner.reset()
CFG_INTACT = agent_cfg == _resolve()      # meta.json records our own copy
_t0_g = _time_g.time()
TRAIN_ERROR = arm.run_classified(runner)
TRAIN_WALL_S = _time_g.time() - _t0_g
agent = getattr(OBSERVER, "algo", None)
if agent is None:
    TRAIN_ERROR = TRAIN_ERROR or "rl-games built no agent"
    ACTOR_HEALTH = dict(ok=True, nonfinite=[], std=None, note="no agent to check")
else:
    if getattr(agent, "writer", None) is not None:    # the tail ends in os._exit: flush TensorBoard now
        agent.writer.flush()
        agent.writer.close()
    ACTOR_HEALTH = arm.agent_health(agent)
EPISODE_ENDS = dict(env.counts, is_finite_horizon=bool(env.unwrapped.cfg.is_finite_horizon))
arm.write_json(os.path.join(args.out, "train_trace.json"), OBSERVER.trace)
STATUS = arm.classify(TRAIN_ERROR, ACTOR_HEALTH)   # the rule (rlg_arm.classify) is applied again after export and pilot
note(f"TRAIN status={STATUS} error={TRAIN_ERROR} health={ACTOR_HEALTH} wall={TRAIN_WALL_S:.0f}s "
     f"saved={OBSERVER.saved} save_missing={OBSERVER.save_missing} episode_ends={EPISODE_ENDS}")
note("training_done")
EXPORT = None
EXPORT_CHECK = None
STATUS_REASON = None
if STATUS in ("ok", "diverged") and agent is not None:   # a diverged run keeps its finite pre-divergence ladder
    EXPORT = arm.export_policies(agent, args.out, RAW, LADDER, FINAL_UPDATE, rollout, N_OBS)
    _pairs = [(e["model"], e["path"]) for e in EXPORT["ladder"]]
    FINAL_OK = bool(EXPORT["final"]["ok"])
    if FINAL_OK:
        _pairs.append((EXPORT["final"]["model"], EXPORT["final"]["path"]))
    # a healthy agent without a finite final checkpoint (missing: training ended early or the save failed) is an
    # "error" and the lane stops; never "diverged" (rlg_arm.classify)
    STATUS = arm.classify(TRAIN_ERROR, ACTOR_HEALTH, final_ok=FINAL_OK)
    if STATUS == "error" and TRAIN_ERROR is None:
        STATUS_REASON = f"healthy agent without a finite final checkpoint: {EXPORT['final']}"
    _dropped = 0
    _diff = None
    if STATUS != "error":
        try:
            _player = arm.make_player(runner, ENV_INFO)
            _diffs = arm.export_pilot_each(_player, _pairs, agent.obs["obs"], RL_DEVICE, arm_r.SMOKE_SEED)
            # a policy with non-finite pilot actions is dropped from the export (deleted; listed under nonfinite), the
            # run is "diverged" and a finite final is withdrawn with it (drop_nonfinite); the check is then over the
            # policies that remain
            if arm.drop_nonfinite(EXPORT, args.out, _diffs):
                _dropped = sum(1 for _d in _diffs if _d == float("inf"))
                STATUS = arm.classify(TRAIN_ERROR, ACTOR_HEALTH, pilot_finite=False, final_ok=FINAL_OK)
            _diff = max((_d for _d in _diffs if _d != float("inf")), default=None)
        except Exception as _e:  # noqa: BLE001  -- recorded; the launcher's == 0.0 check then stops the lane
            _diff = f"error: {type(_e).__name__}: {_e}"
    EXPORT_CHECK = dict(n_policies=len(_pairs) - _dropped, dropped_nonfinite=_dropped,
                        reference="rl-games PpoPlayerContinuous: model mus (eval) and get_action(deterministic)",
                        inputs="current obs + 30 seeded Gaussian perturbations (0.1/1/10)", max_abs_diff=_diff)
    note(f"EXPORT ladder={len(EXPORT['ladder'])} nonfinite={EXPORT['nonfinite']} missing={EXPORT['missing']} "
         f"final_ok={EXPORT['final']['ok']} EXPORT_CHECK={EXPORT_CHECK}")

meta = dict(task=args.task, algo="ppo", framework="rl_games", seed=args.seed,
            num_envs=args.num_envs, reward_mode=args.reward_mode, timesteps=args.timesteps,
            env_overrides={k: getattr(args, k) for k in
                ('moment_scale', 'thrust_to_weight', 'max_tilt_deg', 'min_height', 'num_obstacles')
                if getattr(args, k) is not None},
            n_steps=args.n_steps, rollout=rollout, iterations=ITERATIONS, transitions=ITERATIONS * rollout,
            epochs_done=None if agent is None else int(agent.epoch_num),
            frames_done=None if agent is None else int(agent.frame), init_at_random_ep_len=False,
            status=STATUS, status_reason=STATUS_REASON, train_error=TRAIN_ERROR, actor_health=ACTOR_HEALTH,
            train_wall_s=TRAIN_WALL_S,
            trace_updates=len(OBSERVER.trace),
            ladder=dict(sb3_ladder_calls=arm_r.sb3_ladder_calls(args.timesteps, args.num_envs, args.n_steps),
                        updates=LADDER, final_update=FINAL_UPDATE, saved_updates=OBSERVER.saved,
                        save_missing=OBSERVER.save_missing),
            export=EXPORT, export_check=EXPORT_CHECK, episode_ends=EPISODE_ENDS,
            seeding=dict(params_seed=agent_cfg["params"]["seed"],
                         env_cfg_seed=getattr(gym_env.unwrapped.cfg, "seed", "absent"),   # what the env was built with
                         runner_seed=runner.seed, cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                         reset_seeds=_fin.reset_seeds[:5],
                         first_reset="unseeded: RlGamesVecEnvWrapper.reset -> env.reset(), after Runner.load re-seeded"),
            rlg_version=RLG_VERSION, rlg_commit=RLG_COMMIT, rlg_file=_rlg_mod.__file__, wrapper_md5=_wrap_md5,
            rlg_arm_sha256=RLG_ARM_SHA256, rslrl_arm_sha256=RSLRL_ARM_SHA256, defaults_source=RLG_CFG,
            defaults_source_md5=RLG_CFG_MD5, agent_cfg=arm.json_safe(agent_cfg), cfg_intact=CFG_INTACT,
            runner_params=arm.json_safe(runner.params), agent_effective=None if agent is None else _agent_facts(agent),
            clip_obs=CLIP_OBS, clip_actions=CLIP_ACTIONS, action_space=str(ENV_INFO["action_space"]))
if COURSE_PARAMS is not None:           # course arm only: harmonized metas keep their exact key set
    meta["course_params"] = COURSE_PARAMS
    meta.update(il_course_arm.course_diagnostics(gym_env.unwrapped))
    try:
        import hashlib as _hl
        meta["il_course_arm_sha256"] = _hl.sha256(open(il_course_arm.__file__, "rb").read()).hexdigest()
    except Exception as e:                                # never lose a finished run to provenance
        meta["il_course_arm_sha256"] = f"unreadable: {type(e).__name__}"
if args.reward_mode == "task":      # task arm: its own diagnostics and shas, AFTER the unchanged course block (which also runs: same five keys)
    meta.update(il_task_arm.task_diagnostics(gym_env.unwrapped))
    import hashlib as _hl
    for _name, _path in (("trainer_sha256", os.path.abspath(__file__)), ("il_task_arm_sha256", il_task_arm.__file__)):
        try:
            meta[_name] = _hl.sha256(open(_path, "rb").read()).hexdigest()
        except Exception as e:                            # never lose a finished run to provenance
            meta[_name] = f"unreadable: {type(e).__name__}"
# Defect 9: this trainer never stamped its meta, so Gate 7's "contract_hash present in all" covered
# EVAL payloads only -- which is exactly how the alpha=121 IsaacLab re-score came to be run against a
# halved plant without anything catching it. The stamp reads the plant out of sys.modules after the
# env has been built, so it describes what actually flew.
# Which physical card ran this. Recorded OUTSIDE the contract dict, deliberately: the contract
# hash is about the PLANT -- the physics the policy flew -- and the GPU is not part of it. Folding
# the device into the hash would split a column's hash across cards and fail Gate 7 for a reason
# that has nothing to do with the plant. But it does have to be recorded: from 2026-09-13 this box
# runs the IsaacLab column across TWO DIFFERENT cards (RTX 5070 Ti and 5060 Ti), and a reader
# comparing two il cells is entitled to know whether they shared silicon.
try:
    import torch as _t
    meta["gpu"] = _t.cuda.get_device_name(0) if _t.cuda.is_available() else "cpu"
    meta["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
except Exception as e:
    meta["gpu"] = f"unknown: {type(e).__name__}"

# Defect 13, IsaacLab half. The contract stamp digests the PLANT modules under UAV_ROOT, so it
# moves when the env changes -- but it is blind to the library the env ran ON. Two IsaacLab venvs
# live on this box four major versions apart (il6-venv: IsaacSim 6.0.1 / IsaacLab 6.1.14, and
# isaaclab_env: 5.1.0 / 2.3.2), either of which runs to completion and writes plausible numbers
# under an IDENTICAL contract hash. Nothing in the artifact distinguished them.
#
# numpy is not padding here: runs pickled under il6-venv's numpy 2.3.x raise
# "No module named 'numpy._core'" when loaded under the 1.26 venv, and the reverse also fails. The
# version that wrote a checkpoint is what makes it re-loadable, so it belongs in the run's record.
#
# Read from sys.modules AFTER the env is built -- the same principle as the stamp: report what was
# actually imported and flown, not what a flag or a PATH claimed.
# NEVER imports. Two reasons, and the first is not theoretical: importing `isaacsim` bootstraps
# the Kit kernel, which blocks on the EULA prompt on stdin and produces the documented silent hang
# -- a provenance field is not worth a chance of wedging a 5M-step run. The second is that an
# import would defeat the point: this must report what the run actually loaded, and importing a
# module that was never loaded would manufacture a version the run never used.
# Absent from sys.modules -> fall back to distribution metadata, which is read off disk.
def _libver(name):
    m = _sys_pv.modules.get(name)
    if m is not None:
        v = getattr(m, "__version__", None)
        if v:
            return str(v)
    try:                       # namespace packages (isaacsim) carry no __version__ on the module
        import importlib.metadata as _md
        return ("%s (not loaded)" % _md.version(name)) if m is None else _md.version(name)
    except Exception:
        return "not loaded" if m is None else "unknown"

import sys as _sys_pv
meta["sim_library"] = "isaaclab"
meta["python_exe"] = _sys_pv.executable
meta["python_version"] = _sys_pv.version.split()[0]
meta["lib_versions"] = {n: _libver(n) for n in
                        ("isaacsim", "isaaclab", "isaaclab_rl", "torch", "numpy",
                         "stable_baselines3", "gymnasium", "rl_games")}
note("LIBS " + json.dumps(meta["lib_versions"]))

try:
    import sys
    sys.path.insert(0, os.path.expanduser("~/source/uav/experiments/multiseed_campaign"))
    from contract_stamp import contract_stamp
    meta["contract"] = contract_stamp(os.environ.get("UAV_ROOT"))
    note("CONTRACT " + meta["contract"]["protocol"] + " " + meta["contract"]["contract_hash"])
except Exception as e:                                    # never lose a finished run to the stamp
    meta["contract"] = {"error": f"{type(e).__name__}: {e}"}
    note("CONTRACT_FAILED " + repr(e))

json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
note("META_WRITTEN " + json.dumps(meta))
import sys as _sys
_sys.stdout.flush(); _sys.stderr.flush()
os._exit(0)
