"""S3 — Figure-8 Trajectory Tracking environment.

Goal: follow Lissajous figure-8: x=2·sin(t), y=2·sin(2t), z=1.5+0.3·sin(t).
Observation (24D): pos_xy(2) + pos_z(1) + quat(4) + rp(2) + yaw(1)
                   + vel_xy(2) + vel_z(1) + ang_vel(3) + last_action(4) + target_info(4)
Action (4D): normalised thrust/moment [-1, 1]
"""

from __future__ import annotations

import math
import torch

from ..v6_actuation import (v6_apply_airframe, v6_lag_coef, v6_moment_scale,
                            v6_wrench, MAX_TILT_RAD)

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@configclass
class UavFigure8EnvCfg(DirectRLEnvCfg):
    episode_length_s: float = 20.0
    decimation: int = 8

    observation_space: int = 24
    action_space: int = 4
    state_space: int = 0
    debug_vis: bool = False

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 240.0,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=15.0, replicate_physics=True,
    )

    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    thrust_to_weight: float = 1.9
    moment_scale: float = 0.01

    # trajectory params
    figure8_amp_x: float = 2.0
    figure8_amp_y: float = 1.5     # was 2.0 — match CPU sims (canonical S3)
    figure8_height: float = 1.0    # was 1.5 — match CPU sims (canonical S3)
    figure8_z_amp: float = 0.0     # was 0.3 — flat z, match CPU sims (canonical S3)

    # reward
    pos_reward_scale: float = 4.0
    vel_align_reward_scale: float = 1.5
    stability_reward_scale: float = 0.5
    completion_bonus: float = 50.0
    time_penalty: float = -0.005
    crash_penalty: float = -30.0

    # termination
    max_xy_pos: float = 6.0
    min_z_pos: float = 0.05
    max_z_pos: float = 4.0
    max_pitch_roll: float = 1.2  # 1.2 rad, harmonised across all four stacks (2026-09-12)
    max_lin_vel_xy: float = 4.0
    max_lin_vel_z: float = 2.0
    max_pitch_roll_clip: float = 1.2


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class UavFigure8Env(DirectRLEnv):
    cfg: UavFigure8EnvCfg

    def __init__(self, cfg: UavFigure8EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._omega = 2.0 * math.pi / self.cfg.episode_length_s
        self._actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._last_actions = torch.zeros_like(self._actions)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)

        self._body_id = self._robot.find_bodies("body")[0]

        # v6: the reference airframe. The Crazyflie USD is a binary asset on NVIDIA Nucleus and
        # cannot be edited, so mass and inertia are forced onto the live PhysX view and read back.
        # This must precede _robot_weight below, which is computed from the masses.
        v6_apply_airframe(self._robot, self.device)
        self._v6_moment_scale = v6_moment_scale()
        self._v6_lag = v6_lag_coef(self.cfg.sim.dt)
        self._thrust_f = torch.zeros_like(self._thrust)
        self._moment_f = torch.zeros_like(self._moment)
        _mv = self._robot.root_physx_view.get_masses()
        _mv = _mv.numpy() if hasattr(_mv, "numpy") else _mv
        self._robot_mass = float(__import__("numpy").asarray(_mv)[0].sum())
        self._gravity_mag = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_mag).item()
        self._thrust_f[:, 0, 2] = self._robot_weight   # trimmed at hover, not switched off

        self._episode_sums = {
            k: torch.zeros(self.num_envs, device=self.device)
            for k in ("pos", "vel", "stability", "total")
        }

    # ------------------------------------------------------------------
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ------------------------------------------------------------------
    def _figure8_target(self, t: torch.Tensor):
        """Compute figure-8 position and velocity at time t."""
        wt = self._omega * t
        x = self.cfg.figure8_amp_x * torch.sin(wt)
        y = self.cfg.figure8_amp_y * torch.sin(2.0 * wt)
        z = self.cfg.figure8_height + self.cfg.figure8_z_amp * torch.sin(wt)
        vx = self.cfg.figure8_amp_x * self._omega * torch.cos(wt)
        vy = self.cfg.figure8_amp_y * 2.0 * self._omega * torch.cos(2.0 * wt)
        vz = self.cfg.figure8_z_amp * self._omega * torch.cos(wt)
        return torch.stack([x, y, z], dim=-1), torch.stack([vx, vy, vz], dim=-1)

    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor):
        self._last_actions = self._actions.clone()
        self._actions = actions.clone().clamp(-1.0, 1.0)
        # v6: T/W = 1 + 0.7992*a, so a = 0 is exact hover. The shipped map was
        # `thrust_to_weight * W * (a+1)/2`, which puts hover at a = +0.053 and hands a band of
        # [0, 1.9] -- a policy had to learn a non-zero trim before it could hold altitude.
        # The moment scale is PER-AXIS: one number matches roll and over-powers yaw 6x, because a
        # rotor stack's yaw torque goes as kappa (0.0059), not as the arm (0.0354).
        v6_wrench(self._actions, self._robot_weight, self._v6_moment_scale,
                  self._thrust, self._moment)

    def _apply_action(self):
        # v6: first-order actuator lag, tau = 0.0649 s, matched to the reference airframe's rotors.
        # This runs once per PHYSICS step (240 Hz), which is what makes it a lag -- the same filter
        # in _pre_physics_step would run once per control step and be a zero-order hold instead.
        self._thrust_f += (1.0 - self._v6_lag) * (self._thrust - self._thrust_f)
        self._moment_f += (1.0 - self._v6_lag) * (self._moment - self._moment_f)
        self._robot.set_external_force_and_torque(self._thrust_f, self._moment_f,
                                                  body_ids=self._body_id)

    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        t_sec = self.episode_length_buf.float() * self.step_dt
        target_pos, _ = self._figure8_target(t_sec)

        pos = torch.as_tensor(self._robot.data.root_pos_w) - self._terrain.env_origins
        vel = torch.as_tensor(self._robot.data.root_lin_vel_w)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        ang_vel = torch.as_tensor(self._robot.data.root_ang_vel_w)
        roll, pitch, yaw = euler_xyz_from_quat(quat)

        norm_pos_xy = torch.clamp(pos[:, :2] / self.cfg.max_xy_pos, -1, 1)
        norm_pos_z = torch.clamp(pos[:, 2:3] / self.cfg.max_z_pos, 0, 1)
        norm_rp = torch.clamp(
            torch.stack([roll, pitch], dim=-1) / self.cfg.max_pitch_roll_clip, -1, 1
        )
        norm_yaw = (torch.clamp(yaw, -math.pi, math.pi) / math.pi).unsqueeze(-1)
        norm_vel_xy = torch.clamp(vel[:, :2] / self.cfg.max_lin_vel_xy, -1, 1)
        norm_vel_z = torch.clamp(vel[:, 2:3] / self.cfg.max_lin_vel_z, -1, 1)
        ang_vel_norm = ang_vel / torch.clamp(torch.linalg.norm(ang_vel, dim=1, keepdim=True), min=1e-6, max=2.0)

        rel_pos = target_pos - pos
        rel_clip = torch.clamp(rel_pos / self.cfg.max_xy_pos, -1, 1)
        dist = torch.linalg.norm(rel_pos, dim=1, keepdim=True).clamp(max=self.cfg.max_xy_pos) / self.cfg.max_xy_pos

        obs = torch.cat([
            norm_pos_xy, norm_pos_z, quat, norm_rp, norm_yaw,
            norm_vel_xy, norm_vel_z, ang_vel_norm,
            self._last_actions, rel_clip, dist,
        ], dim=-1)
        return {"policy": torch.nan_to_num(torch.clamp(obs, -10, 10))}

    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        pos = torch.as_tensor(self._robot.data.root_pos_w) - self._terrain.env_origins
        vel = torch.as_tensor(self._robot.data.root_lin_vel_w)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        ang_vel = torch.as_tensor(self._robot.data.root_ang_vel_w)
        roll, pitch, _ = euler_xyz_from_quat(quat)

        t_sec = self.episode_length_buf.float() * self.step_dt
        tgt_pos, tgt_vel = self._figure8_target(t_sec)

        # position reward
        pos_err = torch.linalg.norm(pos - tgt_pos, dim=1)
        pos_rew = torch.clamp(1.0 - pos_err / self.cfg.pos_reward_scale, 0, 1) * 2.0

        # velocity alignment
        vel_mag = torch.linalg.norm(vel, dim=1)
        tgt_vel_mag = torch.linalg.norm(tgt_vel, dim=1)
        valid = (vel_mag > 0.1) & (tgt_vel_mag > 0.1)
        vel_dir = vel / vel_mag.unsqueeze(-1).clamp(min=1e-6)
        tgt_dir = tgt_vel / tgt_vel_mag.unsqueeze(-1).clamp(min=1e-6)
        dir_align = (vel_dir * tgt_dir).sum(dim=1)
        speed_match = torch.exp(-torch.abs(vel_mag - tgt_vel_mag) / 0.5)
        vel_rew = torch.where(
            valid,
            (dir_align.clamp(0, 1) * 0.5 + speed_match * 0.5) * self.cfg.vel_align_reward_scale * 2.0,
            torch.zeros_like(vel_mag),
        )

        # stability
        ang_vel_mag = torch.linalg.norm(ang_vel, dim=1)
        stab_rew = -(torch.abs(roll) + torch.abs(pitch)) * self.cfg.stability_reward_scale * 0.5 - 0.02 * ang_vel_mag

        # survival + time penalty
        survival = torch.ones(self.num_envs, device=self.device)
        time_pen = torch.full((self.num_envs,), self.cfg.time_penalty * 0.1, device=self.device)

        # completion bonus near end
        near_end = t_sec > (self.cfg.episode_length_s - 1.0)
        close = pos_err < 0.4
        comp = torch.where(near_end & close,
                           torch.full((self.num_envs,), self.cfg.completion_bonus * 0.2, device=self.device),
                           torch.zeros(self.num_envs, device=self.device))

        total = survival + pos_rew + vel_rew + stab_rew + time_pen + comp
        total = torch.nan_to_num(torch.clamp(total, -100, 200))

        self._episode_sums["pos"] += pos_rew
        self._episode_sums["vel"] += vel_rew
        self._episode_sums["stability"] += stab_rew
        self._episode_sums["total"] += total
        return total

    # ------------------------------------------------------------------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.as_tensor(self._robot.data.root_pos_w) - self._terrain.env_origins
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, _ = euler_xyz_from_quat(quat)

        died = (
            (torch.abs(pos[:, 0]) > self.cfg.max_xy_pos)
            | (torch.abs(pos[:, 1]) > self.cfg.max_xy_pos)
            | (pos[:, 2] < self.cfg.min_z_pos)
            | (pos[:, 2] > self.cfg.max_z_pos)
            | (torch.sqrt(roll ** 2 + pitch ** 2) > self.cfg.max_pitch_roll)
            | torch.any(torch.isnan(torch.as_tensor(self._robot.data.root_pos_w)), dim=1)
        )
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return died, timeout

    # ------------------------------------------------------------------
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            # IsaacSim 6.0.1 returns _ALL_INDICES as a warp array (no torch indexing);
            # an explicit torch arange is equivalent and version-agnostic.
            env_ids = torch.arange(self.num_envs, device=self.device)

        # v6: re-trim the actuator filter at hover. Left at its last value, a drone that reset after
        # a dive would open the next episode still spooled down.
        self._thrust_f[env_ids] = 0.0
        self._thrust_f[env_ids, 0, 2] = self._robot_weight
        self._moment_f[env_ids] = 0.0

        extras = {}
        for key, val in self._episode_sums.items():
            extras[f"Episode/{key}"] = val[env_ids].mean().item()
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = extras

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        # NO episode-length randomisation in S3.
        #
        # IsaacLab's boilerplate staggers episode ends on a full reset with
        #     episode_length_buf = randint(0, max_episode_length)
        # which is harmless for a goal-reaching task. But S3's TARGET is a function of time:
        # install_v5 reads it at t = episode_length_buf * step_dt. The drone, meanwhile, always
        # spawns at figure-8 phase 0 (below). So the randomisation teleports the target to a
        # random point on the trajectory while the drone sits at the start -- metres off-track
        # before the episode begins.
        #
        # It only bites the FIRST episode after a full reset (later per-env resets zero the
        # buffer), which is exactly the episode the evaluator measures: env.reset() IS a full
        # reset, so EVERY eval episode started misaligned. The policy was trained aligned and
        # scored misaligned -> mean tracking error ~2.0 m, track_success = 0%.
        #
        # CrazyFlow (the canonical S3) has no such randomisation: t_sec = step_count / CTRL_FREQ,
        # from 0, so its target starts AT the drone. Match it.

        self._actions[env_ids] = 0.0
        self._last_actions[env_ids] = 0.0

        # spawn at t=0 of figure-8
        t0 = torch.zeros(len(env_ids), device=self.device)
        start_pos, _ = self._figure8_target(t0)

        default_root = torch.as_tensor(self._robot.data.default_root_state)[env_ids].clone()
        default_root[:, :3] = start_pos + self._terrain.env_origins[env_ids]
        default_root[:, 2] = default_root[:, 2].clamp(min=0.2)

        self._robot.write_root_pose_to_sim(default_root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids)
        joint_pos = torch.as_tensor(self._robot.data.default_joint_pos)[env_ids]
        joint_vel = torch.as_tensor(self._robot.data.default_joint_vel)[env_ids]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
