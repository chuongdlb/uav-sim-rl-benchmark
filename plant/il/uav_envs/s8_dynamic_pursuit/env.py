"""S8 — Dynamic Pursuit environment.

Goal: catch a moving target (≤ 0.5 m for 30 consecutive steps) while avoiding
10 moving obstacles (5 oscillating + 5 circular patterns).
All motion is simulated via tensor kinematics (no physics on moving entities).

Observation (55D):
  KIN             (12D): pos(3) + lin_vel(3) + rpy(3) + ang_vel(3)
  target_sensor   ( 8D): rel_pos_n(3) + dist_n(1) + target_vel_n(3) + bearing_n(1)
  predicted_pos   ( 3D): predicted target position in 1 s (normalized)
  moving_obs      (20D): top-5 nearest moving obstacles — rel_pos_n(3)+clearance_n(1) each
  danger          ( 6D): collision probability proxies for 6 nearest threats
  flight_state    ( 6D): catch_progress(1)+near_obs(1)+speed_n(1)+target_dist_n(1)
                          +vel_align_target(1)+ang_vel_mag_n(1)
Action (4D): normalised thrust/moment [−1, 1]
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


@configclass
class UavDynamicPursuitEnvCfg(DirectRLEnvCfg):
    episode_length_s: float = 40.0
    decimation: int = 8
    observation_space: int = 55
    action_space: int = 4
    state_space: int = 0
    debug_vis: bool = False

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 240.0, render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
    )
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ), debug_vis=False,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=25.0, replicate_physics=True,
    )
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    thrust_to_weight: float = 1.9
    moment_scale: float = 0.01

    # target motion
    target_speed_min: float = 0.3
    target_speed_max: float = 0.8
    target_dir_change_min_s: float = 3.0
    target_dir_change_max_s: float = 8.0
    # v5-extension canonical convergence (2026-07-06 decisions, applied for the S8
    # wave like the S3 figure-8 cfg edit): spawn box +/-3 m, wall +/-5 m, planar
    # target motion -- matching the cf/fm canonical geometry.
    target_init_range: float = 3.0
    target_wall: float = 5.0
    target_height: float = 1.5
    target_height_var: float = 0.5

    # catch criterion
    catch_radius: float = 0.5
    required_catch_steps: int = 30

    # moving obstacles (5 oscillating + 5 circular)
    num_obs_osc: int = 5
    num_obs_circ: int = 5
    obs_radius: float = 0.3
    obs_speed: float = 0.5
    obs_init_range: float = 6.0
    collision_distance: float = 0.15

    # scales
    arena_scale: float = 10.0
    max_speed: float = 5.0
    max_clearance: float = 8.0

    # reward
    pursuit_weight: float = 10.0
    vel_align_weight: float = 1.5
    catch_bonus: float = 200.0
    near_catch_bonus_scale: float = 5.0
    collision_penalty: float = -50.0
    near_penalty_scale: float = -2.0
    alive_reward: float = 0.05
    crash_penalty: float = -30.0

    # termination
    min_height: float = 0.1
    max_height: float = 6.0
    max_tilt_angle: float = 1.2
    arena_xy: float = 10.0


class UavDynamicPursuitEnv(DirectRLEnv):
    cfg: UavDynamicPursuitEnvCfg

    def __init__(self, cfg: UavDynamicPursuitEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        N = self.num_envs
        K_total = cfg.num_obs_osc + cfg.num_obs_circ

        # ---- target state ----
        self._target_pos = torch.zeros(N, 3, device=self.device)
        self._target_vel = torch.zeros(N, 3, device=self.device)
        self._target_dir = torch.zeros(N, 3, device=self.device)
        self._target_speed = torch.zeros(N, device=self.device)
        self._target_dir_timer = torch.zeros(N, device=self.device)
        self._target_dir_period = torch.zeros(N, device=self.device)

        # ---- moving obstacles ----
        # Oscillating: pos = center + amp * sin(t * freq + phase)
        self._osc_center = torch.zeros(N, cfg.num_obs_osc, 3, device=self.device)
        self._osc_amp = torch.zeros(N, cfg.num_obs_osc, 3, device=self.device)
        self._osc_freq = torch.zeros(N, cfg.num_obs_osc, device=self.device)
        self._osc_phase = torch.zeros(N, cfg.num_obs_osc, device=self.device)

        # Circular: pos = center + r * [cos(t*w + phi), sin(t*w + phi), 0]
        self._circ_center = torch.zeros(N, cfg.num_obs_circ, 3, device=self.device)
        self._circ_radius = torch.zeros(N, cfg.num_obs_circ, device=self.device)
        self._circ_omega = torch.zeros(N, cfg.num_obs_circ, device=self.device)
        self._circ_phase = torch.zeros(N, cfg.num_obs_circ, device=self.device)

        self._num_obs = K_total
        self._obs_pos_cur = torch.zeros(N, K_total, 3, device=self.device)
        # World-frame current obstacle positions, updated each step in _pre_physics_step
        self._obs_pos_cur_w = torch.zeros(N, K_total, 3, device=self.device)

        # catch tracking
        self._catch_counter = torch.zeros(N, dtype=torch.int32, device=self.device)
        self._episode_success = torch.zeros(N, dtype=torch.bool, device=self.device)

        self._actions = torch.zeros(N, 4, device=self.device)
        self._thrust = torch.zeros(N, 1, 3, device=self.device)
        self._moment = torch.zeros(N, 1, 3, device=self.device)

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
        robot_mass = float(__import__("numpy").asarray(_mv)[0].sum())
        gravity = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (robot_mass * gravity).item()
        self._thrust_f[:, 0, 2] = self._robot_weight   # trimmed at hover, not switched off

        self._episode_sums = {
            k: torch.zeros(N, device=self.device)
            for k in ("pursuit", "obstacle", "total")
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
    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clone().clamp(-1.0, 1.0)
        # v6: T/W = 1 + 0.7992*a, so a = 0 is exact hover. The shipped map was
        # `thrust_to_weight * W * (a+1)/2`, which puts hover at a = +0.053 and hands a band of
        # [0, 1.9] -- a policy had to learn a non-zero trim before it could hold altitude.
        # The moment scale is PER-AXIS: one number matches roll and over-powers yaw 6x, because a
        # rotor stack's yaw torque goes as kappa (0.0059), not as the arm (0.0354).
        v6_wrench(self._actions, self._robot_weight, self._v6_moment_scale,
                  self._thrust, self._moment)

        # Advance target kinematics
        dt = self.step_dt
        self._target_pos += self._target_vel * dt
        # Bounce off arena walls
        for ax in range(3):
            lo = 0.5 if ax == 2 else -self.cfg.target_wall
            hi = (self.cfg.target_height + self.cfg.target_height_var) if ax == 2 else self.cfg.target_wall
            past_lo = self._target_pos[:, ax] < lo
            past_hi = self._target_pos[:, ax] > hi
            self._target_vel[:, ax] = torch.where(past_lo, torch.abs(self._target_vel[:, ax]),
                                      torch.where(past_hi, -torch.abs(self._target_vel[:, ax]),
                                                  self._target_vel[:, ax]))
            self._target_pos[:, ax] = self._target_pos[:, ax].clamp(lo, hi)

        # Direction changes
        self._target_dir_timer -= dt
        change = self._target_dir_timer <= 0
        if change.any():
            new_dir = torch.randn(self.num_envs, 3, device=self.device)
            new_dir[:, 2] = 0.0  # canonical planar target (cf/fm parity)
            new_dir = torch.nn.functional.normalize(new_dir, dim=1)
            new_speed = (torch.rand(self.num_envs, device=self.device)
                         * (self.cfg.target_speed_max - self.cfg.target_speed_min)
                         + self.cfg.target_speed_min)
            new_period = (torch.rand(self.num_envs, device=self.device)
                          * (self.cfg.target_dir_change_max_s - self.cfg.target_dir_change_min_s)
                          + self.cfg.target_dir_change_min_s)
            self._target_dir = torch.where(change.unsqueeze(1), new_dir, self._target_dir)
            self._target_speed = torch.where(change, new_speed, self._target_speed)
            self._target_vel = self._target_dir * self._target_speed.unsqueeze(1)
            self._target_dir_timer = torch.where(change, new_period, self._target_dir_timer)
            self._target_dir_period = torch.where(change, new_period, self._target_dir_period)

        # Update moving obstacle positions
        t = self.episode_length_buf.float() * self.step_dt
        K_o = self.cfg.num_obs_osc
        K_c = self.cfg.num_obs_circ

        # Oscillating
        sin_t = torch.sin(self._osc_freq * t.unsqueeze(1) + self._osc_phase)  # (N, K_o)
        osc_offset = self._osc_amp * sin_t.unsqueeze(-1)  # (N, K_o, 3)
        self._obs_pos_cur[:, :K_o] = self._osc_center + osc_offset

        # Circular
        th = self._circ_omega * t.unsqueeze(1) + self._circ_phase  # (N, K_c)
        circ_xy = torch.stack([torch.cos(th), torch.sin(th)], dim=-1) * self._circ_radius.unsqueeze(-1)
        self._obs_pos_cur[:, K_o:, :2] = self._circ_center[:, :, :2] + circ_xy
        self._obs_pos_cur[:, K_o:, 2] = self._circ_center[:, :, 2]

        # Add terrain origin
        origin = self._terrain.env_origins
        self._obs_pos_cur_w = self._obs_pos_cur + origin.unsqueeze(1)

    def _apply_action(self):
        # v6: first-order actuator lag, tau = 0.0649 s, matched to the reference airframe's rotors.
        # This runs once per PHYSICS step (240 Hz), which is what makes it a lag -- the same filter
        # in _pre_physics_step would run once per control step and be a zero-order hold instead.
        self._thrust_f += (1.0 - self._v6_lag) * (self._thrust - self._thrust_f)
        self._moment_f += (1.0 - self._v6_lag) * (self._moment - self._moment_f)
        self._robot.set_external_force_and_torque(self._thrust_f, self._moment_f,
                                                  body_ids=self._body_id)

    # ------------------------------------------------------------------
    def _moving_obs_sensor(self, pos_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """20D sensor + min_clearance."""
        rel = self._obs_pos_cur_w - pos_w.unsqueeze(1)  # (N, K, 3)
        dist = torch.linalg.norm(rel, dim=-1)            # (N, K)
        clr = dist - self.cfg.obs_radius

        _, idx = clr.sort(dim=1)
        top5 = idx[:, :5]
        top5_rel = rel.gather(1, top5.unsqueeze(-1).expand(-1, -1, 3))
        top5_clr = clr.gather(1, top5)

        top5_rel_n = (top5_rel / self.cfg.arena_scale).clamp(-1, 1)
        top5_clr_n = (top5_clr / self.cfg.max_clearance).clamp(0, 1)

        sensor = torch.cat([top5_rel_n.flatten(1), top5_clr_n], dim=1)  # (N, 20)
        min_clr = clr.min(dim=1).values

        return sensor, min_clr

    def _danger_signal(self, min_clr: torch.Tensor, pos_w: torch.Tensor) -> torch.Tensor:
        """6D danger: collision probability proxies for 6 nearest threats."""
        # All distances to obstacles + target
        obs_dist = torch.linalg.norm(self._obs_pos_cur_w - pos_w.unsqueeze(1), dim=-1)  # (N, K)
        target_w = self._target_pos + self._terrain.env_origins
        tgt_dist = torch.linalg.norm(target_w - pos_w, dim=1, keepdim=True)  # (N, 1)

        all_dists = torch.cat([obs_dist, tgt_dist], dim=1)  # (N, K+1)
        top6_dists, _ = all_dists.topk(6, dim=1, largest=False)  # (N, 6)

        # Convert to collision probability (soft exponential)
        danger = torch.exp(-top6_dists.clamp(min=0.01) * 2.0)  # (N, 6)
        return danger

    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        lin_vel = torch.as_tensor(self._robot.data.root_lin_vel_b)
        ang_vel = torch.as_tensor(self._robot.data.root_ang_vel_b)
        vel_w = torch.as_tensor(self._robot.data.root_lin_vel_w)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, yaw = euler_xyz_from_quat(quat)
        rpy = torch.stack([roll, pitch, yaw], dim=-1)
        pos_local = pos_w - self._terrain.env_origins

        # KIN (12D)
        kin = torch.cat([pos_local, lin_vel, rpy, ang_vel], dim=-1)

        # Target sensor (8D)
        target_w = self._target_pos + self._terrain.env_origins
        tgt_rel = target_w - pos_w
        tgt_dist = torch.linalg.norm(tgt_rel, dim=1, keepdim=True)
        tgt_rel_n = (tgt_rel / self.cfg.arena_scale).clamp(-1, 1)
        tgt_dist_n = (tgt_dist / self.cfg.arena_scale).clamp(0, 1)
        tgt_vel_n = (self._target_vel / self.cfg.max_speed).clamp(-1, 1)
        tgt_dir = torch.nn.functional.normalize(tgt_rel, dim=1)
        bearing = (vel_w * tgt_dir).sum(dim=1, keepdim=True).clamp(-1, 1) / self.cfg.max_speed
        target_obs = torch.cat([tgt_rel_n, tgt_dist_n, tgt_vel_n, bearing], dim=-1)  # 8D

        # Predicted target position in 1s (3D)
        pred_pos = self._target_pos + self._target_vel * 1.0
        pred_rel_n = ((pred_pos + self._terrain.env_origins - pos_w) / self.cfg.arena_scale).clamp(-1, 1)

        # Moving obstacle sensor (20D)
        obs_sensor, min_clr = self._moving_obs_sensor(pos_w)

        # Danger (6D)
        danger = self._danger_signal(min_clr, pos_w)

        # Flight state (6D)
        catch_prog = (self._catch_counter.float() / self.cfg.required_catch_steps).clamp(0, 1).unsqueeze(1)
        near_obs = (min_clr < 0.6).float().unsqueeze(1)
        speed = torch.linalg.norm(lin_vel, dim=1)
        speed_n = (speed / self.cfg.max_speed).clamp(0, 1).unsqueeze(1)
        tgt_dist_n2 = tgt_dist_n  # reuse
        vel_align_tgt = (vel_w * tgt_dir).sum(dim=1, keepdim=True).clamp(-1, 1) / self.cfg.max_speed
        ang_mag_n = (torch.linalg.norm(ang_vel, dim=1) / 5.0).clamp(0, 1).unsqueeze(1)
        flight = torch.cat([catch_prog, near_obs, speed_n, tgt_dist_n2, vel_align_tgt, ang_mag_n], dim=-1)

        obs = torch.cat([kin, target_obs, pred_rel_n, obs_sensor, danger, flight], dim=-1)  # 55D
        return {"policy": torch.nan_to_num(torch.clamp(obs, -10, 10))}

    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        vel_w = torch.as_tensor(self._robot.data.root_lin_vel_w)
        lin_vel = torch.as_tensor(self._robot.data.root_lin_vel_b)

        target_w = self._target_pos + self._terrain.env_origins
        tgt_rel = target_w - pos_w
        tgt_dist = torch.linalg.norm(tgt_rel, dim=1)

        # Pursuit reward
        pursuit_rew = self.cfg.pursuit_weight * (1.0 - torch.tanh(tgt_dist / 2.0)) * self.step_dt

        # Velocity alignment toward target
        tgt_dir = torch.nn.functional.normalize(tgt_rel, dim=1)
        vel_align = (vel_w * tgt_dir).sum(dim=1).clamp(-1, 1)
        vel_rew = self.cfg.vel_align_weight * vel_align * self.step_dt

        # Near-catch bonus
        near_catch = (tgt_dist < 1.5).float()
        near_rew = near_catch * self.cfg.near_catch_bonus_scale * self.step_dt

        # Catch tracking
        at_target = tgt_dist < self.cfg.catch_radius
        self._catch_counter = torch.where(at_target, self._catch_counter + 1, torch.zeros_like(self._catch_counter))
        just_caught = (self._catch_counter >= self.cfg.required_catch_steps) & ~self._episode_success
        self._episode_success = self._episode_success | just_caught
        catch_bonus = just_caught.float() * self.cfg.catch_bonus

        # Obstacle collision
        _, min_clr = self._moving_obs_sensor(pos_w)
        in_col = min_clr < self.cfg.collision_distance
        near = (min_clr < (self.cfg.collision_distance + 0.4)) & ~in_col
        col_pen = in_col.float() * self.cfg.collision_penalty
        near_pen = near.float() * self.cfg.near_penalty_scale * self.step_dt

        alive = self.cfg.alive_reward * self.step_dt

        total = pursuit_rew + vel_rew + near_rew + catch_bonus + col_pen + near_pen + alive
        total = torch.nan_to_num(torch.clamp(total, -200, 1000))

        self._episode_sums["pursuit"] += pursuit_rew + vel_rew + near_rew + catch_bonus
        self._episode_sums["obstacle"] += col_pen + near_pen
        self._episode_sums["total"] += total
        return total

    # ------------------------------------------------------------------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        pos_local = pos_w - self._terrain.env_origins
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, _ = euler_xyz_from_quat(quat)
        tilt = torch.sqrt(roll ** 2 + pitch ** 2)

        died = (
            (pos_w[:, 2] < self.cfg.min_height)
            | (pos_w[:, 2] > self.cfg.max_height)
            | (tilt > self.cfg.max_tilt_angle)
            | (torch.abs(pos_local[:, 0]) > self.cfg.arena_xy)
            | (torch.abs(pos_local[:, 1]) > self.cfg.arena_xy)
            | torch.any(torch.isnan(pos_w), dim=1)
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
        extras["Episode/success_rate"] = self._episode_success[env_ids].float().mean().item()
        self.extras["log"] = extras

        self._catch_counter[env_ids] = 0
        self._episode_success[env_ids] = False
        self._actions[env_ids] = 0.0

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        if len(env_ids) == self.num_envs:
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

        default_root = torch.as_tensor(self._robot.data.default_root_state)[env_ids].clone()
        default_root[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(default_root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids)
        joint_pos = torch.as_tensor(self._robot.data.default_joint_pos)[env_ids]
        joint_vel = torch.as_tensor(self._robot.data.default_joint_vel)[env_ids]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        n = len(env_ids)
        r = self.cfg.target_init_range

        # Randomise target
        tgt_xy = (torch.rand(n, 2, device=self.device) * 2 - 1) * r
        tgt_z = torch.rand(n, device=self.device) * self.cfg.target_height_var + self.cfg.target_height - self.cfg.target_height_var / 2
        self._target_pos[env_ids] = torch.cat([tgt_xy, tgt_z.unsqueeze(1)], dim=1)
        dirs = torch.randn(n, 3, device=self.device)
        dirs[:, 2] = 0.0  # canonical planar target (cf/fm parity)
        dirs = torch.nn.functional.normalize(dirs, dim=1)
        speeds = (torch.rand(n, device=self.device)
                  * (self.cfg.target_speed_max - self.cfg.target_speed_min)
                  + self.cfg.target_speed_min)
        self._target_vel[env_ids] = dirs * speeds.unsqueeze(1)
        self._target_dir[env_ids] = dirs
        self._target_speed[env_ids] = speeds
        periods = (torch.rand(n, device=self.device)
                   * (self.cfg.target_dir_change_max_s - self.cfg.target_dir_change_min_s)
                   + self.cfg.target_dir_change_min_s)
        self._target_dir_timer[env_ids] = periods
        self._target_dir_period[env_ids] = periods

        # Randomise oscillating obstacles
        K_o = self.cfg.num_obs_osc
        r_obs = self.cfg.obs_init_range
        osc_xy = (torch.rand(n, K_o, 2, device=self.device) * 2 - 1) * r_obs * 0.8
        osc_z = torch.rand(n, K_o, device=self.device) * 2.0 + 0.8
        self._osc_center[env_ids, :, :2] = osc_xy
        self._osc_center[env_ids, :, 2] = osc_z
        amp_xy = (torch.rand(n, K_o, device=self.device) * 1.5 + 0.5)
        amp_axis = torch.rand(n, K_o, device=self.device) > 0.5  # 0=x, 1=y
        self._osc_amp[env_ids, :, 0] = torch.where(amp_axis, torch.zeros_like(amp_xy), amp_xy)
        self._osc_amp[env_ids, :, 1] = torch.where(amp_axis, amp_xy, torch.zeros_like(amp_xy))
        self._osc_amp[env_ids, :, 2] = 0.0
        self._osc_freq[env_ids] = torch.rand(n, K_o, device=self.device) * 0.4 + 0.2
        self._osc_phase[env_ids] = torch.rand(n, K_o, device=self.device) * 2 * math.pi

        # Randomise circular obstacles
        K_c = self.cfg.num_obs_circ
        circ_xy = (torch.rand(n, K_c, 2, device=self.device) * 2 - 1) * r_obs * 0.7
        circ_z = torch.rand(n, K_c, device=self.device) * 2.0 + 0.8
        self._circ_center[env_ids, :, :2] = circ_xy
        self._circ_center[env_ids, :, 2] = circ_z
        self._circ_radius[env_ids] = torch.rand(n, K_c, device=self.device) * 1.5 + 0.5
        self._circ_omega[env_ids] = (torch.rand(n, K_c, device=self.device) * 0.4 + 0.2) * (
            torch.randint(0, 2, (n, K_c), device=self.device).float() * 2 - 1
        )
        self._circ_phase[env_ids] = torch.rand(n, K_c, device=self.device) * 2 * math.pi
