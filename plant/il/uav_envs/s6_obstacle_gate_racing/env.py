"""S6 — Obstacle Gate Racing environment.

Goal: pass 4 sequential gates while avoiding 15 static cylinders.
Obstacles modelled analytically (no USD geometry).

Observation (48D):
  KIN        (12D): pos(3) + lin_vel(3) + rpy(3) + ang_vel(3)
  gate       (22D): cur_rel_pos(3)+cur_dist(1)+cur_dir(3)+vel_align(1)+pass_zone(3)+size(2)
                  + next_rel_pos(3)+next_dist(1)+next_dir(3)
                  + progress(1)+time_norm(1)
  obs_sensor (14D): top-3 nearest — rel_pos_n(3)+clearance_n(1) each + min_clr(1)+near_flag(1)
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
class UavObstacleGateRacingEnvCfg(DirectRLEnvCfg):
    episode_length_s: float = 30.0
    decimation: int = 8
    observation_space: int = 48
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

    # gates (local frame, same as S4)
    gate_positions: list = [
        [1.2, 1.0, 0.5], [-1.5, 3.2, 0.5], [1.8, 5.8, 0.5], [-2.0, 8.5, 0.5],
    ]
    gate_width: float = 1.2
    gate_height: float = 1.2
    gate_thickness: float = 0.5

    # obstacles (reduced from 15 → 8 to ease initial learning alongside 4-gate course)
    num_obstacles: int = 8
    obs_xy_min: float = -3.0
    obs_xy_max: float = 5.0
    obs_z_center: float = 1.5
    obs_radius_min: float = 0.2
    obs_radius_max: float = 0.4
    # Keep-out radius (obstacle CENTRE to spawn / to any gate) enforced by rejection sampling
    # in _reset_idx -- the guard s5_obstacle_nav already has. 1.0 rather than S5's 0.8 because
    # S6's obstacle box [-3, 5]^2 contains the spawn (S5's [0.8, 7.5]^2 does not), so the margin
    # is the only thing holding obstacles off the drone: 1.0 - obs_radius_max(0.4) = 0.6 m of
    # SURFACE clearance, safely above the 0.5 m avoid-penalty threshold.
    obs_clear_margin: float = 1.0
    collision_distance: float = 0.15
    arena_scale: float = 12.0
    max_clearance: float = 8.0

    # reward
    gate_pass_reward: float = 50.0
    sequential_bonus: float = 30.0
    completion_bonus: float = 200.0
    collision_penalty: float = -10.0
    near_penalty_scale: float = -1.5
    distance_weight: float = 4.0
    vel_align_weight: float = 1.5
    alive_reward: float = 0.05
    crash_penalty: float = -30.0
    max_collisions: int = 3
    time_penalty: float = -0.01

    # termination
    min_height: float = 0.05
    max_tilt_angle: float = 1.2
    arena_xy: float = 8.0
    arena_z: float = 4.0


class UavObstacleGateRacingEnv(DirectRLEnv):
    cfg: UavObstacleGateRacingEnvCfg

    def __init__(self, cfg: UavObstacleGateRacingEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        N = self.num_envs
        K = cfg.num_obstacles
        G = len(cfg.gate_positions)

        self._gate_pos = torch.tensor(cfg.gate_positions, device=self.device, dtype=torch.float32)
        self._num_gates = G

        self._obs_pos = torch.zeros(N, K, 3, device=self.device)
        self._obs_radii = torch.zeros(N, K, device=self.device)

        self._cur_gate = torch.zeros(N, dtype=torch.long, device=self.device)
        self._gates_passed = torch.zeros(N, dtype=torch.long, device=self.device)
        self._prev_gate_dist = torch.full((N,), 15.0, device=self.device)
        self._episode_success = torch.zeros(N, dtype=torch.bool, device=self.device)
        self._prev_in_col = torch.zeros(N, dtype=torch.bool, device=self.device)
        self._col_count = torch.zeros(N, dtype=torch.int32, device=self.device)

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
            for k in ("gate", "obstacle", "total")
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

    def _apply_action(self):
        # v6: first-order actuator lag, tau = 0.0649 s, matched to the reference airframe's rotors.
        # This runs once per PHYSICS step (240 Hz), which is what makes it a lag -- the same filter
        # in _pre_physics_step would run once per control step and be a zero-order hold instead.
        self._thrust_f += (1.0 - self._v6_lag) * (self._thrust - self._thrust_f)
        self._moment_f += (1.0 - self._v6_lag) * (self._moment - self._moment_f)
        self._robot.set_external_force_and_torque(self._thrust_f, self._moment_f,
                                                  body_ids=self._body_id)

    # ------------------------------------------------------------------
    def _gate_sensor(self, pos_local: torch.Tensor, vel_w: torch.Tensor) -> torch.Tensor:
        """Compute 22D gate sensor."""
        N = self.num_envs
        G = self._num_gates

        # Current gate info (14D)
        cur_idx = self._cur_gate.clamp(0, G - 1)
        cur_gate_local = self._gate_pos[cur_idx]              # (N, 3)
        cur_rel = cur_gate_local - pos_local                   # (N, 3)
        cur_dist = torch.linalg.norm(cur_rel, dim=1, keepdim=True)   # (N, 1)
        cur_dir = torch.nn.functional.normalize(cur_rel, dim=1)        # (N, 3)
        vel_align = (vel_w * cur_dir).sum(dim=1, keepdim=True).clamp(-1, 1) / 4.0  # (N, 1)

        # entry approach zone: point 1m before gate
        pass_zone = (cur_gate_local - cur_dir * 1.0)          # (N, 3)
        pz_rel = (pass_zone - pos_local) / self.cfg.arena_scale
        size_hint = torch.tensor([self.cfg.gate_width, self.cfg.gate_height],
                                  device=self.device).unsqueeze(0).expand(N, -1) / 2.0  # (N, 2)

        cur_rel_n = (cur_rel / self.cfg.arena_scale).clamp(-1, 1)
        cur_dist_n = (cur_dist / self.cfg.arena_scale).clamp(0, 1)
        pz_rel_n = pz_rel.clamp(-1, 1)

        # Next gate info (7D)
        next_idx = (cur_idx + 1).clamp(0, G - 1)
        next_gate_local = self._gate_pos[next_idx]
        next_rel = next_gate_local - pos_local
        next_dist = torch.linalg.norm(next_rel, dim=1, keepdim=True)
        next_dir = torch.nn.functional.normalize(next_rel, dim=1)
        next_rel_n = (next_rel / self.cfg.arena_scale).clamp(-1, 1)
        next_dist_n = (next_dist / self.cfg.arena_scale).clamp(0, 1)

        # Progress and time (2D)
        progress = (self._gates_passed.float() / G).unsqueeze(1)
        t_norm = (self.episode_length_buf.float() / self.max_episode_length).unsqueeze(1)

        gate_sensor = torch.cat([
            cur_rel_n, cur_dist_n, cur_dir, vel_align, pz_rel_n, size_hint,  # 3+1+3+1+3+2 = 13
            next_rel_n, next_dist_n, next_dir,                                # 3+1+3 = 7
            progress, t_norm,                                                   # 2
        ], dim=-1)  # (N, 22)
        return gate_sensor

    def _obstacle_sensor(self, pos_local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (14D sensor, min_clearance, near_flag)."""
        diff = self._obs_pos[:, :, :2] - pos_local[:, :2].unsqueeze(1)
        h_dist = torch.linalg.norm(diff, dim=-1)
        clearance = h_dist - self._obs_radii

        rel_pos = self._obs_pos - pos_local.unsqueeze(1)
        _, idx = clearance.sort(dim=1)
        top3 = idx[:, :3]

        top3_rel = rel_pos.gather(1, top3.unsqueeze(-1).expand(-1, -1, 3))
        top3_clr = clearance.gather(1, top3)

        scale = self.cfg.arena_scale
        top3_rel_n = (top3_rel / scale).clamp(-1, 1)
        top3_clr_n = (top3_clr / self.cfg.max_clearance).clamp(0, 1)

        min_clr = clearance.min(dim=1).values
        min_clr_n = (min_clr / self.cfg.max_clearance).clamp(0, 1)
        near_flag = (min_clr < (self.cfg.collision_distance + 0.5)).float()

        # 14D: 3 obstacles × (3+1) = 12 + min_clr_n(1) + near_flag(1)
        sensor = torch.cat([
            top3_rel_n.flatten(1), top3_clr_n,   # 12D
            min_clr_n.unsqueeze(1), near_flag.unsqueeze(1),  # 2D
        ], dim=-1)  # (N, 14)
        return sensor, min_clr, near_flag

    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        lin_vel = torch.as_tensor(self._robot.data.root_lin_vel_b)
        ang_vel = torch.as_tensor(self._robot.data.root_ang_vel_b)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, yaw = euler_xyz_from_quat(quat)
        rpy = torch.stack([roll, pitch, yaw], dim=-1)
        vel_w = torch.as_tensor(self._robot.data.root_lin_vel_w)

        pos_local = pos_w - self._terrain.env_origins

        kin = torch.cat([pos_local, lin_vel, rpy, ang_vel], dim=-1)  # 12D
        gate_obs = self._gate_sensor(pos_local, vel_w)                # 22D
        obs_obs, _, _ = self._obstacle_sensor(pos_local)              # 14D

        obs = torch.cat([kin, gate_obs, obs_obs], dim=-1)  # 48D
        return {"policy": torch.nan_to_num(torch.clamp(obs, -10, 10))}

    # ------------------------------------------------------------------
    def _check_gate_pass(self, pos_local: torch.Tensor) -> torch.Tensor:
        """Returns bool tensor: which envs just passed their current gate."""
        cur_idx = self._cur_gate.clamp(0, self._num_gates - 1)
        gate_p = self._gate_pos[cur_idx]  # (N, 3)

        diff = pos_local - gate_p
        x_in = torch.abs(diff[:, 0]) < (self.cfg.gate_width / 2.0)
        y_in = torch.abs(diff[:, 1]) < (self.cfg.gate_thickness / 2.0 + 0.3)
        z_in = torch.abs(diff[:, 2]) < (self.cfg.gate_height / 2.0)
        # v5 campaign fix (2026-07-08): the y/thickness containment was computed but
        # dropped (x_in & z_in), letting any env "pass" a gate from arbitrary Y as
        # long as it lined up in x/z. Require all three axes like gpb/cf/fm.
        return x_in & y_in & z_in

    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        vel_w = torch.as_tensor(self._robot.data.root_lin_vel_w)
        pos_local = pos_w - self._terrain.env_origins
        lin_vel = torch.as_tensor(self._robot.data.root_lin_vel_b)

        # Gate distance reward
        cur_gate_local = self._gate_pos[self._cur_gate.clamp(0, self._num_gates - 1)]
        gate_rel = cur_gate_local - pos_local
        gate_dist = torch.linalg.norm(gate_rel, dim=1)
        dist_rew = self.cfg.distance_weight * (1.0 - torch.tanh(gate_dist / 2.0)) * self.step_dt

        gate_dir = torch.nn.functional.normalize(gate_rel, dim=1)
        vel_align = (vel_w * gate_dir).sum(dim=1).clamp(-1, 1)
        vel_rew = self.cfg.vel_align_weight * vel_align * self.step_dt

        # Gate passing
        passed = self._check_gate_pass(pos_local)
        still_racing = self._cur_gate < self._num_gates
        passed = passed & still_racing

        seq_bonus = self.cfg.sequential_bonus * (self._gates_passed.float() / self._num_gates)
        gate_rew = passed.float() * (self.cfg.gate_pass_reward + seq_bonus)
        self._gates_passed = torch.where(passed, self._gates_passed + 1, self._gates_passed)
        self._cur_gate = torch.where(passed, self._cur_gate + 1, self._cur_gate)

        just_done = (self._gates_passed >= self._num_gates) & ~self._episode_success
        self._episode_success = self._episode_success | just_done
        comp_rew = just_done.float() * self.cfg.completion_bonus

        # Obstacle collision — one-shot penalty (episode terminates, see _get_dones)
        _, min_clr, _ = self._obstacle_sensor(pos_local)
        in_col = min_clr < self.cfg.collision_distance
        new_col = in_col & ~self._prev_in_col
        near = (min_clr < (self.cfg.collision_distance + 0.4)) & ~in_col
        col_pen = new_col.float() * self.cfg.collision_penalty
        near_pen = near.float() * self.cfg.near_penalty_scale * self.step_dt
        self._col_count = self._col_count + new_col.int()
        self._prev_in_col = in_col

        alive = self.cfg.alive_reward * self.step_dt
        time_pen = self.cfg.time_penalty * self.step_dt

        total = dist_rew + vel_rew + gate_rew + comp_rew + col_pen + near_pen + alive + time_pen
        total = torch.nan_to_num(torch.clamp(total, -200, 1000))

        self._episode_sums["gate"] += gate_rew + comp_rew + dist_rew + vel_rew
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
            | (tilt > self.cfg.max_tilt_angle)
            | (torch.abs(pos_local[:, 0]) > self.cfg.arena_xy)
            | (pos_local[:, 1] < -3.0) | (pos_local[:, 1] > 12.0)
            | (pos_w[:, 2] > self.cfg.arena_z)
            | (self._col_count >= self.cfg.max_collisions)   # terminate after max_collisions contacts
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
        extras["Episode/gates_passed"] = self._gates_passed[env_ids].float().mean().item()
        self.extras["log"] = extras

        self._cur_gate[env_ids] = 0
        self._gates_passed[env_ids] = 0
        self._prev_gate_dist[env_ids] = 15.0
        self._episode_success[env_ids] = False
        self._prev_in_col[env_ids] = False
        self._col_count[env_ids] = 0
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

        # Randomise obstacles
        n = len(env_ids)
        K = self.cfg.num_obstacles
        r_lo, r_hi = self.cfg.obs_xy_min, self.cfg.obs_xy_max
        xy = torch.rand(n, K, 2, device=self.device) * (r_hi - r_lo) + r_lo
        # Rejection-resample any centre inside the keep-out around the spawn or any gate --
        # the same guard s5_obstacle_nav already applies ("matching the gpb/cf convention").
        # Without it, obstacles land ON the spawn: measured over 256 envs at num_obstacles=15,
        # 37% of episodes began with clearance < 0.5 m (paying the -2.0/step avoid penalty from
        # step 0), 12.5% began already inside collision range, and 5.1% spawned INSIDE an
        # obstacle. With max_collisions=3 that makes death unavoidable in a large fraction of
        # episodes, and PPO duly learned to suicide at 7 steps. Vectorised, bounded iterations.
        margin = self.cfg.obs_clear_margin
        keepout = torch.cat(
            [torch.zeros(1, 2, device=self.device),          # spawn, local frame
             self._gate_pos[:, :2]],                          # every gate
            dim=0,
        )                                                     # (1 + G, 2)
        for _ in range(50):
            # (n, K, 1+G) -> nearest keep-out centre per obstacle
            dist = torch.norm(xy.unsqueeze(2) - keepout.view(1, 1, -1, 2), dim=-1)
            bad = (dist < margin).any(dim=-1)                  # (n, K)
            if not bool(bad.any()):
                break
            fresh = torch.rand(n, K, 2, device=self.device) * (r_hi - r_lo) + r_lo
            xy = torch.where(bad.unsqueeze(-1), fresh, xy)
        self._obs_pos[env_ids, :, :2] = xy
        self._obs_pos[env_ids, :, 2] = self.cfg.obs_z_center
        r_lo2, r_hi2 = self.cfg.obs_radius_min, self.cfg.obs_radius_max
        self._obs_radii[env_ids] = torch.rand(n, K, device=self.device) * (r_hi2 - r_lo2) + r_lo2
