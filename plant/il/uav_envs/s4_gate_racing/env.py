"""S4 — Gate Racing environment.

Goal: fly through 4 gates in sequence as fast as possible.
Observation (36D): KIN(12) + gate_info(24)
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


@configclass
class UavGateRacingEnvCfg(DirectRLEnvCfg):
    episode_length_s: float = 20.0
    decimation: int = 8
    observation_space: int = 36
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
        num_envs=4096, env_spacing=20.0, replicate_physics=True,
    )
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    thrust_to_weight: float = 1.9
    moment_scale: float = 0.01

    gate_positions: list = [
        [1.2, 1.0, 0.5], [-1.5, 3.2, 0.5], [1.8, 5.8, 0.5], [-2.0, 8.5, 0.5],
    ]
    gate_width: float = 1.2
    gate_height: float = 1.2
    gate_thickness: float = 0.5

    # Reward weights (redesigned 2026-04-14: S1-style dense shaping + dt-scaled penalties)
    distance_weight: float = 5.0
    velocity_alignment_scale: float = 2.0
    tilt_pen_weight: float = -0.1
    ang_pen_weight: float = -0.01
    gate_pass_reward: float = 50.0
    sequential_bonus: float = 30.0
    completion_bonus: float = 200.0
    collision_penalty: float = -30.0
    time_penalty: float = -0.02
    alive_reward: float = 0.1

    min_height: float = 0.05
    max_tilt_angle: float = 1.2
    arena_size_x: float = 6.0
    y_min: float = -2.0
    y_max: float = 12.0
    arena_size_z: float = 3.0
    max_velocity: float = 5.0
    max_angular_velocity: float = 10.0


class UavGateRacingEnv(DirectRLEnv):
    cfg: UavGateRacingEnvCfg

    def __init__(self, cfg: UavGateRacingEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._gate_positions = torch.tensor(cfg.gate_positions, device=self.device, dtype=torch.float32)
        self._num_gates = len(cfg.gate_positions)

        self._current_target_gate = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._gates_passed = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._gates_passed_flags = torch.zeros(self.num_envs, self._num_gates, dtype=torch.bool, device=self.device)
        self._prev_distance_to_gate = torch.full((self.num_envs,), 10.0, device=self.device)
        self._episode_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._actions = torch.zeros(self.num_envs, 4, device=self.device)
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
        robot_mass = float(__import__("numpy").asarray(_mv)[0].sum())
        gravity = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (robot_mass * gravity).item()
        self._thrust_f[:, 0, 2] = self._robot_weight   # trimmed at hover, not switched off

        self._episode_sums = {
            k: torch.zeros(self.num_envs, device=self.device)
            for k in ("distance", "gate_pass", "total")
        }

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

    def _get_observations(self) -> dict:
        pos = torch.as_tensor(self._robot.data.root_pos_w) - self._terrain.env_origins
        vel = torch.as_tensor(self._robot.data.root_lin_vel_w)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        ang_vel = torch.as_tensor(self._robot.data.root_ang_vel_w)
        roll, pitch, yaw = euler_xyz_from_quat(quat)

        # base KIN (12)
        pos_norm = torch.stack([
            torch.clamp(pos[:, 0] / self.cfg.arena_size_x, -1, 1),
            torch.clamp(pos[:, 1] / self.cfg.y_max, -1, 1),
            torch.clamp(pos[:, 2] / self.cfg.arena_size_z, 0, 1),
        ], dim=-1)
        rpy_norm = torch.stack([roll / math.pi, pitch / math.pi, yaw / math.pi], dim=-1).clamp(-1, 1)
        vel_norm = (vel / self.cfg.max_velocity).clamp(-1, 1)
        ang_vel_norm = (ang_vel / self.cfg.max_angular_velocity).clamp(-1, 1)
        base_obs = torch.cat([pos_norm, rpy_norm, vel_norm, ang_vel_norm], dim=-1)

        # gate info (24)
        gate_info = torch.zeros(self.num_envs, 24, device=self.device)
        max_dist = 12.0
        target_idx = self._current_target_gate.clamp(0, self._num_gates - 1)
        target_pos = self._gate_positions[target_idx]
        active = self._current_target_gate < self._num_gates

        rel_pos = target_pos - pos
        distance = torch.linalg.norm(rel_pos, dim=1)
        safe_dist = distance.clamp(min=0.1)
        direction = rel_pos / safe_dist.unsqueeze(1)

        gate_info[:, 0:3] = torch.where(active.unsqueeze(1), (rel_pos / max_dist).clamp(-1, 1), torch.zeros_like(rel_pos))
        gate_info[:, 3] = torch.where(active, (distance / max_dist).clamp(0, 1), torch.zeros_like(distance))
        gate_info[:, 4:7] = torch.where(active.unsqueeze(1) & (distance > 0.1).unsqueeze(1), direction, torch.zeros_like(direction))

        vel_mag = torch.linalg.norm(vel, dim=1)
        vel_dir = vel / vel_mag.clamp(min=0.1).unsqueeze(1)
        alignment = (vel_dir * direction).sum(dim=1)
        gate_info[:, 7] = torch.where(active & (vel_mag > 0.1), alignment.clamp(-1, 1), torch.zeros_like(alignment))
        gate_info[:, 8] = self._current_target_gate.float() / self._num_gates
        gate_info[:, 9] = self._gates_passed.float() / self._num_gates
        gate_info[:, 10] = (active & (distance < 2.0)).float()
        gate_info[:, 11] = (active & (distance < 1.0)).float()
        gate_info[:, 12] = ((self.max_episode_length - self.episode_length_buf).float() / self.max_episode_length).clamp(0, 1)
        gate_info[:, 13] = torch.where(active, ((target_pos[:, 1] - pos[:, 1]) / max_dist).clamp(-1, 1), torch.zeros(self.num_envs, device=self.device))
        gate_info[:, 14] = ((0.5 - pos[:, 2]) / 2.0).clamp(-1, 1)
        gate_info[:, 15] = (vel_mag / self.cfg.max_velocity).clamp(0, 1)

        next_idx = (self._current_target_gate + 1).clamp(0, self._num_gates - 1)
        has_next = (self._current_target_gate + 1) < self._num_gates
        next_rel = self._gate_positions[next_idx] - pos
        gate_info[:, 16:19] = torch.where(has_next.unsqueeze(1), (next_rel / max_dist).clamp(-1, 1), torch.zeros_like(next_rel))
        gate_info[:, 19] = (pos[:, 1] / self._gate_positions[-1, 1]).clamp(-0.5, 1.5)

        tilt = torch.sqrt(roll**2 + pitch**2)
        gate_info[:, 20] = (1.0 - tilt / math.pi).clamp(0, 1)
        gate_info[:, 21] = (vel[:, 2] / 3.0).clamp(-1, 1)
        gate_info[:, 22] = (torch.linalg.norm(ang_vel, dim=1) / self.cfg.max_angular_velocity).clamp(0, 1)
        gate_info[:, 23] = torch.where(active, (torch.linalg.norm(rel_pos[:, :2], dim=1) / max_dist).clamp(0, 1), torch.zeros(self.num_envs, device=self.device))

        obs = torch.cat([base_obs, gate_info], dim=-1)
        return {"policy": torch.nan_to_num(obs.clamp(-10, 10))}

    def _check_gate_passing(self, pos: torch.Tensor) -> torch.Tensor:
        reward = torch.zeros(self.num_envs, device=self.device)
        active = self._current_target_gate < self._num_gates
        if not active.any():
            return reward

        target_idx = self._current_target_gate.clamp(0, self._num_gates - 1)
        gate_pos = self._gate_positions[target_idx]

        x_in = torch.abs(pos[:, 0] - gate_pos[:, 0]) < (self.cfg.gate_width / 2.0)
        y_in = torch.abs(pos[:, 1] - gate_pos[:, 1]) < (self.cfg.gate_thickness / 2.0)
        z_in = torch.abs(pos[:, 2] - gate_pos[:, 2]) < (self.cfg.gate_height / 2.0)

        arange = torch.arange(self.num_envs, device=self.device)
        already_passed = self._gates_passed_flags[arange, target_idx]
        passed = active & x_in & y_in & z_in & ~already_passed

        if passed.any():
            ids = torch.where(passed)[0]
            self._gates_passed_flags[ids, target_idx[ids]] = True
            reward[ids] += self.cfg.gate_pass_reward + self.cfg.sequential_bonus
            self._current_target_gate[ids] += 1
            self._gates_passed[ids] += 1

            # update distance tracking for next gate
            still_active = self._current_target_gate[ids] < self._num_gates
            if still_active.any():
                next_ids = ids[still_active]
                nidx = self._current_target_gate[next_ids].clamp(0, self._num_gates - 1)
                self._prev_distance_to_gate[next_ids] = torch.linalg.norm(self._gate_positions[nidx] - pos[next_ids], dim=1)

            completed = self._gates_passed[ids] >= self._num_gates
            if completed.any():
                reward[ids[completed]] += self.cfg.completion_bonus
                self._episode_success[ids[completed]] = True

        return reward

    def _get_rewards(self) -> torch.Tensor:
        pos = torch.as_tensor(self._robot.data.root_pos_w) - self._terrain.env_origins
        vel = torch.as_tensor(self._robot.data.root_lin_vel_w)
        ang_vel = torch.as_tensor(self._robot.data.root_ang_vel_w)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, _ = euler_xyz_from_quat(quat)

        active = self._current_target_gate < self._num_gates
        target_idx = self._current_target_gate.clamp(0, self._num_gates - 1)
        target_pos = self._gate_positions[target_idx]
        rel_pos = target_pos - pos
        distance = torch.linalg.norm(rel_pos, dim=1).clamp(0.1, 20.0)

        # S1-style absolute distance shaping (dt-scaled, tanh-smoothed)
        dist_rew = torch.where(
            active,
            self.cfg.distance_weight * (1.0 - torch.tanh(distance / 2.0)) * self.step_dt,
            torch.zeros_like(distance),
        )
        self._prev_distance_to_gate = torch.where(active, distance, self._prev_distance_to_gate)

        # velocity alignment (dt-scaled)
        vel_mag = torch.linalg.norm(vel, dim=1)
        direction = rel_pos / distance.clamp(min=0.1).unsqueeze(1)
        vel_dir = vel / vel_mag.clamp(min=0.1).unsqueeze(1)
        align = (direction * vel_dir).sum(dim=1).clamp(-1, 1)
        vel_rew = torch.where(
            active & (vel_mag > 0.1),
            align * self.cfg.velocity_alignment_scale * self.step_dt,
            torch.zeros_like(align),
        )

        # gate passing (one-time bonuses)
        gate_rew = self._check_gate_passing(pos)

        # stability penalties (dt-scaled, squared for smoothness)
        tilt_pen = self.cfg.tilt_pen_weight * (roll ** 2 + pitch ** 2) * self.step_dt
        ang_pen = self.cfg.ang_pen_weight * torch.sum(ang_vel ** 2, dim=1) * self.step_dt

        total = (
            dist_rew + vel_rew + gate_rew + tilt_pen + ang_pen
            + self.cfg.time_penalty * self.step_dt
            + self.cfg.alive_reward * self.step_dt
        )
        total = torch.nan_to_num(total.clamp(-100, 300))

        self._episode_sums["distance"] += dist_rew
        self._episode_sums["gate_pass"] += gate_rew
        self._episode_sums["total"] += total
        return total

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.as_tensor(self._robot.data.root_pos_w) - self._terrain.env_origins
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, _ = euler_xyz_from_quat(quat)
        tilt = torch.sqrt(roll**2 + pitch**2)

        terminated = (self._gates_passed >= self._num_gates) | (pos[:, 2] < self.cfg.min_height)
        truncated = (
            (torch.abs(pos[:, 0]) > self.cfg.arena_size_x)
            | (pos[:, 1] < self.cfg.y_min) | (pos[:, 1] > self.cfg.y_max)
            | (pos[:, 2] > self.cfg.arena_size_z) | (tilt > self.cfg.max_tilt_angle)
            | torch.any(torch.isnan(torch.as_tensor(self._robot.data.root_pos_w)), dim=1)
        )
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated | timeout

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

        self._episode_success[env_ids] = False
        self._current_target_gate[env_ids] = 0
        self._gates_passed[env_ids] = 0
        self._gates_passed_flags[env_ids] = False
        self._actions[env_ids] = 0.0

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        default_root = torch.as_tensor(self._robot.data.default_root_state)[env_ids].clone()
        start = torch.tensor([0.0, 0.0, 0.5], device=self.device)
        default_root[:, :3] = start + self._terrain.env_origins[env_ids]
        default_root[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)  # IL6: xyzw identity
        default_root[:, 7:13] = 0.0

        self._robot.write_root_pose_to_sim(default_root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(
            torch.as_tensor(self._robot.data.default_joint_pos)[env_ids],
            torch.as_tensor(self._robot.data.default_joint_vel)[env_ids], None, env_ids,
        )
        self._prev_distance_to_gate[env_ids] = torch.linalg.norm(start - self._gate_positions[0])
