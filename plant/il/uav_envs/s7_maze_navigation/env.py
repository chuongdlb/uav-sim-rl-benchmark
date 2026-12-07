"""S7 — 3D Maze Navigation environment.

Goal: reach 5 sequential checkpoints through a field of 28 obstacles (3 types
for 3D spatial reasoning). Obstacles are modelled analytically.

Obstacle types:
  - 12 tall columns:  radius 0.3 m, z = 0 – 4 m
  - 8 low stumps:     radius 0.4 m, z = 0 – 1.2 m
  - 8 hanging bars:   radius 0.2 m, z = 2.5 – 4.5 m (drone must fly below)

Observation (50D):
  KIN         (12D): pos(3) + lin_vel(3) + rpy(3) + ang_vel(3)
  checkpoint  ( 6D): rel_pos_n(3) + dist_n(1) + cp_progress(1) + time_n(1)
  obs_sensor  (20D): top-5 nearest — rel_pos_n(3) + clearance_n(1) each
  flight_state(12D): speed_n(1) + ang_mag_n(1) + clearances×8dirs(8) + near_obs(1) + near_cp(1)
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
class UavMazeNavigationEnvCfg(DirectRLEnvCfg):
    episode_length_s: float = 35.0
    decimation: int = 8
    observation_space: int = 50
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

    # 5 checkpoints in local frame (spread through maze)
    checkpoint_positions: list = [
        [2.0, 2.5, 1.5],
        [-1.5, 4.5, 2.0],
        [2.5, 6.5, 1.0],
        [-1.0, 8.5, 2.5],
        [1.5, 10.5, 1.5],
    ]
    checkpoint_radius: float = 0.6

    # obstacles
    num_tall: int = 12      # tall columns z=[0, 4]
    num_stumps: int = 8     # low stumps z=[0, 1.2]
    num_hanging: int = 8    # hanging bars z=[2.5, 4.5]
    obs_xy_min: float = -2.0
    obs_xy_max: float = 5.0
    tall_radius: float = 0.3
    stump_radius: float = 0.4
    hanging_radius: float = 0.2
    collision_distance: float = 0.15
    arena_scale: float = 12.0
    max_clearance: float = 8.0

    # reward
    checkpoint_reward: float = 30.0
    completion_bonus: float = 100.0
    collision_penalty: float = -50.0
    near_penalty_scale: float = -1.0
    distance_weight: float = 3.0
    alive_reward: float = 0.03
    crash_penalty: float = -30.0

    # termination
    min_height: float = 0.1
    max_height: float = 5.5
    max_tilt_angle: float = 1.2
    arena_xy: float = 7.0


class UavMazeNavigationEnv(DirectRLEnv):
    cfg: UavMazeNavigationEnvCfg

    def __init__(self, cfg: UavMazeNavigationEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        N = self.num_envs
        K_total = cfg.num_tall + cfg.num_stumps + cfg.num_hanging
        C = len(cfg.checkpoint_positions)

        # obstacle arrays: (N, K, 3) pos, (N, K) radius, (N, K, 2) z-range
        self._obs_pos = torch.zeros(N, K_total, 3, device=self.device)
        self._obs_radii = torch.zeros(N, K_total, device=self.device)
        self._obs_z_range = torch.zeros(N, K_total, 2, device=self.device)  # [z_lo, z_hi]
        self._num_obs = K_total

        # checkpoints
        self._cp_positions = torch.tensor(cfg.checkpoint_positions, device=self.device, dtype=torch.float32)
        self._num_checkpoints = C
        self._cur_cp = torch.zeros(N, dtype=torch.long, device=self.device)
        self._cp_reached = torch.zeros(N, C, dtype=torch.bool, device=self.device)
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
            for k in ("checkpoint", "obstacle", "total")
        }

        # Precompute directional offsets for 8-direction clearance scan (horizontal)
        angles = torch.linspace(0, 2 * math.pi, 9, device=self.device)[:-1]
        self._dir8_xy = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # (8, 2)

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
    def _obstacle_clearance_3d(self, pos_local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 3D clearance considering obstacle z-ranges.

        Returns:
            sensor: (N, 20) top-5 obstacles × (rel_pos_n 3D + clearance_n 1D)
            min_clearance: (N,) minimum 3D clearance to any obstacle
        """
        drone_z = pos_local[:, 2].unsqueeze(1)  # (N, 1)
        obs_z_lo = self._obs_z_range[:, :, 0]   # (N, K)
        obs_z_hi = self._obs_z_range[:, :, 1]   # (N, K)

        # Vertical clearance: 0 if within z-range, else gap to nearest end
        z_overlap = (drone_z >= obs_z_lo) & (drone_z <= obs_z_hi)  # (N, K)
        z_clr = torch.where(
            z_overlap,
            torch.zeros_like(obs_z_lo),
            torch.min(torch.abs(drone_z - obs_z_lo), torch.abs(drone_z - obs_z_hi)),
        )  # (N, K)

        # Horizontal clearance
        diff_xy = self._obs_pos[:, :, :2] - pos_local[:, :2].unsqueeze(1)
        h_dist = torch.linalg.norm(diff_xy, dim=-1)
        h_clr = h_dist - self._obs_radii

        # 3D clearance: if vertically clear, obstacle doesn't matter; else horizontal clearance
        # Combined: effective clearance = h_clr + large_val * (z_clr > 0.5)
        vert_safe = z_clr > 0.5
        eff_clr = torch.where(vert_safe, torch.full_like(h_clr, 10.0), h_clr)

        # Relative positions
        rel_pos = self._obs_pos - pos_local.unsqueeze(1)  # (N, K, 3)
        _, idx = eff_clr.sort(dim=1)
        top5 = idx[:, :5]

        top5_rel = rel_pos.gather(1, top5.unsqueeze(-1).expand(-1, -1, 3))
        top5_clr = eff_clr.gather(1, top5)

        scale = self.cfg.arena_scale
        top5_rel_n = (top5_rel / scale).clamp(-1, 1)
        top5_clr_n = (top5_clr / self.cfg.max_clearance).clamp(0, 1)

        sensor = torch.cat([top5_rel_n.flatten(1), top5_clr_n], dim=1)  # (N, 20)
        min_clr = eff_clr.min(dim=1).values

        return sensor, min_clr

    def _directional_clearance(self, pos_local: torch.Tensor) -> torch.Tensor:
        """8 directional clearance values in horizontal plane (N, 8)."""
        drone_xy = pos_local[:, :2]  # (N, 2)
        dirs = self._dir8_xy  # (8, 2)

        # For each direction, compute nearest obstacle surface distance
        # Simplified: project obstacle centers onto each ray, compute clearance
        obs_xy = self._obs_pos[:, :, :2]  # (N, K, 2)
        diff = obs_xy - drone_xy.unsqueeze(1)  # (N, K, 2)

        clearances = []
        for d in range(8):
            dir_vec = dirs[d].unsqueeze(0).unsqueeze(0)  # (1, 1, 2)
            proj = (diff * dir_vec).sum(dim=-1)  # (N, K)  dot product
            lateral = torch.linalg.norm(diff - proj.unsqueeze(-1) * dir_vec, dim=-1)  # (N, K)
            # Obstacles in front (proj > 0) and laterally within radius
            in_cone = (proj > 0) & (lateral < (self._obs_radii + 0.1))
            # Clearance = projection distance - radius
            ray_clr = torch.where(in_cone, proj - self._obs_radii, torch.full_like(proj, 10.0))
            min_ray_clr = ray_clr.min(dim=1).values  # (N,)
            clearances.append(min_ray_clr)

        clr8 = torch.stack(clearances, dim=1)  # (N, 8)
        return (clr8 / self.cfg.max_clearance).clamp(0, 1)

    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        lin_vel = torch.as_tensor(self._robot.data.root_lin_vel_b)
        ang_vel = torch.as_tensor(self._robot.data.root_ang_vel_b)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, yaw = euler_xyz_from_quat(quat)
        rpy = torch.stack([roll, pitch, yaw], dim=-1)

        pos_local = pos_w - self._terrain.env_origins

        # KIN (12D)
        kin = torch.cat([pos_local, lin_vel, rpy, ang_vel], dim=-1)

        # Checkpoint sensor (6D)
        cur_cp = self._cur_cp.clamp(0, self._num_checkpoints - 1)
        cp_pos = self._cp_positions[cur_cp]  # (N, 3)
        cp_rel = cp_pos - pos_local
        cp_dist = torch.linalg.norm(cp_rel, dim=1, keepdim=True)
        cp_rel_n = (cp_rel / self.cfg.arena_scale).clamp(-1, 1)
        cp_dist_n = (cp_dist / self.cfg.arena_scale).clamp(0, 1)
        progress = (self._cur_cp.float() / self._num_checkpoints).unsqueeze(1)
        t_norm = (self.episode_length_buf.float() / self.max_episode_length).unsqueeze(1)
        cp_obs = torch.cat([cp_rel_n, cp_dist_n, progress, t_norm], dim=-1)  # 6D

        # Obstacle sensor (20D)
        obs_sensor, min_clr = self._obstacle_clearance_3d(pos_local)

        # Flight state (12D)
        speed = torch.linalg.norm(lin_vel, dim=1)
        ang_mag = torch.linalg.norm(ang_vel, dim=1)
        dir8_clr = self._directional_clearance(pos_local)  # (N, 8)
        near_obs = (min_clr < 0.5).float().unsqueeze(1)
        near_cp = (cp_dist.squeeze(1) < 1.0).float().unsqueeze(1)
        flight = torch.cat([
            (speed / 4.0).clamp(0, 1).unsqueeze(1),
            (ang_mag / 5.0).clamp(0, 1).unsqueeze(1),
            dir8_clr,
            near_obs,
            near_cp,
        ], dim=-1)  # 12D

        obs = torch.cat([kin, cp_obs, obs_sensor, flight], dim=-1)  # 50D
        return {"policy": torch.nan_to_num(torch.clamp(obs, -10, 10))}

    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        pos_local = pos_w - self._terrain.env_origins
        lin_vel = torch.as_tensor(self._robot.data.root_lin_vel_b)

        # Current checkpoint
        cur_cp = self._cur_cp.clamp(0, self._num_checkpoints - 1)
        cp_pos = self._cp_positions[cur_cp]
        cp_dist = torch.linalg.norm(cp_pos - pos_local, dim=1)

        dist_rew = self.cfg.distance_weight * (1.0 - torch.tanh(cp_dist / 2.0)) * self.step_dt

        # Checkpoint reaching
        at_cp = cp_dist < self.cfg.checkpoint_radius
        still_racing = self._cur_cp < self._num_checkpoints
        just_reached = at_cp & still_racing & ~self._cp_reached[
            torch.arange(self.num_envs, device=self.device), cur_cp
        ]
        self._cp_reached[torch.arange(self.num_envs, device=self.device), cur_cp] |= at_cp
        cp_rew = just_reached.float() * self.cfg.checkpoint_reward
        self._cur_cp = torch.where(just_reached, self._cur_cp + 1, self._cur_cp)

        just_done = (self._cur_cp >= self._num_checkpoints) & ~self._episode_success
        self._episode_success = self._episode_success | just_done
        comp_rew = just_done.float() * self.cfg.completion_bonus

        # Obstacle collision
        _, min_clr = self._obstacle_clearance_3d(pos_local)
        in_col = min_clr < self.cfg.collision_distance
        near = (min_clr < (self.cfg.collision_distance + 0.4)) & ~in_col
        col_pen = in_col.float() * self.cfg.collision_penalty
        near_pen = near.float() * self.cfg.near_penalty_scale * self.step_dt

        alive = self.cfg.alive_reward * self.step_dt

        total = dist_rew + cp_rew + comp_rew + col_pen + near_pen + alive
        total = torch.nan_to_num(torch.clamp(total, -200, 500))

        self._episode_sums["checkpoint"] += cp_rew + comp_rew + dist_rew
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
        extras["Episode/checkpoints"] = self._cur_cp[env_ids].float().mean().item()
        self.extras["log"] = extras

        self._cur_cp[env_ids] = 0
        self._cp_reached[env_ids] = False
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

        # Randomise obstacle positions
        n = len(env_ids)
        r_lo, r_hi = self.cfg.obs_xy_min, self.cfg.obs_xy_max
        K_total = self._num_obs

        xy = torch.rand(n, K_total, 2, device=self.device) * (r_hi - r_lo) + r_lo
        self._obs_pos[env_ids, :, :2] = xy
        self._obs_pos[env_ids, :, 2] = 2.0  # center z placeholder

        K_t = self.cfg.num_tall
        K_s = self.cfg.num_stumps
        K_h = self.cfg.num_hanging

        # Tall columns
        self._obs_radii[env_ids, :K_t] = self.cfg.tall_radius
        self._obs_z_range[env_ids, :K_t, 0] = 0.0
        self._obs_z_range[env_ids, :K_t, 1] = 4.0

        # Low stumps
        self._obs_radii[env_ids, K_t:K_t + K_s] = self.cfg.stump_radius
        self._obs_z_range[env_ids, K_t:K_t + K_s, 0] = 0.0
        self._obs_z_range[env_ids, K_t:K_t + K_s, 1] = 1.2

        # Hanging bars
        self._obs_radii[env_ids, K_t + K_s:] = self.cfg.hanging_radius
        self._obs_z_range[env_ids, K_t + K_s:, 0] = 2.5
        self._obs_z_range[env_ids, K_t + K_s:, 1] = 4.5
