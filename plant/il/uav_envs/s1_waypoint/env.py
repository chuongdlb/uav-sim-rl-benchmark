"""S1 — Static Waypoint environment.

Goal: fly to [4.0, 4.5, 3.0] and hover stable for 1.0 s.
Observation (26D): pos(3) + lin_vel(3) + rpy(3) + ang_vel(3)
                   + goal_rel(3) + dist(1) + vel_align(1)
                   + hover_norm(1) + state_flags(8)
Action (4D): normalised thrust/moment [−1, 1]
"""

from __future__ import annotations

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
from isaaclab.utils.math import euler_xyz_from_quat, subtract_frame_transforms

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@configclass
class UavWaypointEnvCfg(DirectRLEnvCfg):
    # env timing
    episode_length_s: float = 20.0
    decimation: int = 8          # 30 Hz control (240 Hz physics / 8)

    # spaces
    observation_space: int = 26
    action_space: int = 4
    state_space: int = 0

    debug_vis: bool = False

    # simulation — device is set at runtime by train_uav_survey.py (cuda:0 on Windows GPU)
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

    # terrain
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

    # scene — 4096 envs for GPU (train script can override via --num_envs)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=15.0,
        replicate_physics=True,
    )

    # robot
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # actuation
    thrust_to_weight: float = 1.9
    moment_scale: float = 0.01

    # task
    target_pos: tuple = (4.0, 4.5, 3.0)
    waypoint_radius: float = 0.3
    required_hover_time: float = 1.0   # seconds

    # termination bounds
    min_height: float = 0.1
    max_tilt_deg: float = 68.75   # 1.2 rad, harmonised across all four stacks

    # reward weights
    distance_reward_weight: float = 15.0
    hover_reward_weight: float = 8.0
    alive_reward: float = 0.1
    waypoint_reach_bonus: float = 20.0
    mission_bonus: float = 100.0
    crash_penalty: float = -30.0
    lin_vel_penalty: float = -0.02
    ang_vel_penalty: float = -0.01


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class UavWaypointEnv(DirectRLEnv):
    cfg: UavWaypointEnvCfg

    def __init__(self, cfg: UavWaypointEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # target in world frame (broadcast to all envs)
        self._target_w = torch.tensor(cfg.target_pos, device=self.device).unsqueeze(0).expand(self.num_envs, -1).clone()

        # hover tracking
        self._required_hover_steps = int(cfg.required_hover_time / (cfg.sim.dt * cfg.decimation))
        self._hover_counter = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self._first_reach = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._episode_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # action / wrench buffers
        self._actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)

        # robot physical props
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

        # episode logging
        self._episode_sums = {
            k: torch.zeros(self.num_envs, device=self.device)
            for k in ("distance", "hover", "alive", "bonus")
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
    def _get_observations(self) -> dict:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)                    # (N, 3)
        # Env-LOCAL position. root_pos_w carries the terrain origin, which spans
        # +/-82 m across a 128-env grid -- feeding it to the policy makes the first
        # two obs dims an env-index tag ~20x larger than the goal signal. S3-S8 all
        # subtract the origin; S1/S2 did not.
        pos_local = pos_w - self._terrain.env_origins          # (N, 3)
        lin_vel_b = torch.as_tensor(self._robot.data.root_lin_vel_b)            # (N, 3)
        ang_vel_b = torch.as_tensor(self._robot.data.root_ang_vel_b)            # (N, 3)
        quat = torch.as_tensor(self._robot.data.root_quat_w)                    # (N, 4) wxyz

        roll, pitch, yaw = euler_xyz_from_quat(quat)
        rpy = torch.stack([roll, pitch, yaw], dim=-1)          # (N, 3)

        goal_rel_b, _ = subtract_frame_transforms(pos_w, quat, self._target_w)   # (N, 3)

        dist = torch.linalg.norm(self._target_w - pos_w, dim=1, keepdim=True)    # (N, 1)

        goal_dir = torch.nn.functional.normalize(self._target_w - pos_w, dim=1)
        vel_world = torch.as_tensor(self._robot.data.root_lin_vel_w)
        vel_align = (vel_world * goal_dir).sum(dim=1, keepdim=True)               # (N, 1)

        hover_norm = (self._hover_counter.float() / self._required_hover_steps).clamp(0, 1).unsqueeze(1)  # (N, 1)

        # state flags (8): approaching, at_goal, hovering, success, tilted, fast, near_floor, near_boundary
        at_goal = (dist.squeeze(1) < self.cfg.waypoint_radius).float()
        hovering = (self._hover_counter > 0).float()
        success_flag = self._episode_success.float()
        tilt_mag = torch.sqrt(roll**2 + pitch**2)
        tilted = (tilt_mag > 0.5).float()
        speed = torch.linalg.norm(lin_vel_b, dim=1)
        fast = (speed > 2.0).float()
        near_floor = (pos_local[:, 2] < 0.5).float()
        # against the arena bound, not the world origin -- with pos_w this flag was
        # stuck at 1.0 for every env whose terrain origin sits beyond 8 m.
        near_bound = (torch.abs(pos_local[:, 0]) > 8.0).float() + (torch.abs(pos_local[:, 1]) > 8.0).float()
        near_bound = near_bound.clamp(0, 1)
        approaching = (vel_align.squeeze(1) > 0.1).float()
        flags = torch.stack(
            [approaching, at_goal, hovering, success_flag, tilted, fast, near_floor, near_bound],
            dim=1,
        )  # (N, 8)

        obs = torch.cat(
            [pos_local, lin_vel_b, rpy, ang_vel_b, goal_rel_b, dist, vel_align, hover_norm, flags], dim=1
        )  # (N, 26) -- dim unchanged
        return {"policy": torch.nan_to_num(torch.clamp(obs, -10.0, 10.0))}

    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        lin_vel_b = torch.as_tensor(self._robot.data.root_lin_vel_b)
        ang_vel_b = torch.as_tensor(self._robot.data.root_ang_vel_b)
        dist = torch.linalg.norm(self._target_w - pos_w, dim=1)

        # tanh(dist/6) instead of tanh(dist/2) — extends the progress gradient to
        # ~6 m from goal so the policy at spawn (dist≈6.7 m) receives ~100× more
        # signal (0.096 vs 0.001 per step). Without this, TD3 (even with
        # exploration std=0.3) gets stuck hovering near spawn because the local
        # alive_reward dominates the near-zero distance gradient.
        dist_rew = self.cfg.distance_reward_weight * (1.0 - torch.tanh(dist / 6.0)) * self.step_dt

        at_goal = dist < self.cfg.waypoint_radius
        speed = torch.linalg.norm(lin_vel_b, dim=1)
        ang_speed = torch.linalg.norm(ang_vel_b, dim=1)
        stable = (speed < 1.0) & (ang_speed < 1.5)
        hovering = at_goal & stable
        self._hover_counter = torch.where(hovering, self._hover_counter + 1, torch.zeros_like(self._hover_counter))

        hover_frac = (self._hover_counter.float() / self._required_hover_steps).clamp(0, 1)
        hover_rew = self.cfg.hover_reward_weight * hover_frac * self.step_dt

        alive_rew = torch.full((self.num_envs,), self.cfg.alive_reward * self.step_dt, device=self.device)

        lin_pen = self.cfg.lin_vel_penalty * torch.sum(lin_vel_b ** 2, dim=1) * self.step_dt
        ang_pen = self.cfg.ang_vel_penalty * torch.sum(ang_vel_b ** 2, dim=1) * self.step_dt

        first_reach = at_goal & ~self._first_reach
        self._first_reach = self._first_reach | at_goal
        reach_bonus = first_reach.float() * self.cfg.waypoint_reach_bonus

        just_succeeded = (self._hover_counter >= self._required_hover_steps) & ~self._episode_success
        self._episode_success = self._episode_success | just_succeeded
        mission_bonus = just_succeeded.float() * self.cfg.mission_bonus

        reward = dist_rew + hover_rew + alive_rew + lin_pen + ang_pen + reach_bonus + mission_bonus

        self._episode_sums["distance"] += dist_rew
        self._episode_sums["hover"] += hover_rew
        self._episode_sums["alive"] += alive_rew
        self._episode_sums["bonus"] += reach_bonus + mission_bonus

        return reward

    # ------------------------------------------------------------------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        quat = torch.as_tensor(self._robot.data.root_quat_w)
        roll, pitch, _ = euler_xyz_from_quat(quat)
        tilt = torch.sqrt(roll ** 2 + pitch ** 2)

        crashed = (
            (pos_w[:, 2] < self.cfg.min_height)
            | (tilt > (self.cfg.max_tilt_deg * 3.14159 / 180.0))
        )
        reward_crash = crashed.float() * self.cfg.crash_penalty
        self._episode_sums["alive"] += reward_crash

        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return crashed, timeout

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

        self._hover_counter[env_ids] = 0
        self._first_reach[env_ids] = False
        self._episode_success[env_ids] = False
        self._actions[env_ids] = 0.0

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        if len(env_ids) == self.num_envs:
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

        default_root_state = torch.as_tensor(self._robot.data.default_root_state)[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]

        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        joint_pos = torch.as_tensor(self._robot.data.default_joint_pos)[env_ids]
        joint_vel = torch.as_tensor(self._robot.data.default_joint_vel)[env_ids]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        self._target_w[env_ids, :2] = (
            torch.tensor(self.cfg.target_pos[:2], device=self.device)
            + self._terrain.env_origins[env_ids, :2]
        )
        self._target_w[env_ids, 2] = self.cfg.target_pos[2]
