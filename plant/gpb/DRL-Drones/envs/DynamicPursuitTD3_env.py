"""
Dynamic Pursuit & Evade Environment for TD3 (Stable Baselines 3)
================================================================
Scenario 8: Drone chases a moving target while avoiding moving obstacles.
TD3 variant with flat action space Box(shape=(4,)).

TD3 Differences vs PPO:
- Flat action space: Box(shape=(4,)) instead of (1,4)
- _actionSpace() overridden to return flat Box
- _preprocessAction() overridden to reshape (4,) -> (1,4) for BaseRLAviary

Observation Space (55 dimensions): same as PPO variant.
Reward: same scales as PPO.

Author: project authors
Date: 2026-03-03
"""

import os
import sys
import numpy as np
import pybullet as p
import gymnasium as gym

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary

try:
    from .v6_actuation import V6RotorLag
except ImportError:
    from v6_actuation import V6RotorLag

from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


class DynamicPursuitTD3Aviary(V6RotorLag, BaseRLAviary):
    """
    TD3 environment: Chase moving target while avoiding moving obstacles.
    Uses flat action space Box(shape=(4,)) for TD3 compatibility.
    """

    # -------------------------------------------------------------------------
    # CONFIGURATION
    # -------------------------------------------------------------------------

    EPISODE_LEN_SEC = 40
    CATCH_DISTANCE = 0.5
    CONSECUTIVE_CATCH_STEPS = 30
    OBSTACLE_COLLISION_DISTANCE = 0.25
    SAFETY_DISTANCE = 0.5

    NUM_MOVING_OBSTACLES = 10
    OBSTACLE_RADIUS = 0.2
    OBSTACLE_HEIGHT = 2.0

    OBSTACLE_CENTERS_INIT = np.array([
        [2.0, 2.0, 0.0],
        [4.0, 1.0, 0.0],
        [6.0, 3.0, 0.0],
        [8.0, 2.0, 0.0],
        [3.0, 5.0, 0.0],
        [5.0, 5.0, 0.0],
        [7.0, 6.0, 0.0],
        [1.0, 7.0, 0.0],
        [4.0, 8.0, 0.0],
        [6.0, 7.0, 0.0],
    ], dtype=np.float64)

    X_MIN, X_MAX = -2.0, 12.0
    Y_MIN, Y_MAX = -2.0, 12.0
    Z_MIN, Z_MAX = 0.2, 3.0
    MAX_TILT = 1.2

    # Same reward as PPO
    CATCH_REWARD = 500.0
    DISTANCE_SCALE = 10.0
    TRACKING_SCALE = 3.0
    COLLISION_PENALTY = -150.0
    VELOCITY_ALIGN_SCALE = 2.0
    PREDICTION_SCALE = 1.5
    ACTION_SMOOTHING = 0.0  # v6: retired, the actuator model is V6RotorLag

    def __init__(self,
                 gui=False,
                 obs: ObservationType = ObservationType.KIN,
                 act: ActionType = ActionType.RPM,
                 drone_model: DroneModel = DroneModel.CF2X,
                 physics: Physics = Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 30,
                 record=False):

        # Moving target state
        self.target_position = np.array([5.0, 5.0, 1.0], dtype=np.float64)
        self.target_velocity = np.zeros(3, dtype=np.float64)
        self.target_speed = 0.5
        self.target_direction_timer = 3.0
        self.prev_target_position = np.array([5.0, 5.0, 1.0], dtype=np.float64)

        # Moving obstacle state
        self.obstacle_centers = self.OBSTACLE_CENTERS_INIT.copy()
        self.obstacle_positions = self.OBSTACLE_CENTERS_INIT.copy()
        self.obstacle_prev_positions = self.OBSTACLE_CENTERS_INIT.copy()
        self.obstacle_body_ids = []
        self.obstacle_motion_type = []
        self.obstacle_speeds = np.zeros(self.NUM_MOVING_OBSTACLES)
        self.obstacle_phases = np.zeros(self.NUM_MOVING_OBSTACLES)
        self.obstacle_amplitudes = np.zeros(self.NUM_MOVING_OBSTACLES)
        self.obstacle_axes = np.zeros(self.NUM_MOVING_OBSTACLES, dtype=int)
        self.obstacle_angles = np.zeros(self.NUM_MOVING_OBSTACLES)
        self.obstacle_orbit_radii = np.zeros(self.NUM_MOVING_OBSTACLES)

        self.target_visual_id = -1

        # Episode state
        self.consecutive_close_steps = 0
        self.near_miss_counter = 0
        self.catch_success = False
        self.obstacle_collision = False
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count = 0
        self.prev_distance_to_target = 10.0
        self.min_obstacle_distance = float('inf')
        self.tracking_error_smoothed = 0.0
        self.prev_action = np.zeros(4)
        self._gui_enabled = gui

        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=np.array([[0.0, 0.0, 1.0]]),
            initial_rpys=None,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=act
        )

        if gui:
            print("=" * 70)
            print("Dynamic Pursuit & Evade - TD3 Environment (Flat Action Space)")
            print("=" * 70)
            print(f"  Action Space: Box(shape=(4,)) - flat for TD3")
            print(f"  Obstacles: {self.NUM_MOVING_OBSTACLES} moving cylinders")
            print("=" * 70)

    # -------------------------------------------------------------------------
    # TD3-SPECIFIC ACTION SPACE
    # -------------------------------------------------------------------------

    def _actionSpace(self):
        """Override to return flat Box(shape=(4,)) for TD3."""
        # v6 (2026-09-19): +/-1, as BaseRLAviary.py:161-162 and every other gym-pybullet env declare.
        # This was Box(0, 1) through v5, which put the thrust floor at hover (T/W 1.0000, not 0.2008)
        # and halved the rotor-pair differential. gates.md DEFECT 2026-09-19.
        act_lower_bound = np.array([-1.0, -1.0, -1.0, -1.0])
        act_upper_bound = np.array([1.0, 1.0, 1.0, 1.0])
        return gym.spaces.Box(
            low=act_lower_bound,
            high=act_upper_bound,
            shape=(4,),
            dtype=np.float32
        )

    def _preprocessAction(self, action):
        """v6: the single mode-scaled map shared by every scenario (envs/v6_actuation.py).

        The per-scenario action EMA that used to live here is retired. `V6RotorLag` applies the
        contract's rotor time constant at the PHYSICS rate; an EMA here would be a second filter in
        series at the control rate, and it was never a modelling choice. `prev_action` is still
        maintained -- reward terms read it, and so is `episode_steps`: every one of these ten envs
        used this method as its per-control-step counter, and `_preprocessAction` is the only thing
        `BaseAviary.step()` calls exactly once per control step. Dropping it silently breaks
        truncation, the info dict and several reward terms with no error anywhere.
        """
        self.episode_steps += 1
        try:
            from .v6_actuation import v6_rpm      # envs/ is imported as a package
        except ImportError:
            from v6_actuation import v6_rpm       # ...unless it is on sys.path directly
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[:4], -1.0, 1.0)
        self.prev_action = a.copy()
        return v6_rpm(a, self.HOVER_RPM, self.MAX_RPM, self.NUM_DRONES)

    def _addObstacles(self):
        """Create moving obstacles and target visual marker."""
        super()._addObstacles()

        for i in range(self.NUM_MOVING_OBSTACLES):
            col_shape = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=self.OBSTACLE_RADIUS,
                height=self.OBSTACLE_HEIGHT,
                physicsClientId=self.CLIENT
            )
            color = [1.0, 0.5, 0.0, 0.9] if i < 5 else [1.0, 0.9, 0.0, 0.9]
            vis_shape = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=self.OBSTACLE_RADIUS,
                length=self.OBSTACLE_HEIGHT,
                rgbaColor=color,
                physicsClientId=self.CLIENT
            )
            center = self.obstacle_centers[i]
            body_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col_shape,
                baseVisualShapeIndex=vis_shape,
                basePosition=[center[0], center[1], self.OBSTACLE_HEIGHT / 2.0],
                physicsClientId=self.CLIENT
            )
            self.obstacle_body_ids.append(body_id)

        target_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.15,
            rgbaColor=[1.0, 0.0, 0.0, 0.9],
            physicsClientId=self.CLIENT
        )
        self.target_visual_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=target_vis,
            basePosition=self.target_position.tolist(),
            physicsClientId=self.CLIENT
        )

        start_vis = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.12,
            rgbaColor=[0.0, 0.5, 1.0, 0.7],
            physicsClientId=self.CLIENT
        )
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=start_vis,
                          basePosition=[0.0, 0.0, 1.0],
                          physicsClientId=self.CLIENT)

    # -------------------------------------------------------------------------
    # MOVING TARGET & OBSTACLES UPDATE
    # -------------------------------------------------------------------------

    def _updateTarget(self):
        """Update moving target position each control step."""
        self.prev_target_position = self.target_position.copy()
        self.target_direction_timer -= self.CTRL_TIMESTEP
        if self.target_direction_timer <= 0:
            angle = np.random.uniform(0, 2 * np.pi)
            z_change = np.random.uniform(-0.3, 0.3)
            self.target_velocity = self.target_speed * np.array([
                np.cos(angle), np.sin(angle), z_change
            ])
            self.target_direction_timer = np.random.uniform(3.0, 8.0)

        new_pos = self.target_position + self.target_velocity * self.CTRL_TIMESTEP

        for dim, (lo, hi) in enumerate(zip([-1.0, -1.0, 0.5], [9.0, 9.0, 2.5])):
            if new_pos[dim] <= lo or new_pos[dim] >= hi:
                self.target_velocity[dim] *= -1.0

        self.target_position = np.clip(new_pos, [-1.0, -1.0, 0.5], [9.0, 9.0, 2.5])

        if self._gui_enabled and self.target_visual_id >= 0:
            p.resetBasePositionAndOrientation(
                self.target_visual_id,
                self.target_position.tolist(),
                [0, 0, 0, 1],
                physicsClientId=self.CLIENT
            )

    def _updateObstacles(self):
        """Update moving obstacle positions each control step."""
        for i in range(self.NUM_MOVING_OBSTACLES):
            self.obstacle_prev_positions[i] = self.obstacle_positions[i].copy()

            if self.obstacle_motion_type[i] == 'oscillate':
                phase_inc = self.obstacle_speeds[i] * self.CTRL_TIMESTEP / max(self.obstacle_amplitudes[i], 0.01)
                self.obstacle_phases[i] += phase_inc
                offset = self.obstacle_amplitudes[i] * np.sin(self.obstacle_phases[i] * 2 * np.pi)
                new_pos = self.obstacle_centers[i].copy()
                new_pos[self.obstacle_axes[i]] += offset
            else:  # circular
                angle_inc = self.obstacle_speeds[i] * self.CTRL_TIMESTEP / max(self.obstacle_orbit_radii[i], 0.01)
                self.obstacle_angles[i] += angle_inc
                new_pos = self.obstacle_centers[i].copy()
                new_pos[0] += self.obstacle_orbit_radii[i] * np.cos(self.obstacle_angles[i])
                new_pos[1] += self.obstacle_orbit_radii[i] * np.sin(self.obstacle_angles[i])

            new_pos[2] = 0.0
            self.obstacle_positions[i] = new_pos

            if len(self.obstacle_body_ids) > i:
                p.resetBasePositionAndOrientation(
                    self.obstacle_body_ids[i],
                    [new_pos[0], new_pos[1], self.OBSTACLE_HEIGHT / 2.0],
                    [0, 0, 0, 1],
                    physicsClientId=self.CLIENT
                )

    # -------------------------------------------------------------------------
    # OBSERVATION SPACE (55 dims)
    # -------------------------------------------------------------------------

    def _observationSpace(self):
        return gym.spaces.Box(low=-np.inf, high=np.inf, shape=(55,), dtype=np.float32)

    def _computeObs(self):
        """Build 55-dimensional observation."""
        self._updateTarget()
        self._updateObstacles()

        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return np.zeros(55, dtype=np.float32)

        obs = self._buildObservation(state)
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def _buildObservation(self, state):
        MAX_XY = 15.0
        MAX_Z = 3.0
        MAX_VEL_XY = 4.0
        MAX_VEL_Z = 2.0
        MAX_TILT = 1.2

        pos = state[:3]
        rpy = state[7:10]
        vel = state[10:13]
        ang_vel = state[13:16]

        norm_pos_xy = np.clip(pos[:2], -MAX_XY, MAX_XY) / MAX_XY
        norm_pos_z = np.clip(pos[2], 0.05, MAX_Z) / MAX_Z
        norm_rp = np.clip(rpy[:2], -MAX_TILT, MAX_TILT) / MAX_TILT
        norm_yaw = np.clip(rpy[2], -np.pi, np.pi) / np.pi
        norm_vel_xy = np.clip(vel[:2], -MAX_VEL_XY, MAX_VEL_XY) / MAX_VEL_XY
        norm_vel_z = np.clip(vel[2], -MAX_VEL_Z, MAX_VEL_Z) / MAX_VEL_Z
        ang_norm = np.linalg.norm(ang_vel)
        norm_ang_vel = ang_vel / max(ang_norm, 2.0) if ang_norm > 1e-6 else ang_vel.copy()

        base_kin = np.concatenate([
            norm_pos_xy, [norm_pos_z],
            norm_rp, [norm_yaw],
            norm_vel_xy, [norm_vel_z],
            norm_ang_vel
        ])

        target_info = self._computeTargetInfo(pos, vel)
        target_pred = self._computeTargetPrediction(pos)
        obs_sensor = self._computeObstacleSensor(pos, vel)
        dir_danger = self._computeDirectionalDanger(pos)
        flight_state = self._computeFlightState(pos, vel)

        return np.concatenate([base_kin, target_info, target_pred, obs_sensor, dir_danger, flight_state])

    def _computeTargetInfo(self, pos, vel):
        MAX_DIST = 15.0
        info = np.zeros(8, dtype=np.float64)
        rel_pos = self.target_position - pos
        dist = np.linalg.norm(rel_pos)
        info[0:3] = np.clip(rel_pos / MAX_DIST, -1.0, 1.0)
        info[3] = np.clip(dist / MAX_DIST, 0.0, 1.0)
        rel_vel = self.target_velocity - vel
        vmag = np.linalg.norm(rel_vel)
        info[4:7] = np.clip(rel_vel / max(vmag, 1.0), -1.0, 1.0)
        d2d = rel_pos[:2]
        if np.linalg.norm(d2d) > 0.1:
            info[7] = np.arctan2(d2d[1], d2d[0]) / np.pi
        return info

    def _computeTargetPrediction(self, pos):
        MAX_DIST = 15.0
        predicted = self.target_position + self.target_velocity * 1.0
        predicted = np.clip(predicted, [-1, -1, 0.5], [9, 9, 2.5])
        return np.clip((predicted - pos) / MAX_DIST, -1.0, 1.0).astype(np.float64)

    def _computeObstacleSensor(self, pos, drone_vel):
        MAX_RANGE = 8.0
        sensor = np.zeros(20, dtype=np.float64)

        distances = []
        for i in range(self.NUM_MOVING_OBSTACLES):
            obs_pos = self.obstacle_positions[i]
            d_xy = np.linalg.norm(pos[:2] - obs_pos[:2]) - self.OBSTACLE_RADIUS
            if pos[2] < self.OBSTACLE_HEIGHT:
                d = max(0.01, d_xy)
            else:
                d = max(0.01, np.sqrt(max(d_xy, 0)**2 + (pos[2] - self.OBSTACLE_HEIGHT)**2))
            distances.append(d)

        sorted_idx = np.argsort(distances)
        self.min_obstacle_distance = distances[sorted_idx[0]] if distances else float('inf')

        for k in range(min(5, self.NUM_MOVING_OBSTACLES)):
            i = sorted_idx[k]
            base_idx = k * 4
            d = distances[i]
            sensor[base_idx] = np.clip(d / MAX_RANGE, 0.0, 1.0)

            obs_vel = (self.obstacle_positions[i] - self.obstacle_prev_positions[i]) / max(self.CTRL_TIMESTEP, 1e-6)
            rel_vel = obs_vel - drone_vel
            sensor[base_idx + 1] = np.clip(np.linalg.norm(rel_vel) / 5.0, 0.0, 1.0)

            to_obs = self.obstacle_positions[i] - pos
            to_obs_norm = to_obs / (np.linalg.norm(to_obs) + 1e-6)
            approach_dot = np.dot(drone_vel / (np.linalg.norm(drone_vel) + 1e-6), to_obs_norm)
            sensor[base_idx + 2] = np.clip(approach_dot, -1.0, 1.0)

            closing_speed = max(0.01, np.dot(rel_vel, -to_obs_norm))
            ttc = d / closing_speed if closing_speed > 0.01 else 10.0
            sensor[base_idx + 3] = np.clip(ttc / 10.0, 0.0, 1.0)

        return sensor

    def _computeDirectionalDanger(self, pos):
        directions = [
            np.array([1, 0, 0]),
            np.array([-1, 0, 0]),
            np.array([0, 1, 0]),
            np.array([0, -1, 0]),
            np.array([0, 0, 1]),
            np.array([0, 0, -1]),
        ]
        MAX_RANGE = 3.0
        danger = np.zeros(6, dtype=np.float64)

        for d_idx, direction in enumerate(directions):
            min_danger = 0.0
            for i in range(self.NUM_MOVING_OBSTACLES):
                obs_pos = self.obstacle_positions[i]
                to_obs = np.array([obs_pos[0], obs_pos[1], self.OBSTACLE_HEIGHT / 2.0]) - pos
                proj = np.dot(to_obs, direction)
                if proj > 0:
                    perp = np.linalg.norm(to_obs - proj * direction)
                    if perp < self.OBSTACLE_RADIUS + 0.4:
                        dist_along = max(0.01, proj - self.OBSTACLE_RADIUS)
                        d_val = 1.0 - np.clip(dist_along / MAX_RANGE, 0.0, 1.0)
                        min_danger = max(min_danger, d_val)
            danger[d_idx] = min_danger

        return danger

    def _computeFlightState(self, pos, vel):
        state_vec = np.zeros(6, dtype=np.float64)
        MAX_VEL = 5.0
        state_vec[0] = np.clip(np.linalg.norm(vel) / MAX_VEL, 0.0, 1.0)
        elapsed = self.episode_steps / max(self.CTRL_FREQ, 1)
        state_vec[1] = np.clip((self.EPISODE_LEN_SEC - elapsed) / self.EPISODE_LEN_SEC, 0.0, 1.0)
        state_vec[2] = np.clip(self.consecutive_close_steps / self.CONSECUTIVE_CATCH_STEPS, 0.0, 1.0)
        state_vec[3] = np.clip(self.near_miss_counter / 20.0, 0.0, 1.0)
        dist_to_target = np.linalg.norm(self.target_position - pos)
        self.tracking_error_smoothed = 0.9 * self.tracking_error_smoothed + 0.1 * dist_to_target
        state_vec[4] = np.clip(self.tracking_error_smoothed / 10.0, 0.0, 1.0)
        state_vec[5] = np.clip((pos[2] - 0.5) / 2.0, 0.0, 1.0)
        return state_vec

    # -------------------------------------------------------------------------
    # REWARD (same as PPO)
    # -------------------------------------------------------------------------

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return -5.0

        pos = state[:3]
        vel = state[10:13]

        reward = 0.0
        dist_to_target = np.linalg.norm(pos - self.target_position)

        # 1) Distance improvement
        dist_improvement = self.prev_distance_to_target - dist_to_target
        reward += np.clip(dist_improvement * self.DISTANCE_SCALE, -3.0, 3.0)
        self.prev_distance_to_target = dist_to_target

        # 2) Tracking quality
        if dist_to_target < 1.5:
            reward += (1.5 - dist_to_target) * self.TRACKING_SCALE

        # 3) Catch progress
        if dist_to_target <= self.CATCH_DISTANCE:
            self.consecutive_close_steps += 1
            if self.consecutive_close_steps >= self.CONSECUTIVE_CATCH_STEPS:
                reward += self.CATCH_REWARD
                self.catch_success = True
        else:
            self.consecutive_close_steps = max(0, self.consecutive_close_steps - 1)

        # 4) Velocity alignment
        vel_mag = np.linalg.norm(vel)
        if vel_mag > 0.1 and dist_to_target > 0.1:
            target_dir = (self.target_position - pos) / dist_to_target
            vel_dir = vel / vel_mag
            align = np.dot(vel_dir, target_dir)
            reward += np.clip(align, -1.0, 1.0) * self.VELOCITY_ALIGN_SCALE

        # 5) Prediction bonus
        predicted_target = np.clip(
            self.target_position + self.target_velocity * 1.0, [-1, -1, 0.5], [9, 9, 2.5]
        )
        pred_rel = predicted_target - pos
        pred_dist = np.linalg.norm(pred_rel)
        if vel_mag > 0.1 and pred_dist > 0.1:
            pred_dir = pred_rel / pred_dist
            vel_dir = vel / vel_mag
            reward += np.clip(np.dot(vel_dir, pred_dir), -1.0, 1.0) * self.PREDICTION_SCALE

        # 6) Obstacle collision
        min_obs_dist = self._getMinObstacleDistance(pos)
        if min_obs_dist <= self.OBSTACLE_COLLISION_DISTANCE:
            reward += self.COLLISION_PENALTY
            self.obstacle_collision = True
        elif min_obs_dist < self.SAFETY_DISTANCE:
            ratio = (self.SAFETY_DISTANCE - min_obs_dist) / self.SAFETY_DISTANCE
            reward -= ratio ** 2 * 8.0
            self.near_miss_counter += 1

        # 7) Pursuit smoothness
        action_diff = np.linalg.norm(self.prev_action - np.zeros(4))
        reward -= action_diff * 0.3

        # 8) Height maintenance
        reward -= abs(pos[2] - self.target_position[2]) * 1.0

        # 9) Time penalty and alive bonus
        reward -= 0.1
        reward += 0.2

        reward = np.clip(float(reward), -200.0, 600.0)
        if np.isnan(reward) or np.isinf(reward):
            return -1.0

        self.total_reward += reward
        return reward

    def _getMinObstacleDistance(self, pos):
        min_d = float('inf')
        for i in range(self.NUM_MOVING_OBSTACLES):
            obs_pos = self.obstacle_positions[i]
            d_xy = np.linalg.norm(pos[:2] - obs_pos[:2]) - self.OBSTACLE_RADIUS
            if pos[2] < self.OBSTACLE_HEIGHT:
                d = max(0.0, d_xy)
            else:
                d = max(0.0, np.sqrt(max(d_xy, 0)**2 + (pos[2] - self.OBSTACLE_HEIGHT)**2))
            min_d = min(min_d, d)
        return max(0.0, min_d)

    # -------------------------------------------------------------------------
    # TERMINATION
    # -------------------------------------------------------------------------

    def _computeTerminated(self):
        if self.catch_success:
            return True
        if self.obstacle_collision:
            return True
        return False

    def _computeTruncated(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return True
        pos = state[:3]
        rpy = state[7:10]
        if (pos[0] < self.X_MIN or pos[0] > self.X_MAX or
                pos[1] < self.Y_MIN or pos[1] > self.Y_MAX or
                pos[2] < self.Z_MIN or pos[2] > self.Z_MAX):
            return True
        if np.sqrt(rpy[0]**2 + rpy[1]**2) > self.MAX_TILT:
            return True
        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        return False

    # -------------------------------------------------------------------------
    # INFO
    # -------------------------------------------------------------------------

    def _computeInfo(self):
        state = self._getDroneStateVector(0)
        pos = state[:3]
        dist = np.linalg.norm(pos - self.target_position)
        return {
            "catch_success": bool(self.catch_success),
            "obstacle_collision": bool(self.obstacle_collision),
            "distance_to_target": float(dist),
            "min_obstacle_distance": float(self.min_obstacle_distance),
            "consecutive_close_steps": int(self.consecutive_close_steps),
            "catch_progress": float(self.consecutive_close_steps / self.CONSECUTIVE_CATCH_STEPS),
            "near_misses": int(self.near_miss_counter),
            "tracking_error_smoothed": float(self.tracking_error_smoothed),
            "total_reward": float(self.total_reward),
            "episode_steps": int(self.episode_steps),
            "success": bool(self.catch_success),
            "collision": bool(self.obstacle_collision),
        }

    # -------------------------------------------------------------------------
    # RESET
    # -------------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        # Persist the generator across bare resets. ablation_eval calls reset() with no
        # seed for all 100 episodes, so default_rng(seed=None) drew fresh OS entropy every
        # episode and no seed could reproduce the run -- the target spawn and the obstacle
        # speed/phase/amplitude draws below all came from it. Re-seed only when a seed is
        # actually passed; otherwise let the one stream advance, so the whole episode
        # sequence replays from the seed the harness supplies at build time. Draw order and
        # every range below are unchanged -- this alters reproducibility, not the task.
        if seed is not None or getattr(self, "_native_rng", None) is None:
            self._native_rng = np.random.default_rng(seed)
        rng = self._native_rng

        self.target_position = np.array([
            rng.uniform(3.0, 7.0),
            rng.uniform(3.0, 7.0),
            rng.uniform(1.0, 1.5)
        ], dtype=np.float64)
        self.prev_target_position = self.target_position.copy()
        self.target_speed = rng.uniform(0.3, 0.8)
        angle0 = rng.uniform(0, 2 * np.pi)
        z_change0 = rng.uniform(-0.3, 0.3)
        self.target_velocity = self.target_speed * np.array([
            np.cos(angle0), np.sin(angle0), z_change0
        ])
        self.target_direction_timer = rng.uniform(3.0, 8.0)

        self.obstacle_centers = self.OBSTACLE_CENTERS_INIT.copy()
        self.obstacle_positions = self.OBSTACLE_CENTERS_INIT.copy()
        self.obstacle_prev_positions = self.OBSTACLE_CENTERS_INIT.copy()
        self.obstacle_motion_type = []
        self.obstacle_speeds = np.zeros(self.NUM_MOVING_OBSTACLES)
        self.obstacle_phases = np.zeros(self.NUM_MOVING_OBSTACLES)
        self.obstacle_amplitudes = np.zeros(self.NUM_MOVING_OBSTACLES)
        self.obstacle_axes = np.zeros(self.NUM_MOVING_OBSTACLES, dtype=int)
        self.obstacle_angles = np.zeros(self.NUM_MOVING_OBSTACLES)
        self.obstacle_orbit_radii = np.zeros(self.NUM_MOVING_OBSTACLES)

        for i in range(self.NUM_MOVING_OBSTACLES):
            self.obstacle_speeds[i] = rng.uniform(0.2, 0.5)
            if i < 5:
                self.obstacle_motion_type.append('oscillate')
                self.obstacle_amplitudes[i] = rng.uniform(1.5, 3.0)
                self.obstacle_axes[i] = rng.integers(0, 2)
                self.obstacle_phases[i] = rng.uniform(0, 1.0)
            else:
                self.obstacle_motion_type.append('circular')
                self.obstacle_orbit_radii[i] = rng.uniform(1.0, 2.0)
                self.obstacle_angles[i] = rng.uniform(0, 2 * np.pi)

        self.consecutive_close_steps = 0
        self.near_miss_counter = 0
        self.catch_success = False
        self.obstacle_collision = False
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count += 1
        self.prev_distance_to_target = np.linalg.norm(
            np.array([0.0, 0.0, 1.0]) - self.target_position
        )
        self.min_obstacle_distance = float('inf')
        self.tracking_error_smoothed = 0.0
        self.prev_action = np.zeros(4)

        return super().reset(seed=seed, options=options)


# -----------------------------------------------------------------------------
# FACTORY FUNCTION
# -----------------------------------------------------------------------------

def make_dynamic_pursuit_td3_env(rank: int = 0, seed: int = 0, gui: bool = False):
    """Factory function for vectorized TD3 environment creation."""
    def _init():
        env = DynamicPursuitTD3Aviary(
            gui=gui,
            obs=ObservationType.KIN,
            act=ActionType.RPM
        )
        env.reset(seed=seed + rank)
        return env
    return _init
