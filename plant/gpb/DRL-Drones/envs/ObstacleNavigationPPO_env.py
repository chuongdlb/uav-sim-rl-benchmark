"""
Obstacle Navigation Environment for PPO (Stable Baselines 3)
============================================================
Drone bay tu vi tri xuat phat den dich, tranh 22 cot vat can tinh (cylinders).

Start Position: [0.0, 0.0, 1.0]
Target Position: [8.0, 8.0, 1.0]  (~11.3m duong cheo)

Observation Space (40 dimensions):
  - Base KIN (12): pos_xy(2), pos_z(1), rpy(3), vel(3), ang_vel(3)
  - Target info (8): rel_pos(3), distance(1), bearing(1), vel_alignment(1), progress(1), at_goal(1)
  - Obstacle sensor (15): top5_dist(5), min_dist(1), near_flag(1), density(1), directional(7)
  - Additional (5): height_err(1), speed(1), time_remaining(1), collision_flag(1), tilt(1)

Action: RPM (4 motors)
Algorithm: PPO

Author: project authors
"""

import os
import numpy as np
import pybullet as p
import gymnasium as gym

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary

try:
    from .v6_actuation import V6RotorLag
except ImportError:
    from v6_actuation import V6RotorLag

from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


class ObstacleNavigationAviary(V6RotorLag, BaseRLAviary):
    """Single agent RL environment: navigate from start to target avoiding obstacles."""

    ################################################################################
    # CONFIGURATION
    ################################################################################

    START_POSITION = np.array([0.0, 0.0, 1.0])
    TARGET_POSITION = np.array([8.0, 8.0, 1.0])
    GOAL_RADIUS = 0.8

    NUM_OBSTACLES = 22
    OBSTACLE_RADIUS = 0.18
    OBSTACLE_HEIGHT = 2.5
    SAFETY_DISTANCE = 0.4
    COLLISION_DISTANCE = 0.22

    OBSTACLE_POSITIONS = [
        [0.8, 1.0, 0.0], [1.8, 1.3, 0.0], [0.3, 1.8, 0.0], [2.3, 1.6, 0.0],
        [1.5, 2.5, 0.0], [2.8, 2.8, 0.0], [0.5, 3.0, 0.0], [3.5, 3.2, 0.0], [2.0, 3.5, 0.0],
        [2.5, 4.0, 0.0], [4.0, 4.2, 0.0], [3.2, 4.6, 0.0], [1.8, 4.8, 0.0], [4.8, 4.5, 0.0],
        [4.0, 5.5, 0.0], [5.5, 5.8, 0.0], [3.0, 6.0, 0.0], [6.2, 6.2, 0.0], [4.8, 6.5, 0.0],
        [5.5, 7.0, 0.0], [7.0, 7.2, 0.0], [6.2, 7.6, 0.0],
    ]

    EPISODE_LEN_SEC = 30

    # Reward scales (4-fix redesign)
    DISTANCE_REWARD_SCALE = 10.0
    GOAL_REACHED_REWARD = 100.0
    COLLISION_PENALTY = -10.0
    NEAR_OBSTACLE_PENALTY = 1.0
    VEL_TOWARD_GOAL_SCALE = 2.0
    CLEARANCE_BONUS = 0.5
    PROXIMITY_GOAL_SCALE = 3.0
    TIME_PENALTY = -0.02
    ALIVE_REWARD = 0.05

    # Boundaries
    X_MIN, X_MAX = -2.0, 12.0
    Y_MIN, Y_MAX = -2.0, 12.0
    Z_MIN, Z_MAX = 0.1, 3.0
    MAX_TILT = 1.2
    MAX_VELOCITY = 5.0
    ACTION_SMOOTHING = 0.0  # v6: retired, the actuator model is V6RotorLag

    ################################################################################
    # INITIALIZATION
    ################################################################################

    def __init__(self,
                 drone_model: DroneModel = DroneModel.CF2X,
                 initial_xyzs=None, initial_rpys=None,
                 physics: Physics = Physics.PYB,
                 pyb_freq: int = 240, ctrl_freq: int = 30,
                 gui=False, record=False,
                 obs: ObservationType = ObservationType.KIN,
                 act: ActionType = ActionType.RPM):

        self.target_position = self.TARGET_POSITION.copy()
        self.start_position = self.START_POSITION.copy()
        self.obstacle_positions = [np.array(pos) for pos in self.OBSTACLE_POSITIONS]
        self.obstacle_ids = []
        self._gui_enabled = gui

        # Episode state
        self.prev_distance_to_target = 15.0
        self.initial_distance_to_target = 15.0
        self.best_distance = 15.0
        self.min_obstacle_distance = float('inf')
        self.collided = False
        self.collision_count = 0
        self.goal_reached = False
        self.goal_reached_time = 0
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count = 0
        self.prev_action = np.zeros(4)

        if initial_xyzs is None:
            initial_xyzs = self.START_POSITION.reshape(1, 3)

        super().__init__(
            drone_model=drone_model, num_drones=1,
            initial_xyzs=initial_xyzs, initial_rpys=initial_rpys,
            physics=physics, pyb_freq=pyb_freq, ctrl_freq=ctrl_freq,
            gui=gui, record=record, obs=obs, act=act
        )

    ################################################################################
    # OBSTACLES & MARKERS
    ################################################################################

    def _addObstacles(self):
        super()._addObstacles()
        for obs_pos in self.obstacle_positions:
            col = p.createCollisionShape(p.GEOM_CYLINDER,
                radius=self.OBSTACLE_RADIUS, height=self.OBSTACLE_HEIGHT,
                physicsClientId=self.CLIENT)
            vis = p.createVisualShape(p.GEOM_CYLINDER,
                radius=self.OBSTACLE_RADIUS, length=self.OBSTACLE_HEIGHT,
                rgbaColor=[0.6, 0.3, 0.1, 1.0], physicsClientId=self.CLIENT)
            oid = p.createMultiBody(baseMass=0,
                baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                basePosition=[obs_pos[0], obs_pos[1], self.OBSTACLE_HEIGHT / 2],
                physicsClientId=self.CLIENT)
            self.obstacle_ids.append(oid)

        # Start marker (blue)
        sv = p.createVisualShape(p.GEOM_SPHERE, radius=0.2,
            rgbaColor=[0, 0, 1, 0.7], physicsClientId=self.CLIENT)
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=sv,
            basePosition=self.start_position.tolist(), physicsClientId=self.CLIENT)

        # Target marker (green)
        tv = p.createVisualShape(p.GEOM_SPHERE, radius=self.GOAL_RADIUS,
            rgbaColor=[0, 1, 0, 0.5], physicsClientId=self.CLIENT)
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=tv,
            basePosition=self.target_position.tolist(), physicsClientId=self.CLIENT)

        # Text labels
        p.addUserDebugText("START",
            [self.start_position[0], self.start_position[1], self.start_position[2] + 0.5],
            textColorRGB=[0, 0, 1], textSize=1.2, physicsClientId=self.CLIENT)
        p.addUserDebugText("TARGET",
            [self.target_position[0], self.target_position[1], self.target_position[2] + 0.5],
            textColorRGB=[0, 1, 0], textSize=1.2, physicsClientId=self.CLIENT)

    ################################################################################
    # OBSERVATION (40 dims)
    ################################################################################

    def _observationSpace(self):
        return gym.spaces.Box(low=-np.inf, high=np.inf, shape=(40,), dtype=np.float32)

    def _computeObs(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return np.zeros(40, dtype=np.float32)
        obs = self._buildObservation(state)
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def _buildObservation(self, state):
        """Build 40-dim observation vector."""
        MAX_XY, MAX_Z = 15.0, 3.0
        MAX_VEL_XY, MAX_VEL_Z = 4.0, 2.0
        MAX_TILT = 1.2

        pos = state[:3]
        rpy = state[7:10]
        vel = state[10:13]
        ang_vel = state[13:16]

        # Base KIN (12 dims)
        norm_pos_xy = np.clip(pos[:2], -MAX_XY, MAX_XY) / MAX_XY
        norm_pos_z = np.clip(pos[2], 0.05, MAX_Z) / MAX_Z
        norm_rp = np.clip(rpy[:2], -MAX_TILT, MAX_TILT) / MAX_TILT
        norm_yaw = np.clip(rpy[2], -np.pi, np.pi) / np.pi
        norm_vel_xy = np.clip(vel[:2], -MAX_VEL_XY, MAX_VEL_XY) / MAX_VEL_XY
        norm_vel_z = np.clip(vel[2], -MAX_VEL_Z, MAX_VEL_Z) / MAX_VEL_Z
        ang_norm = np.linalg.norm(ang_vel)
        norm_ang_vel = ang_vel / max(ang_norm, 2.0) if ang_norm > 1e-6 else ang_vel

        base_kin = np.concatenate([norm_pos_xy, [norm_pos_z], norm_rp, [norm_yaw],
                                   norm_vel_xy, [norm_vel_z], norm_ang_vel])  # 12

        target_info = self._computeTargetInfo(pos, vel)       # 8
        obstacle_info = self._computeObstacleSensor(pos)      # 15
        additional = self._computeAdditionalInfo(pos, vel, rpy)  # 5

        return np.concatenate([base_kin, target_info, obstacle_info, additional])  # 40

    def _computeTargetInfo(self, pos, vel):
        """8-dim target information."""
        MAX_DIST = 15.0
        info = np.zeros(8, dtype=np.float32)

        rel = self.target_position - pos
        dist = np.linalg.norm(rel)

        info[0:3] = np.clip(rel / MAX_DIST, -1.0, 1.0)
        info[3] = np.clip(dist / MAX_DIST, 0.0, 1.0)

        # Bearing angle to target
        d2d = rel[:2]
        if np.linalg.norm(d2d) > 0.1:
            info[4] = np.arctan2(d2d[1], d2d[0]) / np.pi

        # Velocity alignment with target direction
        vmag = np.linalg.norm(vel)
        if vmag > 0.1 and dist > 0.1:
            info[5] = np.clip(np.dot(vel / vmag, rel / dist), -1.0, 1.0)

        # Progress fraction (zeroed: obs leak — reward signal)
        info[6] = 0.0

        # At goal flag (zeroed: obs leak — reward signal)
        info[7] = 0.0

        return info

    def _computeObstacleSensor(self, pos):
        """15-dim obstacle sensor."""
        MAX_RANGE = 5.0
        info = np.zeros(15, dtype=np.float32)

        # Compute distances to all obstacles (2D, cylinder model)
        distances = []
        for obs_pos in self.obstacle_positions:
            d2d = np.linalg.norm(pos[:2] - np.array([obs_pos[0], obs_pos[1]])) - self.OBSTACLE_RADIUS
            if pos[2] < self.OBSTACLE_HEIGHT:
                distances.append(max(0.01, d2d))
            else:
                distances.append(max(0.01, np.sqrt(d2d**2 + (pos[2] - self.OBSTACLE_HEIGHT)**2)))

        sorted_idx = np.argsort(distances)

        # Top 5 nearest obstacle distances (dims 0-4)
        for i in range(min(5, len(distances))):
            info[i] = np.clip(distances[sorted_idx[i]] / MAX_RANGE, 0.0, 1.0)

        # Min distance (dim 5)
        min_dist = min(distances)
        info[5] = np.clip(min_dist / MAX_RANGE, 0.0, 1.0)
        self.min_obstacle_distance = min_dist

        # Near obstacle flag (dim 6)
        info[6] = 1.0 if min_dist < self.SAFETY_DISTANCE else 0.0

        # Density: count of obstacles within 2x safety distance (dim 7)
        info[7] = np.clip(sum(1 for d in distances if d < self.SAFETY_DISTANCE * 2) / 5.0, 0.0, 1.0)

        # Directional ray sensors (dims 8-14): 7 directions
        directions = [
            np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, -1, 0]),
            np.array([1, 1, 0]) / np.sqrt(2), np.array([1, -1, 0]) / np.sqrt(2),
            np.array([-1, 1, 0]) / np.sqrt(2), np.array([-1, -1, 0]) / np.sqrt(2),
        ]
        for i, d in enumerate(directions):
            ray_min = MAX_RANGE
            for obs_pos in self.obstacle_positions:
                to_obs = np.array([obs_pos[0], obs_pos[1], pos[2]]) - pos
                proj = np.dot(to_obs, d)
                if proj > 0:
                    perp = np.linalg.norm(to_obs - proj * d)
                    if perp < self.OBSTACLE_RADIUS + 0.5:
                        ray_min = min(ray_min, max(0.01, proj - self.OBSTACLE_RADIUS))
            info[8 + i] = np.clip(ray_min / MAX_RANGE, 0.0, 1.0)

        return info

    def _computeAdditionalInfo(self, pos, vel, rpy):
        """5-dim additional info."""
        info = np.zeros(5, dtype=np.float32)
        info[0] = np.clip((pos[2] - self.target_position[2]) / 2.0, -1.0, 1.0)  # height error
        info[1] = np.clip(np.linalg.norm(vel) / self.MAX_VELOCITY, 0.0, 1.0)     # speed
        elapsed = self.episode_steps / self.CTRL_FREQ
        info[2] = np.clip((self.EPISODE_LEN_SEC - elapsed) / self.EPISODE_LEN_SEC, 0.0, 1.0)  # time remaining
        info[3] = 0.0                                                              # collision flag (zeroed: obs leak)
        info[4] = np.clip(np.sqrt(rpy[0]**2 + rpy[1]**2) / self.MAX_TILT, 0.0, 1.0)  # tilt magnitude
        return info

    ################################################################################
    # REWARD
    ################################################################################

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return -5.0

        pos = state[:3]
        vel = state[10:13]
        reward = 0.0

        dist = np.clip(np.linalg.norm(pos - self.target_position), 0.01, 20.0)

        # 1) Distance improvement (primary dense signal, scale=10)
        improvement = np.clip(self.prev_distance_to_target - dist, -2.0, 2.0)
        reward += improvement * self.DISTANCE_REWARD_SCALE

        if dist < self.best_distance:
            self.best_distance = dist
        self.prev_distance_to_target = dist

        # 2) Near-obstacle penalty (flat -1.0, replaces gradient)
        min_obs_dist = self._get_min_obstacle_distance(pos)
        if min_obs_dist < self.SAFETY_DISTANCE:
            reward -= self.NEAR_OBSTACLE_PENALTY

        # 3) Goal reached bonus (+100, on first arrival)
        if dist <= self.GOAL_RADIUS and not self.goal_reached:
            self.goal_reached = True
            self.goal_reached_time = self.episode_steps / self.CTRL_FREQ
            reward += self.GOAL_REACHED_REWARD

        # 4) Collision penalty (softened: -10, NO termination)
        if min_obs_dist < self.COLLISION_DISTANCE:
            self.collided = True
            self.collision_count += 1
            reward += self.COLLISION_PENALTY

        # 5) Velocity-toward-goal bonus (new dense signal)
        vmag = np.linalg.norm(vel)
        if vmag > 0.1 and dist > 0.1:
            goal_dir = (self.target_position - pos) / dist
            vel_dir = vel / vmag
            vel_align = np.dot(goal_dir, vel_dir)
            if vel_align > 0.3:
                reward += vel_align * self.VEL_TOWARD_GOAL_SCALE

        # 6) Clearance bonus (reward safe corridors while progressing)
        if min_obs_dist > 1.0 and improvement > 0:
            reward += self.CLEARANCE_BONUS

        # 7) Proximity bonus (ramp when close to goal)
        if dist < 2.0:
            reward += (2.0 - dist) * self.PROXIMITY_GOAL_SCALE

        # 8) Alive + time
        reward += self.ALIVE_REWARD + self.TIME_PENALTY

        reward = np.clip(float(reward), -200.0, 500.0)
        if np.isnan(reward) or np.isinf(reward):
            return -1.0

        self.total_reward += reward
        return reward

    def _get_min_obstacle_distance(self, pos):
        min_d = float('inf')
        for obs_pos in self.obstacle_positions:
            d2d = np.linalg.norm(pos[:2] - np.array([obs_pos[0], obs_pos[1]])) - self.OBSTACLE_RADIUS
            if pos[2] < self.OBSTACLE_HEIGHT:
                min_d = min(min_d, d2d)
            else:
                min_d = min(min_d, np.sqrt(max(0, d2d)**2 + (pos[2] - self.OBSTACLE_HEIGHT)**2))
        return max(0.01, min_d)

    ################################################################################
    # TERMINATION
    ################################################################################

    def _computeTerminated(self):
        # 4-fix: collision no longer terminates — only goal arrival ends episode
        if self.goal_reached:
            return True
        return False

    def _computeTruncated(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return True
        pos = state[:3]
        rpy = state[7:10]
        # Out of bounds
        if (pos[0] < self.X_MIN - 1 or pos[0] > self.X_MAX + 1 or
            pos[1] < self.Y_MIN - 1 or pos[1] > self.Y_MAX + 1):
            return True
        # Too low / too high
        if pos[2] < self.Z_MIN or pos[2] > self.Z_MAX:
            return True
        # Excessive tilt
        if np.sqrt(rpy[0]**2 + rpy[1]**2) > self.MAX_TILT:
            return True
        # Time limit
        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        return False

    ################################################################################
    # INFO & RESET
    ################################################################################

    def _computeInfo(self):
        state = self._getDroneStateVector(0)
        pos = state[:3]
        dist = np.linalg.norm(pos - self.target_position)
        return {
            "distance_to_target": float(dist),
            "goal_reached": bool(self.goal_reached),
            "goal_reached_time": float(self.goal_reached_time) if self.goal_reached else -1.0,
            "collision": bool(self.collided),
            "collision_count": int(self.collision_count),
            "min_obstacle_distance": float(self.min_obstacle_distance),
            "best_distance": float(self.best_distance),
            "progress": float(1.0 - dist / max(self.initial_distance_to_target, 0.1)),
            "success": bool(self.goal_reached and not self.collided),
            "total_reward": float(self.total_reward),
            "episode_steps": int(self.episode_steps),
        }

    def reset(self, seed=None, options=None):
        self.prev_distance_to_target = np.linalg.norm(self.start_position - self.target_position)
        self.initial_distance_to_target = self.prev_distance_to_target
        self.best_distance = self.initial_distance_to_target
        self.goal_reached = False
        self.goal_reached_time = 0
        self.collided = False
        self.collision_count = 0
        self.min_obstacle_distance = float('inf')
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count += 1
        self.prev_action = np.zeros(4)
        return super().reset(seed=seed, options=options)

    ################################################################################
    # ACTION PREPROCESSING
    ################################################################################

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

def make_obstacle_navigation_env(rank: int = 0, seed: int = 0, gui: bool = False):
    def _init():
        env = ObstacleNavigationAviary(gui=gui, obs=ObservationType.KIN, act=ActionType.RPM)
        env.reset(seed=seed + rank)
        return env
    return _init
