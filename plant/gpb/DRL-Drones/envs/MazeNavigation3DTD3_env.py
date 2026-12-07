"""
3D Multi-Level Maze Navigation Environment for TD3 (Stable Baselines 3)
=======================================================================
Scenario 7: Drone navigates through a 3D maze with obstacles at different heights,
passing 5 checkpoints in order.

TD3 variant features a FLAT action space (Box shape=(4,)) for SubprocVecEnv
compatibility with TD3's deterministic policy.

Start:  [0, 0, 0.5]
Target: [6, 6, 1.5]

Checkpoints (must pass in order, radius 0.6m):
    CP0: [2.0, 0.5, 0.5]  - low level corridor
    CP1: [2.5, 2.5, 1.2]  - mid level
    CP2: [1.0, 4.0, 0.5]  - back down low
    CP3: [3.5, 5.0, 2.0]  - high level
    CP4: [6.0, 6.0, 1.5]  - final target

TD3 specific:
    - Override _actionSpace() -> flat Box(shape=(4,), low=-1, high=1)
    - Override _preprocessAction() -> reshape flat (4,) to (1,4) before smoothing+super()
    - Same reward as PPO baseline

Author: project authors
Date: 2026-03-03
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


class MazeNavigation3DTD3Aviary(V6RotorLag, BaseRLAviary):
    """
    Single agent RL environment for TD3: Navigate 3D maze passing 5 checkpoints.

    Uses flat action space for SubprocVecEnv / TD3 compatibility.
    TD3 produces flat (4,) actions; _preprocessAction reshapes to (1,4) for parent.
    """

    ################################################################################
    # CONFIGURATION CONSTANTS
    ################################################################################

    # Start and target positions
    START_POSITION = np.array([0.0, 0.0, 0.5])
    TARGET_POSITION = np.array([6.0, 6.0, 1.5])

    # Checkpoints
    CHECKPOINTS = [
        np.array([2.0, 0.5, 0.5]),
        np.array([2.5, 2.5, 1.2]),
        np.array([1.0, 4.0, 0.5]),
        np.array([3.5, 5.0, 2.0]),
        np.array([6.0, 6.0, 1.5]),
    ]
    CHECKPOINT_RADIUS = 0.6
    NUM_CHECKPOINTS = 5

    # Type 1: Tall columns (height=3.0m, radius=0.2m, base at z=0)
    TALL_COLUMN_POSITIONS = [
        [0.8, 0.0, 0], [1.5, 1.2, 0], [0.3, 1.5, 0], [2.0, 1.8, 0],
        [3.0, 2.0, 0], [1.8, 3.0, 0], [0.5, 3.5, 0], [2.8, 3.8, 0],
        [3.2, 4.5, 0], [1.5, 5.5, 0], [4.0, 5.5, 0], [5.0, 5.0, 0],
    ]
    TALL_COLUMN_HEIGHT = 3.0
    TALL_COLUMN_RADIUS = 0.2

    # Type 2: Low stumps (height=1.0m, radius=0.25m, base at z=0)
    LOW_STUMP_POSITIONS = [
        [1.0, 0.8, 0], [2.5, 1.5, 0], [1.5, 3.5, 0], [0.8, 4.5, 0],
        [2.5, 5.0, 0], [4.5, 6.0, 0], [3.5, 3.0, 0], [5.5, 5.5, 0],
    ]
    LOW_STUMP_HEIGHT = 1.0
    LOW_STUMP_RADIUS = 0.25

    # Type 3: Hanging bars (height=1.2m, radius=0.2m, base at z=1.5m)
    HANGING_BAR_POSITIONS = [
        [1.2, 0.5, 1.5], [2.2, 2.0, 1.5], [1.5, 2.5, 1.5], [0.5, 3.0, 1.5],
        [2.0, 4.5, 1.5], [3.0, 5.5, 1.5], [4.5, 4.5, 1.5], [5.0, 6.0, 1.5],
    ]
    HANGING_BAR_HEIGHT = 1.2
    HANGING_BAR_RADIUS = 0.2

    # Collision and safety distances
    OBSTACLE_COLLISION_DISTANCE = 0.25
    SAFETY_DISTANCE = 0.45

    # Episode length
    EPISODE_LEN_SEC = 35

    # Reward scales (same as PPO baseline)
    CHECKPOINT_REWARD = 30.0
    COMPLETION_REWARD = 300.0
    DISTANCE_SCALE = 7.0
    PROXIMITY_SCALE = 4.0
    VELOCITY_ALIGNMENT_SCALE = 2.0
    ALTITUDE_SCALE = 2.0
    COLLISION_PENALTY = -100.0
    NEAR_OBSTACLE_PENALTY_SCALE = 5.0
    TILT_PENALTY_SCALE = 0.5
    TIME_PENALTY = -0.05
    ALIVE_REWARD = 0.15

    REWARD_CLIP_MIN = -150.0
    REWARD_CLIP_MAX = 400.0

    # Boundaries
    X_MIN, X_MAX = -1.0, 8.0
    Y_MIN, Y_MAX = -1.0, 8.0
    Z_MIN, Z_MAX = 0.1, 3.0
    MAX_TILT = 1.2
    MAX_VELOCITY = 5.0

    # Action smoothing
    ACTION_SMOOTHING = 0.0  # v6: retired, the actuator model is V6RotorLag

    ################################################################################
    # INITIALIZATION
    ################################################################################

    def __init__(self,
                 gui=False,
                 obs: ObservationType = ObservationType.KIN,
                 act: ActionType = ActionType.RPM,
                 drone_model: DroneModel = DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics = Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 30,
                 record=False):
        """Initialize the 3D Maze Navigation TD3 environment."""

        # Checkpoint tracking
        self.checkpoints = [cp.copy() for cp in self.CHECKPOINTS]
        self.current_cp_index = 0
        self.checkpoints_passed = 0
        self.cp_passed_flags = [False] * self.NUM_CHECKPOINTS

        # Distance tracking
        self.prev_distance_to_cp = 10.0
        self.initial_distance_to_cp = 10.0

        # Obstacle tracking
        self.obstacle_ids = []
        self.all_obstacle_data = []
        self.min_obstacle_distance = float('inf')
        self.collided = False
        self.collision_count = 0

        # Altitude tracking
        self.prev_altitude = 0.5
        self.altitude_change_rate = 0.0

        # Episode tracking
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count = 0

        # Action smoothing (uses (1,4) shape internally)
        self.prev_action = np.zeros((1, 4))

        # GUI flag
        self._gui_enabled = gui

        if initial_xyzs is None:
            initial_xyzs = self.START_POSITION.reshape(1, 3)

        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=act
        )

        self._build_obstacle_data()

        if gui:
            print("=" * 70)
            print("3D Multi-Level Maze Navigation - TD3 Environment")
            print("=" * 70)
            print(f"  Start: {self.START_POSITION.tolist()}")
            print(f"  Target: {self.TARGET_POSITION.tolist()}")
            print(f"  Checkpoints: {self.NUM_CHECKPOINTS}")
            print(f"  Action Space: FLAT Box(4,) for TD3 compatibility")
            print(f"  Episode Length: {self.EPISODE_LEN_SEC}s")
            print("=" * 70)

    def _build_obstacle_data(self):
        """Build obstacle data list for sensor computations."""
        self.all_obstacle_data = []

        for pos in self.TALL_COLUMN_POSITIONS:
            self.all_obstacle_data.append({
                'xy': np.array([pos[0], pos[1]]),
                'radius': self.TALL_COLUMN_RADIUS,
                'z_bottom': 0.0,
                'z_top': self.TALL_COLUMN_HEIGHT,
                'center': np.array([pos[0], pos[1], self.TALL_COLUMN_HEIGHT / 2]),
                'type': 'tall'
            })

        for pos in self.LOW_STUMP_POSITIONS:
            self.all_obstacle_data.append({
                'xy': np.array([pos[0], pos[1]]),
                'radius': self.LOW_STUMP_RADIUS,
                'z_bottom': 0.0,
                'z_top': self.LOW_STUMP_HEIGHT,
                'center': np.array([pos[0], pos[1], self.LOW_STUMP_HEIGHT / 2]),
                'type': 'stump'
            })

        for pos in self.HANGING_BAR_POSITIONS:
            z_base = pos[2]
            z_center = z_base + self.HANGING_BAR_HEIGHT / 2
            self.all_obstacle_data.append({
                'xy': np.array([pos[0], pos[1]]),
                'radius': self.HANGING_BAR_RADIUS,
                'z_bottom': z_base,
                'z_top': z_base + self.HANGING_BAR_HEIGHT,
                'center': np.array([pos[0], pos[1], z_center]),
                'type': 'hanging'
            })

    ################################################################################
    # TD3 FLAT ACTION SPACE OVERRIDE
    ################################################################################

    def _actionSpace(self):
        """
        Returns FLAT action space Box(shape=(4,)) for TD3/SubprocVecEnv compatibility.

        TD3 requires a flat continuous action space. The parent class returns
        Box(shape=(num_drones, 4)) which is incompatible with TD3's policy.
        This override returns Box(shape=(4,)) and initializes the action buffer
        with the correct (1, 4) shape internally.
        """
        act_lower = -1.0 * np.ones(4, dtype=np.float32)
        act_upper = +1.0 * np.ones(4, dtype=np.float32)

        # Initialize action buffer with (num_drones, 4) shape for parent compatibility
        for i in range(self.ACTION_BUFFER_SIZE):
            self.action_buffer.append(np.zeros((self.NUM_DRONES, 4)))

        return gym.spaces.Box(low=act_lower, high=act_upper, dtype=np.float32)

    ################################################################################
    # OBSTACLES & MARKERS
    ################################################################################

    def _addObstacles(self):
        """Add all maze obstacles and visual markers."""
        super()._addObstacles()

        # Type 1: Tall columns (RED)
        for pos in self.TALL_COLUMN_POSITIONS:
            z_center = self.TALL_COLUMN_HEIGHT / 2
            col = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=self.TALL_COLUMN_RADIUS,
                height=self.TALL_COLUMN_HEIGHT,
                physicsClientId=self.CLIENT
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=self.TALL_COLUMN_RADIUS,
                length=self.TALL_COLUMN_HEIGHT,
                rgbaColor=[0.85, 0.1, 0.1, 1.0],
                physicsClientId=self.CLIENT
            )
            oid = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[pos[0], pos[1], z_center],
                physicsClientId=self.CLIENT
            )
            self.obstacle_ids.append(oid)

        # Type 2: Low stumps (ORANGE)
        for pos in self.LOW_STUMP_POSITIONS:
            z_center = self.LOW_STUMP_HEIGHT / 2
            col = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=self.LOW_STUMP_RADIUS,
                height=self.LOW_STUMP_HEIGHT,
                physicsClientId=self.CLIENT
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=self.LOW_STUMP_RADIUS,
                length=self.LOW_STUMP_HEIGHT,
                rgbaColor=[1.0, 0.55, 0.0, 1.0],
                physicsClientId=self.CLIENT
            )
            oid = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[pos[0], pos[1], z_center],
                physicsClientId=self.CLIENT
            )
            self.obstacle_ids.append(oid)

        # Type 3: Hanging bars (PURPLE)
        for pos in self.HANGING_BAR_POSITIONS:
            z_base = pos[2]
            z_center = z_base + self.HANGING_BAR_HEIGHT / 2
            col = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=self.HANGING_BAR_RADIUS,
                height=self.HANGING_BAR_HEIGHT,
                physicsClientId=self.CLIENT
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=self.HANGING_BAR_RADIUS,
                length=self.HANGING_BAR_HEIGHT,
                rgbaColor=[0.6, 0.0, 0.9, 1.0],
                physicsClientId=self.CLIENT
            )
            oid = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[pos[0], pos[1], z_center],
                physicsClientId=self.CLIENT
            )
            self.obstacle_ids.append(oid)

        # Start marker (BLUE sphere)
        sv = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.15,
            rgbaColor=[0.0, 0.3, 1.0, 0.8],
            physicsClientId=self.CLIENT
        )
        p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=sv,
            basePosition=self.START_POSITION.tolist(),
            physicsClientId=self.CLIENT
        )

        # Checkpoint markers (GREEN spheres)
        for i, cp in enumerate(self.checkpoints):
            cv = p.createVisualShape(
                p.GEOM_SPHERE, radius=self.CHECKPOINT_RADIUS,
                rgbaColor=[0.0, 0.85, 0.0, 0.35],
                physicsClientId=self.CLIENT
            )
            p.createMultiBody(
                baseMass=0, baseVisualShapeIndex=cv,
                basePosition=cp.tolist(),
                physicsClientId=self.CLIENT
            )
            p.addUserDebugText(
                f"CP{i}",
                [cp[0], cp[1], cp[2] + 0.4],
                textColorRGB=[0.0, 1.0, 0.0],
                textSize=1.2,
                physicsClientId=self.CLIENT
            )

        p.addUserDebugText(
            "TARGET",
            [self.TARGET_POSITION[0], self.TARGET_POSITION[1], self.TARGET_POSITION[2] + 0.5],
            textColorRGB=[1.0, 1.0, 0.0],
            textSize=1.4,
            physicsClientId=self.CLIENT
        )

    ################################################################################
    # OBSERVATION SPACE (50 dims)
    ################################################################################

    def _observationSpace(self):
        return gym.spaces.Box(low=-np.inf, high=np.inf, shape=(50,), dtype=np.float32)

    def _computeObs(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return np.zeros(50, dtype=np.float32)
        obs = self._buildObservation(state)
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def _buildObservation(self, state):
        """Build 50-dim observation vector."""
        MAX_XY = 10.0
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

        base_kin = np.concatenate([norm_pos_xy, [norm_pos_z], norm_rp, [norm_yaw],
                                   norm_vel_xy, [norm_vel_z], norm_ang_vel])  # 12

        cp_info = self._computeCheckpointInfo(pos, vel)      # 8
        next_cp_info = self._computeNextCPInfo(pos)          # 4
        obstacle_info = self._computeObstacleSensor3D(pos)   # 16
        flight_state = self._computeFlightState(pos, vel, rpy)  # 10

        return np.concatenate([base_kin, cp_info, next_cp_info, obstacle_info, flight_state])

    def _computeCheckpointInfo(self, pos, vel):
        MAX_DIST = 12.0
        info = np.zeros(8, dtype=np.float32)
        if self.current_cp_index < self.NUM_CHECKPOINTS:
            cp = self.checkpoints[self.current_cp_index]
            rel = cp - pos
            dist = np.linalg.norm(rel)
            info[0:3] = np.clip(rel / MAX_DIST, -1.0, 1.0)
            info[3] = np.clip(dist / MAX_DIST, 0.0, 1.0)
            if dist > 0.05:
                info[4:7] = rel / dist
            info[7] = self.current_cp_index / max(self.NUM_CHECKPOINTS - 1, 1)
        else:
            info[7] = 1.0
        return info

    def _computeNextCPInfo(self, pos):
        MAX_DIST = 12.0
        info = np.zeros(4, dtype=np.float32)
        next_idx = self.current_cp_index + 1
        if next_idx < self.NUM_CHECKPOINTS:
            cp = self.checkpoints[next_idx]
            rel = cp - pos
            dist = np.linalg.norm(rel)
            info[0:3] = np.clip(rel / MAX_DIST, -1.0, 1.0)
            info[3] = np.clip(dist / MAX_DIST, 0.0, 1.0)
        return info

    def _computeObstacleSensor3D(self, pos):
        MAX_RANGE = 5.0
        info = np.zeros(16, dtype=np.float32)
        if not self.all_obstacle_data:
            return info

        distances_3d = [max(0.01, self._compute_obstacle_distance(pos, obs))
                        for obs in self.all_obstacle_data]
        sorted_idx = np.argsort(distances_3d)

        ray_directions = [
            np.array([1.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 1.0, 0.0]) / np.sqrt(2),
            np.array([1.0, -1.0, 0.0]) / np.sqrt(2),
            np.array([-1.0, 1.0, 0.0]) / np.sqrt(2),
            np.array([-1.0, -1.0, 0.0]) / np.sqrt(2),
        ]
        for i, d in enumerate(ray_directions):
            ray_min = MAX_RANGE
            for obs in self.all_obstacle_data:
                if obs['z_bottom'] <= pos[2] <= obs['z_top']:
                    to_obs = np.array([obs['xy'][0] - pos[0], obs['xy'][1] - pos[1], 0.0])
                    proj = np.dot(to_obs, d)
                    if proj > 0:
                        perp = np.linalg.norm(to_obs - proj * d)
                        if perp < obs['radius'] + 0.3:
                            ray_min = min(ray_min, max(0.01, proj - obs['radius']))
            info[i] = np.clip(ray_min / MAX_RANGE, 0.0, 1.0)

        for i in range(min(5, len(distances_3d))):
            info[8 + i] = np.clip(distances_3d[sorted_idx[i]] / MAX_RANGE, 0.0, 1.0)

        min_dist = min(distances_3d)
        info[13] = np.clip(min_dist / MAX_RANGE, 0.0, 1.0)
        self.min_obstacle_distance = min_dist
        info[14] = np.clip(self._compute_vertical_clearance(pos, 'up') / MAX_RANGE, 0.0, 1.0)
        info[15] = np.clip(self._compute_vertical_clearance(pos, 'down') / MAX_RANGE, 0.0, 1.0)
        return info

    def _compute_obstacle_distance(self, pos, obs):
        d2d = np.linalg.norm(pos[:2] - obs['xy']) - obs['radius']
        if obs['z_bottom'] <= pos[2] <= obs['z_top']:
            return max(0.0, d2d)
        elif pos[2] < obs['z_bottom']:
            dz = obs['z_bottom'] - pos[2]
            return max(0.0, np.sqrt(max(0, d2d)**2 + dz**2))
        else:
            dz = pos[2] - obs['z_top']
            return max(0.0, np.sqrt(max(0, d2d)**2 + dz**2))

    def _compute_vertical_clearance(self, pos, direction='up'):
        MAX_CLEARANCE = 3.0
        min_clearance = MAX_CLEARANCE
        for obs in self.all_obstacle_data:
            d2d = np.linalg.norm(pos[:2] - obs['xy'])
            if d2d > obs['radius'] + 1.0:
                continue
            if direction == 'up' and obs['z_bottom'] > pos[2]:
                min_clearance = min(min_clearance, obs['z_bottom'] - pos[2])
            elif direction == 'down' and obs['z_top'] < pos[2]:
                min_clearance = min(min_clearance, pos[2] - obs['z_top'])
        if direction == 'up':
            min_clearance = min(min_clearance, self.Z_MAX - pos[2])
        else:
            min_clearance = min(min_clearance, pos[2] - self.Z_MIN)
        return max(0.0, min_clearance)

    def _computeFlightState(self, pos, vel, rpy):
        info = np.zeros(10, dtype=np.float32)
        info[0] = np.clip(np.linalg.norm(vel) / self.MAX_VELOCITY, 0.0, 1.0)
        info[1] = np.clip(pos[2] / self.Z_MAX, 0.0, 1.0)
        elapsed = self.episode_steps / self.CTRL_FREQ
        info[2] = np.clip((self.EPISODE_LEN_SEC - elapsed) / self.EPISODE_LEN_SEC, 0.0, 1.0)
        info[3] = self.checkpoints_passed / self.NUM_CHECKPOINTS
        info[4] = 1.0 if self.collided else 0.0
        info[5] = np.clip(np.sqrt(rpy[0]**2 + rpy[1]**2) / self.MAX_TILT, 0.0, 1.0)
        info[6] = np.clip(self.altitude_change_rate / 2.0, -1.0, 1.0)
        info[7] = self.checkpoints_passed / self.NUM_CHECKPOINTS
        info[8] = 1.0 if self.min_obstacle_distance < self.SAFETY_DISTANCE else 0.0
        if self.current_cp_index < self.NUM_CHECKPOINTS:
            cp_z = self.checkpoints[self.current_cp_index][2]
            info[9] = np.clip((cp_z - pos[2]) / self.Z_MAX, -1.0, 1.0)
        return info

    ################################################################################
    # REWARD COMPUTATION (same as PPO)
    ################################################################################

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return -5.0

        pos = state[:3]
        vel = state[10:13]
        rpy = state[7:10]
        reward = 0.0

        try:
            if self.current_cp_index < self.NUM_CHECKPOINTS:
                cp = self.checkpoints[self.current_cp_index]
                dist = np.clip(np.linalg.norm(pos - cp), 0.01, 20.0)

                improvement = np.clip(self.prev_distance_to_cp - dist, -2.0, 2.0)
                reward += improvement * self.DISTANCE_SCALE

                if dist < 2.0:
                    reward += (2.0 - dist) * self.PROXIMITY_SCALE
                if dist < 1.0:
                    reward += (1.0 - dist) * 6.0

                if dist < self.CHECKPOINT_RADIUS:
                    if not self.cp_passed_flags[self.current_cp_index]:
                        self.cp_passed_flags[self.current_cp_index] = True
                        self.checkpoints_passed += 1
                        reward += self.CHECKPOINT_REWARD
                        print(f"  TD3 CP{self.current_cp_index} reached! "
                              f"Total: {self.checkpoints_passed}/{self.NUM_CHECKPOINTS}")
                        self.current_cp_index += 1
                        if self.current_cp_index < self.NUM_CHECKPOINTS:
                            next_cp = self.checkpoints[self.current_cp_index]
                            self.prev_distance_to_cp = np.linalg.norm(pos - next_cp)
                        if self.checkpoints_passed >= self.NUM_CHECKPOINTS:
                            reward += self.COMPLETION_REWARD
                            print("  TD3: ALL CHECKPOINTS PASSED!")
                    dist = np.linalg.norm(
                        pos - self.checkpoints[min(self.current_cp_index, self.NUM_CHECKPOINTS - 1)])
                else:
                    self.prev_distance_to_cp = dist

                vmag = np.linalg.norm(vel)
                if vmag > 0.1 and dist > self.CHECKPOINT_RADIUS:
                    target_cp = self.checkpoints[min(self.current_cp_index, self.NUM_CHECKPOINTS - 1)]
                    direction = target_cp - pos
                    dnorm = np.linalg.norm(direction)
                    if dnorm > 0.05:
                        alignment = np.dot(vel / vmag, direction / dnorm)
                        reward += np.clip(alignment, -1.0, 1.0) * self.VELOCITY_ALIGNMENT_SCALE

                cp_z = cp[2] if self.current_cp_index < self.NUM_CHECKPOINTS else self.TARGET_POSITION[2]
                alt_diff = abs(pos[2] - cp_z)
                if dist > 3.0:
                    reward -= alt_diff * self.ALTITUDE_SCALE
                else:
                    if alt_diff < 1.0:
                        reward += (1.0 - alt_diff) * 3.0

            # Smooth altitude change
            self.altitude_change_rate = pos[2] - self.prev_altitude
            alt_jerk = abs(self.altitude_change_rate)
            if alt_jerk < 0.05:
                reward += 0.3
            elif alt_jerk > 0.3:
                reward -= alt_jerk * 1.0
            self.prev_altitude = pos[2]

            # Obstacle collision
            min_dist = self._get_min_obstacle_dist_3d(pos)
            if min_dist < self.OBSTACLE_COLLISION_DISTANCE:
                if not self.collided:
                    self.collided = True
                    self.collision_count += 1
                    reward += self.COLLISION_PENALTY
            elif min_dist < self.SAFETY_DISTANCE:
                ratio = (self.SAFETY_DISTANCE - min_dist) / self.SAFETY_DISTANCE
                reward -= ratio * self.NEAR_OBSTACLE_PENALTY_SCALE

            reward -= (abs(rpy[0]) + abs(rpy[1])) * self.TILT_PENALTY_SCALE
            reward += self.TIME_PENALTY + self.ALIVE_REWARD

            reward = np.clip(float(reward), self.REWARD_CLIP_MIN, self.REWARD_CLIP_MAX)
            if np.isnan(reward) or np.isinf(reward):
                return -1.0

            self.total_reward += reward

        except Exception as e:
            print(f"TD3 Reward error: {e}")
            return -1.0

        return reward

    def _get_min_obstacle_dist_3d(self, pos):
        if not self.all_obstacle_data:
            return float('inf')
        distances = [self._compute_obstacle_distance(pos, obs) for obs in self.all_obstacle_data]
        min_d = min(distances)
        self.min_obstacle_distance = min_d
        return max(0.01, min_d)

    ################################################################################
    # TERMINATION
    ################################################################################

    def _computeTerminated(self):
        if self.collided:
            return True
        if self.checkpoints_passed >= self.NUM_CHECKPOINTS:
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

    ################################################################################
    # INFO & RESET
    ################################################################################

    def _computeInfo(self):
        state = self._getDroneStateVector(0)
        pos = state[:3]
        dist_to_cp = 0.0
        if self.current_cp_index < self.NUM_CHECKPOINTS:
            dist_to_cp = float(np.linalg.norm(pos - self.checkpoints[self.current_cp_index]))
        return {
            "checkpoints_passed": int(self.checkpoints_passed),
            "current_cp_index": int(self.current_cp_index),
            "cp_passed_flags": self.cp_passed_flags.copy(),
            "collision": bool(self.collided),
            "collision_count": int(self.collision_count),
            "distance_to_checkpoint": float(dist_to_cp),
            "min_obstacle_distance": float(self.min_obstacle_distance),
            "altitude": float(pos[2]),
            "success": bool(self.checkpoints_passed >= self.NUM_CHECKPOINTS),
            "total_reward": float(self.total_reward),
            "episode_steps": int(self.episode_steps),
        }

    def reset(self, seed=None, options=None):
        self.current_cp_index = 0
        self.checkpoints_passed = 0
        self.cp_passed_flags = [False] * self.NUM_CHECKPOINTS
        self.prev_distance_to_cp = float(np.linalg.norm(
            self.START_POSITION - self.checkpoints[0]))
        self.initial_distance_to_cp = self.prev_distance_to_cp
        self.min_obstacle_distance = float('inf')
        self.collided = False
        self.collision_count = 0
        self.prev_altitude = self.START_POSITION[2]
        self.altitude_change_rate = 0.0
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count += 1
        self.prev_action = np.zeros((1, 4))
        return super().reset(seed=seed, options=options)

    ################################################################################
    # TD3 ACTION PREPROCESSING (flat -> (1,4))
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

def make_maze_3d_td3_env(rank: int = 0, seed: int = 0, gui: bool = False):
    """Factory function to create a MazeNavigation3DTD3Aviary environment."""
    def _init():
        env = MazeNavigation3DTD3Aviary(
            gui=gui,
            obs=ObservationType.KIN,
            act=ActionType.RPM
        )
        env.reset(seed=seed + rank)
        return env
    return _init
