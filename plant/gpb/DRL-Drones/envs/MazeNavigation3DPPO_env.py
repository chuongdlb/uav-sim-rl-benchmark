"""
3D Multi-Level Maze Navigation Environment for PPO (Stable Baselines 3)
=======================================================================
Scenario 7: Drone navigates through a 3D maze with obstacles at different heights,
passing 5 checkpoints in order.

Start:  [0, 0, 0.5]
Target: [6, 6, 1.5]

Checkpoints (must pass in order, radius 0.6m):
    CP0: [2.0, 0.5, 0.5]  - low level corridor
    CP1: [2.5, 2.5, 1.2]  - mid level
    CP2: [1.0, 4.0, 0.5]  - back down low
    CP3: [3.5, 5.0, 2.0]  - high level
    CP4: [6.0, 6.0, 1.5]  - final target

Obstacles (~28 total, 3 types):
    Type 1 - Tall columns (height=3.0m, radius=0.2m): 12 obstacles
    Type 2 - Low stumps (height=1.0m, radius=0.25m): 8 obstacles
    Type 3 - Hanging bars (height=1.2m, radius=0.2m, base at z=1.5m): 8 obstacles

Observation: 50 dimensions
Action: RPM (4 motors)
Algorithm: PPO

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


class MazeNavigation3DAviary(V6RotorLag, BaseRLAviary):
    """
    Single agent RL environment: Navigate 3D maze passing 5 checkpoints in order.

    The drone must navigate through a complex 3D maze with three types of obstacles:
    - Tall columns (full-height blockers): drone must navigate around them
    - Low stumps: drone can fly OVER them
    - Hanging bars: drone must fly UNDER them

    Sequential checkpoints enforce a specific navigation path through the maze.
    """

    ################################################################################
    # CONFIGURATION CONSTANTS
    ################################################################################

    # Start and target positions
    START_POSITION = np.array([0.0, 0.0, 0.5])
    TARGET_POSITION = np.array([6.0, 6.0, 1.5])

    # Checkpoints (must pass in order)
    CHECKPOINTS = [
        np.array([2.0, 0.5, 0.5]),   # CP0 - low level corridor
        np.array([2.5, 2.5, 1.2]),   # CP1 - mid level
        np.array([1.0, 4.0, 0.5]),   # CP2 - back down low
        np.array([3.5, 5.0, 2.0]),   # CP3 - high level
        np.array([6.0, 6.0, 1.5]),   # CP4 - final target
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

    # 4-fix reward redesign
    CHECKPOINT_REWARD = 30.0
    COMPLETION_REWARD = 300.0
    PROGRESS_WEIGHT = 15.0        # Y-ratchet (lower for zigzag)
    LATERAL_HOMING_WEIGHT = 5.0   # XZ homing near checkpoint Y
    LATERAL_HOMING_Y_BAND = 1.5   # Y-distance band for lateral homing
    COLLISION_PENALTY = -15.0     # Softened (was -100)
    NEAR_OBSTACLE_PENALTY = 1.0   # Flat penalty
    TIME_PENALTY = -0.02
    RANDOM_START_CP_PROB = 0.5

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
        """Initialize the 3D Maze Navigation PPO environment."""

        # Checkpoint tracking
        self.checkpoints = [cp.copy() for cp in self.CHECKPOINTS]
        self.current_cp_index = 0
        self.checkpoints_passed = 0
        self.cp_passed_flags = [False] * self.NUM_CHECKPOINTS

        # 4-fix: Y-ratchet + lateral homing state
        self._max_y_reached = 0.0
        self._prev_pos = self.START_POSITION.copy()
        self._prev_xz_dist = 0.0
        self._episode_start_cp = 0

        # Altitude tracking (kept for observation, not used in reward)
        self.prev_altitude = 0.5
        self.altitude_change_rate = 0.0

        # Obstacle tracking
        self.obstacle_ids = []
        self.all_obstacle_data = []  # list of (pos, radius, z_bottom, z_top)
        self.min_obstacle_distance = float('inf')
        self.collided = False
        self.collision_count = 0

        # Episode tracking
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count = 0

        # Action smoothing
        self.prev_action = np.zeros(4)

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

        # Build obstacle data structure after super().__init__
        self._build_obstacle_data()

        if gui:
            print("=" * 70)
            print("3D Multi-Level Maze Navigation - PPO Environment")
            print("=" * 70)
            print(f"  Start: {self.START_POSITION.tolist()}")
            print(f"  Target: {self.TARGET_POSITION.tolist()}")
            print(f"  Checkpoints: {self.NUM_CHECKPOINTS}")
            for i, cp in enumerate(self.checkpoints):
                print(f"    CP{i}: {cp.tolist()}")
            print(f"  Episode Length: {self.EPISODE_LEN_SEC}s")
            print(f"  Observation: 50 dims")
            print("=" * 70)

    def _build_obstacle_data(self):
        """Build obstacle data list for sensor computations."""
        self.all_obstacle_data = []

        # Type 1: Tall columns
        for pos in self.TALL_COLUMN_POSITIONS:
            center = [pos[0], pos[1], self.TALL_COLUMN_HEIGHT / 2]
            self.all_obstacle_data.append({
                'xy': np.array([pos[0], pos[1]]),
                'radius': self.TALL_COLUMN_RADIUS,
                'z_bottom': 0.0,
                'z_top': self.TALL_COLUMN_HEIGHT,
                'center': np.array(center),
                'type': 'tall'
            })

        # Type 2: Low stumps
        for pos in self.LOW_STUMP_POSITIONS:
            center = [pos[0], pos[1], self.LOW_STUMP_HEIGHT / 2]
            self.all_obstacle_data.append({
                'xy': np.array([pos[0], pos[1]]),
                'radius': self.LOW_STUMP_RADIUS,
                'z_bottom': 0.0,
                'z_top': self.LOW_STUMP_HEIGHT,
                'center': np.array(center),
                'type': 'stump'
            })

        # Type 3: Hanging bars
        for pos in self.HANGING_BAR_POSITIONS:
            z_base = pos[2]
            z_center = z_base + self.HANGING_BAR_HEIGHT / 2
            center = [pos[0], pos[1], z_center]
            self.all_obstacle_data.append({
                'xy': np.array([pos[0], pos[1]]),
                'radius': self.HANGING_BAR_RADIUS,
                'z_bottom': z_base,
                'z_top': z_base + self.HANGING_BAR_HEIGHT,
                'center': np.array(center),
                'type': 'hanging'
            })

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

        # Target marker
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

        # === BASE KIN (12 dims) ===
        norm_pos_xy = np.clip(pos[:2], -MAX_XY, MAX_XY) / MAX_XY
        norm_pos_z = np.clip(pos[2], 0.05, MAX_Z) / MAX_Z
        norm_rp = np.clip(rpy[:2], -MAX_TILT, MAX_TILT) / MAX_TILT
        norm_yaw = np.clip(rpy[2], -np.pi, np.pi) / np.pi
        norm_vel_xy = np.clip(vel[:2], -MAX_VEL_XY, MAX_VEL_XY) / MAX_VEL_XY
        norm_vel_z = np.clip(vel[2], -MAX_VEL_Z, MAX_VEL_Z) / MAX_VEL_Z
        ang_norm = np.linalg.norm(ang_vel)
        norm_ang_vel = ang_vel / max(ang_norm, 2.0) if ang_norm > 1e-6 else ang_vel.copy()

        base_kin = np.concatenate([
            norm_pos_xy,           # 2
            [norm_pos_z],          # 1
            norm_rp,               # 2
            [norm_yaw],            # 1
            norm_vel_xy,           # 2
            [norm_vel_z],          # 1
            norm_ang_vel           # 3
        ])  # 12

        # === CHECKPOINT INFO (8 dims) ===
        cp_info = self._computeCheckpointInfo(pos, vel)  # 8

        # === NEXT CHECKPOINT (4 dims) ===
        next_cp_info = self._computeNextCPInfo(pos)  # 4

        # === 3D OBSTACLE SENSOR (16 dims) ===
        obstacle_info = self._computeObstacleSensor3D(pos)  # 16

        # === FLIGHT STATE (10 dims) ===
        flight_state = self._computeFlightState(pos, vel, rpy)  # 10

        obs = np.concatenate([base_kin, cp_info, next_cp_info, obstacle_info, flight_state])
        return obs  # 50

    def _computeCheckpointInfo(self, pos, vel):
        """8-dim current checkpoint information."""
        MAX_DIST = 12.0
        info = np.zeros(8, dtype=np.float32)

        if self.current_cp_index < self.NUM_CHECKPOINTS:
            cp = self.checkpoints[self.current_cp_index]
            rel = cp - pos
            dist = np.linalg.norm(rel)

            # rel_pos normalized (3)
            info[0:3] = np.clip(rel / MAX_DIST, -1.0, 1.0)
            # distance (1)
            info[3] = np.clip(dist / MAX_DIST, 0.0, 1.0)
            # direction (3)
            if dist > 0.05:
                info[4:7] = rel / dist
            # cp_index_norm (1)
            info[7] = self.current_cp_index / max(self.NUM_CHECKPOINTS - 1, 1)
        else:
            info[7] = 1.0

        return info

    def _computeNextCPInfo(self, pos):
        """4-dim next checkpoint info (lookahead)."""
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
        """
        16-dim 3D obstacle sensor:
        - 8 directional rays at current height (front, back, left, right, diagonals)
        - 5 nearest obstacle distances
        - min_obstacle_dist (1)
        - vertical_clearance_above (1)
        - vertical_clearance_below (1)
        """
        MAX_RANGE = 5.0
        info = np.zeros(16, dtype=np.float32)

        if not self.all_obstacle_data:
            return info

        # Compute 3D distances to all obstacles
        distances_3d = []
        for obs in self.all_obstacle_data:
            d = self._compute_obstacle_distance(pos, obs)
            distances_3d.append(max(0.01, d))

        sorted_idx = np.argsort(distances_3d)

        # 8 directional rays at current height
        ray_directions = [
            np.array([1.0, 0.0, 0.0]),                          # front
            np.array([-1.0, 0.0, 0.0]),                         # back
            np.array([0.0, -1.0, 0.0]),                         # left
            np.array([0.0, 1.0, 0.0]),                          # right
            np.array([1.0, 1.0, 0.0]) / np.sqrt(2),             # front-right
            np.array([1.0, -1.0, 0.0]) / np.sqrt(2),            # front-left
            np.array([-1.0, 1.0, 0.0]) / np.sqrt(2),            # back-right
            np.array([-1.0, -1.0, 0.0]) / np.sqrt(2),           # back-left
        ]
        for i, d in enumerate(ray_directions):
            ray_min = MAX_RANGE
            for obs in self.all_obstacle_data:
                # Only check obstacles that overlap with current height
                if obs['z_bottom'] <= pos[2] <= obs['z_top']:
                    to_obs = np.array([obs['xy'][0] - pos[0], obs['xy'][1] - pos[1], 0.0])
                    proj = np.dot(to_obs, d)
                    if proj > 0:
                        perp = np.linalg.norm(to_obs - proj * d)
                        if perp < obs['radius'] + 0.3:
                            ray_min = min(ray_min, max(0.01, proj - obs['radius']))
            info[i] = np.clip(ray_min / MAX_RANGE, 0.0, 1.0)

        # Top 5 nearest obstacle distances (dims 8-12)
        for i in range(min(5, len(distances_3d))):
            info[8 + i] = np.clip(distances_3d[sorted_idx[i]] / MAX_RANGE, 0.0, 1.0)

        # Min obstacle distance (dim 13)
        min_dist = min(distances_3d)
        info[13] = np.clip(min_dist / MAX_RANGE, 0.0, 1.0)
        self.min_obstacle_distance = min_dist

        # Vertical clearance above (dim 14)
        clearance_above = self._compute_vertical_clearance(pos, direction='up')
        info[14] = np.clip(clearance_above / MAX_RANGE, 0.0, 1.0)

        # Vertical clearance below (dim 15)
        clearance_below = self._compute_vertical_clearance(pos, direction='down')
        info[15] = np.clip(clearance_below / MAX_RANGE, 0.0, 1.0)

        return info

    def _compute_obstacle_distance(self, pos, obs):
        """Compute 3D distance from drone to an obstacle cylinder."""
        d2d = np.linalg.norm(pos[:2] - obs['xy']) - obs['radius']

        # Check vertical overlap
        if obs['z_bottom'] <= pos[2] <= obs['z_top']:
            # Drone is at same height as obstacle
            return max(0.0, d2d)
        elif pos[2] < obs['z_bottom']:
            # Drone is below obstacle
            dz = obs['z_bottom'] - pos[2]
            return max(0.0, np.sqrt(max(0, d2d)**2 + dz**2))
        else:
            # Drone is above obstacle
            dz = pos[2] - obs['z_top']
            return max(0.0, np.sqrt(max(0, d2d)**2 + dz**2))

    def _compute_vertical_clearance(self, pos, direction='up'):
        """Compute vertical clearance above or below drone."""
        MAX_CLEARANCE = 3.0
        min_clearance = MAX_CLEARANCE

        for obs in self.all_obstacle_data:
            # Check if obstacle is in proximity horizontally
            d2d = np.linalg.norm(pos[:2] - obs['xy'])
            if d2d > obs['radius'] + 1.0:
                continue

            if direction == 'up':
                # Distance to bottom of obstacles above
                if obs['z_bottom'] > pos[2]:
                    clearance = obs['z_bottom'] - pos[2]
                    min_clearance = min(min_clearance, clearance)
            else:
                # Distance to top of obstacles below
                if obs['z_top'] < pos[2]:
                    clearance = pos[2] - obs['z_top']
                    min_clearance = min(min_clearance, clearance)

        # Also account for floor and ceiling
        if direction == 'up':
            ceiling_clearance = self.Z_MAX - pos[2]
            min_clearance = min(min_clearance, ceiling_clearance)
        else:
            floor_clearance = pos[2] - self.Z_MIN
            min_clearance = min(min_clearance, floor_clearance)

        return max(0.0, min_clearance)

    def _computeFlightState(self, pos, vel, rpy):
        """10-dim flight state information."""
        info = np.zeros(10, dtype=np.float32)

        # speed (1)
        info[0] = np.clip(np.linalg.norm(vel) / self.MAX_VELOCITY, 0.0, 1.0)

        # altitude_normalized (1)
        info[1] = np.clip(pos[2] / self.Z_MAX, 0.0, 1.0)

        # time_remaining (1)
        elapsed = self.episode_steps / self.CTRL_FREQ
        info[2] = np.clip((self.EPISODE_LEN_SEC - elapsed) / self.EPISODE_LEN_SEC, 0.0, 1.0)

        # checkpoints_passed_norm (zeroed: obs leak — reward signal)
        info[3] = 0.0

        # collision_flag (zeroed: obs leak — reward signal)
        info[4] = 0.0

        # tilt_mag (1)
        info[5] = np.clip(np.sqrt(rpy[0]**2 + rpy[1]**2) / self.MAX_TILT, 0.0, 1.0)

        # altitude_change_rate (1)
        info[6] = np.clip(self.altitude_change_rate / 2.0, -1.0, 1.0)

        # progress (zeroed: obs leak — reward signal)
        info[7] = 0.0

        # near_obstacle_flag (1)
        info[8] = 1.0 if self.min_obstacle_distance < self.SAFETY_DISTANCE else 0.0

        # altitude_to_next_cp (1)
        if self.current_cp_index < self.NUM_CHECKPOINTS:
            cp_z = self.checkpoints[self.current_cp_index][2]
            info[9] = np.clip((cp_z - pos[2]) / self.Z_MAX, -1.0, 1.0)

        return info

    ################################################################################
    # REWARD COMPUTATION
    ################################################################################

    def _computeReward(self):
        """4-fix reward: Y-ratchet + lateral homing + soft collision."""
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return -5.0

        pos = state[:3]
        reward = 0.0
        active = self.current_cp_index < self.NUM_CHECKPOINTS

        # Fix 1: Y-ratchet progress
        if active:
            delta_y = max(pos[1] - self._max_y_reached, 0.0)
            reward += self.PROGRESS_WEIGHT * delta_y
        self._max_y_reached = max(self._max_y_reached, pos[1])

        # Fix 1 (cont.): Lateral homing when near checkpoint Y
        cp_idx = min(self.current_cp_index, self.NUM_CHECKPOINTS - 1)
        cp = self.checkpoints[cp_idx]
        if active and abs(pos[1] - cp[1]) < self.LATERAL_HOMING_Y_BAND:
            xz_dist = np.sqrt((pos[0] - cp[0])**2 + (pos[2] - cp[2])**2)
            xz_improve = self._prev_xz_dist - xz_dist
            reward += np.clip(xz_improve * self.LATERAL_HOMING_WEIGHT, -5.0, 5.0)
            self._prev_xz_dist = xz_dist

        # Checkpoint reaching
        if active:
            for cp_i in range(self.NUM_CHECKPOINTS):
                if self.cp_passed_flags[cp_i]:
                    continue
                if cp_i != self.current_cp_index:
                    continue
                cp_pos = self.checkpoints[cp_i]
                if np.linalg.norm(pos - cp_pos) < self.CHECKPOINT_RADIUS:
                    self.cp_passed_flags[cp_i] = True
                    self.checkpoints_passed += 1
                    self.current_cp_index += 1
                    reward += self.CHECKPOINT_REWARD
                    if self.checkpoints_passed >= self.NUM_CHECKPOINTS:
                        reward += self.COMPLETION_REWARD
                    else:
                        # Reset XZ tracking for next checkpoint
                        next_cp = self.checkpoints[min(self.current_cp_index,
                                                        self.NUM_CHECKPOINTS - 1)]
                        self._prev_xz_dist = np.sqrt(
                            (pos[0] - next_cp[0])**2 + (pos[2] - next_cp[2])**2)

        # Update tracking state
        self._prev_pos = pos.copy()
        self.altitude_change_rate = pos[2] - self.prev_altitude
        self.prev_altitude = pos[2]

        # Fix 2: Soft collision — penalty only, non-terminating
        min_dist = self._get_min_obstacle_dist_3d(pos)
        if min_dist < self.SAFETY_DISTANCE:
            reward -= self.NEAR_OBSTACLE_PENALTY
        if min_dist < self.OBSTACLE_COLLISION_DISTANCE:
            self.collided = True
            self.collision_count += 1
            reward += self.COLLISION_PENALTY  # -15

        # Time penalty
        reward += self.TIME_PENALTY

        reward = np.clip(float(reward), -200.0, 600.0)
        if np.isnan(reward) or np.isinf(reward):
            return -1.0
        self.total_reward += reward
        return reward

    def _get_min_obstacle_dist_3d(self, pos):
        """Get minimum 3D distance to all obstacles."""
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
        """4-fix: collision no longer terminates — only maze completion."""
        if self.checkpoints_passed >= self.NUM_CHECKPOINTS:
            return True
        return False

    def _computeTruncated(self):
        """Truncate on OOB, NaN, tilt, or time limit."""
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
        self.cp_passed_flags = [False] * self.NUM_CHECKPOINTS
        self.min_obstacle_distance = float('inf')
        self.collided = False
        self.collision_count = 0
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count += 1
        self.prev_action = np.zeros(4)

        # Fix 3: Random start-checkpoint curriculum
        if np.random.random() < self.RANDOM_START_CP_PROB:
            start_cp = np.random.randint(0, self.NUM_CHECKPOINTS)
        else:
            start_cp = 0

        self.current_cp_index = start_cp
        self.checkpoints_passed = start_cp
        self._episode_start_cp = start_cp
        for i in range(start_cp):
            self.cp_passed_flags[i] = True

        # Spawn position: near previous checkpoint or origin
        if start_cp > 0:
            prev_cp = self.checkpoints[start_cp - 1]
            spawn_pos = np.array([prev_cp[0], prev_cp[1] + 0.3, prev_cp[2]])
        else:
            spawn_pos = self.START_POSITION.copy()

        self._max_y_reached = spawn_pos[1]
        self._prev_pos = spawn_pos.copy()

        # Init XZ distance to target checkpoint
        target_cp = self.checkpoints[min(start_cp, self.NUM_CHECKPOINTS - 1)]
        self._prev_xz_dist = np.sqrt(
            (spawn_pos[0] - target_cp[0])**2 + (spawn_pos[2] - target_cp[2])**2)

        obs_info = super().reset(seed=seed, options=options)

        # Override drone position for curriculum spawn
        if start_cp > 0:
            spawn_quat = p.getQuaternionFromEuler([0, 0, 0])
            p.resetBasePositionAndOrientation(
                self.DRONE_IDS[0], spawn_pos.tolist(), spawn_quat,
                physicsClientId=self.CLIENT
            )
            p.resetBaseVelocity(
                self.DRONE_IDS[0], [0, 0, 0], [0, 0, 0],
                physicsClientId=self.CLIENT
            )

        return obs_info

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

def make_maze_3d_env(rank: int = 0, seed: int = 0, gui: bool = False):
    """Factory function to create a MazeNavigation3DAviary environment."""
    def _init():
        env = MazeNavigation3DAviary(
            gui=gui,
            obs=ObservationType.KIN,
            act=ActionType.RPM
        )
        env.reset(seed=seed + rank)
        return env
    return _init
