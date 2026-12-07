"""
RandomWaypoint Environment for PPO
==================================
Kịch bản: Drone bay từ điểm bắt đầu đến một waypoint NGẪU NHIÊN,
sau đó giữ thăng bằng trong vùng waypoint trong một khoảng thời gian cố định.

Đặc điểm:
- Waypoint NGẪU NHIÊN mỗi episode (tọa độ x, y, z thay đổi trong khoảng cố định)
- Sử dụng KIN observation type
- Sử dụng RPM action type  
- Reward function được thiết kế cho việc bay tới waypoint và hover ổn định
- Hỗ trợ vectorized environment (SubprocVecEnv)
- KHÔNG có curriculum learning (waypoint random từ đầu)

Author: project authors
Date: 2026-02-03
"""

import os
import numpy as np
import pybullet as p
import gymnasium as gym

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


try:
    from .v6_actuation import V6RotorLag
except ImportError:
    from v6_actuation import V6RotorLag


class RandomWaypointAviary(V6RotorLag, BaseRLAviary):
    """
    Single agent RL environment: Fly to a RANDOM waypoint and hover stable.
    
    Kịch bản:
    1. Drone bắt đầu từ vị trí [0, 0, 0.5]
    2. Waypoint được sinh NGẪU NHIÊN mỗi episode trong khoảng:
       - X: [WAYPOINT_X_MIN, WAYPOINT_X_MAX]
       - Y: [WAYPOINT_Y_MIN, WAYPOINT_Y_MAX]
       - Z: [WAYPOINT_Z_MIN, WAYPOINT_Z_MAX]
    3. Khi vào vùng waypoint (radius), giữ thăng bằng
    4. Nếu hover thành công trong REQUIRED_HOVER_TIME giây -> thành công
    
    Observation:
    - Base KIN observation (12 dim): pos, rpy, vel, ang_vel (normalized)
    - Waypoint info (14 dim): relative_pos, distance, in_radius, hover_progress, etc.
    
    Action:
    - RPM values cho 4 motor (normalized [-1, 1])
    """

    ################################################################################
    # CONFIGURATION CONSTANTS
    ################################################################################
    
    # ═══════════════════════════════════════════════════════════════════════════
    # RANDOM WAYPOINT CONFIGURATION
    # Waypoint sẽ được sinh ngẫu nhiên trong khoảng này mỗi episode
    # ═══════════════════════════════════════════════════════════════════════════
    
    # X coordinate range (meters)
    WAYPOINT_X_MIN = 1.0
    WAYPOINT_X_MAX = 5.0
    
    # Y coordinate range (meters)
    WAYPOINT_Y_MIN = 1.0
    WAYPOINT_Y_MAX = 5.0
    
    # Z coordinate range (altitude, meters)
    WAYPOINT_Z_MIN = 1.0
    WAYPOINT_Z_MAX = 3.5
    
    # Waypoint radius for success check
    WAYPOINT_RADIUS = 0.5  # meters
    
    # ═══════════════════════════════════════════════════════════════════════════
    # HOVER CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    REQUIRED_HOVER_TIME = 1.5  # Seconds to hover for success
    MAX_HOVER_VELOCITY = 0.4  # Max velocity during hover (m/s)
    MAX_HOVER_ANGULAR_VELOCITY = 0.8  # Max angular velocity during hover (rad/s)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EPISODE CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    EPISODE_LEN_SEC = 20  # 20 seconds max per episode
    
    # ═══════════════════════════════════════════════════════════════════════════
    # REWARD CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Main rewards
    DISTANCE_REWARD_WEIGHT = 10.0  # Reward for getting closer to waypoint
    HOVER_REWARD_WEIGHT = 5.0  # Reward for stable hovering
    STABILITY_REWARD_WEIGHT = 2.0  # Reward for keeping drone level
    ALIVE_REWARD = 0.3  # Small reward for staying alive
    APPROACH_REWARD_WEIGHT = 3.0  # Reward for moving toward waypoint
    
    # Bonuses
    WAYPOINT_REACH_BONUS = 15.0  # One-time bonus for reaching waypoint
    MISSION_COMPLETE_BONUS = 100.0  # Final success bonus
    
    # Penalties
    CRASH_PENALTY = -50.0  # Penalty for crashing
    TILT_PENALTY_WEIGHT = 2.0  # Penalty for excessive tilt
    VELOCITY_PENALTY_WEIGHT = 1.5  # Penalty for excessive velocity
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ENVIRONMENT BOUNDARIES
    # ═══════════════════════════════════════════════════════════════════════════
    
    XY_BOUND = 8.0  # Max X/Y distance from origin (meters)
    Z_MIN = 0.05  # Crash threshold (meters)
    Z_MAX = 5.0  # Max altitude (meters)
    MAX_TILT = 1.2  # 1.2 rad, harmonised across all four stacks (2026-09-12)
    # v6 unification 2026-09-20: MAX_VELOCITY retired with the speed kill below (it killed at
    # MAX_VELOCITY * 1.5 = 4.5 m/s). No other stack kills on speed. DESIRED_VELOCITY stays.
    DESIRED_VELOCITY = 1.2  # Target cruise velocity (m/s)
    
    ################################################################################
    # INITIALIZATION
    ################################################################################

    def __init__(self,
                 drone_model: DroneModel = DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics = Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 30,
                 gui=False,
                 record=False,
                 obs: ObservationType = ObservationType.KIN,
                 act: ActionType = ActionType.RPM
                 ):
        """
        Initialize the RandomWaypoint environment.
        
        Parameters
        ----------
        drone_model : DroneModel
            Loại drone (mặc định CF2X - Crazyflie 2.x)
        initial_xyzs : np.array, optional
            Vị trí bắt đầu của drone
        initial_rpys : np.array, optional  
            Góc roll, pitch, yaw ban đầu
        physics : Physics
            Physics engine (PyBullet)
        pyb_freq : int
            Tần số simulation (Hz)
        ctrl_freq : int
            Tần số control (Hz)
        gui : bool
            Bật/tắt GUI visualization
        record : bool
            Bật/tắt recording video
        obs : ObservationType
            Loại observation (KIN)
        act : ActionType
            Loại action (RPM)
        """
        
        # Initialize base observation dimension holder
        self._base_obs_dim = None
        
        # Random number generator for reproducibility
        self.np_random = np.random.default_rng()
        
        # Generate initial random waypoint
        self.target_waypoint = self._generate_random_waypoint()
        self.waypoint_radius = self.WAYPOINT_RADIUS
        
        # Hover tracking
        self.required_hover_steps = int(self.REQUIRED_HOVER_TIME * ctrl_freq)
        self.hover_counter = 0
        self.hover_start_time = None
        self.reached_waypoint = False
        self.first_reach = False  # Flag để chỉ bonus 1 lần
        
        # Distance tracking cho shaped reward
        self.prev_distance = 10.0
        self.initial_distance = 10.0
        self.best_distance = 10.0
        
        # Episode tracking
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count = 0
        
        # Action smoothing
        self.prev_action = np.array([0.0, 0.0, 0.0, 0.0])  # Neutral = hover
        self.action_smoothing = 0.0  # v6: retired -- the rotor lag in V6RotorLag is the actuator model; an EMA here would be a second filter in series (was 0.3)
        
        # Altitude tracking
        self.reached_altitude = False
        self.prev_altitude_error = 2.5
        
        # Waypoint marker IDs (for GUI update)
        self.waypoint_id = None
        self.outer_radius_id = None
        self.center_marker_id = None
        self.guide_line_ids = []
        
        # Store GUI flag
        self._gui_enabled = gui
        
        # Call parent constructor
        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=initial_xyzs if initial_xyzs is not None else np.array([[0, 0, 0.5]]),
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=act
        )
        
        if gui:
            print(f"═══════════════════════════════════════════════════════════")
            print(f"RandomWaypoint PPO Environment - RANDOM WAYPOINT MODE")
            print(f"═══════════════════════════════════════════════════════════")
            print(f"  Algorithm: PPO")
            print(f"  Waypoint: RANDOM each episode")
            print(f"  X Range: [{self.WAYPOINT_X_MIN}, {self.WAYPOINT_X_MAX}]m")
            print(f"  Y Range: [{self.WAYPOINT_Y_MIN}, {self.WAYPOINT_Y_MAX}]m")
            print(f"  Z Range: [{self.WAYPOINT_Z_MIN}, {self.WAYPOINT_Z_MAX}]m")
            print(f"  Current Waypoint: {self.target_waypoint}")
            print(f"  Waypoint Radius: {self.waypoint_radius}m")
            print(f"  Required Hover Time: {self.REQUIRED_HOVER_TIME}s ({self.required_hover_steps} steps)")
            print(f"  Max Episode Length: {self.EPISODE_LEN_SEC}s")
            print(f"═══════════════════════════════════════════════════════════")

    ################################################################################
    # RANDOM WAYPOINT GENERATION
    ################################################################################
    
    def _generate_random_waypoint(self) -> np.ndarray:
        """
        Generate a random waypoint within the configured bounds.
        
        Returns
        -------
        np.ndarray
            Random waypoint [x, y, z]
        """
        x = self.np_random.uniform(self.WAYPOINT_X_MIN, self.WAYPOINT_X_MAX)
        y = self.np_random.uniform(self.WAYPOINT_Y_MIN, self.WAYPOINT_Y_MAX)
        z = self.np_random.uniform(self.WAYPOINT_Z_MIN, self.WAYPOINT_Z_MAX)
        
        return np.array([x, y, z], dtype=np.float32)

    ################################################################################
    # ENVIRONMENT VISUALIZATION
    ################################################################################

    def _addObstacles(self):
        """Add visual markers for waypoint to the environment."""
        super()._addObstacles()
        self._create_waypoint_markers()

    def _create_waypoint_markers(self):
        """Create visual markers for the current waypoint."""
        # Create waypoint visual marker (green sphere)
        waypoint_visual = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=self.waypoint_radius,
            rgbaColor=[0, 1, 0, 0.6],  # Green semi-transparent
            physicsClientId=self.CLIENT
        )
        
        self.waypoint_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=waypoint_visual,
            basePosition=self.target_waypoint.tolist(),
            physicsClientId=self.CLIENT
        )
        
        # Create outer radius indicator (very transparent)
        outer_radius_visual = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=self.waypoint_radius * 1.5,
            rgbaColor=[0, 1, 0, 0.15],
            physicsClientId=self.CLIENT
        )
        
        self.outer_radius_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=outer_radius_visual,
            basePosition=self.target_waypoint.tolist(),
            physicsClientId=self.CLIENT
        )
        
        # Create center point marker (small red sphere)
        center_visual = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=0.05,
            rgbaColor=[1, 0, 0, 1.0],  # Red solid
            physicsClientId=self.CLIENT
        )
        
        self.center_marker_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=center_visual,
            basePosition=self.target_waypoint.tolist(),
            physicsClientId=self.CLIENT
        )
        
        # Create vertical line from ground to waypoint
        self._create_waypoint_guide_line()

    def _create_waypoint_guide_line(self):
        """Create vertical guide line from ground to waypoint."""
        line_id = p.addUserDebugLine(
            [self.target_waypoint[0], self.target_waypoint[1], 0],
            self.target_waypoint.tolist(),
            lineColorRGB=[0, 0.7, 0],
            lineWidth=2,
            lifeTime=0,  # Permanent until removed
            physicsClientId=self.CLIENT
        )
        self.guide_line_ids.append(line_id)
        
        # Add X marker on ground
        ground_x = self.target_waypoint[0]
        ground_y = self.target_waypoint[1]
        cross_size = 0.3
        
        line_id1 = p.addUserDebugLine(
            [ground_x - cross_size, ground_y - cross_size, 0.01],
            [ground_x + cross_size, ground_y + cross_size, 0.01],
            lineColorRGB=[1, 0, 0],
            lineWidth=3,
            physicsClientId=self.CLIENT
        )
        self.guide_line_ids.append(line_id1)
        
        line_id2 = p.addUserDebugLine(
            [ground_x - cross_size, ground_y + cross_size, 0.01],
            [ground_x + cross_size, ground_y - cross_size, 0.01],
            lineColorRGB=[1, 0, 0],
            lineWidth=3,
            physicsClientId=self.CLIENT
        )
        self.guide_line_ids.append(line_id2)

    def _update_waypoint_markers(self):
        """Update waypoint markers to new position (called when waypoint changes)."""
        if self.waypoint_id is not None:
            p.resetBasePositionAndOrientation(
                self.waypoint_id,
                self.target_waypoint.tolist(),
                [0, 0, 0, 1],
                physicsClientId=self.CLIENT
            )
        
        if self.outer_radius_id is not None:
            p.resetBasePositionAndOrientation(
                self.outer_radius_id,
                self.target_waypoint.tolist(),
                [0, 0, 0, 1],
                physicsClientId=self.CLIENT
            )
        
        if self.center_marker_id is not None:
            p.resetBasePositionAndOrientation(
                self.center_marker_id,
                self.target_waypoint.tolist(),
                [0, 0, 0, 1],
                physicsClientId=self.CLIENT
            )
        
        # Remove old guide lines and create new ones
        for line_id in self.guide_line_ids:
            try:
                p.removeUserDebugItem(line_id, physicsClientId=self.CLIENT)
            except:
                pass
        self.guide_line_ids = []
        self._create_waypoint_guide_line()

    ################################################################################
    # OBSERVATION SPACE
    ################################################################################

    def _observationSpace(self):
        """
        Define observation space.
        
        Returns
        -------
        gym.spaces.Box
            Observation space với shape (base_obs_dim + 14,)
            - Base KIN: 12 dims (pos, rpy, vel, ang_vel)
            - Waypoint info: 14 dims (including altitude-specific)
        """
        if self._base_obs_dim is None:
            self._base_obs_dim = 12  # Base normalized KIN observation
            
        total_dim = self._base_obs_dim + 14  # +14 cho waypoint info
        
        return gym.spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(total_dim,), 
            dtype=np.float32
        )

    def _computeObs(self):
        """
        Compute observation for current state.
        
        Returns
        -------
        np.array
            Observation vector gồm base observation + waypoint info
        """
        # Get base observation from parent class
        obs = self._getDroneStateVector(0)
        
        # Normalize base observation
        base_obs = self._normalizeObservation(obs)
        
        # Add waypoint-specific information
        waypoint_info = self._computeWaypointInfo()
        
        # Concatenate
        full_obs = np.concatenate([base_obs, waypoint_info])
        
        # Safety check for NaN/Inf
        if np.any(np.isnan(full_obs)) or np.any(np.isinf(full_obs)):
            full_obs = np.nan_to_num(full_obs, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return full_obs.astype(np.float32)

    def _normalizeObservation(self, state):
        """
        Normalize drone state to [-1, 1] range.
        
        Parameters
        ----------
        state : np.array
            Raw state vector từ _getDroneStateVector()
            
        Returns
        -------
        np.array
            Normalized observation (12 dimensions)
        """
        norm_obs = np.zeros(12, dtype=np.float32)
        
        try:
            # Position (normalized by bounds)
            norm_obs[0] = np.clip(state[0] / self.XY_BOUND, -1, 1)
            norm_obs[1] = np.clip(state[1] / self.XY_BOUND, -1, 1)
            norm_obs[2] = np.clip(state[2] / self.Z_MAX, 0, 1)
            
            # Roll, Pitch, Yaw (normalized by pi)
            norm_obs[3] = np.clip(state[7] / np.pi, -1, 1)
            norm_obs[4] = np.clip(state[8] / np.pi, -1, 1)
            norm_obs[5] = np.clip(state[9] / np.pi, -1, 1)
            
            # Velocity (normalized, max ~5 m/s)
            norm_obs[6] = np.clip(state[10] / 5.0, -1, 1)
            norm_obs[7] = np.clip(state[11] / 5.0, -1, 1)
            norm_obs[8] = np.clip(state[12] / 5.0, -1, 1)
            
            # Angular velocity (normalized, max ~10 rad/s)
            norm_obs[9] = np.clip(state[13] / 10.0, -1, 1)
            norm_obs[10] = np.clip(state[14] / 10.0, -1, 1)
            norm_obs[11] = np.clip(state[15] / 10.0, -1, 1)
            
        except Exception as e:
            print(f"Warning: Error normalizing observation: {e}")
            
        return norm_obs

    def _computeWaypointInfo(self):
        """
        Compute waypoint-specific information for observation.
        
        Returns
        -------
        np.array
            14-dimensional waypoint info vector
        """
        waypoint_info = np.zeros(14, dtype=np.float32)
        
        try:
            state = self._getDroneStateVector(0)
            current_pos = state[:3]
            current_vel = state[10:13]
            current_ang_vel = state[13:16]
            
            target_pos = self.target_waypoint
            
            # 1-3: Relative position to waypoint (normalized)
            rel_pos = target_pos - current_pos
            max_distance = 10.0
            waypoint_info[0:3] = np.clip(rel_pos / max_distance, -1.0, 1.0)
            
            # 4: 3D Distance to waypoint (normalized)
            distance_3d = np.linalg.norm(rel_pos)
            waypoint_info[3] = np.clip(distance_3d / max_distance, 0.0, 1.0)
            
            # 5: In radius flag
            in_radius = 1.0 if distance_3d <= self.waypoint_radius else 0.0
            waypoint_info[4] = in_radius
            
            # 6: Hover progress (0 to 1)
            hover_progress = min(self.hover_counter / self.required_hover_steps, 1.0)
            waypoint_info[5] = hover_progress
            
            # 7: Velocity magnitude (normalized)
            vel_magnitude = np.linalg.norm(current_vel)
            waypoint_info[6] = np.clip(vel_magnitude / 5.0, 0.0, 1.0)
            
            # 8: Angular velocity magnitude (normalized)
            ang_vel_magnitude = np.linalg.norm(current_ang_vel)
            waypoint_info[7] = np.clip(ang_vel_magnitude / 10.0, 0.0, 1.0)
            
            # 9: Progress from start (0 to 1)
            if self.initial_distance > 0:
                progress = (self.initial_distance - distance_3d) / self.initial_distance
                waypoint_info[8] = np.clip(progress, -0.5, 1.0)
            
            # 10: Time remaining (normalized)
            time_elapsed = self.episode_steps / self.CTRL_FREQ
            time_remaining = (self.EPISODE_LEN_SEC - time_elapsed) / self.EPISODE_LEN_SEC
            waypoint_info[9] = np.clip(time_remaining, 0.0, 1.0)
            
            # 11: Altitude error (normalized, positive = need to go up)
            altitude_error = target_pos[2] - current_pos[2]
            waypoint_info[10] = np.clip(altitude_error / 3.0, -1.0, 1.0)
            
            # 12: Vertical velocity (normalized, positive = going up)
            waypoint_info[11] = np.clip(current_vel[2] / 3.0, -1.0, 1.0)
            
            # 13: Horizontal distance only (normalized)
            horizontal_distance = np.linalg.norm(current_pos[:2] - target_pos[:2])
            waypoint_info[12] = np.clip(horizontal_distance / max_distance, 0.0, 1.0)
            
            # 14: Is at correct altitude flag (within 0.3m of target)
            at_correct_altitude = 1.0 if abs(altitude_error) < 0.3 else 0.0
            waypoint_info[13] = at_correct_altitude
            
        except Exception as e:
            print(f"Warning: Error computing waypoint info: {e}")
            
        return waypoint_info

    ################################################################################
    # ACTION SPACE
    ################################################################################

    def _actionSpace(self):
        """
        Define action space.
        
        Returns
        -------
        gym.spaces.Box
            Action space cho 4 motors, normalized [-1, 1]
        """
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
    
    def _preprocessAction(self, action):
        """v6: single mode-scaled map shared by every scenario (envs/v6_actuation.py)."""
        try:
            from .v6_actuation import v6_rpm      # envs/ is imported as a package
        except ImportError:
            from v6_actuation import v6_rpm       # ...unless it is on sys.path directly
        return v6_rpm(action, self.HOVER_RPM, self.MAX_RPM, self.NUM_DRONES)

    def step(self, action):
        """
        Execute one environment step.
        
        Parameters
        ----------
        action : np.array
            Action từ policy (4 RPM values, normalized)
            
        Returns
        -------
        tuple
            (observation, reward, terminated, truncated, info)
        """
        # Ensure action is numpy array with correct shape
        action = np.array(action, dtype=np.float32)
        if action.ndim == 1 and len(action) == 4:
            action = action.reshape(1, -1)
        
        # Clip action to valid range [-1, 1]
        action = np.clip(action, -1.0, 1.0)
        
        # Action smoothing to reduce oscillation
        smoothed_action = (1 - self.action_smoothing) * action + self.action_smoothing * self.prev_action.reshape(1, -1)
        self.prev_action = smoothed_action.flatten()
        
        # Call parent step
        obs, reward, terminated, truncated, info = super().step(smoothed_action)
        
        # Update episode tracking
        self.episode_steps += 1
        self.total_reward += reward
        
        # Handle array returns from parent
        if isinstance(obs, np.ndarray) and obs.ndim > 1:
            obs = obs[0]
        if isinstance(reward, np.ndarray):
            reward = float(reward[0])
        if isinstance(terminated, np.ndarray):
            terminated = bool(terminated[0])
        if isinstance(truncated, np.ndarray):
            truncated = bool(truncated[0])
        if isinstance(info, list):
            info = info[0] if len(info) > 0 else {}
            
        return obs, reward, terminated, truncated, info

    ################################################################################
    # RESET FUNCTION
    ################################################################################

    def reset(self, seed=None, options=None):
        """
        Reset environment to initial state with a NEW RANDOM WAYPOINT.
        
        Parameters
        ----------
        seed : int, optional
            Random seed
        options : dict, optional
            Reset options
            
        Returns
        -------
        tuple
            (observation, info)
        """
        # Set random seed if provided
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        
        # Generate NEW random waypoint for this episode
        self.target_waypoint = self._generate_random_waypoint()
        
        # Reset tracking variables
        self.hover_counter = 0
        self.hover_start_time = None
        self.reached_waypoint = False
        self.first_reach = False
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count += 1
        
        # Reset altitude tracking
        self.reached_altitude = False
        initial_pos = np.array([0, 0, 0.5])
        self.prev_altitude_error = abs(self.target_waypoint[2] - initial_pos[2])
        
        # Reset distance tracking based on current waypoint
        self.initial_distance = np.linalg.norm(initial_pos - self.target_waypoint)
        self.prev_distance = self.initial_distance
        self.best_distance = self.initial_distance
        
        # Reset action to neutral
        self.prev_action = np.array([0.0, 0.0, 0.0, 0.0])
        
        # Call parent reset
        obs, info = super().reset(seed=seed, options=options)
        
        # Update waypoint markers if GUI is enabled
        if self._gui_enabled and self.waypoint_id is not None:
            self._update_waypoint_markers()
        
        # Handle array returns
        if isinstance(obs, np.ndarray) and obs.ndim > 1:
            obs = obs[0]
        if isinstance(info, list):
            info = info[0] if len(info) > 0 else {}
        
        # Log new waypoint (occasionally)
        if self.episode_count % 50 == 1:
            print(f"📍 Episode {self.episode_count}: New random waypoint = {self.target_waypoint}, "
                  f"Distance = {self.initial_distance:.2f}m")
            
        return obs, info

    ################################################################################
    # REWARD FUNCTION
    ################################################################################

    def _computeReward(self):
        """
        Compute reward for current state.
        
        Returns
        -------
        float
            Total reward for current step
        """
        state = self._getDroneStateVector(0)
        
        # Safety check for NaN/Inf
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return -10.0
        
        # Extract state information
        pos = state[:3]
        rpy = state[7:10]
        vel = state[10:13]
        ang_vel = state[13:16]
        
        target_pos = self.target_waypoint
        
        # Calculate basic metrics
        distance_3d = np.linalg.norm(pos - target_pos)
        vel_magnitude = np.linalg.norm(vel)
        ang_vel_magnitude = np.linalg.norm(ang_vel)
        tilt = np.sqrt(rpy[0]**2 + rpy[1]**2)
        
        total_reward = 0.0
        
        # ═══════════════════════════════════════════════════════════════════
        # 1. ALIVE REWARD
        # ═══════════════════════════════════════════════════════════════════
        total_reward += self.ALIVE_REWARD
        
        # ═══════════════════════════════════════════════════════════════════
        # 2. DISTANCE REWARD (shaped reward for getting closer)
        # ═══════════════════════════════════════════════════════════════════
        distance_improvement = self.prev_distance - distance_3d
        total_reward += distance_improvement * self.DISTANCE_REWARD_WEIGHT
        
        # Update tracking
        self.prev_distance = distance_3d
        self.best_distance = min(self.best_distance, distance_3d)
        
        # Proximity bonus (exponential)
        proximity_bonus = 2.0 * np.exp(-distance_3d)
        total_reward += proximity_bonus
        
        # ═══════════════════════════════════════════════════════════════════
        # 3. APPROACH REWARD (reward for moving toward waypoint)
        # ═══════════════════════════════════════════════════════════════════
        if vel_magnitude > 0.1:
            direction_to_waypoint = (target_pos - pos) / (distance_3d + 1e-6)
            velocity_direction = vel / (vel_magnitude + 1e-6)
            alignment = np.dot(direction_to_waypoint, velocity_direction)
            approach_reward = alignment * self.APPROACH_REWARD_WEIGHT
            total_reward += approach_reward
        
        # ═══════════════════════════════════════════════════════════════════
        # 4. VELOCITY CONTROL
        # ═══════════════════════════════════════════════════════════════════
        if vel_magnitude > self.DESIRED_VELOCITY:
            velocity_penalty = (vel_magnitude - self.DESIRED_VELOCITY) * self.VELOCITY_PENALTY_WEIGHT
            total_reward -= velocity_penalty
        
        # ═══════════════════════════════════════════════════════════════════
        # 5. STABILITY REWARD
        # ═══════════════════════════════════════════════════════════════════
        stability_reward = (1.0 - min(tilt / 0.5, 1.0)) * self.STABILITY_REWARD_WEIGHT
        total_reward += stability_reward
        
        # Penalize high angular velocity
        if ang_vel_magnitude > 1.5:
            total_reward -= (ang_vel_magnitude - 1.5) * 1.0
        
        # ═══════════════════════════════════════════════════════════════════
        # 6. WAYPOINT & HOVER REWARDS
        # ═══════════════════════════════════════════════════════════════════
        in_radius = distance_3d <= self.waypoint_radius
        
        if in_radius:
            self.reached_waypoint = True
            
            # One-time bonus for first reaching waypoint
            if not self.first_reach:
                self.first_reach = True
                total_reward += self.WAYPOINT_REACH_BONUS
            
            # Check hover conditions
            is_hovering = (
                vel_magnitude < self.MAX_HOVER_VELOCITY and
                ang_vel_magnitude < self.MAX_HOVER_ANGULAR_VELOCITY and
                tilt < 0.3
            )
            
            if is_hovering:
                self.hover_counter += 1
                total_reward += self.HOVER_REWARD_WEIGHT
                
                # Progressive bonus for sustained hover
                hover_progress = self.hover_counter / self.required_hover_steps
                total_reward += hover_progress * 5.0
            else:
                self.hover_counter = max(0, self.hover_counter - 1)
        else:
            self.reached_waypoint = False
            self.hover_counter = max(0, self.hover_counter - 2)
        
        # ═══════════════════════════════════════════════════════════════════
        # 7. MISSION COMPLETE BONUS
        # ═══════════════════════════════════════════════════════════════════
        if self.hover_counter >= self.required_hover_steps:
            total_reward += self.MISSION_COMPLETE_BONUS
        
        # ═══════════════════════════════════════════════════════════════════
        # 8. BOUNDARY PENALTIES
        # ═══════════════════════════════════════════════════════════════════
        if pos[2] < 0.3:
            total_reward -= (0.3 - pos[2]) * 10.0
        
        # Clip reward
        total_reward = np.clip(total_reward, -50.0, 150.0)
        
        return float(total_reward)

    ################################################################################
    # TERMINATION CONDITIONS
    ################################################################################

    def _computeTerminated(self):
        """Check if episode should terminate (success or failure)."""
        # SUCCESS: Completed hover requirement
        if self.hover_counter >= self.required_hover_steps:
            hover_time = self.hover_counter / self.CTRL_FREQ
            if np.random.random() < 0.05:
                print(f"🎉 SUCCESS! Waypoint={self.target_waypoint}, HoverTime={hover_time:.2f}s")
            return True
        
        # FAILURE: Crash
        state = self._getDroneStateVector(0)
        pos = state[:3]
        
        if pos[2] < self.Z_MIN:
            if np.random.random() < 0.01:
                print(f"💥 CRASH at pos={pos}")
            return True
            
        return False

    def _computeTruncated(self):
        """Check if episode should be truncated."""
        state = self._getDroneStateVector(0)
        
        # Safety check for NaN/Inf
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return True
        
        pos = state[:3]
        rpy = state[7:10]
        vel = state[10:13]
        
        # Out of bounds
        if (abs(pos[0]) > self.XY_BOUND or 
            abs(pos[1]) > self.XY_BOUND or
            pos[2] > self.Z_MAX):
            return True
        
        # Excessive tilt
        tilt = np.sqrt(rpy[0]**2 + rpy[1]**2)
        if tilt > self.MAX_TILT:
            return True
        
        # v6 unification 2026-09-20: the speed kill is gone (see MAX_VELOCITY above).
        # Timeout
        time_elapsed = self.episode_steps / self.CTRL_FREQ
        if time_elapsed > self.EPISODE_LEN_SEC:
            return True
            
        return False

    ################################################################################
    # INFO
    ################################################################################

    def _computeInfo(self):
        """Compute info dictionary for current state."""
        state = self._getDroneStateVector(0)
        pos = state[:3]
        vel = state[10:13]
        
        distance = np.linalg.norm(pos - self.target_waypoint)
        horizontal_distance = np.linalg.norm(pos[:2] - self.target_waypoint[:2])
        altitude_error = abs(pos[2] - self.target_waypoint[2])
        vel_magnitude = np.linalg.norm(vel)
        hover_time = self.hover_counter / self.CTRL_FREQ
        
        return {
            "distance_to_waypoint": float(distance),
            "horizontal_distance": float(horizontal_distance),
            "altitude_error": float(altitude_error),
            "current_altitude": float(pos[2]),
            "target_altitude": float(self.target_waypoint[2]),
            "reached_waypoint": bool(self.reached_waypoint),
            "reached_altitude": bool(self.reached_altitude),
            "hover_counter": int(self.hover_counter),
            "hover_time": float(hover_time),
            "required_hover_time": float(self.REQUIRED_HOVER_TIME),
            "hover_progress": float(self.hover_counter / self.required_hover_steps),
            "velocity_magnitude": float(vel_magnitude),
            "vertical_velocity": float(vel[2]),
            "position": pos.tolist(),
            "target_waypoint": self.target_waypoint.tolist(),
            "success": bool(self.hover_counter >= self.required_hover_steps),
            "episode_steps": int(self.episode_steps),
            "total_reward": float(self.total_reward),
            "best_distance": float(self.best_distance),
            "initial_distance": float(self.initial_distance),
        }

    ################################################################################
    # UTILITY METHODS
    ################################################################################

    def seed(self, seed=None):
        """Set random seed for reproducibility."""
        self.np_random = np.random.default_rng(seed)
        return [seed]

    def get_target_waypoint(self):
        """Get current target waypoint."""
        return self.target_waypoint.copy()
    
    def set_target_waypoint(self, waypoint: np.ndarray):
        """
        Set target waypoint manually (for testing).
        
        Parameters
        ----------
        waypoint : np.ndarray
            Target waypoint [x, y, z]
        """
        self.target_waypoint = np.array(waypoint, dtype=np.float32)
        
        # Update distance tracking
        initial_pos = np.array([0, 0, 0.5])
        self.initial_distance = np.linalg.norm(initial_pos - self.target_waypoint)
        self.prev_distance = self.initial_distance
        self.best_distance = self.initial_distance
        
        # Update visualization if GUI enabled
        if self._gui_enabled and self.waypoint_id is not None:
            self._update_waypoint_markers()
        
        print(f"📍 Target waypoint set to: {self.target_waypoint}")

    def set_waypoint_range(self, x_range: tuple, y_range: tuple, z_range: tuple):
        """
        Set the range for random waypoint generation.
        
        Parameters
        ----------
        x_range : tuple
            (min, max) for X coordinate
        y_range : tuple
            (min, max) for Y coordinate  
        z_range : tuple
            (min, max) for Z coordinate
        """
        self.WAYPOINT_X_MIN, self.WAYPOINT_X_MAX = x_range
        self.WAYPOINT_Y_MIN, self.WAYPOINT_Y_MAX = y_range
        self.WAYPOINT_Z_MIN, self.WAYPOINT_Z_MAX = z_range
        
        print(f"📍 Waypoint range updated:")
        print(f"   X: [{self.WAYPOINT_X_MIN}, {self.WAYPOINT_X_MAX}]")
        print(f"   Y: [{self.WAYPOINT_Y_MIN}, {self.WAYPOINT_Y_MAX}]")
        print(f"   Z: [{self.WAYPOINT_Z_MIN}, {self.WAYPOINT_Z_MAX}]")
