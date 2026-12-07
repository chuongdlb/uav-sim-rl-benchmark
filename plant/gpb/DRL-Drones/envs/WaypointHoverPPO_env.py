"""
WaypointHover Environment
=========================
Kịch bản: Drone bay từ điểm bắt đầu đến một waypoint cố định,
sau đó giữ thăng bằng trong vùng waypoint trong một khoảng thời gian cố định.

Đặc điểm:
- Waypoint cố định (fix cứng tọa độ)
- Sử dụng KIN observation type
- Sử dụng RPM action type  
- Reward function được thiết kế cho việc bay tới waypoint và hover ổn định
- Hỗ trợ vectorized environment (SubprocVecEnv)

Author: project authors
Date: 2026-01-27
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


class WaypointHoverAviary(V6RotorLag, BaseRLAviary):
    """
    Single agent RL environment: Fly to a fixed waypoint and hover stable.
    
    Kịch bản:
    1. Drone bắt đầu từ vị trí [0, 0, 0.5]
    2. Bay tới waypoint cố định [2.0, 2.0, 1.5]
    3. Khi vào vùng waypoint (radius 0.3m), giữ thăng bằng
    4. Nếu hover thành công trong REQUIRED_HOVER_TIME giây -> thành công
    
    Observation:
    - Base KIN observation (12 dim từ BaseRLAviary): pos, quat, rpy, vel, ang_vel (normalized)
    - Waypoint info (10 dim): relative_pos, distance, in_radius, hover_progress, velocity, progress, time_remaining
    
    Action:
    - RPM values cho 4 motor (normalized [0, 1])
    """

    ################################################################################
    # CONFIGURATION CONSTANTS
    ################################################################################
    
    # ═══════════════════════════════════════════════════════════════════════════
    # DIRECT TRAINING MODE - No Curriculum Learning
    # Train trực tiếp đến waypoint cố định (4.0, 4.5, 3.0)
    # ═══════════════════════════════════════════════════════════════════════════
    
    # ═══════════════════════════════════════════════════════════════════════════
    # AUTOMATIC CURRICULUM - Based on DISTANCE PROGRESS (not success rate)
    # This approach is more robust and doesn't get stuck!
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Final target waypoint
    TARGET_WAYPOINT = np.array([4.0, 4.5, 3.0])  # Final goal
    WAYPOINT_RADIUS = 0.5  # Radius for waypoint
    
    # Curriculum Learning - AUTOMATIC DISTANCE-BASED
    # v6: OFF. The harness never advances the phases, so leaving this on freezes the target at
    # phase 0 (0.87 m) against the 6.52 m every other stack flies -- a ~7x easier task reported as
    # a solve. v5 worked around it with an opt-in --gpb_fixed_target flag; an opt-in flag is the
    # wrong shape for a parity fix, and it was in fact forgotten in this campaign's own smoke runs.
    # The target is pinned to the final waypoint in __init__ below.
    CURRICULUM_ENABLED = False
    CURRICULUM_WAYPOINTS = [
        np.array([0.5, 0.5, 1.0]),   # Phase 1: Very close & low (distance ~0.7m)
        np.array([1.0, 1.0, 1.5]),   # Phase 2: Close (distance ~1.7m)
        np.array([2.0, 2.0, 2.0]),   # Phase 3: Medium (distance ~3.2m)
        np.array([3.0, 3.0, 2.5]),   # Phase 4: Further (distance ~4.7m)
        np.array([4.0, 4.5, 3.0]),   # Phase 5: Final target (distance ~6.5m)
    ]
    
    # DISTANCE-BASED CURRICULUM (more robust than success-based)
    # Advance when drone consistently gets close to current waypoint
    CURRICULUM_DISTANCE_THRESHOLD = 0.8  # Advance when avg best distance < this (meters)
    CURRICULUM_EVAL_WINDOW = 20  # Episodes to evaluate (smaller = faster adaptation)
    
    # ALTERNATIVE: Success-based (disabled by default)
    CURRICULUM_USE_SUCCESS = False  # Set True to use success-based instead
    CURRICULUM_SUCCESS_THRESHOLD = 0.5  # 50% success (easier than before)
    
    # Hover Configuration - RELAXED for easier learning
    REQUIRED_HOVER_TIME = 1.0  # Reduced from 2.0s to 1.0s (easier to achieve)
    MAX_HOVER_VELOCITY = 0.4  # Stricter for stable hover
    MAX_HOVER_ANGULAR_VELOCITY = 0.8  # Stricter for stable hover
    
    # Episode Configuration - Longer for slow flight
    EPISODE_LEN_SEC = 20  # 20 seconds - enough time to fly slowly to waypoint
    
    # SIMPLIFIED Reward Weights - Focus on the essentials
    DISTANCE_REWARD_WEIGHT = 15.0  # MAIN: Strong reward for approaching waypoint
    HOVER_REWARD_WEIGHT = 8.0  # Hover reward
    STABILITY_REWARD_WEIGHT = 2.0  # Keep drone level
    ALIVE_REWARD = 0.5  # Reward for staying alive
    VELOCITY_PENALTY_WEIGHT = 2.0  # NEW: Penalty for flying too fast
    
    # Bonuses
    WAYPOINT_REACH_BONUS = 20.0  # Bonus for reaching waypoint radius
    MISSION_COMPLETE_BONUS = 100.0  # Final success bonus
    
    # Penalties
    CRASH_PENALTY = -30.0  # Crash penalty (reduced)
    TILT_PENALTY_WEIGHT = 1.0  # Tilt penalty
    
    # Environment Boundaries - Mở rộng cho waypoint xa
    XY_BOUND = 8.0  # Mở rộng bounds
    Z_MIN = 0.05  # Crash threshold (m)
    Z_MAX = 5.0  # Max altitude (m)
    MAX_TILT = 1.2  # 1.2 rad, harmonised across all four stacks (2026-09-12)
    # v6 unification 2026-09-20: MAX_VELOCITY retired with the speed kill below. No other stack
    # kills on speed, and at 1.5 m/s it was a gpb-PPO-only constraint on a 6.5 m transit.
    DESIRED_VELOCITY = 0.8  # NEW: Target cruise velocity for smooth flight
    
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
        Initialize the WaypointHover environment.
        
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
        
        # Curriculum tracking - DISTANCE-BASED (more robust)
        self.curriculum_phase = 0
        self.episode_results = []  # For success-based (backup)
        self.episode_best_distances = []  # For distance-based curriculum
        self.total_episodes = 0
        self.phase_successes = 0
        
        # Waypoint target - Start with first curriculum waypoint (or final if disabled)
        if self.CURRICULUM_ENABLED and len(self.CURRICULUM_WAYPOINTS) > 0:
            self.target_waypoint = self.CURRICULUM_WAYPOINTS[0].copy()
        elif len(self.CURRICULUM_WAYPOINTS) > 0:
            # v6: curriculum off -> fly the FINAL waypoint, the same 6.52 m target as fm, cf and il.
            self.target_waypoint = self.CURRICULUM_WAYPOINTS[-1].copy()
            self.curriculum_phase = len(self.CURRICULUM_WAYPOINTS) - 1
        else:
            self.target_waypoint = self.TARGET_WAYPOINT.copy()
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
        
        # Action smoothing - start with neutral hover action (0 = hover)
        self.prev_action = np.array([0.0, 0.0, 0.0, 0.0])  # Neutral = hover
        self.action_smoothing = 0.0  # v6: retired -- the rotor lag in V6RotorLag is the actuator model; an EMA here would be a second filter in series (was 0.5)
        
        # Altitude tracking
        self.reached_altitude = False  # Flag for reaching target altitude
        self.prev_altitude_error = 2.5  # Initial altitude error (3.0 - 0.5)
        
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
            if self.CURRICULUM_ENABLED:
                print(f"WaypointHover PPO Environment - CURRICULUM LEARNING MODE")
            else:
                print(f"WaypointHover PPO Environment - DIRECT TRAINING MODE")
            print(f"═══════════════════════════════════════════════════════════")
            print(f"  Algorithm: PPO")
            if self.CURRICULUM_ENABLED:
                print(f"  Training Mode: CURRICULUM (Progressive waypoints)")
                print(f"  Current Phase: {self.curriculum_phase + 1}/{len(self.CURRICULUM_WAYPOINTS)}")
            else:
                print(f"  Training Mode: DIRECT (No Curriculum)")
            print(f"  Target Waypoint: {self.target_waypoint}")
            print(f"  Waypoint Radius: {self.waypoint_radius}m")
            print(f"  Required Hover Time: {self.REQUIRED_HOVER_TIME}s ({self.required_hover_steps} steps)")
            print(f"  Max Episode Length: {self.EPISODE_LEN_SEC}s")
            print(f"═══════════════════════════════════════════════════════════")

    ################################################################################
    # ENVIRONMENT VISUALIZATION
    ################################################################################

    def _addObstacles(self):
        """Add visual markers for waypoint to the environment."""
        super()._addObstacles()
        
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
        line_points = [
            [self.target_waypoint[0], self.target_waypoint[1], 0],
            self.target_waypoint.tolist()
        ]
        
        p.addUserDebugLine(
            line_points[0], line_points[1],
            lineColorRGB=[0, 0.7, 0],
            lineWidth=2,
            lifeTime=0,  # Permanent
            physicsClientId=self.CLIENT
        )
        
        # Add X marker on ground
        ground_x = self.target_waypoint[0]
        ground_y = self.target_waypoint[1]
        cross_size = 0.3
        
        p.addUserDebugLine(
            [ground_x - cross_size, ground_y - cross_size, 0.01],
            [ground_x + cross_size, ground_y + cross_size, 0.01],
            lineColorRGB=[1, 0, 0],
            lineWidth=3,
            physicsClientId=self.CLIENT
        )
        p.addUserDebugLine(
            [ground_x - cross_size, ground_y + cross_size, 0.01],
            [ground_x + cross_size, ground_y - cross_size, 0.01],
            lineColorRGB=[1, 0, 0],
            lineWidth=3,
            physicsClientId=self.CLIENT
        )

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
        # Base KIN observation từ BaseRLAviary sẽ có 12 dimensions sau normalization
        # Thêm 14 dimensions cho waypoint info (expanded with altitude info)
        if self._base_obs_dim is None:
            # KIN observation: pos(3) + quat(4) + rpy(3) + vel(3) + ang_vel(3) = 16
            # Sau normalization trong BaseRLAviary: thường là 12-20 tùy config
            self._base_obs_dim = 12  # Base normalized KIN observation
            
        total_dim = self._base_obs_dim + 14  # +14 cho expanded waypoint info
        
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
        ENHANCED with altitude-specific information.
        
        Returns
        -------
        np.array
            14-dimensional waypoint info vector (increased from 10)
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
            
            # ═══════════════════════════════════════════════════════════════════
            # NEW: ALTITUDE-SPECIFIC OBSERVATIONS (Critical for altitude control)
            # ═══════════════════════════════════════════════════════════════════
            
            # 11: Altitude error (normalized, positive = need to go up)
            altitude_error = target_pos[2] - current_pos[2]
            waypoint_info[10] = np.clip(altitude_error / 2.0, -1.0, 1.0)
            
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
        
        CRITICAL FIX: Use [-1, 1] range to match BaseRLAviary expectation.
        - action = 0 means hover RPM
        - action = -1 means 90% hover RPM (descend)
        - action = +1 means 110% hover RPM (ascend)
        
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
        
        # Call parent step (which will call our _preprocessAction)
        obs, reward, terminated, truncated, info = super().step(smoothed_action)
        
        # Update episode tracking
        self.episode_steps += 1
        self.total_reward += reward
        
        # Handle array returns from parent (for single drone)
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
        Reset environment to initial state.
        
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
        # Reset tracking variables
        self.hover_counter = 0
        self.hover_start_time = None
        self.reached_waypoint = False
        self.first_reach = False
        self.episode_steps = 0
        self.total_reward = 0.0
        
        # Reset altitude tracking
        self.reached_altitude = False
        initial_pos = np.array([0, 0, 0.5])
        self.prev_altitude_error = abs(self.target_waypoint[2] - initial_pos[2])  # ~2.5m
        
        # Track episode result from previous episode (for curriculum)
        # This is called at the start of a new episode
        self.total_episodes += 1
        
        # Reset distance tracking based on current waypoint
        self.initial_distance = np.linalg.norm(initial_pos - self.target_waypoint)
        self.prev_distance = self.initial_distance
        self.best_distance = self.initial_distance
        
        # Reset action to neutral (hover) - action space is [-1, 1]
        self.prev_action = np.array([0.0, 0.0, 0.0, 0.0])
        
        # Call parent reset
        obs, info = super().reset(seed=seed, options=options)
        
        # Handle array returns
        if isinstance(obs, np.ndarray) and obs.ndim > 1:
            obs = obs[0]
        if isinstance(info, list):
            info = info[0] if len(info) > 0 else {}
            
        return obs, info

    ################################################################################
    # REWARD FUNCTION - SIMPLIFIED FOR STABLE LEARNING
    ################################################################################

    def _computeReward(self):
        """
        SIMPLIFIED reward function focusing on core objectives.
        
        Key principles:
        1. Clear gradient toward waypoint (distance-based shaping)
        2. Stability reward (don't crash)
        3. Hover reward once at waypoint
        
        Avoid: Too many competing objectives that confuse the agent
        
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
        rpy = state[7:10]  # roll, pitch, yaw
        vel = state[10:13]
        ang_vel = state[13:16]
        
        target_pos = self.target_waypoint
        
        # Calculate basic metrics
        distance_3d = np.linalg.norm(pos - target_pos)
        vel_magnitude = np.linalg.norm(vel)
        ang_vel_magnitude = np.linalg.norm(ang_vel)
        tilt = np.sqrt(rpy[0]**2 + rpy[1]**2)  # Combined roll+pitch
        
        total_reward = 0.0
        
        # ═══════════════════════════════════════════════════════════════════
        # 1. ALIVE REWARD - Base reward for surviving
        # ═══════════════════════════════════════════════════════════════════
        total_reward += self.ALIVE_REWARD
        
        # ═══════════════════════════════════════════════════════════════════
        # 2. DISTANCE REWARD - Main learning signal (MOST IMPORTANT)
        # Reward improvement, penalize moving away
        # ═══════════════════════════════════════════════════════════════════
        
        # Shaped reward: reward for getting closer
        distance_improvement = self.prev_distance - distance_3d
        total_reward += distance_improvement * self.DISTANCE_REWARD_WEIGHT
        
        # Update tracking
        self.prev_distance = distance_3d
        self.best_distance = min(self.best_distance, distance_3d)
        
        # Proximity bonus - exponential reward as distance decreases
        # This creates strong gradient when close to waypoint
        proximity_bonus = 2.0 * np.exp(-distance_3d)
        total_reward += proximity_bonus
        
        # ═══════════════════════════════════════════════════════════════════
        # 3. VELOCITY CONTROL - Encourage slow, controlled flight
        # ═══════════════════════════════════════════════════════════════════
        
        # Reward for flying at desired slow speed (around 0.8 m/s)
        # Penalize both too fast AND too slow (encourage steady movement)
        if vel_magnitude > self.DESIRED_VELOCITY:
            # Penalty for flying too fast
            velocity_penalty = (vel_magnitude - self.DESIRED_VELOCITY) * self.VELOCITY_PENALTY_WEIGHT
            total_reward -= velocity_penalty
        
        # Bonus for maintaining steady, slow speed
        if 0.3 < vel_magnitude < self.DESIRED_VELOCITY + 0.2:
            total_reward += 1.0  # Bonus for controlled speed
        
        # ═══════════════════════════════════════════════════════════════════
        # 4. STABILITY REWARD - Prevent aggressive maneuvers
        # ═══════════════════════════════════════════════════════════════════
        
        # Reward for staying level
        stability_reward = (1.0 - min(tilt / 0.5, 1.0)) * self.STABILITY_REWARD_WEIGHT
        total_reward += stability_reward
        
        # Penalize high angular velocity (spinning)
        if ang_vel_magnitude > 1.5:
            total_reward -= (ang_vel_magnitude - 1.5) * 1.0
        
        # ═══════════════════════════════════════════════════════════════════
        # 5. WAYPOINT & HOVER REWARDS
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
                tilt < 0.3  # ~17 degrees
            )
            
            if is_hovering:
                self.hover_counter += 1
                
                # Strong hover reward
                total_reward += self.HOVER_REWARD_WEIGHT
                
                # Progressive bonus for sustained hover
                hover_progress = self.hover_counter / self.required_hover_steps
                total_reward += hover_progress * 5.0
            else:
                # Small decay when not hovering properly
                self.hover_counter = max(0, self.hover_counter - 1)
        else:
            self.reached_waypoint = False
            self.hover_counter = max(0, self.hover_counter - 2)
        
        # ═══════════════════════════════════════════════════════════════════
        # 6. MISSION COMPLETE BONUS
        # ═══════════════════════════════════════════════════════════════════
        
        if self.hover_counter >= self.required_hover_steps:
            total_reward += self.MISSION_COMPLETE_BONUS
        
        # ═══════════════════════════════════════════════════════════════════
        # 7. BOUNDARY PENALTIES - Light penalties to keep drone in bounds
        # ═══════════════════════════════════════════════════════════════════
        
        # Low altitude warning
        if pos[2] < 0.3:
            total_reward -= (0.3 - pos[2]) * 10.0
        
        # ═══════════════════════════════════════════════════════════════════
        # FINAL: Clip reward to reasonable range
        # ═══════════════════════════════════════════════════════════════════
        
        total_reward = np.clip(total_reward, -30.0, 100.0)
        
        return float(total_reward)

    ################################################################################
    # TERMINATION CONDITIONS
    ################################################################################

    def _computeTerminated(self):
        """
        Check if episode should terminate (success or failure).
        
        Returns
        -------
        bool
            True if episode should terminate
        """
        # SUCCESS: Completed hover requirement
        if self.hover_counter >= self.required_hover_steps:
            hover_time = self.hover_counter / self.CTRL_FREQ
            # Only print occasionally to reduce console spam with many envs
            if np.random.random() < 0.02:  # 2% chance to print
                print(f"🎉 Mission Complete! Hover time: {hover_time:.2f}s")
            return True
        
        # FAILURE: Crash (below minimum altitude)
        state = self._getDroneStateVector(0)
        pos = state[:3]
        
        if pos[2] < self.Z_MIN:
            # Only print occasionally
            if np.random.random() < 0.01:  # 1% chance to print
                print(f"💥 Crash! Final position: {pos}")
            return True
            
        return False

    def _computeTruncated(self):
        """
        Check if episode should be truncated (timeout or out of bounds).
        
        Returns
        -------
        bool
            True if episode should be truncated
        """
        state = self._getDroneStateVector(0)
        
        # Safety check for NaN/Inf
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return True
        
        pos = state[:3]
        rpy = state[7:10]
        vel = state[10:13]
        
        # Out of bounds (X, Y, or too high)
        if (abs(pos[0]) > self.XY_BOUND or 
            abs(pos[1]) > self.XY_BOUND or
            pos[2] > self.Z_MAX):
            return True
        
        # Excessive tilt - terminate early to prevent wasting training time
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
        """
        Compute info dictionary for current state.
        
        Returns
        -------
        dict
            Information about current state
        """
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
            "best_distance": float(self.best_distance)
        }

    ################################################################################
    # UTILITY METHODS
    ################################################################################

    def seed(self, seed=None):
        """Set random seed for reproducibility."""
        np.random.seed(seed)
        return [seed]

    def get_target_waypoint(self):
        """Get the target waypoint coordinates."""
        return self.target_waypoint.copy()

    def get_hover_progress(self):
        """Get current hover progress (0 to 1)."""
        return self.hover_counter / self.required_hover_steps

    ################################################################################
    # CURRICULUM LEARNING METHODS - DISTANCE-BASED (ROBUST)
    ################################################################################

    def update_curriculum(self, success: bool = None, best_distance: float = None):
        """
        Update curriculum based on episode result.
        Uses DISTANCE-BASED progression by default (more robust).
        
        Parameters
        ----------
        success : bool, optional
            Whether the episode was successful (for success-based mode)
        best_distance : float, optional
            Best distance achieved in episode (for distance-based mode)
        """
        if not self.CURRICULUM_ENABLED:
            return
        
        # Use best_distance from episode if not provided
        if best_distance is None:
            best_distance = self.best_distance
        
        # Track distance (MAIN curriculum metric)
        self.episode_best_distances.append(best_distance)
        
        # Track success (BACKUP metric)
        if success is not None:
            self.episode_results.append(1 if success else 0)
            if success:
                self.phase_successes += 1
        
        # Keep only recent results (sliding window)
        while len(self.episode_best_distances) > self.CURRICULUM_EVAL_WINDOW:
            self.episode_best_distances.pop(0)
        while len(self.episode_results) > self.CURRICULUM_EVAL_WINDOW:
            removed = self.episode_results.pop(0)
            if removed == 1:
                self.phase_successes -= 1
        
        # Check if should advance to next phase
        if len(self.episode_best_distances) >= self.CURRICULUM_EVAL_WINDOW:
            self._check_curriculum_advance()

    def _check_curriculum_advance(self):
        """Check if curriculum should advance based on performance."""
        should_advance = False
        
        if self.CURRICULUM_USE_SUCCESS:
            # SUCCESS-BASED: Advance when success rate is high
            if len(self.episode_results) >= self.CURRICULUM_EVAL_WINDOW:
                success_rate = self.phase_successes / len(self.episode_results)
                should_advance = success_rate >= self.CURRICULUM_SUCCESS_THRESHOLD
        else:
            # DISTANCE-BASED (DEFAULT): Advance when drone gets consistently close
            avg_best_distance = np.mean(self.episode_best_distances)
            should_advance = avg_best_distance < self.CURRICULUM_DISTANCE_THRESHOLD
        
        if should_advance:
            self._advance_curriculum()

    def _advance_curriculum(self):
        """Advance to next curriculum phase."""
        if self.curriculum_phase < len(self.CURRICULUM_WAYPOINTS) - 1:
            old_phase = self.curriculum_phase
            self.curriculum_phase += 1
            self.target_waypoint = self.CURRICULUM_WAYPOINTS[self.curriculum_phase].copy()
            
            # Reset tracking for new phase
            self.episode_results = []
            self.episode_best_distances = []
            self.phase_successes = 0
            
            # Calculate new distance
            new_distance = np.linalg.norm(self.target_waypoint - np.array([0, 0, 0.5]))
            
            print(f"\n{'='*70}")
            print(f"🎯 CURRICULUM ADVANCED: Phase {old_phase + 1} → Phase {self.curriculum_phase + 1}")
            print(f"   New Waypoint: {self.target_waypoint}")
            print(f"   Distance from start: {new_distance:.2f}m")
            print(f"   Remaining phases: {len(self.CURRICULUM_WAYPOINTS) - self.curriculum_phase - 1}")
            print(f"{'='*70}\n")

    def set_curriculum_phase(self, phase: int):
        """
        Manually set curriculum phase.
        
        Parameters
        ----------
        phase : int
            Phase index (0 to len(CURRICULUM_WAYPOINTS)-1)
        """
        if 0 <= phase < len(self.CURRICULUM_WAYPOINTS):
            self.curriculum_phase = phase
            self.target_waypoint = self.CURRICULUM_WAYPOINTS[phase].copy()
            self.episode_results = []
            self.episode_best_distances = []
            self.phase_successes = 0
            print(f"📍 Curriculum set to Phase {phase + 1}: {self.target_waypoint}")
        else:
            print(f"⚠️ Invalid phase {phase}. Valid range: 0-{len(self.CURRICULUM_WAYPOINTS)-1}")

    def set_target_waypoint(self, waypoint: np.ndarray):
        """
        Manually set target waypoint (disables curriculum for this waypoint).
        
        Parameters
        ----------
        waypoint : np.ndarray
            Target waypoint coordinates [x, y, z]
        """
        self.target_waypoint = np.array(waypoint, dtype=np.float32)
        print(f"📍 Target waypoint set to: {self.target_waypoint}")

    def get_curriculum_info(self):
        """Get current curriculum learning status."""
        avg_best_dist = np.mean(self.episode_best_distances) if self.episode_best_distances else float('inf')
        success_rate = self.phase_successes / max(1, len(self.episode_results))
        
        return {
            "enabled": self.CURRICULUM_ENABLED,
            "mode": "distance" if not self.CURRICULUM_USE_SUCCESS else "success",
            "current_phase": self.curriculum_phase + 1,
            "total_phases": len(self.CURRICULUM_WAYPOINTS),
            "current_waypoint": self.target_waypoint.tolist(),
            "final_waypoint": self.TARGET_WAYPOINT.tolist(),
            "distance_threshold": self.CURRICULUM_DISTANCE_THRESHOLD,
            "avg_best_distance": avg_best_dist,
            "success_threshold": self.CURRICULUM_SUCCESS_THRESHOLD,
            "recent_success_rate": success_rate,
            "episodes_evaluated": len(self.episode_best_distances),
            "eval_window": self.CURRICULUM_EVAL_WINDOW,
        }
