"""
Gate Racing Environment for PPO (Stable Baselines 3)
=====================================================
Kịch bản: Drone bay xuyên qua 4 cổng theo thứ tự 1→2→3→4

Gate Positions:
    Gate 1: [1.2, 1.0, 0.5]
    Gate 2: [-1.5, 3.2, 0.5]
    Gate 3: [1.8, 5.8, 0.5]
    Gate 4: [-2.0, 8.5, 0.5]

Đặc điểm:
- Sử dụng KIN observation type (12 dims base + gate info)
- Sử dụng RPM action type
- Reward function thiết kế cho sequential gate passing
- Hỗ trợ vectorized environment (SubprocVecEnv)
- Tối ưu cho PPO từ Stable Baselines 3

Observation Space (36 dimensions):
- Base KIN (12): pos, rpy, vel, ang_vel (normalized)
- Current gate relative position (3): normalized relative position
- Current gate distance (1): normalized distance
- Gate index (1): current target gate index (normalized 0-1)
- Gates passed (1): progress (0, 0.25, 0.5, 0.75, 1.0)
- Next gate relative position (3): if available
- Direction to gate (3): normalized direction vector
- Velocity alignment (1): dot product of velocity and direction
- Time remaining (1): normalized
- Additional info (10): flight metrics

Author: project authors
Date: 2026-02-04
"""

import os
import numpy as np
import pybullet as p
import pkg_resources
import gymnasium as gym

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary

try:
    from .v6_actuation import V6RotorLag
except ImportError:
    from v6_actuation import V6RotorLag

from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


class GateRacingAviary(V6RotorLag, BaseRLAviary):
    """
    Single agent RL environment: Fly through 4 gates sequentially.
    
    Kịch bản:
    1. Drone bắt đầu từ vị trí [0, 0, 0.5]
    2. Bay qua 4 cổng theo thứ tự: Gate1 → Gate2 → Gate3 → Gate4
    3. Phải đi XUYÊN QUA từng cổng (không bay vòng)
    4. Thành công khi qua hết 4 cổng
    
    Gate Positions:
        Gate 1: [1.2, 1.0, 0.5]
        Gate 2: [-1.5, 3.2, 0.5]
        Gate 3: [1.8, 5.8, 0.5]
        Gate 4: [-2.0, 8.5, 0.5]
    """

    ################################################################################
    # CONFIGURATION CONSTANTS
    ################################################################################
    
    # ═══════════════════════════════════════════════════════════════════════════
    # GATE CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Gate positions - User specified
    GATE_POSITIONS = [
        np.array([1.2, 1.0, 0.5]),    # Gate 1
        np.array([-1.5, 3.2, 0.5]),   # Gate 2
        np.array([1.8, 5.8, 0.5]),    # Gate 3
        np.array([-2.0, 8.5, 0.5])    # Gate 4
    ]
    
    # Gate passing detection parameters
    GATE_WIDTH = 1.2        # Gate width for passing detection (meters)
    GATE_HEIGHT = 1.2       # Gate height for passing detection (meters)
    GATE_THICKNESS = 0.5    # Gate thickness for passing detection (meters)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # EPISODE CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    EPISODE_LEN_SEC = 20    # Max episode length in seconds
    
    # ═══════════════════════════════════════════════════════════════════════════
    # REWARD CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    # 4-fix reward redesign
    PROGRESS_WEIGHT = 20.0            # Y-ratchet monotone progress
    GATE_PASS_REWARD = 50.0           # Base reward for passing a gate
    SEQUENTIAL_BONUS = 30.0           # Bonus for passing in correct order
    COMPLETION_BONUS = 200.0          # Bonus for completing all 4 gates
    TIME_PENALTY = -0.02              # Small time penalty per step
    ALIVE_REWARD = 0.05               # Small reward for staying alive

    # 4-fix gate detection
    GATE_THICKNESS_HALF = 0.2         # Y-plane crossing half-thickness
    GATE_WIDTH_HALF = 0.6             # XZ bounds for gate pass
    GATE_HEIGHT_HALF = 0.6

    # 4-fix curriculum
    RANDOM_START_GATE_PROB = 0.5      # Probability of starting at random gate
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ENVIRONMENT BOUNDARIES
    # ═══════════════════════════════════════════════════════════════════════════
    
    XY_BOUND = 6.0           # Max X/Y distance from center
    Y_MIN = -2.0             # Min Y position
    Y_MAX = 12.0             # Max Y position (beyond last gate)
    Z_MIN = 0.05             # Crash threshold
    Z_MAX = 3.0              # Max altitude
    MAX_TILT = 1.2           # ~70 degrees max tilt before truncation
    MAX_VELOCITY = 5.0       # Max velocity before penalty
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ACTION CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    
    ACTION_SMOOTHING = 0.0  # v6: retired, the actuator model is V6RotorLag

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
        Initialize the Gate Racing environment.
        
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
        
        # Gate tracking - IMPORTANT: Sequential passing
        self.gate_positions = [pos.copy() for pos in self.GATE_POSITIONS]
        self.current_target_gate = 0
        self.gates_passed = 0
        self.gates_passed_flags = [False] * len(self.gate_positions)

        # 4-fix: Y-ratchet and plane-crossing state
        self._max_y_reached = 0.0
        self._prev_pos = np.array([0.0, 0.0, 0.5])
        self._episode_start_gate = 0

        # Collision tracking (kept for info, but no longer terminates)
        self.collided = False
        
        # Episode tracking
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count = 0
        
        # Action smoothing
        self.prev_action = np.zeros(4)
        
        # Store GUI flag
        self._gui_enabled = gui
        
        # Gate visual IDs
        self.gate_ids = []
        self.gate_marker_ids = []
        
        # Wait counter for termination visualization
        self.wait_counter = 0
        self.waiting = False
        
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
            print("═" * 70)
            print("Gate Racing PPO Environment - SEQUENTIAL 4 GATES")
            print("═" * 70)
            print(f"  Algorithm: PPO (Stable Baselines 3)")
            print(f"  Observation: KIN + Gate Info")
            print(f"  Action: RPM")
            print(f"  Number of Gates: {len(self.gate_positions)}")
            for i, pos in enumerate(self.gate_positions):
                print(f"    Gate {i+1}: [{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}]")
            print(f"  Gate Detection: Width={self.GATE_WIDTH}m, Height={self.GATE_HEIGHT}m")
            print(f"  Max Episode Length: {self.EPISODE_LEN_SEC}s")
            print("═" * 70)

    ################################################################################
    # ENVIRONMENT SETUP
    ################################################################################

    def _addObstacles(self):
        """Add gates and visual markers to the environment."""
        super()._addObstacles()
        
        # Load gate URDFs
        for i, gate_pos in enumerate(self.gate_positions):
            gate_id = p.loadURDF(
                pkg_resources.resource_filename('gym_pybullet_drones', 'assets/gate.urdf'),
                [gate_pos[0], gate_pos[1], 0],  # Gate base at ground level
                p.getQuaternionFromEuler([0, 0, np.pi/2]),  # Rotated 90 degrees
                physicsClientId=self.CLIENT
            )
            self.gate_ids.append(gate_id)
        
        # Add visual markers for current target gate
        self._create_gate_markers()
    
    def _create_gate_markers(self):
        """Create visual markers for gates."""
        # Create markers for each gate
        colors = [
            [1, 0.5, 0, 0.8],   # Orange - Gate 1
            [1, 1, 0, 0.8],     # Yellow - Gate 2
            [0, 1, 1, 0.8],     # Cyan - Gate 3
            [1, 0, 1, 0.8]      # Magenta - Gate 4
        ]
        
        for i, gate_pos in enumerate(self.gate_positions):
            # Create sphere marker at gate center
            marker_visual = p.createVisualShape(
                shapeType=p.GEOM_SPHERE,
                radius=0.15,
                rgbaColor=colors[i % len(colors)],
                physicsClientId=self.CLIENT
            )
            
            marker_id = p.createMultiBody(
                baseMass=0,
                baseVisualShapeIndex=marker_visual,
                basePosition=gate_pos.tolist(),
                physicsClientId=self.CLIENT
            )
            self.gate_marker_ids.append(marker_id)
            
            # Add gate number text
            p.addUserDebugText(
                f"G{i+1}",
                [gate_pos[0], gate_pos[1], gate_pos[2] + 0.5],
                textColorRGB=[1, 1, 1],
                textSize=1.5,
                physicsClientId=self.CLIENT
            )
    
    def _update_target_gate_marker(self):
        """Update visual indication of current target gate."""
        # Change color of current target gate marker to green
        if self._gui_enabled and self.current_target_gate < len(self.gate_marker_ids):
            # Highlight current target
            pass  # The gate markers are already visible

    ################################################################################
    # OBSERVATION SPACE
    ################################################################################

    def _observationSpace(self):
        """
        Define observation space.
        
        Returns
        -------
        gym.spaces.Box
            Observation space với shape (36,)
            - Base KIN: 12 dims (pos, rpy, vel, ang_vel)
            - Gate info: 24 dims
        """
        total_dim = 36
        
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
            Observation vector (36 dimensions)
        """
        state = self._getDroneStateVector(0)
        
        # Check for NaN
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return np.zeros(36, dtype=np.float32)
        
        obs = self._clipAndNormalizeState(state)
        
        # Safety check
        if np.any(np.isnan(obs)) or np.any(np.isinf(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return obs.astype(np.float32)

    def _clipAndNormalizeState(self, state):
        """
        Normalize state to observation.
        
        Parameters
        ----------
        state : np.array
            Raw state vector
            
        Returns
        -------
        np.array
            Normalized observation (36 dimensions)
        """
        # Safety check
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return np.zeros(36, dtype=np.float32)
        
        # Normalization constants
        MAX_LIN_VEL_XY = 4.0
        MAX_LIN_VEL_Z = 2.0
        MAX_XY = 10.0
        MAX_Z = 3.0
        MAX_PITCH_ROLL = 1.2
        
        # Extract and clip state components
        pos = state[:3]
        quat = state[3:7]
        rpy = state[7:10]
        vel = state[10:13]
        ang_vel = state[13:16]
        
        # Normalize position
        clipped_pos_xy = np.clip(pos[:2], -MAX_XY, MAX_XY)
        clipped_pos_z = np.clip(pos[2], 0.05, MAX_Z)
        normalized_pos_xy = clipped_pos_xy / MAX_XY
        normalized_pos_z = clipped_pos_z / MAX_Z
        
        # Normalize orientation
        clipped_rp = np.clip(rpy[:2], -MAX_PITCH_ROLL, MAX_PITCH_ROLL)
        normalized_rp = clipped_rp / MAX_PITCH_ROLL
        normalized_y = np.clip(rpy[2], -np.pi, np.pi) / np.pi
        
        # Normalize velocity
        clipped_vel_xy = np.clip(vel[:2], -MAX_LIN_VEL_XY, MAX_LIN_VEL_XY)
        clipped_vel_z = np.clip(vel[2], -MAX_LIN_VEL_Z, MAX_LIN_VEL_Z)
        normalized_vel_xy = clipped_vel_xy / MAX_LIN_VEL_XY
        normalized_vel_z = clipped_vel_z / MAX_LIN_VEL_Z
        
        # Normalize angular velocity
        ang_vel_norm = np.linalg.norm(ang_vel)
        if ang_vel_norm > 1e-6:
            normalized_ang_vel = ang_vel / max(ang_vel_norm, 2.0)
        else:
            normalized_ang_vel = ang_vel
        
        # Gate information (12 dimensions)
        gate_info = self._computeGateInfo(pos, vel)
        
        # Construct final observation
        norm_and_clipped = np.hstack([
            normalized_pos_xy,      # 2
            normalized_pos_z,       # 1
            quat,                   # 4
            normalized_rp,          # 2
            normalized_y,           # 1
            normalized_vel_xy,      # 2
            normalized_vel_z,       # 1
            normalized_ang_vel,     # 3
            state[16:20],           # 4 (last action/motor info)
            gate_info               # 16
        ])
        
        # Final safety clip
        norm_and_clipped = np.nan_to_num(norm_and_clipped, nan=0.0, posinf=1.0, neginf=-1.0)
        norm_and_clipped = np.clip(norm_and_clipped, -10.0, 10.0)
        
        return norm_and_clipped.reshape(-1).astype(np.float32)

    def _computeGateInfo(self, current_pos, current_vel):
        """
        Compute gate-specific information for observation.
        
        Parameters
        ----------
        current_pos : np.array
            Current drone position
        current_vel : np.array
            Current drone velocity
            
        Returns
        -------
        np.array
            16-dimensional gate info vector
        """
        gate_info = np.zeros(16, dtype=np.float32)
        MAX_DIST = 12.0
        
        try:
            # Current target gate info
            if self.current_target_gate < len(self.gate_positions):
                target_pos = self.gate_positions[self.current_target_gate]
                
                # 1-3: Relative position to current target gate (normalized)
                rel_pos = target_pos - current_pos
                gate_info[0:3] = np.clip(rel_pos / MAX_DIST, -1.0, 1.0)
                
                # 4: Distance to current gate (normalized)
                distance = np.linalg.norm(rel_pos)
                gate_info[3] = np.clip(distance / MAX_DIST, 0.0, 1.0)
                
                # 5: Direction to gate (normalized direction vector)
                if distance > 0.1:
                    direction = rel_pos / distance
                    gate_info[4:7] = direction
                
                # 7: Velocity alignment with direction to gate
                vel_magnitude = np.linalg.norm(current_vel)
                if vel_magnitude > 0.1 and distance > 0.1:
                    vel_direction = current_vel / vel_magnitude
                    direction = rel_pos / distance
                    alignment = np.dot(vel_direction, direction)
                    gate_info[7] = np.clip(alignment, -1.0, 1.0)
                
                # 8: Current target gate index (zeroed: obs leak — reward signal)
                gate_info[8] = 0.0

                # 9: Gates passed progress (zeroed: obs leak — reward signal)
                gate_info[9] = 0.0
                
                # 10: Close to gate flag
                gate_info[10] = 1.0 if distance < 2.0 else 0.0
                
                # 11: Very close to gate flag
                gate_info[11] = 1.0 if distance < 1.0 else 0.0
                
            else:
                # All gates passed
                gate_info[8] = 1.0
                gate_info[9] = 1.0
            
            # 12: Time remaining (normalized)
            time_elapsed = self.episode_steps / self.CTRL_FREQ
            time_remaining = (self.EPISODE_LEN_SEC - time_elapsed) / self.EPISODE_LEN_SEC
            gate_info[12] = np.clip(time_remaining, 0.0, 1.0)
            
            # 13: Next gate relative Y (important for zigzag path)
            if self.current_target_gate < len(self.gate_positions):
                gate_info[13] = np.clip(
                    (self.gate_positions[self.current_target_gate][1] - current_pos[1]) / MAX_DIST,
                    -1.0, 1.0
                )
            
            # 14: Height error
            target_height = 0.5  # Gates are at 0.5m
            gate_info[14] = np.clip((target_height - current_pos[2]) / 2.0, -1.0, 1.0)
            
            # 15: Speed (normalized)
            gate_info[15] = np.clip(np.linalg.norm(current_vel) / self.MAX_VELOCITY, 0.0, 1.0)
            
        except Exception as e:
            print(f"Warning: Error computing gate info: {e}")
        
        return gate_info

    ################################################################################
    # REWARD COMPUTATION
    ################################################################################

    def _computeReward(self):
        """4-fix reward: Y-ratchet progress + plane-crossing gates."""
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return -5.0

        pos = state[:3]
        reward = 0.0

        active = self.current_target_gate < len(self.gate_positions)

        # Fix 1: Monotone Y-ratchet progress
        if active:
            delta_y = max(pos[1] - self._max_y_reached, 0.0)
            reward += self.PROGRESS_WEIGHT * delta_y
        self._max_y_reached = max(self._max_y_reached, pos[1])

        # Fix 2: Gate passing via Y-plane crossing with XZ bounds
        for gate_i in range(len(self.gate_positions)):
            gate_pos = self.gate_positions[gate_i]
            if self.gates_passed_flags[gate_i]:
                continue
            # Y-plane crossing check
            prev_y = self._prev_pos[1]
            curr_y = pos[1]
            half_t = self.GATE_THICKNESS_HALF
            plane_crossed = (prev_y < gate_pos[1] - half_t) and (curr_y >= gate_pos[1] + half_t)
            slow_cross = (prev_y < gate_pos[1]) and (curr_y >= gate_pos[1])
            y_crossed = plane_crossed or slow_cross
            x_in = abs(pos[0] - gate_pos[0]) < self.GATE_WIDTH_HALF
            z_in = abs(pos[2] - gate_pos[2]) < self.GATE_HEIGHT_HALF
            if y_crossed and x_in and z_in:
                self.gates_passed_flags[gate_i] = True
                reward += self.GATE_PASS_REWARD
                if gate_i == self.current_target_gate:
                    reward += self.SEQUENTIAL_BONUS
                    self.current_target_gate += 1
                    self.gates_passed += 1
                    if gate_i == len(self.gate_positions) - 1:
                        reward += self.COMPLETION_BONUS

        # Update _prev_pos AFTER gate check
        self._prev_pos = pos.copy()

        # Alive + time
        reward += self.ALIVE_REWARD + self.TIME_PENALTY

        reward = np.clip(float(reward), -100.0, 500.0)
        if np.isnan(reward) or np.isinf(reward):
            return -1.0
        return float(reward)

    def _check_gate_passing(self, pos):
        """
        Check if drone has passed through current target gate.
        
        Parameters
        ----------
        pos : np.array
            Current drone position
            
        Returns
        -------
        int or None
            Index of passed gate, or None
        """
        # Only check current target gate
        if self.current_target_gate >= len(self.gate_positions):
            return None
        
        gate_index = self.current_target_gate
        gate_pos = self.gate_positions[gate_index]
        
        # Already passed this gate
        if self.gates_passed_flags[gate_index]:
            return None
        
        # Check if drone is within gate passing zone
        x_in_gate = abs(pos[0] - gate_pos[0]) < self.GATE_WIDTH / 2
        y_in_gate = abs(pos[1] - gate_pos[1]) < self.GATE_THICKNESS / 2
        z_in_gate = abs(pos[2] - gate_pos[2]) < self.GATE_HEIGHT / 2
        
        if x_in_gate and y_in_gate and z_in_gate:
            self.gates_passed_flags[gate_index] = True
            return gate_index
        
        return None

    def _check_collision(self):
        """
        Check for collision with gates.
        
        Returns
        -------
        bool
            True if collision detected
        """
        try:
            for gate_id in self.gate_ids:
                contact_points = p.getContactPoints(
                    bodyA=self.DRONE_IDS[0],
                    bodyB=gate_id,
                    physicsClientId=self.CLIENT
                )
                if len(contact_points) > 0:
                    return True
        except Exception as e:
            pass
        return False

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
        # Success: all gates passed
        if self.gates_passed >= len(self.gate_positions):
            return True

        # 4-fix: collision no longer terminates
        return False

    def _computeTruncated(self):
        """
        Check if episode should be truncated (time limit or boundary).
        
        Returns
        -------
        bool
            True if episode should be truncated
        """
        state = self._getDroneStateVector(0)
        
        # Invalid state check
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return True
        
        pos = state[:3]
        rpy = state[7:10]
        
        # Boundary checks
        if (abs(pos[0]) > self.XY_BOUND or
            pos[1] < self.Y_MIN or pos[1] > self.Y_MAX or
            pos[2] < self.Z_MIN or pos[2] > self.Z_MAX):
            return True
        
        # Orientation bounds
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
        """
        Compute info dictionary.
        
        Returns
        -------
        dict
            Information about current state
        """
        state = self._getDroneStateVector(0)
        pos = state[:3]
        
        # Distance to current target
        distance = 0.0
        if self.current_target_gate < len(self.gate_positions):
            distance = np.linalg.norm(pos - self.gate_positions[self.current_target_gate])
        
        return {
            "gates_passed": int(self.gates_passed),
            "current_target_gate": int(self.current_target_gate),
            "collision": bool(self.collided),
            "distance_to_gate": float(distance),
            "gates_passed_flags": self.gates_passed_flags.copy(),
            "success": self.gates_passed >= len(self.gate_positions),
            "total_reward": float(self.total_reward),
            "episode_steps": int(self.episode_steps)
        }

    def reset(self, seed=None, options=None):
        """
        Reset the environment.
        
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
        # Reset gate tracking
        self.gates_passed_flags = [False] * len(self.gate_positions)
        self.collided = False
        self.episode_steps = 0
        self.total_reward = 0.0
        self.episode_count += 1
        self.prev_action = np.zeros(4)

        # Fix 3: Random start-gate curriculum
        if np.random.random() < self.RANDOM_START_GATE_PROB:
            start_gate = np.random.randint(0, len(self.gate_positions))
        else:
            start_gate = 0

        self.current_target_gate = start_gate
        self.gates_passed = start_gate
        self._episode_start_gate = start_gate
        # Mark earlier gates as passed
        for i in range(start_gate):
            self.gates_passed_flags[i] = True

        # Spawn Y: 0 for gate-0 start, else just behind previous gate
        if start_gate > 0:
            spawn_y = self.gate_positions[start_gate - 1][1] + 0.3
        else:
            spawn_y = 0.0
        self._max_y_reached = spawn_y
        self._prev_pos = np.array([0.0, spawn_y, 0.5])

        obs_info = super().reset(seed=seed, options=options)

        # Override drone position for curriculum spawn
        if start_gate > 0:
            spawn_pos = [0.0, spawn_y, 0.5]
            spawn_quat = p.getQuaternionFromEuler([0, 0, 0])
            p.resetBasePositionAndOrientation(
                self.DRONE_IDS[0], spawn_pos, spawn_quat,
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

def make_gate_racing_env(rank: int = 0, seed: int = 0, gui: bool = False):
    """
    Factory function to create a GateRacingAviary environment.
    
    Parameters
    ----------
    rank : int
        Environment rank for seed offset
    seed : int
        Base random seed
    gui : bool
        Enable GUI visualization
        
    Returns
    -------
    callable
        Function that creates the environment
    """
    def _init():
        env = GateRacingAviary(
            gui=gui,
            obs=ObservationType.KIN,
            act=ActionType.RPM
        )
        env.reset(seed=seed + rank)
        return env
    return _init
