"""
Obstacle Gate Racing Environment for PPO (Stable Baselines 3)
=============================================================
Scenario 6: Combines Gate Racing (KB4) and Obstacle Navigation (KB5).
Drone must fly through 4 gates in sequence while avoiding 15 obstacle cylinders.

Gate Positions (spread out, ~3m Y gaps):
    Gate 0: [1.0,  2.5, 0.5]
    Gate 1: [-1.0, 5.5, 0.5]
    Gate 2: [1.5,  8.5, 0.5]
    Gate 3: [-1.0, 11.5, 0.5]

Obstacles (15 cylinders, placed at SIDES of flight path, not blocking):
    Start->G0: [-1.0,0.8], [2.0,1.5], [-0.5,2.0]
    G0->G1:    [1.5,3.2], [-1.5,3.8], [-2.0,4.5], [1.0,4.8]
    G1->G2:    [-2.0,6.2], [1.2,6.8], [2.5,7.5], [-1.0,7.8]
    G2->G3:    [2.0,9.2], [1.0,10.5], [-2.0,10.0], [-1.5,11.0]

Observation Space (48 dimensions):
    - KIN base (12): norm_pos_xy(2), norm_pos_z(1), norm_rp(2), norm_yaw(1),
                     norm_vel_xy(2), norm_vel_z(1), norm_ang_vel(3)
    - Current gate info (8): rel_pos(3), distance(1), direction(3), vel_alignment(1)
    - Next gate info (4): rel_pos(3), distance(1)
    Obstacle sensor (15): top5_dist(5), min_dist(1), near_flag(1), density(1),
                          vel_dir_ray(1), gate_dir_ray(1), fixed_5dirs(5)
    - Flight state (9): speed(1), time_remaining(1), gates_passed_norm(1), current_gate_norm(1),
                        collision_flag(1), tilt_mag(1), height_err(1), progress(1), close_to_gate(1)

Action: RPM (4 motors)
Algorithm: PPO

Author: project authors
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


class ObstacleGateRacingAviary(V6RotorLag, BaseRLAviary):
    """Single agent RL environment: fly through 4 gates while avoiding 15 obstacles."""

    ################################################################################
    # CONFIGURATION
    ################################################################################

    # Gate positions — spread out with ~3m Y gaps for navigable corridors
    # z=0.35 = center of actual gate opening (URDF opening is z=0.1 to z=0.6)
    GATE_POSITIONS = [
        np.array([1.0,   2.5, 0.35]),    # G0
        np.array([-1.0,  5.5, 0.35]),    # G1
        np.array([1.5,   8.5, 0.35]),    # G2
        np.array([-1.0, 11.5, 0.35]),    # G3
    ]
    # Gate opening dimensions from URDF (tinker.obj × 0.05, rotated 90° yaw)
    # Physical opening: X = ±0.5m (width=1.0m), Z = 0.1m to 0.6m (height=0.5m)
    # Frame top at z=0.7m, frame outer Y = ±0.75m
    GATE_OPENING_HALF_WIDTH  = 0.50   # ±0.50m in X from gate center
    GATE_OPENING_Z_MIN       = 0.10   # bottom of opening
    GATE_OPENING_Z_MAX       = 0.60   # top of opening (frame top at 0.7m)
    GATE_PASS_Y_TOLERANCE    = 0.3    # ±0.3m in Y (depth) for pass detection

    # Obstacle positions — placed at SIDES of the direct flight path, not blocking it.
    # Each obstacle is >0.6m from the straight line between consecutive gates.
    OBSTACLE_POSITIONS = [
        # Start [0,0] -> Gate 0 [1.0, 2.5]  (3 obstacles, flanking path)
        [1.0,  0.8, 0.0],     # left of path
        [2.0,   1.5, 0.0],     # right of path
        [0.5,  2.0, 0.0],     # left side
        # Gate 0 [1,2.5] -> Gate 1 [-1,5.5]  (4 obstacles, flanking path)
        [1.5,   3.2, 0.0],     # right side
        [-1.5,  3.8, 0.0],     # far left
        [-2.0,  4.5, 0.0],     # far left
        [-0.5,   4.8, 0.0],     # right side
        # Gate 1 [-1,5.5] -> Gate 2 [1.5,8.5]  (4 obstacles, flanking path)
        [-2.0,  6.2, 0.0],     # far left
        [1.2,   6.8, 0.0],     # right side
        [2.5,   7.5, 0.0],     # far right
        [-1.0,  7.8, 0.0],     # left side
        # Gate 2 [1.5,8.5] -> Gate 3 [-1,11.5]  (4 obstacles, flanking path)
        [2.0,   9.2, 0.0],     # right side
        [1.0,  10.5, 0.0],     # right of path
        [-2.0, 10.0, 0.0],     # far left
        [-1.5, 11.0, 0.0],     # left, near G3
    ]
    NUM_OBSTACLES       = 15
    OBSTACLE_RADIUS     = 0.08
    OBSTACLE_HEIGHT     = 2.0
    SAFETY_DISTANCE     = 0.25
    COLLISION_DISTANCE  = 0.12

    EPISODE_LEN_SEC = 30       # longer episode for wider course (11.5m)

    # Reward scales — gate-pass rewards >> per-step rewards
    # Per-step net = ALIVE + TIME = +0.03 (slightly positive → stay alive)
    # Full episode hover ≈ 900 × 0.03 = 27 vs Gate0 pass = 250 → gates dominate
    GATE_PASS_REWARD        = 250.0
    SEQUENTIAL_BONUS        = 150.0     # G0=250, G1=400, G2=550, G3=700 → total=2400
    COMPLETION_BONUS        = 500.0
    PROGRESS_WEIGHT         = 20.0      # monotone Y-ratchet reward (replaces dense distance shaping)
    PROXIMITY_SCALE         = 1.5       # max 1.5/step within 1m
    RANDOM_START_GATE_PROB  = 0.5       # curriculum: 50% of resets start at a random gate
    GATE_THICKNESS          = 0.5       # Y window for plane-crossing detection (meters)
    COLLISION_PENALTY       = -80.0
    NEAR_OBSTACLE_SCALE     = 2.0
    HEIGHT_PENALTY_SCALE    = 1.0
    TILT_PENALTY_SCALE      = 0.3
    TIME_PENALTY            = -0.05     # net per-step: +0.08 - 0.05 = +0.03
    ALIVE_REWARD            = 0.08      # slightly positive to keep drone alive
    BOUNDARY_PENALTY        = -30.0     # penalty for out-of-bounds truncation
    SPEED_OBSTACLE_PENALTY  = 3.0       # penalize high speed when obstacles ahead
    FORWARD_OBSTACLE_THRESHOLD = 1.5    # start speed penalty when obstacle < 1.5m ahead
    REWARD_CLIP_MIN         = -150.0
    REWARD_CLIP_MAX         = 500.0

    # Boundaries — wider Y for spread-out course
    X_MIN, X_MAX = -5.0, 5.0
    Y_MIN, Y_MAX = -2.0, 14.0
    Z_MIN, Z_MAX = 0.05, 3.0     # lower Z_MIN to reduce accidental truncation
    MAX_TILT     = 1.2
    MAX_VELOCITY = 5.0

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
                 act: ActionType = ActionType.RPM):

        self.gate_positions = [pos.copy() for pos in self.GATE_POSITIONS]
        self.num_gates      = len(self.gate_positions)
        self.obstacle_positions = [np.array(op) for op in self.OBSTACLE_POSITIONS]

        # Gate tracking
        self.current_target_gate  = 0
        self.gates_passed         = 0
        self.gates_passed_flags   = [False] * self.num_gates
        self.episode_start_gate   = 0        # curriculum bookkeeping for gates_completed metric

        # Progress ratchet state (monotone Y reward)
        self.max_y_reached = 0.0
        self.prev_pos      = np.array([0.0, 0.0, 0.35])

        # Distance tracking (kept only for _computeInfo distance-to-gate)
        self.prev_distance_to_gate    = 15.0
        self.initial_distance_to_gate = 15.0

        # Obstacle / collision tracking
        self.obstacle_ids           = []
        self.min_obstacle_distance  = float('inf')
        self.collided               = False
        self.truncated_by_boundary  = False

        # Episode tracking
        self.episode_steps = 0
        self.total_reward  = 0.0
        self.episode_count = 0

        # Action smoothing
        self.prev_action   = np.zeros(4)
        self._gui_enabled  = gui

        # Gate visual IDs
        self.gate_ids       = []
        self.gate_marker_ids = []

        if initial_xyzs is None:
            initial_xyzs = np.array([[0.0, 0.0, 0.35]])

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

        if gui:
            print("=" * 70)
            print("Obstacle Gate Racing PPO Environment")
            print("=" * 70)
            print(f"  Gates: {self.num_gates} | Obstacles: {self.NUM_OBSTACLES}")
            for i, gp in enumerate(self.gate_positions):
                print(f"    Gate {i}: [{gp[0]:.1f}, {gp[1]:.1f}, {gp[2]:.1f}]")
            print(f"  Episode length: {self.EPISODE_LEN_SEC}s")
            print("=" * 70)

    ################################################################################
    # OBSTACLES & MARKERS
    ################################################################################

    def _addObstacles(self):
        super()._addObstacles()

        # Load gate URDFs
        gate_urdf = pkg_resources.resource_filename('gym_pybullet_drones', 'assets/gate.urdf')
        for i, gate_pos in enumerate(self.gate_positions):
            gid = p.loadURDF(
                gate_urdf,
                [gate_pos[0], gate_pos[1], 0],
                p.getQuaternionFromEuler([0, 0, np.pi / 2]),
                useFixedBase=True,
                physicsClientId=self.CLIENT
            )
            # Disable gate collision so drone can fly through
            p.setCollisionFilterGroupMask(gid, -1, 0, 0, physicsClientId=self.CLIENT)
            self.gate_ids.append(gid)

        # Create colored sphere markers at each gate center
        gate_colors = [
            [1.0, 0.5, 0.0, 0.8],  # Orange  - Gate 0
            [1.0, 1.0, 0.0, 0.8],  # Yellow  - Gate 1
            [0.0, 1.0, 1.0, 0.8],  # Cyan    - Gate 2
            [1.0, 0.0, 1.0, 0.8],  # Magenta - Gate 3
        ]
        for i, gate_pos in enumerate(self.gate_positions):
            vis = p.createVisualShape(
                p.GEOM_SPHERE, radius=0.15,
                rgbaColor=gate_colors[i % len(gate_colors)],
                physicsClientId=self.CLIENT
            )
            mid = p.createMultiBody(
                baseMass=0, baseVisualShapeIndex=vis,
                basePosition=gate_pos.tolist(),
                physicsClientId=self.CLIENT
            )
            self.gate_marker_ids.append(mid)
            p.addUserDebugText(
                f"G{i}",
                [gate_pos[0], gate_pos[1], gate_pos[2] + 0.5],
                textColorRGB=[1, 1, 1], textSize=1.5,
                physicsClientId=self.CLIENT
            )

        # Create obstacle cylinders
        for obs_pos in self.obstacle_positions:
            col = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=self.OBSTACLE_RADIUS,
                height=self.OBSTACLE_HEIGHT,
                physicsClientId=self.CLIENT
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=self.OBSTACLE_RADIUS,
                length=self.OBSTACLE_HEIGHT,
                rgbaColor=[0.6, 0.3, 0.1, 1.0],
                physicsClientId=self.CLIENT
            )
            oid = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[obs_pos[0], obs_pos[1], self.OBSTACLE_HEIGHT / 2],
                physicsClientId=self.CLIENT
            )
            self.obstacle_ids.append(oid)

        # Blue sphere at start
        sv = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.2,
            rgbaColor=[0.0, 0.0, 1.0, 0.7],
            physicsClientId=self.CLIENT
        )
        p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=sv,
            basePosition=[0.0, 0.0, 0.35],
            physicsClientId=self.CLIENT
        )
        p.addUserDebugText(
            "START", [0.0, 0.0, 1.0],
            textColorRGB=[0, 0, 1], textSize=1.2,
            physicsClientId=self.CLIENT
        )

    ################################################################################
    # OBSERVATION SPACE (48 dims)
    ################################################################################

    def _observationSpace(self):
        return gym.spaces.Box(low=-np.inf, high=np.inf, shape=(48,), dtype=np.float32)

    def _computeObs(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return np.zeros(48, dtype=np.float32)
        obs = self._buildObservation(state)
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def _buildObservation(self, state):
        """Build 48-dim observation vector."""
        MAX_XY      = 10.0
        MAX_Z       = 3.0
        MAX_VEL_XY  = 4.0
        MAX_VEL_Z   = 2.0
        MAX_TILT    = 1.2
        MAX_DIST    = 15.0
        MAX_RANGE   = 5.0

        pos     = state[:3]
        rpy     = state[7:10]
        vel     = state[10:13]
        ang_vel = state[13:16]

        # === Base KIN (12 dims) ===
        norm_pos_xy  = np.clip(pos[:2], -MAX_XY, MAX_XY) / MAX_XY
        norm_pos_z   = np.clip(pos[2], 0.05, MAX_Z) / MAX_Z
        norm_rp      = np.clip(rpy[:2], -MAX_TILT, MAX_TILT) / MAX_TILT
        norm_yaw     = np.clip(rpy[2], -np.pi, np.pi) / np.pi
        norm_vel_xy  = np.clip(vel[:2], -MAX_VEL_XY, MAX_VEL_XY) / MAX_VEL_XY
        norm_vel_z   = np.clip(vel[2], -MAX_VEL_Z, MAX_VEL_Z) / MAX_VEL_Z
        av_norm      = np.linalg.norm(ang_vel)
        norm_ang_vel = ang_vel / max(av_norm, 2.0) if av_norm > 1e-6 else ang_vel

        base_kin = np.concatenate([
            norm_pos_xy, [norm_pos_z], norm_rp, [norm_yaw],
            norm_vel_xy, [norm_vel_z], norm_ang_vel
        ])  # 12

        # === Current gate info (8 dims) ===
        gate_info = np.zeros(8, dtype=np.float32)
        if self.current_target_gate < self.num_gates:
            tgt = self.gate_positions[self.current_target_gate]
            rel = tgt - pos
            dist = np.linalg.norm(rel)
            gate_info[0:3] = np.clip(rel / MAX_DIST, -1.0, 1.0)
            gate_info[3]   = np.clip(dist / MAX_DIST, 0.0, 1.0)
            if dist > 0.01:
                direction = rel / dist
                gate_info[4:7] = direction
            vel_mag = np.linalg.norm(vel)
            if vel_mag > 0.1 and dist > 0.1:
                gate_info[7] = np.clip(np.dot(vel / vel_mag, rel / max(dist, 0.01)), -1.0, 1.0)

        # === Next gate info (4 dims) ===
        next_info = np.zeros(4, dtype=np.float32)
        next_idx  = self.current_target_gate + 1
        if next_idx < self.num_gates:
            nxt_rel  = self.gate_positions[next_idx] - pos
            nxt_dist = np.linalg.norm(nxt_rel)
            next_info[0:3] = np.clip(nxt_rel / MAX_DIST, -1.0, 1.0)
            next_info[3]   = np.clip(nxt_dist / MAX_DIST, 0.0, 1.0)

        # === Obstacle sensor (15 dims) ===
        obs_sensor = self._computeObstacleSensor(pos, vel, MAX_RANGE)

        # === Flight state (9 dims) ===
        speed          = np.clip(np.linalg.norm(vel) / self.MAX_VELOCITY, 0.0, 1.0)
        elapsed        = self.episode_steps / max(self.CTRL_FREQ, 1)
        time_remaining = np.clip((self.EPISODE_LEN_SEC - elapsed) / self.EPISODE_LEN_SEC, 0.0, 1.0)
        # Gate-index obs leak removed: gates_norm/cur_gate_norm/progress all zeroed.
        # Rationale: these features let the policy condition on "which gate am I on"
        # and caused a hover-at-first-gate local optimum. Relative position to the
        # current gate (gate_info block above) is still available.
        gates_norm     = 0.0
        cur_gate_norm  = 0.0
        coll_flag      = 1.0 if self.collided else 0.0
        tilt_mag       = np.clip(np.sqrt(rpy[0]**2 + rpy[1]**2) / MAX_TILT, 0.0, 1.0)
        height_err     = np.clip(abs(pos[2] - 0.35) / 2.0, 0.0, 1.0)
        progress       = 0.0
        close_gate     = 0.0
        if self.current_target_gate < self.num_gates:
            d2g = np.linalg.norm(pos - self.gate_positions[self.current_target_gate])
            close_gate = 1.0 if d2g < 1.5 else 0.0

        flight_state = np.array([
            speed, time_remaining, gates_norm, cur_gate_norm,
            coll_flag, tilt_mag, height_err, progress, close_gate
        ], dtype=np.float32)  # 9

        obs = np.concatenate([base_kin, gate_info, next_info, obs_sensor, flight_state])
        return obs  # 12+8+4+15+9 = 48

    def _computeObstacleSensor(self, pos, vel, max_range):
        """15-dim obstacle sensor with velocity-relative directions.
        
        Dims 0-4: top 5 nearest obstacle distances
        Dim 5:    min obstacle distance
        Dim 6:    near flag
        Dim 7:    density
        Dim 8:    ray along velocity direction (forward obstacle awareness)
        Dim 9:    ray toward current gate (obstacles between drone and gate)
        Dims 10-14: 5 fixed-direction rays (±X, +Y, diag)
        """
        sensor = np.zeros(15, dtype=np.float32)

        distances = []
        for op in self.obstacle_positions:
            d2d = np.linalg.norm(pos[:2] - op[:2]) - self.OBSTACLE_RADIUS
            if pos[2] < self.OBSTACLE_HEIGHT:
                distances.append(max(0.01, d2d))
            else:
                distances.append(max(0.01, np.sqrt(max(d2d, 0)**2 + (pos[2] - self.OBSTACLE_HEIGHT)**2)))

        sorted_idx = np.argsort(distances)

        # Top 5 nearest (dims 0-4)
        for i in range(min(5, len(distances))):
            sensor[i] = np.clip(distances[sorted_idx[i]] / max_range, 0.0, 1.0)

        min_dist = min(distances) if distances else max_range
        sensor[5] = np.clip(min_dist / max_range, 0.0, 1.0)
        self.min_obstacle_distance = min_dist

        # Near flag (dim 6)
        sensor[6] = 1.0 if min_dist < self.SAFETY_DISTANCE else 0.0

        # Density within 2x safety distance (dim 7)
        near_count = sum(1 for d in distances if d < self.SAFETY_DISTANCE * 2)
        sensor[7]  = np.clip(near_count / 5.0, 0.0, 1.0)

        # --- Velocity-relative ray (dim 8): obstacle ahead in flight direction ---
        vel_2d_mag = np.linalg.norm(vel[:2])
        if vel_2d_mag > 0.1:
            vel_dir = np.array([vel[0] / vel_2d_mag, vel[1] / vel_2d_mag, 0.0])
        else:
            vel_dir = np.array([0.0, 1.0, 0.0])  # default forward

        # --- Gate-direction ray (dim 9): obstacles between drone and gate ---
        if self.current_target_gate < self.num_gates:
            gate_rel = self.gate_positions[self.current_target_gate][:2] - pos[:2]
            gate_2d_mag = np.linalg.norm(gate_rel)
            if gate_2d_mag > 0.1:
                gate_dir = np.array([gate_rel[0] / gate_2d_mag, gate_rel[1] / gate_2d_mag, 0.0])
            else:
                gate_dir = vel_dir.copy()
        else:
            gate_dir = vel_dir.copy()

        # 5 fixed peripheral directions
        fixed_dirs = [
            np.array([1.0,  0.0,  0.0]),                       # +X
            np.array([-1.0, 0.0,  0.0]),                       # -X
            np.array([0.0,  1.0,  0.0]),                       # +Y (forward in course)
            np.array([1.0,  1.0,  0.0]) / np.sqrt(2),         # +X+Y
            np.array([-1.0, 1.0,  0.0]) / np.sqrt(2),         # -X+Y
        ]

        all_ray_dirs = [vel_dir, gate_dir] + fixed_dirs  # 7 total

        for i, rd in enumerate(all_ray_dirs):
            ray_min = max_range
            for op in self.obstacle_positions:
                to_obs = np.array([op[0], op[1], pos[2]]) - pos
                proj   = np.dot(to_obs, rd)
                if proj > 0:
                    perp = np.linalg.norm(to_obs - proj * rd)
                    if perp < self.OBSTACLE_RADIUS + 0.3:
                        ray_min = min(ray_min, max(0.01, proj - self.OBSTACLE_RADIUS))
            sensor[8 + i] = np.clip(ray_min / max_range, 0.0, 1.0)

        return sensor

    def _get_forward_obstacle_distance(self, pos, vel):
        """Get minimum distance to obstacles along velocity direction."""
        vel_2d = vel[:2]
        vel_2d_mag = np.linalg.norm(vel_2d)
        if vel_2d_mag < 0.1:
            return float('inf')
        vel_dir = vel_2d / vel_2d_mag

        min_forward = float('inf')
        for op in self.obstacle_positions:
            to_obs = np.array([op[0] - pos[0], op[1] - pos[1]])
            proj = np.dot(to_obs, vel_dir)
            if proj <= 0:
                continue  # obstacle is behind
            # Perpendicular distance from velocity ray to obstacle center
            perp = abs(to_obs[0] * vel_dir[1] - to_obs[1] * vel_dir[0])
            # Check if drone's path intersects obstacle (obstacle radius + drone margin)
            if perp < self.OBSTACLE_RADIUS + 0.25:
                if pos[2] < self.OBSTACLE_HEIGHT:
                    forward_dist = max(0.01, proj - self.OBSTACLE_RADIUS)
                    min_forward = min(min_forward, forward_dist)
        return min_forward

    ################################################################################
    # REWARD
    ################################################################################

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return -5.0

        pos = state[:3]
        vel = state[10:13]
        rpy = state[7:10]
        reward = 0.0

        # 1) Monotone Y-progress ratchet (replaces distance-improvement shaping).
        #    Agent is only paid for net forward progress it has never reached before,
        #    so hovering at the first gate stops accumulating shaping reward.
        if self.current_target_gate < self.num_gates:
            delta_y = max(pos[1] - self.max_y_reached, 0.0)
            reward += delta_y * self.PROGRESS_WEIGHT
            if pos[1] > self.max_y_reached:
                self.max_y_reached = pos[1]

            # 2) Proximity bonus — small hint only within 1.0m of current gate.
            tgt  = self.gate_positions[self.current_target_gate]
            dist = np.clip(np.linalg.norm(pos - tgt), 0.01, 20.0)
            if dist < 1.0:
                reward += (1.0 - dist) * self.PROXIMITY_SCALE
            self.prev_distance_to_gate = dist

        # 4) Gate passing check
        gate_passed_idx = self._check_gate_passing(pos)
        if gate_passed_idx is not None:
            reward += self.GATE_PASS_REWARD
            reward += self.SEQUENTIAL_BONUS * self.gates_passed  # sequential bonus
            self.gates_passed         += 1
            self.current_target_gate  += 1
            # Update distance tracking
            if self.current_target_gate < self.num_gates:
                nxt = self.gate_positions[self.current_target_gate]
                self.prev_distance_to_gate = np.linalg.norm(pos - nxt)
            # Completion bonus
            if self.gates_passed >= self.num_gates:
                reward += self.COMPLETION_BONUS

        # 5) Obstacle collision / proximity
        min_dist = self._get_min_obstacle_distance(pos)
        if min_dist < self.COLLISION_DISTANCE:
            if not self.collided:
                self.collided = True
                reward += self.COLLISION_PENALTY
        elif min_dist < self.SAFETY_DISTANCE:
            ratio  = (self.SAFETY_DISTANCE - min_dist) / self.SAFETY_DISTANCE
            reward -= ratio * self.NEAR_OBSTACLE_SCALE

        # 5b) Speed penalty when obstacles are ahead — teach drone to decelerate
        vel_mag = np.linalg.norm(vel)
        if vel_mag > 0.3:
            fwd_obs_dist = self._get_forward_obstacle_distance(pos, vel)
            if fwd_obs_dist < self.FORWARD_OBSTACLE_THRESHOLD:
                speed_norm = vel_mag / self.MAX_VELOCITY
                closeness = 1.0 - fwd_obs_dist / self.FORWARD_OBSTACLE_THRESHOLD
                reward -= speed_norm * closeness * self.SPEED_OBSTACLE_PENALTY

        # 6) Height penalty — target z=0.35 (center of gate opening)
        reward -= abs(pos[2] - 0.35) * self.HEIGHT_PENALTY_SCALE

        # 7) Stability
        reward -= (abs(rpy[0]) + abs(rpy[1])) * self.TILT_PENALTY_SCALE

        # 8) Time + alive
        reward += self.TIME_PENALTY + self.ALIVE_REWARD

        # 9) Soft boundary penalty — gradient that pushes drone away from edges
        if pos[2] < 0.2:
            reward -= (0.2 - pos[2]) * 10.0   # strong push away from ground
        tilt_mag = np.sqrt(rpy[0]**2 + rpy[1]**2)
        if tilt_mag > 0.8:
            reward -= (tilt_mag - 0.8) * 5.0   # penalize extreme tilt before truncation

        reward = np.clip(float(reward), self.REWARD_CLIP_MIN, self.REWARD_CLIP_MAX)
        if np.isnan(reward) or np.isinf(reward):
            self.prev_pos = pos.copy()
            return -1.0
        self.total_reward += reward
        self.prev_pos = pos.copy()
        return reward

    def _check_gate_passing(self, pos):
        """Plane-crossing gate detection.

        Requires the drone to actually cross the gate's Y plane (prev_y < gate_y,
        curr_y >= gate_y) with X/Z inside the opening — prevents hover-farming
        reward by stopping in the detection volume without transiting through.
        """
        if self.current_target_gate >= self.num_gates:
            return None
        idx      = self.current_target_gate
        gate_pos = self.gate_positions[idx]
        if self.gates_passed_flags[idx]:
            return None
        half_t  = self.GATE_THICKNESS / 2.0
        prev_y  = float(self.prev_pos[1])
        curr_y  = float(pos[1])
        # Primary: crossing the gate-plane thickness window in one step
        plane_crossed = (prev_y < gate_pos[1] - half_t) and (curr_y >= gate_pos[1] + half_t)
        # Fallback: slow-speed crossing that never straddles full thickness in a step
        slow_cross    = (prev_y < gate_pos[1]) and (curr_y >= gate_pos[1])
        y_crossed = plane_crossed or slow_cross
        if not y_crossed:
            return None
        x_ok = abs(pos[0] - gate_pos[0]) < self.GATE_OPENING_HALF_WIDTH
        z_ok = (self.GATE_OPENING_Z_MIN <= pos[2] <= self.GATE_OPENING_Z_MAX)
        if x_ok and z_ok:
            self.gates_passed_flags[idx] = True
            return idx
        return None

    def _get_min_obstacle_distance(self, pos):
        min_d = float('inf')
        for op in self.obstacle_positions:
            d2d = np.linalg.norm(pos[:2] - op[:2]) - self.OBSTACLE_RADIUS
            if pos[2] < self.OBSTACLE_HEIGHT:
                min_d = min(min_d, d2d)
            else:
                min_d = min(min_d, np.sqrt(max(d2d, 0)**2 + (pos[2] - self.OBSTACLE_HEIGHT)**2))
        return max(0.01, min_d)

    ################################################################################
    # TERMINATION
    ################################################################################

    def _computeTerminated(self):
        # Obstacle collision terminates
        if self.collided:
            return True
        # All 4 gates passed
        if self.gates_passed >= self.num_gates:
            return True
        return False

    def _computeTruncated(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            self.truncated_by_boundary = True
            return True
        pos = state[:3]
        rpy = state[7:10]
        if (pos[0] < self.X_MIN or pos[0] > self.X_MAX or
                pos[1] < self.Y_MIN or pos[1] > self.Y_MAX or
                pos[2] < self.Z_MIN or pos[2] > self.Z_MAX):
            self.truncated_by_boundary = True
            return True
        if np.sqrt(rpy[0]**2 + rpy[1]**2) > self.MAX_TILT:
            self.truncated_by_boundary = True
            return True
        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        return False

    ################################################################################
    # INFO & RESET
    ################################################################################

    def _computeInfo(self):
        state = self._getDroneStateVector(0)
        pos   = state[:3]
        dist  = 0.0
        if self.current_target_gate < self.num_gates:
            dist = float(np.linalg.norm(pos - self.gate_positions[self.current_target_gate]))
        return {
            "gates_passed":           int(self.gates_passed),
            "episode_start_gate":     int(self.episode_start_gate),
            # apples-to-apples gate count against non-curriculum baselines
            "gates_completed":        int(self.gates_passed - self.episode_start_gate),
            "current_target_gate":    int(self.current_target_gate),
            "collision":              bool(self.collided),
            "distance_to_gate":       dist,
            "min_obstacle_distance":  float(self.min_obstacle_distance),
            "gates_passed_flags":     list(self.gates_passed_flags),
            "success":                self.gates_passed >= self.num_gates,
            "total_reward":           float(self.total_reward),
            "episode_steps":          int(self.episode_steps),
        }

    def reset(self, seed=None, options=None):
        # Curriculum: with RANDOM_START_GATE_PROB, begin episode already "past"
        # an earlier gate (target is a later one). Drone still physically spawns
        # at the origin, but earlier gates are marked passed and max_y_reached is
        # advanced so the progress ratchet does not pay for retracing old ground.
        if np.random.random() < self.RANDOM_START_GATE_PROB:
            start_gate = int(np.random.randint(0, self.num_gates))
        else:
            start_gate = 0

        self.current_target_gate  = start_gate
        self.gates_passed         = start_gate
        self.episode_start_gate   = start_gate
        self.gates_passed_flags   = [i < start_gate for i in range(self.num_gates)]

        initial_pos = np.array([0.0, 0.0, 0.35])
        # Seed max_y_reached to the Y of the gate just before start_gate so that
        # the ratchet only pays from there onward (approximate — drone spawn is
        # still origin, so early steps can still collect some ratchet reward on
        # net novel forward Y; that's acceptable curriculum shaping).
        if start_gate > 0:
            self.max_y_reached = float(self.gate_positions[start_gate - 1][1])
        else:
            self.max_y_reached = 0.0
        self.prev_pos              = initial_pos.copy()

        tgt_gate = self.gate_positions[min(start_gate, self.num_gates - 1)]
        self.prev_distance_to_gate    = float(np.linalg.norm(initial_pos - tgt_gate))
        self.initial_distance_to_gate = self.prev_distance_to_gate

        self.collided              = False
        self.truncated_by_boundary = False
        self.min_obstacle_distance = float('inf')
        self.episode_steps         = 0
        self.total_reward          = 0.0
        self.episode_count        += 1
        self.prev_action           = np.zeros(4)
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

def make_obstacle_gate_racing_env(rank: int = 0, seed: int = 0, gui: bool = False):
    def _init():
        env = ObstacleGateRacingAviary(gui=gui, obs=ObservationType.KIN, act=ActionType.RPM)
        env.reset(seed=seed + rank)
        return env
    return _init
