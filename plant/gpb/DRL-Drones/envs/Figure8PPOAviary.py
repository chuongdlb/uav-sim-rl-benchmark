import numpy as np
import math
from gymnasium import spaces
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


try:
    from .v6_actuation import V6RotorLag
except ImportError:
    from v6_actuation import V6RotorLag


class Figure8Aviary(V6RotorLag, BaseRLAviary):
    """Single agent RL problem: follow a horizontal figure-8 trajectory using kin-rpm."""

    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int=240,
                 ctrl_freq: int=30,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN,
                 act: ActionType=ActionType.RPM
                 ):
        """Initialization of the figure-8 environment.

        The environment produces kinematic observations and accepts RPM actions by default.
        The target is a time-parameterized figure-8 (Lissajous-like) in the X-Y plane at a fixed height.
        """
        # Episode length and basic params
        self.EPISODE_LEN_SEC = 20
        # Amplitude of figure-8 in meters
        self._amp_x = 2.0
        self._amp_y = 1.5
        # Desired height
        self._height = 1.0
        # How quickly to traverse the curve over the episode
        self._omega = 2.0 * math.pi / float(self.EPISODE_LEN_SEC)

        super().__init__(drone_model=drone_model,
                         num_drones=1,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act)

        # Reward shaping scales
        self._pos_scale = 4.0    # position tracking scale
        self._vel_align_scale = 1.5
        self._stability_scale = 0.5
        self._collision_penalty = -25.0
        self._time_penalty = -0.005
        self._completion_bonus = 50.0

        self._tracking_error_integral = 0.0

    ################################################################################

    def _figure8_target(self, t_sec):
        """Return desired target position and velocity at time t (seconds)."""
        # Lissajous / figure-8 style: x = A*sin(w t), y = B*sin(2 w t)
        x = self._amp_x * math.sin(self._omega * t_sec)
        y = self._amp_y * math.sin(2.0 * self._omega * t_sec)
        z = self._height

        # velocities (derivative)
        vx = self._amp_x * self._omega * math.cos(self._omega * t_sec)
        vy = self._amp_y * 2.0 * self._omega * math.cos(2.0 * self._omega * t_sec)
        vz = 0.0

        return np.array([x, y, z]), np.array([vx, vy, vz])

    ################################################################################

    def _preprocessAction(self, action):
        """v6: single mode-scaled map shared by every scenario (envs/v6_actuation.py)."""
        try:
            from .v6_actuation import v6_rpm      # envs/ is imported as a package
        except ImportError:
            from v6_actuation import v6_rpm       # ...unless it is on sys.path directly
        return v6_rpm(action, self.HOVER_RPM, self.MAX_RPM, self.NUM_DRONES)

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return float(self._collision_penalty)

        pos = state[0:3]
        vel = state[10:13]
        rpy = state[7:10]
        ang_vel = state[13:16]

        t_sec = self.step_counter / self.PYB_FREQ
        target_pos, target_vel = self._figure8_target(t_sec)

        # Position error
        pos_err = np.linalg.norm(pos - target_pos)
        pos_reward = max(0.0, 1.0 - (pos_err / (self._pos_scale))) * 2.0

        # Velocity alignment reward (encourage moving toward target direction)
        vel_mag = np.linalg.norm(vel)
        vel_reward = 0.0
        rel = target_pos - pos
        rel_norm = np.linalg.norm(rel)
        if vel_mag > 1e-6 and rel_norm > 1e-6:
            vel_dir = vel / vel_mag
            rel_dir = rel / rel_norm
            align = np.dot(vel_dir, rel_dir)
            vel_reward = max(-1.0, align) * self._vel_align_scale

        # Stability penalty (tilt and angular velocity)
        stability = -(abs(rpy[0]) + abs(rpy[1])) * self._stability_scale - 0.05 * np.linalg.norm(ang_vel)

        # Collision check
        collide = False
        try:
            collide = self._check_collision() if hasattr(self, '_check_collision') else False
        except Exception:
            collide = False

        if collide:
            return float(self._collision_penalty)

        # Time penalty to encourage efficiency
        time_pen = self._time_penalty

        # Integrate tracking error for small smoothing (not used for termination)
        self._tracking_error_integral += pos_err * (1.0 / max(1, self.PYB_FREQ))
        tracking_pen = -0.0 * self._tracking_error_integral

        # Completion bonus: if average pos_err over last steps is small and near end
        completion = 0.0
        if (self.step_counter / self.PYB_FREQ) > (self.EPISODE_LEN_SEC - 1.0):
            if pos_err < 0.4:
                completion = self._completion_bonus * 0.2

        reward = float(pos_reward + vel_reward + stability + time_pen + tracking_pen + completion)
        reward = float(np.clip(reward, -100.0, 200.0))
        if np.isnan(reward) or np.isinf(reward):
            return -10.0
        return reward

    ################################################################################

    def _computeTruncated(self):
        state = self._getDroneStateVector(0)
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            return True

        pos = state[0:3]
        rpy = state[7:10]

        # Boundaries: keep the drone in a reasonable area. v6 unification 2026-09-20: the FLOOR
        # moved to _computeTerminated -- it is a crash, and SB3 bootstraps V(s) through a
        # truncation, so it was being valued as an interrupted flight. gpb S1/S2, Flightmare and
        # IsaacLab all terminate the floor.
        if abs(pos[0]) > 6.0 or abs(pos[1]) > 6.0 or pos[2] > 4.0:
            return True

        # The per-axis 1.5 rad check that used to sit here is retired: it is unreachable behind
        # the combined 1.2 rad terminate, which fires on the same step.

        # Time limit handled by base class via EPISODE_LEN_SEC
        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True

        return False

    ################################################################################

    MAX_TILT = 1.2  # 1.2 rad, harmonised across all four stacks (2026-09-12)

    def _computeTerminated(self):
        # Terminate on collision if collision detector exists
        try:
            if hasattr(self, '_check_collision') and self._check_collision():
                return True
        except Exception:
            pass
        # v6 unification 2026-09-20: the floor is a crash and TERMINATES, as on gpb S1/S2,
        # Flightmare and IsaacLab. Same 0.05 m threshold it had as a truncation.
        state_v6 = self._getDroneStateVector(0)
        if state_v6[2] < 0.05:
            return True
        # Harmonised tilt kill-switch. This scenario had none, so a tumbling drone flew the whole
        # episode here while the same tumble ended it on S1 and S2.
        rpy = state_v6[7:10]
        if float(np.sqrt(rpy[0] ** 2 + rpy[1] ** 2)) > self.MAX_TILT:
            return True
        return False

    ################################################################################

    def _computeInfo(self):
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        t_sec = self.step_counter / self.PYB_FREQ
        target_pos, _ = self._figure8_target(t_sec)
        tracking_error = float(np.linalg.norm(pos - target_pos))
        return {
            "tracking_error": tracking_error,
            "time": float(t_sec)
        }

    ################################################################################

    def reset(self, seed=None, options=None):
        self._tracking_error_integral = 0.0
        # place drone near the start of the curve
        t0 = 0.0
        start_pos, _ = self._figure8_target(t0)
        # set initial z slightly offset for stability
        start_pos[2] = max(0.2, start_pos[2])
        if options is None:
            options = {}
        return super().reset(seed=seed, options=options)

    ################################################################################

    def _clipAndNormalizeState(self, state):
        """Normalize state vector similarly to other aviaries to keep state size stable."""
        # Reuse conservative bounds used in FlyThruGateAvitary
        MAX_LIN_VEL_XY = 4.0
        MAX_LIN_VEL_Z = 2.0
        MAX_XY = 6.0
        MAX_Z = 4.0
        MAX_PITCH_ROLL = 1.2

        clipped_pos_xy = np.clip(state[0:2], -MAX_XY, MAX_XY)
        clipped_pos_z = np.clip(state[2], 0.05, MAX_Z)
        clipped_rp = np.clip(state[7:9], -MAX_PITCH_ROLL, MAX_PITCH_ROLL)
        clipped_vel_xy = np.clip(state[10:12], -MAX_LIN_VEL_XY, MAX_LIN_VEL_XY)
        clipped_vel_z = np.clip(state[12], -MAX_LIN_VEL_Z, MAX_LIN_VEL_Z)

        normalized_pos_xy = clipped_pos_xy / MAX_XY
        normalized_pos_z = clipped_pos_z / MAX_Z
        normalized_rp = clipped_rp / MAX_PITCH_ROLL
        normalized_y = np.clip(state[9], -np.pi, np.pi) / np.pi
        normalized_vel_xy = clipped_vel_xy / MAX_LIN_VEL_XY
        normalized_vel_z = clipped_vel_z / MAX_LIN_VEL_Z

        ang_vel = state[13:16]
        ang_vel_norm = np.linalg.norm(ang_vel)
        if ang_vel_norm > 1e-6:
            normalized_ang_vel = ang_vel / max(ang_vel_norm, 2.0)
        else:
            normalized_ang_vel = ang_vel

        # Add target info for the current time
        t = self.step_counter / self.PYB_FREQ
        target_pos, _ = self._figure8_target(t)
        rel_pos = target_pos - state[:3]
        rel_pos = np.clip(rel_pos, -MAX_XY, MAX_XY)
        target_info = np.zeros(4)
        target_info[:3] = rel_pos / MAX_XY
        target_info[3] = min(np.linalg.norm(rel_pos) / MAX_XY, 1.0)

        norm_and_clipped = np.hstack([
            normalized_pos_xy,
            normalized_pos_z,
            state[3:7],
            normalized_rp,
            normalized_y,
            normalized_vel_xy,
            normalized_vel_z,
            normalized_ang_vel,
            state[16:20],
            target_info
        ])

        norm_and_clipped = np.nan_to_num(norm_and_clipped, nan=0.0, posinf=1.0, neginf=-1.0)
        # v6 unification 2026-09-20: +-1, the box the space now advertises. The four channels
        # this binds (state[16:20], last action in RPM units) are CONSTANT in both classes --
        # +10 under this one, +1 under the retired TD3 one -- so no live channel moves.
        norm_and_clipped = np.clip(norm_and_clipped, -1.0, 1.0)
        return norm_and_clipped.reshape(-1)

    ################################################################################

    def _actionSpace(self):
        """Returns FLAT action space for VecEnv compatibility.

        This is crucial for SubprocVecEnv to work correctly!
        Original BaseRLAviary returns shape (NUM_DRONES, 4) = (1, 4)
        We return flat shape (4,) for single drone.

        v6 unification 2026-09-20: ported verbatim from the retired Figure8TD3AviaryV2, which
        carried it while this class inherited BaseRLAviary's (1, 4). PPO is the template for the
        unification, but where the TD3 file carried a deliberate FIX rather than drift, the fix
        survives -- and this one also makes S3 agree with S1, S2 and every other stack.
        """
        if self.ACT_TYPE in [ActionType.RPM, ActionType.VEL]:
            size = 4
        elif self.ACT_TYPE == ActionType.PID:
            size = 3
        elif self.ACT_TYPE in [ActionType.ONE_D_RPM, ActionType.ONE_D_PID]:
            size = 1
        else:
            raise ValueError(f"Unknown action type: {self.ACT_TYPE}")

        # FLAT action space for single drone (VecEnv compatible)
        act_lower_bound = -1.0 * np.ones(size, dtype=np.float32)
        act_upper_bound = +1.0 * np.ones(size, dtype=np.float32)

        # Initialize action buffer with correct shape
        for i in range(self.ACTION_BUFFER_SIZE):
            self.action_buffer.append(np.zeros((self.NUM_DRONES, size)))

        return spaces.Box(low=act_lower_bound, high=act_upper_bound, dtype=np.float32)

    ################################################################################

    def _observationSpace(self):
        """Returns the observation space of the environment.
        
        For Figure8Aviary with KIN observation:
        - 2 (pos_xy) + 1 (pos_z) + 4 (quat) + 2 (rp) + 1 (yaw) + 2 (vel_xy) + 1 (vel_z) 
        - + 3 (ang_vel) + 4 (last_action) + 4 (target_info) = 24
        
        Returns
        -------
        spaces.Box
            Observation space.
        """
        if self.OBS_TYPE == ObservationType.KIN:
            # Fixed observation size: 24 elements
            obs_size = 24
            # v6 unification 2026-09-20: the observation is clipped to +-1, so the space says so.
            lo = -1.0
            hi = 1.0
            obs_lower_bound = np.array([lo] * obs_size).reshape(1, -1)
            obs_upper_bound = np.array([hi] * obs_size).reshape(1, -1)
            return spaces.Box(low=obs_lower_bound, high=obs_upper_bound, dtype=np.float32)
        else:
            return super()._observationSpace()

    ################################################################################

    def _computeObs(self):
        """Returns the current observation of the environment.
        
        Returns
        -------
        ndarray
            A Box of shape (1, 24) for KIN observation type.
        """
        if self.OBS_TYPE == ObservationType.KIN:
            state = self._getDroneStateVector(0)
            obs = self._clipAndNormalizeState(state)
            return obs.reshape(1, -1).astype('float32')
        else:
            return super()._computeObs()
