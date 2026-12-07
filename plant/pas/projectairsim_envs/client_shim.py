"""client_shim.py -- the ONLY file that touches the ProjectAirSim client API (v1.0.1).

Surface consumed by base_env.py:
  connect()                         load the generated v6 scene (airframe.write_configs)
  set_signals(s)                    four rotor signals in [0, 1], actuator order airframe.ACTUATOR_IDS
  advance(n)                        n physics steps of airframe.STEP_NS on the steppable clock
  kinematics()                      dict(pos, vel, quat_xyzw, ang_vel) in the hub frame
  teleport(pos)                     pose to `pos` (hub frame), identity attitude, zero twist
  close()

Frames. ProjectAirSim is NED world / FRD body. The hub frame is z-up, right-handed: the NED world
rotated 180 deg about x (x, -y, -z), and the body likewise FRD -> FLU. Identity attitude stays
identity, so a reset faces yaw 0 as on CrazyFlow. Any right-handed z-up frame is equivalent for the
tasks: the scenario geometry is defined in it and nothing references a compass direction.

All `projectairsim` imports are lazy (inside connect()), so this module imports without the package.
"""
import asyncio
import os

import numpy as np

from . import airframe
from .rotations import matrix_to_quat_xyzw, quat_wxyz_to_matrix

_FLIP = np.diag([1.0, -1.0, -1.0])     # NED -> hub world, FRD -> FLU body (180 deg about x)


def ned_kinematics_to_hub(k):
    """ProjectAirSim ground-truth kinematics dict -> hub-frame arrays."""
    p, v, w = k["pose"]["position"], k["twist"]["linear"], k["twist"]["angular"]
    q = k["pose"]["orientation"]
    r_ned = quat_wxyz_to_matrix(q["w"], q["x"], q["y"], q["z"])
    r_hub = _FLIP @ r_ned @ _FLIP
    return dict(
        pos=_FLIP @ np.array([p["x"], p["y"], p["z"]], dtype=np.float64),
        vel=_FLIP @ np.array([v["x"], v["y"], v["z"]], dtype=np.float64),
        quat_xyzw=matrix_to_quat_xyzw(r_hub),
        # FastPhysics angular kinematics are in the BODY frame (fast_physics.cpp:134-136)
        ang_vel=_FLIP @ np.array([w["x"], w["y"], w["z"]], dtype=np.float64),
        time_stamp=int(k.get("time_stamp", -1)),
    )


def hub_pose_to_ned_kinematics(pos, vel=None):
    p = _FLIP @ np.asarray(pos, dtype=np.float64).reshape(3)
    v = _FLIP @ np.asarray(vel if vel is not None else np.zeros(3), dtype=np.float64).reshape(3)
    zero = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {
        "time_stamp": 0,
        "pose": {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
                 "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}},
        "twist": {"linear": {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])},
                  "angular": dict(zero)},
        "accels": {"linear": dict(zero), "angular": dict(zero)},
    }


class PasClient:
    def __init__(self, port_services, port_topics, sim_config_dir):
        self.port_services = int(port_services)
        self.port_topics = int(port_topics)
        self.sim_config_dir = sim_config_dir
        self._client = self._world = self._drone = self._loop = None

    def connect(self):
        from projectairsim import Drone, ProjectAirSimClient, World

        scene = airframe.write_configs(self.sim_config_dir)
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._client = ProjectAirSimClient(port_topics=self.port_topics,
                                           port_services=self.port_services)

        # Skip the pub-sub topic-info negotiation (July Phase 1): only request-response calls are
        # used, and the negotiation is what blocks when a second client connects concurrently.
        def _skip_topic_info(_c=self._client):
            _c.topics = {}
            _c.topic_info_updated = True
        self._client.get_topic_info = _skip_topic_info
        self._client.connect()
        self._world = World(self._client, scene, delay_after_load_sec=0,
                            sim_config_path=os.path.join(self.sim_config_dir, ""))
        self._drone = Drone(self._client, self._world, "Drone1")

    def set_signals(self, s):
        s = np.asarray(s, dtype=np.float64).reshape(4)
        self._drone.set_control_signals(
            {a: float(v) for a, v in zip(airframe.ACTUATOR_IDS, s)})

    def advance(self, n_steps):
        """Step n physics steps; return the sim time (ns) the server reports afterwards."""
        return int(self._world.continue_for_n_steps(int(n_steps), wait_until_complete=True))

    def kinematics(self):
        return ned_kinematics_to_hub(self._drone.get_ground_truth_kinematics())

    def teleport(self, pos, vel=None):
        """Pose at `pos` (hub frame), identity attitude, zero accels; zero twist unless `vel` (probes)."""
        self._drone.set_ground_truth_kinematics(hub_pose_to_ned_kinematics(pos, vel))

    def close(self):
        try:
            if self._client is not None:
                self._client.disconnect()
        finally:
            if self._loop is not None:
                self._loop.close()
            self._client = self._world = self._drone = self._loop = None
