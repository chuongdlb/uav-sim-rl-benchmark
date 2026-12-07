"""The ProjectAirSim plant: the v6 reference airframe, rotors and clock, written as Python so the
contract stamp (which digests plant MODULES, not data files) covers every number.

Nothing here is read from a shipped ProjectAirSim config: `write_configs` generates the robot and
scene jsonc that the client loads, from the constants below. Source facts are from ProjectAirSim
v1.0.1:

- one root link `Frame` carries the whole airframe (mass, explicit inertia matrix); the four prop links
  are massless point masses, so FastPhysics's parallel-axis aggregation adds nothing
  (physics/src/fast_physics.cpp:155-190);
- drag coefficient 0 on every link (linear drag 0, as on Flightmare and IsaacLab);
- collision with the Unreal scene is DISABLED: every floor, obstacle and gate rule is client-side,
  as on CrazyFlow and Flightmare;
- rotors: max_thrust = W/2 with W = m * g_plant (g_plant = 9.80665, ProjectAirSim's compile-time
  constant, earth_utils.hpp:72), compensated for the ISA air density at the spawn height so hover
  is exact there; torque/thrust = KAPPA; first-order lag TAU_M at the physics step;
- clock: steppable, 240 Hz physics, 8 physics steps per 30 Hz control step.
"""
import json
import math
import os

# --- reference airframe (cf21B_500) ---------------
MASS = 0.04338                      # kg
INERTIA = (2.5e-5, 2.8e-5, 4.9e-5)  # kg m^2, body x, y, z
ARM = 0.05                          # m, physical, centre to rotor
KAPPA = 0.00593893                  # yaw torque / thrust
TAU_M = 0.0649                      # s, first-order motor lag

# --- plant constants that are ProjectAirSim's, not ours ---------------------------------------
G_PLANT = 9.80665                   # EarthUtils::kGravity, not configurable (A1 Q1)
RHO_BASE = 1.225                    # RotorSetting::CalcMaxThrustAndTorque kBaseAirDensity
RHO_SEA = 1.224999                  # EarthUtils::kSeaLevelAirDensity (the ratio's denominator)
HOME_ALTITUDE = 0.0                 # m; shipped scenes use 122 m, a 1.2% thrust deficit (A1 Q2)
SPAWN_Z = 0.5                       # m, the canonical spawn height the density is compensated at

# --- clock ------------------------------------------------------------------------------------
PHYS_HZ = 240
CTRL_HZ = 30
STEPS_PER_CTRL = PHYS_HZ // CTRL_HZ          # 8
STEP_NS = 4_166_667                          # 1e9/240 rounded; 8 steps = 33,333,336 ns, so the
                                             # control rate is 8e-8 LOWER than 30 Hz (A1)
assert PHYS_HZ % CTRL_HZ == 0

# --- rotor geometry (only the products CT*D^4 and CP*D^5 matter) ------------------------------
PROP_D = 0.046                      # m
MAX_RPM = 30000.0

# Rotor order = the manual controller's output order = the action index order.
# Body frame is FRD (ProjectAirSim's NED convention). Quad-X, PX4 order FR, RL, FL, RR.
_H = ARM / math.sqrt(2.0)
ROTORS = (
    ("Prop_FR", (+_H, +_H), "counter-clock-wise"),
    ("Prop_RL", (-_H, -_H), "counter-clock-wise"),
    ("Prop_FL", (+_H, -_H), "clock-wise"),
    ("Prop_RR", (-_H, +_H), "clock-wise"),
)
ACTUATOR_IDS = tuple(f"{name}_actuator" for name, _, _ in ROTORS)


def isa_density_ratio(height_m, home_altitude=HOME_ALTITUDE):
    """ProjectAirSim's rho / rho_sea at a height above the scene origin (troposphere ISA)."""
    h = home_altitude + height_m
    t = 288.15 - 0.0065 * h
    p = 101325.0 * (t / 288.15) ** 5.25588
    return (p / (287.053 * t)) / RHO_SEA


def weight():
    return MASS * G_PLANT


def max_thrust_per_rotor():
    """W/2, divided by the density ratio at the spawn so that s = 0.5 is exact hover there."""
    return weight() / 2.0 / isa_density_ratio(SPAWN_Z)


def rotor_coefficients():
    n = MAX_RPM / 60.0
    ct = max_thrust_per_rotor() / (RHO_BASE * n * n * PROP_D ** 4)
    cp = KAPPA * 2.0 * math.pi * ct / PROP_D
    return ct, cp


def robot_config():
    ct, cp = rotor_coefficients()
    zero_drag = {"drag-coefficient": 0.0, "type": "geometry",
                 "geometry": {"box": {"size": "0.092 0.092 0.029"}}}
    links = [{
        "name": "Frame",
        "inertial": {"mass": MASS,
                     "inertia": {"type": "matrix", "ixx": INERTIA[0], "iyy": INERTIA[1],
                                 "izz": INERTIA[2]},
                     "aerodynamics": zero_drag},
        "collision": {"enabled": False, "restitution": 0.1, "friction": 0.5},
        "visual": {"geometry": {"type": "unreal_mesh", "name": "/Drone/Quadrotor1"}},
    }]
    joints, actuators = [], []
    for name, (x, y), turning in ROTORS:
        xyz = f"{x:.6f} {y:.6f} 0.0"
        links.append({
            "name": name,
            "inertial": {"origin": {"xyz": xyz, "rpy-deg": "0 0 0"}, "mass": 0.0,
                         "inertia": {"type": "point-mass"},
                         "aerodynamics": {"drag-coefficient": 0.0, "type": "geometry",
                                          "geometry": {"cylinder": {"radius": PROP_D / 2,
                                                                    "length": 0.005}}}},
            "visual": {"origin": {"xyz": xyz, "rpy-deg": "0 0 0"},
                       "geometry": {"type": "unreal_mesh", "name": "/Drone/PropellerWhite"}},
        })
        joints.append({"id": f"Frame_{name}", "type": "fixed", "parent-link": "Frame",
                       "child-link": name, "axis": "0 0 1"})
        actuators.append({
            "name": f"{name}_actuator", "type": "rotor", "enabled": True,
            "parent-link": "Frame", "child-link": name,
            "origin": {"xyz": xyz, "rpy-deg": "0 0 0"},
            "rotor-settings": {"turning-direction": turning, "normal-vector": "0.0 0.0 -1.0",
                               "coeff-of-thrust": ct, "coeff-of-torque": cp,
                               "max-rpm": MAX_RPM, "propeller-diameter": PROP_D,
                               "smoothing-tc": TAU_M},
        })
    return {
        "physics-type": "fast-physics",
        "links": links,
        "joints": joints,
        "controller": {
            "id": "Manual_Controller", "airframe-setup": "quadrotor-x",
            "type": "manual-controller-api",
            "manual-controller-api-settings": {
                "actuator-order": [{"id": a, "initial-value": 0.5} for a in ACTUATOR_IDS]},
        },
        "actuators": actuators,
    }


ROBOT_FILE = "robot_pas_v6.jsonc"
SCENE_FILE = "scene_pas_v6.jsonc"


def scene_config():
    return {
        "id": "ScenePasV6",
        "actors": [{"type": "robot", "name": "Drone1",
                    "origin": {"xyz": f"0.0 0.0 {-SPAWN_Z}", "rpy-deg": "0 0 0"},
                    "robot-config": ROBOT_FILE,
                    # FastPhysics pins a "landed" body until thrust exceeds weight -- at exact hover
                    # too (fast_physics.cpp:81, 271-285). Explicitly off (the auditor A1 Q4).
                    "start-landed": False}],
        # real-time-update-rate is WALL-time pacing only: the steppable clock advances one step-ns of sim
        # time per real-time-update-rate ns of wall time, and continue_for_n_steps busy-waits for it.
        # 1,000 ns (2026-10-09, analysis/inputs/pas/probes/pas_pacing_probe.py, pre-registered): A3's
        # full replay is bit-identical to the 100,000 ns records in every phase (unloaded, fresh server,
        # 2-CPU contention with busy loops), the clock check holds, and a control step costs ~0.6 ms
        # instead of ~1.3 ms, a reset 8 ms instead of 86 ms, at unchanged idle server CPU.
        "clock": {"type": "steppable", "step-ns": STEP_NS, "real-time-update-rate": 1_000,
                  "pause-on-start": True},
        "home-geo-point": {"latitude": 47.641468, "longitude": -122.140165,
                           "altitude": HOME_ALTITUDE},
        "scene-type": "UnrealNative",
    }


def write_configs(directory):
    """Write the robot and scene configs into `directory`; return the scene file name."""
    os.makedirs(directory, exist_ok=True)
    for fname, cfg in ((ROBOT_FILE, robot_config()), (SCENE_FILE, scene_config())):
        path = os.path.join(directory, fname)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(cfg, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    return SCENE_FILE
