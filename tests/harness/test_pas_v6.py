"""ProjectAirSim (pas) on the v6 contract: actuation, airframe, frames, reset sequence, S1-S3 surface,
server pool and stamp invariance. No ProjectAirSim install needed: a scripted FakeClient stands in
for client_shim.PasClient (same five-method surface)."""
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest


def _repo_root():
    p = Path(__file__).resolve()
    # Marker-based, never a parent count (the project notes invariant). A deployed UAV_ROOT has no .git, so
    # the tree's own layout (training/common next to projectairsim_envs) is the second marker.
    for d in p.parents:
        if (d / ".git").exists() or ((d / "projectairsim_envs").is_dir()
                                     and (d / "training" / "common").is_dir()):
            return d
    raise RuntimeError("repo root not found above " + str(p))


ROOT = _repo_root()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "common"))

import importlib  # noqa: E402

_PAS = ("airframe", "client_shim", "v6_actuation", "rotations", "static_waypoint", "random_waypoint",
        "figure8", "server_pool")


def _purge_pas():
    for k in [k for k in sys.modules if k == "projectairsim_envs" or k.startswith("projectairsim_envs.")]:
        del sys.modules[k]


@pytest.fixture(autouse=True)
def _pas_modules():
    """Import the pas plant per test and purge it afterwards. contract_stamp reads the band from the
    first loaded module named *v6_actuation, so a pas module left in sys.modules would leak into
    other stacks' stamp tests."""
    g = globals()
    for name in _PAS:
        g[name] = importlib.import_module(f"projectairsim_envs.{name}")
    g.update(DC=v6_actuation.DC, DD=v6_actuation.DD, v6_mode_scale=v6_actuation.v6_mode_scale,
             v6_pas_signal=v6_actuation.v6_pas_signal,
             ned_kinematics_to_hub=client_shim.ned_kinematics_to_hub,
             hub_pose_to_ned_kinematics=client_shim.hub_pose_to_ned_kinematics,
             StaticWaypointEnv=static_waypoint.StaticWaypointEnv,
             RandomWaypointEnv=random_waypoint.RandomWaypointEnv, Figure8Env=figure8.Figure8Env)
    yield
    _purge_pas()


class FakeClient:
    """Records calls; kinematics are whatever the test sets (hub frame)."""

    def __init__(self, pos=(0.0, 0.0, 0.5)):
        self.calls = []
        self.kin = dict(pos=np.array(pos, float), vel=np.zeros(3),
                        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]), ang_vel=np.zeros(3))

    def set_signals(self, s):
        self.calls.append(("signals", tuple(np.round(np.asarray(s, float), 12))))

    def advance(self, n):
        self.calls.append(("advance", int(n)))
        return 0

    def kinematics(self):
        return {k: np.array(v, float) for k, v in self.kin.items()}

    def teleport(self, pos):
        self.calls.append(("teleport", tuple(float(v) for v in pos)))
        self.kin["pos"] = np.array(pos, float)
        self.kin["vel"] = np.zeros(3)

    def close(self):
        self.calls.append(("close",))


# ---------------------------------------------------------------- actuation
def test_band_constants_match_contract():
    assert (DC, DD) == (0.7992, 0.1004)


def test_neutral_action_is_hover_signal():
    assert np.allclose(v6_pas_signal(np.zeros(4)), 0.5)


def test_signal_range_never_clamps():
    rng = np.random.default_rng(0)
    for a in [np.ones(4), -np.ones(4), *rng.uniform(-3, 3, (200, 4))]:
        s = v6_pas_signal(a)
        assert s.min() >= 0.1004 - 1e-12 and s.max() <= 0.8996 + 1e-12
    assert np.allclose(v6_pas_signal(np.ones(4)), (1 + DC) / 2)
    assert np.allclose(v6_pas_signal(-np.ones(4)), (1 - DC) / 2)


def test_mode_scaling_differential():
    a = np.array([1.0, -1.0, 0.0, 0.0])
    u = v6_mode_scale(a)
    assert np.allclose(u, DD * a)          # c = 0 -> pure differential


# ---------------------------------------------------------------- airframe
def test_rotor_thrust_sized_to_half_weight_at_spawn():
    ct, cp = airframe.rotor_coefficients()
    n = airframe.MAX_RPM / 60.0
    tmax = ct * airframe.RHO_BASE * n * n * airframe.PROP_D ** 4
    ratio = airframe.isa_density_ratio(airframe.SPAWN_Z)
    # hover: four rotors at s = 0.5 lift exactly the plant weight at the spawn height
    assert math.isclose(4 * 0.5 * tmax * ratio, airframe.MASS * airframe.G_PLANT, rel_tol=1e-12)
    torque_max = cp * airframe.RHO_BASE * n * n * airframe.PROP_D ** 5 / (2 * math.pi)
    assert math.isclose(torque_max / tmax, airframe.KAPPA, rel_tol=1e-12)


def test_density_ratio_small_in_envelope():
    for h in (0.0, 0.5, 3.5, 5.0):
        assert abs(airframe.isa_density_ratio(h) - 1.0) < 6e-4


def test_robot_config_is_the_contract_airframe():
    cfg = airframe.robot_config()
    frame = cfg["links"][0]
    assert frame["name"] == "Frame" and frame["inertial"]["mass"] == airframe.MASS
    inertia = frame["inertial"]["inertia"]
    assert (inertia["type"], inertia["ixx"], inertia["iyy"], inertia["izz"]) == (
        "matrix", 2.5e-5, 2.8e-5, 4.9e-5)
    assert frame["collision"]["enabled"] is False
    assert sum(l["inertial"]["mass"] for l in cfg["links"]) == airframe.MASS
    assert all(l["inertial"]["aerodynamics"]["drag-coefficient"] == 0.0 for l in cfg["links"])
    assert cfg["controller"]["type"] == "manual-controller-api"
    order = [a["id"] for a in cfg["controller"]["manual-controller-api-settings"]["actuator-order"]]
    assert tuple(order) == airframe.ACTUATOR_IDS
    for act in cfg["actuators"]:
        x, y, z = (float(v) for v in act["origin"]["xyz"].split())
        assert math.isclose(math.hypot(x, y), airframe.ARM, rel_tol=1e-5) and z == 0.0
        assert act["rotor-settings"]["smoothing-tc"] == 0.0649
    dirs = [a["rotor-settings"]["turning-direction"] for a in cfg["actuators"]]
    assert dirs.count("clock-wise") == 2 and dirs.count("counter-clock-wise") == 2


def test_clock_is_integer_decimation_of_30hz():
    assert airframe.STEPS_PER_CTRL == 8
    period = airframe.STEP_NS * airframe.STEPS_PER_CTRL
    assert abs(period - 1e9 / 30) / (1e9 / 30) < 1e-7
    sc = airframe.scene_config()
    assert sc["clock"]["type"] == "steppable" and sc["clock"]["step-ns"] == airframe.STEP_NS
    assert sc["home-geo-point"]["altitude"] == 0.0
    assert sc["actors"][0]["start-landed"] is False
    assert sc["clock"]["real-time-update-rate"] == 1000      # wall pacing only; pacing probe 2026-10-09


def test_write_configs(tmp_path):
    scene = airframe.write_configs(str(tmp_path))
    assert (tmp_path / scene).exists() and (tmp_path / airframe.ROBOT_FILE).exists()


# ---------------------------------------------------------------- frames
def _ned_kin(pos=(0, 0, 0), vel=(0, 0, 0), q=(1, 0, 0, 0), w=(0, 0, 0)):
    return {"pose": {"position": dict(zip("xyz", pos)),
                     "orientation": dict(zip("wxyz", q))},
            "twist": {"linear": dict(zip("xyz", vel)), "angular": dict(zip("xyz", w))}}


def test_identity_attitude_stays_identity():
    k = ned_kinematics_to_hub(_ned_kin())
    assert np.allclose(np.abs(k["quat_xyzw"]), [0, 0, 0, 1])


def test_position_velocity_up_is_positive_z():
    k = ned_kinematics_to_hub(_ned_kin(pos=(1.0, 2.0, -0.5), vel=(0.1, 0.2, -0.3)))
    assert np.allclose(k["pos"], [1.0, -2.0, 0.5]) and np.allclose(k["vel"], [0.1, -0.2, 0.3])


def test_teleport_roundtrip():
    ned = hub_pose_to_ned_kinematics([1.0, -2.0, 0.5])
    k = ned_kinematics_to_hub({**ned, "twist": ned["twist"]})
    assert np.allclose(k["pos"], [1.0, -2.0, 0.5])


def test_tilt_magnitude_preserved():
    euler_xyz = rotations.euler_xyz
    th = 0.4
    q = (math.cos(th / 2), math.sin(th / 2), 0.0, 0.0)          # roll 0.4 rad about NED x
    k = ned_kinematics_to_hub(_ned_kin(q=q))
    rpy = euler_xyz(k["quat_xyzw"])
    assert math.isclose(math.hypot(rpy[0], rpy[1]), th, rel_tol=1e-9)


def test_body_rates_flu():
    k = ned_kinematics_to_hub(_ned_kin(w=(0.1, 0.2, 0.3)))
    assert np.allclose(k["ang_vel"], [0.1, -0.2, -0.3])


# ---------------------------------------------------------------- base env / scenarios


def test_reset_zero_phase_then_hover_then_teleport():
    c = FakeClient()
    e = StaticWaypointEnv(client=c)
    e._initial_pos = np.array([0.05, -0.02, 0.55])
    e.reset(seed=0)
    zero, hover = ("signals", (0.0,) * 4), ("signals", (0.5,) * 4)
    spawn = ("teleport", (0.05, -0.02, 0.55))
    assert c.calls[-9:] == [zero, spawn, ("advance", 270), spawn, ("advance", 270),
                            hover, spawn, ("advance", 300), spawn]


def test_step_sends_mode_scaled_signals_and_8_physics_steps():
    c = FakeClient()
    e = StaticWaypointEnv(client=c)
    e.reset(seed=0)
    a = np.array([0.3, -0.2, 0.1, 0.0], dtype=np.float32)
    e.step(a)
    assert c.calls[-2] == ("signals", tuple(np.round(v6_pas_signal(a), 12)))
    assert c.calls[-1] == ("advance", 8)


def test_scenario_obs_widths_match_crazyflow():
    for cls, width in ((StaticWaypointEnv, 16), (RandomWaypointEnv, 16), (Figure8Env, 19)):
        e = cls(client=FakeClient())
        obs, _ = e.reset(seed=0)
        assert obs.shape == (width,) and obs.dtype == np.float32
        assert e.action_space.shape == (4,)


def test_s1_terminates_on_sustained_hover():
    c = FakeClient()
    e = StaticWaypointEnv(client=c)
    e.reset(seed=0)
    c.kin["pos"] = np.array([4.0, 4.5, 3.0])
    term = False
    for _ in range(40):
        _, _, term, trunc, _ = e.step(np.zeros(4))
        if term:
            break
    assert term and 29 <= e.step_count <= 31


def test_out_of_bounds_and_tilt_truncate():
    c = FakeClient()
    e = StaticWaypointEnv(client=c)
    e.reset(seed=0)
    c.kin["pos"] = np.array([50.0, 0.0, 0.5])
    assert e.step(np.zeros(4))[3]
    e.reset(seed=0)
    s = math.sin(0.65)
    c.kin["quat_xyzw"] = np.array([s, 0.0, 0.0, math.cos(0.65)])   # roll 1.3 rad > 1.2
    assert e.step(np.zeros(4))[3]


def _quat_rp(roll, pitch):
    """(x, y, z, w) for R = Ry(pitch) Rx(roll), i.e. euler_xyz = (roll, pitch, 0)."""
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([sr * cp, cr * sp, -sr * sp, cr * cp])


def test_tilt_rule_is_combined_at_1_2():
    """Distinguishes the combined rule from a per-axis rule and from a wrong limit (the auditor S4)."""
    c = FakeClient()
    e = StaticWaypointEnv(client=c)
    for (roll, pitch), want in (((0.9, 0.9), True), ((1.1, 0.0), False), ((0.0, 1.1), False)):
        e.reset(seed=0)
        c.kin["pos"] = np.array([0.0, 0.0, 1.0])
        c.kin["quat_xyzw"] = _quat_rp(roll, pitch)
        rpy = rotations.euler_xyz(c.kin["quat_xyzw"])
        assert np.allclose(rpy[:2], [roll, pitch], atol=1e-12)
        assert e.step(np.zeros(4))[3] is want, (roll, pitch)


def test_time_limit_is_20s_at_30hz():
    c = FakeClient()
    e = Figure8Env(client=c)
    e.reset(seed=0)
    trunc = False
    for _ in range(600):
        _, _, term, trunc, _ = e.step(np.zeros(4))
    assert trunc and e.step_count == 600


def test_random_waypoint_draw_is_seeded():
    g = []
    for _ in range(2):
        e = RandomWaypointEnv(client=FakeClient())
        e.reset(seed=123)
        g.append(np.array(e._target_waypoint))
    assert np.allclose(g[0], g[1])


# ---------------------------------------------------------------- server pool
def test_server_pool_claims_distinct_ports(tmp_path, monkeypatch):
    monkeypatch.setenv("PAS_PORTS", "9000,9002")
    monkeypatch.setenv("PAS_LOCK_DIR", str(tmp_path))
    p1, t1, fd1 = server_pool.claim_port()
    p2, t2, fd2 = server_pool.claim_port()
    assert {p1, p2} == {9000, 9002} and (t1, t2) == (p1 - 1, p2 - 1)
    with pytest.raises(server_pool.NoFreeServer):
        server_pool.claim_port()
    os.close(fd1)
    p3, _, fd3 = server_pool.claim_port()
    assert p3 == p1
    os.close(fd2), os.close(fd3)


# ---------------------------------------------------------------- stamp
def test_stamp_prefix_includes_pas_and_leaves_other_stacks_unchanged(tmp_path, monkeypatch):
    """Adding 'projectairsim_envs' to the plant prefixes must not change a stamp taken in a process
    that never loads a pas module (every cf/fm/gpb/il process): the digest set is identical."""
    import contract_stamp as cs
    assert "projectairsim_envs" in cs._PLANT_PREFIXES
    plant = tmp_path / "crazyflow_envs"
    plant.mkdir()
    f = plant / "base_env.py"
    f.write_text("X = 1\n")
    mod = types.ModuleType("crazyflow_envs.base_env")
    mod.__file__ = str(f)
    monkeypatch.setitem(sys.modules, "crazyflow_envs.base_env", mod)
    _purge_pas()
    with_pas = cs.contract_stamp(str(tmp_path))
    monkeypatch.setattr(cs, "_PLANT_PREFIXES",
                        tuple(p for p in cs._PLANT_PREFIXES if p != "projectairsim_envs"))
    without = cs.contract_stamp(str(tmp_path))
    assert "projectairsim_envs" not in cs._PLANT_PREFIXES
    assert with_pas["contract_hash"] == without["contract_hash"]
    assert with_pas["modules"] == without["modules"]


def test_euler_matches_scipy_when_available():
    sp = pytest.importorskip("scipy.spatial.transform")
    euler_xyz, matrix_to_quat_xyzw = rotations.euler_xyz, rotations.matrix_to_quat_xyzw
    rng = np.random.default_rng(7)
    for _ in range(500):
        q = sp.Rotation.random(random_state=int(rng.integers(1 << 30))).as_quat()
        e = sp.Rotation.from_quat(q).as_euler("xyz")
        if abs(abs(e[1]) - np.pi / 2) < 1e-3:
            continue
        assert np.allclose(euler_xyz(q), e, atol=1e-9)
        m = sp.Rotation.from_quat(q).as_matrix()
        q2 = matrix_to_quat_xyzw(m)
        assert np.allclose(sp.Rotation.from_quat(q2).as_matrix(), m, atol=1e-9)


def test_literal_pins():
    """Every contract number pinned by a literal, never recomputed from the module under test (S5)."""
    assert airframe.MASS == 0.04338 and airframe.ARM == 0.05 and airframe.KAPPA == 0.00593893
    assert airframe.INERTIA == (2.5e-5, 2.8e-5, 4.9e-5) and airframe.TAU_M == 0.0649
    assert airframe.G_PLANT == 9.80665 and airframe.SPAWN_Z == 0.5 and airframe.HOME_ALTITUDE == 0.0
    assert airframe.PHYS_HZ == 240 and airframe.STEP_NS == 4166667
    ct, cp = airframe.rotor_coefficients()
    # 0.155122 / 0.125835 at sea-level density, divided by the ISA ratio at the 0.5 m spawn (0.999952)
    assert abs(ct - 0.155129) < 5e-7 and abs(cp - 0.125841) < 5e-7
    assert StaticWaypointEnv.MAX_TILT == 1.2 and Figure8Env.MAX_TILT == 1.2
    assert np.allclose(v6_pas_signal(np.array([0.5, -0.5, 0.0, 0.0])), [0.5251, 0.4749, 0.5, 0.5])
    assert np.allclose(v6_pas_signal(np.full(4, 0.5)), 0.6998)
