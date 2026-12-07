"""The cf_motor arm: --physics_variant cf_motor rebuilds a built CrazyFlow env's
Sim under rotor-speed control and maps the policy's four numbers to four rotor thrusts with the v6 mode-scaled band.

Pure Python: a fake Sim with the attribute shape of crazyflow 0.3.2 (frozen dataclasses with .replace, like flax.struct), no
JAX, no simulator. The thrust curve and airframe are crazyflow 0.3.2's cf21B_500 values. Each guard is fed the input it exists
to catch and must refuse it (memory: verify-the-checker-looked)."""
import dataclasses
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ablation_train as at  # noqa: E402
import cf_motor as M  # noqa: E402
import plant_library as PL  # noqa: E402

MASS, G = 0.04338, 9.81
W = MASS * G
C = (0.0, -3.133427287299859e-7, 4.407354891648379e-10)        # crazyflow 0.3.2 cf21B_500 rpm2thrust
THRUST_MIN, THRUST_MAX = 0.02136263065537499, 0.2               # crazyflow 0.3.2 Mellinger clip, per rotor


# ------------------------------------------------------------------------------------------------ fakes
@dataclasses.dataclass(frozen=True)
class _Params:
    mass: np.ndarray = dataclasses.field(default_factory=lambda: np.array([[[MASS]]], np.float32))
    J: np.ndarray = dataclasses.field(default_factory=lambda: np.diag([2.5e-5, 2.8e-5, 4.9e-5]).astype(np.float32))
    L: np.ndarray = dataclasses.field(default_factory=lambda: np.array(0.035355, np.float32))
    gravity_vec: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, 0.0, -G], np.float32))
    rpm2thrust: np.ndarray = dataclasses.field(default_factory=lambda: np.array(C, np.float32))
    drag_matrix: np.ndarray = dataclasses.field(default_factory=lambda: np.diag([-0.0215, -0.0215, -0.0236]).astype(np.float32))

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


@dataclasses.dataclass(frozen=True)
class _Controls:
    mode: str
    rotor_vel: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((1, 1, 4), np.float32))

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


@dataclasses.dataclass(frozen=True)
class _Data:
    states: object
    states_deriv: object
    params: _Params
    core: object
    controls: _Controls
    plugins: object = None

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


class _Sim:
    built = []

    def __init__(self, n_worlds=1, n_drones=1, drone="cf21B_500", dynamics="first_principles", control="attitude",
                 integrator="euler", freq=480, device="cpu", xml_path=None, fused_mjx_model=False, tag="fresh"):
        self.n_worlds, self.n_drones, self.drone, self.dynamics, self.control = n_worlds, n_drones, drone, dynamics, control
        self.integrator, self.freq, self._xml_path, self.fused_mjx_model = integrator, freq, xml_path, fused_mjx_model
        self.device = types.SimpleNamespace(platform=device)
        self.data = _Data(states=("states", tag), states_deriv=("deriv", tag), params=_Params(), core=("core", tag),
                          controls=_Controls(mode=control), plugins={"tag": tag})
        self.default_data = self.data
        self.cmds, self.steps, self.closed = [], [], False
        type(self).built.append(self)

    def rotor_vel_control(self, c):
        assert self.data.controls.mode == "rotor_vel", "control type not enabled"
        self.cmds.append(np.asarray(c))

    def attitude_control(self, c):
        assert self.data.controls.mode == "attitude", "control type not enabled"
        self.cmds.append(("att", np.asarray(c)))

    def step(self, n_steps=1):
        self.steps.append(n_steps)

    def close(self):
        self.closed = True


class _CfEnv:
    """Stand-in for a crazyflow_envs scenario class (CrazyFlowBaseEnv's attributes and step order)."""
    sim_kw = {}

    def __init__(self, **kw):
        self.kw = kw
        self._sim = _Sim(tag="built-by-env", **type(self).sim_kw)
        self._steps_per_ctrl = 16
        self.step_count = 0
        self.calls = []
        self.unwrapped = self

    def step(self, action):                       # the attitude path (base_env.step)
        self._sim.attitude_control(np.asarray(action))
        self._sim.step(n_steps=self._steps_per_ctrl)
        self.step_count += 1
        return self._compute_obs(), 0.0, False, False, {}

    def _compute_obs(self):
        self.calls.append("obs"); return np.zeros(3)

    def _compute_reward(self):
        self.calls.append("reward"); return 1.5

    def _compute_terminated(self):
        self.calls.append("term"); return False

    def _compute_truncated(self):
        self.calls.append("trunc"); return True

    def _compute_info(self):
        self.calls.append("info"); return {"i": 1}


@pytest.fixture
def cfm(monkeypatch):
    """The fake stack: the v6 band module 'loaded', the fake Sim as crazyflow.Sim, numpy as jax.numpy, the fake env class
    as every cf scenario."""
    band = types.ModuleType("crazyflow_envs.v6_actuation")
    band.DC, band.DD = 0.7992, 0.1004
    monkeypatch.setitem(sys.modules, "crazyflow_envs.v6_actuation", band)
    _Sim.built = []
    real = M.cf_motor_interface
    monkeypatch.setattr(M, "cf_motor_interface", lambda env, sim_factory=None: real(env, sim_factory=_Sim))
    monkeypatch.setattr(M, "_jnp", lambda: types.SimpleNamespace(asarray=lambda x, dtype=None: np.asarray(x, dtype), float32=np.float32))
    mod = types.ModuleType("fake_cf_mod")
    mod.E = _CfEnv
    monkeypatch.setattr(at, "importlib", types.SimpleNamespace(import_module=lambda n: mod))
    for sc in ("S1", "S3", "S4", "S8"):
        monkeypatch.setitem(at.CF_MODULES, sc, "x")
        monkeypatch.setitem(at.CF_CLASSES, sc, "E")
    return band


# ------------------------------------------------------------------------------------------------ the map
def test_uniform_action_is_the_attitude_paths_collective():
    """a_i = c on every rotor gives (1 + DC c) W / 4 per rotor: what base_env's channel 0 commands at a level setpoint."""
    for c in (-1.0, -0.5, 0.0, 0.3, 1.0):
        f = M.rotor_thrusts([c] * 4, W)
        lo, hi = (1 - M.DC) * W, (1 + M.DC) * W                     # crazyflow_envs.v6_actuation.v6_thrust_band
        assert np.allclose(f, (lo + (c + 1) * 0.5 * (hi - lo)) / 4.0, rtol=1e-12, atol=0)
    assert np.allclose(M.rotor_thrusts(np.zeros(4), W), W / 4, rtol=1e-15)


def test_band_floor_and_ceiling_are_the_contract_and_inside_the_mellinger_clip():
    assert np.isclose(M.rotor_thrusts(-np.ones(4), W).sum() / W, 1 - 0.7992, rtol=1e-12)
    assert np.isclose(M.rotor_thrusts(np.ones(4), W).sum() / W, 1 + 0.7992, rtol=1e-12)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        f = M.rotor_thrusts(rng.uniform(-3, 3, 4), W)                # clipped first
        assert np.all(f >= THRUST_MIN - 1e-9) and np.all(f <= THRUST_MAX)
        assert np.all(np.abs(4 * f / W - 1) <= M.DC + 1e-12)


def test_differential_is_dd_times_the_mean_free_part():
    a = np.array([0.4, -0.2, 0.9, -1.0])
    u = M.mode_scale(a)
    assert np.isclose(u.mean(), M.DC * a.mean()) and np.allclose(u - u.mean(), M.DD * (a - a.mean()))
    # the roll pattern of crazyflow's mixer row [-1,-1,1,1] at full amplitude: torque L*sum(row*f) = L*DD*W
    f = M.rotor_thrusts([-1, -1, 1, 1], W)
    assert np.isclose(np.dot([-1, -1, 1, 1], f), M.DD * W, rtol=1e-12)


def test_thrust_curve_inverse_round_trips_and_matches_the_library_formula():
    for f in np.linspace(THRUST_MIN, 0.1914, 7):
        r = M.thrust_to_rpm(f, C)
        assert np.isclose(M.rpm_to_thrust(r, C), f, rtol=1e-12)
        lib = (-C[1] + np.sqrt(C[1] ** 2 - 4 * C[2] * (C[0] - f))) / (2 * C[2])   # motor_force2rotor_vel, 0.3.2
        assert r == lib
    assert 15890 < M.thrust_to_rpm(W / 4, C) < 15900                   # hover, cf21B_500


def test_thrust_curve_refuses_a_non_real_or_negative_root():
    with pytest.raises(ValueError, match="no real rotor speed"):
        M.thrust_to_rpm(-1.0, C)
    with pytest.raises(ValueError, match="no real rotor speed"):
        M.thrust_to_rpm(0.1, (0.0, 1.0, -1.0))
    with pytest.raises(ValueError, match="negative rotor speed"):
        M.thrust_to_rpm(0.0, (0.5, 3.0, 1.0))


def test_mode_scale_refuses_a_wrong_action_size():
    with pytest.raises(ValueError, match="4 action numbers"):
        M.mode_scale([0.0, 0.0, 0.0])


def test_action_to_rpm_is_float32():
    r = M.action_to_rpm(np.zeros(4, np.float32), W, C)
    assert r.dtype == np.float32 and r.shape == (4,)


# ------------------------------------------------------------------------------------------------ the hub switch
def test_mapping_and_stack_guard():
    assert at.physics_kwargs("cf", "cf_motor") == {"cf_action": "motor"}
    assert "cf_motor" in at.PHYSICS_VARIANTS and "cf_action" in at._HUB_APPLIED_KW
    for sim in ("gpb", "fm", "pas"):
        with pytest.raises(ValueError):
            at.physics_kwargs(sim, "cf_motor")


def test_cli_accepts_it_and_cf_vec_refuses_it():
    a = at.parse_args(["--sim", "cf", "--scenario", "S3", "--algo", "ppo", "--out", "/tmp/x", "--physics_variant", "cf_motor"])
    assert a.physics_variant == "cf_motor" and at.check_cf_vec_args(a) is None
    v = at.parse_args(["--sim", "cf", "--scenario", "S3", "--algo", "ppo", "--out", "/tmp/x", "--cf_vec", "--n_envs", "8",
                       "--physics_variant", "cf_motor"])
    assert "physics_variant" in at.check_cf_vec_args(v)


def test_switch_rebuilds_the_sim_under_rotor_control_and_carries_every_other_block(cfm):
    env = at.make_env("cf", "S3", "ppo", physics_variant="cf_motor")
    assert env.kw == {}                                              # never reaches the constructor
    old, new = _Sim.built[0], env._sim
    assert new is not old and old.closed and new.control == "rotor_vel" and new.data.controls.mode == "rotor_vel"
    for attr in ("data", "default_data"):
        for blk in ("states", "states_deriv", "params", "core", "plugins"):        # every block but controls, not M._CARRY
            assert getattr(getattr(new, attr), blk) is getattr(getattr(old, attr), blk), (attr, blk)
    for k in ("n_worlds", "n_drones", "drone", "dynamics", "integrator", "freq", "_xml_path", "fused_mjx_model"):
        assert getattr(new, k) == getattr(old, k), k
    assert new.device.platform == "cpu"
    assert env.physics_applied == {"cf_action": "motor"} and M.motor_applied(env)
    assert set(M._CARRY) == {"states", "states_deriv", "params", "core", "plugins"}


def test_motor_step_commands_rotor_speeds_and_keeps_the_step_order(cfm):
    env = at.make_env("cf", "S8", "ppo", physics_variant="cf_motor")
    out = env.step(np.array([0.0, 0.0, 0.0, 0.0], np.float32))
    assert env.calls == ["obs", "reward", "term", "trunc", "info"]   # base_env.step's order after the actuation
    assert out[1:] == (1.5, False, True, {"i": 1}) and isinstance(out[1], float) and env.step_count == 1
    cmd = env._sim.cmds[-1]
    assert cmd.shape == (1, 1, 4) and cmd.dtype == np.float32 and env._sim.steps == [16]
    assert np.allclose(M.rpm_to_thrust(cmd.astype(np.float64), C), np.float32(MASS) * np.float32(G) / 4, rtol=1e-6)
    env.step(np.array([5.0, -5.0, 0.0, 0.0], np.float32))            # clipped to [-1, 1]
    f = M.rpm_to_thrust(env._sim.cmds[-1].astype(np.float64).ravel(), C)
    assert np.allclose(f, M.rotor_thrusts([1, -1, 0, 0], env._cfm_weight), rtol=1e-6)


def test_the_attitude_path_is_gone(cfm):
    env = at.make_env("cf", "S1", "ppo", physics_variant="cf_motor")
    with pytest.raises(AssertionError, match="not enabled"):
        env._sim.attitude_control(np.zeros((1, 1, 4)))


def test_base_is_untouched(cfm):
    env = at.make_env("cf", "S1", "ppo")
    assert env._sim.control == "attitude" and len(_Sim.built) == 1 and not env._sim.closed
    assert not hasattr(env, "physics_applied") and not hasattr(env, "cfm_record")
    assert "step" not in vars(env)                                    # the class's own step
    assert "action_interface" not in PL.airframe_readback(env, "cf")  # a base record keeps its key set


def test_record_reads_the_live_env(cfm):
    env = at.make_env("cf", "S4", "ppo", physics_variant="cf_motor")
    rec = PL.airframe_readback(env, "cf")["action_interface"]
    assert rec["control"] == rec["controls_mode"] == "rotor_vel" and rec["motor_step"] is True
    assert rec["DC"] == 0.7992 and rec["DD"] == 0.1004 and rec["band_loaded"] == [0.7992, 0.1004]
    assert rec["steps_per_ctrl"] == 16 and rec["sim_freq"] == 480 and rec["dynamics"] == "first_principles"
    assert np.isclose(rec["weight_N"], W, rtol=1e-6)
    assert rec["rpm_floor"] < rec["rpm_hover"] < rec["rpm_ceiling"]
    assert PL.airframe_mismatch(PL.airframe_readback(env, "cf")) == {}


@pytest.mark.parametrize("kw,match", [({"dynamics": "so_rpy"}, "first_principles"), ({"control": "state"}, "attitude"),
                                      ({"n_worlds": 2}, "one world")])
def test_refuses_anything_but_the_matrix_path(cfm, monkeypatch, kw, match):
    monkeypatch.setattr(_CfEnv, "sim_kw", kw)
    with pytest.raises(RuntimeError, match=match):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_motor")


def test_refuses_a_band_the_map_does_not_restate(cfm):
    cfm.DD = 0.2008                                                   # the pre-2026-09-13 differential band
    with pytest.raises(RuntimeError, match="band"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_motor")


def test_readback_refuses_a_band_changed_after_the_switch(cfm, monkeypatch):
    real = M.cf_motor_interface

    def drift(env, sim_factory=None):
        real(env)
        cfm.DD = 0.2008                                               # the loaded band moves after the map was bound
    monkeypatch.setattr(M, "cf_motor_interface", drift)
    with pytest.raises(RuntimeError, match="does not report it"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_motor")


def test_refuses_when_no_band_module_is_loaded(cfm, monkeypatch):
    monkeypatch.delitem(sys.modules, "crazyflow_envs.v6_actuation")
    with pytest.raises(RuntimeError, match="band"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_motor")


def test_readback_refuses_a_switch_that_kept_the_attitude_step(cfm, monkeypatch):
    def half(env, sim_factory=None):                                 # rebuilds the sim, forgets to bind the motor step
        base = env.unwrapped
        base._sim = _Sim(control="rotor_vel")
        base._cfm_weight, base._cfm_rpm2thrust = M.live_weight(base._sim), np.array(C)   # everything right but the step
        base.physics_applied = {"cf_action": "motor"}
    monkeypatch.setattr(M, "cf_motor_interface", half)
    with pytest.raises(RuntimeError, match="does not report it"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_motor")


def test_readback_refuses_a_switch_that_kept_attitude_control(cfm, monkeypatch):
    real = M.cf_motor_interface

    def wrong(env, sim_factory=None):
        real(env)
        env.unwrapped._sim.control = "attitude"                       # claims rotor commands, sim still attitude
    monkeypatch.setattr(M, "cf_motor_interface", wrong)
    with pytest.raises(RuntimeError, match="does not report it"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_motor")


def test_readback_refuses_a_stale_weight(cfm, monkeypatch):
    real = M.cf_motor_interface

    def stale(env, sim_factory=None):
        real(env)
        env.unwrapped._cfm_weight = 0.033 * G                         # crazyflow 0.0.2's drone
    monkeypatch.setattr(M, "cf_motor_interface", stale)
    with pytest.raises(RuntimeError, match="does not report it"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_motor")


def test_hub_refuses_a_cf_motor_module_from_another_tree(monkeypatch, tmp_path):
    fake = tmp_path / "cf_motor.py"
    fake.write_text("X = 1\n")
    monkeypatch.setitem(sys.modules, "cf_motor", types.SimpleNamespace(__file__=str(fake)))
    with pytest.raises(RuntimeError, match="not the hub's own"):
        at._cf_motor()
