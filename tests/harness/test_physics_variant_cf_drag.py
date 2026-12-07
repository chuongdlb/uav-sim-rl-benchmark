"""B2 (physics PREREG Amendment 2): --physics_variant cf_drag_off zeroes crazyflow's linear drag on the built env and
nothing else. Pure Python: a fake Sim with the attribute shape of crazyflow 0.3.2 (frozen dataclasses with .replace,
like flax.struct), no JAX, no simulator.

Each guard is fed the input it exists to catch and must refuse it (memory: verify-the-checker-looked)."""
import dataclasses
import math
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ablation_train as at  # noqa: E402
import plant_library as PL  # noqa: E402

SHIPPED = np.diag(np.array(at.CF_SHIPPED_DRAG_DIAG, np.float32))


@dataclasses.dataclass(frozen=True)
class _Params:
    mass: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.04338], np.float32))
    J: np.ndarray = dataclasses.field(default_factory=lambda: np.diag([2.5e-5, 2.8e-5, 4.9e-5]).astype(np.float32))
    L: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.035355], np.float32))
    gravity_vec: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, 0.0, -9.81], np.float32))
    rpm2thrust: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, -3.1e-7, 4.4e-10], np.float32))
    drag_matrix: np.ndarray = dataclasses.field(default_factory=lambda: SHIPPED.copy())

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


@dataclasses.dataclass(frozen=True)
class _Data:
    params: _Params
    states: object = None

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


class _Sim:
    def __init__(self, dynamics="first_principles", params=None, default_params=None):
        self.dynamics = dynamics
        self.data = _Data(params or _Params())
        self.default_data = _Data(default_params or self.data.params)

    def reset(self):                       # crazyflow: Sim.reset() restores default_data, params included
        self.data = self.default_data


class _CfEnv:
    """Stand-in for a crazyflow_envs scenario class: records its constructor kwargs, owns a fake Sim."""
    sim_kw = {}

    def __init__(self, **kw):
        self.kw = kw
        self._sim = _Sim(**type(self).sim_kw)
        self.unwrapped = self


def _install(monkeypatch, cls=_CfEnv):
    mod = types.ModuleType("fake_cf_mod")
    mod.E = cls
    monkeypatch.setattr(at, "importlib", types.SimpleNamespace(import_module=lambda n: mod))
    monkeypatch.setitem(at.CF_MODULES, "S1", "x")
    monkeypatch.setitem(at.CF_CLASSES, "S1", "E")


def _bits(a):
    return np.asarray(a).tobytes()


def test_mapping_and_stack_guard():
    assert at.physics_kwargs("cf", "cf_drag_off") == {"cf_drag": "off"}
    assert "cf_drag_off" in at.PHYSICS_VARIANTS
    for sim in ("gpb", "fm", "pas"):
        with pytest.raises(ValueError):
            at.physics_kwargs(sim, "cf_drag_off")


def test_cli_accepts_the_variant_and_cf_vec_refuses_it():
    a = at.parse_args(["--sim", "cf", "--scenario", "S1", "--algo", "ppo", "--out", "/tmp/x",
                       "--physics_variant", "cf_drag_off"])
    assert a.physics_variant == "cf_drag_off" and at.check_cf_vec_args(a) is None
    v = at.parse_args(["--sim", "cf", "--scenario", "S1", "--algo", "ppo", "--out", "/tmp/x", "--cf_vec",
                       "--n_envs", "8", "--physics_variant", "cf_drag_off"])
    assert "physics_variant" in at.check_cf_vec_args(v)


def test_variant_zeroes_drag_in_data_and_default_and_nothing_else(monkeypatch):
    _install(monkeypatch)
    ref = _CfEnv()._sim.data.params
    env = at.make_env("cf", "S1", "ppo", physics_variant="cf_drag_off")
    assert env.kw == {}                                      # never reaches the constructor
    for d in (env._sim.data, env._sim.default_data):
        dm = np.asarray(d.params.drag_matrix)
        assert dm.shape == (3, 3) and dm.dtype == np.float32
        assert np.all(dm == 0.0) and not np.any(np.signbit(dm))        # +0.0, no signed zeros
        for f in dataclasses.fields(_Params):
            if f.name != "drag_matrix":
                assert _bits(getattr(d.params, f.name)) == _bits(getattr(ref, f.name)), f.name
    assert env.physics_applied == {"cf_drag": "off"}
    before = env.physics_record["drag_before"]
    assert before["dynamics"] == "first_principles"
    assert before["data"] == before["default"] == [float(x) for x in SHIPPED.astype(np.float64).ravel()]
    assert env.physics_record["drag_after"]["data"] == [0.0] * 9


def test_drag_stays_off_across_reset_and_a_respawn_snapshot(monkeypatch):
    _install(monkeypatch)
    env = at.make_env("cf", "S1", "ppo", physics_variant="cf_drag_off")
    env._sim.reset()                                         # restores default_data
    env._sim.default_data = env._sim.data.replace()          # what build_default_data() does (spawn jitter re-stamp)
    env._sim.reset()
    assert np.all(np.asarray(env._sim.data.params.drag_matrix) == 0.0)


def test_base_leaves_the_shipped_drag_and_sets_nothing(monkeypatch):
    _install(monkeypatch)
    env = at.make_env("cf", "S1", "ppo")
    assert env.kw == {}
    assert _bits(env._sim.data.params.drag_matrix) == _bits(SHIPPED)
    assert not hasattr(env, "physics_applied") and not hasattr(env, "physics_record")


def test_refuses_a_dynamics_path_without_the_drag_term(monkeypatch):
    class SoRpy(_CfEnv):
        sim_kw = {"dynamics": "so_rpy"}
    _install(monkeypatch, SoRpy)
    with pytest.raises(RuntimeError, match="first_principles"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_drag_off")


def test_refuses_a_vacuous_switch_when_drag_is_already_zero(monkeypatch):
    class NoDrag(_CfEnv):
        sim_kw = {"params": _Params(drag_matrix=np.zeros((3, 3), np.float32))}
    _install(monkeypatch, NoDrag)
    with pytest.raises(RuntimeError, match="vacuous or partial"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_drag_off")


def test_refuses_when_data_and_default_disagree(monkeypatch):
    class Split(_CfEnv):
        sim_kw = {"default_params": _Params(drag_matrix=np.zeros((3, 3), np.float32))}
    _install(monkeypatch, Split)
    with pytest.raises(RuntimeError, match="vacuous or partial"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_drag_off")


def test_readback_refuses_a_switch_that_left_the_default_live(monkeypatch):
    """If the zeroing missed default_data, the next reset would restore drag: the read-back must catch it."""
    _install(monkeypatch)

    def half(env):                                           # zeroes data only, claims success
        d = env._sim.data
        env._sim.data = d.replace(params=d.params.replace(drag_matrix=d.params.drag_matrix * 0.0 + 0.0))
        env.physics_applied = {"cf_drag": "off"}
    monkeypatch.setattr(at, "cf_zero_drag", half)
    with pytest.raises(RuntimeError, match="does not report it"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_drag_off")


def test_readback_refuses_signed_zeros(monkeypatch):
    _install(monkeypatch)

    def negzero(env):                                        # -0.0215 * 0.0 = -0.0: equal to zero, wrong sign bit
        for attr in ("data", "default_data"):
            d = getattr(env._sim, attr)
            setattr(env._sim, attr, d.replace(params=d.params.replace(drag_matrix=d.params.drag_matrix * 0.0)))
        env.physics_applied = {"cf_drag": "off"}
    monkeypatch.setattr(at, "cf_zero_drag", negzero)
    with pytest.raises(RuntimeError, match="does not report it"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_drag_off")


def test_x_minus_x_is_positive_zero_for_the_shipped_values():
    z = SHIPPED - SHIPPED
    assert np.all(z == 0.0) and not np.any(np.signbit(z)) and z.dtype == SHIPPED.dtype
    assert math.copysign(1.0, float((SHIPPED * 0.0)[0, 0])) < 0      # the trap the switch avoids


def test_plant_library_records_the_drag_the_payload_flew(monkeypatch):
    _install(monkeypatch)
    base = at.make_env("cf", "S1", "ppo")
    off = at.make_env("cf", "S1", "ppo", physics_variant="cf_drag_off")
    rb, ro = PL.airframe_readback(base, "cf"), PL.airframe_readback(off, "cf")
    assert rb["drag_matrix"] == rb["drag_matrix_default"] == [float(x) for x in SHIPPED.astype(np.float64).ravel()]
    assert ro["drag_matrix"] == ro["drag_matrix_default"] == [0.0] * 9
    assert rb["dynamics"] == ro["dynamics"] == "first_principles"
    assert PL.airframe_mismatch(rb) == {} and PL.airframe_mismatch(ro) == {}   # not a contract field: no verdict moves


def test_plant_library_without_a_drag_field_adds_no_keys():
    p = types.SimpleNamespace(mass=[0.04338], J=[2.5e-5, 0, 0, 0, 2.8e-5, 0, 0, 0, 4.9e-5], L=[0.035355],
                              gravity_vec=[0.0, 0.0, -9.81])
    env = types.SimpleNamespace(unwrapped=types.SimpleNamespace(_sim=types.SimpleNamespace(
        data=types.SimpleNamespace(params=p))))
    rb = PL.airframe_readback(env, "cf")
    assert "drag_matrix" not in rb and "dynamics" not in rb


def test_evaluator_accepts_the_variant():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    e = open(os.path.join(here, "ablation_eval.py")).read()
    assert "choices=PHYSICS_VARIANTS" in e                    # the evaluator's flag reads the hub's tuple
