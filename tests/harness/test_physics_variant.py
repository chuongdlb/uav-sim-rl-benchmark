"""--physics_variant: the single mapping function, the CLI default, and that the hub hands the result to the
env constructor (and refuses an env that ignores it).  Pure Python: no simulator, no SB3."""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ablation_train import parse_args, physics_kwargs  # noqa: E402
import ablation_train as at  # noqa: E402

BASE = ["--sim", "gpb", "--scenario", "S1", "--algo", "ppo", "--out", "/tmp/x"]


def test_default_is_base_and_changes_nothing():
    a = parse_args(BASE)
    assert a.physics_variant == "base" and physics_kwargs("gpb", "base") == {}


def test_variant_flag_reaches_the_env():
    assert physics_kwargs("gpb", "gpb_drag") == {"physics": "pyb_drag"}
    assert physics_kwargs("cf", "cf_so_rpy_rotor_drag") == {"cf_physics": "so_rpy_rotor_drag"}
    assert physics_kwargs("pas", "pas_drag") == {"pas_drag": True}


def test_variant_for_the_wrong_stack_is_refused():
    with pytest.raises(ValueError):
        physics_kwargs("fm", "gpb_drag")
    with pytest.raises(ValueError):
        physics_kwargs("gpb", "cf_so_rpy_rotor_drag")
    with pytest.raises(ValueError):
        physics_kwargs("cf", "no_such_variant")


def test_base_is_valid_on_every_stack():
    for sim in ("gpb", "fm", "cf", "pas"):
        assert physics_kwargs(sim, "base") == {}


def test_flag_choices_and_parse():
    a = parse_args(BASE + ["--physics_variant", "gpb_drag"])
    assert a.physics_variant == "gpb_drag"
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--physics_variant", "bogus"])


class _Env:
    """Stand-in env class: records its constructor kwargs."""
    def __init__(self, **kw):
        self.kw = kw
        self.PHYSICS = kw.get("physics")           # what a real gpb Aviary exposes
        self.physics_applied = dict(kw)            # what a cf / pas env must expose


def _install(monkeypatch, sim):
    mod = types.ModuleType("fake_envs_mod")
    mod.E = _Env
    monkeypatch.setitem(sys.modules, "fake_envs_mod", mod)
    if sim == "gpb":
        monkeypatch.setitem(at.GPB_CLASSES["S1"], "ppo", ("fake_envs_mod", "E"))
        monkeypatch.setattr(at, "_gpb_root", lambda: os.path.dirname(__file__))
        monkeypatch.setattr(at, "importlib", types.SimpleNamespace(import_module=lambda n: mod))
    else:
        monkeypatch.setattr(at, "importlib", types.SimpleNamespace(import_module=lambda n: mod))
        monkeypatch.setitem(at.CF_MODULES, "S1", "x")
        monkeypatch.setitem(at.CF_CLASSES, "S1", "E")
        monkeypatch.setitem(at.PAS_MODULES, "S1", "x")
        monkeypatch.setitem(at.PAS_CLASSES, "S1", "E")


def test_make_env_base_passes_no_kwargs(monkeypatch):
    for sim in ("gpb", "cf", "pas"):
        _install(monkeypatch, sim)
        assert at.make_env(sim, "S1", "ppo").kw == {}


def test_make_env_forwards_cf_and_pas_kwargs(monkeypatch):
    _install(monkeypatch, "cf")
    assert at.make_env("cf", "S1", "ppo", physics_variant="cf_so_rpy_rotor_drag").kw == \
        {"cf_physics": "so_rpy_rotor_drag"}
    assert at.make_env("pas", "S1", "ppo", physics_variant="pas_drag").kw == {"pas_drag": True}


def test_make_env_gpb_converts_to_the_physics_enum(monkeypatch):
    _install(monkeypatch, "gpb")
    enums = types.ModuleType("gym_pybullet_drones.utils.enums")

    class Physics:
        class _V:
            value = "pyb_drag"
        PYB_DRAG = _V()

        def __new__(cls, v):
            assert v == "pyb_drag"
            return cls.PYB_DRAG
    enums.Physics = Physics
    for name in ("gym_pybullet_drones", "gym_pybullet_drones.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "gym_pybullet_drones.utils.enums", enums)
    assert at.make_env("gpb", "S1", "ppo", physics_variant="gpb_drag").kw == {"physics": Physics.PYB_DRAG}


def test_make_env_refuses_wrong_stack(monkeypatch):
    _install(monkeypatch, "cf")
    with pytest.raises(ValueError):
        at.make_env("cf", "S1", "ppo", physics_variant="gpb_drag")


def test_make_env_refuses_an_env_that_ignored_the_variant(monkeypatch):
    class Deaf:
        def __init__(self, **kw):
            pass                       # swallows the kwarg and never applies it
    mod = types.ModuleType("fake_envs_mod2")
    mod.E = Deaf
    monkeypatch.setattr(at, "importlib", types.SimpleNamespace(import_module=lambda n: mod))
    monkeypatch.setitem(at.CF_MODULES, "S1", "x")
    monkeypatch.setitem(at.CF_CLASSES, "S1", "E")
    with pytest.raises(RuntimeError, match="physics variant"):
        at.make_env("cf", "S1", "ppo", physics_variant="cf_so_rpy_rotor_drag")


def test_build_env_threads_the_variant_to_make_env(monkeypatch):
    seen = {}

    def fake_make(sim, scenario, algo, physics_variant="base"):
        seen["pv"] = physics_variant
        raise StopIteration
    monkeypatch.setattr(at, "make_env", fake_make)
    with pytest.raises(StopIteration):
        at.build_env("gpb", "S1", "ppo", "dnorm", False, 1, 0, physics_variant="gpb_drag")
    assert seen["pv"] == "gpb_drag"
    with pytest.raises(StopIteration):
        at.build_env("gpb", "S1", "ppo", "dnorm", False, 1, 0)
    assert seen["pv"] == "base"


def test_cf_vec_with_a_variant_is_refused():
    a = parse_args(["--sim", "cf", "--scenario", "S1", "--algo", "ppo", "--out", "/tmp/x", "--cf_vec",
                    "--n_envs", "8", "--physics_variant", "cf_so_rpy_rotor_drag"])
    assert at.check_cf_vec_args(a) and "physics_variant" in at.check_cf_vec_args(a)


def test_trainer_and_evaluator_record_and_mirror_the_flag():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    t = open(os.path.join(here, "ablation_train.py")).read()
    e = open(os.path.join(here, "ablation_eval.py")).read()
    assert 'meta["physics_variant"] = args.physics_variant' in t
    assert "physics_variant=args.physics_variant" in t
    assert "--physics_variant" in e and "physics_variant=args.physics_variant" in e
    assert "disagrees with the run's" in e
