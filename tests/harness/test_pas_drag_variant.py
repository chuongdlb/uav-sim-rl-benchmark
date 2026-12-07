#!/usr/bin/env python3
"""Tests for the pas_drag physics variant: the generated robot
config at both coefficients, the env kwarg and its readback, the hub's variant wiring, and the pas plant record.
No ProjectAirSim server is started; the env pieces are built with a fake client and a temp config dir."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))          # .../repo
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "harness", "cpu"))

from projectairsim_envs import airframe                            # noqa: E402
import plant_library                                                # noqa: E402
import ablation_train as at                                         # noqa: E402


def links_of(cfg):
    return [l["inertial"]["aerodynamics"]["drag-coefficient"] for l in cfg["links"]]


def test_default_config_is_the_matrix_drag_off():
    cfg = airframe.robot_config()
    assert links_of(cfg) == [0.0] * len(cfg["links"])
    assert airframe.PAS_TEMPLATE_DRAG_COEFFICIENT == 0.325


def test_drag_on_changes_only_the_coefficient():
    a = airframe.robot_config()
    b = airframe.robot_config(airframe.PAS_TEMPLATE_DRAG_COEFFICIENT)
    assert links_of(b) == [0.325] * len(b["links"])
    for la, lb in zip(a["links"], b["links"]):
        aa = json.loads(json.dumps(la)); bb = json.loads(json.dumps(lb))
        for x in (aa, bb):
            x["inertial"]["aerodynamics"].pop("drag-coefficient")
        assert aa == bb
    for k in ("actuators", "joints", "id", "links"):                 # every other top-level key equal
        if k == "links":
            continue
        assert a.get(k) == b.get(k)


def test_write_configs_round_trips_the_coefficient(tmp_path):
    scene = airframe.write_configs(str(tmp_path), airframe.PAS_TEMPLATE_DRAG_COEFFICIENT)
    cfg = json.load(open(os.path.join(str(tmp_path), airframe.ROBOT_FILE)))
    assert scene == airframe.SCENE_FILE and links_of(cfg) == [0.325] * len(cfg["links"])
    airframe.write_configs(str(tmp_path))
    assert links_of(json.load(open(os.path.join(str(tmp_path), airframe.ROBOT_FILE)))) == \
        [0.0] * len(cfg["links"])


class FakeClient:
    def __init__(self, d):
        self.sim_config_dir = d


def make_env(pas_drag, tmp_path):
    from projectairsim_envs import base_env
    airframe.write_configs(str(tmp_path), airframe.PAS_TEMPLATE_DRAG_COEFFICIENT if pas_drag else 0.0)
    env = base_env.PasBaseEnv.__new__(base_env.PasBaseEnv)
    env.pas_drag = bool(pas_drag)
    env.drag_coefficient = airframe.PAS_TEMPLATE_DRAG_COEFFICIENT if pas_drag else 0.0
    env.physics_applied = {"pas_drag": True} if pas_drag else {}
    env.client = FakeClient(str(tmp_path))
    return env


def test_env_reports_the_variant_and_reads_the_config_back(tmp_path):
    base = make_env(False, tmp_path)
    assert base.physics_applied == {} and base.drag_record()["drag_coefficients"] == [0.0]
    drag = make_env(True, tmp_path)
    assert drag.physics_applied == {"pas_drag": True}
    rec = drag.drag_record()
    assert rec["drag_coefficients"] == [0.325] and rec["variant"] == "pas_drag"
    assert rec["n_links"] == len(airframe.robot_config()["links"])


def test_hub_maps_pas_drag_to_the_constructor_kwarg():
    assert at.physics_kwargs("pas", "pas_drag") == {"pas_drag": True}
    assert at.physics_kwargs("pas", "base") == {}
    with pytest.raises(ValueError):
        at.physics_kwargs("gpb", "pas_drag")


def test_plant_record_carries_the_drag(tmp_path):
    env = make_env(True, tmp_path)
    rec = plant_library.airframe_readback(env, "pas")
    assert rec["mass"] == airframe.MASS and rec["arm"] == airframe.ARM
    assert rec["gravity"] == pytest.approx(9.80665)
    assert rec["drag"]["drag_coefficients"] == [0.325]
    base = make_env(False, tmp_path)
    assert plant_library.airframe_readback(base, "pas")["drag"]["drag_coefficients"] == [0.0]
