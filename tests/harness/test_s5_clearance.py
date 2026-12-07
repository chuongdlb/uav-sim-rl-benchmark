import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_train import (min_clearance, active_goal, AVOID_SCENARIOS,
                            CLEARANCE_PENALTY, CLEARANCE_RADIUS,
                            GPB_CLASSES, FM_CLASSES, CF_MODULES, CF_CLASSES)


class FakeGpbNav:
    OBSTACLE_RADIUS = 0.45
    def __init__(self):
        self.obstacle_positions = [np.array([1.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0])]
        self.target_position = np.array([4.0, 4.5, 3.0])


class FakeCfFmNav:
    GOAL = np.array([4.0, 4.5, 3.0])
    def __init__(self):
        self._obs_positions = np.array([[1.0, 0.0, 0.75], [3.0, 4.0, 0.75]])
        self._obs_radii = np.array([0.3, 0.6])


def test_clearance_gpb_scalar_radius():
    env = FakeGpbNav()
    pos = np.array([0.0, 0.0, 1.0])
    # nearest obstacle at xy-dist 1.0, radius 0.45 -> clearance 0.55
    assert abs(min_clearance(pos, env, "gpb") - 0.55) < 1e-9


def test_clearance_cf_fm_per_obstacle_radii():
    env = FakeCfFmNav()
    pos = np.array([0.0, 0.0, 2.0])
    # obstacle 1: 1.0 - 0.3 = 0.7 ; obstacle 2: 5.0 - 0.6 = 4.4 -> min 0.7
    for sim in ("cf", "fm"):
        assert abs(min_clearance(pos, env, sim) - 0.7) < 1e-9


def test_clearance_ignores_z_infinite_cylinder():
    env = FakeCfFmNav()
    lo = min_clearance(np.array([0.0, 0.0, 0.1]), env, "cf")
    hi = min_clearance(np.array([0.0, 0.0, 5.0]), env, "cf")
    assert abs(lo - hi) < 1e-12


def test_clearance_negative_inside_footprint():
    env = FakeGpbNav()
    assert min_clearance(np.array([1.0, 0.1, 1.0]), env, "gpb") < 0.0


def test_s5_active_goal_all_sims():
    assert np.allclose(active_goal(FakeGpbNav(), "gpb", "S5"), [4.0, 4.5, 3.0])
    for sim in ("cf", "fm"):
        assert np.allclose(active_goal(FakeCfFmNav(), sim, "S5"), [4.0, 4.5, 3.0])


def test_avoid_group_constants():
    assert "S5" in AVOID_SCENARIOS and "S6" in AVOID_SCENARIOS and "S7" in AVOID_SCENARIOS
    assert "S8" not in AVOID_SCENARIOS and "S3" not in AVOID_SCENARIOS
    assert CLEARANCE_PENALTY == 2.0 and CLEARANCE_RADIUS == 0.5


def test_s5_scenario_maps_present():
    assert GPB_CLASSES["S5"]["ppo"] == ("ObstacleNavigationV5_env", "ObstacleNavigationV5Aviary")
    assert GPB_CLASSES["S5"]["td3"] == ("ObstacleNavigationV5_env", "ObstacleNavigationV5TD3Aviary")
    assert FM_CLASSES["S5"] == "ObstacleNavEnv"
    assert CF_MODULES["S5"] == "obstacle_nav" and CF_CLASSES["S5"] == "ObstacleNavEnv"
