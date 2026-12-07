import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_train import active_goal, GPB_CLASSES, FM_CLASSES, CF_MODULES, CF_CLASSES


class FakeGpbPursuit:
    def __init__(self, pos):
        self.target_position = np.asarray(pos, dtype=np.float64)


class FakeCfFmPursuit:
    def __init__(self, pos):
        self._target_pos = np.asarray(pos, dtype=np.float32)   # fm stores float32


def test_s8_active_goal_gpb_reads_target_position():
    env = FakeGpbPursuit([4.2, 3.1, 1.2])
    got = active_goal(env, "gpb", "S8")
    assert got.dtype == np.float64
    assert np.allclose(got, [4.2, 3.1, 1.2])


def test_s8_active_goal_cf_and_fm_read_target_pos():
    for sim in ("cf", "fm"):
        env = FakeCfFmPursuit([-2.5, 0.7, 1.5])
        got = active_goal(env, sim, "S8")
        assert got.dtype == np.float64
        assert np.allclose(got, [-2.5, 0.7, 1.5], atol=1e-6)


def test_s8_active_goal_tracks_env_updates():
    env = FakeCfFmPursuit([0.0, 0.0, 1.0])
    first = active_goal(env, "cf", "S8")
    env._target_pos = np.asarray([1.0, -1.0, 1.0], dtype=np.float32)
    second = active_goal(env, "cf", "S8")
    assert not np.allclose(first, second)
    assert np.allclose(second, [1.0, -1.0, 1.0])


def test_s8_scenario_maps_present():
    assert GPB_CLASSES["S8"]["ppo"] == ("DynamicPursuitV5_env", "DynamicPursuitV5Aviary")
    assert GPB_CLASSES["S8"]["td3"] == ("DynamicPursuitV5_env", "DynamicPursuitV5TD3Aviary")
    assert FM_CLASSES["S8"] == "DynamicPursuitEnv"
    assert CF_MODULES["S8"] == "dynamic_pursuit" and CF_CLASSES["S8"] == "DynamicPursuitEnv"
