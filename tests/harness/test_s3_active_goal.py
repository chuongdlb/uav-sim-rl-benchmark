import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_train import active_goal, GPB_CLASSES, FM_CLASSES, CF_MODULES, CF_CLASSES


class _Fig8Base:
    AMP_X, AMP_Y, HEIGHT = 2.0, 1.5, 1.0
    def __init__(self):
        self._omega = 2.0 * math.pi / 20.0
    def _figure8_target(self, t):
        w = self._omega
        pos = np.array([self.AMP_X * math.sin(w * t),
                        self.AMP_Y * math.sin(2.0 * w * t),
                        self.HEIGHT])
        return pos, np.zeros(3)


class FakeGpb(_Fig8Base):
    PYB_FREQ = 240
    def __init__(self, step_counter): super().__init__(); self.step_counter = step_counter

class FakeCf(_Fig8Base):
    CTRL_FREQ = 30
    def __init__(self, step_count): super().__init__(); self.step_count = step_count

class FakeFm(_Fig8Base):
    SIM_DT = 0.02
    def __init__(self, step_count): super().__init__(); self._step_count = step_count


def test_s3_active_goal_gpb_matches_reference_at_t1():
    env = FakeGpb(step_counter=240)          # t = 240/240 = 1.0 s
    got = active_goal(env, "gpb", "S3")
    assert np.allclose(got, env._figure8_target(1.0)[0])

def test_s3_active_goal_cf_time_source():
    env = FakeCf(step_count=30)               # t = 30/30 = 1.0 s
    assert np.allclose(active_goal(env, "cf", "S3"), env._figure8_target(1.0)[0])

def test_s3_active_goal_fm_time_source():
    env = FakeFm(step_count=50)               # t = 50 * 0.02 = 1.0 s
    assert np.allclose(active_goal(env, "fm", "S3"), env._figure8_target(1.0)[0])

def test_s3_active_goal_within_amplitude_bounds():
    for t in (0.0, 3.3, 7.7, 12.0, 19.9):
        env = FakeCf(step_count=int(round(t * 30)))
        p = active_goal(env, "cf", "S3")
        assert abs(p[0]) <= 2.0 + 1e-6 and abs(p[1]) <= 1.5 + 1e-6
        assert abs(p[2] - 1.0) < 1e-6

def test_s3_scenario_maps_present():
    assert "S3" in GPB_CLASSES and "S3" in FM_CLASSES
    assert "S3" in CF_MODULES and "S3" in CF_CLASSES
    assert GPB_CLASSES["S3"]["ppo"] == ("Figure8PPOAviary", "Figure8Aviary")
    assert GPB_CLASSES["S3"]["td3"] == ("Figure8TD3Aviary", "Figure8TD3AviaryV2")
    assert FM_CLASSES["S3"] == "Figure8Env"
    assert CF_MODULES["S3"] == "figure8" and CF_CLASSES["S3"] == "Figure8Env"
