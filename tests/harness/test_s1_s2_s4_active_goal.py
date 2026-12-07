"""active_goal for S1, S2 and S4 -- the three scenarios with no coverage.

That gap is not academic: both IsaacLab S4 defects (the goal frame, and the frozen gate
state machine) shipped through it. The traps pinned here are the per-sim attribute names,
which differ for no good reason and are easy to copy wrong:

  S4  gate index   gpb/cf `current_target_gate`   fm `_current_gate`
      (S6 uses cf `current_gate` instead -- see test_s6_gates)
  S1  cf reads the CLASS attribute TARGET_WAYPOINT
  S2  cf reads the INSTANCE attribute _target_waypoint
  S1/S2 fm falls back to FM_S1_TARGET when the env carries no _target
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_train import active_goal, FM_S1_TARGET, GPB_CLASSES, FM_CLASSES, CF_CLASSES

GATES = [np.array([1.2, 1.0, 0.5]), np.array([-1.5, 3.2, 0.5]),
         np.array([1.8, 5.8, 0.5]), np.array([-2.0, 8.5, 0.5])]


class FakeGpbS4:
    def __init__(self, cur=0):
        self.gate_positions = [g.copy() for g in GATES]
        self.current_target_gate = cur


class FakeFmS4:
    GATE_POSITIONS = [g.copy() for g in GATES]
    def __init__(self, cur=0):
        self._current_gate = cur


class FakeCfS4:
    def __init__(self, cur=0):
        self.gate_positions = [g.copy() for g in GATES]
        self.current_target_gate = cur


def _s4(sim, cur):
    return active_goal({"gpb": FakeGpbS4, "fm": FakeFmS4, "cf": FakeCfS4}[sim](cur), sim, "S4")


@pytest.mark.parametrize("sim", ["gpb", "fm", "cf"])
def test_s4_returns_the_active_gate(sim):
    for i, g in enumerate(GATES):
        assert np.allclose(_s4(sim, i), g), f"{sim} gate {i}"


@pytest.mark.parametrize("sim", ["gpb", "fm", "cf"])
def test_s4_clamps_past_the_final_gate(sim):
    """After the last gate the index runs one past the end; that must not raise."""
    assert np.allclose(_s4(sim, len(GATES)), GATES[-1])
    assert np.allclose(_s4(sim, len(GATES) + 5), GATES[-1])


@pytest.mark.parametrize("sim", ["gpb", "fm", "cf"])
def test_s4_advances_with_the_env(sim):
    """The goal must follow the state machine -- a frozen index is the IsaacLab S4 bug."""
    assert not np.allclose(_s4(sim, 0), _s4(sim, 1))


def test_s4_dtype_is_float64_everywhere():
    for sim in ("gpb", "fm", "cf"):
        assert _s4(sim, 0).dtype == np.float64


class FakeGpbWaypoint:
    def __init__(self, wp):
        self.target_waypoint = np.asarray(wp, dtype=np.float64)


class FakeCfS1:
    TARGET_WAYPOINT = np.array([0.0, 0.0, 6.52])       # class attr: static target


class FakeCfS2:
    def __init__(self, wp):
        self._target_waypoint = np.asarray(wp, dtype=np.float64)   # instance attr


class FakeFmWaypoint:
    def __init__(self, wp=None):
        if wp is not None:
            self._target = np.asarray(wp, dtype=np.float64)


@pytest.mark.parametrize("scenario", ["S1", "S2"])
def test_gpb_reads_target_waypoint_for_both(scenario):
    got = active_goal(FakeGpbWaypoint([1.0, 2.0, 3.0]), "gpb", scenario)
    assert got.dtype == np.float64 and np.allclose(got, [1.0, 2.0, 3.0])


def test_cf_s1_reads_the_class_attribute():
    got = active_goal(FakeCfS1(), "cf", "S1")
    assert np.allclose(got, [0.0, 0.0, 6.52])


def test_cf_s2_reads_the_instance_attribute():
    got = active_goal(FakeCfS2([2.0, -1.0, 1.4]), "cf", "S2")
    assert np.allclose(got, [2.0, -1.0, 1.4])


def test_cf_s2_tracks_a_redrawn_waypoint():
    """S2 redraws its waypoint per episode; the goal must not be pinned to the first."""
    env = FakeCfS2([2.0, -1.0, 1.4])
    first = active_goal(env, "cf", "S2")
    env._target_waypoint = np.array([-2.0, 1.0, 0.9])
    assert not np.allclose(first, active_goal(env, "cf", "S2"))


def test_fm_falls_back_to_the_canonical_s1_target():
    assert np.allclose(active_goal(FakeFmWaypoint(), "fm", "S1"), FM_S1_TARGET)
    assert np.allclose(active_goal(FakeFmWaypoint([1.0, 1.0, 1.0]), "fm", "S1"), [1.0, 1.0, 1.0])


def test_unknown_sim_raises_rather_than_guessing():
    with pytest.raises(ValueError):
        active_goal(FakeGpbWaypoint([0, 0, 1]), "nope", "S1")


def test_s1_s2_s4_scenario_maps_present():
    for scen in ("S1", "S2", "S4"):
        assert scen in GPB_CLASSES and "ppo" in GPB_CLASSES[scen] and "td3" in GPB_CLASSES[scen]
        assert scen in FM_CLASSES and scen in CF_CLASSES
