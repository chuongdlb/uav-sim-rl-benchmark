import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_train import (min_clearance, active_goal, AVOID_SCENARIOS,
                            GPB_CLASSES, FM_CLASSES, CF_MODULES, CF_CLASSES)

CANON_GATES = [np.array([1.2, 1.0, 0.5]), np.array([-1.5, 3.2, 0.5]),
               np.array([1.8, 5.8, 0.5]), np.array([-2.0, 8.5, 0.5])]


class FakeGpbGate:
    OBSTACLE_RADIUS = 0.3
    def __init__(self, cur=0):
        self.gate_positions = [g.copy() for g in CANON_GATES]
        self.current_target_gate = cur
        self.obstacle_positions = [np.array([1.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0])]


class FakeFmGate:
    GATE_POSITIONS = [g.copy() for g in CANON_GATES]
    def __init__(self, cur=0):
        self._current_gate = cur
        self._obs_positions = np.array([[1.0, 0.0, 2.0], [3.0, 4.0, 2.0]])
        self._obs_radii = np.array([0.3, 0.4])


class FakeCfGate:
    """cf S6 tracks the index on `current_gate` (NOT S4's current_target_gate)."""
    def __init__(self, cur=0):
        self.gate_positions = [g.copy() for g in CANON_GATES]
        self.current_gate = cur
        self._obs_positions = np.array([[1.0, 0.0, 0.5], [3.0, 4.0, 0.5]])
        self._obs_radii = np.array([0.2, 0.4])


def test_s6_registered_for_all_sims():
    assert "S6" in GPB_CLASSES and set(GPB_CLASSES["S6"]) == {"ppo", "td3"}
    assert GPB_CLASSES["S6"]["ppo"][0] == "ObstacleGateRacingV5_env"
    assert FM_CLASSES["S6"] == "ObstacleGateRacingEnv"
    assert CF_MODULES["S6"] == "obstacle_gate_racing"
    assert CF_CLASSES["S6"] == "ObstacleGateRacingEnv"


def test_s6_in_avoid_group():
    assert "S6" in AVOID_SCENARIOS


def test_s6_active_goal_first_gate():
    for env, sim in ((FakeGpbGate(), "gpb"), (FakeFmGate(), "fm"), (FakeCfGate(), "cf")):
        assert np.allclose(active_goal(env, sim, "S6"), CANON_GATES[0])


def test_s6_active_goal_advances_with_index():
    for env, sim in ((FakeGpbGate(2), "gpb"), (FakeFmGate(2), "fm"), (FakeCfGate(2), "cf")):
        assert np.allclose(active_goal(env, sim, "S6"), CANON_GATES[2])


def test_s6_active_goal_clamps_past_final_gate():
    # after clearing the last gate the index runs one past the end
    for env, sim in ((FakeGpbGate(4), "gpb"), (FakeFmGate(4), "fm"), (FakeCfGate(4), "cf")):
        assert np.allclose(active_goal(env, sim, "S6"), CANON_GATES[3])


def test_s6_cf_uses_current_gate_attr():
    """Regression guard: a verbatim copy of the S4 cf branch would read
    current_target_gate and crash on the S6 env."""
    env = FakeCfGate(1)
    assert not hasattr(env, "current_target_gate")
    assert np.allclose(active_goal(env, "cf", "S6"), CANON_GATES[1])


def test_s6_clearance_reuses_avoid_paths():
    pos = np.array([0.0, 0.0, 0.5])
    # gpb scalar-radius path: xy-dist 1.0 - 0.3 = 0.7
    assert abs(min_clearance(pos, FakeGpbGate(), "gpb") - 0.7) < 1e-9
    # cf/fm per-obstacle path: 1.0 - 0.2 = 0.8
    assert abs(min_clearance(pos, FakeCfGate(), "cf") - 0.8) < 1e-9
    assert abs(min_clearance(pos, FakeFmGate(), "fm") - 0.7) < 1e-9


def test_gpb_v5_subclass_canonical_constants():
    """Static (import-free) check of the V5 subclass source: canonical gates,
    scalar r=0.3, h=6.0, opening 0.6 / [0.1,1.1], curriculum off."""
    src = (Path(__file__).resolve().parent.parent.parent.parent
           / "gym-pybullet" / "envs" / "ObstacleGateRacingV5_env.py").read_text()
    for needle in ("[1.2, 1.0, 0.5]", "[-1.5, 3.2, 0.5]", "[1.8, 5.8, 0.5]", "[-2.0, 8.5, 0.5]",
                   "GATE_OPENING_HALF_WIDTH = 0.60",
                   "GATE_OPENING_Z_MIN = 0.10", "GATE_OPENING_Z_MAX = 1.10",
                   "RANDOM_START_GATE_PROB = 0.0",
                   "OBSTACLE_RADIUS = 0.3", "OBSTACLE_HEIGHT = 6.0",
                   "NUM_OBSTACLES = 15", "[0.0, 0.0, 0.5]"):
        assert needle in src, f"missing: {needle}"


def test_s6_obstacle_sampler_respects_margins():
    """Drive the mixin's _addObstacles sampling logic without pybullet."""
    import importlib.util
    p = (Path(__file__).resolve().parent.parent.parent.parent
         / "gym-pybullet" / "envs" / "ObstacleGateRacingV5_env.py")
    src = p.read_text()
    # extract the mixin class only (imports at module top require pybullet)
    mixin_src = src[src.index("class _CanonicalObstacleGateMixin"):src.index("class ObstacleGateRacingV5Aviary")]
    ns = {"np": np}
    exec(mixin_src, ns)
    Mixin = ns["_CanonicalObstacleGateMixin"]

    class Probe(Mixin):
        def __init__(self):  # skip aviary init
            pass

    calls = []
    Probe._addObstacles.__wrapped__ = None
    probe = Probe()

    # patch super()._addObstacles() by giving the probe a no-op parent via MRO trick:
    class Parent:
        def _addObstacles(self):
            calls.append(True)
    Probe.__bases__ = (Mixin,)

    # call the sampling body directly
    rng_pts = []
    for _ in range(3):
        # replicate: run the mixin method but stop before super() call by
        # monkeypatching super()._addObstacles via subclassing
        class P2(Mixin, Parent):
            def __init__(self):
                pass
        pr = P2()
        P2._addObstacles(pr)
        pts = np.array([p[:2] for p in pr.obstacle_positions])
        assert pts.shape == (15, 2)
        keep_clear = [np.array([0.0, 0.0])] + [g[:2] for g in CANON_GATES]
        real = pts[(np.abs(pts) < 50).all(axis=1)]
        for pt in real:
            assert all(np.linalg.norm(pt - kc) >= 1.0 - 1e-9 for kc in keep_clear)
            assert -4.0 <= pt[0] <= 4.0 and -1.0 <= pt[1] <= 10.0
        rng_pts.append(pts)
    # per-episode randomization: consecutive fields must differ
    assert not np.allclose(rng_pts[0], rng_pts[1])
