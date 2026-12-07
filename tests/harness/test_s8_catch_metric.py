import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_eval import max_hold_seconds, CATCH_HOLD_S


def test_hold_empty_and_never_below():
    assert max_hold_seconds([], 1 / 30, 0.5) == 0.0
    assert max_hold_seconds([0.6, 0.9, 2.0], 1 / 30, 0.5) == 0.0


def test_hold_counts_longest_consecutive_run_only():
    # runs of 2 and 3 below threshold -> longest = 3 steps
    dists = [0.4, 0.4, 0.9, 0.3, 0.2, 0.1, 0.9]
    assert abs(max_hold_seconds(dists, 0.1, 0.5) - 0.3) < 1e-9


def test_hold_run_extends_to_episode_end():
    dists = [0.9, 0.9] + [0.2] * 10
    assert abs(max_hold_seconds(dists, 0.1, 0.5) - 1.0) < 1e-9


def test_catch_threshold_is_time_based_not_step_based():
    # 30 sub-threshold steps: a catch at 30 Hz (1.0 s) but NOT at 50 Hz (0.6 s)
    dists = [0.2] * 30
    hold_30hz = max_hold_seconds(dists, 1 / 30, 0.5)
    hold_50hz = max_hold_seconds(dists, 0.02, 0.5)
    assert hold_30hz >= CATCH_HOLD_S
    assert hold_50hz < CATCH_HOLD_S


def test_boundary_exactly_at_threshold_distance_does_not_count():
    # d == thresh is NOT below threshold (strict <, matches reach/track convention)
    assert max_hold_seconds([0.5] * 60, 1 / 30, 0.5) == 0.0
