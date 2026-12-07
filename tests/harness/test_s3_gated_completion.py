"""S3 completion must be survival-gated the same way Track is.

Track and completion are both per-step MEANS over the steps an episode survived. A policy that
flies to the reference and crashes at step 6 posts a tiny mean error, so without a survival
requirement it 'completes' S3 at the 0.4 m design criterion. The evaluator already gates Track
(track_success_rate_gated); completion used the raw in-loop test. Same gate, same helper.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_eval import gated_count, TRACK_HORIZON_FRAC


def test_gated_count_keeps_only_episodes_that_reached_the_horizon():
    # 6-step crash, a 599/600 tracker, a 570/600 one (just under 0.95 * 600 = 570 -> kept at ==)
    assert gated_count([6, 599, 570], horizon=600, frac=0.95) == 2
    assert gated_count([6, 599, 569], horizon=600, frac=0.95) == 1


def test_gated_count_is_none_without_a_horizon():
    """No horizon means the gate cannot be evaluated. None, never 'everything passes'."""
    assert gated_count([6, 599], horizon=0, frac=0.95) is None
    assert gated_count([], horizon=600, frac=0.95) == 0


def test_default_frac_matches_the_track_gate():
    assert TRACK_HORIZON_FRAC == 0.95
