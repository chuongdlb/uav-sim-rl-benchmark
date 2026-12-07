import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_eval import episode_track_stats

def test_track_stats_basic():
    # per-step distances for one episode
    d = [1.0, 0.5, 0.3, 0.2]                 # mean = 0.5
    ep_min, ep_mean = episode_track_stats(d)
    assert ep_min == 0.2
    assert abs(ep_mean - 0.5) < 1e-9

def test_track_stats_empty():
    ep_min, ep_mean = episode_track_stats([])
    assert ep_min == float("inf") and ep_mean is None
