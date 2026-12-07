"""Tests for the post-hoc checkpoint selector.

The rule these lock down is the one the campaign got wrong: a checkpoint that does the task
must outrank a checkpoint that earns more return without doing it.
"""
import json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import select_checkpoint as S

SEL = Path(__file__).resolve().parent.parent / "select_checkpoint.py"


def _row(tag, compl, headline_key, headline, ret):
    return {"tag": tag, "completion_rate": compl, headline_key: headline, "mean_reward": ret}


# --- the core ordering: task competence beats return -------------------------------------

def test_camper_with_huge_return_loses_to_a_racer():
    """gpb_S4_ppo_s3 in miniature: shipped earns 8,407 and passes no gate; a discarded rung
    earns 2,147 and passes them all."""
    camper = {"tag": "best_eval_model", "completion_rate": 0.0, "progress_mean": 0.0,
              "progress_ge1_rate": 0.0, "mean_reward": 8407.0}
    racer = {"tag": "1250000", "completion_rate": 100.0, "progress_mean": 4.0,
             "progress_ge1_rate": 100.0, "mean_reward": 2147.0}
    assert max([camper, racer], key=lambda r: S.rank_key(r, "S4")) is racer


def test_partial_progress_beats_return_when_completion_ties_at_zero():
    """THE regression this file exists for. On S4/S6/S7 the all-gates predicate is 0.0 for a
    camper AND for a policy clearing 2.8 gates of 4, so a rule that tie-breaks on return
    re-elects the camper -- measured on gpb_S4_ppo_s3, where all 22 candidates scored
    completion_rate 0.0 and the selector reproduced the campaign's wrong pick."""
    camper = {"tag": "best_eval_model", "completion_rate": 0.0, "progress_mean": 0.0,
              "progress_ge1_rate": 0.0, "mean_reward": 8405.6}
    racer = {"tag": "1250000", "completion_rate": 0.0, "progress_mean": 2.78,
             "progress_ge1_rate": 100.0, "mean_reward": 2319.8}
    assert max([camper, racer], key=lambda r: S.rank_key(r, "S4")) is racer


def test_return_only_decides_when_every_task_term_ties():
    a = {"completion_rate": 0.0, "progress_mean": 0.0, "progress_ge1_rate": 0.0,
         "mean_reward": 100.0}
    b = {"completion_rate": 0.0, "progress_mean": 0.0, "progress_ge1_rate": 0.0,
         "mean_reward": 900.0}
    assert max([a, b], key=lambda r: S.rank_key(r, "S4")) is b


def test_completion_tie_is_broken_by_progress_not_return():
    parked = _row("parked", 0.0, "reach_success_rate", 0.0, 12970.0)
    parked["mean_min_dist"] = 0.06
    partial = _row("partial", 0.0, "reach_success_rate", 66.0, 625.0)
    partial["mean_min_dist"] = 0.9
    assert max([parked, partial], key=lambda r: S.rank_key(r, "S5")) is partial


def test_no_scenario_repeats_its_primary_key_as_the_tiebreak():
    """A tuple whose second element is its first has no tiebreak, and falls through to return."""
    for sc, fields in S.RANK.items():
        bare = [f.lstrip("-") for f in fields]
        assert len(set(bare)) == len(bare), f"{sc} repeats a field: {fields}"
        assert bare[-1] == "mean_reward", f"{sc} must rank return LAST, got {fields}"


def test_minimised_fields_are_ranked_the_right_way_round():
    """`-mean_min_dist` must prefer the SMALLER distance."""
    near = {"completion_rate": 0.0, "reach_success_rate": 0.0, "mean_min_dist": 0.2,
            "mean_reward": 0.0}
    far = {"completion_rate": 0.0, "reach_success_rate": 0.0, "mean_min_dist": 5.0,
           "mean_reward": 0.0}
    assert max([near, far], key=lambda r: S.rank_key(r, "S1")) is near


def test_headline_metric_is_per_scenario():
    # S3 must quote the SURVIVAL-GATED rate. The ungated one is length-exposed: a policy that
    # flies to the reference and dies scores on the easy opening slice.
    assert S.HEADLINE["S3"] == "track_success_rate_gated"
    assert S.HEADLINE["S8"] == "catch_success_rate"
    assert S.HEADLINE["S1"] == S.HEADLINE["S2"] == "reach_success_rate"
    assert S.HEADLINE["S4"] == "progress_mean"


def test_s8_tiebreak_is_hold_time_not_return():
    """S8's completion predicate and catch_success_rate are the same quantity, so without a
    third term the rank falls through to return."""
    close = {"completion_rate": 0.0, "catch_success_rate": 0.0, "mean_hold_s": 0.9,
             "mean_reward": 10.0}
    idle = {"completion_rate": 0.0, "catch_success_rate": 0.0, "mean_hold_s": 0.0,
            "mean_reward": 5000.0}
    assert max([close, idle], key=lambda r: S.rank_key(r, "S8")) is close


def test_s3_ranks_higher_track_rate_above_higher_return():
    """S3's headline is a SUCCESS RATE, so the comparison is max-is-best. A sign slip here
    would silently select the worst tracker in every S3 cell."""
    good = _row("good", 0.0, "track_success_rate_gated", 88.0, 10.0); good["mean_track_err"] = 0.2
    rich = _row("rich", 0.0, "track_success_rate_gated", 3.0, 5000.0); rich["mean_track_err"] = 2.0
    assert max([good, rich], key=lambda r: S.rank_key(r, "S3")) is good


def test_s3_die_early_tracker_loses_to_a_full_horizon_tracker():
    """THE S3 regression. Track is a per-step MEAN over the steps an episode survived, so a
    policy that reaches the reference and crashes at step 6 of 600 posts a near-zero error and
    100% UNGATED Track. Measured on gpb_S3_ppo_s4: the v1 rule picked exactly that rung
    (mean_ep_len 6.0, ungated 46, gated 0.0). The gated rate must be the primary key."""
    die_early = {"tag": "6steps", "track_success_rate": 100.0, "track_success_rate_gated": 0.0,
                 "completion_rate": 0.0, "frac_full_horizon": 0.0, "mean_track_err": 0.05,
                 "mean_reward": 9000.0}
    survives = {"tag": "tracker", "track_success_rate": 60.0, "track_success_rate_gated": 60.0,
                "completion_rate": 40.0, "frac_full_horizon": 100.0, "mean_track_err": 0.45,
                "mean_reward": 300.0}
    assert max([die_early, survives], key=lambda r: S.rank_key(r, "S3")) is survives


def test_s3_survival_breaks_a_gated_zero_tie_before_error_does():
    """When no candidate tracks to the horizon (all of IsaacLab S3 PPO today), the tie must
    fall to SURVIVAL, not to the ungated mean error -- otherwise the same pathology recurs one
    key down and the supplement prints a die-early error for the 'winner'."""
    lives = {"tag": "lives", "track_success_rate_gated": 0.0, "completion_rate": 0.0,
             "frac_full_horizon": 80.0, "mean_track_err": 1.0, "mean_reward": 0.0}
    dies = {"tag": "dies", "track_success_rate_gated": 0.0, "completion_rate": 0.0,
            "frac_full_horizon": 0.0, "mean_track_err": 0.05, "mean_reward": 0.0}
    assert max([lives, dies], key=lambda r: S.rank_key(r, "S3")) is lives


def test_rule_version_names_the_gated_s3_tuple():
    """v1 ranked S3 on the ungated rate. The name must change with the rule so a selection.json
    can be read without opening the code that produced it."""
    assert S.RULE_VERSION == "postselect-v2"
    assert S.RANK["S3"][0] == "track_success_rate_gated"
    assert "frac_full_horizon" in S.RANK["S3"]


def test_candidate_row_keeps_the_full_evaluator_record():
    """v1 stored only the ranked fields, so an S3 selection.json could not be re-ranked offline
    once the rule changed (no gated field, no episode length) -- a six-hour re-evaluation
    instead of a re-rank. The full payload must travel with the row."""
    rec = {"completion_rate": 0.0, "track_success_rate_gated": 12.0, "frac_full_horizon": 50.0,
           "mean_track_err": 0.7, "mean_reward": 1.0, "mean_ep_len": 300.0, "extra_field": "kept"}
    row = S.candidate_row("1250000", "/x/rl_1250000_steps.zip", rec, "S3")
    assert row["tag"] == "1250000" and row["ckpt"].endswith("rl_1250000_steps.zip")
    assert row["track_success_rate_gated"] == 12.0          # ranked fields stay top-level
    assert row["record"]["extra_field"] == "kept"           # and the whole payload is kept
    assert row["record"]["mean_ep_len"] == 300.0


def test_missing_metric_ranks_worst_not_zero():
    """A candidate the evaluator could not score must never outrank one it could."""
    unknown = {"tag": "u", "completion_rate": None, "progress_mean": None,
               "progress_ge1_rate": None, "mean_reward": None}
    real = {"tag": "r", "completion_rate": 0.0, "progress_mean": 0.0,
            "progress_ge1_rate": 0.0, "mean_reward": -5000.0}
    assert max([unknown, real], key=lambda r: S.rank_key(r, "S4")) is real


# --- the guards --------------------------------------------------------------------------

def _run(args):
    return subprocess.run([sys.executable, str(SEL)] + args, capture_output=True, text=True)


def _base(tmp):
    return ["--run_dir", str(tmp), "--sim", "gpb", "--scenario", "S4", "--algo", "ppo",
            "--evaluator", "/nonexistent/ablation_eval.py"]


def test_refuses_the_reporting_seed(tmp_path):
    r = _run(_base(tmp_path) + ["--selection_seed", "900"])
    assert r.returncode != 0 and "REFUSING" in r.stderr


def test_refuses_the_audit_holdout_seeds(tmp_path):
    for seed in ("5000", "7000"):
        r = _run(_base(tmp_path) + ["--selection_seed", seed])
        assert r.returncode != 0 and "REFUSING" in r.stderr


def test_refuses_zero_jitter(tmp_path):
    """spawn_jitter 0.0 is the degenerate protocol whose effective sample size is 1."""
    r = _run(_base(tmp_path) + ["--spawn_jitter", "0.0"])
    assert r.returncode != 0 and "REFUSING" in r.stderr


def test_refuses_too_few_episodes(tmp_path):
    r = _run(_base(tmp_path) + ["--episodes", "10"])
    assert r.returncode != 0 and "REFUSING" in r.stderr


def test_exits_when_there_is_nothing_to_select_from(tmp_path):
    r = _run(_base(tmp_path))
    assert r.returncode != 0 and "no candidates" in r.stderr


def test_default_selection_seed_is_disjoint_from_reporting_and_holdout():
    assert S.DEFAULT_SELECTION_SEED not in S.FORBIDDEN_SEEDS
    assert {900, 5000, 7000} <= S.FORBIDDEN_SEEDS
