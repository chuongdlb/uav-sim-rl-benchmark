"""Pins for the resultsV3 fold's refusal rules.

Each test pins a way a v5 payload -- or a broken one -- could otherwise be filed as v6. That is the
failure this fold exists to prevent, and it is unrecoverable after the fact: the evidence for which
plant a run flew is the imported source, which is gone once the process exits.
"""
import json
import os
import sys

# Walk up to the .git marker rather than counting directories. Counting is the documented footgun
# here: move this file one level and the arithmetic still resolves to a directory that EXISTS, so
# sys.path silently points at the wrong tree and nothing raises.
_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_d, ".git")):
    _parent = os.path.dirname(_d)
    assert _parent != _d, "no .git marker above this test -- refusing to guess the repo root"
    _d = _parent
sys.path.insert(0, os.path.join(_d, "experiments"))
from fold_v3 import classify, fold, headline_key, _want_for, _seed_from  # noqa: E402


def _hash_for(sim, scenario, algo):
    """A contract hash this CELL may legitimately carry, taken from the validator's own table.

    Fixtures used to carry placeholders ("abc123", "ilhash"). Since 2026-09-24 the fold refuses a
    payload whose hash is not in its cell's expected set, so a placeholder is now refused before the
    check each test is actually pinning -- these tests would have been asserting the new guard over
    and over instead of what they were written for. Deriving the stamp keeps them honest AND keeps
    them correct when a cell's plant changes, since both sides read one table.
    """
    want = _want_for()
    assert callable(want), want
    hs = want(sim, scenario, algo)
    assert hs, f"no expected hash for ({sim}, {scenario}, {algo}) -- add one to check_stage11_run"
    return sorted(hs)[0]


def _rec(**over):
    r = {"sim": "gpb", "scenario": "S1", "algo": "ppo", "seed": 1,
         "reach_success_rate": 100.0, "reward_mode": "dnorm", "spawn_jitter": 0.1,
         "episodes": 100, "eval_seed": 900,
         "ckpt": "/runs/gpb_S1_ppo_s1/final_model.zip",
         "train_algo": "ppo", "train_seed": 1, "train_num_envs": 4, "train_n_steps": 2048,
         "train_reward_mode": "dnorm", "train_resumed_from": None,
         "contract": {"protocol": "v6", "uav_root": "/x/uav_v6"}}
    r.update(over)
    if "contract" not in over:          # a test that supplies its own contract is testing the stamp
        r["contract"]["contract_hash"] = _hash_for(r["sim"], r["scenario"], r["algo"])
    return r


def _il(scenario="S1", seed=1, ne=128, ns=64, **over):
    r = {"task": {"S1": "Isaac-Uav-S1-Waypoint-v0", "S8": "Isaac-Uav-S8-DynamicPursuit-v0"}[scenario],
         "algo": "ppo", "reach_success_rate": 100.0, "catch_success_rate": 0.0,
         "spawn_jitter": 0.1, "episodes": 100, "eval_seed": 900,
         "ckpt": f"/runs/il_{scenario}_ppo_s{seed}/final_model.zip",
         "train_algo": "ppo", "train_seed": seed, "train_num_envs": ne, "train_n_steps": ns,
         "train_reward_mode": "dnorm",
         "contract": {"protocol": "v6"}}
    r.update(over)
    if "contract" not in over:
        r["contract"]["contract_hash"] = _hash_for("il", scenario, r.get("algo", "ppo"))
    return r


def test_stamped_v6_payload_is_accepted():
    ok, why = classify(_rec())
    assert ok, why


def test_unstamped_payload_is_refused():
    """A v5 payload carries no contract key at all. That is the whole point."""
    r = _rec()
    del r["contract"]
    ok, why = classify(r)
    assert not ok and "no contract stamp" in why


def test_v5_protocol_is_refused_even_when_stamped():
    ok, why = classify(_rec(contract={"protocol": "v5", "contract_hash": "def456"}))
    assert not ok and "not v6" in why


def test_stamp_without_a_hash_is_refused():
    ok, why = classify(_rec(contract={"protocol": "v6"}))
    assert not ok and "no contract stamp" in why


def test_hollow_eval_is_reported_as_hollow_not_as_unstamped():
    """A failed eval still writes a payload. Blaming the stamp would point at the wrong defect."""
    r = _rec(error="missing ckpt")
    del r["contract"]
    ok, why = classify(r)
    assert not ok and "hollow" in why


def test_headline_metric_is_per_scenario():
    assert headline_key("S3") == "track_success_rate_gated"
    assert headline_key("S8") == "catch_success_rate"
    assert headline_key("S1") == "reach_success_rate"


def test_missing_headline_metric_is_refused():
    r = _rec(scenario="S3")            # S3 wants track_success_rate_gated, which is absent
    ok, why = classify(r)
    assert not ok and "headline metric" in why


def test_fold_accepts_none_from_a_directory_of_v5_payloads(tmp_path):
    """Gate 6's dry run: point the fold at v5 output and it must take nothing."""
    for i in range(3):
        r = _rec(seed=i)
        del r["contract"]
        (tmp_path / f"v5_{i}.json").write_text(json.dumps(r))
    rows, refused = fold(str(tmp_path), str(tmp_path / "out"), dry_run=True)
    assert rows == []
    assert len(refused) == 3


def test_fold_accepts_a_stamped_fixture_and_refuses_its_unstamped_twin(tmp_path):
    (tmp_path / "good.json").write_text(json.dumps(_rec(seed=1)))
    bad = _rec(seed=2)
    del bad["contract"]
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    rows, refused = fold(str(tmp_path), str(tmp_path / "out"), dry_run=True)
    assert len(rows) == 1 and rows[0]["seed"] == 1
    assert len(refused) == 1


def test_isaaclab_schema_is_normalised_not_skipped():
    """IsaacLab writes `task`, not sim/scenario. Silently skipping would drop a whole column."""
    from fold_v3 import normalise
    r = normalise({"task": "Isaac-Uav-S3-Figure8-v0", "algo": "ppo",
                   "track_success_rate_gated": 50.0, "eval_seed": 900,
                   "ckpt": "/runs/il_S3_ppo_s2/final_model.zip",
                   "train_algo": "ppo", "train_seed": 2, "train_num_envs": 128, "train_n_steps": 64,
                   "train_reward_mode": "absclip",
                   "contract": {"protocol": "v6",
                                "contract_hash": _hash_for("il", "S3", "ppo")}})
    assert r["sim"] == "il" and r["scenario"] == "S3"
    assert classify(r)[0]


def test_eval_shaped_payload_with_no_recognisable_cell_is_refused_not_skipped():
    from fold_v3 import normalise
    r = normalise({"reach_success_rate": 10.0,
                   "contract": {"protocol": "v6",
                                "contract_hash": _hash_for("il", "S3", "ppo")}})
    ok, why = classify(r)
    assert not ok and "no recognisable" in why


def test_seed_falls_back_to_the_checkpoint_path(tmp_path):
    """IsaacLab's payload has no seed; without the fallback every seed folds to one row."""
    import json as _json
    r = _rec(scenario="S1", train_seed=4)
    r.pop("seed")
    r["ckpt"] = "/runs/il_S1_ppo_s4/final_model.zip"
    (tmp_path / "a.json").write_text(_json.dumps(r))
    rows, _ = fold(str(tmp_path), str(tmp_path / "o"), dry_run=True)
    assert rows[0]["seed"] == 4


def test_seed_is_read_from_the_run_directory_not_from_a_parent_directory():
    """The fold read the FIRST `_sN` of the checkpoint path, so a run in a parent directory such as
    runs/pas_s5/pas_S5_ppo_s1/ was filed as seed 5. The run directory is the LAST match."""
    for ckpt, want in (
            ("/<home-A>/uav_pas/runs/pas_s5/pas_S5_ppo_s1/final_model.zip", 1),
            ("/<home-A>/uav_pas/runs/pas_s8/pas_S8_ppo_s1/best_eval_model/best_model.zip", 1),
            ("/runs/X_s3/final_model.zip", 3),
            ("/runs/il_S1_ppo_s4/final_model.zip", 4),
            ("/runs/pas_s6s8s7_seed2/pas_S6_ppo_s2/final_model.zip", 2)):
        assert _seed_from({"ckpt": ckpt}) == want, ckpt
    assert _seed_from({"ckpt": "/runs/none/final_model.zip"}) == ""
    assert _seed_from({"seed": 7, "ckpt": "/runs/pas_s5/pas_S5_ppo_s1/final_model.zip"}) == 7


def test_a_parent_directory_named_like_a_seed_no_longer_refuses_the_right_seed():
    r = _rec(sim="pas", scenario="S5", seed=None, train_seed=1)
    r.pop("seed")
    r["ckpt"] = "/<home-A>/uav_pas/runs/pas_s5/pas_S5_ppo_s1/final_model.zip"
    r["contract"] = {"protocol": "v6", "uav_root": "/<home-A>/uav_pas"}
    r["contract"]["contract_hash"] = _hash_for("pas", "S5", "ppo")
    ok, why = classify(r)
    assert ok, why


def test_hash_warning_is_per_stack(tmp_path, capsys):
    """Each stack has its own plant, so a global hash count would warn on every fold."""
    import json as _json
    for i, (sim, h) in enumerate([("gpb", "aaa"), ("cf", "bbb"), ("fm", "ccc")]):
        r = _rec(sim=sim, seed=1)
        r["contract"] = {"protocol": "v6", "contract_hash": h}
        (tmp_path / f"{sim}.json").write_text(_json.dumps(r))
    fold(str(tmp_path), str(tmp_path / "o"), dry_run=True)
    assert "distinct contract hashes" not in capsys.readouterr().err


# --- 2026-09-16: arm, checkpoint rule and training facts (audit F2/F3) ---------------------------

def test_payload_without_a_training_shape_is_refused():
    """Two IsaacLab PPO arms share one contract hash; only the recorded shape tells them apart."""
    r = _rec()
    del r["train_num_envs"]
    ok, why = classify(r)
    assert not ok and "training shape" in why


def test_arm_is_derived_from_the_recorded_shape():
    from fold_v3 import arm_of, normalise
    assert arm_of(normalise(_il())) == "il_ppo_128x64"
    assert arm_of(normalise(_il(ne=256, ns=16))) == "il_ppo_256x16"
    assert arm_of(_rec()) == "cpu_ppo_4x2048"
    assert arm_of(_rec(algo="td3", train_algo="td3", train_num_envs=1, train_n_steps=None)) == "cpu_td3_1env"


def test_checkpoint_rules_never_share_an_output():
    v5 = _rec(ckpt="/runs/gpb_S1_ppo_s1/best_eval_model/best_model.zip")
    assert not classify(v5, "final")[0]
    assert classify(v5, "v5rule")[0]
    assert not classify(_rec(), "v5rule")[0]
    from fold_v3 import normalise
    screen = normalise(_il(ckpt="/runs/il_S1_ppo_s1/ckpt/ppo_249984_steps.zip", select_by="reward"))
    assert classify(screen, "v5rule")[0] and not classify(screen, "final")[0]


def test_resumed_run_is_refused():
    ok, why = classify(_rec(train_resumed_from="rl_4500000_steps.zip"))
    assert not ok and "resumed" in why


def test_eval_and_training_reward_modes_must_agree():
    ok, why = classify(_rec(reward_mode="absclip"))
    assert not ok and "trained with dnorm" in why


def test_seed_in_meta_must_match_the_checkpoint_path():
    ok, why = classify(_rec(train_seed=2))
    assert not ok and "train_seed" in why


def test_missing_eval_seed_is_refused_unless_the_arm_is_named():
    from fold_v3 import normalise
    r = normalise(_il(ne=256, ns=16))
    del r["eval_seed"]
    assert not classify(r)[0]
    assert classify(r, lenient_arms=("il_ppo_256x16",))[0]


def test_a_gap_in_the_preferred_arm_is_not_filled_from_another_arm(tmp_path):
    """128 x 64 claims seed 1 only; the 256 x 16 tree offers seeds 1 and 2. Seed 2 would silently
    mix arms inside one cell -- the fold must write nothing."""
    import json as _json
    a, b = tmp_path / "a128", tmp_path / "b256"
    a.mkdir(); b.mkdir()
    (a / "il_S1_ppo_s1.json").write_text(_json.dumps(_il(seed=1)))
    for s in (1, 2):
        (b / f"il_S1_ppo_s{s}.json").write_text(_json.dumps(_il(seed=s, ne=256, ns=16)))
    out = tmp_path / "out"
    rows, refused = fold([str(a), str(b)], str(out), dry_run=False)
    assert ("<fold>", "mixed arms") in refused
    assert not (out / "per_seed.csv").exists()


def test_superseded_copy_is_not_judged(tmp_path):
    """A lower-precedence copy of a claimed run is superseded even if it could not pass on its own
    (the IsaacLab 256 x 16 payloads carry no eval_seed)."""
    import json as _json
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    (a / "x.json").write_text(_json.dumps(_il(seed=1)))
    old = _il(seed=1, ne=256, ns=16)
    del old["eval_seed"]
    (b / "x.json").write_text(_json.dumps(old))
    rows, refused = fold([str(a), str(b)], str(tmp_path / "o"), dry_run=True)
    assert len(rows) == 1 and rows[0]["arm"] == "il_ppo_128x64" and refused == []


def test_only_arm_folds_a_comparison_table(tmp_path):
    import json as _json
    (tmp_path / "il.json").write_text(_json.dumps(_il(ne=256, ns=16)))
    (tmp_path / "cpu.json").write_text(_json.dumps(_rec()))
    rows, _ = fold(str(tmp_path), str(tmp_path / "o"), dry_run=True, only_arm="il_ppo_256x16")
    assert [r["arm"] for r in rows] == ["il_ppo_256x16"]
