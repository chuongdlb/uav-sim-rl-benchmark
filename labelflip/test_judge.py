import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge as J


def test_p_values_match_prereg_table():
    for k, p in ((1, 1.0), (2, 0.444), (3, 0.167), (4, 0.0476), (5, 0.0079)):
        vals = [100.0] * k + [0.0] * (5 - k)
        assert abs(J.perm_p(vals, [0.0] * 5) - p) < 0.001, k


def test_detection_needs_four_of_five_and_the_stated_direction():
    assert J.decide("fm", [100, 100, 100, 100, 0])["detected"]
    assert not J.decide("fm", [100, 100, 100, 0, 0])["detected"]
    assert J.decide("pas", [0, 0, 0, 0, 100])["detected"]
    assert not J.decide("pas", [100, 100, 100, 100, 100])["detected"]
    assert not J.decide("fm", [-5] * 5)["detected"]                  # right p, wrong direction / below 10 points


def make_tree(tmp, stack, v, relabelled=500, flag_ok=True, rel_by_seed=None, meta_extra=None):
    flag = J.FLAG[stack]
    for w in ("final", "best"):
        (tmp / f"eval_{w}").mkdir(parents=True, exist_ok=True)
    for s in range(1, 6):
        run = f"{stack}_S3_ppo_x_s{s}"
        (tmp / "runs" / run).mkdir(parents=True, exist_ok=True)
        live = {"train_flag": [flag_ok] * 4, "train_n_kill_relabelled": (rel_by_seed or {}).get(s, relabelled)}
        meta = {"timesteps": 5_000_000, "reward_mode": "absclip", "spawn_jitter": 0.1, "n_envs": 4, "label_switch": {"requested": {flag: True}, "live": live, "errors": []}}
        meta.update(meta_extra or {})
        (tmp / "runs" / run / "meta.json").write_text(json.dumps(meta))
        for w, ck in (("final", "final_model.zip"), ("best", "best_eval_model/best_model.zip")):
            (tmp / f"eval_{w}" / f"{run}.json").write_text(json.dumps({J.METRIC: v, "mean_ep_len": 3, "eval_seed": 900, "episodes": 100, "spawn_jitter": 0.1, "scorer": {"sha256": "0d322bb6" + "0" * 56},
                                                                        "ckpt": f"/h/runs/{run}/{ck}", "contract": {"contract_hash": J.HASH[stack]}}))


def test_reading_table_refusals_and_second_tree(tmp_path):
    make_tree(tmp_path / "fm", "fm", 100.0)
    make_tree(tmp_path / "pas", "pas", 0.0)
    args = ["--fm-dir", str(tmp_path / "fm"), "--pas-dir", str(tmp_path / "pas")]
    assert J.main(args) == 0
    os.remove(tmp_path / "pas" / "eval_final" / "pas_S3_ppo_x_s5.json")
    assert J.main(args) == 2
    os.remove(tmp_path / "pas" / "eval_best" / "pas_S3_ppo_x_s5.json")
    # the missing seed lives in a second tree
    make_tree(tmp_path / "pas2", "pas", 0.0)
    for f in (tmp_path / "pas2" / "eval_final").glob("*.json"):
        if not f.name.endswith("_s5.json"):
            f.unlink()
    for f in (tmp_path / "pas2" / "eval_best").glob("*.json"):
        if not f.name.endswith("_s5.json"):
            f.unlink()
    assert J.main(args + ["--pas-dir", str(tmp_path / "pas2")]) == 0
    assert J.reading(True, False).startswith("the label is sufficient")


def test_run_checks_refuse_and_label_not_exercised(tmp_path, capsys):
    make_tree(tmp_path / "fm", "fm", 100.0, relabelled=50)
    make_tree(tmp_path / "pas", "pas", 0.0)
    args = ["--fm-dir", str(tmp_path / "fm"), "--pas-dir", str(tmp_path / "pas")]
    assert J.main(args) == 0 and "had < 100 relabelled episodes" in capsys.readouterr().out
    make_tree(tmp_path / "bad", "fm", 100.0, flag_ok=False)
    assert J.main(["--fm-dir", str(tmp_path / "bad"), "--pas-dir", str(tmp_path / "pas")]) == 3
    p = tmp_path / "pas" / "eval_final" / "pas_S3_ppo_x_s1.json"
    d = json.loads(p.read_text()); d["contract"]["contract_hash"] = "deadbeef"; p.write_text(json.dumps(d))
    assert J.main(args) == 3


def test_pas_seed_at_exactly_50_is_not_attained():
    assert J.decide("pas", [50, 100, 100, 100, 100])["attained_any_ge50"] is False
    assert J.decide("pas", [49, 100, 100, 100, 100])["attained_any_ge50"] is True
    assert J.decide("fm", [50, 0, 0, 0, 0])["attained_any_ge50"] is True


def run_judge(tmp_path, fm_v, fm_rel, pas_v, pas_rel, capsys):
    make_tree(tmp_path / "fm", "fm", fm_v, rel_by_seed=fm_rel)
    make_tree(tmp_path / "pas", "pas", pas_v, rel_by_seed=pas_rel)
    rc = J.main(["--fm-dir", str(tmp_path / "fm"), "--pas-dir", str(tmp_path / "pas")])
    return rc, capsys.readouterr().out


def test_J1_an_arm_with_an_unexercised_run_that_is_not_detected_is_not_readable_and_prints_no_reading_row(tmp_path, capsys):
    rc, out = run_judge(tmp_path, 0.0, {2: 50}, 0.0, None, capsys)      # fm stays at 0 (not detected) with seed 2 below 100 relabelled episodes; pas detected
    assert rc == 0
    assert "not readable: label not exercised" in out and "seed(s) [2]" in out
    assert "**Reading (final rule decides)" not in out and "the label explains" not in out and "Reading: none" in out


def test_J1_a_detected_arm_stays_detected_and_the_flagged_seed_is_named(tmp_path, capsys):
    rc, out = run_judge(tmp_path, 100.0, {3: 10}, 0.0, None, capsys)
    assert rc == 0
    assert "detected (seed(s) [3] had < 100 relabelled episodes; the flagged seed(s) ARE among the moved seeds [1, 2, 3, 4, 5])" in out
    assert "**Reading (final rule decides)" in out


def test_J2_J3_meta_budget_and_host_are_checked_and_printed(tmp_path, capsys):
    make_tree(tmp_path / "fm", "fm", 100.0, meta_extra={"timesteps": 1000})
    make_tree(tmp_path / "pas", "pas", 0.0)
    assert J.main(["--fm-dir", str(tmp_path / "fm"), "--pas-dir", str(tmp_path / "pas")]) == 3
    capsys.readouterr()
    make_tree(tmp_path / "fm2", "fm", 100.0)
    for s in range(1, 6):
        (tmp_path / "fm2" / "runs" / f"fm_S3_ppo_x_s{s}" / "lf_host.json").write_text(json.dumps({"host": "host_A"}))
    go = tmp_path / "GO.json"; go.write_text(json.dumps({"kit": {"PREREG.md": "a403d808" + "0" * 56}}))
    rc = J.main(["--fm-dir", str(tmp_path / "fm2"), "--pas-dir", str(tmp_path / "pas"), "--fm-go", str(go)])
    out = capsys.readouterr().out
    assert rc == 0 and "s1 host_A 500" in out and "launched under PREREG a403d808" in out
