"""r92 R7: emit_relabel5m_table.py (ProjectAirSim S3 TD3, kills relabeled as terminations, 5 M).

Reader tests run on a fake root under tmp_path (fake resultsV4 rows, fake score tree). The pin at the end reads only the tracked
table analysis/inputs/tables/relabel5m.json and the supplementary block."""
import csv
import hashlib
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_relabel5m_table as R  # noqa: E402

PATH = {"final": "final_model.zip", "best": "best_eval_model/best_model.zip", "rl5m": "ckpt/rl_5000000_steps.zip"}


def payload(name, s, v, **over):
    d = {"sim": "pas", "scenario": "S3", "algo": "td3", "reward_mode": "absclip", "eval_seed": 900, "spawn_jitter": 0.1, "episodes": 100,
         "n": 100, R.METRIC: v, "scorer": {"sha256": R.SCORER}, "contract": {"contract_hash": R.CONTRACT},
         "ckpt": f"/fake/run/pas_S3_td3_s{s}/{PATH[name]}"}
    d.update(over)
    return d


class Fake:
    def __init__(self, tmp_path, matrix=(0.0,) * 5):
        self.root = str(tmp_path / "root")
        os.makedirs(os.path.join(self.root, ".git"))
        for sub in ("", "v5rule"):
            p = os.path.join(self.root, "resultsV4", sub, "per_seed.csv")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", newline="") as f:
                w = csv.DictWriter(f, ["cell", "seed", "metric", "value"])
                w.writeheader()
                for s, v in zip(R.SEEDS, matrix):
                    w.writerow({"cell": "pas_S3_td3", "seed": s, "metric": R.METRIC, "value": v})
                w.writerow({"cell": "pas_S3_ppo", "seed": 1, "metric": R.METRIC, "value": 100.0})
        self.tree = os.path.join(self.root, R.TREE)

    def put(self, name, s, v, sha=None, **over):
        p = os.path.join(self.tree, "score", f"{name}_s{s}.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        raw = json.dumps(payload(name, s, v, **over)).encode()
        open(p, "wb").write(raw)
        with open(os.path.join(self.tree, "verdicts.jsonl"), "a") as f:
            f.write(json.dumps({"id": f"{name}_s{s}", "verdict": "OK", "payload_sha256": sha or hashlib.sha256(raw).hexdigest()}) + "\n")

    def fill(self, vals=(98.0, 93.0, 96.0, 94.0, 100.0)):
        for name in ("final", "best", "rl5m"):
            for s, v in zip(R.SEEDS, vals):
                self.put(name, s, v)
        return self

    def build(self):
        return R.build(self.root)


@pytest.fixture
def fake(tmp_path):
    return Fake(tmp_path)


def test_permutation_of_five_ceilings_against_five_zeros():
    diff, p = R.perm_test([100.0] * 5, [0.0] * 5)
    assert diff == 100.0 and p == pytest.approx(2 / 252)
    assert R.perm_test([50.0, 0, 0, 0, 0], [0.0] * 5)[1] == 1.0


def test_a_full_fake_tree(fake):
    t = fake.fill().build()
    c = t["checkpoints"]["final"]
    assert c["mean"] == pytest.approx(96.2) and c["detected"] and c["reliable"] and c["p"] == pytest.approx(2 / 252)
    assert R.rows_block(t).splitlines()[0] == "Final & 98 & 93 & 96 & 94 & 100 & 96.2 & 0.0 & $+96.2$ & 0.008 & yes \\\\"


def test_one_attaining_seed_is_attained_not_reliable_and_not_detected(fake):
    t = fake.fill((60.0, 0.0, 0.0, 0.0, 0.0)).build()
    c = t["checkpoints"]["best"]
    assert c["attained"] and not c["reliable"] and not c["detected"]


@pytest.mark.parametrize("over,match", [({"eval_seed": 901}, "eval_seed"), ({"scorer": {"sha256": "0"}}, "scorer"),
                                        ({"contract": {"contract_hash": "x"}}, "contract"), ({"algo": "ppo"}, "algo"),
                                        ({"ckpt": "/fake/run/pas_S3_td3_s2/final_model.zip"}, "checkpoint")])
def test_a_defective_payload_is_refused(fake, over, match):
    fake.fill()
    fake.put("final", 1, 98.0, **over)
    with pytest.raises(R.Refuse, match=match):
        fake.build()


def test_a_best_payload_that_is_not_the_best_eval_model_is_refused(fake):
    fake.fill()
    fake.put("best", 3, 100.0, ckpt="/fake/run/pas_S3_td3_s3/best_model.zip")
    with pytest.raises(R.Refuse, match="checkpoint"):
        fake.build()


def test_a_verdict_with_another_sha_is_refused(fake):
    fake.fill()
    fake.put("rl5m", 5, 100.0, sha="0" * 64)
    with pytest.raises(R.Refuse, match="sha256"):
        fake.build()


def test_stored_rows_with_another_metric_are_refused(tmp_path):
    f = Fake(tmp_path)
    p = os.path.join(f.root, "resultsV4", "per_seed.csv")
    text = open(p).read()
    open(p, "w").write(text.replace(f"pas_S3_td3,1,{R.METRIC}", "pas_S3_td3,1,reach_success_rate"))
    assert "reach_success_rate" in open(p).read()
    f.fill()
    with pytest.raises(R.Refuse, match="not five track_success_rate_gated rows"):
        f.build()


def test_the_tracked_table_and_the_supplementary_block_agree():
    t = json.load(open(R.TABLE, encoding="utf-8"))
    assert R.block(open(R.SUPP, encoding="utf-8").read())[0] == R.rows_block(t)
    assert t["order"] == ["final", "best", "rl5m"]
