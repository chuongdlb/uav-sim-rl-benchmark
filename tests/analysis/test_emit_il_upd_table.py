"""r92 R3: emit_il_upd_table.py (update against data on IsaacLab S3).

Every reader test runs on a fake campaign tree and fake plans under tmp_path. The pins at the end read only the tracked table
analysis/inputs/tables/il_upd.json and the supplementary blocks."""
import hashlib
import json
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_il_upd_table as U  # noqa: E402


def payload(arm, s, value, **over):
    a = U.ARMS[arm]
    run = a["run"].format(s=s)
    ck = f"/fake/host/{a['tree']}/runs/{run}/" + (f"ckpt/{a['ckpt']}" if "point" in a else "final_model.zip")
    d = {"sim": "il", "scenario": "S3", "train_algo": "ppo", "eval_seed": 900, "n": 100, "episodes": 100, "spawn_jitter": 0.1,
         U.METRIC: value, "train_seed": s, "train_num_envs": a["num_envs"], "train_n_steps": a["n_steps"], "train_batch_size": U.BATCH,
         "train_timesteps": a["timesteps"], "ckpt": ck}
    d.update(over)
    return d


class Fake:
    def __init__(self, tmp_path):
        self.root = str(tmp_path / "camp")
        self.plans = str(tmp_path / "plans")
        os.makedirs(self.plans)
        self.write_plans()

    def write_plans(self, **arm_over):
        plans = {}
        for arm in U.ORDER:
            a = U.ARMS[arm]
            p = plans.setdefault(a["plan"], {"card": a["card"] if a["card"] is not None else 0,
                                             "pins": {"evaluator": {"sha256": U.EVALUATOR + "0" * 56}}, "runs": []})
            for s in U.SEEDS:
                r = {"name": a["run"].format(s=s), "num_envs": a["num_envs"], "n_steps": a["n_steps"], "batch_size": U.BATCH,
                     "timesteps": a["timesteps"], "seed": s, "scenario": "S3", "metric": U.METRIC, "grad_steps": U.updates(arm)[2]}
                if a["n_epochs"] != 10:
                    r["n_epochs"] = a["n_epochs"]
                r.update(arm_over.get(arm, {}))
                if r["name"] not in {x["name"] for x in p["runs"]}:
                    p["runs"].append(r)
        for f, p in plans.items():
            with open(os.path.join(self.plans, f), "w") as fh:
                json.dump(p, fh)

    def _write(self, tree, rel, d, job, verdict="OK", sha=None):
        p = os.path.join(self.root, tree, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        raw = json.dumps(d).encode()
        with open(p, "wb") as f:
            f.write(raw)
        with open(os.path.join(self.root, tree, "verdicts.jsonl"), "a") as f:
            f.write(json.dumps({"id": job, "verdict": verdict, "payload_sha256": sha or hashlib.sha256(raw).hexdigest()}) + "\n")

    def put(self, arm, s, value, stored=None, card=None, **over):
        a = U.ARMS[arm]
        run = a["run"].format(s=s)
        if "point" in a:
            self._write(a["tree"], f"eval_points/{run}.{a['point']}.json", payload(arm, s, value, **over), f"point_{a['point']}__{run}")
            self._write(a["stored"], f"eval_points/{run}.{a['point']}.json", payload(arm, s, value if stored is None else stored),
                        f"point_{a['point']}__{run}")
        else:
            self._write(a["tree"], f"eval_final/{run}.json", payload(arm, s, value, **over), f"final__{run}")
            with open(os.path.join(self.root, a["tree"], "verdicts.jsonl"), "a") as f:
                f.write(json.dumps({"id": f"train__{run}", "verdict": "OK", "card": a["card"] if card is None else card}) + "\n")

    def fill(self, vals=None):
        vals = vals or {"base5": [0, 0, 0, 100, 100, 0, 100, 0, 0, 92], "u1": [0] * 10, "u2": [100, 100, 0, 100, 0, 100, 100, 0, 99, 100],
                        "u3": [0, 0, 0, 100, 0, 0, 0, 0, 0, 0], "base10": [100] * 10}
        for arm, vs in vals.items():
            for s, v in zip(U.SEEDS, vs):
                self.put(arm, s, float(v))
        return self

    def build(self):
        return U.build(self.root, self.plans)


@pytest.fixture
def fake(tmp_path):
    return Fake(tmp_path)


def test_perm_test_is_exact_over_all_splits():
    diff, p = U.perm_test([100.0] * 10, [0.0] * 10)
    assert diff == 100.0 and p == pytest.approx(2 / math.comb(20, 10))
    assert U.perm_test([1.0, 2.0], [1.0, 2.0]) == (0.0, 1.0)
    diff, p = U.perm_test([100.0, 100.0, 0.0], [0.0, 0.0, 0.0])      # splits of {100, 100, 0 x 4} into 3 v 3: |d| >= 66.7 in 8 of 20
    assert p == pytest.approx(8 / 20)


def test_detection_needs_both_p_and_ten_points():
    assert U.detected(10.0, 0.049) and not U.detected(9.9, 0.001) and not U.detected(-50.0, 0.05)


def test_gradient_steps_of_each_group():
    assert U.updates("u1") == (5_000_000, 1221, 195_360)
    assert U.updates("u2") == (5_000_000, 611, 391_040)
    assert U.updates("u3") == (5_000_000, 611, 195_520)
    assert U.updates("base5") == (4_999_680, 610, 195_200)      # a checkpoint inside rollout 611 has completed 610 updates
    assert U.updates("base10") == (9_999_360, 1220, 390_400)


def test_a_full_fake_tree_builds_and_tests(fake):
    t = fake.fill().build()
    a = t["arms"]
    assert [a[k]["n_attain"] for k in t["order"]] == [4, 0, 7, 1, 10]
    assert a["u2"]["mean"] == pytest.approx(69.9) and a["base5"]["mean"] == pytest.approx(39.2)
    r = {(x["a"], x["b"]): x for x in t["tests"]}
    assert r[("u1", "base10")]["detected"] and r[("u1", "u2")]["detected"] and not r[("u2", "base5")]["detected"]
    assert not r[("u3", "u1")]["detected"] and r[("u3", "u1")]["p"] == 1.0
    assert all("stored" in a["base5"]["sources"][str(s)] for s in U.SEEDS)
    rows = U.rows_arms(t).splitlines()
    assert rows[1].startswith("Twice the rollouts & $128\\times32$ & 10 & 1{,}221 & 195{,}360 & 0.0 & 0/10 & none")
    assert rows[4].endswith("& 100.0 & 10/10 & all \\\\") and "4, 5, 7, 10" in rows[0]
    assert "$<0.0001$" in U.rows_tests(t)


def test_a_rescored_base_point_that_differs_from_the_stored_one_is_refused(fake):
    fake.fill()
    fake.put("base5", 3, 0.0, stored=100.0)          # the last verdict wins; the stored file is overwritten with 100
    with pytest.raises(U.Refuse, match="differs from the stored"):
        fake.build()


@pytest.mark.parametrize("over,match", [({"eval_seed": 901}, "evaluation seed"), ({"n": 50}, "n / episodes"), ({"spawn_jitter": 0.0}, "jitter"),
                                        ({"train_n_steps": 64}, "training fields"), ({"train_seed": 2}, "train seed"),
                                        ({U.METRIC: None}, "headline"), ({"ckpt": "/x/runs/other/final_model.zip"}, "checkpoint")])
def test_a_defective_payload_is_refused(fake, over, match):
    fake.fill()
    fake.put("u1", 1, 0.0, **over)
    with pytest.raises(U.Refuse, match=match):
        fake.build()


def test_a_payload_whose_verdict_carries_another_sha_is_refused(fake):
    fake.fill()
    fake._write("v6_fig4_upd", "eval_final/il_S3_ppo_u2_s4.json", payload("u2", 4, 100.0), "final__il_S3_ppo_u2_s4", sha="0" * 64)
    with pytest.raises(U.Refuse, match="sha256"):
        fake.build()


def test_a_run_trained_on_the_other_card_is_refused(fake):
    fake.fill()
    fake.put("u3", 2, 0.0, card=0)
    with pytest.raises(U.Refuse, match="card 1"):
        fake.build()


def test_a_missing_payload_is_refused(fake):
    fake.fill()
    os.remove(os.path.join(fake.root, "fig4_upd3", "eval_final", "il_S3_ppo_u3_s7.json"))
    with pytest.raises(U.Refuse, match="missing"):
        fake.build()


def test_a_plan_that_disagrees_with_the_groups_is_refused(fake):
    fake.fill()
    fake.write_plans(u2={"n_epochs": 10})
    with pytest.raises(U.Refuse, match="epochs"):
        fake.build()
    fake.write_plans(u1={"grad_steps": 1})
    with pytest.raises(U.Refuse, match="grad_steps"):
        fake.build()


# ---------------------------------------------------------------------------------------------- pins on the tracked table
def test_the_tracked_table_and_the_supplementary_blocks_agree():
    t = json.load(open(U.TABLE, encoding="utf-8"))
    supp = open(U.SUPP, encoding="utf-8").read()
    for name, fn in U.EMIT.items():
        assert U.block(supp, *U.BLOCKS[name])[0] == fn(t)
    assert t["evaluator"] == "fe932660" and len(t["tests"]) == 9
    assert all(t["arms"][a]["n"] == 10 for a in t["order"])
