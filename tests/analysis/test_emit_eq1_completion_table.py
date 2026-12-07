"""r92 R5: emit_eq1_completion_table.py (design completion of the S4-S8 runs trained before the task reward).

Reader tests run on a fake root under tmp_path (fake reference CSVs, fake payload tree). The pin at the end reads only the tracked
table analysis/inputs/tables/eq1_completion.json and the supplementary block."""
import csv
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_eq1_completion_table as Q  # noqa: E402


@pytest.fixture(autouse=True)
def _no_rotor_eq1(monkeypatch):
    # r16: the fake trees of these tests hold the reference rows only; the per-rotor Eq. 1 cells (ROTOR_EQ1_CELLS) read resultsV4 arms
    # that the fakes do not build, so they are switched off here and checked on the real tree by --check
    monkeypatch.setattr(Q, "ROTOR_EQ1_CELLS", set())
    monkeypatch.setattr(Q, "EQ1_ARM", {})                    # r17d: and the other Eq. 1 retrain arms

FIELDS = ["cell", "sim", "scenario", "algo", "seed", "metric", "value", "source"]


def cpu_payload(sim, sc, compl, reach=None, catch=None, nocontact=None):
    d = {"eval_seed": 900, "n": 100, "spawn_jitter": 0.1, "sim": sim, "scenario": sc, "completion_rate": compl,
         "completion_metric": Q.DESIGN_METRIC.get(sc, "all_checkpoints"), "reach_success_rate": reach, "catch_success_rate": catch}
    if nocontact is not None:
        d["completion_rate_nocontact"] = nocontact
    return d


def il_payload(sc, compl=None, reach=None, catch=None):
    return {"eval_seed": 900, "n": 100, "spawn_jitter": 0.1, "sim": "il", "scenario": sc, "completion_rate": compl,
            "reach_success_rate": reach, "catch_success_rate": catch}


class Fake:
    """Every row file of Q.SOURCES with all five stacks x two algorithms x seeds 1-5; payload values from self.value()."""

    def __init__(self, tmp_path):
        self.root = str(tmp_path / "root")
        os.makedirs(os.path.join(self.root, ".git"))
        self.over = {}

    def payload(self, key, sc, sim, al, rule, s):
        if (key, sc, sim, al, rule, s) in self.over:
            return self.over[(key, sc, sim, al, rule, s)]
        if sim == "il":
            return il_payload(sc, compl=None if sc in ("S5", "S8") else 0.0, reach=0.0, catch=0.0)
        if sc == "S8":
            return cpu_payload(sim, sc, 40.0, catch=40.0)
        return cpu_payload(sim, sc, 0.0, reach=100.0, catch=0.0, nocontact=0.0 if sim == "pas" and sc == "S7" else None)

    def metric(self, sc):
        return "catch_success_rate" if sc == "S8" else "reach_success_rate"

    def write(self):
        rows = {}
        for sc, key in Q.ROWS:
            for rule in Q.RULES:
                for sim in Q.SIMS:
                    for al in Q.ALGOS:
                        for s in Q.SEEDS:
                            d = self.payload(key, sc, sim, al, rule, s)
                            rel = os.path.join("payloads", key, rule, f"{sim}_{sc}_{al}_s{s}.json")
                            os.makedirs(os.path.dirname(os.path.join(self.root, rel)), exist_ok=True)
                            with open(os.path.join(self.root, rel), "w") as f:
                                json.dump(d, f)
                            m = "completion_rate" if key == "course7" else self.metric(sc)
                            rows.setdefault((key, rule), []).append({"cell": f"{sim}_{sc}_{al}", "sim": sim, "scenario": sc, "algo": al,
                                                                     "seed": s, "metric": m, "value": d.get(m), "source": rel})
        for (key, rule), rs in rows.items():
            p = os.path.join(self.root, Q.SOURCES[key], *(("v5rule",) if rule == "best" else ()), "per_seed.csv")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "a", newline="") as f:
                w = csv.DictWriter(f, FIELDS)
                if f.tell() == 0:
                    w.writeheader()
                w.writerows(rs)
        return self

    def build(self):
        return Q.build(self.root)


@pytest.fixture
def fake(tmp_path):
    return Fake(tmp_path)


def test_design_reads_the_predicate_or_a_zero_superset():
    assert Q.design("gpb", "S5", cpu_payload("gpb", "S5", 69.0)) == (69.0, "completion_rate")
    assert Q.design("pas", "S7", cpu_payload("pas", "S7", 100.0, nocontact=44.0)) == (44.0, "completion_rate_nocontact")
    assert Q.design("cf", "S7", cpu_payload("cf", "S7", 0.0)) == (0.0, "zero completion_rate")
    assert Q.design("cf", "S7", cpu_payload("cf", "S7", 63.0))[0] is None            # with contact 63: contact-free not known
    assert Q.design("il", "S5", il_payload("S5", reach=0.0)) == (0.0, "zero reach_success_rate")
    assert Q.design("il", "S5", il_payload("S5", reach=1.0))[0] is None
    assert Q.design("il", "S8", il_payload("S8", catch=12.0)) == (12.0, "catch_success_rate")
    assert Q.design("il", "S6", il_payload("S6", compl=0.0)) == (0.0, "zero completion_rate")


def test_a_payload_naming_another_predicate_is_refused():
    d = cpu_payload("gpb", "S6", 0.0)
    d["completion_metric"] = "all_gates"
    with pytest.raises(Q.Refuse, match="all_gates_no_collision"):
        Q.design("gpb", "S6", d)


def test_a_full_fake_tree_builds(fake):
    t = fake.write().build()
    assert len(t["cells"]) == len(Q.ROWS) * 2 * 5 * 2 and t["unresolved"] == []
    assert t["cells"]["harm578|S8|gpb|ppo|final"]["mean"] == 40.0
    assert t["reach_mean"]["harm46|S4|cf|ppo|final"] == 100.0
    rows = Q.rows_block(t).splitlines()
    assert rows[0] == "S4 & Eq.~1 & PPO & " + " & ".join(["0.0 / 0.0"] * 5) + " \\\\"


def test_a_cell_with_a_seed_that_cannot_be_resolved_prints_a_dash(fake):
    fake.over[("course7", "S7", "cf", "ppo", "final", 3)] = cpu_payload("cf", "S7", 100.0)
    t = fake.write().build()
    assert t["cells"]["course7|S7|cf|ppo|final"]["mean"] is None
    assert t["unresolved"] == ["course7|S7|cf|ppo|final: s3 completion_rate 100, design predicate not recorded"]
    line = next(r for r in Q.rows_block(t).splitlines() if r.startswith("S7 & course"))
    assert " & -- / 0.0 & " in line


def test_a_missing_payload_is_refused(fake):
    fake.write()
    os.remove(os.path.join(fake.root, "payloads", "harm46", "best", "fm_S6_td3_s2.json"))
    with pytest.raises(Q.Refuse, match="missing locally"):
        fake.build()


def test_a_row_that_disagrees_with_its_payload_is_refused(fake):
    fake.write()
    p = os.path.join(fake.root, "payloads", "harm578", "final", "pas_S8_ppo_s4.json")
    d = json.load(open(p))
    d["catch_success_rate"] = 41.0
    json.dump(d, open(p, "w"))
    with pytest.raises(Q.Refuse, match="differs from the row"):
        fake.build()


def test_a_payload_of_another_evaluation_seed_is_refused(fake):
    d = cpu_payload("gpb", "S4", 0.0, reach=100.0, catch=0.0)
    d["eval_seed"] = 901
    fake.over[("harm46", "S4", "gpb", "td3", "final", 1)] = d
    with pytest.raises(Q.Refuse, match="evaluation seed"):
        fake.write().build()


def test_the_tracked_table_and_the_supplementary_block_agree():
    t = json.load(open(Q.TABLE, encoding="utf-8"))
    assert Q.block(open(Q.SUPP, encoding="utf-8").read())[0] == Q.rows_block(t)
    assert all(c["mean"] is None for k, c in t["cells"].items() if any(u.startswith(k + ":") for u in t["unresolved"]))


def _put_overlay(fake, rule, sim, al, s, d):
    p = os.path.join(fake.root, "analysis", "inputs", "probes", "course_arm", "rescore_s7", "data", rule, f"{sim}_S7_{al}_s{s}.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(d, open(p, "w"))


def test_an_unresolved_seed_falls_back_to_a_matching_rescore(fake):
    src = cpu_payload("cf", "S7", 100.0)
    src["ckpt"] = "/fake/cf_S7_ppo_s3/final_model.zip"
    fake.over[("course7", "S7", "cf", "ppo", "final", 3)] = src
    fake.write()
    _put_overlay(fake, "final", "cf", "ppo", 3, dict(src, completion_rate_nocontact=31.0, wall_s=9.0))
    t = fake.build()
    c = t["cells"]["course7|S7|cf|ppo|final"]
    assert t["unresolved"] == [] and c["mean"] == pytest.approx(31.0 / 5) and c["source"] == "re-score overlay"
    assert c["seeds"]["3"]["overlay"].endswith("rescore_s7/data/final/cf_S7_ppo_s3.json")


@pytest.mark.parametrize("change,match", [({"ckpt": "/fake/other/final_model.zip"}, "re-scored"), ({"completion_rate": 99.0}, "shared fields")])
def test_a_rescore_that_does_not_match_the_source_is_refused(fake, change, match):
    src = cpu_payload("gpb", "S7", 100.0)
    src["ckpt"] = "/fake/gpb_S7_ppo_s4/final_model.zip"
    fake.over[("course7", "S7", "gpb", "ppo", "best", 4)] = src
    fake.write()
    _put_overlay(fake, "best", "gpb", "ppo", 4, dict(src, completion_rate_nocontact=72.0, **change))
    with pytest.raises(Q.Refuse, match=match):
        fake.build()
