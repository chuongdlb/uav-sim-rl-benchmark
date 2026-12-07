"""Tests for emit_recipe_table.py (Table 7 rows). Everything runs on small synthetic payload trees under tmp_path; the only
test that reads the real tree is column A against the worktree's supplement matrix block (skipped, loudly, if analysis/inputs/campaign
is not reachable)."""
import copy
import csv
import json
import os
import re
import shutil
import statistics
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_recipe_table as R  # noqa: E402

E = R.E
SCEN = R.SCEN
# full contract hashes of the eight IsaacLab cells (fold_v3._hash_ok matches by prefix)
HASH = {"S1": "c333949222059afd", "S2": "c674aab2183f16ca", "S3": "d49ef82cf8762ecf", "S4": "0b0acb1a3a5098b9",
        "S5": "c3c24df176d7011d", "S6": "010e2dd21b6d1cc7", "S7": "2f3d1660a997c069", "S8": "8d3ee729a7edc893"}
TASK = {v: k for k, v in R.IL_TASK.items()}
FRESH_ROOT = "/<home-A>/uav_vision/run/jobs"
VALS = [100.0, 90.0, 80.0, 70.0, 60.0]          # mean 80.0, sample std sqrt(250) = 15.8


# r15: the supplement's block renders columns A and B only (R.SHOWN); column C (20 M) is still built. The tests below exercise the
# rendering of all three columns, so they render "ABC"; test_the_block_renders_a_and_b_only checks the default.
@pytest.fixture(autouse=True)
def _render_all_three_columns(monkeypatch):
    monkeypatch.setattr(R, "SHOWN", "ABC")


def test_the_block_renders_a_and_b_only(tree, monkeypatch):
    monkeypatch.undo()
    assert R.SHOWN == "AB"
    t = do_build(tree)
    rows = R.render_rows(t).splitlines()
    assert len(rows) == 8 and all(r.count(" & ") == 2 for r in rows)
    assert r"\makecell[r]{30.0$\pm$15.8\\{\scriptsize 32.0}}" in rows[0] and r"\makecell[r]{80.0$\pm$15.8" not in rows[0]   # B shown, C not
    assert R.summary(t, False, "x")["cells"]["C_S1"]["final"]["n"] == 5                                      # C still built


def payload(sc, seed, rule, value, prefix, timesteps, envs=256, steps=16, hold_keys=True):
    d = {"task": TASK[sc], "ckpt": f"{FRESH_ROOT}/{prefix}_{sc}_s{seed}/" + ("final_model.zip" if rule == "final" else "ckpt/ppo_999_steps.zip"),
         "framework": "sb3", "algo": "ppo", "episodes": 100, "n": 100, "spawn_jitter": 0.1, "sim": "il", "scenario": sc,
         "eval_seed": 900, "train_algo": "ppo", "train_seed": int(seed), "train_num_envs": envs, "train_n_steps": steps,
         "train_timesteps": timesteps, "train_reward_mode": "course" if sc in R.COURSE_SC else "dnorm",
         "contract": {"protocol": "v6", "uav_root": "/<home-A>/uav_v6", "contract_hash": HASH[sc]},
         "reach_success_rate": 0.0, "track_success_rate_gated": 0.0, "completion_rate": 0.0, "catch_success_rate": 0.0}
    if sc in R.COURSE_SC:
        d["reward_mode"] = "course"
    if rule == "best":
        d["screened"] = [1]
        d["select_by"] = "reward"
    d[R.HEADLINE[sc]] = value
    return d


def task_payload(sc, seed, value, name, envs, steps, timesteps):
    """A task-reward arm payload (the stage final.json shape): what emit_v6_tables._row("task", ...) reads."""
    d = {"task": TASK[sc], "ckpt": f"/<home-A>/arms/{name}/il_{sc}_ppo_s{seed}/final_model.zip", "framework": "sb3", "algo": "ppo",
         "episodes": 100, "n": 100, "spawn_jitter": 0.1, "sim": "il", "scenario": sc, "eval_seed": 900, "train_algo": "ppo",
         "train_seed": int(seed), "train_num_envs": envs, "train_n_steps": steps, "train_timesteps": timesteps,
         "reward_mode": "task", "train_reward_mode": "task", "course_params": dict(E.TASK_PARAMS),
         "contract": {"protocol": "v6", "uav_root": "/<home-A>/uav_v6", "contract_hash": HASH[sc]},
         "task_completion_rate": value, "reach_success_rate": value + 1.0, "catch_success_rate": value,
         "completion_rate": 0.0, "completion_rate_nocontact": 0.0, "contact_any_rate": 0.0,
         "progress_mean": 0.5, "progress_ge1_rate": 50.0}
    return d


def put(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w"))


def fresh_tree(root, prefix, scenarios, timesteps, seeds=range(1, 6), values=None):
    """Write {prefix}_{S}_s{seed}_{F,B}.json for the scenarios; value of seed k is VALS[k-1] (best: +1)."""
    for sc in scenarios:
        for s in seeds:
            for rule, tag in (("final", "F"), ("best", "B")):
                v = (values or VALS)[s - 1] + (1.0 if rule == "best" else 0.0)
                put(os.path.join(root, f"{prefix}_{sc}_s{s}_{tag}.json"), payload(sc, s, rule, v, prefix, timesteps))


def arm_tree(arm_dir, data_root, with_best=True, vals=(10.0, 20.0, 30.0, 40.0, 50.0)):
    """The arm's per_seed.csv (+ v5rule) for S1/S2/S3/S5/S8 with payloads under data_root/results/arm/."""
    fields = ["cell", "sim", "scenario", "algo", "seed", "metric", "value", "protocol", "contract_hash", "uav_root", "reward_mode",
              "spawn_jitter", "episodes", "eval_seed", "arm", "ckpt_rule", "chosen_ckpt", "train_num_envs", "train_n_steps",
              "train_rollout", "train_reward_mode", "source"]
    for rule, sub in (("final", ""), ("best", "v5rule")):
        if rule == "best" and not with_best:
            continue
        rows = []
        for sc in R.ARM_SC:
            for s in range(1, 6):
                v = vals[s - 1] + (2.0 if rule == "best" else 0.0)
                rel = f"results/arm/{rule}/il_{sc}_ppo_s{s}.json"
                d = payload(sc, s, rule, v, "pilot", 5_000_000)
                d["ckpt"] = f"/<home-A>/pilot/il_{sc}_ppo_s{s}/" + ("final_model.zip" if rule == "final" else "ckpt/x.zip")
                d.pop("eval_seed")               # the arm predates eval_seed
                put(os.path.join(data_root, rel), d)
                rows.append({"cell": f"il_{sc}_ppo", "sim": "il", "scenario": sc, "algo": "ppo", "seed": s,
                             "metric": R.HEADLINE[sc], "value": v, "protocol": "v6", "contract_hash": HASH[sc],
                             "uav_root": "/<home-A>/uav_v6", "reward_mode": "absclip" if sc in ("S3", "S8") else "dnorm",
                             "spawn_jitter": 0.1, "episodes": 100, "eval_seed": "", "arm": R.ARM_NAME,
                             "ckpt_rule": "final_model" if rule == "final" else "v5rule_screen", "chosen_ckpt": "x.zip",
                             "train_num_envs": 256, "train_n_steps": 16, "train_rollout": 4096,
                             "train_reward_mode": "absclip" if sc in ("S3", "S8") else "dnorm", "source": rel})
        os.makedirs(os.path.join(arm_dir, sub), exist_ok=True)
        with open(os.path.join(arm_dir, sub, "per_seed.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)


TASK_FIELDS = ["cell", "sim", "scenario", "algo", "seed", "metric", "value", "protocol", "contract_hash", "uav_root", "reward_mode",
               "spawn_jitter", "episodes", "eval_seed", "arm", "ckpt_rule", "chosen_ckpt", "train_num_envs", "train_n_steps",
               "train_rollout", "train_reward_mode", "source"]


def task_arm_tree(arm_dir, data_root, col, vals=(5.0, 15.0, 25.0, 35.0, 45.0), best_plus=3.0):
    """resultsV4/arms/task_il_ppo_256x16[_20m] stand-in: per_seed.csv and v5rule/per_seed.csv for S5/S7/S8 with task payloads."""
    name = "task_il_ppo_256x16" + ("_20m" if col == "C" else "")
    ts = 5_000_000 if col == "B" else 20_000_000
    for rule, sub in (("final", ""), ("best", "v5rule")):
        rows = []
        for sc in R.TASK_SC:
            for s in range(1, 6):
                v = vals[s - 1] + (best_plus if rule == "best" else 0.0)
                rel = f"results/{name}/{rule}/il_{sc}_ppo_s{s}.json"
                put(os.path.join(data_root, rel), task_payload(sc, s, v, name, 256, 16, ts))
                rows.append({"cell": f"il_{sc}_ppo", "sim": "il", "scenario": sc, "algo": "ppo", "seed": s,
                             "metric": R.TASK_HEADLINE, "value": v, "protocol": "v6", "contract_hash": HASH[sc],
                             "uav_root": "/<home-A>/uav_v6", "reward_mode": "task", "spawn_jitter": 0.1, "episodes": 100,
                             "eval_seed": 900, "arm": name, "ckpt_rule": "final_model" if rule == "final" else "v5rule_screen",
                             "chosen_ckpt": "x.zip", "train_num_envs": 256, "train_n_steps": 16, "train_rollout": 4096,
                             "train_reward_mode": "task", "source": rel})
        os.makedirs(os.path.join(arm_dir, sub), exist_ok=True)
        with open(os.path.join(arm_dir, sub, "per_seed.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, TASK_FIELDS)
            w.writeheader()
            w.writerows(rows)


def fake_a(_root):
    return {(sc, rule): {str(s): (float(s) * 2, f"fake/{sc}_{s}.json") for s in range(1, 6)} for sc in SCEN for rule in R.RULES}


@pytest.fixture
def tree(tmp_path):
    t = tmp_path
    arm_tree(str(t / "arm"), str(t / "data"))
    task_arm_tree(str(t / "task_b"), str(t / "data"), "B")
    task_arm_tree(str(t / "task_c"), str(t / "data"), "C", vals=(25.0, 35.0, 45.0, 55.0, 65.0))
    fresh_tree(str(t / "c256"), "c256", R.COURSE_SC, 5_000_000)
    fresh_tree(str(t / "u"), "u", R.FRESH_C_SC, 20_000_000)
    return t


def do_build(t, **kw):
    b256_dir = kw.pop("b256_dir", str(t / "no_b256"))        # absent by default: the arm CSV path, as before the b256 payloads
    return R.build(data_root=str(t / "data"), arm_dir=str(t / "arm"), c256_dir=str(t / "c256"), u_dir=str(t / "u"),
                   column_a=fake_a, b256_dir=b256_dir, task_b_dir=str(t / "task_b"), task_c_dir=str(t / "task_c"), **kw)


def mutate(path, fn):
    d = json.load(open(path))
    fn(d)
    json.dump(d, open(path, "w"))


def sd(xs):
    return statistics.stdev(xs)


# ---------------------------------------------------------------------------------------------- positive controls
def test_positive_five_seeds_mean_and_sample_std(tree):
    t = do_build(tree)
    assert not t.partial and not t.warnings
    rows = R.render_rows(t).splitlines()
    assert len(rows) == 8
    xs = VALS
    assert (statistics.mean(xs), sd(xs)) == (80.0, pytest.approx(15.811388, abs=1e-5))
    # column C, S1: final 80.0 +- 15.8, best (every seed +1) 81.0 +- 15.8
    assert r"\makecell[r]{80.0$\pm$15.8\\{\scriptsize 81.0}}" in rows[0]
    # column B, S1 from the arm: final 10..50 -> 30.0 +- 15.8, best +2 -> 32.0 +- 15.8
    assert r"\makecell[r]{30.0$\pm$15.8\\{\scriptsize 32.0}}" in rows[0]
    # column B, S4 from the c256 payloads, same values as C's synthetic ones
    assert r"\makecell[r]{80.0$\pm$15.8\\{\scriptsize 81.0}}" in rows[3]
    # column A (fake: seed*2 = 2..10 -> 6.0 +- 3.2), identical for final and best
    assert r"\makecell[r]{6.0$\pm$3.2\\{\scriptsize 6.0}}" in rows[0]
    assert rows[0].startswith(E.MATRIX_LABEL["S1"]) and rows[7].startswith(E.MATRIX_LABEL["S8"])
    assert all(r.endswith(r" \\") and r.count(" & ") == 3 for r in rows)
    assert "textbf" not in "".join(rows)
    # r73g: S5/S7/S8 of B and C come from the task arms: B 5..45 -> 25.0 +- 15.8 (best +3), C 25..65 -> 45.0 +- 15.8 (best +3)
    for i in (4, 6, 7):
        assert r"\makecell[r]{25.0$\pm$15.8\\{\scriptsize 28.0}}" in rows[i] and r"\makecell[r]{45.0$\pm$15.8\\{\scriptsize 48.0}}" in rows[i]
    assert rows[4].startswith(E._matrix_label({"t": {"kind": "task"}}, "S5")) and "(completion" in rows[4]


def test_headline_key_per_scenario(tree):
    """Each scenario reads its own key: poison every other key and the cell is unchanged."""
    for sc in R.FRESH_C_SC:
        for s in range(1, 6):
            for tag in "FB":
                mutate(str(tree / "u" / f"u_{sc}_s{s}_{tag}.json"),
                       lambda d, sc=sc: [d.__setitem__(k, -7.0) for k in ("reach_success_rate", "track_success_rate_gated",
                                                                         "completion_rate", "catch_success_rate",
                                                                         "completion_rate_nocontact") if k != R.HEADLINE[sc]])
    # the task arms read task_completion_rate only: poison every other key of their payloads too
    for col, d in (("B", "task_b"), ("C", "task_c")):
        name = "task_il_ppo_256x16" + ("_20m" if col == "C" else "")
        for sc in R.TASK_SC:
            for s in range(1, 6):
                for rule in ("final", "best"):
                    mutate(str(tree / "data" / "results" / name / rule / f"il_{sc}_ppo_s{s}.json"),
                           lambda x: x.__setitem__("completion_rate", -7.0))
    rows = R.render_rows(do_build(tree)).splitlines()
    for i, sc in enumerate(SCEN):
        assert (r"\makecell[r]{80.0$\pm$15.8" in rows[i]) == (sc in R.FRESH_C_SC)
        assert (r"\makecell[r]{45.0$\pm$15.8" in rows[i]) == (sc in R.TASK_SC)


def test_summary_has_every_value_n_and_source(tree):
    t = do_build(tree)
    S = R.summary(t, False, str(tree / "data"))
    assert len(S["cells"]) == 24
    c = S["cells"]["C_S6"]["final"]
    assert c["n"] == 5 and c["per_seed"] == {str(s): VALS[s - 1] for s in range(1, 6)}
    assert c["source"]["3"].endswith("u_S6_s3_F.json")
    assert S["cells"]["B_S1"]["best"]["source"]["2"] == "results/arm/best/il_S1_ppo_s2.json"
    assert S["cells"]["A_S2"]["final"]["source"]["4"] == "fake/S2_4.json"
    assert c["sd"] == pytest.approx(15.811388, abs=1e-5)


# ---------------------------------------------------------------------------------------------- payload refusals (C and B)
def _refuses(tree, col, sc, tag, fn, match):
    d = {"C": "u", "B": "c256"}[col]
    mutate(str(tree / d / f"{d}_{sc}_s2_{tag}.json"), fn)
    with pytest.raises(R.Refuse, match=match):
        do_build(tree)


CASES = [
    ("error key", "S1", "F", lambda d: d.__setitem__("error", "eval crashed"), "error"),
    ("course S4 not course", "S4", "F", lambda d: d.__setitem__("reward_mode", "dnorm"), "needs the course reward"),
    ("course S6 reward missing", "S6", "B", lambda d: d.pop("reward_mode"), "needs the course reward"),
    ("course S4 train reward", "S4", "F", lambda d: d.__setitem__("train_reward_mode", "dnorm"), "needs the course reward"),
    ("harmonized S1 on course", "S1", "F", lambda d: d.__setitem__("reward_mode", "course"), "course reward"),
    ("harmonized S1 train course", "S1", "B", lambda d: d.__setitem__("train_reward_mode", "course"), "course reward"),
    ("harmonized S3 on course", "S3", "F", lambda d: d.__setitem__("reward_mode", "course"), "course reward"),
    ("harmonized S2 on course", "S2", "F", lambda d: d.__setitem__("reward_mode", "course"), "course reward"),
    ("ckpt of another unit", "S1", "F", lambda d: d.__setitem__("ckpt", f"{FRESH_ROOT}/u_S1_s3/final_model.zip"), "selection run"),
    ("selection-run ckpt", "S3", "B", lambda d: d.__setitem__("ckpt", "/<home-A>/v6_pilot_d/il_S3_ppo_s2/final_model.zip"),
     "selection run"),
    ("ckpt of the other column", "S2", "F", lambda d: d.__setitem__("ckpt", f"{FRESH_ROOT}/c256_S2_s2/final_model.zip"), "selection run"),
    ("train_num_envs", "S1", "F", lambda d: d.__setitem__("train_num_envs", 2048), "train_num_envs"),
    ("train_n_steps", "S3", "B", lambda d: d.__setitem__("train_n_steps", 64), "train_n_steps"),
    ("train_timesteps 5M in C", "S3", "F", lambda d: d.__setitem__("train_timesteps", 5_000_000), "train_timesteps"),
    ("scenario field", "S1", "F", lambda d: d.__setitem__("scenario", "S2"), "payload says"),
    ("scenario via task", "S4", "F", lambda d: (d.pop("scenario"), d.__setitem__("task", TASK["S6"])), "payload says"),
    ("scenario absent", "S4", "F", lambda d: (d.pop("scenario"), d.pop("task")), "payload says"),
    ("train_seed", "S2", "B", lambda d: d.__setitem__("train_seed", 3), "train_seed"),
    ("S6 key absent", "S6", "F", lambda d: d.pop("completion_rate"), "no headline key completion_rate"),
    ("S1 key absent", "S1", "B", lambda d: d.pop("reach_success_rate"), "no headline key"),
    ("final rule on a periodic ckpt", "S1", "F", lambda d: d.__setitem__("ckpt", f"{FRESH_ROOT}/u_S1_s2/ckpt/ppo_9_steps.zip"),
     "checkpoint rule"),
    ("best rule unscreened", "S1", "B", lambda d: (d.pop("screened"), d.pop("select_by")), "checkpoint rule"),
    ("jitter", "S2", "F", lambda d: d.__setitem__("spawn_jitter", 0.0), "jitter"),
    ("episodes", "S2", "F", lambda d: (d.__setitem__("episodes", 20), d.__setitem__("n", 20)), "jitter/episodes"),
    ("eval seed", "S2", "F", lambda d: d.__setitem__("eval_seed", 901), "eval_seed"),
    ("contract hash", "S3", "F", lambda d: d["contract"].__setitem__("contract_hash", "deadbeefdeadbeef"), "plant"),
    ("protocol", "S3", "F", lambda d: d["contract"].__setitem__("protocol", "v5"), "protocol"),
    ("uav_root", "S3", "F", lambda d: d["contract"].__setitem__("uav_root", "/<home-A>/uav_v5"), "uav_root"),
    ("wrong algo", "S3", "F", lambda d: d.__setitem__("algo", "td3"), "algo"),
]


@pytest.mark.parametrize("name,sc,tag,fn,match", CASES, ids=[c[0] for c in CASES])
def test_column_c_payload_refusal(tree, name, sc, tag, fn, match):
    _refuses(tree, "C", sc, tag, fn, match)


B_CASES = [c for c in CASES if c[1] in R.COURSE_SC]


@pytest.mark.parametrize("name,sc,tag,fn,match", B_CASES, ids=[c[0] for c in B_CASES])
def test_column_b_fresh_payload_refusal(tree, name, sc, tag, fn, match):
    if "column" in name or "timesteps" in name:
        pytest.skip("C-specific mutation")
    d = "c256"
    # the C-side mutations name u_*; retarget them at the c256 unit of the same scenario
    def fn_b(x):
        fn(x)
        if "ckpt" in x and "/u_" in x["ckpt"]:
            x["ckpt"] = x["ckpt"].replace("/u_", "/c256_")
    mutate(str(tree / d / f"{d}_{sc}_s2_{tag}.json"), fn_b)
    with pytest.raises(R.Refuse):
        do_build(tree)


def test_column_b_ckpt_of_selection_run_refuses(tree):
    mutate(str(tree / "c256" / "c256_S4_s2_F.json"), lambda d: d.__setitem__("ckpt", "/<home-A>/v6_stage9/il_S4_ppo_s2/final_model.zip"))
    with pytest.raises(R.Refuse, match="selection run"):
        do_build(tree)


def test_column_b_wrong_shape_and_course_reward_refuse(tree):
    mutate(str(tree / "c256" / "c256_S6_s1_B.json"), lambda d: d.__setitem__("train_num_envs", 128))
    with pytest.raises(R.Refuse, match="train_num_envs"):
        do_build(tree)


def test_missing_headline_key_message_names_the_key_that_exists(tree):
    def fn(d):
        d.pop("completion_rate")
        d["completion_rate_nocontact"] = 55.0
    mutate(str(tree / "u" / "u_S6_s1_F.json"), fn)
    with pytest.raises(R.Refuse) as e:
        do_build(tree)
    assert "no headline key completion_rate" in str(e.value) and "['completion_rate_nocontact']" in str(e.value)
    assert "not falling back" in str(e.value)


def test_old_reward_units_on_disk_are_not_read(tree):
    """r73g: u_S5/S7/S8, c256_S7 stay on disk (resultsV3-era payloads on the old reward) and are neither read, refused nor warned."""
    for sc in R.TASK_SC:
        fresh_tree(str(tree / "u"), "u", [sc], 20_000_000) if False else None
        put(str(tree / "u" / f"u_{sc}_s1_F.json"), {"error": "an old-reward payload that must never be opened"})
    put(str(tree / "c256" / "c256_S7_s1_F.json"), {"error": "an old-reward payload that must never be opened"})
    t = do_build(tree)
    assert not t.warnings and not t.partial


def test_task_arm_s5_s7_s8_values_and_sources(tree):
    t = do_build(tree)
    S = R.summary(t, False, str(tree / "data"))
    c = S["cells"]["B_S7"]["final"]
    assert c["per_seed"] == {str(s): 5.0 + 10 * (s - 1) for s in range(1, 6)} and c["n"] == 5
    assert c["source"]["2"] == "results/task_il_ppo_256x16/final/il_S7_ppo_s2.json"
    assert S["cells"]["C_S8"]["best"]["source"]["5"] == "results/task_il_ppo_256x16_20m/best/il_S8_ppo_s5.json"
    assert S["cells"]["C_S8"]["best"]["per_seed"]["5"] == 68.0


def test_seed_outside_range_refuses(tree):
    shutil.copy(tree / "u" / "u_S1_s1_F.json", tree / "u" / "u_S1_s6_F.json")
    with pytest.raises(R.Refuse, match="seed 6 outside 1-5"):
        do_build(tree)


# ---------------------------------------------------------------------------------------------- the arm
def _arm_rows(arm_dir, sub=""):
    p = os.path.join(arm_dir, sub, "per_seed.csv")
    return p, list(csv.DictReader(open(p)))


def _write_rows(p, rows):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.mark.parametrize("field,value,match", [
    ("contract_hash", "0123456789abcdef", "plant"),
    ("protocol", "v5", "protocol"),
    ("train_num_envs", "2048", "training shape"),
    ("reward_mode", "course", "course reward"),
    ("uav_root", "/<home-A>/uav_v5", "uav_root"),
    ("spawn_jitter", "0.0", "jitter"),
    ("eval_seed", "901", "eval_seed"),
    ("ckpt_rule", "v5rule_screen", "ckpt_rule"),
    ("value", "11.0", "CSV value"),
    ("metric", "completion_rate", "metric"),
    ("arm", "il_ppo_128x64", "arm"),
])
def test_arm_row_refusals(tree, field, value, match):
    p, rows = _arm_rows(str(tree / "arm"))
    rows[3][field] = value
    _write_rows(p, rows)
    with pytest.raises(R.Refuse, match=match):
        do_build(tree)


def test_arm_needs_exactly_five_seeds(tree):
    p, rows = _arm_rows(str(tree / "arm"))
    _write_rows(p, [r for r in rows if not (r["scenario"] == "S2" and r["seed"] == "5")])
    with pytest.raises(R.Refuse, match=r"il_S2_ppo \(final\): seeds \['1', '2', '3', '4'\]"):
        do_build(tree)


def test_arm_duplicate_seed_refuses(tree):
    p, rows = _arm_rows(str(tree / "arm"))
    rows.append(copy.deepcopy(rows[0]))
    _write_rows(p, rows)
    with pytest.raises(R.Refuse, match="duplicate seed"):
        do_build(tree)


def test_arm_payload_on_the_course_reward_refuses(tree):
    mutate(str(tree / "data" / "results/arm/final/il_S1_ppo_s1.json"), lambda d: d.__setitem__("reward_mode", "course"))
    with pytest.raises(R.Refuse, match="course reward"):
        do_build(tree)


def test_arm_payload_missing_refuses(tree):
    os.remove(tree / "data" / "results/arm/final/il_S2_ppo_s2.json")
    with pytest.raises(R.Refuse, match="payload missing"):
        do_build(tree)


def test_arm_s4_s6_s7_rows_are_ignored(tree):
    """The arm's S4/S6/S7 rows are harmonized-reward; column B must not read them (c256 supplies the course cells)."""
    p, rows = _arm_rows(str(tree / "arm"))
    extra = copy.deepcopy(rows[0])
    extra.update(scenario="S4", cell="il_S4_ppo", metric="reach_success_rate", value="1.0", source="results/none.json")
    _write_rows(p, rows + [extra])
    t = do_build(tree)
    assert r"\makecell[r]{80.0$\pm$15.8" in R.render_rows(t).splitlines()[3]


# ---------------------------------------------------------------------------------------------- missing data policy
def test_column_c_partial_refuses_by_default_and_lists_missing_units(tree):
    os.remove(tree / "u" / "u_S3_s4_F.json")
    os.remove(tree / "u" / "u_S6_s5_B.json")
    with pytest.raises(R.Refuse) as e:
        do_build(tree)
    msg = str(e.value)
    assert "2 unit(s) missing" in msg and "u_S3_s4_F" in msg and "u_S6_s5_B" in msg and "--allow-partial" in msg


def test_column_c_allow_partial_renders_and_reports_n(tree):
    for s in (4, 5):
        os.remove(tree / "u" / f"u_S1_s{s}_F.json")
    t = do_build(tree, allow_partial=True)
    assert t.partial
    row = R.render_rows(t, True).splitlines()[0]
    # three seeds 100, 90, 80 -> 90.0 +- 10.0 ; best still has five
    assert r"\makecell[r]{90.0$\pm$10.0\\{\scriptsize 81.0}}" in row
    S = R.summary(t, True, "x")
    assert S["cells"]["C_S1"]["final"]["n"] == 3 and S["cells"]["C_S1"]["best"]["n"] == 5
    assert "u_S1_s4_F" in S["missing"]["C"]
    assert any("C S1 final: 3/5" in w for w in t.warnings)


def test_column_c_empty_directory_refuses_without_partial_and_dashes_with_it(tree):
    shutil.rmtree(tree / "u")
    os.makedirs(tree / "u")
    with pytest.raises(R.Refuse, match="50 unit"):               # S1/S2/S3/S4/S6 x 5 seeds x 2 rules; the task arm's S5/S7/S8 are present
        do_build(tree)
    t = do_build(tree, allow_partial=True)
    rows = R.render_rows(t, True).splitlines()
    assert all(r.count(r"\makecell[r]{--\\{\scriptsize --}}") == (sc in R.FRESH_C_SC) for r, sc in zip(rows, SCEN))


def test_column_b_missing_course_scenario_renders_dash_and_warns(tree, capsys):
    for s in range(1, 6):
        for tag in "FB":
            os.remove(tree / "c256" / f"c256_S6_s{s}_{tag}.json")
    t = do_build(tree)                          # no refusal
    row = R.render_rows(t).splitlines()[5]
    assert row.startswith(E.MATRIX_LABEL["S6"]) and r"\makecell[r]{--\\{\scriptsize --}}" in row and "c256_S6_s1_F" in t.missing["B"]
    assert any("B S6 final: 0/5 seeds" in w for w in t.warnings)


def test_column_b_empty_c256_directory_never_silent(tree, capsys):
    shutil.rmtree(tree / "c256")
    t = do_build(tree)
    rows = R.render_rows(t).splitlines()
    assert all(r"\makecell[r]{--\\{\scriptsize --}}" in rows[i] for i in (3, 5))
    assert len([w for w in t.warnings if w.startswith("B S")]) == 4
    assert any("does not exist" in w for w in t.warnings)


def test_column_b_missing_v5rule_dashes_the_best_half_only(tree):
    shutil.rmtree(tree / "arm" / "v5rule")
    t = do_build(tree)
    row = R.render_rows(t).splitlines()[0]
    assert r"\makecell[r]{30.0$\pm$15.8\\{\scriptsize --}}" in row
    assert any("v5rule/per_seed.csv does not exist" in w for w in t.warnings)
    assert t.missing["B"] and t.missing["B"][0].startswith("arm/best")


def test_column_b_partial_course_cell_needs_allow_partial(tree):
    os.remove(tree / "c256" / "c256_S4_s5_F.json")
    t = do_build(tree)
    assert r"\makecell[r]{--\\{\scriptsize 81.0}}" in R.render_rows(t).splitlines()[3]
    t2 = do_build(tree, allow_partial=True)
    assert r"\makecell[r]{85.0$\pm$12.9\\{\scriptsize 81.0}}" in R.render_rows(t2, True).splitlines()[3]


# ---------------------------------------------------------------------------------------------- CLI: out / check / paste
MAIN_TEX = "preamble\n%% V6_RECIPE_BEGIN (stale)\nOLD ROW\n%% V6_RECIPE_END\npostamble\n"


def cli(tree, *extra):
    b256 = [] if "--b256-dir" in extra else ["--b256-dir", str(tree / "no_b256")]      # never the real payloads
    return R.main(["--data-root", str(tree / "data"), "--arm-dir", str(tree / "arm"), "--c256-dir", str(tree / "c256"),
                   "--u-dir", str(tree / "u"), "--task-b-dir", str(tree / "task_b"), "--task-c-dir", str(tree / "task_c"),
                   *b256, *extra], column_a=fake_a)


def test_out_writes_rows_between_markers_and_summary_beside_it(tree, capsys):
    out = tree / "tables" / "recipe_rows.tex"
    assert cli(tree, "--out", str(out)) == 0
    text = out.read_text()
    lines = text.splitlines()
    assert lines[0].startswith("%% V6_RECIPE_BEGIN") and lines[-1] == "%% V6_RECIPE_END" and len(lines) == 10
    S = json.load(open(tree / "tables" / "recipe_summary.json"))
    assert S["cells"]["C_S1"]["final"]["per_seed"]["1"] == 100.0 and not S["partial"]
    printed = capsys.readouterr().out
    assert "n S1  A 5/5   B 5/5   C 5/5" in printed and printed.count("\nn S") + printed.startswith("n S") == 8


def test_cli_refuses_partial_without_flag_and_writes_nothing(tree, capsys):
    os.remove(tree / "u" / "u_S2_s2_F.json")
    out = tree / "tables" / "recipe_rows.tex"
    assert cli(tree, "--out", str(out)) == 1
    assert not out.exists() and "u_S2_s2_F" in capsys.readouterr().out


def test_check_ok_and_difference_exit_codes(tree, capsys):
    out = tree / "tables" / "recipe_rows.tex"
    cli(tree, "--out", str(out))
    main = tree / "main.tex"
    main.write_text("a\n" + out.read_text() + "b\n")
    assert cli(tree, "--check", str(main)) == 0
    main.write_text(main.read_text().replace("80.0$\\pm$15.8", "80.1$\\pm$15.8", 1))
    capsys.readouterr()
    assert cli(tree, "--check", str(main)) == 1
    msg = capsys.readouterr().out
    assert "differs" in msg and "80.1" in msg and "80.0" in msg
    main.write_text("no markers here\n")
    assert cli(tree, "--check", str(main)) == 1


def test_paste_replaces_only_the_block_in_a_copy(tree):
    main = tree / "main_copy.tex"
    main.write_text(MAIN_TEX)
    assert cli(tree, "--paste", str(main)) == 0
    new = main.read_text()
    assert new.startswith("preamble\n%% V6_RECIPE_BEGIN") and new.endswith("%% V6_RECIPE_END\npostamble\n")
    assert "OLD ROW" not in new and new.count("\\makecell") == 8 * 4          # per row: the two-line label and the three column cells
    assert cli(tree, "--check", str(main)) == 0


def test_paste_refuses_partial_or_dashed_block_and_missing_markers(tree):
    main = tree / "main_copy.tex"
    main.write_text(MAIN_TEX)
    shutil.rmtree(tree / "arm" / "v5rule")                  # B best half missing
    assert cli(tree, "--paste", str(main)) == 1
    assert main.read_text() == MAIN_TEX
    os.remove(tree / "u" / "u_S1_s5_F.json")
    assert cli(tree, "--paste", str(main), "--allow-partial") == 1
    assert main.read_text() == MAIN_TEX
    nomark = tree / "nomark.tex"
    nomark.write_text("nothing\n")
    arm_tree(str(tree / "arm"), str(tree / "data"))
    fresh_tree(str(tree / "u"), "u", R.FRESH_C_SC, 20_000_000)
    assert cli(tree, "--paste", str(nomark)) == 1 and nomark.read_text() == "nothing\n"


def test_default_runs_leave_the_worktree_main_tex_untouched(tree):
    main = os.path.join(E.ROOT, "opendiscovery_ai", "main.tex")
    before = open(main, "rb").read()
    assert cli(tree, "--out", str(tree / "t" / "recipe_rows.tex")) == 0
    assert cli(tree, "--check", main) == 1                  # markers absent in the real file: reports, never writes
    assert open(main, "rb").read() == before


# ---------------------------------------------------------------------------------------------- column A against the matrix emit
def _matrix_il_ppo_cells(C):
    """The IsaacLab PPO cell of every row of emit_v6_tables.emit_matrix(C) (Table 5 / the supplement's matrix block), by row label."""
    out = {}
    for line in E.emit_matrix(C).splitlines():
        if "& PPO &" not in line:
            continue
        label = line.split("&", 1)[0].strip()
        cells = re.findall(r"\\makecell\[r\]\{(.*?)\}(?= &| \\\\)", line)
        assert len(cells) == 5, line
        out[label] = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cells[3])      # stacks: gpb, cf, fm, IsaacLab, pas
    return out


def test_column_a_equals_the_script_recipe_isaaclab_ppo_cells_cell_for_cell():
    """Column A is IsaacLab PPO under its script recipe at 128 x 64. Until M1 (2026-11-14) these runs were the matrix's IsaacLab PPO
    column; since M1 the matrix column is the shared-recipe control and the matrix emitter keeps the script-recipe runs as
    script_cells(). Column A must equal those cells seed for seed and as rendered, and must no longer equal the matrix column."""
    data_root = R.find_data_root()
    if not os.path.isdir(os.path.join(data_root, "results", "campaign")):
        pytest.skip(f"analysis/inputs/campaign not reachable from {data_root}; column A needs the stored payloads")
    D = E.load(E.default_sources(E.ROOT), root=data_root)
    C = E.cells(D)
    assert any(c.get("kind") == "task" for c in C.values())
    script = E.script_cells(D)
    assert sorted(script) == [f"il_{sc}_ppo" for sc in SCEN]
    matrix = _matrix_il_ppo_cells(C)
    assert len(matrix) == 8
    t = R.Table()
    a = R.scan_column_a(data_root)
    for sc in SCEN:
        t.cells[("A", sc)] = {rule: a[(sc, rule)] for rule in R.RULES}
    differs = 0
    for sc in SCEN:
        c = script[f"il_{sc}_ppo"]
        for rule in R.RULES:
            assert {s: v for s, (v, _) in a[(sc, rule)].items()} == c[rule]["per_seed"], (sc, rule)
        want = E.fmt(*c["final"]["head"]) + "\\\\{\\scriptsize " + E.fmt_mean(c["best"]["head"][0]) + "}"
        got = R.render_cell(t, "A", sc, False)
        got_inner = re.match(r"\\makecell\[r\]\{(.*)\}$", got).group(1)
        assert got_inner == want, (sc, got_inner, want)
        assert all(len(t.cells[("A", sc)][r]) == 5 for r in R.RULES)
        differs += got_inner != matrix[E._matrix_label(C, sc)]
    assert differs >= 6           # the shared-recipe control differs from the script recipe on most scenarios (S7 is 0.0 under both)
    assert matrix[E._matrix_label(C, "S1")].startswith("0.0$\\pm$0.0") and script["il_S1_ppo"]["final"]["head"][0] == 40.0


def test_column_a_refuses_sources_without_the_task_arm():
    """The old-reward S5/S7/S8 must never feed column A silently: sources without the task arm refuse."""
    data_root = R.find_data_root()
    if not os.path.isdir(os.path.join(data_root, "results", "campaign")):
        pytest.skip("analysis/inputs/campaign not reachable")
    with pytest.raises(R.Refuse, match="no task-reward arm"):
        R.scan_column_a(data_root, E.default_sources(E.ROOT, task_arms=None))


# ------------------------------------------------------------------------------------------------ b256: the arm re-scored under both rules
def b256_payload(sc, seed, rule, value):
    unit = f"b256_{sc}_s{seed}"
    run = f"{R.B256_HOME}/{R.B256.rundir_rel(unit)}"
    d = payload(sc, seed, rule, value, "b256", 5_000_000)
    d["ckpt"] = f"{run}/final_model.zip" if rule == "final" else f"{run}/ckpt/ppo_4497408_steps.zip"
    if rule == "best":
        d["screen_n_candidates"] = 21
        d["screened"] = [{"ckpt": f"c{i}"} for i in range(21)]
    return d


def b256_tree(root, vals=(10.0, 20.0, 30.0, 40.0, 50.0), best_plus=7.0, scenarios=R.ARM_SC, seeds=range(1, 6)):
    """b256_<S>_s<k>_{F,B}.json: the final value equals the arm's (vals), the best value is vals + best_plus (the arm's best is +2)."""
    for sc in scenarios:
        for s in seeds:
            put(os.path.join(root, f"b256_{sc}_s{s}_F.json"), b256_payload(sc, s, "final", vals[s - 1]))
            put(os.path.join(root, f"b256_{sc}_s{s}_B.json"), b256_payload(sc, s, "best", vals[s - 1] + best_plus))


def test_b256_unit_table_is_the_pinned_25(tree):
    assert R.B256 is not None and len(R.B256.UNIT_TABLE) == 25 and R.B256.N_CANDIDATES == 21
    assert R.B256.rundir_rel("b256_S2_s1") == "v6_pilot_b/il_S2_ppo_s1"


def test_b256_fills_both_halves_of_the_arm_scenarios(tree):
    b256_tree(str(tree / "b256"))
    t = do_build(tree, b256_dir=str(tree / "b256"))
    assert t.b256 and not t.partial and t.missing["B"] == [] and t.b256_deltas == []
    for sc in R.ARM_SC:
        f, b = t.cells[("B", sc)]["final"], t.cells[("B", sc)]["best"]
        assert [f[s][0] for s in R.SEEDS] == [10.0, 20.0, 30.0, 40.0, 50.0]          # the arm's recorded finals
        assert [b[s][0] for s in R.SEEDS] == [17.0, 27.0, 37.0, 47.0, 57.0]          # the b256 screen, not the arm's v5rule (+2)
        assert all(f[s][1].startswith("results/arm/final/") for s in R.SEEDS)         # final sources: the arm's payloads
        assert all(os.path.basename(b[s][1]).startswith("b256_") for s in R.SEEDS)   # best sources: the b256 payloads
    rows = R.render_rows(t)
    assert rows.count(r"\makecell[r]{30.0$\pm$15.8\\{\scriptsize 37.0}}") == len(R.ARM_SC) == 3
    assert "--" not in rows
    s = R.summary(t, False, str(tree / "data"))
    assert s["b256"] is True and s["b256_refuse"] == 20.0 and s["b256_deltas"] == [] and s["cells"]["B_S1"]["best"]["n"] == 5


def test_without_b256_payloads_the_arm_gives_column_b_as_before(tree):
    t = do_build(tree)                                     # the directory does not exist: the state before the screen, silent
    assert not t.b256 and not t.warnings
    assert t.cells[("B", "S1")]["final"]["1"][0] == 10.0 and t.cells[("B", "S1")]["best"]["1"][0] == 12.0
    os.makedirs(str(tree / "empty_b256"))
    put(str(tree / "empty_b256" / "note.json"), {"x": 1})
    t = do_build(tree, b256_dir=str(tree / "empty_b256"))   # it exists but holds no b256 payload: never silent
    assert not t.b256 and any("no b256 payloads" in w for w in t.warnings)


def test_b256_rescored_final_differences_are_kept_and_large_ones_refuse(tree):
    b256_tree(str(tree / "b256"))
    mutate(str(tree / "b256" / "b256_S2_s3_F.json"), lambda d: d.update(reach_success_rate=41.0))     # the arm's final is 30.0: +11
    t = do_build(tree, b256_dir=str(tree / "b256"))
    assert t.cells[("B", "S2")]["final"]["3"][0] == 30.0                                               # the table keeps the recorded value
    assert t.b256_deltas == [("S2", "3", 30.0, 41.0)]
    assert any("re-scored final 41.0 vs the arm's recorded final 30.0 (difference +11.0" in w for w in t.warnings)
    s = R.summary(t, False, str(tree / "data"))
    assert s["b256_deltas"] == [{"scenario": "S2", "seed": "3", "recorded_final": 30.0, "rescored_final": 41.0}]
    mutate(str(tree / "b256" / "b256_S2_s3_F.json"), lambda d: d.update(reach_success_rate=50.0))     # exactly 20.0 above: still kept
    assert do_build(tree, b256_dir=str(tree / "b256")).cells[("B", "S2")]["final"]["3"][0] == 30.0
    mutate(str(tree / "b256" / "b256_S2_s3_F.json"), lambda d: d.update(reach_success_rate=51.0))     # beyond: not the same checkpoint
    with pytest.raises(R.Refuse, match=r"b256 final 51.0 differs from the arm's recorded final 30.0 by more than 20.0 points"):
        do_build(tree, b256_dir=str(tree / "b256"))


def test_b256_with_an_arm_that_has_no_best_csv_is_complete_and_unwarned(tree):
    shutil.rmtree(str(tree / "arm" / "v5rule"))                                        # the real arm: final rule only
    b256_tree(str(tree / "b256"))
    t = do_build(tree, b256_dir=str(tree / "b256"))
    assert t.b256 and not t.warnings and "--" not in R.render_rows(t)
    assert [t.cells[("B", "S3")]["best"][s][0] for s in R.SEEDS] == [17.0, 27.0, 37.0, 47.0, 57.0]
    t = do_build(tree)                                                                 # without b256 the absence is warned, as before
    assert any("v5rule" in w and "renders `--`" in w for w in t.warnings)


def test_b256_without_the_arm_final_csv_refuses(tree):
    b256_tree(str(tree / "b256"))
    os.remove(str(tree / "arm" / "per_seed.csv"))
    with pytest.raises(R.Refuse, match="has no arm final to check against"):
        do_build(tree, b256_dir=str(tree / "b256"))


B256_CASES = [
    ("final of another run", "S1", "F", lambda d: d.update(ckpt=f"{R.B256_HOME}/{R.B256.rundir_rel('b256_S1_s2')}/final_model.zip"),
     "is not .*v6_pilot_d/il_S1_ppo_s1/final_model.zip"),
    ("final of a jobs unit", "S1", "F", lambda d: d.update(ckpt=f"{FRESH_ROOT}/u_S1_s1/final_model.zip"), "is not .*final_model.zip"),
    ("final on a periodic ckpt", "S2", "F", lambda d: d.update(ckpt=f"{R.B256_HOME}/{R.B256.rundir_rel('b256_S2_s1')}/ckpt/ppo_9_steps.zip"),
     "is not .*final_model.zip"),
    ("best of another run", "S3", "B", lambda d: d.update(ckpt=f"{R.B256_HOME}/{R.B256.rundir_rel('b256_S3_s2')}/ckpt/ppo_9_steps.zip"),
     "directly below"),
    ("best nested below ckpt", "S3", "B", lambda d: d.update(ckpt=f"{R.B256_HOME}/{R.B256.rundir_rel('b256_S3_s1')}/ckpt/deeper/x.zip"),
     "directly below"),
    ("best 20 candidates", "S1", "B", lambda d: d.update(screen_n_candidates=20), "exactly 21 candidates"),
    ("best no candidate count", "S2", "B", lambda d: d.pop("screen_n_candidates"), "exactly 21 candidates"),
    ("best select_by", "S3", "B", lambda d: d.update(select_by="completion"), "exactly 21 candidates"),
    ("best unscreened", "S1", "B", lambda d: (d.pop("screened"), d.pop("select_by")), "exactly 21 candidates"),
    ("course reward", "S2", "F", lambda d: d.update(reward_mode="course"), "course reward"),
    ("train course", "S2", "B", lambda d: d.update(train_reward_mode="course"), "course reward"),
    ("shape 128", "S1", "F", lambda d: d.update(train_num_envs=128), "train_num_envs"),
    ("shape 64 steps", "S1", "B", lambda d: d.update(train_n_steps=64), "train_n_steps"),
    ("budget 20M", "S1", "F", lambda d: d.update(train_timesteps=20_000_000), "train_timesteps"),
    ("error", "S2", "B", lambda d: d.update(error="boom"), "error"),
    ("hash", "S3", "F", lambda d: d["contract"].update(contract_hash="deadbeefdeadbeef"), "plant"),
    ("eval seed", "S3", "F", lambda d: d.update(eval_seed=901), "eval_seed"),
    ("eval seed absent", "S3", "B", lambda d: d.pop("eval_seed"), "eval_seed"),
    ("scenario", "S3", "F", lambda d: d.update(scenario="S1"), "payload says"),
    ("train_seed", "S3", "F", lambda d: d.update(train_seed=2), "train_seed"),
]


@pytest.mark.parametrize("name,sc,tag,fn,match", B256_CASES, ids=[c[0] for c in B256_CASES])
def test_b256_payload_refusals(tree, name, sc, tag, fn, match):
    b256_tree(str(tree / "b256"))
    mutate(str(tree / "b256" / f"b256_{sc}_s1_{tag}.json"), fn)
    with pytest.raises(R.Refuse, match=match):
        do_build(tree, b256_dir=str(tree / "b256"))


def test_b256_file_of_a_course_scenario_or_bad_seed_refuses(tree):
    b256_tree(str(tree / "b256"))
    put(str(tree / "b256" / "b256_S4_s1_F.json"), b256_payload("S1", 1, "final", 10.0))
    with pytest.raises(R.Refuse, match="S4 is not one of the arm's harmonized scenarios"):
        do_build(tree, b256_dir=str(tree / "b256"))
    os.remove(str(tree / "b256" / "b256_S4_s1_F.json"))
    put(str(tree / "b256" / "b256_S1_s6_F.json"), b256_payload("S1", 1, "final", 10.0))
    with pytest.raises(R.Refuse, match="seed 6 outside 1-5"):
        do_build(tree, b256_dir=str(tree / "b256"))


def test_b256_partial_renders_dash_without_allow_partial(tree):
    b256_tree(str(tree / "b256"), seeds=range(1, 5))                                   # seed 5 missing in every unit
    t = do_build(tree, b256_dir=str(tree / "b256"))
    assert t.b256 and t.missing["B"] == [f"b256_{sc}_s5_B" for sc in R.ARM_SC]          # the final half is the arm's, complete
    rows = R.render_rows(t)
    assert rows.count("--") == len(R.ARM_SC) and all(f"B {sc} best: 4/5" in " ".join(t.warnings) for sc in R.ARM_SC)
    assert any("b256_S1_s5_F.json missing -- that re-scored final is not checked" in w for w in t.warnings)
    t2 = do_build(tree, b256_dir=str(tree / "b256"), allow_partial=True)
    assert t2.partial and "--" not in R.render_rows(t2, allow_partial=True)
    s = R.summary(t2, True, str(tree / "data"))
    assert s["cells"]["B_S1"]["final"]["n"] == 5 and s["cells"]["B_S1"]["best"]["n"] == 4


def test_cli_b256_dir_renders_both_halves_and_pastes(tree, capsys):
    b256_tree(str(tree / "b256"))
    main_tex = tree / "main.tex"
    main_tex.write_text("x\n" + R.BEGIN + " note\nold\n" + R.END + "\ny\n")
    assert cli(tree, "--b256-dir", str(tree / "b256"), "--paste", str(main_tex), "--out", str(tree / "rows.tex")) == 0
    body = main_tex.read_text()
    assert body.count(r"\makecell[r]{30.0$\pm$15.8\\{\scriptsize 37.0}}") == 3 and "--" not in body
    assert cli(tree, "--b256-dir", str(tree / "b256"), "--check", str(main_tex), "--out", str(tree / "rows.tex")) == 0


# ---------------------------------------------------------------------------------------------- default payload locations
def test_default_payload_dirs_resolve_under_the_repo_root():
    """The three defaults are repository-relative (analysis/inputs/data/recipe/<set>), found from the script by the repo-root
    walk, and carry no scratch or /private/tmp path."""
    root = os.path.realpath(E.ROOT)
    assert os.path.exists(os.path.join(root, ".git"))            # a directory, or a file in a worktree
    for got, name in ((R.DEFAULT_C256, "c256"), (R.DEFAULT_U, "u"), (R.DEFAULT_B256, "b256")):
        assert os.path.realpath(got) == os.path.join(root, "analysis", "inputs", "data", "recipe", name)
        assert "/private/tmp" not in got and "scratch" not in got.lower()
    assert not hasattr(R, "SCRATCH")
    src = open(os.path.join(R.HERE, "emit_recipe_table.py")).read()
    assert "/private/tmp" not in src and "UAV_REPO" not in src and "os.environ" not in src


def test_default_payload_dirs_are_in_the_repository_and_complete():
    """The tracked payloads are all there: 80 u, 30 c256, 50 b256, named by the unit pattern the scanners read."""
    for d, n, pat in ((R.DEFAULT_U, 80, r"^u_S[1-8]_s[1-5]_[FB]\.json$"), (R.DEFAULT_C256, 30, r"^c256_S[467]_s[1-5]_[FB]\.json$"),
                      (R.DEFAULT_B256, 50, r"^b256_S[12358]_s[1-5]_[FB]\.json$")):
        names = sorted(os.listdir(d))
        assert len(names) == n and all(re.match(pat, x) for x in names), d


def test_missing_default_dirs_refuse_clearly(tree, monkeypatch):
    """With the default payload directories absent, build() (no *_dir arguments) refuses and names the missing units."""
    gone = tree / "not_there"
    monkeypatch.setattr(R, "DEFAULT_U", str(gone / "u"))
    monkeypatch.setattr(R, "DEFAULT_C256", str(gone / "c256"))
    monkeypatch.setattr(R, "DEFAULT_B256", str(gone / "b256"))
    with pytest.raises(R.Refuse) as e:
        R.build(data_root=str(tree / "data"), arm_dir=str(tree / "arm"), column_a=fake_a, task_b_dir=str(tree / "task_b"),
                task_c_dir=str(tree / "task_c"))
    msg = str(e.value)
    assert "50 unit(s) missing" in msg and "u_S1_s1_F" in msg and "--allow-partial" in msg


def test_cli_with_missing_default_dirs_exits_1_and_writes_nothing(tree, monkeypatch, capsys):
    gone = tree / "not_there"
    monkeypatch.setattr(R, "DEFAULT_U", str(gone / "u"))
    monkeypatch.setattr(R, "DEFAULT_C256", str(gone / "c256"))
    monkeypatch.setattr(R, "DEFAULT_B256", str(gone / "b256"))
    out = tree / "tables" / "recipe_rows.tex"
    rc = R.main(["--data-root", str(tree / "data"), "--arm-dir", str(tree / "arm"), "--task-b-dir", str(tree / "task_b"),
                 "--task-c-dir", str(tree / "task_c"), "--out", str(out)], column_a=fake_a)
    assert rc == 1 and not out.exists() and capsys.readouterr().out.startswith("REFUSE")


# ------------------------------------------------------------------------------------------------ the task arms (r73g)
@pytest.mark.parametrize("col,d", [("B", "task_b"), ("C", "task_c")])
@pytest.mark.parametrize("field,value,match", [
    ("arm", "il_ppo_256x16", "arm"),
    ("reward_mode", "dnorm", "reward"),
    ("train_reward_mode", "course", "reward"),
    ("metric", "reach_success_rate", "metric"),
    ("value", "99.0", "CSV value"),
    ("train_num_envs", "128", "training shape"),
    ("contract_hash", "0123456789abcdef", "plant"),
    ("eval_seed", "901", "eval_seed"),
    ("ckpt_rule", "v5rule_screen", "ckpt_rule"),
])
def test_task_arm_row_refusals(tree, col, d, field, value, match):
    p, rows = _arm_rows(str(tree / d))
    rows[7][field] = value
    _write_rows(p, rows)
    with pytest.raises(R.Refuse, match=match):
        do_build(tree)


def test_task_arm_payload_budget_and_constants_refuse(tree):
    mutate(str(tree / "data" / "results/task_il_ppo_256x16_20m/final/il_S7_ppo_s1.json"),
           lambda d: d.__setitem__("train_timesteps", 5_000_000))
    with pytest.raises(R.Refuse, match="train_timesteps"):
        do_build(tree)


def test_task_arm_payload_on_the_wrong_constants_refuses(tree):
    mutate(str(tree / "data" / "results/task_il_ppo_256x16/best/il_S8_ppo_s3.json"),
           lambda d: d.__setitem__("course_params", {"K_P": 40.0}))
    with pytest.raises(R.Refuse, match="task constants"):
        do_build(tree)


def test_task_arm_needs_exactly_five_seeds_and_the_three_scenarios(tree):
    p, rows = _arm_rows(str(tree / "task_b"))
    _write_rows(p, [r for r in rows if not (r["scenario"] == "S7" and r["seed"] == "5")])
    with pytest.raises(R.Refuse, match=r"il_S7_ppo \(final\): seeds \['1', '2', '3', '4'\]"):
        do_build(tree)
    p, rows = _arm_rows(str(tree / "task_b"))
    extra = dict(rows[0], scenario="S4", cell="il_S4_ppo")
    _write_rows(p, rows + [extra])
    with pytest.raises(R.Refuse, match="S5/S7/S8 only"):
        do_build(tree)


def test_task_arm_missing_best_half_dashes_it_and_blocks_paste(tree):
    shutil.rmtree(tree / "task_b" / "v5rule")                 # column B: renders `--`, warns, no refusal
    t = do_build(tree)
    assert any("task_b" in w and "renders `--`" in w for w in t.warnings) and t.missing["B"] == ["B-task/best"]
    assert r"\makecell[r]{25.0$\pm$15.8\\{\scriptsize --}}" in R.render_rows(t).splitlines()[4]
    shutil.rmtree(tree / "task_c" / "v5rule")                 # column C: a missing half refuses unless --allow-partial
    with pytest.raises(R.Refuse, match="C-task/best"):
        do_build(tree)
    t = do_build(tree, allow_partial=True)
    assert t.partial and r"\makecell[r]{45.0$\pm$15.8\\{\scriptsize --}}" in R.render_rows(t, True).splitlines()[4]
