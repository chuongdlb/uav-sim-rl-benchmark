"""Tests for build_figure_inputs.py: row counts, the recorded library means, the floor, refusals and drift detection."""
import collections
import csv
import io
import os
import shutil
import statistics
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_figure_inputs as B  # noqa: E402


@pytest.fixture(scope="module")
def cells():
    return list(csv.DictReader(io.StringIO(B.cells_csv())))


@pytest.fixture(scope="module")
def lib():
    return list(csv.DictReader(io.StringIO(B.library_csv())))


def test_cells_per_seed_counts(cells):
    c = collections.Counter((r["kind"], r["rule"]) for r in cells)
    # 320 harmonized rows per rule = 4 stacks; + 40 pas PPO harmonized-reward rows per rule (8 scenarios x 5 seeds) + 40 pas TD3
    # (8 x 5 since the 2026-10-30 fold; 28 before it, S4/S6/S7 at seed 1 only) = 400; course rows: 120 on the four stacks + 15 pas
    # PPO + 15 pas TD3 (S4/S6/S7, the course-reward arms) = 150
    # r73g: + 150 kind-task rows per rule (S5/S7/S8, five stacks, PPO and TD3, seeds 1-5: the G3 fold)
    # M1 (2026-11-14): + the 40 script-recipe IsaacLab PPO rows per rule that the shared-recipe control replaced in the matrix, kept
    # under kind script_<kind> (S1-S3 harm 15, S4/S6 course 10, S5/S7/S8 task 15)
    # ROTOR (restructure 2026-11-28): the rotor rows replace cf / il PPO in their matrix kinds (net 0) and gpb S8 PPO task (net 0); the
    # 17 pending TD3 cells leave their matrix kind: harm 400 - 30 (cf, il TD3 S1-S3), course 150 - 20 (cf, il TD3 S4/S6), task
    # 150 - 35 (cf, il TD3 S5/S7/S8 and gpb S8 TD3). The displaced rows are kept per rule: attitude_ (cf PPO + TD3) harm 30, course
    # 20, task 30; wrench_ (il PPO control + TD3) the same; oldenv_task 10 (gpb S8 PPO + TD3)
    disp = {(p + k, r): n for p in ("attitude_", "wrench_") for k, n in (("harm", 30), ("course", 20), ("task", 30)) for r in ("final", "best")}
    # fold-td3 (2026-11-29): the 17 TD3 cells are filled again, so each matrix kind is back at its full count: harm 400, course 150, task 150
    assert c == {("harm", "final"): 400, ("harm", "best"): 400, ("course", "final"): 150, ("course", "best"): 150,
                 ("task", "final"): 150, ("task", "best"): 150,
                 ("script_harm", "final"): 15, ("script_harm", "best"): 15, ("script_course", "final"): 10, ("script_course", "best"): 10,
                 ("script_task", "final"): 15, ("script_task", "best"): 15,
                 ("oldenv_task", "final"): 10, ("oldenv_task", "best"): 10, **disp}
    assert {(r["sim"], r["algo"]) for r in cells if r["kind"].startswith("script_")} == {("il", "ppo")}
    five = collections.Counter((r["scenario"], r["rule"]) for r in cells if (r["kind"], r["sim"], r["algo"]) == ("harm", "pas", "td3")
                               and r["scenario"] in ("S4", "S6", "S7"))
    assert set(five.values()) == {5} and len(five) == 6                 # the folded cells carry seeds 1-5, both rules
    assert collections.Counter((r["sim"], r["algo"]) for r in cells if r["sim"] == "pas") == {("pas", "ppo"): 140, ("pas", "td3"): 140}   # + 30 task rows each
    # every matrix row carries its completion value; the only rows without one are the 30 script-recipe IsaacLab S1-S3 rows (M1: the
    # completion re-score was read for the shared-recipe control, never for the script column)
    # fold-td3 (2026-11-29): the IL-R TD3 S3 rows (5 seeds x 2 rules) have a nonzero headline and no completion re-score, so their completion prints "--"
    assert all(r["compl"] != "" for r in cells if r["kind"] != "script_harm" and (r["kind"], r["sim"], r["algo"], r["scenario"]) != ("harm", "il", "td3", "S3"))
    assert collections.Counter(r["kind"] for r in cells if r["compl"] == "") == {"script_harm": 30, "harm": 10}
    assert {(r["sim"], r["algo"], r["scenario"]) for r in cells if r["compl"] == "" and r["kind"] == "harm"} == {("il", "td3", "S3")}


def test_floor_is_nonzero_only_on_s8_zero_policy():
    rows = list(csv.DictReader(io.StringIO(B.floor_csv())))
    # five stacks: ProjectAirSim's 16 floors since 2026-10-22; ROTOR: gym-pybullet S8 is the spawn-fixed env's payload (2026-11-28; 78 rows
    # while it was missing, never the old env's 2); CrazyFlow S8 zero is the per-rotor payload's catch, 5
    assert len(rows) == 80
    nz = sorted((r["sim"], r["scenario"], r["policy"], float(r["value"])) for r in rows if float(r["value"]) > 0)
    # r76: S5/S7/S8 are the H3 task-reward floors; IsaacLab S8 zero is 1; gym-pybullet S8 zero (spawn-fixed) 15
    assert nz == [("cf", "S8", "zero", 5.0), ("gpb", "S8", "zero", 15.0), ("il", "S8", "zero", 1.0), ("pas", "S8", "zero", 5.0)]


def test_library_rows_cover_four_libraries_eight_scenarios_two_rules_five_seeds(lib):
    c = collections.Counter(r["library"] for r in lib)
    assert c == {"sb3": 80, "rsl_rl": 80, "skrl": 80, "rl_games": 80}
    for r in lib:
        assert r["library"] == "sb3" or len(r["sha256"]) == 64


# S1-S4/S6: the recorded waves (il_library_arm); S5/S7/S8 (r73g): the task-reward retrain, task_completion_rate, SB3 = the matrix's
# IsaacLab PPO task rows
@pytest.mark.parametrize("sc,want", [("S1", (40.0, 0.0, 0.0, 0.0)), ("S2", (60.0, 34.6, 0.0, 0.0)),
                                     ("S3", (0.0, 0.0, 59.8, 19.6)), ("S4", (0.0, 100.0, 80.0, 100.0)),
                                     ("S5", (4.0, 22.6, 25.6, 9.2)),
                                     ("S6", (0.0, 39.6, 30.6, 34.2)), ("S7", (0.0, 0.0, 0.0, 0.0)),
                                     ("S8", (32.8, 61.8, 2.6, 14.0))])
def test_library_final_means_equal_the_recorded_waves(lib, sc, want):
    got = tuple(round(statistics.mean(float(r["value"]) for r in lib if r["library"] == k and r["scenario"] == sc
                                      and r["rule"] == "final"), 1) for k in ("sb3", "rsl_rl", "skrl", "rl_games"))
    assert got == want


def test_library_best_means_of_the_task_scenarios(lib):
    got = {sc: tuple(round(statistics.mean(float(r["value"]) for r in lib if r["library"] == k and r["scenario"] == sc
                                           and r["rule"] == "best"), 1) for k in ("sb3", "rsl_rl", "skrl", "rl_games"))
           for sc in ("S5", "S7", "S8")}
    assert got == {"S5": (7.4, 29.6, 28.8, 6.0), "S7": (0.0, 0.0, 0.0, 0.0), "S8": (31.8, 67.0, 0.8, 11.4)}


def test_library_task_rows_are_the_task_metric_and_old_reward_rows_are_gone(lib):
    for r in lib:
        assert (r["metric"] == "task_completion_rate") == (r["scenario"] in ("S5", "S7", "S8")), r
    assert {r["source"] for r in lib if r["library"] == "sb3" and r["scenario"] in ("S5", "S7", "S8")} == {"resultsV4/per_seed.csv (task)"}
    for r in lib:
        if r["library"] != "sb3" and r["scenario"] in ("S5", "S7", "S8"):
            assert "v6_task_arms/stage/" in r["source"] and "il_library_arm" not in r["source"]
        if r["library"] != "sb3" and r["scenario"] not in ("S5", "S7", "S8"):
            assert "il_library_arm" in r["source"]


def test_task_library_rows_refuse_a_row_the_matrix_loader_refuses(tmp_path):
    arms = tmp_path / "arms"
    for a, _ in B.TASK_LIB_ARMS.values():
        shutil.copytree(os.path.join(B.V4_ARMS, a), arms / a)
    p = arms / "task_il_skrl_ppo_128x64" / "per_seed.csv"
    text = p.read_bytes().decode().replace(",task,0.1,", ",dnorm,0.1,", 1)       # the first row's reward_mode only
    p.write_bytes(text.encode())
    with pytest.raises(B.Refuse, match="reward"):
        B.task_library_rows(str(arms))
    p.write_bytes(text.replace(",dnorm,0.1,", ",task,0.1,", 1).replace(",task_completion_rate,", ",reach_success_rate,", 1).encode())
    with pytest.raises(B.Refuse, match="metric"):
        B.task_library_rows(str(arms))


def test_task_library_rows_refuse_a_missing_seed(tmp_path):
    arms = tmp_path / "arms"
    for a, _ in B.TASK_LIB_ARMS.values():
        shutil.copytree(os.path.join(B.V4_ARMS, a), arms / a)
    p = arms / "task_il_rlg_ppo_128x64" / "v5rule" / "per_seed.csv"
    lines = p.read_bytes().decode().split("\r\n")
    p.write_bytes("\r\n".join(lines[:-2] + lines[-1:]).encode())              # drop the last data row
    with pytest.raises(B.Refuse, match="missing"):
        B.task_library_rows(str(arms))


def test_library_refuses_a_missing_payload(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "LIB_ROOT", str(tmp_path))
    with pytest.raises(B.Refuse, match="want 1"):
        B.library_csv()


def test_check_mode_detects_drift(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "OUT", str(tmp_path))
    monkeypatch.setattr(B, "BUILDERS", {"floor.csv": B.floor_csv})
    assert B.main([]) == 0
    assert B.main(["--check"]) == 0
    p = tmp_path / "floor.csv"
    p.write_text(p.read_text().replace(",5.0\n", ",6.0\n", 1))
    assert B.main(["--check"]) == 1
    p.unlink()
    assert B.main(["--check"]) == 1


@pytest.fixture(scope="module")
def basin():
    return list(csv.DictReader(io.StringIO(B.basin_csv())))


def test_basin_rows_and_default_collapse_counts(basin):
    assert len(basin) == 140             # 3 libraries x 8 scenarios x 5 seeds + 4 S1 arms (RS256, SK256S, RG256S, SB256) x 5 seeds
    c = collections.Counter((r["library"], r["outcome"]) for r in basin if r["arm"] == "defaults")
    # r73g: the 45 default runs on S5/S7/S8 are now the task-reward retrain's, and every one of them survives; the collapses left are
    # those of S1-S4/S6 (the 120 old default runs held 20 skrl, 19 rl-games and 1 RSL-RL collapses over all eight scenarios)
    assert (c[("skrl", "COLLAPSED")], c[("rl_games", "COLLAPSED")], c[("rsl_rl", "COLLAPSED")]) == (10, 9, 0)
    assert collections.Counter(r["outcome"] for r in basin if r["arm"] == "defaults" and r["scenario"] in ("S5", "S7", "S8")) == {"SURVIVES": 45}
    assert all("v6_task_arms/stage/" in r["source"] for r in basin if r["arm"] == "defaults" and r["scenario"] in ("S5", "S7", "S8"))


def test_basin_identical_network_survivors(basin):
    got = {arm: sum(r["outcome"] == "SURVIVES" for r in basin if r["arm"] == arm) for arm in ("RS256", "SK256S", "RG256S")}
    assert got == {"RS256": 5, "SK256S": 0, "RG256S": 1}


def test_basin_rule_boundaries():
    assert B._klass(19.9, 0.85) == "COLLAPSED"
    assert B._klass(19.9, 0.86) == "STAGNANT"
    assert B._klass(20.0, 0.5) == "INTERMEDIATE"
    assert B._klass(100.0, 9.0) == "SURVIVES"


def test_sb3_retraining_reproduces_the_reported_seeds_outcome_class(basin, cells):
    retrain = {int(r["seed"]): r["outcome"] for r in basin if r["arm"] == "SB256"}
    assert retrain == {1: "SURVIVES", 2: "COLLAPSED", 3: "SURVIVES", 4: "COLLAPSED", 5: "COLLAPSED"}
    # M1 (2026-11-14): the retrained arm is the script recipe, whose reported seeds are the script_harm rows (the matrix's IsaacLab
    # PPO S1 cell, kind harm, is the shared-recipe control: 0 on every seed)
    reported = {int(r["seed"]): float(r["head"]) for r in cells
                if (r["kind"], r["rule"], r["sim"], r["scenario"], r["algo"]) == ("script_harm", "final", "il", "S1", "ppo")}
    assert reported == {1: 100.0, 2: 0.0, 3: 100.0, 4: 0.0, 5: 0.0}
    assert all((retrain[s] == "SURVIVES") == (reported[s] > 50) for s in range(1, 6))
    matrix = [float(r["head"]) for r in cells if (r["kind"], r["rule"], r["sim"], r["scenario"], r["algo"]) == ("harm", "final", "il", "S1", "ppo")]
    assert matrix == [0.0] * 5
