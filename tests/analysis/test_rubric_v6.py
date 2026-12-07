"""rubric_v6: per-factor, per-algorithm, bounded and unmeasured cells, no pooling, no min-max."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rubric_v6 as R

SEEDS = ["1", "2", "3", "4", "5"]


def write_cells(tmp_path, rows):
    p = tmp_path / "cells.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames="kind,rule,sim,scenario,algo,seed,head,compl,prog,ge1,contact,hash".split(","))
        w.writeheader(); w.writerows(rows)
    return str(p)


def row(sim, sc, algo, seed, head, contact=None, rule="final", kind=None):
    kind = kind or ("course" if sc in ("S4", "S6", "S7") else "harm")
    return dict(kind=kind, rule=rule, sim=sim, scenario=sc, algo=algo, seed=seed, head=head, compl=head,
                prog="", ge1="", contact="" if contact is None else contact, hash="h")


def full(sim, algo, value, contact=None):
    return [row(sim, f"S{i}", algo, s, value, contact) for i in range(1, 9) for s in SEEDS]


def fake_e2(cells):
    """cells: {"gpb_S5_ppo": [seeds at 0.15 m, in percent]}."""
    return {"cells": {k: {"0.15": {"seeds": v, "mean": sum(v) / len(v)}} for k, v in cells.items()}}


def test_coverage_counts_attained_and_reliable(tmp_path):
    rows = full("gpb", "ppo", 0.0)
    rows = [r if r["scenario"] != "S1" else {**r, "head": 100.0} for r in rows]          # S1 reliable
    rows = [r if not (r["scenario"] == "S2" and r["seed"] == "1") else {**r, "head": 60.0} for r in rows]  # S2 attained only
    C = R.load_cells(write_cells(tmp_path, rows))
    assert R.coverage(C, "gpb", "ppo") == (2, 1)


def test_unmeasured_cells_are_none(tmp_path):
    C = R.load_cells(write_cells(tmp_path, full("pas", "ppo", 50.0)))
    assert R.coverage(C, "pas", "td3") is None
    assert R.contact_share(fake_e2({}), "pas", "td3") is None
    assert R.contact_share(fake_e2({"gpb_S5_ppo": [1.0] * 5}), "pas", "ppo") is None      # pas is not in the one-rule re-score


def test_all_floor_scenario_stays_zero():
    e2 = fake_e2({f"{s}_{sc}_ppo": [0.0] * 5 for s in ("gpb", "cf") for sc in ("S5", "S6", "S7")})
    assert R.contact_share(e2, "gpb", "ppo") == 0.0 and R.contact_share(e2, "cf", "ppo") == 0.0


def test_contact_share_is_a_share_in_percent_divided_by_100():
    e2 = fake_e2({"gpb_S5_ppo": [10.0] * 5, "gpb_S6_ppo": [30.0] * 5, "gpb_S7_ppo": [50.0, 50.0, 50.0, 50.0, 150.0]})
    # per-cell five-seed means 10, 30, 70 (the stray 150 is clipped to 100 before averaging): mean of cells / 100
    assert R.contact_share(e2, "gpb", "ppo") == round((0.10 + 0.30 + 0.60) / 3, 4)
    assert R.contact_share(e2, "gpb", "td3") is None                                    # algorithms never pooled


def test_bounded_divides_by_100_without_min_max():
    assert R.bounded(42.0) == 0.42 and R.bounded(100.0) == 1.0 and R.bounded(0.0) == 0.0
    assert R.bounded(-3.0) == 0.0 and R.bounded(250.0) == 1.0


def test_algorithms_are_never_pooled(tmp_path):
    rows = full("gpb", "ppo", 100.0) + full("gpb", "td3", 0.0)
    C = R.load_cells(write_cells(tmp_path, rows))
    assert R.coverage(C, "gpb", "ppo") == (8, 8) and R.coverage(C, "gpb", "td3") == (0, 0)


def test_wallclock_ratio_to_fastest():
    W = {"gpb_ppo": {"median_h": 2.0, "median_steps_per_s": 800.0},
         "il_ppo": {"median_h": 0.5, "median_steps_per_s": 5000.0},
         "pas_ppo": {"median_h": 2.5, "median_steps_per_s": None}}
    assert R.wallclock(W, "gpb", "ppo")["ratio_to_fastest"] == 4.0
    assert R.wallclock(W, "pas", "ppo")["steps_per_s"] is None
    assert R.wallclock(W, "pas", "td3") is None


# --- ruling R4: course rows win over harmonized rows for the same key, whatever the row order ---------------------------------
def test_course_rows_win_over_harm_rows_regardless_of_order(tmp_path):
    harm = [row("cf", "S4", "ppo", s, 0.0, kind="harm") for s in SEEDS]
    course = [row("cf", "S4", "ppo", s, 100.0, kind="course") for s in SEEDS]
    for order in (harm + course, course + harm):
        C = R.load_cells(write_cells(tmp_path, order))
        assert [float(C[("cf", "S4", "ppo", "final")][s]["head"]) for s in SEEDS] == [100.0] * 5
    # a single-kind request still returns that kind
    C = R.load_cells(write_cells(tmp_path, course + harm), kind="harm")
    assert [float(C[("cf", "S4", "ppo", "final")][s]["head"]) for s in SEEDS] == [0.0] * 5


def test_coverage_matches_table_3_of_the_scoring_emitter():
    import emit_v6_scoring as S
    import emit_v6_tables as E
    Cs = E.cells(E.load())
    wall = json.load(open(R.WALL))
    C = R.load_cells(R.CELLS)
    prof = S.profile(Cs, wall)
    rub = R.build(R.CELLS, R.WALL, R.STATIC)["factors"]["coverage"]["values"]
    for (sim, algo), p in prof.items():
        if p is None:                                  # ROTOR: a pending TD3 column is pending in Table 3 and in the rubric
            assert rub[f"{sim}|{algo}"] is None, (sim, algo)
            continue
        assert R.coverage(C, sim, algo) == tuple(p[:2]), (sim, algo)
    att, rel, _fb, _h, n = S.profile_pas(Cs, wall)
    assert n == 8 and R.coverage(C, "pas", "ppo") == (att, rel)


def test_real_data_pins_today():
    out = R.build(R.CELLS, R.WALL, R.STATIC)
    cov = out["factors"]["coverage"]["values"]
    assert cov["gpb|ppo"] == [7, 3] and cov["pas|ppo"] == [6, 4] and cov["pas|td3"] == [1, 0]      # pas TD3: S4 only (2026-10-21); pas PPO 5 -> 6 attained with the task-reward S5/S7/S8 (r73g)
    assert "coverage_aligned" not in out["factors"]                                              # r73g (H1): no count of five


# --- step 5: the remaining measured factors ------------------------------------------------------------------------------------
def test_forgiveness_reads_the_gate4_payloads_raw():
    steps = {s: R.forgiveness_steps(s) for s in R.STACKS}
    assert steps["gpb"] == (16.8, 600) and steps["cf"] == (42.2, 600) and steps["fm"] == (19.2, 600)
    assert steps["pas"] == (20.5, 600)
    assert steps["il"][0] == 13.25 and round(steps["il"][0], 1) == 13.2             # Python rounds 13.25 half-even to 13.2; the tables print 13.3 (half-up, plot_v6_rubric.rnd)
    assert R.forgiveness_steps("nope") is None


def test_forgiveness_spread_is_the_papers_3_2x():
    lo = min(R.forgiveness_steps(s)[0] for s in R.STACKS)
    hi = max(R.forgiveness_steps(s)[0] for s in R.STACKS)
    assert round(hi / lo, 1) == 3.2


def test_forgiveness_is_raw_not_colored_and_keeps_the_horizon_and_the_pas_disclosure():
    f = R.build(R.CELLS, R.WALL, R.STATIC)["factors"]["forgiveness"]
    # ROTOR (survival v3, per-rotor CrazyFlow): the worst of S1-S3 and the range over S1-S8 (was {"steps": 42.2, "horizon": 600})
    assert f["kind"] == "raw" and {k: f["values"]["cf"][k] for k in ("steps", "horizon", "lo", "hi")} == \
        {"steps": 20.1, "horizon": 600, "lo": 20.1, "hi": 24.75}
    # ROTOR: the note states the v3 range over the 40 rotor cells (was: "S1-S3" and the ProjectAirSim disclosure)
    assert "600" in f["note"] and "from 19 to 26 control steps over all 40 rotor cells" in f["note"]


def test_reproducibility_comes_from_the_static_file_with_one_definition():
    S = json.load(open(R.STATIC))
    assert R.reproducibility(S, "gpb", "ppo") == {"train_deterministic": True, "eval_deterministic": True}
    # r77 (the PI 2026-11-13): IsaacLab PPO training repeats on the same GPU and thread count (N7 replays)
    # r84 (the PI 2026-11-13): IsaacLab TD3 too: two archived S8 runs replayed on their GPU, one to the final model
    assert R.reproducibility(S, "il", "ppo") == {"train_deterministic": True, "eval_deterministic": True}      # same-card repeats identical
    assert R.reproducibility(S, "il", "td3") == {"train_deterministic": True, "eval_deterministic": True}
    td3_src = S["factors"]["reproducibility"]["values"]["il|td3"]["train_deterministic"]["source"]
    for s in ("PREREG_il_td3_replay.md", "il_S8_td3_s2", "il_S8_td3_s3", "replays up to 499712", "replays up to 4997120"):
        assert s in td3_src, s
    il_src = S["factors"]["reproducibility"]["values"]["il|ppo"]["train_deterministic"]["source"]
    for s in ("PREREG_n7_terminal_obs.md", "eight archived IsaacLab PPO runs", "ten replays, all equal"):
        assert s in il_src, s
    # pas E1 (the PI 2026-10-22, "3 ok"): PPO's eval-repeat mark is open (S5 PPO seed 4 moved 4 -> 5), TD3's filled (no headline
    # moved); pas TD3's training-repeat mark is open (the PI 2026-10-22; was a dash): the paper's GPU rule (35 of its 40 matrix runs
    # updated on a GPU) and the server's reset race, not a repeat run
    assert R.reproducibility(S, "pas", "ppo") == {"train_deterministic": False, "eval_deterministic": False}
    assert R.reproducibility(S, "pas", "td3") == {"train_deterministic": False, "eval_deterministic": True}
    src = S["factors"]["reproducibility"]["values"]["pas|td3"]["train_deterministic"]["source"]
    for s in ("ssec:hardware", "35 of the 40 matrix runs", "resultsV3/arms/pas_td3/README.md",
              "resultsV3/arms/pas_course_f800_td3/README.md", "analysis/inputs/pas/eval-repeat-race.md", "Not measured by a repeat run"):
        assert s in src, s
    for al in ("ppo", "td3"):
        assert "analysis/inputs/e1_pas/REPORT.md section 1" in S["factors"]["reproducibility"]["values"][f"pas|{al}"]["eval_deterministic"]["source"]
    note = S["factors"]["reproducibility"]["note"]
    assert "same hardware" in note and "headline" in note
    assert "continuous" in S["factors"]["reproducibility"]["values"]["pas|ppo"]["eval_deterministic"]["source"]


# --- levers (R10): the value is the largest |change of a five-seed cell mean|; the signed mean and per-scenario changes are raw -----
def test_summary_keeps_max_scenario_signed_mean_and_every_delta():
    s = R._summ({"S1": 10.0, "S2": -30.0, "S3": 20.0})
    assert s["max_abs"] == 30.0 and s["max_scenario"] == "S2" and s["max_cell"] == "S2"
    assert s["signed_mean"] == 0.0 and s["deltas"] == {"S1": 10.0, "S2": -30.0, "S3": 20.0}
    assert R._summ({}) is None and R._summ({"S1": None}) is None


def test_lever_moves_cover_every_lever_and_stack():
    L = R.lever_moves()
    assert set(L) == {"reward", "checkpoint", "recipe", "shape", "library", "redraw", "contact", "physics"}
    for lever, v in L.items():
        assert set(v) == {f"{s}|{a}" for s in R.STACKS for a in R.ALGOS}, lever
    assert all(x is None for x in L["physics"].values())                           # filled in Phase 2
    assert all(L["library"][k] is None for k in L["library"] if k != "il|ppo") and L["library"]["il|ppo"] is not None
    assert all(L["recipe"][k] is None for k in L["recipe"] if k != "il|ppo") and L["recipe"]["il|ppo"] is not None
    assert all(L["shape"][k] is None for k in L["shape"] if k != "fm|ppo") and L["shape"]["fm|ppo"] is not None      # r94 F: Flightmare PPO only
    # pas TD3 (2026-10-21): both levers run; the reward lever's harmonized side completes no course (S4/S6/S7 completion 0 on
    # seed 1, and on seeds 1-5 since the 2026-10-30 fold, so the value did not move)
    assert L["reward"]["pas|td3"]["deltas"] == {"S4": 77.8, "S6": 0.0, "S7": 0.0}
    assert (L["checkpoint"]["pas|td3"]["max_abs"], L["checkpoint"]["pas|td3"]["max_scenario"]) == (29.8, "S5")                       # r73g: the task-reward S5 finals (15.4 final, 45.2 best)
    # pas contact re-score (the PI 2026-11-03, e3_pas): safe completion at 0.15 m against the native rule on the same episodes
    assert (L["contact"]["pas|ppo"]["max_abs"], L["contact"]["pas|ppo"]["max_scenario"]) == (15.2, "S7")
    assert L["contact"]["pas|td3"]["max_abs"] == 0.0
    # pas redraw (2026-10-22), each cell against pas's own seed-900 re-evaluation: e1_pas/CROSS_STACK.md's lever
    assert (L["redraw"]["pas|ppo"]["max_abs"], L["redraw"]["pas|ppo"]["max_scenario"]) == (6.8, "S6")
    assert (L["redraw"]["pas|td3"]["max_abs"], L["redraw"]["pas|td3"]["max_scenario"]) == (1.4, "S4")
    assert L["reward"]["gpb|ppo"] is not None and L["contact"]["gpb|ppo"] is not None


def test_library_lever_reproduces_the_papers_s4_swing_as_its_maximum():
    s = R.lever_moves()["library"]["il|ppo"]
    assert s["max_abs"] == 100.0 and s["max_scenario"] == "S4"                     # SB3 0.0 against 100.0 under RSL-RL / rl-games
    assert s["deltas"]["skrl|S4"] == 80.0


def test_checkpoint_lever_gpb_ppo_max_is_20_points_and_the_largest_is_crazyflow_td3_s5():
    s = R.lever_moves()["checkpoint"]["gpb|ppo"]
    assert s["max_abs"] == 20.0                                                    # gpb PPO is unchanged by the task fold
    L = {k: v for k, v in R.lever_moves()["checkpoint"].items() if v}
    top = max(L, key=lambda k: L[k]["max_abs"])
    # r73g: the task-reward S5 cells moved the largest checkpoint change from 20 to 46.2 (CrazyFlow TD3 S5, final 21.0, best 67.2)
    # fold-td3 (2026-11-29): the CrazyFlow TD3 rotor cells are in (S5 final 0.4, best 52.6), so the largest is CrazyFlow TD3 S5, 52.2; ProjectAirSim TD3 S5 is 29.8
    assert (top, L[top]["max_abs"], L[top]["max_scenario"]) == ("cf|td3", 52.2, "S5")
    assert sorted(v["max_abs"] for v in L.values())[-2:] == [29.8, 52.2]


def test_redraw_lever_first_redraw_agrees_with_the_e1_report():
    moves = R.redraw_cell_moves(pas=False)                                         # the four stacks the E1 report covers
    rep = json.load(open(os.path.join(R.V6, "e1", "data", "report.json")))
    assert round(max(moves[901].values()), 2) == rep["cell_means"]["max"]          # 5.6, the report's largest cell-mean move
    assert len(moves[901]) == rep["cell_means"]["n"] == 64
    five = R.redraw_cell_moves()                                                   # with pas (2026-10-22): 16 more cells, the four unchanged
    assert {sd: {k: v for k, v in m.items() if k[0] != "pas"} for sd, m in five.items()} == moves
    assert len(five[901]) == len(five[902]) == 80


def test_colored_levers_are_bounded_and_the_others_raw_points():
    out = R.build(R.CELLS, R.WALL, R.STATIC)["factors"]["protocol_sensitivity"]
    assert out["kind"] == "levers"
    # the redraw, run on all five stacks since 2026-10-22, is shaded with the reward form and the checkpoint rule (the PI, option B)
    assert [lv for lv, v in out["levers"].items() if v["colored"]] == ["reward", "checkpoint", "redraw"]
    for k, vals in out["values"].items():
        for lv in ("reward", "checkpoint", "redraw"):
            assert vals[lv] is None or 0.0 <= vals[lv] <= 1.0, (k, lv)
    # ROTOR: the gym-pybullet PPO redraw is the rotor redraw's (S8 spawn-fix row, 11.6; was the H3 redraw, S8, 5.0)
    assert out["values"]["gpb|ppo"]["checkpoint"] == 0.2 and out["values"]["gpb|ppo"]["redraw"] == 0.116
    assert out["values"]["pas|ppo"]["redraw"] == 0.068 and out["values"]["pas|td3"]["redraw"] == 0.04     # r76: H3 (S5, 4.0)
    assert out["values"]["il|ppo"]["library"] == 100.0                             # raw points, not divided
    raw = out["raw"]["il|ppo"]["library"]
    assert raw["max_scenario"] == "S4" and "signed_mean" in raw and "deltas" in raw
    for lv, v in out["levers"].items():
        assert "largest" in v["note"].lower() or lv == "physics", lv


def test_reward_lever_is_course_minus_harmonized_on_s4_s6_s7(tmp_path):
    rows = []
    for sc, m in (("S4", 30.0), ("S6", 50.0), ("S7", 10.0)):
        rows += [{**row("gpb", sc, "ppo", s, 100.0, kind="harm"), "compl": 0.0} for s in SEEDS]   # arrives (Reach 100), never completes
        rows += [row("gpb", sc, "ppo", s, m, kind="course") for s in SEEDS]
    rows += full("gpb", "ppo", 0.0)[:5]
    course = R.load_cells(write_cells(tmp_path, rows))
    harm = R.load_cells(write_cells(tmp_path, rows), kind="harm")
    s = R.lever_reward(course, harm, "gpb", "ppo")
    assert s["max_abs"] == 50.0 and s["max_scenario"] == "S6" and s["signed_mean"] == 30.0
    assert R.lever_reward(course, harm, "cf", "ppo") is None


def test_checkpoint_lever_is_best_minus_final(tmp_path):
    rows = [row("gpb", f"S{i}", "ppo", s, 10.0, rule="final") for i in range(1, 9) for s in SEEDS]
    rows += [row("gpb", f"S{i}", "ppo", s, 10.0 + (i if i != 3 else -9.0), rule="best") for i in range(1, 9) for s in SEEDS]
    C = R.load_cells(write_cells(tmp_path, rows))
    s = R.lever_checkpoint(C, "gpb", "ppo")
    assert s["max_abs"] == 9.0 and s["max_scenario"] == "S3" and s["deltas"]["S3"] == -9.0   # S8 moves by 8, S3 by -9
    assert R.lever_checkpoint(C, "gpb", "td3") is None


def test_redraw_lever_is_largest_cell_move_over_the_redraws():
    moves = {901: {("gpb", "S1", "ppo"): 2.0, ("gpb", "S5", "ppo"): 5.0}, 902: {("gpb", "S1", "ppo"): 4.0, ("gpb", "S5", "ppo"): 1.0}}
    s = R.lever_redraw(moves, "gpb", "ppo")
    assert s["max_abs"] == 5.0 and s["max_scenario"] == "S5" and s["deltas"] == {"S1": 4.0, "S5": 5.0}
    assert R.lever_redraw(moves, "pas", "ppo") is None


def _e23(c, completion, nocontact, safe, headline):
    e3 = {"cells": {}}
    e2 = {"headline": {}}
    for sc in ("S5", "S6", "S7"):
        e3["cells"][f"{c}_{sc}_ppo"] = {"completion": {"mean": completion[sc]}, "safe_completion@0.15": {"mean": safe[sc]},
                                        "completion_native_nocontact": None if nocontact[sc] is None else {"mean": nocontact[sc]}}
        e2["headline"][f"{c}_{sc}_ppo"] = headline[sc]
    return e2, e3


def test_contact_lever_uses_the_completion_field_of_the_same_episodes():
    e2, e3 = _e23("cf", {"S5": 69.0, "S6": 46.6, "S7": 92.6}, {"S5": None, "S6": 46.6, "S7": 9.4},
                  {"S5": 69.0, "S6": 32.4, "S7": 0.0}, {"S5": 69.2, "S6": 46.6, "S7": 9.4})
    s = R.lever_contact(e2, e3, "cf", "ppo")
    # S5 is measured against E3's completion (69.0), not the E2 Reach headline (69.2): S5 is unchanged by the rule
    assert s["deltas"]["S5"] == 0.0 and s["deltas"]["S6"] == -14.2 and s["deltas"]["S7"] == -9.4
    assert s["max_abs"] == 14.2 and s["max_scenario"] == "S6"
    assert R.lever_contact(e2, e3, "pas", "ppo") is None


def test_contact_lever_without_a_native_counter_falls_back_to_the_matrix_headline():
    e2, e3 = _e23("il", {"S5": 0.0, "S6": 0.0, "S7": 0.0}, {"S5": None, "S6": 0.0, "S7": None},
                  {"S5": 0.0, "S6": 0.0, "S7": 0.0}, {"S5": 0.0, "S6": 0.0, "S7": 0.0})
    assert R.lever_contact(e2, e3, "il", "ppo")["max_abs"] == 0.0


def test_library_lever_is_largest_cell_against_sb3():
    rows = []
    for sc in (f"S{i}" for i in range(1, 9)):
        for lib, v in (("sb3", 0.0), ("rsl_rl", 10.0), ("skrl", -20.0 if sc != "S4" else -45.0), ("rl_games", 30.0)):
            for s in SEEDS:
                rows.append({"library": lib, "scenario": sc, "rule": "final", "seed": s, "metric": "m", "value": str(v)})
    s = R.lever_library(rows)
    assert s["max_abs"] == 45.0 and s["max_cell"] == "skrl|S4" and s["max_scenario"] == "S4"


def test_recipe_lever_is_largest_reference_minus_matrix_change():
    means = {("A", f"S{i}"): 10.0 for i in range(1, 9)} | {("B", f"S{i}"): 30.0 for i in range(1, 9)}
    means[("B", "S8")] = 80.0
    s = R.lever_recipe(means)
    assert s["max_abs"] == 70.0 and s["max_scenario"] == "S8"


def test_build_passes_cells_path_through_to_the_levers(tmp_path):
    rows = full("gpb", "ppo", 0.0) + full("gpb", "td3", 0.0)
    rows += [{**r, "rule": "best"} for r in rows]                                   # best = final everywhere: the checkpoint lever is 0
    cells = write_cells(tmp_path, rows)
    means = {(c, f"S{i}"): 0.0 for c in "AB" for i in range(1, 9)}
    out = R.build(cells, R.WALL, R.STATIC, recipe_means=means, redraw_moves={901: {}})["factors"]
    assert out["coverage"]["values"]["gpb|ppo"] == [0, 0] and out["coverage"]["values"]["cf|ppo"] is None
    ps = out["protocol_sensitivity"]
    assert ps["raw"]["gpb|ppo"]["checkpoint"]["max_abs"] == 0.0                   # the real data gives 20.0
    assert ps["values"]["gpb|ppo"]["checkpoint"] == 0.0 and ps["raw"]["cf|ppo"]["checkpoint"] is None


def test_contract_match_real_data():
    S = json.load(open(R.STATIC))
    c = {s: R.contract_match(s, S) for s in R.STACKS}
    assert all(c[s]["thrust_pct"] < 0.1 for s in R.STACKS)                          # "within 0.1 % of the vehicle weight"
    assert c["cf"]["angacc_pct"] is None                                            # attitude loop: peaks, not held to the target
    assert all(c[s]["angacc_pct"] < 4.0 for s in ("gpb", "fm", "il", "pas"))        # "within 4 %"
    assert all("lag_ok" not in v for v in c.values())                               # raw time constant, no pass/fail flag
    assert c["cf"]["tau_s"] == 0.0535 and c["cf"]["tau_spin_down_s"] == 0.072
    assert c["cf"]["tau_note"] == "library reference rotor, disclosed"
    assert (c["gpb"]["tau_s"], c["fm"]["tau_s"], c["il"]["tau_s"]) == (0.0662, 0.0666, 0.0649)
    assert c["pas"]["tau_s"] is None and c["pas"]["tau_configured_s"] == 0.0649      # configured, not measured (supplement note c)
    # r07 (2026-12-01): the rotor-level rows. CrazyFlow per-rotor: angular authority held to the target (yaw 1.475%) and the pre-check's M5 rotor times;
    # IsaacLab IL-R: the gated arm-R wrench check (roll 3.685%, thrust 0.0147% of weight, lag fit 0.0649 s)
    r = {s: R.contract_match(s, S, rotor=True) for s in ("cf", "il")}
    assert (r["cf"]["angacc_pct"], r["cf"]["tau_s"], r["cf"]["tau_spin_down_s"]) == (1.475, 0.0583, 0.0625)
    assert (r["il"]["thrust_pct"], r["il"]["angacc_pct"], r["il"]["tau_s"]) == (0.0147, 3.685, 0.0649)


# --- static, cited factors ---------------------------------------------------------------------------------------------------
def _cited(src):
    return isinstance(src, str) and len(src) > 8 and any(t in src for t in ("/", "http", ".tex", ".md", ".py", ".json", ".hpp", ".bib"))


def test_every_static_value_has_a_source():
    S = json.load(open(R.STATIC))
    assert S["factors"]
    n = 0
    for fid, f in S["factors"].items():
        assert f["block"] and f["kind"] and f["values"], fid
        for key, items in f["values"].items():
            assert key.split("|")[0] in R.STACKS, (fid, key)
            seen = {}
            for item, cell in items.items():
                assert set(cell) >= {"value", "source"}, (fid, key, item)
                assert _cited(cell["source"]), (fid, key, item, cell.get("source"))     # a path, a URL or a bib key
                assert cell["source"] not in seen, (fid, key, item, "same source as", seen[cell["source"]])
                seen[cell["source"]] = item
                n += 1
    assert n > 100
    for sim, items in S["contract_notes"].items():
        assert sim in R.STACKS
        for item, cell in items.items():
            assert _cited(cell["source"]) and cell["value"] is not None, (sim, item)


def test_no_checklist_value_is_null():
    S = json.load(open(R.STATIC))
    for fid, f in S["factors"].items():
        if f["kind"] != "checklist":
            continue
        for key, items in f["values"].items():
            assert set(items) == set(f["items"]), (fid, key)
            for item, cell in items.items():
                assert cell["value"] is not None, (fid, key, item)
                if item != "command level":
                    assert isinstance(cell["value"], bool), (fid, key, item, cell["value"])


def test_dropped_items_and_factors_stay_dropped():
    S = json.load(open(R.STATIC))
    assert "patches" not in S["factors"]
    for f in S["factors"].values():
        assert "reported real-flight experiments" not in f.get("items", [])
    assert "gyroscopic (propeller)" in S["factors"]["completeness"]["items"]
    assert S["factors"]["completeness"]["values"]["fm"]["gyroscopic (propeller)"]["value"] is False
    assert S["factors"]["completeness"]["values"]["cf"]["gyroscopic (propeller)"]["value"] is True
    assert "main branch" not in json.dumps(S)                                       # ProjectAirSim is v1.0.1, the pinned tag
    assert "v1.0.1" in S["factors"]["sensing"]["values"]["pas"]["LiDAR"]["source"]


def test_static_factors_cover_all_five_stacks():
    S = json.load(open(R.STATIC))
    for fid in ("sensing", "hardware_path", "requirements", "completeness"):
        assert {k.split("|")[0] for k in S["factors"][fid]["values"]} == set(R.STACKS), fid
    keys = set(S["factors"]["reproducibility"]["values"])
    assert keys == {f"{s}|{a}" for s in R.STACKS for a in R.ALGOS}                  # pas TD3's eval-repeat mark since 2026-10-22


def test_build_output_shape_and_json_roundtrip():
    out = R.build(R.CELLS, R.WALL, R.STATIC)
    assert out["stacks"] == R.STACKS and out["algos"] == R.ALGOS
    assert set(out["factors"]) == {"coverage", "se", "contact_share", "wallclock", "forgiveness", "reproducibility",
                                   "protocol_sensitivity", "contract_match", "sensing", "hardware_path", "requirements", "completeness",
                                   "camera_obstacles", "imu_noise"}
    for fid, f in out["factors"].items():
        assert {"block", "kind", "values", "note"} <= set(f), fid
    assert out["factors"]["wallclock"]["values"]["pas|td3"]["median_h"] == 13.3235                # r73g: task-matrix cohort (walltime_v6)
    assert out["factors"]["reproducibility"]["values"]["pas|td3"] == {"eval_deterministic": True,   # 2026-10-22; training: open
                                                                      "train_deterministic": False}  # since 2026-10-22, was a dash
    assert out["factors"]["contact_share"]["values"]["pas|ppo"] == 0.544           # r76: S5/S7 from the H3 task-reward re-score
    assert out["factors"]["contact_share"]["values"]["pas|td3"] == 0.15
    # ROTOR: IL-R S7 PPO has no native contact record, so the IsaacLab PPO contact share is missing (was 0.2693, the wrench control)
    assert out["factors"]["contact_share"]["values"]["il|ppo"] is None
    s = out["factors"]["contact_share"]["values"]
    assert all(v is None or 0.0 <= v <= 1.0 for v in s.values())
    assert json.loads(json.dumps(out)) == out


def test_no_safety_wording_and_the_contact_share_note():
    text = open(R.__file__).read() + open(R.STATIC).read()
    assert "safer" not in text.lower() and "safety" not in text.lower()
    n = R.build(R.CELLS, R.WALL, R.STATIC)["factors"]["contact_share"]["note"]
    assert n.startswith("share of S5-S7 episodes within 0.15 m of an obstacle at the final checkpoint; read with coverage, since "
                        "a policy that does not fly has little contact")


def test_floor_scenarios_are_computed_not_listed(tmp_path):
    rows = full("gpb", "ppo", 0.0) + full("cf", "ppo", 0.0)
    rows = [r if r["scenario"] != "S1" else {**r, "head": 100.0} for r in rows]
    C = R.load_cells(write_cells(tmp_path, rows))
    fl = R.floor_scenarios(C)
    assert "S1" not in fl["ppo"] and "S2" in fl["ppo"] and fl["td3"] == []


def test_main_writes_only_where_told(tmp_path):
    out = tmp_path / "rubric.json"
    assert R.main(["--out", str(out)]) == 0
    d = json.load(open(out))
    assert d["factors"]["coverage"]["values"]["gpb|ppo"] == [7, 3]


def test_il_hardware_cells_cite_the_6_0_1_install_evidence_file():
    S = json.load(open(R.STATIC))
    ev = "analysis/inputs/rubric_evidence/il6_extensions_host_A.txt"
    assert os.path.exists(os.path.join(R.ROOT, ev))
    h = S["factors"]["hardware_path"]["values"]["il"]
    for item, want in (("autopilot firmware in the loop (SITL)", False), ("autopilot firmware in the loop (HITL)", False),
                       ("ROS 1", False), ("ROS 2", True)):
        assert h[item]["value"] is want and ev in h[item]["source"], item
    assert "isaacsim-ros1 6.0.1.0 installs no extension" in h["ROS 1"]["source"]
    assert "latest/index.html" not in json.dumps(S)                                 # no longer rests on the docs index


def test_lever_values_are_rounded_to_four_decimals():
    assert R.lever_value("reward", {"max_abs": 39.79999999999999}) == 0.398
    assert R.lever_value("library", {"max_abs": 12.345678}) == 12.3457
    assert R.lever_value("reward", None) is None


def test_contact_note_names_the_il_s7_fallback_and_the_docstring_has_no_patches():
    assert "IsaacLab S7 has none" in R.LEVER_NOTES["contact"][0]
    assert "patches" not in open(R.__file__).read()


# ------------------------------------------------------------------ Task 4: the supplement blocks V6_LEVERS and V6_RUBRIC_CHECKLIST
import re
import shutil


def _lev(max_abs, cell, deltas):
    return {"max_abs": max_abs, "max_cell": cell, "max_scenario": cell.split("|")[-1], "signed_mean": 0.0, "deltas": deltas}


def fake_levers():
    raw = {R.key(s, a): {lv: None for lv in R.LEVERS} for s in R.STACKS for a in R.ALGOS}
    raw["gpb|ppo"].update(reward=_lev(60.0, "S4", {"S4": 60.0, "S6": 51.8, "S7": 25.2}),
                          checkpoint=_lev(9.4, "S4", {"S4": -9.4, "S1": 0.0}),
                          redraw=_lev(8.2, "S8", {"S8": 8.2}),
                          contact=_lev(0.0, "S5", {"S5": 0.0, "S6": 0.0, "S7": 0.0}))
    raw["il|ppo"].update(library=_lev(100.0, "rsl_rl|S4", {"rsl_rl|S4": 100.0, "skrl|S4": 80.0}),
                         recipe=_lev(20.05, "S1", {"S1": 20.05}))
    return {"stacks": R.STACKS, "algos": R.ALGOS, "factors": {"protocol_sensitivity": {"raw": raw}}}


def test_lever_rows_print_signed_largest_change_with_its_scenario():
    rows = R.emit_levers(fake_levers()).splitlines()
    assert len(rows) == 10                                                          # five stacks x two algorithms, paper order
    g = rows[0]
    assert g.startswith("gym-pybullet & PPO & ")
    cells = [c.strip() for c in g.rstrip("\\ ").split("&")]
    assert cells[2:] == ["$-9.4$ (S4)", "8.2 (S8)", "0.0", "--", "--"]   # redraw has no direction; a zero has no scenario; r73g: no reward column
    assert rows[1].startswith(" & TD3 & ") and rows[1].count("--") == 5             # stack named once; not run is a dash
    il = [c.strip() for c in rows[6].rstrip("\\ ").split("&")]
    assert il[0] == "IsaacLab" and il[5:] == ["$+100.0$ (S4)", "$+20.1$ (S1)"]      # half up; library cell names the scenario only
    assert all(r.endswith("\\\\") for r in rows)


def test_lever_columns_follow_the_paper_order_and_skip_physics_until_measured():
    assert R.LEVER_TABLE == ["checkpoint", "redraw", "contact", "library", "recipe"]     # the figure's "lib / rec" order
    assert "reward" not in R.LEVER_TABLE and "reward" in R.LEVERS                  # r73g: the reward lever is computed, not tabled
    assert "physics" not in R.LEVER_TABLE                                            # not run on any stack in this phase


def test_lever_rows_on_the_real_rubric_agree_with_the_figure_values():
    real = json.load(open(R.OUT))
    rows = R.emit_levers(real).splitlines()
    assert len(rows[0].split("&")) == 7 and "reward" not in rows[0]                  # r73g: no reward column
    assert rows[0].split("&")[2].strip() == "$+20.0$ (S4)"                          # gym-pybullet PPO checkpoint form
    # M1 (the PI 2026-11-14): checkpoint, redraw and contact-rule levers are the shared-recipe control's (H3 out_r8, r91: redraw 3.8 on S5 once the layouts are re-drawn too; 1.2 on S6 in out_r7; the
    # contact rule zero by IsaacLab's own 0.15 m rule); library and collection shape keep the script recipe as comparator
    # ROTOR: IL-R's checkpoint and redraw (was $-3.2$ (S5) & 3.8 (S5) & 0.0); its contact rule is missing (S7 has no native record)
    assert rows[6] == r"IsaacLab & PPO & $+5.8$ (S5) & 3.6 (S5) & -- & $+100.0$ (S4) & $+60.0$ (S1) \\"   # r17: the reseeded IsaacLab redraws
    assert rows[8] == r"ProjectAirSim & PPO & $+19.8$ (S1) & 6.8 (S6) & $-13.6$ (S5) & -- & -- \\"   # r76: H3 contact rule
    assert rows[9] == r" & TD3 & $+29.8$ (S5) & 4.0 (S5) & $-1.4$ (S5) & -- & -- \\"               # r76: H3 redraw and contact rule


def fake_checklist():
    S = json.load(open(R.STATIC))
    return {"stacks": R.STACKS, "algos": R.ALGOS,
            "factors": {fid: R._static_factor(S["factors"][fid]) for fid in R.CHECKLIST_FACTORS}}


def test_checklist_rows_mark_presence_cite_each_release_and_print_no_paths():
    text = R.emit_checklist(fake_checklist())
    rows = text.splitlines()
    rel = [r for r in rows if r.startswith("Pinned release")][0]
    for s in R.STACKS:
        for k in R.CITE[s]:
            assert k in rel
    assert "IsaacLab 6.1.14 on Isaac Sim 6.0.1~\\cite{Mittal_2023,isaacSim2025}" in rel
    assert "Flightmare/\\allowbreak{}Flightlib 0.1.0~\\cite{song2021flightmare}" in rel         # breakable in a narrow column
    sitl = [r for r in rows if "(SITL)" in r][0].rstrip("\\ ").split("&")
    assert [c.strip() for c in sitl[1:]] == ["\\cmark", "\\xmark", "\\xmark", "\\xmark", "\\cmark"]   # gpb Betaflight, pas PX4
    hitl = [r for r in rows if "(HITL)" in r][0].rstrip("\\ ").split("&")
    assert [c.strip() for c in hitl[1:]] == ["\\xmark", "\\xmark", "\\xmark", "\\xmark", "\\cmark"]
    assert "--" not in text                                                          # no checklist cell is unknown
    assert not re.search(r"\.(py|json|md|txt|cpp|hpp)\b|docs/|https?://|~/", text)   # sources stay in the repository
    assert not re.search(r"\b(v6|pas|host_A|resultsV3|lane|arm|gpb|cf|fm|il)\b", text.replace("\\cite{", "").lower())
    for grp in ("Requirements", "Hardware path", "Sensing", "Physics-model completeness (as run here)"):
        assert any(grp in r and r.startswith("\\multicolumn") for r in rows), grp


def test_checklist_cite_keys_exist_in_the_bibliography():
    bib = open(os.path.join(R.ROOT, "opendiscovery_ai", "refs.bib"), encoding="utf-8").read()
    for keys in R.CITE.values():
        for k in keys:
            assert re.search(r"@\w+\{" + re.escape(k) + ",", bib), k


def _supp(tmp_path, body):
    p = tmp_path / "supp.tex"
    p.write_text("intro\n" + body + "outro\n", encoding="utf-8")
    return str(p)


MARKERS = "".join(f"%% V6_{n}_BEGIN (generated by analysis/rubric_v6.py; do not edit by hand)\nold row\n%% V6_{n}_END\n"
                  for n in ("LEVERS", "SE"))     # r15: V6_RUBRIC_CHECKLIST is retired (the checklist table left the supplement)


def test_paste_writes_both_blocks_and_check_then_passes(tmp_path):
    p = _supp(tmp_path, MARKERS)
    assert R.main(["--check", "--supp", p]) == 1                                     # drift: the placeholder rows
    assert R.main(["--paste", "--supp", p]) == 0
    t = open(p, encoding="utf-8").read()
    real = json.load(open(R.OUT))
    assert R.emit_levers(real) in t and R.emit_se(real) in t          # r15: the checklist block is retired
    assert t.startswith("intro\n") and t.endswith("outro\n") and "old row" not in t
    assert R.main(["--check", "--supp", p]) == 0
    assert R.main(["--paste", "--supp", p]) == 0 and open(p, encoding="utf-8").read() == t   # idempotent


def test_check_fails_on_a_hand_edit_and_on_missing_markers(tmp_path):
    p = _supp(tmp_path, MARKERS)
    R.main(["--paste", "--supp", p])
    t = open(p, encoding="utf-8").read()
    open(p, "w", encoding="utf-8").write(t.replace("$+20.0$ (S4)", "$+21.0$ (S4)"))
    assert R.main(["--check", "--supp", p]) == 1
    q = _supp(tmp_path, "")
    assert R.main(["--check", "--supp", q]) == 1
    assert R.main(["--paste", "--supp", q]) == 1 and open(q, encoding="utf-8").read() == "intro\noutro\n"


def test_retired_checklist_markers_fail_the_check(tmp_path):
    """r15: the checklist table left Online Resource 1; its markers coming back fail --check and --paste writes nothing."""
    p = _supp(tmp_path, MARKERS)
    assert R.main(["--paste", "--supp", p]) == 0 and R.main(["--check", "--supp", p]) == 0
    t = open(p, encoding="utf-8").read()
    old = "%% V6_RUBRIC_CHECKLIST_BEGIN (generated by analysis/rubric_v6.py; do not edit by hand)\nold row\n%% V6_RUBRIC_CHECKLIST_END\n"
    open(p, "w", encoding="utf-8").write(t + old)
    assert R.main(["--check", "--supp", p]) == 1
    assert R.main(["--paste", "--supp", p]) == 1 and open(p, encoding="utf-8").read() == t + old


def test_check_and_paste_refuse_a_stale_rubric_json(tmp_path):
    stale = tmp_path / "rubric.json"
    d = json.load(open(R.OUT))
    d["factors"]["coverage"]["values"]["gpb|ppo"] = [8, 8]
    stale.write_text(json.dumps(d), encoding="utf-8")
    p = _supp(tmp_path, MARKERS)
    assert R.main(["--paste", "--supp", p, "--rubric", str(stale)]) == 1
    assert "old row" in open(p, encoding="utf-8").read()                            # nothing written
    fresh = tmp_path / "fresh.json"
    shutil.copy(R.OUT, fresh)
    assert R.main(["--paste", "--supp", p, "--rubric", str(fresh)]) == 0


def test_real_supplement_blocks_match_the_emit():
    assert R.main(["--check"]) == 0


# ------------------------------------------------------------------- sample efficiency (plan Task 10, 2026-10-22)

def fake_se(tmp_path):
    """Two stack-algorithms in se.json: gpb PPO (3 runs, one reached 50 at 0.5 M) and cf TD3 with no run that has SE."""
    runs = [{"sim": "gpb", "algo": "ppo", "scenario": "S1", "seed": i, "pilot": "PASS", "se": x,
             "t50": ["reached", 500000] if x >= 0.5 else ["censored", None]} for i, x in ((1, 0.9), (2, 0.2), (3, 0.1))]
    runs.append({"sim": "gpb", "algo": "ppo", "scenario": "S4", "seed": 1, "pilot": "PLANT", "se": 0.3, "arm": "course",
                 "t50": ["reached", 2000000]})
    agg = {"gpb_ppo": {"se_iqm": 0.25, "se_iqm_ci95": [0.1, 0.9], "se_mean": 0.375, "se_mean_ci95": [0.1, 0.9], "n_runs": 4,
                       "n_with_se": 4, "n_missing_se": 0, "t50_reached": 2, "t50_censored": 2, "t50_undetermined": 0,
                       "t50_median_step": None, "curve": {"500000": {"mean": 10.0, "n": 4}}},
           "cf_td3": {"se_iqm": None, "n_with_se": 0}}
    p = tmp_path / "se.json"
    p.write_text(json.dumps({"by_stack_algo": agg, "per_run": runs, "refused_payloads": [], "ladder": [500000, 5000000]}))
    return str(p)


def test_se_factor_is_the_iqm_and_none_where_not_measured(tmp_path):
    se = json.load(open(fake_se(tmp_path)))
    assert R.sample_efficiency(se, "gpb", "ppo") == 0.25
    assert R.sample_efficiency(se, "cf", "td3") is None                  # in se.json but no run with SE
    assert R.sample_efficiency(se, "il", "ppo") is None and R.sample_efficiency(se, "pas", "td3") is None
    raw = R.se_raw(se, "gpb", "ppo")
    assert raw["curve"] == {"500000": 10.0} and raw["t50_by_step"] == {"500000": 1, "2000000": 1}
    assert R.se_raw(se, "cf", "td3") is None
    p = R.se_pilot(se)
    assert p["by_sim"] == {"gpb": {"PASS": 3, "PLANT": 1}} and p["course_runs"] == 1 and p["runs"] == 4


def test_build_reads_se_json_and_never_pools(tmp_path):
    out = R.build(R.CELLS, R.WALL, R.STATIC, se_path=fake_se(tmp_path), h3_dir=None)      # r76: the se.json reader without the H3 overlay
    v = out["factors"]["se"]["values"]
    # ROTOR (2026-11-28): the PPO rows come from tables/se_rotor.json whatever se_path says (gpb 0.3744; the fake's 0.25 before), and
    # se_path (with H3) feeds only the untouched TD3 rows; r07: the gpb, cf and IL-R TD3 rows are se_rotor.json's (0.001, 0.0025, 0.0569)
    assert v["gpb|ppo"] == 0.3744 and v["gpb|td3"] == 0.001 and v["cf|td3"] == 0.0025 and round(v["pas|ppo"], 4) == 0.5990   # pas filled 11-28 (was None)
    assert out["factors"]["se"]["block"] == "Outcomes" and out["factors"]["se"]["kind"] == "colored"
    none = R.build(R.CELLS, R.WALL, R.STATIC, se_path=str(tmp_path / "absent.json"), h3_dir=None)
    assert none["factors"]["se"]["values"] == v                                     # an absent se.json changes nothing in rotor mode
    assert {k for k, x in v.items() if k.endswith("|td3") and x is not None} == {"gpb|td3", "cf|td3", "il|td3"}      # r07: the rotor TD3 rows are se_rotor.json's; no other TD3 row without se.json and H3


def test_se_rows_print_three_decimals_intervals_and_the_median():
    rub = {"factors": {"se": {"raw": {R.key(s, a): None for s in R.STACKS for a in R.ALGOS}}}}
    rub["factors"]["se"]["raw"]["cf|ppo"] = {"se_iqm": 0.7415, "se_iqm_ci95": [0.6416000000000001, 0.7954], "se_mean": 0.62405,
                                             "se_mean_ci95": [0.5718, 0.66], "n_with_se": 40, "t50_reached": 28,
                                             "t50_censored": 12, "t50_median_step": 500000.0}
    rub["factors"]["se"]["raw"]["cf|td3"] = dict(rub["factors"]["se"]["raw"]["cf|ppo"], t50_median_step=None, se_iqm=0.0)
    rub["factors"]["se"]["raw"]["gpb|td3"] = dict(rub["factors"]["se"]["raw"]["cf|ppo"], t50_median_step=2750000.0)
    rows = R.emit_se(rub).splitlines()
    assert rows == ["gym-pybullet & TD3 & 40 & 0.742 [0.642, 0.795] & 0.624 [0.572, 0.660] & 28 / 12 & 2.75\\,M \\\\",
                    "CrazyFlow & PPO & 40 & 0.742 [0.642, 0.795] & 0.624 [0.572, 0.660] & 28 / 12 & 0.5\\,M \\\\",
                    " & TD3 & 40 & 0.000 [0.642, 0.795] & 0.624 [0.572, 0.660] & 28 / 12 & not reached \\\\"]


def test_real_se_values_pin_today():
    v = json.load(open(R.OUT))["factors"]["se"]["values"]
    got = {k: (None if x is None else round(x, 4)) for k, x in v.items()}
    # r76: the 40 runs per column with the task-reward S5/S7/S8 ladder of the H3 bundle
    # ROTOR (se/build_se_rotor.py): gpb 0.3687 -> 0.3744, cf 0.8399 -> 0.5913 (per rotor), il 0.1396 -> 0.165 (IL-R); the pending TD3
    # rows (gpb 0.001, cf 0.1935) -> None; Flightmare (untouched) keeps 0.4311 / 0.0038
    assert got == {"gpb|ppo": 0.3744, "gpb|td3": 0.001, "cf|ppo": 0.5913, "cf|td3": 0.0025, "fm|ppo": 0.4311, "fm|td3": 0.0038,
                   "il|ppo": 0.165, "il|td3": 0.0569, "pas|ppo": 0.599, "pas|td3": None}      # pas|ppo None -> 0.599 (ladder folded 11-28)


def test_coverage_aligned_counts_only_the_unflagged_scenarios():
    """r46 (review 2026-11-01): the count of five leaves out exactly the flagged S5, S7 and S8."""
    assert R.FLAGGED == ("S5", "S7", "S8") and R.ALIGNED == ["S1", "S2", "S3", "S4", "S6"]
    C = {}
    for sc in R.SCEN:                      # one stack and algorithm: every seed high on S5/S7/S8 only, plus S1
        hi = sc in ("S1", "S5", "S7", "S8")
        C[("gpb", sc, "ppo", "final")] = {s: {"head": 100.0 if hi else 0.0} for s in ("1", "2", "3", "4", "5")}
    assert R.coverage(C, "gpb", "ppo") == (4, 4)
    assert R.coverage(C, "gpb", "ppo", R.ALIGNED) == (1, 1)


def test_script_rows_are_skipped_by_default_and_replace_the_control_with_script_true(tmp_path):
    """M1 (the PI 2026-11-14): rows of kind script_<kind> (IsaacLab PPO's script recipe beside the shared-recipe control) never enter the
    paper's selection; load_cells(script=True) reads each as its <kind> and lets it replace the control row of the same key only."""
    rows = full("gpb", "ppo", 80.0) + full("il", "ppo", 60.0)
    rows += [dict(row("il", f"S{i}", "ppo", s, 10.0), kind="script_" + row("il", f"S{i}", "ppo", s, 0.0)["kind"])
             for i in range(1, 9) for s in SEEDS]
    path = write_cells(tmp_path, rows)
    C = R.load_cells(path)
    assert all(float(r["head"]) == 60.0 for r in C[("il", "S1", "ppo", "final")].values())          # the control, script rows skipped
    assert all(not r["kind"].startswith("script_") for v in C.values() for r in v.values())
    Cs = R.load_cells(path, script=True)
    assert all(float(r["head"]) == 10.0 for r in Cs[("il", "S1", "ppo", "final")].values())         # the script rows replace it
    assert all(float(r["head"]) == 10.0 for r in Cs[("il", "S4", "ppo", "final")].values())         # a course key too
    assert all(r["kind"] in ("harm", "course") for v in Cs.values() for r in v.values())           # read under their own kind
    assert all(float(r["head"]) == 80.0 for r in Cs[("gpb", "S1", "ppo", "final")].values())        # other stacks untouched
    assert R.load_cells(path, script=True, kind="harm")[("il", "S1", "ppo", "final")]["1"]["head"] in ("10.0", 10.0)


# --- r94 step F (2026-11-24): the Flightmare collection-shape lever and the two measured Deployment rows -------------------------------
import copy
import pytest


def test_fm_shape_lever_is_r1_minus_the_same_host_base_and_is_20_on_s3():
    rd = R.fm_shape_readout()
    assert set(rd) == {"S3", "S5"} and all(len(rd[sc][k]) == 5 for sc in rd for k in ("base", "R1", "R2"))
    s = R.lever_shape(rd)
    assert (s["max_abs"], s["max_scenario"]) == (20.0, "S3")
    assert s["deltas"] == {"R1|S3": 20.0, "R1|S5": -3.0}                       # R2 (minibatch 4096) is another lever and is not read
    assert R.lever_moves()["shape"]["fm|ppo"]["max_abs"] == 20.0


def test_fm_shape_is_computed_from_the_seeds_not_typed(tmp_path):
    text = open(R.FMR_READOUT, encoding="utf-8").read()
    q = tmp_path / "bad_mean.txt"
    q.write_text(text.replace("0.0  0.0  0.0  0.0  100.0   mean 20.0", "0.0  0.0  0.0  0.0  100.0   mean 25.0", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="the seeds average"):
        R.fm_shape_readout(str(q))
    r = tmp_path / "bad_diff.txt"
    r.write_text(text.replace("(difference +20.0 points", "(difference +40.0 points", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="difference"):
        R.fm_shape_readout(str(r))
    t = tmp_path / "no_row.txt"
    t.write_text(text.replace("R1 16 x 512, minibatch 256 ", "R9 16 x 512, minibatch 256 "), encoding="utf-8")
    with pytest.raises(ValueError, match="no row"):
        R.fm_shape_readout(str(t))


def test_the_shape_lever_prints_in_the_collection_shape_column_of_the_supplement_table():
    """r100: Flightmare PPO's 16x512 against 4x2048 is a Collection shape cell of stab:levers beside IsaacLab's reference against script recipe."""
    assert "shape" in R.LEVERS and "shape" not in R.LEVER_TABLE
    raw = R.build()["factors"]["protocol_sensitivity"]["raw"]
    assert R.lever_cell("recipe", raw["fm|ppo"]["shape"]) == "$+20.0$ (S3)"
    rows = R.emit_levers({"factors": {"protocol_sensitivity": {"raw": raw}}}).splitlines()
    fm = next(r for r in rows if r.startswith("Flightmare & PPO"))
    il = next(r for r in rows if r.startswith("IsaacLab & PPO"))
    assert fm.endswith("& -- & $+20.0$ (S3) \\\\") and il.endswith("$+100.0$ (S4) & $+60.0$ (S1) \\\\")
    assert next(r for r in rows if r.startswith("gym-pybullet & PPO")).endswith("& -- & -- \\\\")      # no other stack has a collection-shape cell


def test_camera_obstacles_follow_the_step0_records():
    got = {s: R.camera_obstacles(s)["imaged"] for s in R.STACKS}
    assert got == {"gpb": True, "cf": False, "fm": None, "il": False, "pas": False}
    assert R.camera_obstacles("fm")["depth"] == "cannot_read"


def test_camera_obstacles_refuse_a_mixed_or_mislabelled_record(tmp_path):
    for sim, rel in R.STEP0_FILE.items():
        d = tmp_path / os.path.dirname(rel)
        d.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(open(os.path.join(R.STEP0, rel), encoding="utf-8").read(), encoding="utf-8")
    assert R.camera_obstacles("gpb", str(tmp_path))["imaged"] is True
    rec = json.load(open(tmp_path / R.STEP0_FILE["gpb"]))
    rec["summary"]["rgb"] = "does_not_image"
    (tmp_path / R.STEP0_FILE["gpb"]).write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="has no rule"):
        R.camera_obstacles("gpb", str(tmp_path))
    rec["summary"].update(rgb="images", both_image=False)
    (tmp_path / R.STEP0_FILE["gpb"]).write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="both_image"):
        R.camera_obstacles("gpb", str(tmp_path))
    rec["stack"] = "cf"
    (tmp_path / R.STEP0_FILE["gpb"]).write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="not 'gpb'"):
        R.camera_obstacles("gpb", str(tmp_path))


def imu_inputs():
    return R.load_sensor_records(), json.load(open(R.IMU_READOUT, encoding="utf-8"))


def test_imu_noise_words_follow_the_readout():
    S, rd = imu_inputs()
    got = {s: R.imu_noise(s, S, rd)["label"] for s in R.STACKS}
    assert got == {"gpb": "no IMU", "cf": "no IMU", "fm": "no IMU", "il": "none", "pas": "MEMS level"}
    assert R.imu_noise("pas", S, rd)["max_ratio"] == 1.195                          # the Allan-scale ratio, 1.01 to 1.19 over the six axes and two recordings


def test_imu_rule_is_guarded_on_both_sides():
    S, rd = imu_inputs()
    rd2 = copy.deepcopy(rd)
    for r in rd2["rows"]:
        if r["recording"] == "imu_pas_example" and r["sensor"] == "gyro" and r["axis"] == "x":
            r["ratio"] = 1.3                                                          # beyond MEMS_RATIO: no word
    with pytest.raises(ValueError, match="neither ideal nor at MEMS level"):
        R.imu_noise("pas", S, rd2)
    rd3 = copy.deepcopy(rd)
    for r in rd3["rows"]:
        if r["recording"] == "imu_pas_defaults" and r["sensor"] == "accel":
            r["label_asis"] = "above"                                                 # outside the data sheet as it stands
    with pytest.raises(ValueError, match="neither ideal nor at MEMS level"):
        R.imu_noise("pas", S, rd3)
    rd4 = copy.deepcopy(rd)
    for r in rd4["rows"]:
        if r["recording"] == "imu_il" and r["sensor"] == "gyro" and r["axis"] == "z":
            r["sim"] = 1e-6                                                           # no longer ideal
    with pytest.raises(ValueError):
        R.imu_noise("il", S, rd4)
    rd5 = copy.deepcopy(rd)
    rd5["rows"] = [r for r in rd5["rows"] if not (r["recording"] == "imu_il" and r["axis"] == "x")]
    with pytest.raises(ValueError, match="noise-density rows"):
        R.imu_noise("il", S, rd5)                                                     # a missing axis is refused, not skipped
    S2 = copy.deepcopy(S)
    S2["gpb"]["sensors"]["imu"]["status"] = "runs"
    with pytest.raises(ValueError, match="no recording"):
        R.imu_noise("gpb", S2, rd)
    del S2["gpb"]
    with pytest.raises(ValueError, match="no sensor-check record"):
        R.imu_noise("gpb", S2, rd)


def test_the_noise_off_control_never_decides_the_pas_word():
    S, rd = imu_inputs()
    rd2 = copy.deepcopy(rd)
    for r in rd2["rows"]:
        if r["control"]:
            r["ratio"], r["label_asis"] = 9.0, "above"
    assert R.imu_noise("pas", S, rd2)["label"] == "MEMS level"


def test_build_carries_the_measured_rows_with_their_sources():
    f = R.build()["factors"]
    assert f["camera_obstacles"]["values"]["gpb"]["source"].endswith("step0/data/gpb/gpb_step0.json")
    assert f["imu_noise"]["values"]["pas"]["source"].endswith("imu_step1_readout.json")
    assert f["protocol_sensitivity"]["values"]["fm|ppo"]["shape"] == 20.0 and f["protocol_sensitivity"]["values"]["fm|ppo"]["recipe"] is None
