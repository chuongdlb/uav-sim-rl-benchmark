"""emit_v6_stats.py: Holm's step-down correction, k-of-5, the seed bootstrap, the attained/reliable counts, and --check.

    .venv/bin/python -m pytest tests/analysis/test_emit_v6_stats.py -q

Every test runs on constructed cells and tmp files; no results path is named or read. The real tables are checked by
`emit_v6_stats.py --check`.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_v6_scoring as S  # noqa: E402
import emit_v6_stats as T  # noqa: E402
import emit_v6_tables as E  # noqa: E402

# The paper's profile counts at 50, final checkpoint: attained (reliable) of 8 scenarios, per stack.
PAPER = {"ppo": {"gpb": (7, 3), "cf": (6, 3), "fm": (4, 3), "il": (2, 0), "pas": (5, 4)},
         "td3": {"gpb": (1, 1), "cf": (4, 2), "fm": (1, 1), "il": (2, 1), "pas": (1, 0)}}
WALL = {f"{s}_{a}": {"median_h": 1.0} for s in E.SIMS_ALL for a in E.ALGOS}


def seeds_for(att, rel, hi=100.0, lone=60.0):
    """Eight scenarios' five seeds: `rel` scenarios with every seed at hi, `att - rel` with one seed at `lone`, the rest zero.
    r97 (referee T1): an attained-only cell that falls on S5 or S6 (positions 5 and 6) must also clear the blind floor, so there the
    seed split is four at hi and one at zero (mean 80, above every floor + 10 of the PID record) instead of the lone seed."""
    out = [(hi,) * 5] * rel + [(0.0, 0.0, 0.0, 0.0, lone)] * (att - rel)
    out = [(hi, hi, hi, hi, 0.0) if (i in (4, 5) and v == (0.0, 0.0, 0.0, 0.0, lone)) else v for i, v in enumerate(out)]
    return out + [(0.0,) * 5] * (8 - len(out))


def fake_five(counts=PAPER, over=None):
    """A complete five-stack cell dict (the shape of emit_v6_tables.cells); over {(sim, sc, al): five values} replaces cells."""
    C = {}
    for al in E.ALGOS:
        for st in E.SIMS_ALL:
            att, rel = counts[al][st]
            rows = seeds_for(att, rel)
            for sc, v in zip(E.SCEN, rows):
                v = (over or {}).get((st, sc, al), v)
                C[(st, sc, al)] = {r: {"per_seed": dict(zip(E.SEEDS, v))} for r in E.RULES}
    return C


REAL_BOOT = {"test_bootstrap_is_deterministic_with_the_fixed_seed_and_independent_of_call_order",
             "test_bootstrap_interval_brackets_the_mean_and_collapses_on_identical_values"}


@pytest.fixture(autouse=True)
def _fast_bootstrap(request, monkeypatch):
    """build() makes 160 bootstraps; the tests that go through it use 1,000 resamples. The tests that pin interval values call
    bootstrap_ci directly with the module's N_BOOT (REAL_BOOT)."""
    if request.node.name not in REAL_BOOT:
        monkeypatch.setattr(T, "N_BOOT", 1000)


# ------------------------------------------------------------------------------------------------ Holm
def test_holm_step_down_on_a_hand_computed_example():
    # m = 4; ascending 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04; the running maximum lifts the last to 0.06
    got = T.holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert got == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_keeps_the_input_order():
    assert T.holm_adjust([0.6, 0.7]) == [1.0, 1.0]
    assert T.holm_adjust([0.04]) == [0.04]
    assert T.holm_adjust([0.5, 0.001, 0.2]) == pytest.approx([0.5, 0.003, 0.4])       # 0.001 x3, 0.2 x2 = 0.4, 0.5 x1 = 0.5 (max with 0.4)


def test_holm_hand_example_with_ties():
    # three equal p values 0.02: x3 = 0.06, then 0.02 x2 = 0.04 (lifted to 0.06), then 0.02 x1 (lifted to 0.06)
    assert T.holm_adjust([0.02, 0.02, 0.02]) == pytest.approx([0.06, 0.06, 0.06])


def test_smallest_attainable_p_is_two_over_252_and_it_is_what_perm_p_gives_at_full_separation():
    assert T.P_MIN_ATTAINABLE == pytest.approx(2 / 252)
    assert S.perm_p([100.0] * 5, [0.0] * 5) == pytest.approx(2 / 252)


def test_a_five_stack_row_cannot_survive_holm_and_the_flag_is_computed_not_assumed():
    # five stacks at 0, 25, 50, 75, 100 on every seed: every one of the 10 pairs has p = 2/252 and a margin of at least 25
    row = {st: [v] * 5 for st, v in zip(E.SIMS_ALL, (0.0, 25.0, 50.0, 75.0, 100.0))}
    r = T.row_summary(row)
    assert r["n_pairs"] == 10 and r["n_detected"] == 10 and r["n_holm"] == 0
    assert r["p_min_observed"] == pytest.approx(2 / 252) and r["holm_first_threshold"] == pytest.approx(0.005)
    assert r["cannot_survive"] is True
    # two stacks: one pair, the first threshold is 0.05 and 2/252 passes it, so the same separation survives Holm
    r2 = T.row_summary({"gpb": [0.0] * 5, "cf": [100.0] * 5})
    assert r2["n_pairs"] == 1 and r2["n_detected"] == 1 and r2["n_holm"] == 1 and r2["cannot_survive"] is False
    assert r2["holm_first_threshold"] == pytest.approx(0.05)


def test_the_uncorrected_count_equals_the_papers_detected_pairs():
    row = {"gpb": [0.0] * 5, "cf": [100.0] * 5, "fm": [50.0, 40.0, 60.0, 55.0, 45.0], "il": [0.0] * 5, "pas": [0.0, 1.0, 0.0, 0.0, 0.0]}
    assert T.row_summary(row)["n_detected"] == len(S.detected_pairs(row))


def test_a_pair_inside_the_margin_is_not_detected_even_with_a_small_p():
    row = {"gpb": [50.0, 50.0, 50.0, 50.0, 50.0], "cf": [57.0] * 5}                  # p = 2/252, difference 7 < 10
    r = T.row_summary(row)
    assert r["n_detected"] == 0 and r["n_holm"] == 0


# ------------------------------------------------------------------------------------------------ k-of-5 and sample SD
def test_k_of_5_counts_seeds_at_or_above_the_threshold_inclusive():
    assert T.k_of_5([50.0, 49.9, 100.0, 0.0, 50.0]) == 3
    assert T.k_of_5([0.0] * 5) == 0 and T.k_of_5([60.0] * 5) == 5
    assert T.k_of_5([40.0, 41.0, 39.0, 60.0, 55.0], 55.0) == 2


def test_cell_stats_use_the_sample_sd_with_divisor_n_minus_one():
    c = T.cell_stats([0.0, 0.0, 0.0, 0.0, 100.0])
    assert c["mean"] == 20.0 and c["sd"] == pytest.approx(44.72135955) and c["k"] == 1 and c["n"] == 5
    assert T.cell_stats([7.0] * 5)["sd"] == 0.0


# ------------------------------------------------------------------------------------------------ bootstrap
def test_bootstrap_is_deterministic_with_the_fixed_seed_and_independent_of_call_order():
    v = [0.0, 25.0, 50.0, 75.0, 100.0]
    a = T.bootstrap_ci(v)
    T.bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])           # another cell in between does not move this one
    assert T.bootstrap_ci(v) == a == (20.0, 80.0)
    assert T.BOOT_SEED == 20261029 and T.N_BOOT == 200000
    assert T.bootstrap_ci([0.0, 0.0, 0.0, 0.0, 100.0]) == (0.0, 60.0)


def test_bootstrap_interval_brackets_the_mean_and_collapses_on_identical_values():
    lo, hi = T.bootstrap_ci([10.0, 20.0, 30.0, 40.0, 95.0])
    assert lo <= 39.0 <= hi
    assert T.bootstrap_ci([42.0] * 5) == (42.0, 42.0)
    c = T.cell_stats([10.0, 20.0, 30.0, 40.0, 95.0])
    assert (c["ci_lo"], c["ci_hi"]) == (round(lo, 1), round(hi, 1))


# ------------------------------------------------------------------------------------------------ counts
def test_the_count_function_reproduces_the_papers_attained_and_reliable_counts():
    C = fake_five()
    for al in E.ALGOS:
        for st in E.SIMS_ALL:
            got = T.attained_reliable(C, st, al)[:2]
            assert got == PAPER[al][st], (al, st)


def test_the_counts_agree_with_the_scoring_profile_and_the_cross_check_flags_a_difference(monkeypatch):
    C = fake_five()
    assert T.cross_check_profile(C, WALL) == []
    real = S.profile
    monkeypatch.setattr(S, "profile", lambda C_, w: {k: (v[0] + 1,) + v[1:] if k == ("fm", "ppo") else v for k, v in real(C_, w).items()})
    assert any("fm ppo" in p for p in T.cross_check_profile(C, WALL))


def test_threshold_sensitivity_moves_only_the_cells_near_the_threshold():
    over = {("gpb", "S1", "ppo"): (45.0, 0.0, 0.0, 0.0, 0.0),        # attained at 40 only
            ("gpb", "S2", "ppo"): (55.0, 0.0, 0.0, 0.0, 0.0),        # attained at 40, 50, 55
            ("gpb", "S3", "ppo"): (58.0, 58.0, 58.0, 58.0, 58.0)}    # attained and reliable up to 58
    zero = {"ppo": {s: (0, 0) for s in E.SIMS_ALL}, "td3": {s: (0, 0) for s in E.SIMS_ALL}}
    C = fake_five(zero, over)
    got = {t: T.attained_reliable(C, "gpb", "ppo", t)[:2] for t in (40.0, 50.0, 55.0, 60.0)}
    assert got == {40.0: (3, 1), 50.0: (2, 1), 55.0: (2, 1), 60.0: (0, 0)}
    assert T.attained_reliable(C, "cf", "ppo", 40.0)[:2] == (0, 0)


def test_the_blind_floor_rule_applies_on_s5_and_s6_only_and_at_every_seed_threshold():
    """r97 (referee T1): S5 and S6 count only with a five-seed mean at least 10 points above the stack's blind floor (Flightmare S5 38,
    CrazyFlow S6 43, gym-pybullet S5 22), whatever the seed threshold; other scenarios keep the seed-only rule."""
    over = {("fm", "S5", "ppo"): (100.0, 0.0, 0.0, 0.0, 0.0),            # a seed at 100, mean 20 < 48: not attained
            ("fm", "S1", "ppo"): (100.0, 0.0, 0.0, 0.0, 0.0),            # the same shape on S1 is attained
            ("cf", "S6", "ppo"): (60.0, 60.0, 60.0, 60.0, 0.0),          # mean 48 < 53: not attained although four seeds pass 50
            ("gpb", "S5", "ppo"): (60.0, 60.0, 60.0, 60.0, 0.0),         # mean 48 >= 22 + 10: attained
            ("fm", "S6", "ppo"): (100.0, 100.0, 0.0, 0.0, 0.0)}          # mean 40 >= 3 + 10: attained (Flightmare's S6 floor is 3)
    zero = {"ppo": {s: (0, 0) for s in E.SIMS_ALL}, "td3": {s: (0, 0) for s in E.SIMS_ALL}}
    C = fake_five(zero, over)
    for thr in T.THRESHOLDS:
        assert T.attained_reliable(C, "fm", "ppo", thr)[2] == ["S1", "S6"], thr      # S5 (mean 20) is out, S1 and S6 are in
        assert T.attained_reliable(C, "cf", "ppo", thr)[2] == [], thr               # the margin is on the mean, not on the seed threshold
    assert T.attained_reliable(C, "gpb", "ppo", 50.0)[2] == ["S5"] and T.attained_reliable(C, "gpb", "ppo", 60.0)[2] == ["S5"]
    assert T.attained_reliable(C, "gpb", "ppo", 61.0)[2] == []


def test_counts_without_s5_s7_s8_and_the_cells_they_contribute():
    over = {("gpb", "S5", "ppo"): (100.0,) * 5, ("gpb", "S7", "ppo"): (0.0, 0.0, 0.0, 0.0, 80.0),
            ("cf", "S8", "ppo"): (100.0,) * 5, ("cf", "S1", "ppo"): (100.0,) * 5}
    zero = {"ppo": {s: (0, 0) for s in E.SIMS_ALL}, "td3": {s: (0, 0) for s in E.SIMS_ALL}}
    C = fake_five(zero, over)
    cnt = T.counts(C)["ppo"]
    assert cnt["50"]["gpb"] == (2, 1) and cnt["50_without_S5_S7_S8"]["gpb"] == (0, 0)
    assert cnt["50"]["cf"] == (2, 2) and cnt["50_without_S5_S7_S8"]["cf"] == (1, 1)
    assert cnt["50_from_S5_S7_S8"]["gpb"] == {"attained": ["S5", "S7"], "reliable": ["S5"]}
    assert cnt["50_from_S5_S7_S8"]["cf"] == {"attained": ["S8"], "reliable": ["S8"]}
    assert cnt["50_from_S5_S7_S8"]["fm"] == {"attained": [], "reliable": []}


def test_build_on_the_fake_fixture_has_every_cell_row_and_count_and_is_deterministic():
    C = fake_five()
    J = T.build(C, WALL)
    assert len(J["cells"]) == 5 * 8 * 2 and all(set(v) == {"final", "best"} for v in J["cells"].values())
    assert len(J["holm_rows"]) == 8 * 2 * 2 and J["meta"]["boot_seed"] == 20261029 and J["meta"]["sd"] == "sample (n-1)"
    assert J["holm_summary"]["final"]["rows"] == 16 and J["holm_summary"]["final"]["holm_detected"] == 0
    assert all(v["cannot_survive"] for v in J["holm_rows"].values())
    assert J["counts"]["ppo"]["50"]["gpb"] == (7, 3)
    assert T.dumps(J) == T.dumps(T.build(C, WALL))


def test_the_paragraph_states_the_holm_result_and_the_counts_from_the_summary():
    J = T.build(fake_five(), WALL)
    p = T.paragraph(J)
    assert r"Table~\ref{stab:stats}" in p
    assert "leaves none of the" in p and "2/252 = 0.0079" in p and "0.05/10 = 0.005" in p
    assert "the PPO counts are 7, 6, 4, 2, 5 at every threshold" in p      # the paper's PPO attained counts; fixture seeds 60 or 100
    assert "the TD3 counts are 1, 4, 1, 2, 1 at every threshold" in p
    assert "Without S5, S7, and S8" not in p and "parking" not in p                  # r73g (H1): the flagged-subset sentence is gone
    assert "At 50 the PPO reliable counts, every seed at or above 50, are 3, 3, 3, 0, 4 over the eight scenarios." in p
    # a change in the data changes the sentence (it is generated, not typed): S1 drops from 100 to one seed at 45
    over = {("gpb", "S1", "ppo"): (45.0, 0.0, 0.0, 0.0, 0.0)}
    q = T.paragraph(T.build(fake_five(over=over), WALL))
    assert "the PPO counts are 6, 6, 4, 2, 5 at 50, 55, and 60 and 7, 6, 4, 2, 5 at 40" in q
    assert q != p


def test_the_table_rows_are_sixteen_cells_with_the_interval_only_where_the_seeds_differ():
    J = T.build(fake_five(), WALL)
    rows = T.rows_tex(J).splitlines()
    assert len(rows) == 16 and all(r.count(" & ") == 6 for r in rows)
    assert r"\makecell[r]{100.0\ \ 5/5}" in rows[0]                    # gpb S1 PPO: all five seeds 100, no interval printed
    assert r"[100.0, 100.0]" not in "".join(rows)                       # a zero-width interval is never printed
    assert rows[0].lstrip().startswith("S1 waypoint") and " TD3 " in rows[1]
    assert r"\makecell[l]{S2 random\\waypoint}" in rows[2]
    # a cell whose seeds differ keeps a two-line cell with the braced interval
    over = {("gpb", "S1", "ppo"): (0.0, 25.0, 50.0, 75.0, 100.0)}
    r0 = T.rows_tex(T.build(fake_five(over=over), WALL)).splitlines()[0]
    assert r"\makecell[r]{50.0\ \ 3/5\\{[20.0, 80.0]}}" in r0
    assert r"\\{[" in r0 and r"\\[" not in r0                          # a bare bracket after a line break would read as a length


def test_the_clopper_pearson_ladder_is_the_exact_two_sided_interval():
    lad = T.cp_ladder(5)
    want = {0: (0.0, 0.5218), 1: (0.0051, 0.7164), 2: (0.0527, 0.8534), 3: (0.1466, 0.9473), 4: (0.2836, 0.9949), 5: (0.4782, 1.0)}
    for k, (lo, hi) in want.items():
        assert lad[k] == pytest.approx((lo, hi), abs=6e-5), k
    # defining property: the tails at the end points are 0.025 each, and the ladder is the mirror image of itself
    for k in range(1, 5):
        lo, hi = lad[k]
        assert 1 - T._binom_cdf(k - 1, 5, lo) == pytest.approx(0.025, abs=1e-9)
        assert T._binom_cdf(k, 5, hi) == pytest.approx(0.025, abs=1e-9)
    assert lad[0] == (0.0, pytest.approx(1 - 0.025 ** 0.2)) and lad[5][1] == 1.0
    for k in range(6):
        assert lad[5 - k] == pytest.approx((1 - lad[k][1], 1 - lad[k][0]))
    assert T.cp_interval(2, 10)[0] < T.cp_interval(2, 5)[0]            # more seeds, a tighter interval


def test_the_ladder_is_in_the_json_and_the_paragraph_and_the_zero_width_cells_are_counted():
    J = T.build(fake_five(), WALL)
    assert set(J["cp_ladder"]) == {"0", "1", "2", "3", "4", "5"} and J["cp_ladder"]["0"] == [0.0, 0.521824]
    assert J["zero_width"]["final"] == sum(len(set(c["final"]["seeds"])) == 1 for c in J["cells"].values()) > 0
    p = T.paragraph(J)
    assert "0/5 [0, 0.522], 1/5 [0.005, 0.717], 2/5 [0.052, 0.854], 3/5 [0.146, 0.948], 4/5 [0.283, 0.995], 5/5 [0.478, 1]" in p
    assert "not on the mean" in p and "omitted where all five seeds score the same" in p
    # the keys the prose checkers read are still there
    assert {"n_holm", "cannot_survive", "n_pairs"} <= set(next(iter(J["holm_rows"].values())))
    assert {"50", "55", "50_without_S5_S7_S8", "50_from_S5_S7_S8"} <= set(J["counts"]["ppo"]) and T.P_MIN_ATTAINABLE == pytest.approx(2 / 252)


def _supp(tmp_path, J=None, body="stale\n"):
    p = tmp_path / "supp.tex"
    p.write_text("before\n%% V6_STATS_BEGIN (generated by analysis/emit_v6_stats.py; do not edit by hand)\n" + body +
                 "%% V6_STATS_END\nafter\n", encoding="utf-8")
    return str(p), str(tmp_path / "stats_summary.json")


def test_paste_then_check_ok_and_check_detects_a_mutated_block_and_a_mutated_json(tmp_path):
    J = T.build(fake_five(), WALL)
    supp, jp = _supp(tmp_path)
    assert T.check_files(J, supp, jp)                                    # stale block and no JSON: drift
    T.paste_files(J, supp, jp)
    assert T.check_files(J, supp, jp) == []
    text = open(supp, encoding="utf-8").read()
    assert text.startswith("before\n") and text.endswith("%% V6_STATS_END\nafter\n")       # only the block moved
    open(supp, "w", encoding="utf-8").write(text.replace("100.0\\ \\ 5/5", "100.0\\ \\ 4/5", 1))
    assert T.check_files(J, supp, jp) == ["V6_STATS differs from the emit"]
    T.paste_files(J, supp, jp)
    d = json.load(open(jp))
    d["cells"]["gpb_S1_ppo"]["final"]["mean"] += 1
    json.dump(d, open(jp, "w"))
    assert T.check_files(J, supp, jp) == ["stats_summary.json differs from the emit"]


def test_paste_refuses_without_markers_and_writes_nothing(tmp_path):
    p = tmp_path / "nomarkers.tex"
    p.write_text("no block here\n")
    with pytest.raises(T.Refuse):
        T.paste_files(T.build(fake_five(), WALL), str(p), str(tmp_path / "j.json"))
    assert p.read_text() == "no block here\n" and not (tmp_path / "j.json").exists()
    assert T.check_files(T.build(fake_five(), WALL), str(p), str(tmp_path / "j.json"))[0] == "V6_STATS markers not found"


def test_build_refuses_when_the_counts_and_the_profile_disagree(monkeypatch):
    C = fake_five()
    real = S.profile
    monkeypatch.setattr(S, "profile", lambda C_, w: {k: (0,) + v[1:] for k, v in real(C_, w).items()})
    with pytest.raises(T.Refuse):
        T.build(C, WALL)


def test_outward_rounding_floors_lower_bounds_and_ceils_upper_bounds_at_three_decimals():
    assert T._outward(0.005051, False) == "0.005" and T._outward(0.716418, True) == "0.717"
    assert T._outward(0.052745, False) == "0.052" and T._outward(0.853367, True) == "0.854"     # 0.0527 floors to 0.052, not 0.053
    assert T._outward(0.0, False) == "0" and T._outward(1.0, True) == "1"
    assert T._outward(0.5, False) == "0.500" and T._outward(0.5, True) == "0.500"                # an exact decimal does not move
    assert T._outward(0.0003, False) == "0" and T._outward(0.9997, True) == "1"
    lad = T.cp_ladder(5)
    for k, (lo, hi) in lad.items():                                                              # the printed bounds always contain the exact ones
        assert float(T._outward(lo, False)) <= lo + 1e-12 and float(T._outward(hi, True)) >= hi - 1e-12


def test_the_per_cell_bootstrap_seed_is_the_base_seed_plus_a_stable_hash_of_the_cell_key():
    import zlib
    assert T.cell_seed("") == T.BOOT_SEED
    assert T.cell_seed("gpb|S1|ppo|final") == T.BOOT_SEED + zlib.crc32(b"gpb|S1|ppo|final")
    assert T.cell_seed("gpb|S1|ppo|final") != T.cell_seed("gpb|S1|ppo|best") != T.cell_seed("cf|S1|ppo|final")
    v = [3.0, 17.0, 29.0, 41.0, 97.0]
    a = T.cell_stats(v, key="gpb|S1|ppo|final")
    assert a == T.cell_stats(v, key="gpb|S1|ppo|final")                                           # deterministic per key
    # build() gives each cell its own seed: the same five values in two cells draw different index matrices
    J = T.build(fake_five(), WALL)
    assert J["cells"]["gpb_S1_ppo"]["final"]["seeds"] == J["cells"]["gpb_S1_ppo"]["best"]["seeds"]
    import numpy as np
    r1 = np.random.default_rng(T.cell_seed("gpb|S1|ppo|final")).integers(0, 5, size=(4, 5))
    r2 = np.random.default_rng(T.cell_seed("gpb|S1|ppo|best")).integers(0, 5, size=(4, 5))
    assert not (r1 == r2).all()
