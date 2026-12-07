"""emit_v6_scoring.py: the detection rule, layering, profile counts, invariants and the emitted rows.

    .venv/bin/python -m pytest tests/analysis/test_emit_v6_scoring.py -q

Logic tests run on constructed cells. The last group pins the real v6 orderings and needs the local v6 eval mirror;
it skips without it.
"""
import json
import os
import statistics
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_v6_scoring as S  # noqa: E402
import emit_v6_tables as E  # noqa: E402

WALL = {f"{s}_{a}": {"median_h": 1.0 + i} for i, (s, a) in enumerate((s, a) for a in E.ALGOS for s in E.SIMS)}


def fake(over=None, default=(0.0,) * 5):
    """A complete cell dict; over {(sim, sc, al): seeds or {rule: seeds}} replaces cells."""
    C = {}
    for s in E.SIMS:
        for sc in E.SCEN:
            for al in E.ALGOS:
                v = (over or {}).get((s, sc, al), default)
                per = v if isinstance(v, dict) else {r: v for r in E.RULES}
                C[(s, sc, al)] = {r: {"per_seed": dict(zip(E.SEEDS, per[r]))} for r in E.RULES}
    return C


def fake_pas(over=None, default=(0.0,) * 5):
    """fake() plus a pas column: PPO filled on all eight scenarios, TD3 unfilled (as emit_v6_tables.cells builds it)."""
    C = fake(over, default)
    for sc in E.SCEN:
        for al in E.ALGOS:
            if al == "ppo":
                v = (over or {}).get(("pas", sc, al), default)
                per = v if isinstance(v, dict) else {r: v for r in E.RULES}
                C[("pas", sc, al)] = {r: {"per_seed": dict(zip(E.SEEDS, per[r]))} for r in E.RULES}
            else:
                C[("pas", sc, al)] = {"unfilled": "not run",
                                      **{r: {"per_seed": {s: None for s in E.SEEDS}} for r in E.RULES}}
    return C


def test_pas_joins_the_ppo_order_on_all_eight_scenarios():
    C = fake_pas({("pas", sc, "ppo"): (100,) * 5 for sc in E.SCEN})
    S.check_complete(C)                                       # unfilled pas cells (TD3) are not a refusal
    rows = {r.split(" & ")[0]: r.split(" & ") for r in S.emit_orderings(C).splitlines()}
    assert rows["S1"][2] == r"PA$>$GP, PA$>$CF, PA$>$FM, PA$>$IL"                          # PA is the code, and it leads
    assert rows["S4"][2] == rows["S1"][2] and rows["S7"][2] == rows["S1"][2]               # S4/S6/S7: pas is in the order too, no mark
    assert not any("$^{\\S}$" in c for r in rows.values() for c in r)                      # no pas mark anywhere
    assert S.scored_sims(C, "S1", "ppo") == ["gpb", "cf", "fm", "il", "pas"]
    assert S.scored_sims(C, "S4", "ppo") == ["gpb", "cf", "fm", "il", "pas"] and S.scored_sims(C, "S1", "td3") == E.SIMS


def test_pas_pair_tallies_invariants_and_sentence():
    C = fake_pas({("pas", sc, "ppo"): (100,) * 5 for sc in E.SCEN})
    assert S.tally_pas(C, "final", S.ALPHA, S.MARGIN)[("ppo", "gpb", "pas")] == (0, 0, 8)       # all eight scenarios
    inv = S.invariant_pas(C)
    assert set(inv) == {("ppo", s, "pas") for s in E.SIMS} and set(inv.values()) == {-1}
    assert S.describe({**S.invariant(C), **inv}, "ppo", E.SIMS_ALL) == \
        "ProjectAirSim is ahead of gym-pybullet, CrazyFlow, Flightmare, and IsaacLab"
    # the prose clause (audit 10-14): scoped to the scenarios pas is scored on (eight since its course-reward arm)
    assert S.describe_pas(C) == "on the eight scenarios it is scored on, ProjectAirSim is ahead of gym-pybullet, CrazyFlow, " \
                                "Flightmare, and IsaacLab"
    assert S.describe_pas(C, {("ppo", "gpb", "pas"): 1, ("ppo", "il", "pas"): -1}) == \
        "on the eight scenarios it is scored on, ProjectAirSim is ahead of IsaacLab and behind gym-pybullet"
    assert S.describe_pas(C, {}).endswith("ProjectAirSim is neither ahead of nor behind another stack")
    assert S.best_rule_changes(C, with_pas=True) == S.best_rule_changes(C) == 0
    tg = S.emit_tiegrid(C).splitlines()
    assert len(tg) == 17 and tg[:6] == S.emit_tiegrid(fake()).splitlines()[:6]               # 12 + 4 pair rows and a midrule


def test_pas_profile_row_is_ppo_only_over_its_eight_scenarios():
    C = fake_pas({("pas", "S1", "ppo"): (100,) * 5, ("pas", "S2", "ppo"): {"final": (60,) * 5, "best": (70,) * 5}})
    wall = dict(WALL, pas_ppo={"median_h": 2.94})
    assert S.profile_pas(C, wall) == (2, 2, 1, 2.94, 8)      # S1 and S2 attained and reliable; S2 moves 10 between the rules
    assert S.emit_profile(C, wall).splitlines()[4] == "ProjectAirSim & 2 / -- & 2 / -- & 1 / -- & 2.9 / -- \\\\"
    assert len(S.emit_profile(fake(), WALL).splitlines()) == 4                                 # no pas cells: four rows


def test_every_aggregator_rule_ranks_pas_when_it_is_filled():
    """the PI 2026-10-22 ("2 yes"): the table ranks the five stacks and the four-stack mark is gone. The four-stack functions
    (aggregators, kendall, leader) keep their meaning; at the four stacks the rows are the four-stack rows."""
    C = fake_pas({("pas", sc, al): (100,) * 5 for sc in E.SCEN for al in E.ALGOS})
    for sc in E.SCEN:                                     # fake_pas fills PPO only; pas has both algorithms in the matrix
        C[("pas", sc, "td3")] = {r: {"per_seed": dict(zip(E.SEEDS, (100,) * 5))} for r in E.RULES}
    rows = S.emit_aggregators(C).splitlines()
    assert len(rows) == 5 and not any("$^{a}$" in r for r in rows) and not hasattr(S, "AGG_MARK")
    assert [r.split(" & ")[1].split(" $")[0] for r in rows] == ["PA~100.0", "PA~100.0", "PA~16", "PA~100.0", "PA~64.0"]
    assert all(r.split(" & ")[1].count("~") == 5 for r in rows)                   # five stacks ranked, each code bound to its score
    assert S.emit_aggregators(C, stacks=E.SIMS) == S.emit_aggregators(fake())
    assert all(len(S.aggregators(C, rule)["mean"]) == 4 for rule in E.RULES)


def test_permutation_p_hand_cases():
    assert S.perm_p([100] * 5, [0] * 5) == pytest.approx(2 / 252)
    assert S.perm_p([50] * 5, [50] * 5) == 1.0
    assert S.perm_p([100, 100, 100, 100, 0], [0] * 5) == pytest.approx(12 / 252)
    assert S.perm_p([0] * 5, [100] * 5) == S.perm_p([100] * 5, [0] * 5)


def test_relation_needs_both_the_test_and_the_margin():
    assert S.relation([100] * 5, [0] * 5) == 1
    assert S.relation([0] * 5, [100] * 5) == -1
    assert S.relation([100] * 5, [96] * 5) == 0                      # separated seeds, gap under 10 points
    assert S.relation([100, 100, 100, 0, 0], [0] * 5) == 0           # a 60-point gap the test cannot detect
    assert S.relation([100, 100, 100, 0, 0], [0] * 5, None, 5.0) == 1  # the plain band would call it a win


def test_margin_boundary_is_inclusive_and_float_safe():
    assert S.relation([10.0] * 5, [0.0] * 5) == 1
    assert S.relation([9.9] * 5, [0.0] * 5) == 0
    assert S.relation([0.1 + 0.2] * 5, [0.0] * 5, None, 0.3) == 1      # 0.30000000000000004 against a 0.3 margin


def test_layers_write_a_chain_and_flag_a_non_weak_order():
    chain = {"gpb": [50.0] * 5, "cf": [100.0] * 5, "fm": [0.0] * 5, "il": [0.0] * 5}
    assert S.render(chain) == ("C > G > F ≈ I", True)
    split = {"gpb": [100.0] * 5, "cf": [100, 100, 100, 0, 0], "fm": [0.0] * 5, "il": [0.0] * 5}
    assert S.render(split) == ("G ≈ C > F ≈ I", False)               # C and F are not separated across layers


def test_render_special_rows():
    assert S.render({s: [0.0] * 5 for s in E.SIMS}) == ("all at floor", True)
    assert S.render({s: [99.0] * 5 for s in E.SIMS}) == ("all high", True)
    assert S.render({"gpb": [100, 100, 100, 0, 0], "cf": [0.0] * 5, "fm": [0.0] * 5, "il": [0.0] * 5})[0] == "none detected"


def test_profile_counts_and_median_hours():
    C = fake({("gpb", "S1", "ppo"): (100, 100, 100, 0, 0),
              ("gpb", "S2", "ppo"): {"final": (60,) * 5, "best": (70,) * 5}})
    p = S.profile(C, WALL)[("gpb", "ppo")]
    assert p[:3] == (2, 1, 1)                      # S1 and S2 attained, S2 reliable, S2 moves 10 between rules
    assert p[3] == WALL["gpb_ppo"]["median_h"]
    assert S.profile(C, WALL)[("cf", "td3")][:3] == (0, 0, 0)


def test_aggregators_kendall_and_leader():
    C = fake({("cf", sc, "ppo"): (100,) * 5 for sc in E.SCEN})
    R = S.aggregators(C)
    assert S.leader(R["mean"]) == S.leader(R["best"]) == S.leader(R["reliable"]) == S.leader(R["borda"]) == "cf"
    assert S.leader({s: 0.0 for s in E.SIMS}) is None
    assert S.kendall(R["mean"], R["mean"]) == 1.0
    assert S.kendall(R["mean"], {s: -v for s, v in R["mean"].items()}) == -1.0
    assert S.order_text({"gpb": 45.0, "cf": 45.0, "fm": 28.04, "il": 16.3}) == "GP 45.0 $=$ CF 45.0 $>$ FM 28.0 $>$ IL 16.3"
    assert S.order_text({"gpb": 3.0, "cf": 4.0, "fm": 3.0, "il": 1.0}, 0) == "CF 4 $>$ GP 3 $=$ FM 3 $>$ IL 1"


def test_tally_invariant_and_sentence():
    C = fake({("cf", sc, "ppo"): (100,) * 5 for sc in E.SCEN})
    assert S.tally(C, "final", S.ALPHA, S.MARGIN)[("ppo", "gpb", "cf")] == (0, 0, 8)
    inv = S.invariant(C)
    assert inv[("ppo", "gpb", "cf")] == -1 and ("td3", "gpb", "cf") not in inv
    assert S.describe(inv, "ppo") == "CrazyFlow is ahead of gym-pybullet, Flightmare, and IsaacLab"
    assert S.describe(inv, "td3") == "no stack is ahead of another"


def test_emitted_rows():
    C = fake({("cf", sc, "ppo"): (100,) * 5 for sc in E.SCEN})
    first = S.emit_orderings(C).splitlines()[0]
    assert first == r"S1 & fixed goal & CF$>$GP, CF$>$FM, CF$>$IL & all at floor \\"
    # the old chain wrote this row G ~ C > F ~ I with a dagger; the pairs list only what the test detected
    split = S.emit_orderings(fake({("gpb", "S1", "ppo"): (100,) * 5, ("cf", "S1", "ppo"): (100, 100, 100, 0, 0)}))
    assert split.splitlines()[0] == r"S1 & fixed goal & GP$>$FM, GP$>$IL & all at floor \\"
    assert "dagger" not in split and "approx" not in split
    row = S.emit_profile(C, WALL).splitlines()[1]
    assert row.startswith("CrazyFlow & 8 / 0 & 8 / 0 & 0 / 0 & ") and row.endswith(r"\\")
    assert len(S.emit_tiegrid(C).splitlines()) == 13           # 12 pair rows and one midrule
    assert len(S.emit_aggregators(C).splitlines()) == 5


def test_refuses_an_incomplete_or_pending_cell():
    C = fake()
    C[("gpb", "S1", "ppo")]["final"]["per_seed"]["5"] = None
    with pytest.raises(S.Refuse):
        S.check_complete(C)
    C = fake()
    C[("fm", "S6", "td3")]["best"]["pending"] = ["2"]
    with pytest.raises(S.Refuse):
        S.check_complete(C)
    S.check_complete(fake())


def test_relation_signs_in_tex_are_math():
    """A bare > prints as an inverted question mark under the supplement's OT1 font encoding (Table S18 did)."""
    import re
    C = fake({("cf", sc, "ppo"): (100,) * 5 for sc in E.SCEN})
    for name, text in (("orderings", S.emit_orderings(C)), ("profile", S.emit_profile(C, WALL)),
                       ("aggregators", S.emit_aggregators(C)), ("tiegrid", S.emit_tiegrid(C))):
        outside = re.sub(r"\$[^$]*\$", "", text)
        assert not any(c in outside for c in "<>="), (name, outside[:120])


def test_profile_gap_of_exactly_five_is_not_more_than_five():
    C = fake({("gpb", "S1", "ppo"): {"final": (19, 0, 0, 0, 0), "best": (44, 0, 0, 0, 0)}})   # means 3.8 and 8.8
    assert S.profile(C, WALL)[("gpb", "ppo")][2] == 0
    C = fake({("gpb", "S1", "ppo"): {"final": (19, 0, 0, 0, 0), "best": (45, 0, 0, 0, 0)}})   # a gap of 5.2
    assert S.profile(C, WALL)[("gpb", "ppo")][2] == 1


def test_scenario_wins_names_the_scenarios():
    C = fake({("cf", "S4", "td3"): (100,) * 5})
    assert S.scenario_wins(C, "td3", "cf", "gpb") == (["S4"], [])
    assert S.scenario_wins(C, "td3", "gpb", "cf") == ([], ["S4"])
    assert S.scenario_wins(C, "ppo", "cf", "gpb") == ([], [])


def test_best_rule_changes_counts_pairs_whose_counts_differ():
    C = fake({("cf", "S1", "ppo"): {"final": (100,) * 5, "best": (0.0,) * 5}})
    assert S.best_rule_changes(C) == 3                       # cf against each of the other three, PPO only
    assert S.best_rule_changes(fake()) == 0


HAVE_MIRROR = os.path.isdir(os.path.join(E.ROOT, "results", "campaign", "v6_stage11_eval"))


@pytest.mark.skipif(not HAVE_MIRROR, reason="needs the local v6 eval mirror under analysis/inputs/campaign")
def test_real_orderings_and_invariants():
    C = E.cells(E.load())
    S.check_complete(C)
    o = lambda sc, al: S.render({s: S.seeds_of(C, s, sc, al, "final") for s in E.SIMS})  # noqa: E731
    # ROTOR (restructure 2026-11-28): the PPO rows of CrazyFlow and IsaacLab are per-rotor (cf_motor arms, IL-R) and gym-pybullet S8 is the
    # spawn-fixed env. The pairs were recomputed independently from the per_seed CSVs (exact permutation over the 252 splits, 10-point
    # margin): S1 GP>CF, GP>IL, FM>CF, FM>IL; S3 CF ahead of GP, FM, IL; S5 CF and GP each ahead of IL, FM, PA; S8 IL, CF, FM, PA ahead of
    # GP (M1 before: S3 "C ≈ I > G ≈ F", S5 "G ≈ I > C ≈ F", S8 "I ≈ C > F > G", S1 "G ≈ F ≈ C > I")
    assert o("S3", "ppo") == ("C > G ≈ F ≈ I", True)
    assert o("S5", "ppo") == ("C ≈ G > I ≈ F", True)                     # r73g: S5/S7/S8 are the task-reward cells
    assert o("S8", "ppo") == ("I ≈ C ≈ F > G", True)
    assert o("S4", "ppo") == ("none detected", True)
    assert o("S1", "ppo") == ("G ≈ F > C ≈ I", True)
    # fold-td3 (2026-11-29): the rotor TD3 cells are filled, so every stack has a TD3 row; values recorded from the emitter (the same code that wrote the
    # supplement's ORDERINGS block; the S3 pairs follow from CrazyFlow's TD3 S3 cell at 0 against the other four stacks' tracking)
    assert [s for s in E.SIMS if not E.is_filled(C, s, "S1", "td3")] == []
    assert S.row_text(S.row_seeds(C, "S1", "td3")) == "all at floor"
    assert S.row_text(S.row_seeds(C, "S3", "td3")) == r"GP$>$CF, GP$>$PA, FM$>$CF, FM$>$PA, IL$>$CF, IL$>$PA"
    inv = S.invariant(C)
    # the four-stack invariant relations keep the pairs whose eight cells are all filled: PPO's CrazyFlow over IsaacLab and TD3's Flightmare over gym-pybullet (-1: behind)
    assert inv == {("ppo", "cf", "il"): 1, ("td3", "gpb", "fm"): -1}
    assert S.describe(inv, "ppo") == "CrazyFlow is ahead of IsaacLab"
    assert S.invariant_pas(C) == {("ppo", "il", "pas"): -1, ("td3", "il", "pas"): 1}
    assert set(S.aggregators(C)) == set(S.RULE_NAMES)       # 2026-11-30: no cell is pending, so the rules are computed over all 16 cells of a stack
    C2 = {k: dict(v) for k, v in C.items()}
    C2[("gpb", "S1", "ppo")]["rotor_pending"] = True
    with pytest.raises(S.Refuse, match="aggregation rules withheld"):
        S.aggregators(C2)                                   # each rule spans all 16 cells of a stack: refused while one is pending
    with pytest.raises(S.Refuse, match="aggregation rules withheld"):
        S.aggregators_five(C2)
    assert S.profile(C, json.load(open(S.WALL)))[("cf", "td3")][:3] == (1, 0, 2)      # filled since fold-td3 (None while pending)



# ------------------------------------------------------------------ detected pairs (peer review 2026-10-15, M4)
# Non-separation is not transitive, so a chain such as C ~ I > G ~ F implies pairs the test never detected. The paper lists
# the detected pairs only. S4 TD3 at the final checkpoint, the per-seed values of the matrix:
S4_TD3 = {"gpb": [0.0] * 5, "cf": [100.0, 100.0, 86.0, 100.0, 100.0], "fm": [0.0] * 5, "il": [0.0, 0.0, 0.0, 100.0, 99.0]}


def test_s4_td3_lists_exactly_the_two_detected_pairs():
    assert S.perm_p(S4_TD3["cf"], S4_TD3["il"]) == pytest.approx(22 / 252)      # 0.087: CrazyFlow and IsaacLab not separated
    assert S.perm_p(S4_TD3["il"], S4_TD3["gpb"]) == pytest.approx(112 / 252)    # 0.444: nor IsaacLab and gym-pybullet
    assert S.perm_p(S4_TD3["cf"], S4_TD3["gpb"]) == pytest.approx(2 / 252)
    assert S.detected_pairs(S4_TD3) == [("cf", "gpb"), ("cf", "fm")]
    assert S.pairs_text(S.detected_pairs(S4_TD3), tex=False) == "CF>GP, CF>FM"
    assert S.pairs_text(S.detected_pairs(S4_TD3)) == r"CF$>$GP, CF$>$FM"
    assert S.render(S4_TD3) == ("C ≈ I > G ≈ F", False)                        # what the old chain wrote, with its dagger


def test_nothing_detected_is_none():
    seeds = {"gpb": [100, 100, 100, 0, 0], "cf": [0.0] * 5, "fm": [0.0] * 5, "il": [0.0] * 5}   # 60 points, p = 0.17
    assert S.detected_pairs(seeds) == []
    assert S.pairs_text([]) == S.pairs_text([], tex=False) == "none"
    assert S.row_text(seeds) == "none"
    assert S.row_text({s: [0.0] * 5 for s in E.SIMS}) == "all at floor"
    assert S.row_text({s: [99.0] * 5 for s in E.SIMS}) == "all high"
    assert S.row_text({"gpb": [99.0] * 5, "cf": [99.0] * 5, "fm": [99.0] * 5, "il": [80.0] * 5}) == \
        r"GP$>$IL, CF$>$IL, FM$>$IL"                                                    # detected pairs win over "all high"


def test_detected_pairs_use_the_rule_and_its_thresholds():
    seeds = {"gpb": [100.0] * 5, "cf": [93.0] * 5, "fm": [0.0] * 5}
    assert S.detected_pairs(seeds) == [("gpb", "fm"), ("cf", "fm")]               # 7 points: under the 10-point margin
    assert S.detected_pairs(seeds, 0.05, 5.0) == [("gpb", "cf"), ("gpb", "fm"), ("cf", "fm")]
    assert S.detected_pairs({"gpb": [100, 100, 100, 100, 0], "fm": [0.0] * 5}) == [("gpb", "fm")]   # p = 12/252
    assert S.detected_pairs({"gpb": [100, 100, 100, 100, 0], "fm": [0.0] * 5}, 0.01, 10.0) == []
    # every listed pair is a detected relation and every detected relation is listed, in either argument order
    for x in S.detected_pairs(S4_TD3):
        assert S.relation(S4_TD3[x[0]], S4_TD3[x[1]]) == 1
    n = sum(S.relation(S4_TD3[a], S4_TD3[b]) == 1 for a in S4_TD3 for b in S4_TD3 if a != b)
    assert n == len(S.detected_pairs(S4_TD3))


def test_contact_pairs_put_lower_contact_ahead():
    """The contact table: fewer contacts ahead (E2's rule on the non-contact rate 100 - r gives the same pairs)."""
    seeds = {"gpb": [0.0] * 5, "cf": [90.0] * 5, "fm": [5.0] * 5, "il": [95.0] * 5}
    assert S.detected_pairs(seeds, lower_ahead=True) == [("gpb", "cf"), ("gpb", "il"), ("fm", "cf"), ("fm", "il")]
    nc = {s: [100.0 - r for r in v] for s, v in seeds.items()}
    assert set(S.detected_pairs(nc)) == set(S.detected_pairs(seeds, lower_ahead=True))


def test_redraw_mark_is_a_change_in_the_set_of_detected_pairs():
    """The double dagger: the set of detected pairs differs at a redrawn evaluation seed. A reordering of means that leaves
    the pairs alone is no change; a pair gained while the old layers stay the same is one."""
    base = fake({("gpb", "S4", "td3"): (0.0,) * 5, ("cf", "S4", "td3"): S4_TD3["cf"], ("il", "S4", "td3"): S4_TD3["il"],
                 ("gpb", "S6", "ppo"): (52,) * 5, ("cf", "S6", "ppo"): (47,) * 5, ("fm", "S6", "ppo"): (44,) * 5})
    gained = fake({("gpb", "S4", "td3"): (0.0,) * 5, ("cf", "S4", "td3"): S4_TD3["cf"], ("il", "S4", "td3"): (0, 100, 100, 100, 99),
                   ("gpb", "S6", "ppo"): (44,) * 5, ("cf", "S6", "ppo"): (52,) * 5, ("fm", "S6", "ppo"): (47,) * 5})
    # S4 TD3: IsaacLab now separated from gym-pybullet and Flightmare (p = 12/252 = 0.048), CrazyFlow and IsaacLab still not; the chain layers C ~ I > G ~ F are the same
    assert S.render({s: S.seeds_of(gained, s, "S4", "td3", "final") for s in E.SIMS})[0] == "C ≈ I > G ≈ F"
    ch = S.pair_set_changes(base, {901: gained, 902: base})
    assert ch == {901: [("td3", "S4")], 902: []}                                  # S6 PPO: means reordered, same pairs
    assert S.pair_boundary(ch) == {("td3", "S4")}
    rows = S.emit_orderings(base, S.pair_boundary(ch)).splitlines()
    assert rows[3].split(" & ")[3] == r"CF$>$GP, CF$>$FM$^{\ddagger}$ \\" and "ddagger" not in rows[5]
    assert S.emit_orderings(base, frozenset()).count("ddagger") == 0


E1R = {"seeds": [901, 902], "leaders_900": {"best": "gpb", "mean": "cf"},
       "redraws": {
           "901": {"delta_per_seed": {"median": 0, "p90": 2.0, "max": 14, "n_over_10": 3}, "invariants_lost": [], "invariants_gained": [],
                   "leaders": {"best": "gpb", "mean": "cf"}},
           "902": {"delta_per_seed": {"median": 0, "p90": 3.0, "max": 22, "n_over_10": 4}, "invariants_lost": [["td3", "gpb", "fm"]], "invariants_gained": [],
                   "leaders": {"best": "cf", "mean": "cf"}}}}


def test_the_redraw_rows_count_pair_set_changes_and_name_a_leader_change():
    rows = S.emit_redraw(E1R, {901: [("ppo", "S1")], 902: [("ppo", "S1"), ("td3", "S4")]}).splitlines()
    assert rows[0] == r"901 & 0 & 2.0 & 14 & 3 & 0 / 0 & none & 1 (S1 PPO) \\"
    assert rows[1] == r"902 & 0 & 3.0 & 22 & 4 & 1 / 0 & best & 2 (S1 PPO, S4 TD3) \\"
    assert S.emit_redraw(E1R, {901: [], 902: []}).splitlines()[0].endswith(r"& none & 0 \\")


GROUPS = [f"{sc}_{al}" for sc in ("S5", "S6", "S7") for al in E.ALGOS]


def e2_fake(over=None):
    """An E2 report: per stack and group, five contact rates at each threshold (the same at all three unless over says so)."""
    base = {"gpb": [0.0] * 5, "cf": [90.0] * 5, "fm": [5.0] * 5, "il": [8.0] * 5}
    cells, head = {}, {}
    for i, s in enumerate(E.SIMS):
        for g in GROUPS:
            cells[f"{s}_{g}"] = {}
            for tau in S.CONTACT_TAUS:
                v = (over or {}).get((s, g, tau), base[s])
                cells[f"{s}_{g}"][tau] = {"seeds": list(v), "mean": sum(v) / 5, "std": statistics.pstdev(v)}
            head[f"{s}_{g}"] = 7.5 * (i + 1)
    return {"cells": cells, "headline": head}


def test_the_contact_rows_carry_mean_std_headline_and_the_detected_pairs():
    e2 = e2_fake({("il", "S5_td3", "0.0"): (90.0,) * 5,                 # IsaacLab joins CrazyFlow at 0 m: pairs change
                  ("fm", "S7_ppo", "0.22"): (6.0,) * 5})                 # a mean moves, no pair changes: no star
    rows = S.emit_contact(e2).splitlines()
    assert len(rows) == 6
    # each rate on its own line above its bracketed headline, so the pairs column has room on the page
    assert rows[0] == (r"S5 & PPO & \makecell{0.0 $\pm$ 0.0\\(7.5)} & \makecell{90.0 $\pm$ 0.0\\(15.0)} "
                       r"& \makecell{5.0 $\pm$ 0.0\\(22.5)} & \makecell{8.0 $\pm$ 0.0\\(30.0)} & GP$>$CF, FM$>$CF, IL$>$CF \\")
    assert rows[1].endswith(r"& GP$>$CF, FM$>$CF, IL$>$CF$^{a}$ \\")
    assert [r.count("^{a}") for r in rows] == [0, 1, 0, 0, 0, 0]
    assert [r.split(" & ")[:2] for r in rows] == [[f"S{s}", a] for s in (5, 6, 7) for a in ("PPO", "TD3")]
    assert S.contact_changed(e2) == {g: g == "S5_td3" for g in GROUPS}
    assert S.emit_contact(e2, with_pas=True).splitlines()[0].count(" & -- & ") == 1


def test_the_contact_spread_is_the_sample_sd_of_the_seeds_not_the_records_std():
    e2 = e2_fake({("gpb", "S5_ppo", "0.15"): (10.0, 20.0, 30.0, 40.0, 50.0)})
    first = S.emit_contact(e2).splitlines()[0]
    assert r"\makecell{30.0 $\pm$ 15.8\\(7.5)}" in first            # sqrt(250); the record's population std would print 14.1
    assert "14.1" not in first


def test_contact_and_redraw_signs_in_tex_are_math():
    import re
    for text in (S.emit_contact(e2_fake()), S.emit_redraw(E1R, {901: [("ppo", "S1")], 902: []})):
        outside = re.sub(r"\$[^$]*\$", "", text)
        assert not any(c in outside for c in "<>=")


@pytest.mark.skipif(not HAVE_MIRROR, reason="needs the local v6 eval mirror under analysis/inputs/campaign")
def test_real_rows_and_redraw_pairs():
    """ROTOR (restructure 2026-11-28): the H3 redraw and contact analysis holds the attitude / wrench rows and the CrazyFlow per-rotor S8
    redraw scored another checkpoint (cf_motor_redraw/README.md), so blocks() withholds REDRAW, CONTACT, AGGREGATORS and the ORDERINGS
    double dagger; ORDERINGS prints the pairs alone. Pinned rows were recomputed independently from the per_seed CSVs."""
    C = E.cells(E.load())
    import json
    e1 = json.load(open(S.E1_REPORT, encoding="utf-8"))
    assert S.rotor_mode(C) and S.WITHHELD_ROTOR == () and S.REDRAW_INCOMPLETE == (("cf", "S8", "ppo"),)
    B = S.blocks(C, json.load(open(S.WALL)), e1=e1, e2=json.load(open(S.E2_REPORT, encoding="utf-8")), pas=S.pas_redraw_values(),
                 h3=S.load_h3())
    # maintainer item 2: CONTACT is emitted from the rotor contact analysis once rotor_contact/out exists; AGGREGATORS (2026-11-30) and REDRAW are emitted too
    assert sorted(k for k, (_, fn) in B.items() if fn() is None) == []
    # r14: AGGREGATORS and TIEGRID left the supplement; the rules are still computed
    assert "AGGREGATORS" not in B and "TIEGRID" not in B and len(S.emit_aggregators(C).splitlines()) == 5
    # 2026-11-30: REDRAW from rotor_redraw/out/e1.json (PPO and TD3 rotor cells redrawn, 400 runs)
    rd = B["REDRAW"][1]().splitlines()
    assert len(rd) == 2 and rd[0].startswith("901 & 0 & 4.0 & 16 & 7 & 0 / 0 & ") and rd[0].endswith("3 (S5 PPO, S5 TD3, S8 PPO) \\\\")   # r17: the reseeded IsaacLab redraws
    assert rd[1].startswith("902 & 0 & 4.0 & 23 & 6 & 0 / 0 & ") and rd[1].endswith("2 (S5 PPO, S8 PPO) \\\\")
    assert S.load_rotor_contact() is not None and B["CONTACT"][1]() == S.emit_contact_rotor(C, S.load_rotor_contact())
    # 2026-11-28: the complete rotor redraw (cf S8 task payloads) marks the PPO pairs of S5 (GP>PA) and S8 (FM>GP) with the double dagger. 2026-11-30: no TD3
    # redraw was run on the rotor TD3 cells, so no TD3 list carries the mark (the pre-fold test also marked the S5 TD3 list)
    o = B["ORDERINGS"][1]()
    assert o != S.emit_orderings(C) and o.count("$^{\\ddagger}$") == 3
    assert "GP$>$PA$^{\\ddagger}$" in o and "FM$>$GP$^{\\ddagger}$" in o and "PA$>$IL$^{\\ddagger}$" in o
    rows = {r.split(" & ")[0]: r.split(" & ") for r in S.emit_orderings(C).splitlines()}
    assert rows["S1"][2] == r"GP$>$CF, GP$>$IL, FM$>$CF, FM$>$IL"
    assert rows["S2"][2] == "none" and rows["S4"][2] == "none" and rows["S6"][2] == "none"
    assert rows["S3"][2] == r"CF$>$GP, CF$>$FM, CF$>$IL, PA$>$GP, PA$>$FM, PA$>$IL"
    assert rows["S5"][2] == r"CF$>$IL, CF$>$FM, CF$>$PA, GP$>$IL, GP$>$FM, GP$>$PA"
    assert rows["S7"][2] == r"CF$>$IL, FM$>$IL, GP$>$IL, PA$>$IL"
    assert rows["S8"][2] == r"IL$>$GP, CF$>$GP, PA$>$GP, FM$>$GP"         # IL>FM lost: 93.2 - 84.4 = 8.8 points (p 0.016)
    # fold-td3 (2026-11-29): the TD3 column, from the emitter (the rows of the pasted ORDERINGS block)
    assert rows["S1"][3] == r"all at floor \\" and rows["S6"][3] == r"none \\" and rows["S7"][3] == r"all at floor \\"
    assert rows["S3"][3] == r"GP$>$CF, GP$>$PA, FM$>$CF, FM$>$PA, IL$>$CF, IL$>$PA \\"
    assert rows["S4"][3] == r"PA$>$GP, PA$>$FM, IL$>$GP, IL$>$FM \\"
    assert rows["S5"][3] == r"FM$>$PA, FM$>$GP, FM$>$CF, FM$>$IL, PA$>$GP, PA$>$CF, PA$>$IL \\"
    assert rows["S8"][3] == r"IL$>$GP, IL$>$FM, IL$>$PA \\"


def _pre_rotor_rows_and_redraw_pairs():
    """The M1 assertions of test_real_rows_and_redraw_pairs, kept for when the rotor TD3 cells and redraw land (not collected)."""
    C = E.cells(E.load())
    import json
    e1 = json.load(open(S.E1_REPORT, encoding="utf-8"))
    # M1 (2026-11-14): the E1 report holds the redraws of the script-recipe IsaacLab PPO finals, which are no longer the matrix's
    # runs, so the E1 substitution must REFUSE on the real matrix (it would mix two IsaacLab PPO rows). The paper's redraw is the H3
    # analysis (blocks(): task mode with h3), pinned below; before M1 the E1 path gave {901: [S1 PPO], 902: [S1 PPO]}.
    with pytest.raises(S.Refuse, match="the substituted cells give order changes"):
        S.redrawn_cells(C, e1)
    with pytest.raises(S.Refuse, match="the substituted cells give order changes"):
        S.redrawn_cells(C, e1, pas=S.pas_redraw_values())
    h3 = S.load_h3()
    ch = S.h3_pair_changes(h3["e1"])
    assert ch == {901: [("td3", "S5")], 902: [("ppo", "S8")]}       # r91 (out_r8): the IsaacLab PPO layouts re-drawn too
    assert S.blocks(C, json.load(open(S.WALL)), e1=e1, e2=json.load(open(S.E2_REPORT, encoding="utf-8")), pas=S.pas_redraw_values(),
                    h3=h3)["ORDERINGS"][1]() == S.emit_orderings(C, S.pair_boundary(ch))
    rows = {r.split(" & ")[0]: r.split(" & ") for r in S.emit_orderings(C, S.pair_boundary(ch)).splitlines()}
    assert rows["S4"][3] == r"CF$>$GP, CF$>$FM, PA$>$GP, PA$>$FM \\"        # pas TD3 joins (2026-10-21); the four-stack pairs stay
    assert ("td3", "S4") not in ch[901] + ch[902]
    assert rows["S1"][2] == r"GP$>$IL, FM$>$IL, CF$>$IL"                        # no mark: S1 PPO keeps its pairs under both redraws
    assert rows["S6"][2] == "none"                                              # S6 PPO: no pair at any draw, no mark
    assert rows["S5"][3] == r"FM$>$PA, FM$>$GP, FM$>$IL, PA$>$GP, PA$>$IL$^{\ddagger}$ \\"
    assert rows["S8"][2] == r"IL$>$FM, IL$>$GP, CF$>$GP, PA$>$GP, FM$>$GP$^{\ddagger}$"
    assert h3["e1"]["pairs"]["S6_ppo"] == {"900": [], "901": [], "902": []}
    e2 = json.load(open(S.E2_REPORT, encoding="utf-8"))
    assert [g for g, c in S.contact_changed(e2).items() if c] == ["S5_td3", "S7_ppo"]


# ---- Benjamini-Hochberg sensitivity block (red review R1, 2026-11-12)
def test_bh_threshold_step_up():
    import emit_v6_scoring as SC
    # 34 pairs at the complete-separation p and 126 at 0.5: the step-up passes the 34 (0.0079 <= 0.05*34/160 = 0.0106)
    assert abs(SC.bh_threshold([SC.MIN_P] * 34 + [0.5] * 126) - SC.MIN_P) < 1e-12
    # 25 at 0.0079: 0.05*25/160 = 0.0078 < 0.0079, so nothing passes
    assert SC.bh_threshold([SC.MIN_P] * 25 + [0.5] * 135) is None
    # a p of 0.048 passes only when enough smaller p values sit below it
    ps = [0.001] * 150 + [0.048] * 10
    assert SC.bh_threshold(ps) == 0.048


def test_bh_screen_splits_detected_pairs():
    import emit_v6_scoring as SC
    sep = [100, 100, 100, 100, 100]
    one_overlap = [100, 100, 100, 100, 0]
    zero = [0, 0, 0, 0, 0]
    C = {}
    for sc in SC.E.SCEN:
        for al in SC.E.ALGOS:
            for s in SC.E.SIMS_ALL:
                v = {"gpb": sep, "cf": one_overlap}.get(s, zero) if (sc, al) == ("S1", "ppo") else (sep if s == "gpb" else zero)
                C[(s, sc, al)] = {"kind": "harm", "final": {"per_seed": dict(zip(SC.E.SEEDS, v))},
                                  "best": {"per_seed": dict(zip(SC.E.SEEDS, v))}}
    m, thr, kept, dropped = SC.bh_screen(C, "final")
    assert m == 160
    assert abs(thr - SC.MIN_P) < 1e-12
    # S1 PPO: CF (4 of 5 at 100) against the three all-zero stacks has p 0.048 -> detected, dropped by BH
    assert {(d[0], d[1], d[2], d[3]) for d in dropped} == {("S1", "ppo", "cf", b) for b in ("fm", "il", "pas")}
    assert all(d[4] > SC.MIN_P for d in dropped) and all(abs(d[4] - SC.MIN_P) < 1e-12 for d in kept)
