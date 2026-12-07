#!/usr/bin/env python3
"""PREREG section 8: the four-stack E1 cross-stack analysis re-run with pas included, same eval seeds (900 / 901 / 902), same rules.

    .venv/bin/python analysis/cross_stack.py --pas-redraw <.../v6_pas_redraw_e1> --out <dir>   # writes cross_stack.json

Needs the payload trees the matrix reads (analysis/inputs/campaign/..., git-ignored), so it runs in a checkout or a git-archive copy whose
analysis/inputs/campaign holds them. Read-only: it writes cross_stack.json under --out and nothing else, and it changes no existing module.

What it computes (every rule imported from emit_v6_scoring / e1_analyze; the only new code is the stack list a rule ranges over):
  four-stack, as the paper has it (the PROOF that this step leaves the four-stack outputs unchanged):
    * the generalised functions at stacks = the four reproduce S.aggregators, S.invariant, S.invariant_pas, S.pair_set_changes and the
      E1 report's invariants lost/gained and leaders exactly, at 900, 901 and 902;
    * S.emit_redraw / S.emit_aggregators (at the four stacks) reproduce tables/scoring_{redraw,aggregators}_rows.tex as committed
      before pas entered them (frozen in tables/pre_pas_e1_baseline/ on 2026-10-22; the aggregation rows without their dropped
      footnote mark) byte for byte;
    * the 320-row headline-change statistics recomputed from the E1 payloads equal report.json's delta_per_seed.
  five-stack, pas redrawn (pas seed 901 / 902 substituted into the matrix exactly as e1_analyze.substitute does for the four):
    * the redraw table's columns over 400 rows: median, p90, largest, above 10 (pas paired against its own host_A seed-900
      re-evaluation, as IsaacLab is paired against its GPU-1 seed-900 re-evaluation, amendment G);
    * relations of the tie grid lost / gained over the 20 (algorithm, pair) rows of five stacks;
    * aggregation leaders over five stacks; pair sets of the 16 rows of Table orderings over five stacks;
    * the five aggregation rules over five stacks: scores, ranks, leader, tau_b against the five-stack mean rule, tau_b of the four
      stacks' order inside the five-stack ranking against today's four-stack order, and each of the four stacks' rank and score move;
    * pas's redraw lever (largest change of a five-seed cell mean, per algorithm) and its profile counts under the substitution.
  The pas repeat at seed 900 (host_A re-evaluation, 3 of 78 rows moved by one episode on a rate) is also substituted, as "900r", to show
  whether the non-bit-reproducible seed-900 rows move anything.
"""
import argparse
import copy
import hashlib
import itertools
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, V6)
sys.path.insert(0, os.path.join(V6, "e1"))
import emit_v6_tables as E  # noqa: E402
import emit_v6_scoring as S  # noqa: E402
import e1_analyze as A  # noqa: E402
import e1_run as R1  # noqa: E402
import pas_e1_report as P  # noqa: E402

EPS = S.EPS
FOUR, FIVE = list(E.SIMS), list(E.SIMS_ALL)
E1_DATA = os.path.join(V6, "e1", "data")
E1_MANIFEST = os.path.join(V6, "e1", "e1_final_manifest.csv")
RULES5 = list(S.RULE_NAMES)
BASE = os.path.join(E.OUT, "pre_pas_e1_baseline")   # the scoring tables as committed before pas entered them (fee4127d)
OLD_AGG_MARK = r"$^{a}$"                             # the four-stack-only mark those aggregation rows carried


class Refuse(Exception):
    pass


# ------------------------------------------------------------------ the rules, over a stack list
def aggregators_over(C, stacks, rule="final"):
    """S.aggregators with the stack list as a parameter (same formulas, same EPS)."""
    cm = {(s, al, sc): sum(S.seeds_of(C, s, sc, al, rule)) / 5 for s in stacks for al in E.ALGOS for sc in E.SCEN}
    out = {"mean": {s: sum(cm[(s, al, sc)] for al in E.ALGOS for sc in E.SCEN) / 16 for s in stacks},
           "best": {s: sum(max(cm[(s, al, sc)] for al in E.ALGOS) for sc in E.SCEN) / 8 for s in stacks},
           "reliable": {s: float(sum(min(S.seeds_of(C, s, sc, al, rule)) >= S.HIGH for al in E.ALGOS for sc in E.SCEN))
                        for s in stacks},
           "worst": {s: min(max(cm[(s, al, sc)] for al in E.ALGOS) for sc in E.SCEN) for s in stacks}}
    borda = {s: 0.0 for s in stacks}
    for al in E.ALGOS:
        for sc in E.SCEN:
            for s in stacks:
                lower = sum(cm[(t, al, sc)] < cm[(s, al, sc)] - EPS for t in stacks)
                tied = sum(abs(cm[(t, al, sc)] - cm[(s, al, sc)]) <= EPS for t in stacks if t != s)
                borda[s] += lower + 0.5 * tied
    out["borda"] = borda
    return out


def kendall_over(x, y, stacks):
    """S.kendall (tau-b, ties handled, 0.0 when one side is all tied) over the pairs of a stack list."""
    c = d = tx = ty = 0
    pairs = list(itertools.combinations(stacks, 2))
    for a, b in pairs:
        u, v = x[a] - x[b], y[a] - y[b]
        tx += abs(u) <= EPS
        ty += abs(v) <= EPS
        c += (u > EPS and v > EPS) or (u < -EPS and v < -EPS)
        d += (u > EPS and v < -EPS) or (u < -EPS and v > EPS)
    n0 = len(pairs)
    den = ((n0 - tx) * (n0 - ty)) ** 0.5
    return (c - d) / den if den else 0.0


def leader_over(scores, stacks):
    top = max(scores[s] for s in stacks)
    lead = [s for s in stacks if scores[s] >= top - EPS]
    return lead[0] if len(lead) == 1 else None


def ranks(scores, stacks):
    """Competition ranks (1 = highest; equal scores within EPS share the better rank)."""
    return {s: 1 + sum(scores[t] > scores[s] + EPS for t in stacks) for s in stacks}


def order_text(scores, stacks, dec=1):
    """Plain-text form of S.order_text over a stack list: 'CF 45.2 > PA 35.6 > ...', '=' for equal scores."""
    order = sorted(stacks, key=lambda s: (-scores[s], FIVE.index(s)))
    out = f"{S.ABBR[order[0]]} {scores[order[0]]:.{dec}f}"
    for prev, s in zip(order, order[1:]):
        out += (" = " if abs(scores[prev] - scores[s]) <= EPS else " > ") + f"{S.ABBR[s]} {scores[s]:.{dec}f}"
    return out


def tally_over(C, pairs, rule, alpha, margin):
    out = {}
    for al in E.ALGOS:
        for a, b in pairs:
            r = [S.relation(S.seeds_of(C, a, sc, al, rule), S.seeds_of(C, b, sc, al, rule), alpha, margin) for sc in E.SCEN]
            out[(al, a, b)] = (r.count(1), r.count(0), r.count(-1))
    return out


def invariant_over(C, pairs):
    """S.invariant over a pair list: one nonzero sign of wins minus losses under every tie rule of GRID and both checkpoint rules."""
    tallies = [tally_over(C, pairs, rule, alpha, margin) for rule in E.RULES for _, alpha, margin in S.GRID]
    out = {}
    for key in tallies[0]:
        signs = {(t[key][0] > t[key][2]) - (t[key][0] < t[key][2]) for t in tallies}
        if len(signs) == 1 and signs != {0}:
            out[key] = signs.pop()
    return out


def pairs_of(C, stacks):
    """{(algo, scenario): [detected pairs]} over a stack list (S.detected_pairs, the primary rule)."""
    return {(al, sc): S.detected_pairs({s: S.seeds_of(C, s, sc, al, "final") for s in stacks}) for al in E.ALGOS for sc in E.SCEN}


def pair_changes(C0, C1, stacks):
    p0, p1 = pairs_of(C0, stacks), pairs_of(C1, stacks)
    return {k: (p0[k], p1[k]) for k in sorted(p0, key=lambda k: (E.SCEN.index(k[1]), E.ALGOS.index(k[0]))) if set(p0[k]) != set(p1[k])}


def pairs_of_five():
    return list(itertools.combinations(FIVE, 2))


# ------------------------------------------------------------------ inputs
def pas_rows():
    return P.load_rows()


def pas_values(redraw_dir, rows, e):
    """{("pas", sc, algo, seed): headline at eval seed e}: the keys e1_analyze.substitute takes."""
    out = {}
    for r in rows:
        d = json.load(open(os.path.join(redraw_dir, f"seed{e}", r["run"] + ".json"), encoding="utf-8"))
        out[(E.PAS, r["sc"], r["algo"], str(r["seed"]))] = float(d[r["metric"]])
    return out


def four_stack_deltas(C, e1):
    """The 320-row |headline(e) - headline(900)| lists of E1 (stored value, IsaacLab paired on GPU 1), from e1_analyze's own loaders;
    refuses unless their summary equals report.json's delta_per_seed."""
    rows = R1.load_manifest(E1_MANIFEST)
    base = A.paired_baseline(rows, A.stored_headlines(rows, E.ROOT), A.phase_headlines(rows, E1_DATA, "gate900", only_ok=False))
    vp = {d["run"]: d["ok"] or bool(d.get("provenance_only"))
          for d in map(json.loads, open(os.path.join(E1_DATA, "gate900", "verdicts.jsonl"), encoding="utf-8"))}
    out = {}
    for sd in (901, 902):
        vals = A.redraw_values(rows, E1_DATA, sd, vp)
        got = A.delta_stats([(base[k], v) for k, v in vals.items()])
        want = e1["redraws"][str(sd)]["delta_per_seed"]
        if json.loads(json.dumps(got)) != want:
            raise Refuse(f"seed {sd}: recomputed four-stack deltas {got} != report {want}")
        out[sd] = [abs(base[k] - v) for k, v in vals.items()]
    return out


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------ analysis
def build(pas_redraw):
    C = E.cells(E.load())
    S.check_complete(C)
    e1 = json.load(open(S.E1_REPORT, encoding="utf-8"))
    wall = json.load(open(S.WALL, encoding="utf-8"))
    rows = pas_rows()
    four = S.redrawn_cells(C, e1)                     # refuses unless it reproduces the E1 report's own order changes
    cells = {"900": C}
    for sd in (901, 902):
        cells[str(sd)], n = A.substitute(four[sd], pas_values(pas_redraw, rows, sd))
        if n != 80:
            raise Refuse(f"seed {sd}: {n} pas values substituted, want 80")
    cells["900r"], _ = A.substitute(C, pas_values(pas_redraw, rows, 900))   # pas host_A repeat at seed 900 only

    # ---------- proof: the four-stack outputs are unchanged
    proof = {}
    for k, c in cells.items():
        for rule in E.RULES:
            if aggregators_over(c, FOUR, rule) != S.aggregators(c, rule):
                raise Refuse(f"aggregators_over != S.aggregators at {k}/{rule}")
        if invariant_over(c, S.PAIRS) != S.invariant(c) or invariant_over(c, S.PAS_PAIRS) != S.invariant_pas(c):
            raise Refuse(f"invariant_over != S.invariant / S.invariant_pas at {k}")
    fin4 = S.aggregators(C, "final")
    for r in RULES5:
        if abs(kendall_over(fin4[r], fin4["mean"], FOUR) - S.kendall(fin4[r], fin4["mean"])) > 1e-12:
            raise Refuse(f"kendall_over != S.kendall for {r}")
    s_changes = S.pair_set_changes(C, four)
    my_changes = {sd: list(pair_changes(C, four[sd], FOUR)) for sd in (901, 902)}
    if s_changes != my_changes:
        raise Refuse(f"pair_changes over four {my_changes} != S.pair_set_changes {s_changes}")
    inv0 = S.invariant(C)
    for sd in (901, 902):
        lost, gained = A.invariant_changes(C, four[sd])
        b = e1["redraws"][str(sd)]
        if [list(x) for x in lost] != b["invariants_lost"] or [list(x) for x in gained] != b["invariants_gained"]:
            raise Refuse(f"seed {sd}: invariants lost/gained differ from the E1 report")
        if {k: S.leader(v) for k, v in S.aggregators(four[sd], "final").items()} != b["leaders"]:
            raise Refuse(f"seed {sd}: four-stack leaders differ from the E1 report")
    # The tables as committed before pas entered them (frozen in tables/pre_pas_e1_baseline/ when the paper took pas in,
    # the PI 2026-10-22). The four-stack aggregation rows are compared without the footnote mark the paper then dropped, and
    # with the non-breaking space it then put between a stack's code and its score read as a space.
    committed = {name: open(os.path.join(BASE, f"scoring_{name}_rows.tex"), encoding="utf-8").read()
                 for name in ("redraw", "aggregators")}
    if S.emit_redraw(e1, s_changes) != committed["redraw"] or \
            S.emit_aggregators(C, stacks=FOUR).replace("~", " ") != committed["aggregators"].replace(OLD_AGG_MARK, ""):
        raise Refuse("the emitted four-stack REDRAW / AGGREGATORS blocks differ from the pre-pas committed tables")
    d4 = four_stack_deltas(C, e1)
    proof = {"generalised_rules_equal_at_four": True, "e1_invariants_and_leaders_reproduced": True,
             "pair_set_changes_four": {str(k): [f"{al} {sc}" for al, sc in v] for k, v in s_changes.items()},
             "committed_tables_reproduced": {f"scoring_{n}_rows.tex": sha(os.path.join(BASE, f"scoring_{n}_rows.tex"))
                                             for n in committed},
             "e1_report_sha256": sha(S.E1_REPORT), "delta_per_seed_reproduced": True}

    # ---------- five-stack redraw table (Table S20's columns, 400 rows)
    pas_H = {e: pas_values(pas_redraw, rows, e) for e in (900, 901, 902)}
    redraw5 = {}
    pairs5 = pairs_of_five()
    inv5 = {k: invariant_over(c, pairs5) for k, c in cells.items()}
    agg5 = {k: aggregators_over(c, FIVE, "final") for k, c in cells.items()}
    lead5 = {k: {r: leader_over(v, FIVE) for r, v in a.items()} for k, a in agg5.items()}
    lead4 = {k: {r: S.leader(v) for r, v in S.aggregators(c, "final").items()} for k, c in cells.items()}
    for sd in ("901", "902", "900r"):
        e = 900 if sd == "900r" else int(sd)
        pas_d = [abs(pas_H[e][k] - pas_H[900][k]) for k in pas_H[900]] if sd != "900r" else \
                [abs(pas_H[900][k] - C[k[:3]]["final"]["per_seed"][k[3]]) for k in pas_H[900]]
        four_d = d4[int(sd)] if sd != "900r" else []
        allx = four_d + pas_d
        lost = sorted(k for k in inv5["900"] if inv5[sd].get(k) != inv5["900"][k])
        gained = sorted(k for k in inv5[sd] if inv5["900"].get(k) != inv5[sd][k])
        ch5 = pair_changes(C, cells[sd], FIVE)
        redraw5[sd] = {
            "rows": len(allx), "median": statistics.median(allx), "p90": round(P.p90(allx), 4), "max": max(allx),
            "n_over_10": sum(x > 10 for x in allx), "n_zero": sum(x == 0 for x in allx),
            "pas_only": P.dist(pas_d),
            "relations_lost": [list(k) for k in lost], "relations_gained": [list(k) for k in gained],
            "leaders_changed_five": sorted(r for r in RULES5 if lead5[sd][r] != lead5["900"][r]),
            "leaders_changed_four": sorted(r for r in RULES5 if lead4[sd][r] != lead4["900"][r]),
            "pair_sets_changed_five": [{"row": f"{sc} {al}", "at_900": S.pairs_text(a, tex=False), "redrawn": S.pairs_text(b, tex=False)}
                                       for (al, sc), (a, b) in ch5.items()],
            "pair_sets_changed_with_pas": [f"{sc} {al}" for (al, sc), (a, b) in ch5.items()
                                           if any(E.PAS in p for p in set(a) ^ set(b))]}

    # ---------- five-stack aggregation (both checkpoint rules at 900; the final rule at every draw)
    fin4_900 = S.aggregators(C, "final")
    agg = {}
    for k in ("900", "901", "902", "900r"):
        a5, a4 = agg5[k], S.aggregators(cells[k], "final")
        agg[k] = {}
        for r in RULES5:
            r5, r4 = ranks(a5[r], FIVE), ranks(a4[r], FOUR)
            agg[k][r] = {"scores5": {s: round(a5[r][s], 4) for s in FIVE}, "ranks5": r5, "ranks4": r4,
                         "order5": order_text(a5[r], FIVE, 0 if r == "reliable" else 1),
                         "order4": order_text(a4[r], FOUR, 0 if r == "reliable" else 1),
                         "leader5": lead5[k][r], "leader4": lead4[k][r],
                         "tau_vs_mean5": round(kendall_over(a5[r], a5["mean"], FIVE), 4),
                         "tau_four_inside_five_vs_four_today": round(kendall_over(a5[r], fin4_900[r], FOUR), 4),
                         "tau_four_inside_five_vs_four_same_draw": round(kendall_over(a5[r], a4[r], FOUR), 4),
                         "four_stack_moves": {s: {"rank4": r4[s], "rank5": r5[s], "score4": round(a4[r][s], 4),
                                                  "score5": round(a5[r][s], 4)} for s in FOUR}}
    best5 = aggregators_over(C, FIVE, "best")
    agg_best = {r: {"order5": order_text(best5[r], FIVE, 0 if r == "reliable" else 1), "leader5": leader_over(best5[r], FIVE),
                    "order4": order_text(S.aggregators(C, "best")[r], FOUR, 0 if r == "reliable" else 1)} for r in RULES5}

    # ---------- the relations pas has at each draw, its lever and profile
    pas_inv = {k: {f"{al} {S.ABBR[a]}-{S.ABBR[b]}": sgn for (al, a, b), sgn in invariant_over(c, S.PAS_PAIRS).items()}
               for k, c in cells.items()}
    moves = {}
    for e in (901, 902):
        for al in E.ALGOS:
            for sc in E.SCEN:
                ks = [k for k in pas_H[900] if k[1] == sc and k[2] == al]
                if ks:
                    m = abs(statistics.mean(pas_H[e][k] for k in ks) - statistics.mean(pas_H[900][k] for k in ks))
                    moves.setdefault(al, []).append((m, sc, e))
    lever = {al: {"largest": round(max(v)[0], 2), "scenario": max(v)[1], "eval_seed": max(v)[2]} for al, v in moves.items()}
    prof = {k: {al: list(S.profile_pas(c, wall, al)[:3]) for al in E.ALGOS} for k, c in cells.items()}
    tiegrid_pas = {k: {f"{al} {S.ABBR[a]}-{S.ABBR[b]}": list(v) for (al, a, b), v in
                       tally_over(c, S.PAS_PAIRS, "final", S.ALPHA, S.MARGIN).items()} for k, c in cells.items()}
    pairs_pas_900 = {f"{sc} {al}": S.pairs_text(v, tex=False) for (al, sc), v in pairs_of(C, FIVE).items()}
    return {"proof_four_stack_unchanged": proof, "redraw_table_five": redraw5, "aggregation": agg, "aggregation_best_900": agg_best,
            "invariant_five_900": {f"{al} {S.ABBR[a]}-{S.ABBR[b]}": s for (al, a, b), s in sorted(inv5["900"].items())},
            "invariant_four_900": {f"{al} {S.ABBR[a]}-{S.ABBR[b]}": s for (al, a, b), s in sorted(inv0.items())},
            "pas_invariants": pas_inv, "pas_tiegrid_primary": tiegrid_pas, "pas_redraw_lever": lever, "pas_profile": prof,
            "pairs_five_900": pairs_pas_900}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pas-redraw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        rep = build(a.pas_redraw)
    except (Refuse, S.Refuse, E.Refuse) as e:
        print(f"REFUSE  {e}")
        return 1
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "cross_stack.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: rep["redraw_table_five"][k] for k in rep["redraw_table_five"]}, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
