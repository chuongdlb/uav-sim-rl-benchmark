#!/usr/bin/env python3
"""Emit the stack-scoring tables of the manuscript from the v6 per-seed records.

    .venv/bin/python analysis/emit_v6_scoring.py            # write tables/scoring_*.tex + scoring_summary.json
    .venv/bin/python analysis/emit_v6_scoring.py --check    # diff the marked blocks in main.tex/supp; exit 1 on drift
    .venv/bin/python analysis/emit_v6_scoring.py --paste    # rewrite the marked blocks in place

BLOCKS (each pasted between `%% V6_<NAME>_BEGIN` / `%% V6_<NAME>_END` markers):
  ORDERINGS    main  tab:orderings     the detected pairs of stacks per scenario and algorithm, final checkpoint
  PROFILE      main  tab:profile       attained / reliable / final-versus-best / median hours, PPO / TD3 per stack
  AGGREGATORS  supp  stab:aggregators  five aggregation rules, both checkpoint rules, Kendall tau against the mean rule
  TIEGRID      supp  stab:tiegrid      pairwise counts under five tie rules, and the invariant relations
  CONTACT      supp  stab:contact       contact share at 0.15 m per stack, scenario and algorithm (E2), with the detected pairs
  REDRAW       supp  stab:redraw        change of the run headlines under two evaluation-seed redraws (E1)
  The ORDERINGS block marks, with a double dagger, a cell whose SET OF DETECTED PAIRS differs at a redrawn evaluation seed
  (recomputed here from the E1 redraw payloads, see redrawn_cells / pair_set_changes).

Sources: the same selection as the benchmark matrix (emit_v6_tables.load / cells), and tables/walltime.json.

DETECTION RULE (docs/specs/2026-10-09-simulator-scoring-design.md, 5.2). For one algorithm and one scenario,
cell A is detected ahead of cell B when a two-sided exact permutation test of the difference in the two five-seed means
(all 252 splits of the ten pooled values) gives p < 0.05 AND the means differ by at least 10 points. Anything else is
"no detected difference", which is not equality. With five seeds per side the smallest attainable p is 2/252, so this is
a descriptive detection rule, not a significance claim.

DETECTED PAIRS (peer review 2026-10-15, item M4). The paper lists, per scenario and algorithm, the ordered pairs A>B with A
detected ahead of B (detected_pairs, pairs_text), and nothing else. Non-separation is not transitive, so the layered chain
this emitter used to print (C ~ I > G ~ F) implied pairs the test never detected (S4 TD3: C-I p = 0.087, I-G p = 0.444).
`layers` / `render` stay because e1/e1_analyze.py and e2/e2_analyze.py import them for their own reports; no paper block
uses them. In the contact table fewer contacts are ahead (E2's rule applied to the non-contact rate 100 - r, the same pairs).

REFUSES (exit 1, nothing written): a cell without exactly the five per-seed headlines under either rule, or a cell
withheld for a pending re-run.

FIFTH STACK (ProjectAirSim, code PA; PPO since 2026-10-14/17, TD3 since 2026-10-21, the PI "Yes"). The statistics above are
unchanged; what pas enters, under each algorithm where its cells are filled (both, on all eight scenarios, S4/S6/S7 from its
course-reward arms):
  * ORDERINGS: pas joins the pairs of both columns on all eight scenarios.
  * PROFILE: a P row, PPO / TD3 counts over the eight scenarios and the median hours of walltime.json pas_ppo / pas_td3.
  * TIEGRID: rows for the four GP/CF/FM/IL--PA pairs under each algorithm, over the eight scenarios.
  * AGGREGATORS (the PI 2026-10-22, "1. Yes, 2 yes 3 ok"): every rule (mean over 16 cells, best algorithm per scenario, cells
    with every seed >= 90, worst scenario, Borda over 16 cells) ranks the five stacks, with Kendall tau-b against the five-stack
    mean rule; Borda runs to 64 (four other stacks per cell). The rules are e1_pas/cross_stack.py's (aggregators_over,
    kendall_over, leader_over, order_text), which equal this module's four-stack functions at the four stacks. Before
    2026-10-22 the rules stayed four-stack and each row carried a mark (pas was not redrawn; before 2026-10-21, it had no TD3).
  * CONTACT (E2): pas has no re-score, column `--`.
  * REDRAW (E1, and the pas redraw of 2026-10-22): the table is per redraw seed. Its row is computed over the 400 final
    checkpoints of the five stacks (redraw_five): the four stacks' 320 headline changes are E1's (cross_stack.four_stack_deltas,
    which refuses unless they reproduce the E1 report), pas's 80 are paired against pas's own host_A re-evaluation at seed 900
    (analysis/inputs/campaign/v6_pas_redraw_e1, read by pas_redraw_values), as IsaacLab is paired against GPU 1; relations lost /
    gained over the 20 (algorithm, pair) rows of five stacks, leaders of the five-stack rules, and the detected pairs of the
    rows of Table orderings over five stacks (pas's seed 901 / 902 headlines substituted into the matrix as the four stacks'
    are, redrawn_cells). The double dagger of ORDERINGS uses the same five-stack comparison.
The four-stack functions (profile, aggregators, tally, invariant, describe, best_rule_changes) keep their four-stack meaning
and defaults; the pas additions are separate (profile_pas, tally_pas, invariant_pas, describe_pas, ...). The prose states the
pas relations as their own clause, scoped to the scenarios it is scored on (describe_pas; audit 10-14), not merged into the four-stack
sentence.
"""
import argparse
import csv
import functools
import itertools
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_v6_tables as E  # noqa: E402
import blind_floor as BF  # noqa: E402  (r97: the S5/S6 blind-floor rule of an attained cell)

WALL = os.path.join(E.OUT, "walltime.json")
ALPHA, MARGIN = 0.05, 10.0          # primary detection rule
FLOOR, HIGH, ATTAIN = E.FLOOR_PTS, 90.0, 50.0
FB_GAP = 5.0                          # a cell counts as final-versus-best different above this many points
EPS = 1e-9
NAME = {"gpb": "gym-pybullet", "cf": "CrazyFlow", "fm": "Flightmare", "il": "IsaacLab", "pas": "ProjectAirSim"}
ABBR = {"gpb": "GP", "cf": "CF", "fm": "FM", "il": "IL", "pas": "PA"}   # two-letter stack codes (G, C, F, I, P clash with equation symbols)
# The single letters stay for the frozen analysis reports (e1, e2, e3 json): render() writes them into the E1 report's order changes,
# which redrawn_cells compares, and e3_analyze writes them into its pair strings. No paper block prints them.
ABBR1 = {"gpb": "G", "cf": "C", "fm": "F", "il": "I", "pas": "P"}
ALGO = {"ppo": "PPO", "td3": "TD3"}
STRESSOR = {"S1": "fixed goal", "S2": "goal re-draw", "S3": "moving goal", "S4": "gate course",
            "S5": "obstacle field", "S6": "gates and obstacles", "S7": "maze", "S8": "moving target"}
GRID = [(r"$p<0.05$, 10 pts", 0.05, 10.0), (r"$p<0.05$, 5 pts", 0.05, 5.0), (r"$p<0.05$, 20 pts", 0.05, 20.0),
        (r"$p<0.01$, 10 pts", 0.01, 10.0), ("band of 5 pts", None, 5.0)]
PAIRS = list(itertools.combinations(E.SIMS, 2))
PAS_PAIRS = [(s, E.PAS) for s in E.SIMS]      # the four pairs pas adds (PPO, the eight scenarios)
RULE_NAMES = {"mean": "Mean over the 16 cells", "best": "Best algorithm per scenario",
              "reliable": r"Cells with every seed $\geq$90", "worst": "Worst scenario, best algorithm",
              "borda": "Borda count over the 16 cells"}


E1_REPORT = os.path.join(E.ROOT, "analysis", "inputs", "e1", "data", "report.json")
E2_REPORT = os.path.join(E.ROOT, "analysis", "inputs", "e2", "data", "e2_report.json")
E3_PAS_REPORT = os.path.join(E.ROOT, "analysis", "inputs", "e3_pas", "data", "e3_pas_report.json")   # pas re-score, 2026-11-03
# r76: the evaluation-only bundle (H3) redrew all 400 final checkpoints and re-scored the task-reward S5/S7 finals of gym-pybullet,
# CrazyFlow, Flightmare and ProjectAirSim at 0.15 and 0.25 m (IsaacLab's E23 rows were not run). Its audited analyzer output
# (branch h3-analyzers 5e3e97be, out_r4, byte copies) gives the REDRAW rows, the redraw double dagger and the S5/S7 CONTACT rows in
# task mode; the S6 CONTACT rows stay those of the E2 report (five stacks).
H3_DIR = os.path.join(E.ROOT, "analysis", "inputs", "h3an", "out_r9")
H3_TAUS = ("0.15", "0.25")
LEADER_LABEL = {"mean": "mean", "best": "best algorithm", "reliable": "every seed $\\geq$90", "worst": "worst scenario",
                "borda": "Borda count"}
E1_DIR = os.path.join(HERE, "e1")
E1_PAS_DIR = os.path.join(HERE, "e1_pas")
PAS_EVAL_SEEDS = (900, 901, 902)      # pas: its own host_A re-evaluation at the reported seed, and the two redraws
PAS_REDRAW_ROWS = 80                  # 8 scenarios x 2 algorithms x 5 seeds, final checkpoints
BOUNDARY_MARK = r"$^{\ddagger}$"       # the set of detected pairs differs at a redrawn evaluation seed
CONTACT_ORDER = [f"{sc}_{al}" for sc in ("S5", "S6", "S7") for al in E.ALGOS]
CONTACT_TAUS, CONTACT_TAU = ("0.0", "0.15", "0.22"), "0.15"


class Refuse(Exception):
    pass


# ROTOR (restructure 2026-11-28, maintainer decision b). Rule: a printed quantity whose definition spans a pending cell
# (emit_v6_tables.ROTOR_TD3_PENDING) is printed as pending or withheld, never recomputed over a subset of its cells.
#   per-row outputs (ORDERINGS, BH): the stacks scored_sims enters (pending cells are unfilled, so they are left out of their row);
#   PROFILE: a (stack, algorithm) half with a pending scenario prints pending; TIEGRID: a pair touching a pending cell prints pending;
#   AGGREGATORS (rules over all 16 cells of a stack), the summary leaders, CONTACT and REDRAW (H3 bundle, computed on the attitude /
#   wrench rows) and the ORDERINGS redraw double dagger: withheld until the rotor TD3 cells and the rotor redraw are complete.
WITHHELD_ROTOR = ()      # CONTACT is emitted once rotor_contact/out exists (maintainer item 2); REDRAW since rotor_redraw/out holds the TD3 rotor redraws (2026-11-30)
ROTOR_CONTACT = os.path.join(E.ROOT, "analysis", "inputs", "rotor_contact", "out", "contact.json")
# rotor PPO cells without a valid redraw at seeds 901 / 902: the CrazyFlow S8 redraw payloads (host_A ~/cf_motor_measures/{e1,e902}) scored
# the harmonized-reward run cf_motor/runs/cf_S8_ppo_s*_cf_motor_host_A, not the task-reward final of task_cf_motor_ppo
#
REDRAW_INCOMPLETE = (("cf", "S8", "ppo"),)
# the rotor-level redraw analysis (rotor_redraw/build_rotor_redraw.py: h3_analyze.e1 on the rotor rows, pending TD3 rows dropped). Written
# only when every rotor redraw exists (the cf S8 task finals at 901 / 902 are the last); once it is there, the ORDERINGS double dagger is
# read from its pair_set_changed (REDRAW stays withheld: its relations and leaders span the pending TD3 cells).
ROTOR_REDRAW = os.path.join(E.ROOT, "analysis", "inputs", "rotor_redraw", "out", "e1.json")


def rotor_redraw_boundary(path=ROTOR_REDRAW):
    """{(algorithm, scenario)} whose detected pairs change under a redraw, from the rotor redraw analysis; None while it does not exist
    or still lists a rotor PPO cell without its redraw."""
    if not os.path.isfile(path):
        return None
    e1 = json.load(open(path, encoding="utf-8"))
    # 2026-11-30: the redraw analysis covers the PPO and the TD3 rotor cells (td3_xhost payloads at seeds 901 and 902); a rotor cell of either algorithm
    # without its redraw makes it incomplete
    cells = {f"{s}_{sc}_{a}" for s, sc, a in E.rotor_cells()}
    if any(m.split("@")[0] in cells for m in e1.get("missing_redraw", [])):
        return None
    return {(k.split("_")[1], k.split("_")[0]) for k in e1["pair_set_changed"]}


def rotor_mode(C):
    """True when C holds the rotor rows (emit_v6_tables.cells in rotor mode: C.rotor_on, a pending cell "rotor_pending"; no TD3 cell is
    pending since the fold-td3 arms, 2026-11-29). The claims that need an analysis not yet rebuilt on the rotor rows stay withheld (WITHHELD_ROTOR)."""
    return bool(getattr(C, "rotor_on", False)) or any(c.get("rotor_pending") for c in C.values())


def pending_note(C):
    """The visible marker of the rows that leave pending cells out (maintainer 2026-11-28, item 4), built from the pending cells of C:
    'TD3: CrazyFlow and IsaacLab rows and gym-pybullet S8 pending.' None when no cell is pending."""
    parts = []
    for al in E.ALGOS:
        rows = [s for s in E.SIMS_ALL if all(E.is_pending(C, s, sc, al) for sc in E.SCEN if (s, sc, al) in C)
                and any(E.is_pending(C, s, sc, al) for sc in E.SCEN if (s, sc, al) in C)]
        cells = [f"{NAME[s]} {sc}" for s in E.SIMS_ALL if s not in rows for sc in E.SCEN
                 if (s, sc, al) in C and E.is_pending(C, s, sc, al)]
        if not rows and not cells:
            continue
        what = ([f"{_and([NAME[s] for s in rows])} row{'s' if len(rows) > 1 else ''}"] if rows else []) + ([_and(cells)] if cells else [])
        parts.append(f"{ALGO[al]}: {' and '.join(what)} pending.")
    return " ".join(parts) or None


def _pend(C, sim, al, scens=None):
    """True when any cell of the stack and algorithm over `scens` (default all eight) is a pending rotor cell."""
    return any(E.is_pending(C, sim, sc, al) for sc in (scens or E.SCEN))


# ---------------------------------------------------------------- statistics
@functools.lru_cache(maxsize=None)
def _perm_p(a, b):
    pooled = a + b
    n, tot = len(a), sum(pooled)
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    hit = cnt = 0
    for idx in itertools.combinations(range(len(pooled)), n):
        sa = sum(pooled[i] for i in idx)
        cnt += 1
        hit += abs(sa / n - (tot - sa) / (len(pooled) - n)) >= obs - EPS
    return hit / cnt


def perm_p(a, b):
    """Two-sided exact permutation p of the difference in means over all splits of the pooled values."""
    return _perm_p(tuple(a), tuple(b))


def relation(a, b, alpha=ALPHA, margin=MARGIN):
    """+1 if cell a is detected ahead of b, -1 if behind, 0 for no detected difference. alpha=None: margin only."""
    d = sum(a) / len(a) - sum(b) / len(b)
    if abs(d) < margin - EPS:
        return 0
    if alpha is not None and perm_p(a, b) >= alpha:
        return 0
    return 1 if d > 0 else -1


def layers(seeds, alpha=ALPHA, margin=MARGIN):
    """seeds {sim: five values}. Returns ([[sims in layer 1], ...], weak): weak is True when every pair in different
    layers is a detected pair, so the written order reads as a chain."""
    sims = list(seeds)
    rel = {(x, y): relation(seeds[x], seeds[y], alpha, margin) for x in sims for y in sims if x != y}
    ahead = {x: [y for y in sims if y != x and rel[(y, x)] == 1] for x in sims}
    lay = {}

    def depth(x):
        if x not in lay:
            lay[x] = 1 + max([depth(y) for y in ahead[x]], default=0)
        return lay[x]

    for x in sims:
        depth(x)
    out = [[x for x in sims if lay[x] == k] for k in range(1, max(lay.values()) + 1)]
    weak = all(rel[(x, y)] != 0 for i, a in enumerate(out) for b in out[i + 1:] for x in a for y in b)
    return out, weak


def render(seeds, alpha=ALPHA, margin=MARGIN):
    """(text, weak) for one scenario and algorithm."""
    means = {s: sum(v) / len(v) for s, v in seeds.items()}
    if all(m <= FLOOR for m in means.values()):
        return "all at floor", True
    lay, weak = layers(seeds, alpha, margin)
    if len(lay) == 1:
        return ("all high" if all(m >= HIGH for m in means.values()) else "none detected"), True
    key = lambda x: (-means[x], E.SIMS_ALL.index(x))  # noqa: E731
    return " > ".join(" ≈ ".join(ABBR1[x] for x in sorted(layer, key=key)) for layer in lay), weak


def detected_pairs(seeds, alpha=ALPHA, margin=MARGIN, lower_ahead=False):
    """seeds {sim: five values} -> [(A, B)]: A is detected ahead of B by relation() (the same permutation p and margin). Higher
    mean ahead; lower_ahead=True puts the lower mean ahead (the contact table: fewer contacts ahead). Listed by the rank of A,
    then of B (by mean, ties in stack order), so the pairs of the leading stack come first."""
    m = {s: sum(v) / len(v) for s, v in seeds.items()}
    order = sorted(seeds, key=lambda x: ((m[x] if lower_ahead else -m[x]), E.SIMS_ALL.index(x)))
    want = -1 if lower_ahead else 1
    return [(a, b) for i, a in enumerate(order) for b in order[i + 1:]
            if relation(seeds[a], seeds[b], alpha, margin) == want]


def pairs_text(pairs, tex=True):
    """'CF>GP, CF>FM' (tex: 'CF$>$GP, CF$>$FM', the sign is math: a bare > prints as an inverted question mark under OT1), or 'none'."""
    gt = "$>$" if tex else ">"
    return ", ".join(f"{ABBR[a]}{gt}{ABBR[b]}" for a, b in pairs) or "none"


def row_text(seeds, alpha=ALPHA, margin=MARGIN):
    """One cell of Table 5a: the detected pairs; with none detected, 'all at floor' (every mean at most FLOOR), 'all high'
    (every mean at least HIGH) or 'none'."""
    pairs = detected_pairs(seeds, alpha, margin)
    means = [sum(v) / len(v) for v in seeds.values()]
    if not pairs and all(x <= FLOOR for x in means):
        return "all at floor"
    if not pairs and all(x >= HIGH for x in means):
        return "all high"
    return pairs_text(pairs)


# ------------------------------------------------------------------ cells
def seeds_of(C, sim, sc, al, rule):
    return [C[(sim, sc, al)][rule]["per_seed"][k] for k in E.SEEDS]


def has_pas(C):
    return (E.PAS, "S1", "ppo") in C and E.is_filled(C, E.PAS, "S1", "ppo")


def scored_sims(C, sc, al):
    """The stacks that enter the order of one scenario and algorithm: the four, plus pas where its cell is filled
    (PPO and TD3, on all eight scenarios)."""
    return [s for s in E.SIMS_ALL if (s, sc, al) in C and E.is_filled(C, s, sc, al)]


def check_complete(C):
    pend = sorted(f"{s}_{sc}_{al}/{r}" for (s, sc, al), c in C.items() for r in E.RULES if c[r].get("pending"))
    if pend:
        raise Refuse(f"cells withheld for a pending re-run: {pend}")
    for (s, sc, al), c in C.items():
        if c.get("unfilled"):
            continue                       # a pas cell with no rows
        for r in E.RULES:
            ps = c[r]["per_seed"]
            if sorted(ps) != sorted(E.SEEDS) or any(v is None for v in ps.values()):
                raise Refuse(f"{s}_{sc}_{al}/{r}: need the five per-seed headlines, got {ps}")


def profile(C, wall):
    """{(sim, algo): (attained, reliable, final-vs-best, median hours)}; None for a half with a pending rotor cell."""
    out = {}
    for al in E.ALGOS:
        for s in E.SIMS:
            if _pend(C, s, al):
                out[(s, al)] = None          # ROTOR: the count is over all eight scenarios, one of which is pending
                continue
            att = rel = fb = 0
            for sc in E.SCEN:
                v = seeds_of(C, s, sc, al, "final")
                b = seeds_of(C, s, sc, al, "best")
                a, r = BF.attained_reliable_cell(v, s, sc, ATTAIN)       # r97: S5 and S6 also need floor + 10 on the cell mean
                att += a
                rel += r
                fb += abs(sum(v) / 5 - sum(b) / 5) > FB_GAP + EPS
            out[(s, al)] = (att, rel, fb, wall[f"{s}_{al}"]["median_h"])
    return out


def profile_pas(C, wall, al="ppo"):
    """(attained, reliable, final-vs-best, median hours, scenarios) for one pas algorithm, over the scenarios where its cell is
    filled (all eight, under both algorithms); hours from walltime.json pas_<al>."""
    att = rel = fb = n = 0
    for sc in E.SCEN:
        if not E.is_filled(C, E.PAS, sc, al):
            continue
        n += 1
        v = seeds_of(C, E.PAS, sc, al, "final")
        b = seeds_of(C, E.PAS, sc, al, "best")
        a, r = BF.attained_reliable_cell(v, E.PAS, sc, ATTAIN)
        att += a
        rel += r
        fb += abs(sum(v) / 5 - sum(b) / 5) > FB_GAP + EPS
    return (att, rel, fb, wall[f"pas_{al}"]["median_h"], n)


def aggregators(C, rule="final"):
    """{key: {sim: score}}, higher is better, for the five aggregation rules. ROTOR: refused while a cell is pending (each rule spans
    all 16 cells of a stack)."""
    if any(c.get("rotor_pending") for c in C.values()):      # 2026-11-30: no cell is pending since the fold-td3 arms; the guard fires only if one is
        raise Refuse("aggregation rules withheld: they span all 16 cells of a stack and a rotor cell is pending")
    cm = {(s, al, sc): sum(seeds_of(C, s, sc, al, rule)) / 5 for s in E.SIMS for al in E.ALGOS for sc in E.SCEN}
    out = {"mean": {s: sum(cm[(s, al, sc)] for al in E.ALGOS for sc in E.SCEN) / 16 for s in E.SIMS},
           "best": {s: sum(max(cm[(s, al, sc)] for al in E.ALGOS) for sc in E.SCEN) / 8 for s in E.SIMS},
           "reliable": {s: float(sum(min(seeds_of(C, s, sc, al, rule)) >= HIGH for al in E.ALGOS for sc in E.SCEN))
                        for s in E.SIMS},
           "worst": {s: min(max(cm[(s, al, sc)] for al in E.ALGOS) for sc in E.SCEN) for s in E.SIMS}}
    borda = {s: 0.0 for s in E.SIMS}
    for al in E.ALGOS:
        for sc in E.SCEN:
            for s in E.SIMS:
                lower = sum(cm[(t, al, sc)] < cm[(s, al, sc)] - EPS for t in E.SIMS)
                tied = sum(abs(cm[(t, al, sc)] - cm[(s, al, sc)]) <= EPS for t in E.SIMS if t != s)
                borda[s] += lower + 0.5 * tied
    out["borda"] = borda
    return out


def kendall(x, y):
    """Kendall tau-b between two score dicts over the four stacks (tied scores handled); 0.0 when one side is all tied."""
    c = d = tx = ty = 0
    for a, b in PAIRS:
        u, v = x[a] - x[b], y[a] - y[b]
        tx += abs(u) <= EPS
        ty += abs(v) <= EPS
        c += (u > EPS and v > EPS) or (u < -EPS and v < -EPS)
        d += (u > EPS and v < -EPS) or (u < -EPS and v > EPS)
    n0 = len(PAIRS)
    den = ((n0 - tx) * (n0 - ty)) ** 0.5
    return (c - d) / den if den else 0.0


def leader(scores):
    top = max(scores.values())
    lead = [s for s in E.SIMS if scores[s] >= top - EPS]
    return lead[0] if len(lead) == 1 else None


def tally(C, rule, alpha, margin):
    """{(algo, a, b): (a ahead, no detected difference, a behind)} over the eight scenarios."""
    out = {}
    for al in E.ALGOS:
        for a, b in PAIRS:
            if _pend(C, a, al) or _pend(C, b, al):
                continue                     # ROTOR: a pair over the eight scenarios that touches a pending cell has no count
            r = [relation(seeds_of(C, a, sc, al, rule), seeds_of(C, b, sc, al, rule), alpha, margin) for sc in E.SCEN]
            out[(al, a, b)] = (r.count(1), r.count(0), r.count(-1))
    return out


def scenario_wins(C, al, a, b, rule="final", alpha=ALPHA, margin=MARGIN):
    """(scenarios on which stack a is detected ahead of b, scenarios on which it is detected behind) for one algorithm."""
    ahead, behind = [], []
    for sc in E.SCEN:
        r = relation(seeds_of(C, a, sc, al, rule), seeds_of(C, b, sc, al, rule), alpha, margin)
        (ahead if r > 0 else behind if r < 0 else []).append(sc)
    return ahead, behind


def pas_algos(C):
    """The algorithms under which pas has filled cells (both since 2026-10-21)."""
    return [al for al in E.ALGOS if (E.PAS, "S1", al) in C and E.is_filled(C, E.PAS, "S1", al)]


def tally_pas(C, rule, alpha, margin):
    """{(algo, a, "pas"): (a ahead, no detected difference, a behind)} for each algorithm pas has, over the scenarios where its cell
    of that algorithm is filled."""
    out = {}
    for al in pas_algos(C):
        scs = [sc for sc in E.SCEN if E.is_filled(C, E.PAS, sc, al)]
        for a, b in PAS_PAIRS:
            if _pend(C, a, al):
                continue                     # ROTOR: the pair touches a pending cell
            r = [relation(seeds_of(C, a, sc, al, rule), seeds_of(C, b, sc, al, rule), alpha, margin) for sc in scs]
            out[(al, a, b)] = (r.count(1), r.count(0), r.count(-1))
    return out


def best_rule_changes(C, with_pas=False):
    """Number of the 12 (algorithm, pair) rows whose counts differ between the final and the best checkpoint under at
    least one of the five tie rules of GRID (the five columns of Table S19). with_pas: the 4 pairs of pas under each algorithm it
    has are counted too (20 rows with PPO and TD3)."""
    keys = set()
    for _, alpha, margin in GRID:
        fin, best = tally(C, "final", alpha, margin), tally(C, "best", alpha, margin)
        keys |= {k for k in fin if fin[k] != best[k]}
        if with_pas:
            fin, best = tally_pas(C, "final", alpha, margin), tally_pas(C, "best", alpha, margin)
            keys |= {k for k in fin if fin[k] != best[k]}
    return len(keys)


def invariant(C):
    """{(algo, a, b): +1 (a ahead) or -1 (b ahead)} where wins minus losses has the same nonzero sign under every
    tie rule of GRID and at both checkpoint rules."""
    tallies = [tally(C, rule, alpha, margin) for rule in E.RULES for _, alpha, margin in GRID]
    out = {}
    for key in tallies[0]:
        signs = {(t[key][0] > t[key][2]) - (t[key][0] < t[key][2]) for t in tallies}
        if len(signs) == 1 and signs != {0}:
            out[key] = signs.pop()
    return out


def invariant_pas(C):
    """invariant() for the four pairs of pas under each algorithm it has, over the scenarios pas has (same rule: one nonzero sign
    under every tie rule of GRID and at both checkpoint rules)."""
    tallies = [tally_pas(C, rule, alpha, margin) for rule in E.RULES for _, alpha, margin in GRID]
    out = {}
    for key in tallies[0]:
        signs = {(t[key][0] > t[key][2]) - (t[key][0] < t[key][2]) for t in tallies}
        if len(signs) == 1 and signs != {0}:
            out[key] = signs.pop()
    return out


def _and(items):
    return items[0] if len(items) == 1 else " and ".join(items) if len(items) == 2 else ", ".join(items[:-1]) + ", and " + items[-1]


def describe(inv, algo, stacks=None):
    """The invariant relations of one algorithm as a sentence, built from the data. stacks: the stack list the relations
    range over (default the four; pass E.SIMS_ALL with the pas pairs merged into inv for the five-stack PPO sentence)."""
    stacks = stacks or E.SIMS
    ahead = {s: [] for s in stacks}
    for (al, a, b), sign in inv.items():
        if al == algo:
            win, lose = (a, b) if sign > 0 else (b, a)
            ahead[win].append(lose)
    groups = {}
    for s in stacks:
        if ahead[s]:
            groups.setdefault(tuple(sorted(ahead[s], key=E.SIMS_ALL.index)), []).append(s)
    parts = []
    for losers, winners in sorted(groups.items(), key=lambda kv: (-len(kv[0]), E.SIMS_ALL.index(kv[1][0]))):
        verb = "is" if len(winners) == 1 else "are"
        parts.append(f"{_and([NAME[w] for w in winners])} {verb} ahead of {_and([NAME[x] for x in losers])}")
    return ", and ".join(parts) if parts else "no stack is ahead of another"


SCEN_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def pas_scenarios(C, al="ppo"):
    """The scenarios on which pas has a filled cell of one algorithm (the scope of every pas relation)."""
    return [sc for sc in E.SCEN if E.is_filled(C, E.PAS, sc, al)]


def describe_pas(C, inv=None, al="ppo"):
    """The invariant relations of pas under one algorithm as a clause of its own, scoped to the scenarios pas is scored on. Audit
    10-14: pas's relations are stated apart from the four stacks' sentence (describe with stacks=E.SIMS_ALL would merge them).
    inv: invariant_pas(C) (computed if None)."""
    inv = invariant_pas(C) if inv is None else inv
    ahead = sorted((a for (a_l, a, b), s in inv.items() if a_l == al and b == E.PAS and s < 0), key=E.SIMS_ALL.index)
    behind = sorted((a for (a_l, a, b), s in inv.items() if a_l == al and b == E.PAS and s > 0), key=E.SIMS_ALL.index)
    parts = ([f"ahead of {_and([NAME[x] for x in ahead])}"] if ahead else []) + \
            ([f"behind {_and([NAME[x] for x in behind])}"] if behind else [])
    rel = " and ".join(parts) if parts else "neither ahead of nor behind another stack"
    n = len(pas_scenarios(C, al))
    return f"on the {SCEN_WORD.get(n, str(n))} scenarios it is scored on, {NAME[E.PAS]} is {rel}"


# ------------------------------------------------------------------ LaTeX
def order_text(scores, dec=1, stacks=None, sep=" "):
    """Stacks in descending score, written GP 45.2 $>$ CF 35.1 for LaTeX, with $=$ for equal scores. The signs are math:
    a bare > prints as an inverted question mark under the supplement's OT1 font encoding. stacks: default the four. sep: between
    a stack's code and its score ("~" keeps the two on one line when the order wraps, as the five-stack table does)."""
    stacks = stacks or E.SIMS
    order = sorted(stacks, key=lambda s: (-scores[s], E.SIMS_ALL.index(s)))
    out = f"{ABBR[order[0]]}{sep}{scores[order[0]]:.{dec}f}"
    for prev, s in zip(order, order[1:]):
        out += (" $=$ " if abs(scores[prev] - scores[s]) <= EPS else " $>$ ") + f"{ABBR[s]}{sep}{scores[s]:.{dec}f}"
    return out


def row_seeds(C, sc, al, rule="final"):
    """{sim: five values} of one row of Table 5a: the stacks scored_sims enters."""
    return {s: seeds_of(C, s, sc, al, rule) for s in scored_sims(C, sc, al)}


def _cross_stack():
    """analysis/cross_stack.py: the aggregation, invariant and pair rules over a stack list (imports this module:
    kept out of the module top)."""
    if E1_PAS_DIR not in sys.path:
        sys.path.insert(0, E1_PAS_DIR)
    import cross_stack as X  # noqa: E402
    return X


def pas_redraw_values(sources=None, rows=None):
    """{eval seed (900, 901, 902): {("pas", scenario, algo, seed): headline}} of ProjectAirSim's 80 final checkpoints (the PI
    2026-10-22). 900 is pas's own host_A re-evaluation of the reported draw, the reference its redraws are paired against. Read
    from the payload tree sources["pas_redraw"] (analysis/inputs/campaign/v6_pas_redraw_e1, git-ignored) after e1_pas/pas_e1_report
    re-hashes every line of its SHA256SUMS and checks every payload against its queue intent (load_redraw: scenario, algo,
    eval seed, 100 episodes, jitter 0.1, reward mode, checkpoint, contract hash, scorer, side record). Refuses when the tree is
    absent, any check fails, or a headline differs from the tracked record e1_pas/data/runs.csv. rows: the finals list
    (pas_e1_report.load_rows, the 80 reported final checkpoints, when None; a test passes its own)."""
    sources = sources or E.default_sources()
    tree = sources["pas_redraw"]
    if not os.path.isdir(tree):
        raise Refuse(f"pas redraw payloads not found: {tree}")
    P = E._e1_pas()
    try:
        P.verify_sums(tree)
        want = PAS_REDRAW_ROWS if rows is None else len(rows)
        rows = P.load_rows() if rows is None else rows
        pay = P.load_redraw(tree, rows)
    except P.Refuse as e:
        raise Refuse(f"pas redraw: {e}")
    rec = {r["run"]: r for r in csv.DictReader(open(os.path.join(sources["pas_e1_data"], "runs.csv"), newline="", encoding="utf-8"))}
    out = {e: {} for e in PAS_EVAL_SEEDS}
    for r in rows:
        k = (E.PAS, r["sc"], r["algo"], str(r["seed"]))
        w = rec.get(r["run"])
        if w is None or w["headline_key"] != r["metric"]:
            raise Refuse(f"pas redraw {r['run']}: not in e1_pas/data/runs.csv with headline {r['metric']}")
        for e in PAS_EVAL_SEEDS:
            v = float(pay[r["run"]][e][r["metric"]])
            if float(w[f"e{e}"]) != v:
                raise Refuse(f"pas redraw {r['run']} seed {e}: payload {v} != e1_pas/data/runs.csv {w[f'e{e}']}")
            out[e][k] = v
    if any(len(v) != want for v in out.values()) or len(rec) != want:
        raise Refuse(f"pas redraw: want {want} runs at each eval seed and in runs.csv, got {[len(v) for v in out.values()]} "
                     f"and {len(rec)}")
    return out


def redrawn_cells(C, e1, data=None, manifest=None, pas=None):
    """{redraw seed: a copy of C whose final per-seed headlines are the E1 redraw values} (e1_analyze.substitute over the
    redraw payloads in analysis/inputs/e1/data, the selection e1_analyze.report used: gate passed or provenance-only, and every
    IsaacLab row). Refuses unless the copy reproduces the report's own order changes, so it is the redraw the report scored.
    pas: pas_redraw_values; its seed-901 / 902 headlines are then substituted the same way (all 80, else it refuses), as
    e1_pas/cross_stack.py does. Without it pas keeps its single draw (the four-stack redraw of the E1 report)."""
    if E1_DIR not in sys.path:
        sys.path.insert(0, E1_DIR)
    import e1_analyze as A  # noqa: E402  (imports this module: kept out of the module top)
    import e1_run as R  # noqa: E402
    data = data or os.path.join(E1_DIR, "data")
    rows = R.load_manifest(manifest or os.path.join(E1_DIR, "e1_final_manifest.csv"))
    vp = {d["run"]: d["ok"] or bool(d.get("provenance_only"))
          for d in map(json.loads, open(os.path.join(data, "gate900", "verdicts.jsonl"), encoding="utf-8"))}
    # r73g: in task mode the E1 redraw holds the earlier-reward S5/S7/S8 finals, which are no longer the matrix's runs, so only the
    # other scenarios are substituted and compared with the report (the task finals are redrawn by the H3 bundle).
    task = E._task_mode(C)
    keep = (lambda sc: sc not in E.TASK_SC) if task else (lambda sc: True)
    out = {}
    for sd in e1["seeds"]:
        vals = {k: v for k, v in A.redraw_values(rows, data, sd, vp).items() if keep(k[1])}
        new, _ = A.substitute(C, vals)
        got = [[list(k), a, b] for k, a, b in A.ordering_changes(C, new)]
        want = [x for x in e1["redraws"][str(sd)]["ordering_changes"] if keep(x[0][1])]
        if got != want:
            raise Refuse(f"redraw {sd}: the substituted cells give order changes {got}, the E1 report {want}")
        if pas is not None:
            pv = {k: v for k, v in pas[int(sd)].items() if keep(k[1])}
            new, n = A.substitute(new, pv)
            want_n = PAS_REDRAW_ROWS - (len(E.TASK_SC) * len(E.ALGOS) * len(E.SEEDS) if task else 0)
            if n != want_n:
                raise Refuse(f"redraw {sd}: {n} pas values substituted, want {want_n}")
        out[int(sd)] = new
    return out


def pair_change_detail(C, redrawn, stacks=None):
    """{redraw seed: {(algorithm, scenario): (pairs at the reported draw, pairs at the redraw)}} for the rows of Table 5a
    whose SET of detected pairs differs at that redraw (a reordering of means that leaves the pairs alone is no change).
    stacks: the REDRAWN stacks the rows range over, default the four (E.SIMS). Pass E.SIMS_ALL only with cells that hold pas's
    redraw too (redrawn_cells(..., pas=...)): a pair of a redrawn cell with a single-draw one would show an artifact of mixing
    the draws, not of the redraw (2026-10-17: CrazyFlow S6 PPO at seed 902 would have shown a spurious CF>PA). Scenario order,
    then algorithm."""
    stacks = stacks or E.SIMS
    out = {}
    only = lambda C_, sc, al: {s: v for s, v in row_seeds(C_, sc, al).items() if s in stacks}  # noqa: E731
    for sd, new in sorted(redrawn.items()):
        out[sd] = {}
        for sc in E.SCEN:
            for al in E.ALGOS:
                a, b = detected_pairs(only(C, sc, al)), detected_pairs(only(new, sc, al))
                if set(a) != set(b):
                    out[sd][(al, sc)] = (a, b)
    return out


def pair_set_changes(C, redrawn, stacks=None):
    """{redraw seed: [(algorithm, scenario)]}: the rows of pair_change_detail."""
    return {sd: list(d) for sd, d in pair_change_detail(C, redrawn, stacks).items()}


def redraw_five(C, e1, redrawn, pas):
    """{redraw seed: one row of Table S-redraw over the five stacks} (the PI 2026-10-22). redrawn: redrawn_cells(C, e1, pas=pas);
    pas: pas_redraw_values(). Per seed: the headline changes of the 400 final checkpoints (the four stacks' 320 from E1, by
    cross_stack.four_stack_deltas, which refuses unless they equal the E1 report's delta_per_seed; pas's 80 against its own
    seed-900 re-evaluation), their median, 90th percentile (linear interpolation, e1_analyze.p90), largest and count above 10;
    the invariant relations of the 20 (algorithm, pair) rows of five stacks lost and gained; the five-stack aggregation rules
    whose leader changed; and the rows of Table orderings whose detected pairs over the five stacks changed. The same
    computation as e1_pas/cross_stack.py's redraw_table_five."""
    X = _cross_stack()
    if E1_DIR not in sys.path:
        sys.path.insert(0, E1_DIR)
    import e1_analyze as A  # noqa: E402
    five = list(E.SIMS_ALL)
    d4 = X.four_stack_deltas(C, e1)
    pairs5 = X.pairs_of_five()
    inv0 = X.invariant_over(C, pairs5)
    lead0 = {r: X.leader_over(v, five) for r, v in X.aggregators_over(C, five, "final").items()}
    changes = pair_change_detail(C, redrawn, five)
    out = {}
    for sd in sorted(redrawn):
        dx = d4[sd] + [abs(pas[sd][k] - pas[900][k]) for k in pas[900]]
        inv = X.invariant_over(redrawn[sd], pairs5)
        lead = {r: X.leader_over(v, five) for r, v in X.aggregators_over(redrawn[sd], five, "final").items()}
        out[sd] = {"rows": len(dx), "median": statistics.median(dx), "p90": round(A.p90(dx), 4), "max": max(dx),
                   "n_over_10": sum(x > 10 for x in dx),
                   "lost": sorted(k for k in inv0 if inv.get(k) != inv0[k]),
                   "gained": sorted(k for k in inv if inv0.get(k) != inv[k]),
                   "leaders_changed": sorted(r for r in RULE_NAMES if lead[r] != lead0[r]),
                   "pair_changes": list(changes[sd])}
    return out


def pair_boundary(changes):
    """{(algorithm, scenario)} whose detected pairs differ under any redraw: the double-dagger cells."""
    return {k for ch in changes.values() for k in ch}


def emit_orderings(C, boundary=frozenset()):
    """Both columns: pas joins on every scenario where its cell is filled (PPO and TD3, all eight).
    Each cell lists the detected pairs (row_text). boundary: pair_boundary(pair_set_changes(...))."""
    rows = []
    for sc in E.SCEN:
        cells = []
        for al in E.ALGOS:
            t = row_text(row_seeds(C, sc, al))
            t += BOUNDARY_MARK if (al, sc) in boundary else ""
            cells.append(t)
        rows.append(f"{sc} & {STRESSOR[sc]} & {cells[0]} & {cells[1]} \\\\")
    note = pending_note(C)
    if note:                                 # ROTOR (item 4): the TD3 rows leave the pending cells out; say so in the table
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{note}}} \\\\")
    return "\n".join(rows) + "\n"


def e2_with_pas(e2, path=E3_PAS_REPORT):
    """A copy of the E2 report with ProjectAirSim's cells, matrix headlines and re-scored headlines (e3_pas_report.json) added
    beside the four stacks'; the four are left as they are. Missing file or path None: the report unchanged."""
    if not path or not os.path.exists(path):
        return e2
    P = json.load(open(path, encoding="utf-8"))
    return dict(e2, cells={**e2["cells"], **P["e2_cells"]}, headline={**e2["headline"], **P["e2_headline"]},
                native={**e2["native"], **P["e2_native"]}, headline_rescored={**P["headline_new"]})


def contact_pairs(e2, g, tau=CONTACT_TAU):
    """The detected pairs of one contact group (e.g. 'S5_ppo') at one threshold, fewer contacts ahead, over every stack the report
    holds a cell for (the four, and ProjectAirSim once e2_with_pas has added it)."""
    return detected_pairs({s: e2["cells"][f"{s}_{g}"][tau]["seeds"] for s in E.SIMS_ALL if f"{s}_{g}" in e2["cells"]},
                          lower_ahead=True)


def contact_changed(e2):
    """{group: True when its set of detected pairs at 0 or 0.22 m differs from that at 0.15 m}."""
    return {g: any(set(contact_pairs(e2, g, t)) != set(contact_pairs(e2, g)) for t in CONTACT_TAUS) for g in CONTACT_ORDER}


def emit_contact(e2, with_pas=False):
    """Supplement table: contact share at 0.15 m, mean +- sample SD (n-1) over five seeds, with the cell's final-checkpoint headline in
    brackets, and the detected pairs (fewer contacts ahead), starred when they differ at another threshold."""
    changed = contact_changed(e2)
    rows = []
    for g in CONTACT_ORDER:
        sc, al = g.split("_")
        cells, note = [], ""
        for s in E.SIMS:
            c = e2["cells"][f"{s}_{g}"]["0.15"]
            sd = E.sd(c["seeds"])                       # sample SD from the seeds; the e2 record's own "std" is the population SD
            cells.append(rf"\makecell{{{c['mean']:.1f} $\pm$ {sd:.1f}\\({e2['headline'][f'{s}_{g}']:.1f})}}")
        if with_pas:
            c = e2["cells"].get(f"pas_{g}", {}).get("0.15")
            if c is None:
                cells.append("--")                                # pas: no clearance re-score in the report
            else:
                h, h2 = e2["headline"][f"pas_{g}"], e2.get("headline_rescored", {}).get(f"pas_{g}")
                if h2 is not None and abs(h2 - h) > 1e-9:       # provenance as a source comment, not a mark (external audit, 2026-11-03)
                    note = f"% ProjectAirSim {sc} {ALGO[al]}: headline {h2:.1f} on the re-scored episodes, {h:.1f} in the matrix\n"
                cells.append(rf"\makecell{{{c['mean']:.1f} $\pm$ {E.sd(c['seeds']):.1f}\\({h:.1f})}}")
        star = "$^{a}$" if changed[g] else ""                          # the pairs change with the threshold (0, 0.15 or 0.22 m)
        rows.append(note + f"{sc} & {ALGO[al]} & " + " & ".join(cells) + f" & {pairs_text(contact_pairs(e2, g))}{star} \\\\")
    return "\n".join(rows) + "\n"


def emit_redraw(e1, changes, five=None):
    """Supplement table: per evaluation-seed redraw, the change of the run headlines and what changed in the scoring. changes:
    pair_set_changes(), the rows of Table 5a whose set of detected pairs differs (counted, then named). five: redraw_five(),
    the rows over the five stacks (the paper's table since 2026-10-22); without it, the four-stack rows of the E1 report."""
    if five is not None:
        rows = []
        for sd in e1["seeds"]:
            f = five[int(sd)]
            ch = f["pair_changes"]
            named = f" ({', '.join(f'{sc} {ALGO[al]}' for al, sc in ch)})" if ch else ""
            rows.append(f"{sd} & {f['median']:g} & {f['p90']:.1f} & {f['max']:g} & {f['n_over_10']} & "
                        f"{len(f['lost'])} / {len(f['gained'])} & {', '.join(f['leaders_changed']) or 'none'} & "
                        f"{len(ch)}{named} \\\\")
        return "\n".join(rows) + "\n"
    rows = []
    for sd in e1["seeds"]:
        b = e1["redraws"][str(sd)]
        d = b["delta_per_seed"]
        lead = sorted(k for k in b["leaders"] if b["leaders"][k] != e1["leaders_900"][k])
        ch = changes[int(sd)]
        named = f" ({', '.join(f'{sc} {ALGO[al]}' for al, sc in ch)})" if ch else ""
        rows.append(f"{sd} & {d['median']:g} & {d['p90']:.1f} & {d['max']:g} & {d['n_over_10']} & "
                    f"{len(b['invariants_lost'])} / {len(b['invariants_gained'])} & {', '.join(lead) or 'none'} & "
                    f"{len(ch)}{named} \\\\")
    return "\n".join(rows) + "\n"


def emit_profile(C, wall):
    P = profile(C, wall)
    rows = []
    for s in E.SIMS:
        p, t = P[(s, "ppo")], P[(s, "td3")]
        if p is None or t is None:          # ROTOR: a half with a pending cell prints the marker in each column
            f = lambda x, i, d=False: E.PENDING_TEXT if x is None else (f"{x[i]:.1f}" if d else f"{x[i]}")  # noqa: E731
            rows.append(f"{NAME[s]} & {f(p, 0)} / {f(t, 0)} & {f(p, 1)} / {f(t, 1)} & {f(p, 2)} / {f(t, 2)} & "
                        f"{f(p, 3, True)} / {f(t, 3, True)} \\\\")
            continue
        rows.append(f"{NAME[s]} & {p[0]} / {t[0]} & {p[1]} / {t[1]} & {p[2]} / {t[2]} & {p[3]:.1f} / {t[3]:.1f} \\\\")
    if has_pas(C) and "pas_ppo" in wall:
        p = profile_pas(C, wall)                   # over the scenarios pas has, per algorithm; "--" for an algorithm it lacks
        t = profile_pas(C, wall, "td3") if ("td3" in pas_algos(C) and "pas_td3" in wall) else None
        q = lambda i, d=None: "--" if t is None else (f"{t[i]:.1f}" if d else f"{t[i]}")  # noqa: E731
        rows.append(f"{NAME[E.PAS]} & {p[0]} / {q(0)} & {p[1]} / {q(1)} & {p[2]} / {q(2)} & {p[3]:.1f} / {q(3, 1)} \\\\")
    return "\n".join(rows) + "\n"


def aggregators_five(C, rule="final"):
    """The five aggregation rules over the five stacks (e1_pas/cross_stack.aggregators_over; the PI 2026-10-22). ROTOR: refused while a
    cell is pending."""
    if any(c.get("rotor_pending") for c in C.values()):      # 2026-11-30: no cell is pending since the fold-td3 arms; the guard fires only if one is
        raise Refuse("aggregation rules withheld: they span all 16 cells of a stack and a rotor cell is pending")
    return _cross_stack().aggregators_over(C, list(E.SIMS_ALL), rule)


def tau_text(x):
    """Kendall tau-b with two decimals; a negative value in math mode, so its sign prints as a minus, not a hyphen."""
    s = f"{x:.2f}"
    return f"${s}$" if s.startswith("-") else s


def emit_aggregators(C, stacks=None):
    """The five rules, final and best checkpoint, Kendall tau-b of each rule's final order against the mean rule's. stacks: the
    stacks ranked, default the five when pas is filled (the PI 2026-10-22: pas is ranked) and the four otherwise. The rules and
    tau are e1_pas/cross_stack.py's, which equal aggregators() / kendall() at the four stacks. A stack's code and score are joined
    by a non-breaking space (~), so a wrapped order never splits a pair."""
    X = _cross_stack()
    stacks = list(stacks or (E.SIMS_ALL if has_pas(C) else E.SIMS))
    fin, best = X.aggregators_over(C, stacks, "final"), X.aggregators_over(C, stacks, "best")
    dec = lambda k: 0 if k == "reliable" else 1  # noqa: E731  (the reliable-cell rule is a count)
    rows = [f"{RULE_NAMES[k]} & {order_text(fin[k], dec(k), stacks, '~')} & {order_text(best[k], dec(k), stacks, '~')} "
            f"& {tau_text(X.kendall_over(fin[k], fin['mean'], stacks))} \\\\" for k in RULE_NAMES]
    return "\n".join(rows) + "\n"


def emit_tiegrid(C):
    """The four-stack pairs over the eight scenarios; with a filled pas, each algorithm pas has adds the four PA pairs over the
    eight scenarios."""
    T = [tally(C, "final", alpha, margin) for _, alpha, margin in GRID]
    inv = invariant(C)
    if has_pas(C):
        TP = [tally_pas(C, "final", alpha, margin) for _, alpha, margin in GRID]
        inv = {**inv, **invariant_pas(C)}
    rows = []
    for i, al in enumerate(E.ALGOS):
        if i:
            rows.append(r"\midrule")
        pairs = PAIRS + (PAS_PAIRS if (has_pas(C) and al in pas_algos(C)) else [])
        for a, b in pairs:
            tt = TP if b == E.PAS else T
            if (al, a, b) not in tt[0]:      # ROTOR: the pair touches a pending cell
                rows.append(f"{ALGO[al]} & {ABBR[a]}--{ABBR[b]} & " + " & ".join(E.PENDING_TEXT for _ in tt) + " & -- \\\\")
                continue
            cells = " & ".join("{}/{}/{}".format(*t[(al, a, b)]) for t in tt)
            sign = inv.get((al, a, b))
            note = "--" if sign is None else (f"{ABBR[a]} $>$ {ABBR[b]}" if sign > 0 else f"{ABBR[b]} $>$ {ABBR[a]}")
            lab = f"{ABBR[a]}--{ABBR[b]}"
            rows.append(f"{ALGO[al]} & {lab} & {cells} & {note} \\\\")
    return "\n".join(rows) + "\n"


BH_Q = 0.05                          # false discovery rate of the Benjamini-Hochberg sensitivity check (red review R1, 2026-11-12)
MIN_P = 2 / 252                      # smallest attainable two-sided p with five seeds per side: complete separation


def bh_threshold(ps, q=BH_Q):
    """Benjamini-Hochberg step-up: the largest p_(k) with p_(k) <= q k / m, or None when no p passes."""
    srt, m = sorted(ps), len(ps)
    k = max([i for i, p in enumerate(srt, 1) if p <= q * i / m + EPS], default=0)
    return srt[k - 1] if k else None


def bh_screen(C, rule, q=BH_Q):
    """Every cross-stack pair of every row (scenario x algorithm) at one checkpoint rule -> (m, threshold, kept, dropped).
    kept / dropped: the pairs the primary rule detects, split by whether their exact p passes the BH threshold over all m pairs
    (detected or not). Pairs as (scenario, algorithm, A, B, p), A the higher mean."""
    allp, det = [], []
    for sc in E.SCEN:
        for al in E.ALGOS:
            seeds = row_seeds(C, sc, al, rule)
            allp += [perm_p(seeds[a], seeds[b]) for a, b in itertools.combinations(list(seeds), 2)]
            det += [(sc, al, a, b, perm_p(seeds[a], seeds[b])) for a, b in detected_pairs(seeds)]
    thr = bh_threshold(allp, q)
    kept = [d for d in det if thr is not None and d[4] <= thr + EPS]
    dropped = [d for d in det if not (thr is not None and d[4] <= thr + EPS)]
    return len(allp), thr, kept, dropped


def emit_bh(C):
    """One paragraph of the supplement: how many detected pairs survive a BH correction over all pairs of each rule."""
    res = {rule: bh_screen(C, rule) for rule in ("final", "best")}
    m = {r[0] for r in res.values()}
    if len(m) != 1:
        raise Refuse(f"BH: the two rules screen different pair counts {sorted(m)}")
    m = m.pop()
    thr = {rule: r[1] for rule, r in res.items()}
    (_, _, kf, df), (_, _, kb, db) = res["final"], res["best"]
    if all(t is not None and abs(t - MIN_P) < EPS for t in thr.values()):
        why = (r"a pair remains exactly when every seed of one stack scores above every seed of the other, the smallest attainable "
               r"$p$ of 0.008")
    else:
        why = "the threshold $p$ is " + " and ".join(f"{thr[r]:.3f} ({r})" for r in ("final", "best"))
    by = {}
    for sc, al, a, b, p in df:
        by.setdefault((sc, al), []).append(f"{ABBR[a]}$>${ABBR[b]}")
    lst = "; ".join(f"{sc} {ALGO[al]} " + ", ".join(v) for (sc, al), v in by.items())
    return (f"With a Benjamini--Hochberg correction at a false discovery rate of {BH_Q:g} over the {m} pairs of each checkpoint "
            f"rule, {len(kf)} of the {len(kf) + len(df)} pairs detected at the final checkpoint remain, and {len(kb)} of the "
            f"{len(kb) + len(db)} at the best checkpoint; {why}. The pairs detected at the final checkpoint that do not remain "
            f"are {lst}." + (f" {pending_note(C)}" if pending_note(C) else "") + "\n")


def load_h3(d=H3_DIR):
    """{"e1", "contact"}: the H3 analyzer's E1 and contact output, or None when the folder is absent."""
    if not d or not os.path.isdir(d):
        return None
    return {n: json.load(open(os.path.join(d, f"{n}.json"), encoding="utf-8")) for n in ("e1", "contact")}


def _code_pair(s):
    """'GP>CF' -> ('gpb', 'cf')."""
    inv = {v: k for k, v in ABBR.items()}
    a, b = s.split(">")
    return inv[a], inv[b]


def h3_pair_changes(e1):
    """{seed: [(algorithm, scenario)]}: the rows of Table 5a whose detected pairs at that redraw differ from the reported draw's, in
    scenario then algorithm order (H3 E1 pair_changes)."""
    out = {}
    for sd in e1["seeds"] if "seeds" in e1 else ("901", "902"):
        out[int(sd)] = [(al, sc) for sc in E.SCEN for al in E.ALGOS
                        if not e1["pair_changes"][f"{sc}_{al}"][str(sd)]["same"]]
    return out


def h3_redraw_five(e1):
    """The REDRAW rows per redraw seed from H3 E1: the 400 runs' |headline change| (median, 90th percentile, largest, count above
    10), the Table S19 relations lost / gained under both checkpoint rules, the aggregation leaders that change, and the rows whose
    detected pairs change. Same keys as redraw_five()."""
    ch = h3_pair_changes(e1)
    out = {}
    for sd in sorted(ch):
        st = e1["stats"]["all"][str(sd)]
        rel = e1["relations"][str(sd)]
        out[sd] = {"rows": st["n"], "median": st["median"], "p90": st["p90"], "max": st["max"], "n_over_10": st["n_over_10"],
                   "lost": list(rel["lost"]), "gained": list(rel["gained"]),
                   "leaders_changed": sorted(r for r in RULE_NAMES
                                             if e1["leaders"][str(sd)][r] != e1["leaders"]["900"][r]),
                   "pair_changes": ch[sd]}
    return out


def emit_redraw_h3(five):
    """REDRAW rows from h3_redraw_five(): a changed leader is named by its rule and the move ('best algorithm, FM to CF')."""
    rows = []
    for sd in sorted(five):
        f = five[sd]
        ch = f["pair_changes"]
        named = f" ({', '.join(f'{sc} {ALGO[al]}' for al, sc in ch)})" if ch else ""
        rows.append(f"{sd} & {f['median']:g} & {f['p90']:.1f} & {f['max']:g} & {f['n_over_10']} & "
                    f"{len(f['lost'])} / {len(f['gained'])} & {', '.join(LEADER_LABEL[r] for r in f['leaders_changed']) or 'none'} & "
                    f"{len(ch)}{named} \\\\")
    return "\n".join(rows) + "\n"


def emit_contact_h3(C, e2, h3, with_pas=True):
    """Supplement contact table in task mode: S5 and S7 from H3 (four stacks, IsaacLab '--'), one row at 0.15 m and one at 0.25 m,
    each cell the contact share mean +- sample SD, the 0.15 m row with the matrix headline in brackets; the detected pairs are H3's
    counted pairs (a pair with gym-pybullet counts at 0.15 m only if it also holds at 0.25 m, gates.md section 10). S6 from the E2
    report as before, at 0.15 m only. $^{a}$: the pairs of the row differ at another threshold (H3 keep: 0, 0.15, 0.22, 0.25 m on S5
    and S7; 0, 0.15, 0.22 m on S6)."""
    ct = h3["contact"]
    changed = contact_changed(e2)
    rows = []
    for g in CONTACT_ORDER:
        sc, al = g.split("_")
        if sc == "S6":
            # M1 (the PI 2026-11-14): when H3 read IsaacLab's S6 row itself (il_measured_taus: the shared-recipe control, PREREG_E3 section 6,
            # its stored contact rate at its own 0.15 m rule), the IsaacLab cell is the matrix cell's contact share and headline, the
            # detected pairs and the mark are H3's (pairs without IsaacLab at 0 and 0.22 m); E2 holds the script-recipe runs there
            hk = ct["keep"].get(g, {}).get("contact", {})
            il_h3 = "0.15" in (hk.get("il_measured_taus") or [])
            cells = []
            for s in E.SIMS_ALL:
                if s == "il" and il_h3:
                    x = C[("il", sc, al)]["final"]
                    if x.get("contact") is None:
                        raise Refuse(f"il {g}: the matrix cell has no contact share for the S6 contact table")
                    cells.append(rf"\makecell{{{x['contact'][0]:.1f} $\pm$ {x['contact'][1]:.1f}\\({x['head'][0]:.1f})}}")
                    continue
                c = e2["cells"][f"{s}_{g}"]["0.15"]
                cells.append(rf"\makecell{{{c['mean']:.1f} $\pm$ {E.sd(c['seeds']):.1f}\\({e2['headline'][f'{s}_{g}']:.1f})}}")
            if il_h3:
                star = "" if hk["keeps"] else "$^{a}$"
                pairs = pairs_text([_code_pair(p) for p in hk["pairs_by_tau"]["0.15"]])
            else:
                star = "$^{a}$" if changed[g] else ""
                pairs = pairs_text(contact_pairs(e2, g))
            rows.append(f"{sc} & {ALGO[al]} & 0.15 & " + " & ".join(cells) + f" & {pairs}{star} \\\\")
            continue
        keeps = ct["keep"][g]["contact"]["keeps"]
        for i, tau in enumerate(H3_TAUS):
            cells = []
            for s in E.SIMS_ALL:
                x = ct["cells"].get(f"{s}_{g}")
                if x is None:
                    cells.append("--")
                    continue
                c = x[tau]["contact"]
                v = rf"{c['mean']:.1f} $\pm$ {E.sd(c['seeds']):.1f}"
                if i == 0:
                    h = statistics.mean(seeds_of(C, s, sc, al, "final"))
                    v = rf"\makecell{{{v}\\({h:.1f})}}"
                cells.append(v)
            pairs = pairs_text([_code_pair(p) for p in ct["pairs"][g]["counted"][f"contact@{tau}"]])
            star = "$^{a}$" if (i == 0 and not keeps) else ""
            lead = f"{sc} & {ALGO[al]}" if i == 0 else " & "
            rows.append(f"{lead} & {float(tau):g} & " + " & ".join(cells) + f" & {pairs}{star} \\\\")
    return "\n".join(rows) + "\n"


def load_rotor_contact(path=ROTOR_CONTACT):
    """The H3 contact analysis on the rotor rows (rotor_contact/build_rotor_contact.py), or None while it does not exist."""
    return json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else None


def emit_contact_rotor(C, ct):
    """The CONTACT table on the rotor rows (maintainer 2026-11-28, item 2): the layout of emit_contact_h3, every cell from the rotor contact
    analysis. S5 and S7 at 0.15 and 0.25 m, S6 at 0.15 m (cells_s6: the S6 E3 of the rotor rows, the existing reports for the other
    stacks); the 0.15 m cell carries the matrix headline in brackets; the detected pairs are the analyzer's counted pairs (S5, S7) and its
    S6 pairs at 0.15 m (fewer contacts ahead); $^{a}$: the pairs of the row differ at another threshold. A pending cell prints pending; a
    cell the analysis lacks prints --. The pending marker of the block closes it."""
    rows = []
    for g in CONTACT_ORDER:
        sc, al = g.split("_")
        keep = ct["keep"][g]["contact"]
        taus = ("0.15",) if sc == "S6" else H3_TAUS
        for i, tau in enumerate(taus):
            cells = []
            for s in E.SIMS_ALL:
                if E.is_pending(C, s, sc, al):
                    cells.append(E.PENDING_TEXT)
                    continue
                x = (ct["cells_s6"] if sc == "S6" else ct["cells"]).get(f"{s}_{g}")
                if x is None or tau not in x:
                    cells.append("--")
                    continue
                c = x[tau]["contact"]
                v = rf"{c['mean']:.1f} $\pm$ {E.sd(c['seeds']):.1f}"
                if i == 0:
                    v = rf"\makecell{{{v}\\({statistics.mean(seeds_of(C, s, sc, al, 'final')):.1f})}}"
                cells.append(v)
            if sc == "S6":
                pairs = pairs_text([_code_pair(p) for p in keep["pairs_by_tau"]["0.15"]])
            else:
                pairs = pairs_text([_code_pair(p) for p in ct["pairs"][g]["counted"][f"contact@{tau}"]])
            star = "$^{a}$" if (i == 0 and not keep["keeps"]) else ""
            lead = f"{sc} & {ALGO[al]}" if i == 0 else " & "
            rows.append(f"{lead} & {float(tau):g} & " + " & ".join(cells) + f" & {pairs}{star} \\\\")
    note = pending_note(C)
    if note:
        rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{{note}}} \\\\")
    return "\n".join(rows) + "\n"


def blocks(C, wall, e1=None, e2=None, pas=None, h3=None):
    """pas: pas_redraw_values(); with it (the paper since 2026-10-22) the redraw and its double dagger cover the five stacks.
    r73g task mode: the double dagger is computed for the non-task rows only, and REDRAW / CONTACT are not emitted (H3 bundle)."""
    changes, five = {}, None
    task = E._task_mode(C)
    if rotor_mode(C):
        # ROTOR: the aggregation rules are withheld (WITHHELD_ROTOR): None = not emitted; CONTACT and REDRAW come from the rotor analyses
        rb = rotor_redraw_boundary()
        out = {"ORDERINGS": (E.SUPP, lambda: emit_orderings(C, rb or frozenset())), "PROFILE": (E.SUPP, lambda: emit_profile(C, wall)),
               "BH": (E.SUPP, lambda: emit_bh(C))}
        # r14 (the PI 2026-11-30): TIEGRID and AGGREGATORS left Online Resource 1 (analysis/inputs/supp_moved_r14.tex); emit_tiegrid and
        # emit_aggregators stay for their tests and for the redraw table's relation and leader columns
        out.update({k: (E.SUPP, lambda: None) for k in WITHHELD_ROTOR})
        rc = load_rotor_contact()
        if rc is not None:                   # maintainer item 2: CONTACT from the rotor rows' own E2/E3 re-scores
            out["CONTACT"] = (E.SUPP, lambda: emit_contact_rotor(C, rc))
        if rb is not None:                   # REDRAW from the rotor redraw analysis (h3_analyze.e1 on the rotor rows, PPO and TD3, 400 runs)
            out["REDRAW"] = (E.SUPP, lambda: emit_redraw_h3(h3_redraw_five(json.load(open(ROTOR_REDRAW, encoding="utf-8")))))
        return out
    if task and h3:
        changes = h3_pair_changes(h3["e1"])
    elif e1:
        redrawn = redrawn_cells(C, e1, pas=pas)
        changes = pair_set_changes(C, redrawn, E.SIMS_ALL if pas is not None else None)
        if task:
            changes = {sd: [k for k in v if k[1] not in E.TASK_SC] for sd, v in changes.items()}
        five = redraw_five(C, e1, redrawn, pas) if (pas is not None and not task) else None
    # ORDERINGS and PROFILE moved to supplement S15 by the 2026-10-16 restructure (main shows the heat map)
    out = {"ORDERINGS": (E.SUPP, lambda: emit_orderings(C, pair_boundary(changes))),
           "PROFILE": (E.SUPP, lambda: emit_profile(C, wall)),
           "AGGREGATORS": (E.SUPP, lambda: emit_aggregators(C)), "TIEGRID": (E.SUPP, lambda: emit_tiegrid(C)),
           "BH": (E.SUPP, lambda: emit_bh(C))}
    if e2 and not task:
        out["CONTACT"] = (E.SUPP, lambda: emit_contact(e2, with_pas=has_pas(C)))
    if e1 and not task:
        out["REDRAW"] = (E.SUPP, lambda: emit_redraw(e1, changes, five))
    if task and h3:
        out["CONTACT"] = (E.SUPP, lambda: emit_contact_h3(C, e2, h3))
        out["REDRAW"] = (E.SUPP, lambda: emit_redraw_h3(h3_redraw_five(h3["e1"])))
    return out


def summary(C, wall):
    inv = invariant(C)
    rot = rotor_mode(C)
    pend = any(c.get("rotor_pending") for c in C.values())
    four_ok = lambda al, sc: not any(E.is_pending(C, s, sc, al) for s in E.SIMS)  # noqa: E731  (ROTOR: a four-stack row with a pending cell)
    # "orderings" is the legacy layered text (kept: the pre-pas baseline compares it); "pairs" is what the paper prints
    out = {"orderings": {f"{al}_{sc}": (render({s: seeds_of(C, s, sc, al, 'final') for s in E.SIMS})[0] if four_ok(al, sc) else None)
                         for al in E.ALGOS for sc in E.SCEN},
           "pairs": {f"{al}_{sc}": (pairs_text(detected_pairs({s: seeds_of(C, s, sc, al, 'final') for s in E.SIMS}), tex=False)
                                    if four_ok(al, sc) else None)
                     for al in E.ALGOS for sc in E.SCEN},
           "profile": {f"{s}_{al}": v for (s, al), v in profile(C, wall).items()},
           "leaders": (None if pend else {k: leader(v) for k, v in aggregators(C, "final").items()}),   # ROTOR: withheld only while a cell is pending
           "invariant": {f"{al}_{a}_{b}": sign for (al, a, b), sign in inv.items()}}
    if rot:
        out["rotor"] = {"withheld": list(WITHHELD_ROTOR),
                        "pending": [f"{s}_{sc}_{al}" for s, sc, al in E.ROTOR_TD3_PENDING],
                        "redraw_incomplete": [f"{s}_{sc}_{al}" for s, sc, al in REDRAW_INCOMPLETE]}
    # everything above is the four-stack scoring, unchanged; the fifth stack is added beside it, never into it
    if has_pas(C):
        algs = pas_algos(C)
        out["pas"] = {"orderings_with_pas": {f"{al}_{sc}": render({s: seeds_of(C, s, sc, al, 'final')
                                                                   for s in scored_sims(C, sc, al)})[0]
                                             for al in algs for sc in E.SCEN if E.is_filled(C, E.PAS, sc, al)},
                      "pairs_with_pas": {f"{al}_{sc}": pairs_text(detected_pairs(row_seeds(C, sc, al)), tex=False)
                                         for al in algs for sc in E.SCEN if E.is_filled(C, E.PAS, sc, al)},
                      "orderings_excluded": sorted(f"{al}_{sc}" for al in E.ALGOS for sc in E.SCEN
                                                   if not E.is_filled(C, E.PAS, sc, al)),
                      "profile_ppo": list(profile_pas(C, wall)) if "pas_ppo" in wall else None,
                      "profile_td3": list(profile_pas(C, wall, "td3")) if ("td3" in algs and "pas_td3" in wall) else None,
                      "invariant": {f"{al}_{a}_{b}": sign for (al, a, b), sign in invariant_pas(C).items()},
                      "aggregators": "ranked since 2026-10-22: the rules over five stacks are leaders_five; the four-stack rules above "
                                     "are kept",
                      "leaders_five": (None if pend else {k: _cross_stack().leader_over(v, list(E.SIMS_ALL))
                                                         for k, v in aggregators_five(C, "final").items()}),
                      "best_rule_changes_with_pas_rows": best_rule_changes(C, with_pas=True),
                      "n_rows_with_pas": len(PAIRS) * len(E.ALGOS) + len(PAS_PAIRS) * len(algs)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="diff the marked blocks in main.tex/supp; exit 1 on drift")
    g.add_argument("--paste", action="store_true", help="rewrite the marked blocks from the current emit")
    a = ap.parse_args(argv)
    try:
        C = E.cells(E.load())
        check_complete(C)
    except (E.Refuse, Refuse) as e:
        print(f"REFUSE  {e}")
        return 1
    wall = json.load(open(WALL))
    if "rotor" in E.default_sources():       # fold-td3 (2026-11-29): the rotor rows' own hours, as the rubric prints them (PPO and TD3 of every stack)
        wall.update({k: v for k, v in json.load(open(os.path.join(E.OUT, "walltime_rotor.json"))).items() if isinstance(v, dict) and k in wall})
    try:
        e1, e2 = json.load(open(E1_REPORT, encoding="utf-8")), e2_with_pas(json.load(open(E2_REPORT, encoding="utf-8")))
    except OSError as e:
        print(f"REFUSE  {e}")
        return 1
    h3 = load_h3() if E._task_mode(C) else None
    if E._task_mode(C) and h3 is None:
        # r73g: without the evaluation-only bundle (H3), REDRAW and CONTACT are not emitted in task mode and the ORDERINGS double
        # dagger covers the non-task rows only
        print("-- task mode: REDRAW and CONTACT wait for the H3 bundle; the redraw mark covers S1-S4 and S6 only")
    try:
        B = blocks(C, wall, e1, e2, pas_redraw_values(), h3=h3)
    except Refuse as e:
        print(f"REFUSE  {e}")
        return 1
    if a.check or a.paste:
        bad = 0
        texts = {p: open(p, encoding="utf-8").read() for p in (E.MAIN, E.SUPP)}
        for name, (path, fn) in B.items():
            want = fn()
            if want is None:
                print(f"-- V6_{name}: withheld (rotor mode: pending TD3 cells or the rotor redraw), not emitted")
                continue
            m = E._block_re(name).search(texts[path])
            if m is None:
                print(f"?? V6_{name} markers not found in {os.path.basename(path)}")
                bad += 1
            elif a.paste:
                texts[path] = E._block_re(name).sub(lambda mm: mm.group(1) + want + mm.group(3), texts[path])
                print(f"pasted V6_{name}: {len(want.splitlines())} rows -> {os.path.basename(path)}")
            elif m.group(2) != want:
                print(f"XX V6_{name}: differs from the emit")
                bad += 1
            else:
                print(f"ok V6_{name}")
        if a.paste:
            if bad:
                print("nothing written: markers missing")
                return 1
            for p, t in texts.items():
                open(p, "w", encoding="utf-8").write(t)
            return 0
        print(f"--check: {'OK' if not bad else str(bad) + ' block(s) differ'}")
        return 1 if bad else 0
    os.makedirs(E.OUT, exist_ok=True)
    for name, (_, fn) in B.items():
        rows = fn()
        if rows is not None:
            open(os.path.join(E.OUT, f"scoring_{name.lower()}_rows.tex"), "w", encoding="utf-8").write(rows)
    json.dump(summary(C, wall), open(os.path.join(E.OUT, "scoring_summary.json"), "w"), indent=1, sort_keys=True)
    print(f"wrote {os.path.relpath(E.OUT, E.ROOT)}/scoring_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
