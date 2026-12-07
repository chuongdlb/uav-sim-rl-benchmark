"""Part B statistic (PREREG.md sections 5 and 6): the pre-registered detection rule, and nothing else.

    python3 physics_stats.py [--fold resultsV3/arms/physics_gpb_drag]

PASS RULE (PREREG.md section 5, verbatim from the plan and the spec): "exact permutation test of the five per-seed headlines,
p < 0.05 and |mean difference| >= 10 points". The test is the matrix's own (docs/specs/2026-10-09-simulator-scoring-design.md
5.2, implemented in emit_v6_scoring.perm_p): TWO-SIDED, over ALL C(10,5) = 252 splits of the ten pooled per-seed values into a
group of five and a group of five, p = (splits whose absolute mean difference is >= the observed one) / 252. The smallest attainable
p is 2 / 252 = 0.0079. WHY THIS TEST AND NOT A PAIRED ONE: PREREG section 5 fixes the two-sample test over the 252 splits. The arms do
share a seed, so initial weights and the reset / spawn-jitter seeds (seed + rank) are the same for the two runs of a pair until the
dynamics diverge; but a paired sign-flip test over five pairs has only 2^5 = 32 flips, a smallest two-sided p of 2 / 32 = 0.0625, and
could never reach 0.05. If the pairs are positively correlated, ignoring the pairing makes the two-sample test conservative (it
understates the evidence), not liberal. Per-seed differences are not a statistic here.
Direction: two-sided, a detected change up or down counts (PREREG section 1).

CHECKPOINT RULES (PREREG Amendment 1, A1.9): the FINAL model is primary, as in the matrix: the test applied to it decides the verdict of
section 6. The same test on the best model kept during training is reported beside it, labelled secondary, and never changes the
verdict (`report` / `main` print both; `decision` reads the final rule only).

NO EFFECT (PREREG section 6): "no detected difference", classified as the matrix does: both means <= 5 -> both at floor, both
means >= 90 -> both high, else undecided. It is never called "equal".

VERDICT PER VARIANT (PREREG section 6): supported if at least one of S3, S4, S8 is detected and S1 is not; not supported if none of
S3, S4, S8 is detected; mixed otherwise (S1 detected together with at least one of S3, S4, S8). The check is in that order, so S1
detected with none of S3/S4/S8 detected is "not supported" with control_detected set (the S3/S4/S8 reading then carries the PREREG
section 1 caveat).

The module reads a fold written by build_resultsv3_arm_physics_gpb.py (columns `scenario`, `physics_variant`, `seed`, `value`, `metric`,
`ckpt_rule`) and refuses anything that is not exactly the scenarios S1, S3, S4, S8 with exactly the arms base and gpb_drag, five values
each, the scenario's own headline metric, and the rule's own checkpoint kind.

B2 (PREREG Amendment 2, CrazyFlow drag off): the SAME rule, the same functions, with the variant arm `cf_drag_off` in place of
`gpb_drag` (`--variant cf_drag_off`, default fold resultsV3/arms/physics_cf_drag_off). The result keys `drag` / `mean_drag` name the
VARIANT arm whatever it is (for B2 that is the drag-OFF arm); `diff` is variant minus base. B1's defaults are unchanged.
"""
import argparse
import csv
import re
import itertools
import os
import sys

ALPHA, MARGIN = 0.05, 10.0           # PREREG section 5
FLOOR_PTS, HIGH_PTS = 5.0, 90.0      # PREREG section 6 (the matrix's own: emit_v6_scoring FLOOR / HIGH)
EPS = 1e-9                            # float slack on a tie of two sums of percentages
CONTROL = "S1"
TREATED = ("S3", "S4", "S8")
N_SEEDS = 5
SCENS = (CONTROL, *TREATED)
VARIANTS = ("base", "gpb_drag")                 # B1; B2 passes variant="cf_drag_off" (the arms are then base and cf_drag_off)
KNOWN_VARIANTS = ("gpb_drag", "cf_drag_off")
DEFAULT_FOLD = {"gpb_drag": os.path.join("resultsV3", "arms", "physics_gpb_drag"),
                "cf_drag_off": os.path.join("resultsV3", "arms", "physics_cf_drag_off")}
# restated from the builder (a test pins equality): the headline of each scenario and the checkpoint kind each rule's rows carry
HEADLINE = {"S1": "reach_success_rate", "S3": "track_success_rate_gated", "S4": "completion_rate", "S8": "catch_success_rate"}
RULE_KIND = {"final": "final_model", "v5rule": "v5rule_best_eval"}
PRIMARY, SECONDARY = "final", "v5rule"
RULE_LABEL = {PRIMARY: "primary (final model)", SECONDARY: "secondary (best model, reported, does not decide)"}


class Refuse(Exception):
    pass


def perm_p(a, b):
    """Two-sided exact permutation p of the difference in means over all splits of the pooled values."""
    a, b = tuple(float(x) for x in a), tuple(float(x) for x in b)
    if not a or not b:
        raise Refuse("empty group")
    pooled = a + b
    n, tot = len(a), sum(pooled)
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    hit = cnt = 0
    for idx in itertools.combinations(range(len(pooled)), n):
        sa = sum(pooled[i] for i in idx)
        cnt += 1
        if abs(sa / n - (tot - sa) / (len(pooled) - n)) >= obs - EPS:
            hit += 1
    return hit / cnt


def mean(x):
    return sum(x) / len(x)


def classify(base, drag):
    """'detected_up' | 'detected_down' (drag minus base) | 'both_at_floor' | 'both_high' | 'undecided'."""
    d = mean(drag) - mean(base)
    if abs(d) >= MARGIN - EPS and perm_p(base, drag) < ALPHA:
        return "detected_up" if d > 0 else "detected_down"
    if mean(base) <= FLOOR_PTS and mean(drag) <= FLOOR_PTS:
        return "both_at_floor"
    if mean(base) >= HIGH_PTS and mean(drag) >= HIGH_PTS:
        return "both_high"
    return "undecided"


def detected(label):
    return label in ("detected_up", "detected_down")


def analyze(values, variant="gpb_drag"):
    """values {scenario: {"base": [5 values], variant: [5 values]}} -> {scenario: result dict}. Refuses anything but five and five."""
    if variant not in KNOWN_VARIANTS:
        raise Refuse(f"unknown variant {variant!r}; known {KNOWN_VARIANTS}")
    out = {}
    for sc, arms in values.items():
        base, drag = arms.get("base"), arms.get(variant)
        if base is None or drag is None or len(base) != N_SEEDS or len(drag) != N_SEEDS:
            raise Refuse(f"{sc}: want {N_SEEDS} base and {N_SEEDS} {variant} values, got "
                         f"{None if base is None else len(base)} and {None if drag is None else len(drag)}")
        label = classify(base, drag)
        out[sc] = dict(base=list(base), drag=list(drag), mean_base=mean(base), mean_drag=mean(drag),
                       diff=mean(drag) - mean(base), p=perm_p(base, drag), label=label, detected=detected(label))
    return out


def verdict(res):
    """(verdict, control_detected) from an analyze() result that holds S1, S3, S4 and S8."""
    missing = [s for s in (CONTROL, *TREATED) if s not in res]
    if missing:
        raise Refuse(f"verdict needs {CONTROL} and {', '.join(TREATED)}; missing {missing}")
    control = res[CONTROL]["detected"]
    n_det = sum(res[s]["detected"] for s in TREATED)
    if n_det == 0:
        return "not supported", control
    return ("mixed" if control else "supported"), control


def load_fold(fold_dir, rule="final", variant="gpb_drag", scens=SCENS, headline=None):
    """{scenario: {"base": [...], variant: [...]}} in seed order, from per_seed.csv (final) or v5rule/per_seed.csv (best).
    Refuses a duplicate, a seed set other than 1-5, a metric that is not the scenario's headline, a checkpoint kind that is not the
    rule's, an arm other than base and the variant, a scenario other than S1, S3, S4, S8.
    r73g: `scens` / `headline` read a part of the fold under a different headline: the S1/S3/S4 rows of resultsV4/arms/physics_*
    (scens=("S1","S3","S4")) or the S8 leg of the task arms (scens=("S8",), headline={"S8": "task_completion_rate"}); the defaults are
    the whole of the old fold."""
    headline = HEADLINE if headline is None else headline
    if variant not in KNOWN_VARIANTS:
        raise Refuse(f"unknown variant {variant!r}; known {KNOWN_VARIANTS}")
    arms = ("base", variant)
    path = os.path.join(fold_dir, "per_seed.csv" if rule == "final" else os.path.join("v5rule", "per_seed.csv"))
    got = {}
    for r in csv.DictReader(open(path, newline="")):
        if "physics_variant" not in r:      # r17c: a fold_r98 arm (22 columns) names the variant by the cell's suffix, gpb_S8_ppo_<variant>
            m = re.fullmatch(r"[a-z]+_S\d_ppo_(base|%s)" % "|".join(KNOWN_VARIANTS), r["cell"])
            if m is None:
                raise Refuse(f"{path}: cell {r['cell']!r} names no variant")
            r["physics_variant"] = m.group(1)
        key = (r["scenario"], r["physics_variant"])
        if r["scenario"] not in scens:
            raise Refuse(f"{path}: scenario {r['scenario']!r} is not one of {scens}")
        if r["physics_variant"] not in arms:
            raise Refuse(f"{path}: arm {r['physics_variant']!r} is not one of {arms}")
        if r.get("metric") != headline[r["scenario"]]:
            raise Refuse(f"{path}: {key} seed {r['seed']} metric {r.get('metric')!r}, want {headline[r['scenario']]!r}")
        if r.get("ckpt_rule") != RULE_KIND[rule]:
            raise Refuse(f"{path}: {key} seed {r['seed']} ckpt_rule {r.get('ckpt_rule')!r}, the {rule} rule carries {RULE_KIND[rule]!r}")
        if r["seed"] in got.setdefault(key, {}):
            raise Refuse(f"{path}: duplicate {key} seed {r['seed']}")
        got[key][r["seed"]] = float(r["value"])
    if set(got) != {(sc, v) for sc in scens for v in arms}:
        raise Refuse(f"{path}: (scenario, arm) set is not exactly {len(scens)} x {len(arms)}: missing "
                     f"{sorted({(sc, v) for sc in scens for v in arms} - set(got))}")
    values = {}
    for (sc, var), seeds in sorted(got.items()):
        if sorted(seeds) != [str(s) for s in range(1, N_SEEDS + 1)]:
            raise Refuse(f"{path}: {sc}/{var} seeds {sorted(seeds)}")
        values.setdefault(sc, {})[var] = [seeds[str(s)] for s in range(1, N_SEEDS + 1)]
    return values


HOST_A_CELL = "gpb_{sc}_ppo_gpb_drag_host_A"      # the host_A drag arm's cell names (resultsV4/arms/physics_gpb_drag_host_A)
MATRIX_CELL = "gpb_{sc}_ppo"                # the headline matrix rows that are the arm without drag on S1, S3, S4


def _read_cells(path, cells, rule, headline):
    """{cell: {seed: value}} for the named cells of one per_seed.csv; refuses a metric that is not the scenario's headline, a
    checkpoint kind that is not the rule's and a duplicate seed."""
    got = {}
    for r in csv.DictReader(open(path, newline="")):
        if r["cell"] not in cells:
            continue
        sc = cells[r["cell"]]
        if r.get("metric") != headline[sc]:
            raise Refuse(f"{path}: {r['cell']} seed {r['seed']} metric {r.get('metric')!r}, want {headline[sc]!r}")
        if r.get("ckpt_rule") != RULE_KIND[rule]:
            raise Refuse(f"{path}: {r['cell']} seed {r['seed']} ckpt_rule {r.get('ckpt_rule')!r}, the {rule} rule carries {RULE_KIND[rule]!r}")
        if r["seed"] in got.setdefault(r["cell"], {}):
            raise Refuse(f"{path}: duplicate {r['cell']} seed {r['seed']}")
        got[r["cell"]][r["seed"]] = float(r["value"])
    return got


def load_host_A(host_A_dir, matrix_dir, rule="final", scens=("S1", "S3", "S4"), headline=None):
    """{scenario: {"base": [...], "gpb_drag": [...]}} in seed order for the host_A drag arm (2026-11-23). The arm has no base rows of its
    own: "gpb_drag" is its cells gpb_S*_ppo_gpb_drag_host_A (host_A_dir/per_seed.csv final, host_A_dir/v5rule/per_seed.csv best) and "base" the
    headline matrix rows gpb_S*_ppo of the same checkpoint rule (matrix_dir/per_seed.csv, matrix_dir/v5rule/per_seed.csv). Refuses
    what load_fold refuses (wrong metric, wrong checkpoint kind, duplicate seed, seeds other than 1-5) and a missing cell."""
    headline = HEADLINE if headline is None else headline
    rel = "per_seed.csv" if rule == "final" else os.path.join("v5rule", "per_seed.csv")
    values = {sc: {} for sc in scens}
    for var, root, tmpl in (("gpb_drag", host_A_dir, HOST_A_CELL), ("base", matrix_dir, MATRIX_CELL)):
        path = os.path.join(root, rel)
        cells = {tmpl.format(sc=sc): sc for sc in scens}
        got = _read_cells(path, cells, rule, headline)
        for cell, sc in cells.items():
            seeds = got.get(cell)
            if seeds is None:
                raise Refuse(f"{path}: cell {cell} is missing")
            if sorted(seeds) != [str(s) for s in range(1, N_SEEDS + 1)]:
                raise Refuse(f"{path}: {cell} seeds {sorted(seeds)}")
            values[sc][var] = [seeds[str(s)] for s in range(1, N_SEEDS + 1)]
    return values


def report(fold_dir, variant="gpb_drag"):
    """{rule: {"res": analyze(), "verdict": str, "control_detected": bool, "label": str}} for both rules."""
    out = {}
    for rule in (PRIMARY, SECONDARY):
        res = analyze(load_fold(fold_dir, rule, variant), variant)
        v, c = verdict(res)
        out[rule] = dict(res=res, verdict=v, control_detected=c, label=RULE_LABEL[rule])
    return out


def decision(rep):
    """The verdict of PREREG section 6: from the primary (final model) rule ONLY; the secondary rule is never read here."""
    return rep[PRIMARY]["verdict"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=KNOWN_VARIANTS, default="gpb_drag")
    ap.add_argument("--fold", default=None, help="default resultsV3/arms/physics_<variant>")
    a = ap.parse_args(argv)
    rep = report(a.fold or DEFAULT_FOLD[a.variant], a.variant)
    # column labels: B1 keeps its own (byte-identical b1_stats.txt); B2 names the arms "as shipped (drag on)" and "drag off"
    # and the difference "off - on" (audit 2026-10-22, fix 7). The numbers are the same functions' either way.
    bh, vh, dh = (("base mean", "drag mean", "diff") if a.variant == "gpb_drag"
                  else ("as shipped (drag on)", "drag off", "off - on"))
    wb, wv, wd = max(10, len(bh) + 1), max(10, len(vh) + 1), max(8, len(dh) + 1)
    for rule in (PRIMARY, SECONDARY):
        r = rep[rule]
        print(f"{r['label']}")
        print(f"  {'scen':<5}{bh:>{wb}}{vh:>{wv}}{dh:>{wd}}{'p':>8}  label")
        for sc, x in r["res"].items():
            print(f"  {sc:<5}{x['mean_base']:>{wb}.1f}{x['mean_drag']:>{wv}.1f}{x['diff']:>{wd}.1f}{x['p']:>8.4f}  {x['label']}")
        if rule == PRIMARY:
            print(f"  verdict (primary, final model): {r['verdict']}; S1 control detected: {r['control_detected']}")
        else:
            print(f"  reading under the best model (reported beside the verdict, does not decide): {r['verdict']}; "
                  f"S1 control detected: {r['control_detected']}")
    print(f"DECISION (final model): {decision(rep)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refuse as e:
        print("REFUSE", e)
        sys.exit(1)
