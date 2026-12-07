#!/usr/bin/env python3
"""The registered reading of a sim2sim stage (PREREG section 6): per scenario the five per-seed source-on-source scores (resultsV4 per_seed.csv, final checkpoint, not re-run) beside the
five per-seed source-on-target scores (the stage's payloads), the means, the class of the paper's unpaired rule, what the rule can see on that source cell, the paired per-seed differences with the
sign-flip p as description only, and the counts (seeds at or above 50) for cells whose source holds zeros.

    python3 s2s_readout.py --eval DIR --per-seed resultsV4/per_seed.csv --source-sim gpb --target-label "IsaacLab (matrix plant, rotor commands mixed)" [--scenarios S1,S2,S4]
"""
import argparse, csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim2sim as S
HEADLINE = {"S1": "reach_success_rate", "S2": "reach_success_rate", "S3": "track_success_rate_gated", "S4": "completion_rate"}


def source_scores(per_seed, sim, sc):
    rows = list(csv.DictReader(open(per_seed, newline="")))
    v = {int(r["seed"]): float(r["value"]) for r in rows if r["sim"] == sim and r["scenario"] == sc and r["algo"] == "ppo"}
    return [v[k] for k in sorted(v)]


def payload_scores(eval_dir, pattern, sc, seeds):
    """Scores from payload files named by `pattern` ({sc}, {k}); (values, missing seeds)."""
    out, missing = [], []
    for k in seeds:
        try:
            out.append(float(json.load(open(os.path.join(eval_dir, pattern.format(sc=sc, k=k))))[HEADLINE[sc]]))
        except Exception:
            out.append(None); missing.append(k)
    return out, missing


def target_scores(eval_dir, sim, sc, seeds, tgt_pat=None):
    if tgt_pat:
        return payload_scores(eval_dir, tgt_pat, sc, seeds)
    out, missing = [], []
    for k in seeds:
        p = os.path.join(eval_dir, f"{sim}_{sc}_ppo_s{k}__ilmatrix.json")
        try:
            d = json.load(open(p)); out.append(float(d[HEADLINE[sc]]))
        except Exception:
            out.append(None); missing.append(k)
    return out, missing


def report(eval_dir, per_seed, sim, label, scenarios, seeds=(1, 2, 3, 4, 5), src_pat=None, tgt_pat=None, src_eval=None, title=None, clamp=False):
    L = [title or f"== {sim} PPO final checkpoints evaluated on {label}: 100 episodes, jitter 0.1, eval seed 900; source cells from resultsV4 (not re-run)"]
    for sc in scenarios:
        src = payload_scores(src_eval, src_pat, sc, seeds)[0] if src_pat else source_scores(per_seed, sim, sc)
        tgt, missing = target_scores(eval_dir, sim, sc, seeds, tgt_pat)
        L.append(f"  {sc} ({HEADLINE[sc]})")
        L.append("     source on source   " + "  ".join(f"{x:5.1f}" for x in src) + f"   mean {sum(src)/len(src):.1f}; {sum(x >= 50 for x in src)}/5 at >= 50")
        if missing:
            L.append("     source on target   " + "  ".join("  -- " if t is None else f"{t:5.1f}" for t in tgt) + f"   INCOMPLETE (missing seeds {missing})")
            continue
        L.append("     source on target   " + "  ".join(f"{x:5.1f}" for x in tgt) + f"   mean {sum(tgt)/len(tgt):.1f}; {sum(x >= 50 for x in tgt)}/5 at >= 50")
        if clamp:
            cf = []
            for k in seeds:
                d = json.load(open(os.path.join(eval_dir, tgt_pat.format(sc=sc, k=k))))
                cf.append((d.get("transfer_stats") or {}).get("clamp_fraction"))
            L.append("     fraction of steps whose rotor commands clamp at +-1: " + "  ".join("  -- " if c is None else f"{100*c:5.1f}%" for c in cf))
        cls, diff, p = S.classify(src, tgt)
        L.append(f"     class: {cls}  (target - source {diff:+.1f} points, exact permutation p {p:.3f})")
        d = [t - s for s, t in zip(src, tgt)]
        L.append("     paired differences (description only) " + " ".join(f"{x:+.0f}" for x in d) + f"; sign-flip p {S.signflip_p(d):.4f} (smallest possible at n=5: {S.min_signflip_p(5):.4f})")
        uni, pats = S.what_the_rule_sees(src)
        if uni is None:
            L.append("     what the rule can see: no loss at all on this source cell (it holds zeros); reported by counts: "
                     f"source {sum(x >= 50 for x in src)}/5 at >= 50, target {sum(x >= 50 for x in tgt)}/5 at >= 50")
        else:
            lows = [k for k, c in pats.items() if c == "DETECTED_LOWER"]
            L.append(f"     what the rule can see: a uniform loss of {uni} points on every seed; an all-or-nothing target is DETECTED_LOWER with at most {max(lows) if lows else 'none'} of 5 seeds at 100 (the rest at 0)")
    L.append("A NOT_DETECTED class is not equality: five seeds per cell detect only a difference of at least 10 points whose permutation p is below 0.05.")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True); ap.add_argument("--per-seed", default=None); ap.add_argument("--source-sim", default="gpb")
    ap.add_argument("--target-label", required=True); ap.add_argument("--scenarios", default="S1,S2,S4")
    ap.add_argument("--source-eval", default=None); ap.add_argument("--source-pattern", default=None, help="payload file name of a source cell, {sc} and {k}")
    ap.add_argument("--target-pattern", default=None); ap.add_argument("--title", default=None); ap.add_argument("--clamp", action="store_true")
    a = ap.parse_args()
    print(report(a.eval, a.per_seed, a.source_sim, a.target_label, a.scenarios.split(","), src_pat=a.source_pattern, tgt_pat=a.target_pattern, src_eval=a.source_eval, title=a.title, clamp=a.clamp))
