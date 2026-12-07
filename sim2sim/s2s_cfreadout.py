#!/usr/bin/env python3
"""Registered reading of the cf_motor sim2sim stage (PREREG Amendment 4): per pair and scenario the five per-seed source-on-source scores beside the five source-on-target scores, class of the paper's unpaired
rule, paired differences (description only), what the rule can see, counts for source cells holding zeros, and the per-seed clamp fraction wherever the IsaacLab matrix wrench is the source (inverse mixer).
Sources are never re-run: gpb / fm from resultsV4 per_seed.csv; IsaacLab arm R (S1 S2 S4) from il_interface/data/eval/*.final.json; the 20 M S3 sources (gpb, fm, IsaacLab matrix) from the source-on-source line of
the Amendment 3 readouts; cf_motor S1 S2 from cf_motor_ext/eval_final, S3 S4 from resultsV4/arms/cf_motor_ppo/per_seed.csv.
    python3 s2s_cfreadout.py REPO > data/cf_motor_pairs/readout.txt"""
import csv, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim2sim as S
from s2s_readout import HEADLINE
REPO = sys.argv[1]; DATA = os.path.join(HERE, "data"); P = os.path.join(DATA, "cf_motor_pairs"); K = (1, 2, 3, 4, 5)


def per_seed(path, **flt):
    out = {}
    for r in csv.DictReader(open(path, newline="")):
        if all(r[k] == v for k, v in flt.items()):
            out[int(r["seed"])] = float(r["value"])
    return [out[k] for k in K]


def s3_source(readout):
    for l in open(os.path.join(DATA, "s3_budget20m", readout, "readout.txt")):
        if l.strip().startswith("source on source"):
            return [float(x) for x in re.findall(r"[-\d.]+", l.split("mean")[0].replace("source on source", ""))]


def source(stack, sc):
    PS = os.path.join(REPO, "resultsV4", "per_seed.csv")
    if stack == "cf":
        if sc in ("S1", "S2"):
            return [float(json.load(open(os.path.join(REPO, "analysis/inputs/physics/cf_motor_ext/eval_final", f"cf_{sc}_ppo_s{k}_cf_motor_host_A.json")))[HEADLINE[sc]]) for k in K]
        return per_seed(os.path.join(REPO, "resultsV4/arms/cf_motor_ppo/per_seed.csv"), scenario=sc)
    if stack in ("gpb", "fm"):
        return s3_source({"gpb": "s3_gpb2il", "fm": "s3_fm2il"}[stack]) if sc == "S3" else per_seed(PS, sim=stack, scenario=sc, algo="ppo")
    if stack == "il":
        if sc == "S3":
            return s3_source("s3_ilm2gpb")
        return [float(json.load(open(os.path.join(REPO, "analysis/inputs/il_interface/data/eval", f"il_{sc}_ppo_s{k}_r.final.json")))[HEADLINE[sc]]) for k in K]


PAIRS = [("cf2gpb", "cf", "CrazyFlow cf_motor", "gym-pybullet (matrix plant)"), ("cf2fm", "cf", "CrazyFlow cf_motor", "Flightmare (matrix plant)"),
         ("cf2il", "cf", "CrazyFlow cf_motor", "IsaacLab (matrix plant, rotor commands mixed)"), ("gpb2cf", "gpb", "gym-pybullet", "CrazyFlow cf_motor"),
         ("fm2cf", "fm", "Flightmare", "CrazyFlow cf_motor"), ("ilr2cf", "il", None, "CrazyFlow cf_motor")]
print("== cf_motor sim2sim (PREREG Amendment 4): final checkpoints, seeds 1-5, 100 episodes, jitter 0.1, eval seed 900; sources not re-run. ALL cf_motor pairs are physics-rate-mismatched (cf 480 Hz physics, 30 Hz control; gpb and IsaacLab 240 Hz; fm 400 Hz).")
for name, st, sl, tl in PAIRS:
    for sc in ("S1", "S2", "S4", "S3"):
        lab = sl if sl else ("IsaacLab matrix (inverse mixer, 20 M)" if sc == "S3" else "IsaacLab arm R")
        src = source(st, sc)
        tp = [json.load(open(os.path.join(P, f"eval_{name}", f"{name}_{sc}_s{k}.json"))) for k in K]
        tgt = [float(d[HEADLINE[sc]]) for d in tp]
        print(f"\n[{name}] {lab} -> {tl}   {sc} ({HEADLINE[sc]})")
        print("     source on source   " + "  ".join(f"{x:5.1f}" for x in src) + f"   mean {sum(src)/5:.1f}; {sum(x >= 50 for x in src)}/5 at >= 50")
        print("     source on target   " + "  ".join(f"{x:5.1f}" for x in tgt) + f"   mean {sum(tgt)/5:.1f}; {sum(x >= 50 for x in tgt)}/5 at >= 50")
        cl = [(d.get("transfer_stats") or {}).get("clamp_fraction") for d in tp]
        if st == "il" and sc == "S3" or any(c is not None for c in cl):
            print("     fraction of steps whose rotor commands clamp at +-1: " + "  ".join("  -- " if c is None else f"{100*c:5.1f}%" for c in cl))
        cls, diff, p = S.classify(src, tgt)
        print(f"     class: {cls}  (target - source {diff:+.1f} points, exact permutation p {p:.3f})")
        d = [t - s for s, t in zip(src, tgt)]
        print("     paired differences (description only) " + " ".join(f"{x:+.0f}" for x in d) + f"; sign-flip p {S.signflip_p(d):.4f} (smallest possible at n=5: {S.min_signflip_p(5):.4f})")
        uni, pats = S.what_the_rule_sees(src)
        if uni is None or any(x == 0 for x in src):
            print(f"     SOURCE HOLDS ZEROS: source per seed {src}, target per seed {tgt}; counts: source {sum(x >= 50 for x in src)}/5 at >= 50, target {sum(x >= 50 for x in tgt)}/5 at >= 50"
                  + ("; what the rule can see: no loss at all on this source cell" if uni is None else f"; what the rule can see: a uniform loss of {uni} points on every seed"))
        else:
            lows = [k for k, c in pats.items() if c == "DETECTED_LOWER"]
            print(f"     what the rule can see: a uniform loss of {uni} points on every seed; an all-or-nothing target is DETECTED_LOWER with at most {max(lows) if lows else 'none'} of 5 seeds at 100 (the rest at 0)")
print("\nA NOT_DETECTED class is not equality: five seeds per cell detect only a difference of at least 10 points whose permutation p is below 0.05.")
