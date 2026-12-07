#!/usr/bin/env python3
"""Reading of Amendment 5: IsaacLab MATRIX row (il_mu shared recipe, inverse mixer) -> fm and -> cf_motor, S1 S2 S4. Source cells = the stage-3 source-on-source line (data/stage3_ilmatrix_to_gpb/readout.txt). Prints the clamp
fraction per seed and, wherever the source holds zeros, the source's per-seed values beside the target's.    python3 s2s_ilmreadout.py"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim2sim as S
from s2s_readout import HEADLINE
P = os.path.join(HERE, "data", "ilm_to_fm_cf"); K = (1, 2, 3, 4, 5)
src_all = {}
cur = None
for l in open(os.path.join(HERE, "data", "stage3_ilmatrix_to_gpb", "readout.txt")):
    m = re.match(r"\s+(S\d) \(", l)
    if m: cur = m.group(1)
    if l.strip().startswith("source on source"):
        src_all[cur] = [float(x) for x in re.findall(r"[-\d.]+", l.split("mean")[0].replace("source on source", ""))]
print("== Amendment 5: IsaacLab matrix (shared recipe il_mu, exact inverse mixer) final checkpoints, seeds 1-5, 100 episodes, jitter 0.1, eval seed 900; sources = stage-3 source cells (not re-run). Both pairs physics-rate-mismatched (fm 400 Hz, cf_motor 480 Hz physics, IsaacLab 240 Hz; control 30 Hz).")
for name, tl in (("ilm2fm", "Flightmare (matrix plant)"), ("ilm2cf", "CrazyFlow cf_motor")):
    for sc in ("S1", "S2", "S4"):
        src = src_all[sc]
        tp = [json.load(open(os.path.join(P, f"eval_{name}", f"{name}_{sc}_s{k}.json"))) for k in K]
        tgt = [float(d[HEADLINE[sc]]) for d in tp]; cl = [(d.get("transfer_stats") or {}).get("clamp_fraction") for d in tp]
        print(f"\n[{name}] IsaacLab matrix (inverse mixer, il_mu) -> {tl}   {sc} ({HEADLINE[sc]})")
        print("     source on source   " + "  ".join(f"{x:5.1f}" for x in src) + f"   mean {sum(src)/5:.1f}; {sum(x >= 50 for x in src)}/5 at >= 50")
        print("     source on target   " + "  ".join(f"{x:5.1f}" for x in tgt) + f"   mean {sum(tgt)/5:.1f}; {sum(x >= 50 for x in tgt)}/5 at >= 50")
        print("     fraction of steps whose rotor commands clamp at +-1: " + "  ".join("  -- " if c is None else f"{100*c:5.1f}%" for c in cl))
        print("     mean episode length (steps): " + "  ".join(f"{d.get('mean_ep_len')}" for d in tp))
        cls, diff, p = S.classify(src, tgt)
        print(f"     class: {cls}  (target - source {diff:+.1f} points, exact permutation p {p:.3f})")
        d = [t - s for s, t in zip(src, tgt)]
        print("     paired differences (description only) " + " ".join(f"{x:+.0f}" for x in d) + f"; sign-flip p {S.signflip_p(d):.4f} (smallest possible at n=5: {S.min_signflip_p(5):.4f})")
        uni, pats = S.what_the_rule_sees(src)
        if uni is None or any(x == 0 for x in src):
            print(f"     SOURCE HOLDS ZEROS: source per seed {src}, target per seed {tgt}; counts: source {sum(x >= 50 for x in src)}/5 at >= 50, target {sum(x >= 50 for x in tgt)}/5 at >= 50")
print("\nA NOT_DETECTED class is not equality: five seeds per cell detect only a difference of at least 10 points whose permutation p is below 0.05.")
