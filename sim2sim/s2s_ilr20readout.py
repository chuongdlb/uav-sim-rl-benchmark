#!/usr/bin/env python3
"""Reading of Amendment 6: IL-R (arm R, rotor commands) S3 at 20 M -> gpb, fm, cf_motor; source cell = the IL-R 20M final payloads (data/ilr20_s3/src_eval, track gated), labelled "IsaacLab arm R (rotor commands, 20 M)", never pooled with
the matrix wrench 20 M source or the 5 M IL-R cell. No clamp (rotor source). A source cell holding zeros is reported by counts with per-seed values.    python3 s2s_ilr20readout.py"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim2sim as S
P = os.path.join(HERE, "data", "ilr20_s3"); K = (1, 2, 3, 4, 5); H = "track_success_rate_gated"
src = [float(json.load(open(os.path.join(P, "src_eval", f"il_S3_ppo_s{k}_r.final.json")))[H]) for k in K]
print("== Amendment 6: IsaacLab arm R (rotor commands, 20 M, S3) final checkpoints, seeds 1-5, 100 episodes, jitter 0.1, eval seed 900; source = the IL-R 20 M final payloads. fm and cf_motor pairs physics-rate-mismatched.")
for name, tl in (("ilr20_2gpb", "gym-pybullet (matrix plant)"), ("ilr20_2fm", "Flightmare (matrix plant)"), ("ilr20_2cf", "CrazyFlow cf_motor")):
    tp = [json.load(open(os.path.join(P, f"eval_{name}", f"{name}_S3_s{k}.json"))) for k in K]
    tgt = [float(d[H]) for d in tp]; cl = [(d.get("transfer_stats") or {}).get("clamp_fraction") for d in tp]
    print(f"\n[{name}] IsaacLab arm R (rotor commands, 20 M) -> {tl}   S3 ({H}); channel map {tp[0]['transfer']['channel_map']}")
    print("     source on source   " + "  ".join(f"{x:5.1f}" for x in src) + f"   mean {sum(src)/5:.1f}; {sum(x >= 50 for x in src)}/5 at >= 50")
    print("     source on target   " + "  ".join(f"{x:5.1f}" for x in tgt) + f"   mean {sum(tgt)/5:.1f}; {sum(x >= 50 for x in tgt)}/5 at >= 50")
    print("     clamp: " + ("none recorded (rotor source)" if all(c in (None, 0, 0.0) for c in cl) else str(cl)))
    print("     mean episode length (steps): " + "  ".join(str(d.get("mean_ep_len")) for d in tp))
    cls, diff, p = S.classify(src, tgt)
    print(f"     class: {cls}  (target - source {diff:+.1f} points, exact permutation p {p:.3f})")
    d = [t - s for s, t in zip(src, tgt)]
    print("     paired differences (description only) " + " ".join(f"{x:+.0f}" for x in d) + f"; sign-flip p {S.signflip_p(d):.4f} (smallest possible at n=5: {S.min_signflip_p(5):.4f})")
    uni, pats = S.what_the_rule_sees(src)
    if uni is None or any(x == 0 for x in src):
        print(f"     SOURCE HOLDS ZEROS: source per seed {src}, target per seed {tgt}")
    else:
        lows = [k for k, c in pats.items() if c == "DETECTED_LOWER"]
        print(f"     what the rule can see: a uniform loss of {uni} points on every seed; an all-or-nothing target is DETECTED_LOWER with at most {max(lows) if lows else 'none'} of 5 seeds at 100 (the rest at 0)")
print("\nA NOT_DETECTED class is not equality: five seeds per cell detect only a difference of at least 10 points whose permutation p is below 0.05.")
