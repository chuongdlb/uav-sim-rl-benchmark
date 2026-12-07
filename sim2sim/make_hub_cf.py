#!/usr/bin/env python3
"""Hubs of the cf_motor sim2sim pairs (PREREG Amendment 4). Three, all with the S3 stage's patch (transfer hook, matrix-wrench source, clamp statistics) and CrazyFlow as a source and a target:
  hubCFt   target cf_motor: the evaluator of the cf_motor payloads (the deployed tree's training/common/ablation_eval.py, sha 0d322bb6...) with its ablation_train / contract_stamp / plant_library / cf_motor byte copies
  hubCFg   targets gpb and fm: the evaluator of the matrix S4 course cells (harness_f800, c646959e...), as hubT2
  hubCFil  target IsaacLab (matrix plant, rotor commands mixed): the pinned IsaacLab matrix evaluator (0d6a7976...), as hubT2il
    python3 make_hub_cf.py | --check"""
import sys
from pathlib import Path
import make_hub_s3 as S3
T2 = S3.T2
HERE = T2.HERE
ROOT = T2.ROOT
T2.MODS = list(T2.MODS) + ["s2s_cf_shadow.py", "s2s_cf_server.py"]
EV = [(a, n.replace('choices=["gpb", "il", "ilm", "fm"]', 'choices=["gpb", "il", "ilm", "fm", "cf"]')) for a, n in S3.EV]
IL = [(a, n.replace('choices=["gpb", "il", "fm"]', 'choices=["gpb", "il", "fm", "cf"]')) for a, n in S3.IL]
T2.EV_PATCH, T2.IL_PATCH = EV, IL
TC = ROOT / "training" / "common"
def build():
    H = T2.build()
    f = {"ablation_eval.py": T2.patch((TC / "ablation_eval.py").read_bytes(), EV)}
    assert T2.sha((TC / "ablation_eval.py").read_bytes()).startswith("0d322bb64d167da9")
    for n in ("ablation_train.py", "contract_stamp.py", "plant_library.py", "cf_motor.py"): f[n] = (TC / n).read_bytes()
    for m in T2.MODS: f[m] = (HERE / m).read_bytes()
    return {"hubCFg": H["hubT2"], "hubCFil": H["hubT2il"], "hubCFt": f}
if __name__ == "__main__":
    H = build(); ok = True
    for d, f in H.items():
        D = HERE / d
        if "--check" in sys.argv:
            good = all((D / n).exists() and (D / n).read_bytes() == x for n, x in f.items()) and (D / "HUB_SHA256SUMS").read_text() == T2.man(f)
            print(d, "OK" if good else "DIFFERS", T2.sha(T2.man(f).encode())); ok &= good
        else:
            D.mkdir(exist_ok=True)
            for n, x in f.items(): (D / n).write_bytes(x)
            (D / "HUB_SHA256SUMS").write_text(T2.man(f)); print("wrote", d, T2.sha(T2.man(f).encode()))
    sys.exit(0 if ok else 1)
