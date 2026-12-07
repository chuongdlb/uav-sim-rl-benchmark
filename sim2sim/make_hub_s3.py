#!/usr/bin/env python3
"""S3 20M-checkpoint stage hubs: the Tier 2 hubs (make_hub_t2.py: hubT2 = gpb/fm evaluator of the matrix S4 course cells with the transfer hook, hubT2il = pinned IsaacLab matrix evaluator with it) plus
the S3 observation adapters (already in the shared modules), the matrix-wrench source `ilm` (exact inverse mixer, clamp statistics in the payload) and, on the IsaacLab target, the gpb source's harness arguments.
    python3 make_hub_s3.py | --check"""
import hashlib, sys
from pathlib import Path
import make_hub_t2 as T2
HERE = T2.HERE
EV = list(T2.EV_PATCH); IL = list(T2.IL_PATCH)
EV[0] = (EV[0][0], EV[0][1].replace('choices=["gpb", "il", "fm"]', 'choices=["gpb", "il", "ilm", "fm"]'))
EV.append(('    json.dump(rec, open(args.out, "w"), indent=2)\n    mmd = ',
           '    if args.transfer_ckpt and hasattr(model, "stats"):\n        rec["transfer_stats"] = model.stats()\n    json.dump(rec, open(args.out, "w"), indent=2)\n    mmd = '))
IL[0] = (IL[0][0], IL[0][1].replace('parser.add_argument("--transfer_scenario", default=None)', 'parser.add_argument("--transfer_scenario", default=None); parser.add_argument("--transfer_harness", default=None); parser.add_argument("--transfer_uav_root", default=None)'))
IL[1] = (IL[1][0], IL[1][1].replace("args.episodes, args.transfer_map)", "args.episodes, args.transfer_map, args.transfer_harness, args.transfer_uav_root)"))
T2.EV_PATCH, T2.IL_PATCH = EV, IL
if __name__ == "__main__":
    H = T2.build(); ok = True
    for d0, f in H.items():
        d = d0.replace("hubT2", "hubS3")
        D = HERE / d
        if "--check" in sys.argv:
            good = all((D / n).exists() and (D / n).read_bytes() == x for n, x in f.items()) and (D / "HUB_SHA256SUMS").read_text() == T2.man(f)
            print(d, "OK" if good else "DIFFERS", T2.sha(T2.man(f).encode())); ok &= good
        else:
            D.mkdir(exist_ok=True)
            for n, x in f.items(): (D / n).write_bytes(x)
            (D / "HUB_SHA256SUMS").write_text(T2.man(f)); print("wrote", d, T2.sha(T2.man(f).encode()))
    sys.exit(0 if ok else 1)
