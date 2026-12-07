#!/usr/bin/env python3
"""Stage 3 hub (IsaacLab MATRIX row -> gpb): the gpb evaluator that scored the matrix S4 course cells (course_arm/harness_f800/ablation_eval.py, sha c646959e...) with a transfer hook, its own ablation_train.py and
contract_stamp.py (byte copies of harness_f800), and the IsaacLab-source modules.   python3 make_hub3.py | --check | --diff"""
import difflib, hashlib, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
S = HERE / "sources"; HUB = HERE / "hub3"
PIN = {"ablation_eval_f800.py": "c646959e53a4b3cb16e8ca1d", "ablation_train_f800.py": "f4949419bb950856a199", "contract_stamp_f800.py": None}
PATCH = [
    ('    ap.add_argument("--out", required=True)',
     '    ap.add_argument("--transfer_ckpt", default=None, help="sim2sim: the SOURCE (IsaacLab arm R) checkpoint; --ckpt (a gpb run of the scenario) only locates the run whose meta.json this evaluator reads")\n'
     '    ap.add_argument("--transfer_python", default=None); ap.add_argument("--transfer_map", default="3,2,1,0")\n'
     '    ap.add_argument("--out", required=True)'),
    ('    if args.baseline == "none" and not Path(args.ckpt).exists():',
     '    if args.transfer_ckpt:\n'
     '        rec["transfer"] = dict(source_stack="IsaacLab matrix row (body-wrench action, inverse mixer)", source_ckpt=args.transfer_ckpt, source_scenario=args.scenario, channel_map=args.transfer_map, plant_meta_from=args.ckpt,\n'
     '                               target="gpb (matrix plant)", clamp="fraction of steps in transfer_stats")\n'
     '    if args.baseline == "none" and not Path(args.ckpt).exists():'),
    ('        model = None if args.baseline != "none" else AlgoCls.load(args.ckpt, device="cpu", custom_objects=custom)\n',
     '        model = None if args.baseline != "none" else AlgoCls.load(args.ckpt, device="cpu", custom_objects=custom)\n'
     '        if args.transfer_ckpt:\n'
     '            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n'
     '            import s2s_gpb_target3\n'
     '            model = s2s_gpb_target3.TransferModel3(env, args.transfer_python, args.transfer_ckpt, args.scenario, args.transfer_map, os.path.dirname(os.path.abspath(__file__)))\n'),
    ('    json.dump(rec, open(args.out, "w"), indent=2)\n    mmd = ',
     '    if args.transfer_ckpt and hasattr(model, "stats"):\n        rec["transfer_stats"] = model.stats()\n    json.dump(rec, open(args.out, "w"), indent=2)\n    mmd = '),
]
EXTRA = {"s2s_gpb_target.py": HERE / "s2s_gpb_target.py", "s2s_gpb_target3.py": HERE / "s2s_gpb_target3.py", "s2s_il_server.py": HERE / "s2s_il_server.py", "s2s_il_obs.py": HERE / "s2s_il_obs.py"}
def sha(b): return hashlib.sha256(b).hexdigest()
def build():
    ev = (S / "ablation_eval_f800.py").read_bytes()
    if not sha(ev).startswith(PIN["ablation_eval_f800.py"]): raise SystemExit("ablation_eval_f800.py differs from the pinned sha")
    if not sha((S / "ablation_train_f800.py").read_bytes()).startswith(PIN["ablation_train_f800.py"]): raise SystemExit("ablation_train_f800.py differs from the pinned sha")
    t = ev.decode()
    for a, n in PATCH:
        if t.count(a) != 1: raise SystemExit(f"anchor occurs {t.count(a)} times: {a[:60]!r}")
        t = t.replace(a, n)
    f = {"ablation_eval.py": t.encode(), "ablation_train.py": (S / "ablation_train_f800.py").read_bytes(), "contract_stamp.py": (S / "contract_stamp_f800.py").read_bytes()}
    for k, p in EXTRA.items(): f[k] = p.read_bytes()
    return f
def man(f): return "".join(f"{sha(b)}  {n}\n" for n, b in sorted(f.items()))
if __name__ == "__main__":
    f = build()
    if "--diff" in sys.argv:
        sys.stdout.writelines(difflib.unified_diff((S / "ablation_eval_f800.py").read_text().splitlines(True), f["ablation_eval.py"].decode().splitlines(True), "source", "hub2", n=1)); sys.exit(0)
    if "--check" in sys.argv:
        ok = all((HUB / n).exists() and (HUB / n).read_bytes() == b for n, b in f.items()) and (HUB / "HUB_SHA256SUMS").read_text() == man(f)
        print("make_hub3 --check:", "OK" if ok else "DIFFERS", sha(man(f).encode())); sys.exit(0 if ok else 1)
    HUB.mkdir(exist_ok=True)
    for n, b in f.items(): (HUB / n).write_bytes(b)
    (HUB / "HUB_SHA256SUMS").write_text(man(f)); print("wrote", HUB, sha(man(f).encode()))
