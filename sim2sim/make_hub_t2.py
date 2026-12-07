#!/usr/bin/env python3
"""Tier 2 hubs (Flightmare pairs). hubT2: the gpb/fm evaluator that scored the matrix S4 course cells (course_arm/harness_f800/ablation_eval.py c646959e...) with a transfer hook (`--transfer_*`),
its own ablation_train.py / contract_stamp.py, and every source-side module (gpb shadow server, IsaacLab and Flightmare observation adapters and servers). hubT2il: the pinned IsaacLab matrix evaluator
(0d6a7976...) with the same hook for the Flightmare source.   python3 make_hub_t2.py | --check"""
import hashlib, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def root(p):
    for d in [p, *p.parents]:
        if (d / ".git").exists(): return d
    raise SystemExit("no .git")
ROOT = root(HERE); S = HERE / "sources"
def sha(b): return hashlib.sha256(b).hexdigest()
MODS = ["s2s_tier2.py", "s2s_transfer.py", "s2s_gpb_server.py", "s2s_gpb_shadow.py", "s2s_il_server.py", "s2s_il_obs.py", "s2s_fm_server.py", "s2s_fm_obs.py"]
ARGS = ('    ap.add_argument("--transfer_ckpt", default=None, help="sim2sim Tier 2: the SOURCE checkpoint; --ckpt (a run of the target stack and scenario) only locates the run whose meta.json is read")\n'
        '    ap.add_argument("--transfer_source", choices=["gpb", "il", "fm"], default=None); ap.add_argument("--transfer_python", default=None)\n'
        '    ap.add_argument("--transfer_harness", default=None); ap.add_argument("--transfer_uav_root", default=None); ap.add_argument("--transfer_map", default="0,1,2,3")\n')
EV_PATCH = [
    ('    ap.add_argument("--out", required=True)', ARGS + '    ap.add_argument("--out", required=True)'),
    ('    if args.baseline == "none" and not Path(args.ckpt).exists():',
     '    if args.transfer_ckpt:\n'
     '        rec["transfer"] = dict(source_stack=args.transfer_source, source_ckpt=args.transfer_ckpt, source_scenario=args.scenario, channel_map=args.transfer_map, plant_meta_from=args.ckpt, target=args.sim)\n'
     '    if args.baseline == "none" and not Path(args.ckpt).exists():'),
    ('        model = None if args.baseline != "none" else AlgoCls.load(args.ckpt, device="cpu", custom_objects=custom)\n',
     '        model = None if args.baseline != "none" else AlgoCls.load(args.ckpt, device="cpu", custom_objects=custom)\n'
     '        if args.transfer_ckpt:\n'
     '            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n'
     '            import s2s_tier2\n'
     '            model = s2s_tier2.make_model(env, args)\n'),
]
IL_PATCH = [
    ('parser.add_argument("--out", required=True)\nAppLauncher.add_app_launcher_args(parser)',
     'parser.add_argument("--transfer_ckpt", default=None); parser.add_argument("--transfer_source", choices=["gpb", "il", "fm"], default=None); parser.add_argument("--transfer_python", default=None)\n'
     'parser.add_argument("--transfer_map", default="0,1,2,3"); parser.add_argument("--transfer_scenario", default=None)\n'
     'parser.add_argument("--out", required=True)\nAppLauncher.add_app_launcher_args(parser)'),
    ('    if args.baseline != "none":\n        return BaselinePolicy(env.action_space, args.baseline, args.seed)',
     '    if args.transfer_ckpt:\n'
     '        import sys as _sys_t\n'
     '        _here_t = os.path.dirname(os.path.abspath(__file__))\n'
     '        if _here_t not in _sys_t.path:\n'
     '            _sys_t.path.insert(0, _here_t)\n'
     '        import s2s_tier2\n'
     '        return s2s_tier2.IlTargetPolicy(raw, args.transfer_source, args.transfer_python, args.transfer_ckpt, args.transfer_scenario, args.episodes, args.transfer_map)\n'
     '    if args.baseline != "none":\n        return BaselinePolicy(env.action_space, args.baseline, args.seed)'),
    ('rec["episodes"] = args.episodes',
     'if args.transfer_ckpt:\n'
     '    rec["transfer"] = dict(source_stack=args.transfer_source, source_ckpt=args.transfer_ckpt, source_scenario=args.transfer_scenario, channel_map=args.transfer_map, plant_meta_from=args.ckpt,\n'
     '                           target="IsaacLab (matrix plant, rotor commands mixed)")\n'
     'rec["episodes"] = args.episodes'),
]
def patch(raw, P):
    t = raw.decode()
    for a, n in P:
        if t.count(a) != 1: raise SystemExit(f"anchor occurs {t.count(a)} times: {a[:60]!r}")
        t = t.replace(a, n)
    return t.encode()
def build():
    ev = (S / "ablation_eval_f800.py").read_bytes()
    il = (ROOT / "harness/il/hub_il_interface/eval_v6_isaac_sb3.py").read_bytes()
    assert sha(ev).startswith("c646959e53a4b3cb16e8ca1d") and sha(il).startswith("0d6a797685bb83b95a2ddad7a617628bd31812cda5a66e44cf43aec13809f7d4"[:24])
    a = {"ablation_eval.py": patch(ev, EV_PATCH), "ablation_train.py": (S / "ablation_train_f800.py").read_bytes(), "contract_stamp.py": (S / "contract_stamp_f800.py").read_bytes()}
    b = {"eval_v6_isaac_sb3.py": patch(il, IL_PATCH)}
    for m in MODS: a[m] = b[m] = (HERE / m).read_bytes()
    b["il_course_arm.py"] = (ROOT / "sim2sim/hub/il_course_arm.py").read_bytes(); b["il_task_arm.py"] = (ROOT / "sim2sim/hub/il_task_arm.py").read_bytes()
    return {"hubT2": a, "hubT2il": b}
def man(f): return "".join(f"{sha(x)}  {n}\n" for n, x in sorted(f.items()))
if __name__ == "__main__":
    H = build(); ok = True
    for d, f in H.items():
        D = HERE / d
        if "--check" in sys.argv:
            good = all((D / n).exists() and (D / n).read_bytes() == x for n, x in f.items()) and (D / "HUB_SHA256SUMS").read_text() == man(f)
            print(d, "OK" if good else "DIFFERS", sha(man(f).encode())); ok &= good
        else:
            D.mkdir(exist_ok=True)
            for n, x in f.items(): (D / n).write_bytes(x)
            (D / "HUB_SHA256SUMS").write_text(man(f)); print("wrote", d, sha(man(f).encode()))
    sys.exit(0 if ok else 1)
