#!/usr/bin/env python3
"""Write the sim2sim IsaacLab-target hub: the pinned matrix evaluator (task-arm evaluator 0d6a7976...) with a transfer hook, plus s2s_transfer.py.

    python3 make_hub.py | --check | --diff

The patch is a set of anchored insertions, each applied exactly once; with none of the `--transfer_*` flags given nothing the patch adds is reached (a test checks it)."""
import difflib, hashlib, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
def root(p):
    for d in [p, *p.parents]:
        if (d / ".git").exists():
            return d
    raise SystemExit("no .git marker")
ROOT = root(HERE)
SRC = ROOT / "analysis" / "inputs" / "task_reward_s578" / "il" / "eval_v6_isaac_sb3.py"
PIN = "0d6a797685bb83b95a2ddad7a617628bd31812cda5a66e44cf43aec13809f7d4"
HUB = HERE / "hub"
PATCH = [
    ('parser.add_argument("--out", required=True)\nAppLauncher.add_app_launcher_args(parser)',
     'parser.add_argument("--transfer_ckpt", default=None,\n'
     '                    help="sim2sim: the SOURCE stack\'s checkpoint (gpb). The target plant and its env_overrides come from --ckpt (an IsaacLab matrix run of the scenario, read for its meta.json only); '
     'the policy is the source one, run in a server process and mapped onto the target command (s2s_transfer.py).")\n'
     'parser.add_argument("--transfer_python", default=None); parser.add_argument("--transfer_harness", default=None); parser.add_argument("--transfer_uav_root", default=None)\n'
     'parser.add_argument("--transfer_map", default="3,2,1,0", help="source channel i drives IsaacLab channel map[i] (step 0, find_channel_map)")\n'
     'parser.add_argument("--transfer_scenario", default=None)\n'
     'TRANSFER_POLICIES = []\n'
     'parser.add_argument("--out", required=True)\nAppLauncher.add_app_launcher_args(parser)'),
    ('    if args.baseline != "none":\n        return BaselinePolicy(env.action_space, args.baseline, args.seed)',
     '    if args.transfer_ckpt:\n'
     '        import sys as _sys_t\n'
     '        _here_t = os.path.dirname(os.path.abspath(__file__))\n'
     '        if _here_t not in _sys_t.path:\n'
     '            _sys_t.path.insert(0, _here_t)\n'
     '        import s2s_transfer\n'
     '        _srv = s2s_transfer.Server([args.transfer_python, os.path.join(_here_t, "s2s_gpb_server.py")],\n'
     '                                   dict(harness=args.transfer_harness, uav_root=args.transfer_uav_root, scenario=args.transfer_scenario, ckpt=args.transfer_ckpt, n=args.episodes))\n'
     '        _pol = s2s_transfer.TransferPolicy(raw, _srv, [int(x) for x in args.transfer_map.split(",")])\n'
     '        TRANSFER_POLICIES.append(_pol)\n'
     '        return _pol\n'
     '    if args.baseline != "none":\n        return BaselinePolicy(env.action_space, args.baseline, args.seed)'),
    ('rec["episodes"] = args.episodes',
     'if args.transfer_ckpt:\n'
     '    rec["transfer"] = dict(source_stack="gpb", source_ckpt=args.transfer_ckpt, source_scenario=args.transfer_scenario, channel_map=args.transfer_map,\n'
     '                           target="IsaacLab (matrix plant, rotor commands mixed)", plant_meta_from=args.ckpt, clamp="none (rotor -> moment is exact and inside the box)")\n'
     'rec["episodes"] = args.episodes'),
]
EXTRA = {"il_course_arm.py": ROOT / "analysis" / "inputs" / "il_mu" / "il" / "il_course_arm.py", "il_task_arm.py": ROOT / "analysis" / "inputs" / "task_reward_s578" / "il" / "il_task_arm.py", "s2s_transfer.py": HERE / "s2s_transfer.py", "s2s_gpb_server.py": HERE / "s2s_gpb_server.py", "s2s_gpb_shadow.py": HERE / "s2s_gpb_shadow.py"}

def sha(b): return hashlib.sha256(b).hexdigest()

def build():
    raw = SRC.read_bytes()
    if sha(raw) != PIN: raise SystemExit(f"{SRC} sha256 differs from the pin")
    t = raw.decode()
    for a, n in PATCH:
        if t.count(a) != 1: raise SystemExit(f"anchor occurs {t.count(a)} times: {a[:60]!r}")
        t = t.replace(a, n)
    files = {"eval_v6_isaac_sb3.py": t.encode()}
    for k, p in EXTRA.items(): files[k] = p.read_bytes()
    return files

def man(files): return "".join(f"{sha(b)}  {n}\n" for n, b in sorted(files.items()))

def main(argv):
    f = build()
    if "--diff" in argv:
        sys.stdout.writelines(difflib.unified_diff(SRC.read_text().splitlines(True), f["eval_v6_isaac_sb3.py"].decode().splitlines(True), "source", "hub", n=1)); return 0
    if "--check" in argv:
        ok = all((HUB / n).exists() and (HUB / n).read_bytes() == b for n, b in f.items()) and (HUB / "HUB_SHA256SUMS").read_text() == man(f)
        print("make_hub --check:", "OK" if ok else "DIFFERS", sha(man(f).encode())); return 0 if ok else 1
    HUB.mkdir(exist_ok=True)
    for n, b in f.items(): (HUB / n).write_bytes(b)
    (HUB / "HUB_SHA256SUMS").write_text(man(f)); print("wrote", HUB, sha(man(f).encode())); return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
