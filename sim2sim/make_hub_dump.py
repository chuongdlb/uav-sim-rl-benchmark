#!/usr/bin/env python3
"""Recorder hub for check A of the IsaacLab source: the il_interface hub evaluator (arm R aware, sha pinned below) plus a `--s2s_dump PATH` flag that records, for the first 8 envs and every control step of the
first rollout, the env's state (position relative to the env origin, quaternion x y z w, world velocity and angular velocity, the goal), the observation the env returned, the action and `episode_length_buf`.
It changes nothing else; it is a measuring device for s2s_il_replay_check.py, not part of any stage's evidence hub.   python3 make_hub_dump.py | --check"""
import hashlib, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
SRC = Path("/<home-M>/source/uav-wt-ifc/harness/il/hub_il_interface/eval_v6_isaac_sb3.py")
PIN = None   # filled by the first build; the il-interface hub's own HUB_SHA256SUMS (8802b2aa) names this file's sha
OUT = HERE / "hub_dump"
PATCH = [
    ('parser.add_argument("--out", required=True)\nAppLauncher.add_app_launcher_args(parser)',
     'parser.add_argument("--s2s_dump", default=None, help="record the first 8 envs of the first rollout (sim2sim check A of the IsaacLab source)")\n'
     'DUMP = []\n'
     'def _dump_step(obs, action):\n'
     '    import numpy as _np\n'
     '    d = raw._robot.data; org = raw._terrain.env_origins\n'
     '    g = (raw._target_w - org) if hasattr(raw, "_target_w") else None\n'
     '    DUMP.append(dict(pos=_np.asarray((d.root_pos_w - org)[:8].detach().cpu()), quat=_np.asarray(d.root_quat_w[:8].detach().cpu()), vel=_np.asarray(d.root_lin_vel_w[:8].detach().cpu()),\n'
     '                     ang=_np.asarray(d.root_ang_vel_w[:8].detach().cpu()), goal=None if g is None else _np.asarray(g[:8].detach().cpu()), obs=_np.asarray(obs)[:8].copy(),\n'
     '                     action=None if action is None else _np.asarray(action)[:8].copy(), t=_np.asarray(raw.episode_length_buf[:8].detach().cpu())))\n'
     'def _dump_write():\n'
     '    import numpy as _np, pickle as _pk\n'
     '    if args.s2s_dump and DUMP:\n'
     '        _pk.dump(DUMP, open(args.s2s_dump, "wb"))\n'
     'import atexit as _atexit; _atexit.register(_dump_write)\n'
     'parser.add_argument("--out", required=True)\nAppLauncher.add_app_launcher_args(parser)'),
    ('    raw.episode_length_buf.zero_()\n',
     '    raw.episode_length_buf.zero_()\n    if args.s2s_dump and not DUMP:\n        _dump_step(obs, None)\n'),
    ('rec["episodes"] = args.episodes', '_dump_write()\nrec["episodes"] = args.episodes'),
    ('        obs, _r, done, _infos = env.step(action)\n',
     '        obs, _r, done, _infos = env.step(action)\n        if args.s2s_dump and len(DUMP) <= max_len:\n            _dump_step(obs, action)\n'),
]
def build():
    t = SRC.read_text()
    for a, n in PATCH:
        if t.count(a) != 1: raise SystemExit(f"anchor occurs {t.count(a)} times: {a[:60]!r}")
        t = t.replace(a, n)
    return t.encode()
if __name__ == "__main__":
    b = build()
    OUT.mkdir(exist_ok=True)
    if "--check" in sys.argv:
        print("OK" if (OUT / "eval_v6_isaac_sb3.py").read_bytes() == b else "DIFFERS"); sys.exit(0)
    (OUT / "eval_v6_isaac_sb3.py").write_bytes(b)
    (OUT / "SOURCE_SHA256").write_text(hashlib.sha256(SRC.read_bytes()).hexdigest() + "  il_interface/hub/eval_v6_isaac_sb3.py (8802b2aa)\n")
    print("wrote", OUT, hashlib.sha256(b).hexdigest())
