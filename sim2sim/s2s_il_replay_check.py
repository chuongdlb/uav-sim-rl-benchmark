"""Check A for the IsaacLab source: replay recorded real rollouts (make_hub_dump.py) through s2s_il_obs.IlObs and compare with the observation the env returned. Per env, the first episode only (until the
episode counter stops counting up). Prints the largest absolute difference per scenario; PASS iff <= TOL."""
import argparse, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2s_il_obs as O
ap = argparse.ArgumentParser(); ap.add_argument("dump"); ap.add_argument("--scenario", required=True); ap.add_argument("--tol", type=float, default=1e-4); ap.add_argument("--out", default=None)
a = ap.parse_args()
D = pickle.load(open(a.dump, "rb"))
n = D[0]["obs"].shape[0]
ad = O.IlObs(a.scenario, n)
alive = np.ones(n, bool); worst = np.zeros(n); steps = np.zeros(n, int); wcol = {}
for i, r in enumerate(D):
    first = (i == 0)
    if i > 0:
        alive &= (r["t"] == D[i - 1]["t"] + 1)
    if i > 0 and r["action"] is not None and hasattr(ad, "push_action"):
        ad.push_action(r["action"])                                # the action that produced this observation (S3 carries the one before it)
    got = ad.observe(r["pos"], r["quat"], r["vel"], r["ang"], r["goal"], first=first)
    for e in range(n):
        if alive[e]:
            d = np.abs(got[e] - r["obs"][e]); m = float(d.max())
            if m > worst[e]: worst[e] = m; wcol[e] = (i, int(d.argmax()))
            steps[e] = i
ok = bool(worst.max() <= a.tol)
print(f"CHECK_A_IL {'PASS' if ok else 'FAIL'} {a.scenario}: largest |obs difference| {worst.max():.3e} over {int(steps.sum())} env-steps (episode lengths {steps.tolist()}); worst at {wcol}")
if a.out: json.dump(dict(scenario=a.scenario, ok=ok, worst=worst.tolist(), steps=steps.tolist(), where={str(k): v for k, v in wcol.items()}, tol=a.tol), open(a.out, "w"))
