#!/usr/bin/env python3
"""Per-seed learning curves of the 400 runs of record behind the matrix (five stacks), on a shared 0-5M grid, raw reward (not normalized).

    .venv/bin/python analysis/build_curves_input.py [--check]

Writes analysis/inputs/tables/figure_inputs/curves_per_seed.npz: key "<sim>_<sc>_<algo>_s<seed>" -> float32[300] (NaN
outside the run's own range), "grid" -> the 300 step values, "basis_<sim>" -> "eval" (CPU stacks: periodic deterministic
evaluation, 10 episodes) or "train" (IsaacLab: TensorBoard rollout/ep_rew_mean, a training rolling mean).
Runs (2026-12-01, r07): the run of record of each cell, i.e. the run whose final checkpoint the matrix row of resultsV4 scores (emit_v6_tables.load: the row's payload names
the checkpoint, and its directory is the run; so CrazyFlow is the per-rotor arm, IsaacLab the rotor interface, gym-pybullet S8 the spawn-fix env, S5/S7/S8 the task-reward runs,
S4/S6/S7 the course runs), five seeds, 80 cells with ProjectAirSim. Logs are read from the read-only pull of the training hosts (analysis/inputs/campaign/v7_curve_logs/host_A/<run dir>/:
evaluations*.npz for the CPU stacks and ProjectAirSim, TensorBoard rollout/ep_rew_mean for IsaacLab) and, for the ten gym-pybullet course TD3 runs trained on the host_F, the
local copies under probes/course_arm/arm_td3/data/<host>. Also writes curves_runs.json (key -> run directory of record).
Smoothing, grid and loading are those of experiments/plot_v6_curves.py (imported, not copied).
--check: rebuild and compare the arrays (not the zip bytes); exit 1 on any difference or a missing run.
"""
import os
import sys

import numpy as np


def repo_root():
    d = os.environ.get("UAV_REPO") or os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import plot_v6_curves as PC  # noqa: E402

OUT = os.environ.get("FIG_IN") or os.path.join(ROOT, "analysis", "inputs", "tables", "figure_inputs")
FILE = os.path.join(OUT, "curves_per_seed.npz")


LOGS = os.environ.get("CURVE_LOGS") or os.path.join(ROOT, "results", "campaign", "v7_curve_logs", "host_A")
ARMDATA = os.path.join(ROOT, "analysis", "inputs", "probes", "course_arm", "arm_td3", "data")
SIMS5 = ("gpb", "cf", "fm", "il", "pas")


def record_runs():
    """{(sim, sc, algo, seed): (run dir on its training host, payload)} of the final-rule rows of the matrix kinds of resultsV4."""
    import json
    import emit_v6_tables as E
    L = E.load()
    out = {}
    for sim in SIMS5:
        for sc in E.SCEN:
            for al in E.ALGOS:
                for seed, rec in L[(E.MATRIX_KIND[sc], "final", sim, sc, al)].items():
                    ck = json.load(open(os.path.join(ROOT, rec["source"])))["ckpt"]
                    out[(sim, sc, al, seed)] = (os.path.dirname(ck), rec["source"])
    return out


def source(sim, rd):
    import glob
    base = os.path.join(LOGS, rd.lstrip("/"))
    if sim == "il":
        ev = glob.glob(os.path.join(base, "tb", "*", "events.out.tfevents.*"))
        return ("tb", ev[0]) if len(ev) == 1 else None
    if rd.startswith("/<home-B>/course_arm/arm_td3/"):                 # the host_F's gym-pybullet course TD3 runs: the local copies
        hits = glob.glob(os.path.join(ARMDATA, "*", os.path.basename(rd)))
        if len(hits) != 1:
            return None
        base = hits[0]
    p = os.path.join(base, "evaluations.npz")
    if not os.path.exists(p):
        return None
    return ("npz", sorted(glob.glob(os.path.join(base, "evaluations_seg*.npz"))) + [p])


def build():
    R = record_runs()
    out = {"grid": PC.GRID.astype(np.float32)}
    runs = {}
    for (sim, sc, algo, seed), (rd, payload) in sorted(R.items()):
        src = source(sim, rd)
        if src is None:
            raise SystemExit(f"REFUSE: no local curve for {sim}_{sc}_{algo}_s{seed} ({rd})")
        t, r = PC.load(src)
        o = np.argsort(t)
        y = np.interp(PC.GRID, t[o], PC.smooth(r[o]))
        end = PC.BUDGET if t[o][-1] >= 0.99 * PC.BUDGET else t[o][-1]
        y[(PC.GRID < t[o][0]) | (PC.GRID > end)] = np.nan
        out[f"{sim}_{sc}_{algo}_s{seed}"] = y.astype(np.float32)
        runs[f"{sim}_{sc}_{algo}_s{seed}"] = rd
    for sim in SIMS5:
        out[f"basis_{sim}"] = np.array("train" if sim == "il" else "eval")
    out["_runs"] = runs
    return out


def main(argv):
    import json
    new = build()
    runs = new.pop("_runs")
    if "--check" in argv:
        if not os.path.exists(FILE):
            print("XX curves_per_seed.npz missing")
            return 1
        old = np.load(FILE)
        same = lambda k: (str(old[k]) == str(new[k])) if k.startswith("basis_") else np.array_equal(old[k], new[k], equal_nan=True)  # noqa: E731
        bad = [k for k in new if k not in old.files or not same(k)]
        bad += [k for k in old.files if k not in new]
        for k in bad[:10]:
            print("XX", k)
        print("--check:", "FAIL" if bad else f"OK ({len(new) - 6} curves)")
        return 1 if bad else 0
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(FILE, **new)
    json.dump(runs, open(os.path.join(OUT, "curves_runs.json"), "w"), indent=0, sort_keys=True)
    print(f"wrote {os.path.relpath(FILE, ROOT)}: {len(new) - 6} curves, {os.path.getsize(FILE) / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
