#!/usr/bin/env python3
"""Normalized learning-curve figure for the v6 campaign (the paper's fig:harmonized_curves).

    .venv/bin/python experiments/plot_v6_curves.py [--check]

4 simulators x 8 scenarios, one line per algorithm (PPO blue, TD3 orange), each the across-seed mean over seeds 1-5
of the runs behind that matrix row: the harmonized runs of resultsV3/per_seed.csv on S1/S2/S3/S5/S8 and the
course-reward runs of resultsV3/arms/course_f800_{ppo,td3}/per_seed.csv on S4/S6/S7. Each row's payload names its
checkpoint, and so its run. Per-seed curves are smoothed, interpolated onto a shared 0-5M grid (NaN outside a run's
own range), averaged, and the two algorithm curves are min-max normalized jointly per panel: shape and within-panel
PPO-vs-TD3 comparison only.
Curve sources:
  CPU stacks  SB3 EvalCallback history (evaluations.npz: 10 deterministic episodes every 15K transitions). A resumed
              course run splices evaluations_seg0.npz with the post-resume evaluations.npz (the later segment
              overrides from its first step). Local copies:
                harmonized  analysis/inputs/campaign/v6_runs_bestfinal/{host_A,host_F}/<tree>/<run>/
                course PPO  analysis/inputs/probes/course_arm/arm/runs/<run>/
                course TD3  analysis/inputs/probes/course_arm/arm_td3/data/<host>/<run>/
  IsaacLab    TensorBoard rollout/ep_rew_mean (training rolling mean; its harness runs no periodic evaluation),
              pulled read-only to analysis/inputs/campaign/v6_il_tb/{host_A,3090}/<absolute run dir>/tb/.
--check: report which runs have no local curve and exit 1 if any; without it, a panel missing seeds is drawn from
the seeds present and the count is printed.
Writes opendiscovery_ai/figures/harmonized_curves.{pdf,png}.
"""
import csv
import glob
import json
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402


def repo_root():
    d = os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


REPO = repo_root()
SIMS = [("gpb", "gym-pybullet"), ("cf", "CrazyFlow"), ("fm", "Flightmare"), ("il", "IsaacLab")]
SCEN = [("S1", "S1\nwaypoint"), ("S2", "S2\nrandom wp."), ("S3", "S3\nfigure-8"), ("S4", "S4\ngates"),
        ("S5", "S5\nobstacles"), ("S6", "S6\nobs+gates"), ("S7", "S7\nmaze"), ("S8", "S8\npursuit")]
COURSE = ("S4", "S6", "S7")
BUDGET = 5_000_000
GRID = np.linspace(0, BUDGET, 300)
COLORS = {"ppo": "tab:blue", "td3": "tab:orange"}
HOSTS = {"/<home-A>/": ("host_A", "host_A"), "/<home-B>/": ("host_F", "3090")}
ARM = os.path.join(REPO, "analysis", "inputs", "probes", "course_arm")


def runs():
    """(sim, sc, algo, seed) -> absolute run dir on its training host, from the final-rule rows' payloads."""
    files = [os.path.join(REPO, "resultsV3", "per_seed.csv")] + \
            [os.path.join(REPO, "resultsV3", "arms", f"course_f800_{a}", "per_seed.csv") for a in ("ppo", "td3")]
    out = {}
    for f in files:
        course = "arms" in f
        for r in csv.DictReader(open(f)):
            if (r["scenario"] in COURSE) != course:
                continue                       # harmonized S4/S6/S7 runs are not in the figure
            ck = json.load(open(os.path.join(REPO, r["source"])))["ckpt"]
            out[(r["sim"], r["scenario"], r["algo"], r["seed"])] = (os.path.dirname(ck), course)
    return out


def local_source(sim, rd, course, algo):
    host = next(v for k, v in HOSTS.items() if rd.startswith(k))
    run = os.path.basename(rd)
    if sim == "il":
        ev = glob.glob(os.path.join(REPO, "results", "campaign", "v6_il_tb", host[1], rd.lstrip("/"), "tb", "*",
                                    "events.out.tfevents.*"))
        return ("tb", ev[0]) if len(ev) == 1 else None
    if not course:
        p = os.path.join(REPO, "results", "campaign", "v6_runs_bestfinal", host[0], os.path.basename(os.path.dirname(rd)),
                         run, "evaluations.npz")
        return ("npz", [p]) if os.path.exists(p) else None
    if algo == "ppo":
        p = os.path.join(ARM, "arm", "runs", run, "evaluations.npz")
        return ("npz", [p]) if os.path.exists(p) else None
    hits = glob.glob(os.path.join(ARM, "arm_td3", "data", "*", run, "evaluations.npz"))
    if len(hits) != 1:
        return None
    segs = sorted(glob.glob(os.path.join(os.path.dirname(hits[0]), "evaluations_seg*.npz")))
    return ("npz", segs + hits)


def load(src):
    kind, what = src
    if kind == "tb":
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(what, size_guidance={"scalars": 0})
        ea.Reload()
        e = ea.Scalars("rollout/ep_rew_mean")
        t, r = np.array([x.step for x in e]), np.array([x.value for x in e])
    else:
        t = r = None
        for p in what:                         # oldest segment first; a later one overrides from its first step
            d = np.load(p)
            st, sr = d["timesteps"], d["results"].mean(axis=1)
            if t is None:
                t, r = st, sr
            else:
                keep = t < st[0]
                t, r = np.concatenate([t[keep], st]), np.concatenate([r[keep], sr])
    keep = t <= BUDGET
    return t[keep], r[keep]


def smooth(y, frac=0.05):
    w = max(1, int(len(y) * frac))
    if w <= 1:
        return y
    return np.convolve(np.concatenate([np.full(w - 1, y[0]), y]), np.ones(w) / w, mode="valid")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    R = runs()
    missing = [k for k, (rd, c) in R.items() if local_source(k[0], rd, c, k[2]) is None]
    if "--check" in argv:
        for k in sorted(missing):
            print("NO CURVE", "_".join(k[:3]), "s" + k[3], R[k][0])
        print(f"{len(R) - len(missing)} of {len(R)} runs have a local curve")
        return 1 if missing else 0
    fig, axes = plt.subplots(len(SCEN), len(SIMS), figsize=(5.15, 5.45), sharex=True, sharey=True)
    counts = {}
    for i, (sc, sc_label) in enumerate(SCEN):
        for j, (sim, sim_label) in enumerate(SIMS):
            ax, curves = axes[i, j], []
            for algo in ("ppo", "td3"):
                stack = []
                for seed in ("1", "2", "3", "4", "5"):
                    rd, c = R[(sim, sc, algo, seed)]
                    src = local_source(sim, rd, c, algo)
                    if src is None:
                        continue
                    t, r = load(src)
                    if len(t) < 2:
                        continue
                    o = np.argsort(t)
                    y = np.interp(GRID, t[o], smooth(r[o]))
                    # A run whose last log falls within 1% of the budget covers it: seeds log their final point at
                    # slightly different steps, and masking the gap left the last grid point to whichever single
                    # seed logged exactly at 5M -- a spike in the across-seed mean, not a learning event.
                    end = BUDGET if t[o][-1] >= 0.99 * BUDGET else t[o][-1]
                    y[(GRID < t[o][0]) | (GRID > end)] = np.nan
                    stack.append(y)
                counts[(sim, sc, algo)] = len(stack)
                if stack:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        curves.append((algo, np.nanmean(np.vstack(stack), axis=0)))
            if curves:
                lo = min(np.nanmin(y) for _, y in curves)
                hi = max(np.nanmax(y) for _, y in curves)
                for algo, y in curves:
                    ax.plot(GRID / 1e6, (y - lo) / ((hi - lo) or 1.0), color=COLORS[algo], lw=1.0, alpha=0.9)
            ax.set_xlim(0, BUDGET / 1e6)
            ax.set_ylim(-0.05, 1.05)
            ax.set_yticks([0, 1])
            ax.set_xticks([0, 1, 2, 3, 4, 5])
            ax.grid(alpha=0.25, lw=0.3)
            if i == 0:
                ax.set_title(sim_label, fontsize=9, fontweight="bold", pad=3)
            if j == 0:
                ax.set_ylabel(sc_label, fontsize=9, fontweight="bold", rotation=0, ha="right", va="center", labelpad=4)
            ax.tick_params(labelsize=8, length=2, pad=1.5)
    handles = [plt.Line2D([], [], color=COLORS[a], lw=1.5, label=a.upper()) for a in ("ppo", "td3")]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=(0, 0.012, 1, 0.985), h_pad=0.5, w_pad=0.5)
    fig.text(0.5, axes[-1, 0].get_position().y0 - 0.042, "environment steps (M)", ha="center", va="top", fontsize=9)
    outdir = os.path.join(REPO, "opendiscovery_ai", "figures")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"harmonized_curves.{ext}"), dpi=300, bbox_inches="tight")
    short = {k: v for k, v in counts.items() if v < 5}
    print(f"wrote {outdir}/harmonized_curves.{{pdf,png}}; {len(counts) - len(short)} of {len(counts)} curves at 5 seeds")
    for k, v in sorted(short.items()):
        print(f"  {'_'.join(k)}: {v} seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
