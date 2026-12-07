#!/usr/bin/env python3
"""PPO training curves of the five stacks, one panel per scenario, each curve as the fraction of its own return rise (RQ1, next to the
matrix; the PI r83, 2026-11-13: the normalised version).

    .venv/bin/python experiments/plot_v6_ppo_curves.py [--check] [--allow-pending-il]

A 2 x 4 grid, (a) S1 ... (h) S8. x: training transitions, 0 to 5 M. Evaluation return = the sum of the run's training reward over an
episode, mean of 10 deterministic episodes. Episode lengths and termination differ between stacks (CrazyFlow ends S1/S2 episodes on
arrival at about 100 steps, the others run 600), so raw heights do not compare. Each stack's five-seed mean curve m is mapped by
its own peak, y = (m - R_start) / (max m - R_start), R_start = m at the first point (r92, the PI 2026-11-17: until r91 the map divided
by R_end - R_start, R_end = mean of m over (4.5, 5.0] M, and CrazyFlow S1/S2, which peak early and fall back, overshot the axis), and
the min-max seed band through the same map. Every mapped mean curve starts at 0 and peaks at 1. y shares one axis, clipped to
[YLO, YHI] = [-0.2, 1.2] (seed bands beyond it are cut at the axis); a dotted line marks 0.9, where the RQ1 t90 is read: the first
point at which m reaches 0.9 of its peak rise. A curve with no net rise, R_end - R_start < FLAT (5 %) of its own range
max(m) - min(m) (a fall included), is not normalised: it is drawn as a flat dashed
line at 0 in its stack's colour (gid "flat|...") and the legend gains a "No rise" key. The rule reads each curve on its own scale (r83b: the first rule,
5 % of the panel's largest rise, compared raw returns across stacks and called IsaacLab S3's rise from about 180 to 420 flat).
gym-pybullet, CrazyFlow, Flightmare, ProjectAirSim: the runs' EvalCallback every 15,000 transitions, each seed's curve smoothed by a
centred moving average over SMOOTH (9) evaluations (135,000 transitions; truncated at the two ends), then averaged; the band is the
range of the smoothed seed curves. IsaacLab: the 20 re-scored checkpoints of each run (every 249,984 transitions), drawn as points
joined by a line, not smoothed (fixed initial conditions per run, a fresh process per point);
since r91 part B these are the shared-recipe runs of the matrix row (build_ppo_curves_input.py), not the script-recipe runs.
Without the IsaacLab file the legend says "IsaacLab (pending)" and no IsaacLab line is drawn.

Data: analysis/inputs/tables/figure_inputs/ppo_curves.npz only (analysis/build_ppo_curves_input.py).
--check: the input file equals a rebuild from the raw curves (sha256-checked, matrix runs), IsaacLab is present (unless
--allow-pending-il), every drawn line, band and flat line equals the normalised statistics of the file, lettering is 8 pt and prints
at 8-12 pt at its included width, and the committed PNG is the figure drawn now. Exit 1 otherwise.
prose_stats: the numbers the RQ1 sentences quote (pinned by analysis/inputs/check_prose_v6.py).
Writes opendiscovery_ai/figures/ppo_curves.{pdf,png} when run without --check.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402

NAME = "ppo_curves"
FILE = os.path.join(L.IN, "ppo_curves.npz")
SCENS = [f"S{i}" for i in range(1, 9)]
SMOOTH = 9                    # CPU-stack evaluations in the centred moving average (9 x 15,000 = 135,000 transitions)
BAND_ALPHA = 0.13
LW = 0.9
YLO, YHI = -0.2, 1.2          # the shared, clipped fraction axis
FLAT = 0.05                   # a net rise below this share of the curve's own range is "no rise"
FLAT_LS = (0, (3, 1.5))       # r85 (reviewer A): the no-rise line is dashed in its stack's colour, so it is not read as a zero baseline
WRAP = {"S2": "S2 Random\nwaypoint"}   # the one panel title wider than its column at 8 pt (it ran into panel c)


def smooth(y, w=SMOOTH):
    """Centred moving average over w points, the window truncated at the ends (each point the mean of the points that exist)."""
    y = np.asarray(y, float)
    if w <= 1:
        return y.copy()
    h = w // 2
    c = np.concatenate([[0.0], np.cumsum(y)])
    i = np.arange(len(y))
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, len(y))
    return (c[hi] - c[lo]) / (hi - lo)


def il_status(Z):
    return json.loads(str(Z["meta"]))["il"]


def series(Z, sim, sc):
    """(x transitions, mean, lo, hi) over seeds 1-5 of one stack and scenario, or None when the stack has no curves in the file."""
    keys = [f"{sim}_{sc}_s{s}" for s in L.SEEDS]
    if not all(k + "_t" in Z.files for k in keys):
        if any(k + "_t" in Z.files for k in keys):
            raise ValueError(f"{sim} {sc}: some seeds only")
        return None
    t = Z[keys[0] + "_t"]
    for k in keys[1:]:
        if not np.array_equal(Z[k + "_t"], t):
            raise ValueError(f"{k}: steps differ from seed 1")
    Y = np.vstack([Z[k + "_r"] if sim == "il" else smooth(Z[k + "_r"]) for k in keys])
    return t.astype(float), Y.mean(axis=0), Y.min(axis=0), Y.max(axis=0)


def ends(x, m):
    """(R_start, R_end) of a mean curve: its first point and its mean over (4.5, 5.0] M."""
    return float(m[0]), float(m[x > 4.5e6].mean())


def no_rise(r0, r1, m):
    """The no-rise rule: the net rise R_end - R_start is below FLAT of the curve's own range (a fall included)."""
    span = float(m.max() - m.min())
    return span == 0 or r1 - r0 < FLAT * span


def panel(Z, sc):
    """{sim: ("norm", x, y, ylo, yhi) | ("flat", x, rise)} for the stacks in the file: each mean and band mapped by
    (v - R_start) / (max m - R_start), or "flat" when the net rise R_end - R_start < FLAT x (max m - min m)."""
    S = {sim: series(Z, sim, sc) for sim, _ in L.SIMS}
    S = {k: v for k, v in S.items() if v is not None}
    out = {}
    for sim, (x, m, lo, hi) in S.items():
        r0, r1 = ends(x, m)
        if no_rise(r0, r1, m):
            out[sim] = ("flat", x, r1 - r0)
        else:
            pk = float(m.max())
            f = lambda v: (v - r0) / (pk - r0)  # noqa: E731
            out[sim] = ("norm", x, f(m), f(lo), f(hi))
    return out


def flat_pairs(Z):
    """[(sim, sc)] drawn as "no rise"."""
    return [(sim, sc) for sc in SCENS for sim, v in panel(Z, sc).items() if v[0] == "flat"]


def build(Z):
    L.style()
    fig, axes = plt.subplots(2, 4, figsize=(4.9, 3.15), sharey=True)
    il_on = il_status(Z) == "present"
    any_flat = False
    for k, (ax, sc) in enumerate(zip(axes.flat, SCENS)):
        ax.axhline(0.9, color=L.KEY, lw=0.6, ls=(0, (1, 1.5)), zorder=1, gid=f"t90|{sc}")
        P = panel(Z, sc)
        for sim, _ in L.SIMS:
            if sim not in P:
                continue
            v, col = P[sim], L.STACK_COLOR[sim]
            if v[0] == "flat":
                any_flat = True
                ax.plot(v[1] / 1e6, np.zeros_like(v[1]), color=col, lw=LW, ls=FLAT_LS, gid=f"flat|{sim}|{sc}", zorder=2)
                continue
            _, x, y, ylo, yhi = v
            ax.fill_between(x / 1e6, ylo, yhi, color=col, alpha=BAND_ALPHA, lw=0, gid=f"band|{sim}|{sc}")
            kw = dict(marker=L.ALGO_MARKER["ppo"], markersize=2.0, markeredgewidth=0) if sim == "il" else {}
            ax.plot(x / 1e6, y, color=col, lw=LW, gid=f"mean|{sim}|{sc}", zorder=3, **kw)
        ax.set_title(f"({'abcdefgh'[k]}) {WRAP.get(sc, L.SCEN_NAME[sc])}", loc="left", pad=3)
        ax.set_ylim(YLO, YHI)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_xlim(0, 5)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.grid(alpha=0.35, lw=0.3, color=L.GUIDE)
        ax.tick_params(length=2, pad=1.5)
        if k < 4:
            ax.set_xticklabels([])
    fig.subplots_adjust(left=0.075, right=0.995, top=0.91, bottom=0.215, wspace=0.18, hspace=0.36)
    fig.text(0.535, 0.135, "Training transitions (M)", ha="center", va="center")
    fig.text(0.004, 0.58, "Fraction of the return rise", rotation=90, ha="left", va="center")
    keys = [Line2D([], [], color=L.STACK_COLOR[sim], lw=LW,
                   **(dict(marker=L.ALGO_MARKER["ppo"], markersize=2.4, markeredgewidth=0) if sim == "il" else {}),
                   label=(n if sim != "il" or il_on else n + " (pending)")) for sim, n in L.SIMS]
    keys.append(Patch(color=L.KEY, alpha=0.3, lw=0, label="Range over seeds"))
    if any_flat:
        keys.append(Line2D([], [], color=L.KEY, lw=LW, ls=FLAT_LS, label="No rise, not scaled"))
    fig.legend(handles=L._row_major(keys, 4), loc="lower center", ncol=4, handlelength=1.6, columnspacing=1.2,
               labelspacing=0.35, handletextpad=0.5, bbox_to_anchor=(0.535, 0.0))
    return fig


def drawn(fig):
    """{gid: artist} of the mean lines, bands and flat lines drawn."""
    return {a.get_gid(): a for a in fig.findobj()
            if isinstance(a.get_gid(), str) and a.get_gid().split("|")[0] in ("mean", "band", "flat")}


def check_figure(fig, Z):
    bad, got = [], drawn(fig)
    want = set()
    for sc in SCENS:
        for sim, v in panel(Z, sc).items():
            if v[0] == "flat":
                want.add(f"flat|{sim}|{sc}")
                ln = got.get(f"flat|{sim}|{sc}")
                if ln is None or not (np.allclose(ln.get_xdata(), v[1] / 1e6) and np.allclose(ln.get_ydata(), 0.0)):
                    bad.append(f"{sim} {sc}: the no-rise line is not flat at 0")
                continue
            _, x, y, ylo, yhi = v
            want |= {f"mean|{sim}|{sc}", f"band|{sim}|{sc}"}
            ln = got.get(f"mean|{sim}|{sc}")
            if ln is None or not (np.allclose(ln.get_xdata(), x / 1e6) and np.allclose(ln.get_ydata(), y)):
                bad.append(f"{sim} {sc}: the mean line is not the normalised five-seed mean of the file")
            band, ok = got.get(f"band|{sim}|{sc}"), False
            if band is not None:
                vt = band.get_paths()[0].vertices
                n = len(x)
                ok = np.allclose(vt[1:n + 1, 1], ylo) and np.allclose(vt[n + 2:2 * n + 2, 1][::-1], yhi)
            if not ok:
                bad.append(f"{sim} {sc}: the band is not the normalised seed range of the file")
    if set(got) != want:
        bad.append(f"artists drawn without data or missing: {sorted(set(got) ^ want)[:4]}")
    for ax in fig.axes:
        if ax.get_ylim() != (YLO, YHI):
            bad.append(f"an axis is not clipped to [{YLO}, {YHI}]")
            break
    return bad


def stale_problems(fig):
    """The committed PNG must be the figure this code draws from these inputs (as plot_v6_matrixmean)."""
    import io
    import matplotlib.image as mimg
    path = os.path.join(L.FIGDIR, f"{NAME}.png")
    if not os.path.exists(path):
        return [f"{path} missing"] if L.include_status(NAME)[2] else []
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    buf.seek(0)
    a, b = mimg.imread(buf), mimg.imread(path)
    if a.shape != b.shape or not np.array_equal(a, b):
        return [f"{path} is stale: it differs from the figure drawn now (re-run without --check)"]
    return []


def prose_stats(Z):
    """Per (sim, sc) of the plotted mean curve m: first = m at the first point; final = mean of m over (4.5, 5.0] M; peak = max m;
    t90 = first point where m reaches first + 0.9 (peak - first), i.e. 0.9 on the figure's axis; late = (final - mean of m over
    (3.5, 4.0] M) / (peak - first), the share of the rise gained in the last 1 M; t_peak = transitions at the first maximum of m.
    t90 and late are None for a curve the no-rise rule draws flat (r92: the rise is the peak rise, the figure's own scale; until r91
    it was final - first)."""
    out = {}
    for sim, _ in L.SIMS:
        for sc in SCENS:
            s = series(Z, sim, sc)
            if s is None:
                continue
            x, m, _, _ = s
            first, final = m[0], m[x > 4.5e6].mean()
            prev = m[(x > 3.5e6) & (x <= 4.0e6)].mean()
            gain = float(m.max()) - first
            flat = no_rise(float(first), float(final), m)
            t90 = None if flat else float(x[np.argmax(m >= first + 0.9 * gain)])
            out[(sim, sc)] = dict(first=float(first), final=float(final), t90=t90, late=None if flat else float((final - prev) / gain),
                                  peak=float(m.max()), t_peak=float(x[np.argmax(m)]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--allow-pending-il", action="store_true", help="--check passes without the IsaacLab curves")
    a = ap.parse_args(argv)
    if not os.path.exists(FILE):
        print(f"XX {FILE} missing (run analysis/build_ppo_curves_input.py)")
        return 1
    Z = np.load(FILE)
    fig = build(Z)
    bad = check_figure(fig, Z) + L.figure_problems(fig, NAME)
    if a.check:
        sys.path.insert(0, os.path.join(L.ROOT, "analysis"))
        import build_ppo_curves_input as B
        try:
            bad += [f"input file differs from a rebuild: {k}" for k in B.diff(Z, B.build())]
        except (ValueError, OSError, KeyError) as e:
            bad.append(f"input rebuild refused: {e}")
        if il_status(Z) != "present":
            msg = "PENDING: the IsaacLab ladder curves are not in the input file (analysis/inputs/campaign/v6_il_ladder_eval_mu/il_ladder_curve.tsv)"
            if a.allow_pending_il:
                print("NOTE", msg)
            else:
                bad.append(msg)
        bad += stale_problems(fig)
        plt.close(fig)
        for b in bad:
            print("XX", b)
        print(f"{sum(k.startswith('mean|') for k in drawn(fig))} curves, no rise {flat_pairs(Z) or 'none'}, IsaacLab {il_status(Z)}; --check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(fig, NAME)
    plt.close(fig)
    print(f"wrote {L.FIGDIR}/{NAME}.{{pdf,png}}; IsaacLab {il_status(Z)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
