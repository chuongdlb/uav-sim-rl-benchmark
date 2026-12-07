"""plot_v6_ppo_curves: each panel draws the five-seed mean and seed range of every stack in the input file (CPU stacks smoothed,
IsaacLab raw with markers), nothing for a stack that is absent, IsaacLab marked pending when absent; check_figure notices a drawn line
that is not the file's; prose_stats measures what the RQ1 sentences say. Synthetic input files only."""
import json
import os
import sys

import numpy as np
import pytest

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import figlib_v6 as L  # noqa: E402
import plot_v6_ppo_curves as P  # noqa: E402

CPU_T = np.arange(15_000, 5_000_000, 15_000)
IL_T = np.arange(1, 21) * 249_984


@pytest.fixture(autouse=True)
def _close():
    yield
    P.plt.close("all")


def fake(tmp_path, il=True):
    """Seed s of every CPU stack: a ramp 1000 * s * t / 5 M; IsaacLab seed s: 100 * s * k at its k-th checkpoint."""
    d = {}
    for sim in ("gpb", "cf", "fm", "pas"):
        for sc in P.SCENS:
            for s in L.SEEDS:
                d[f"{sim}_{sc}_s{s}_t"] = CPU_T
                d[f"{sim}_{sc}_s{s}_r"] = 1000.0 * int(s) * CPU_T / 5e6
    if il:
        for sc in P.SCENS:
            for s in L.SEEDS:
                d[f"il_{sc}_s{s}_t"] = IL_T
                d[f"il_{sc}_s{s}_r"] = 100.0 * int(s) * np.arange(1, 21)
    d["meta"] = np.array(json.dumps({"il": "present" if il else "absent"}))
    f = tmp_path / "ppo_curves.npz"
    np.savez(f, **d)
    return np.load(f)


def test_smooth_is_centred_and_truncated_at_the_ends():
    np.testing.assert_allclose(P.smooth([0, 0, 0, 0, 10.0], w=3), [0, 0, 0, 10 / 3, 5])
    np.testing.assert_allclose(P.smooth(np.full(20, 7.0)), 7.0)
    np.testing.assert_allclose(P.smooth([1.0, 2.0], w=1), [1.0, 2.0])


def test_every_stack_and_scenario_is_drawn_and_reads_back(tmp_path):
    Z = fake(tmp_path)
    fig = P.build(Z)
    got = P.drawn(fig)
    assert len(got) == 2 * 5 * 8 and P.check_figure(fig, Z) == []
    il = got["mean|il|S4"]
    assert len(il.get_xdata()) == 20 and il.get_marker() == L.ALGO_MARKER["ppo"]
    k = np.arange(1, 21)                       # seeds 1-5 mean 300 k: start 300, peak 6000 (r92: scaled by the peak, not the end)
    np.testing.assert_allclose(il.get_ydata(), (300.0 * k - 300.0) / 5700.0)
    gpb = got["mean|gpb|S1"]
    y = gpb.get_ydata()
    assert y[0] == pytest.approx(0.0) and y.max() == pytest.approx(1.0)   # every curve runs from 0 to a peak of 1
    d = np.diff(y[10:-10])
    assert np.allclose(d, d[0])                # a linear ramp stays linear after the affine map
    assert gpb.get_color() == L.STACK_COLOR["gpb"]
    assert all(ax.get_ylim() == (P.YLO, P.YHI) for ax in fig.axes)
    assert sum(1 for a in fig.findobj() if str(a.get_gid()).startswith("t90|")) == 8
    assert L.lettering_problems(fig) == []


def test_il_absent_draws_nothing_and_says_pending(tmp_path):
    Z = fake(tmp_path, il=False)
    fig = P.build(Z)
    assert not any("|il|" in k for k in P.drawn(fig)) and P.check_figure(fig, Z) == []
    labels = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
    assert "IsaacLab (pending)" in labels and "Range over seeds" in labels


def test_a_line_that_is_not_the_file_is_caught(tmp_path):
    Z = fake(tmp_path)
    fig = P.build(Z)
    ln = P.drawn(fig)["mean|fm|S6"]
    ln.set_ydata(ln.get_ydata() * 1.01)
    assert any("fm S6" in b for b in P.check_figure(fig, Z))


def test_a_stack_with_some_seeds_only_is_refused(tmp_path):
    Z = dict(fake(tmp_path))
    del Z["cf_S2_s4_t"], Z["cf_S2_s4_r"]
    np.savez(tmp_path / "b.npz", **Z)
    with pytest.raises(ValueError, match="cf S2"):
        P.series(np.load(tmp_path / "b.npz"), "cf", "S2")


def test_prose_stats_on_a_ramp_and_a_plateau(tmp_path):
    S = P.prose_stats(fake(tmp_path))
    ramp = S[("gpb", "S3")]                    # mean 3000 * t / 5 M: still rising to the end
    assert ramp["t90"] > 4.0e6 and 0.15 < ramp["late"] < 0.30
    il = S[("il", "S3")]                       # 300 k: first 300, last two points (5.0 M, 4.75 M) mean 5850
    assert il["first"] == 300.0 and il["final"] == pytest.approx(5850.0)
    Z = dict(fake(tmp_path))
    for s in L.SEEDS:                          # cf S5 jumps to 500 at 0.3 M and stays: the 9-point window is at 90 % only once all 9 are on the step, 4 x 15 k later
        Z[f"cf_S5_s{s}_r"] = np.where(CPU_T >= 300_000, 500.0, 0.0)
    np.savez(tmp_path / "c.npz", **Z)
    cf = P.prose_stats(np.load(tmp_path / "c.npz"))[("cf", "S5")]
    assert cf["t90"] == 360_000.0 and cf["late"] == pytest.approx(0.0)


def test_a_curve_with_no_rise_is_drawn_flat_dashed_and_keyed(tmp_path):
    Z = dict(fake(tmp_path))
    for s in L.SEEDS:                          # pas S2 climbs to 400 at 2.5 M and falls below its start: a net fall, no rise
        Z[f"pas_S2_s{s}_r"] = np.where(CPU_T < 2.5e6, 400.0 * CPU_T / 2.5e6, 400.0 - 500.0 * (CPU_T - 2.5e6) / 2.5e6)
    np.savez(tmp_path / "f.npz", **Z)
    Z = np.load(tmp_path / "f.npz")
    assert P.flat_pairs(Z) == [("pas", "S2")]
    fig = P.build(Z)
    got = P.drawn(fig)
    assert "mean|pas|S2" not in got and "band|pas|S2" not in got
    np.testing.assert_allclose(got["flat|pas|S2"].get_ydata(), 0.0)
    assert got["flat|pas|S2"].get_color() == L.STACK_COLOR["pas"] and got["flat|pas|S2"].get_linestyle() == "--" and P.check_figure(fig, Z) == []
    labels = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
    assert "No rise, not scaled" in labels
    assert "No rise, not scaled" not in [t.get_text() for leg in P.build(fake(tmp_path)).legends for t in leg.get_texts()]


def test_no_rise_reads_each_curve_on_its_own_scale(tmp_path):
    """r83b: a small real rise next to stacks with 100x larger returns is a rise (IsaacLab S3 rose from about 180 to 420); a net fall is
    no rise."""
    Z = dict(fake(tmp_path))
    for s in L.SEEDS:
        Z[f"il_S3_s{s}_r"] = 180.0 + 12.0 * np.arange(1, 21)          # rise 228, about 1 % of the CPU stacks' 1000 x seed ramps
        Z[f"il_S4_s{s}_r"] = -900.0 - 5.0 * np.arange(1, 21)          # a fall
    np.savez(tmp_path / "s.npz", **Z)
    Z = np.load(tmp_path / "s.npz")
    assert P.flat_pairs(Z) == [("il", "S4")]
    v = P.panel(Z, "S3")["il"]
    assert v[0] == "norm" and v[2][0] == pytest.approx(0.0)


def test_a_curve_that_peaks_and_falls_back_is_scaled_by_its_peak(tmp_path):
    """r92 (the PI 2026-11-17): a mean that peaks early and falls back (CrazyFlow S1/S2) is scaled by its peak, so it stays on the
    axis; t90 is the first point at 0.9 of the peak rise, and t_peak where the peak is."""
    Z = dict(fake(tmp_path))
    for s in L.SEEDS:                          # cf S2: 0 -> 1000 by 1 M, back to 200 by 2 M, flat after: final 200, peak 1000
        Z[f"cf_S2_s{s}_r"] = np.interp(CPU_T, [0, 1e6, 2e6, 5e6], [0.0, 1000.0, 200.0, 200.0])
    np.savez(tmp_path / "p.npz", **Z)
    Z = np.load(tmp_path / "p.npz")
    v = P.panel(Z, "S2")["cf"]
    assert v[0] == "norm" and v[2].max() == pytest.approx(1.0) and v[2].max() <= P.YHI
    m = P.series(Z, "cf", "S2")[1]             # the smoothed mean: its peak is a little under 1000
    np.testing.assert_allclose(v[2], (m - m[0]) / (m.max() - m[0]))
    assert 0.15 < v[2][CPU_T > 4.5e6].mean() < 0.25    # ends near 200 / 1000, not at 1 as the end-scaled map of r91 put it
    st = P.prose_stats(Z)[("cf", "S2")]
    want = CPU_T[np.argmax(m >= m[0] + 0.9 * (m.max() - m[0]))]
    assert st["t90"] == float(want) and 0.8e6 < st["t90"] < 1.0e6
    assert st["t_peak"] == pytest.approx(1.0e6, abs=15_000)
    fig = P.build(Z)
    assert P.check_figure(fig, Z) == []


def test_a_no_rise_curve_has_no_t90(tmp_path):
    Z = dict(fake(tmp_path))
    for s in L.SEEDS:
        Z[f"il_S4_s{s}_r"] = -900.0 - 5.0 * np.arange(1, 21)
    np.savez(tmp_path / "n.npz", **Z)
    st = P.prose_stats(np.load(tmp_path / "n.npz"))[("il", "S4")]
    assert st["t90"] is None and st["late"] is None
