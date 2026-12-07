"""Tests of emit_balance_table.py (r79). Fake cells only; the real-data --check runs in the paper suite."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_balance_table as B  # noqa: E402

E = B.E


def fake(sim_heads, contact_cells=None, s6=None):
    """C with PPO final heads per scenario, a contact.json and an E3 report."""
    C = {}
    for sim, heads in sim_heads.items():
        for sc, h in zip(E.SCEN, heads):
            C[(sim, sc, "ppo")] = {"final": {"head": [h]}}
    contact = {"cells": {k: {"0.15": {"safe_completion": {"mean": v}}} for k, v in (contact_cells or {}).items()}}
    e3 = {"cells": {f"{sim}_S6_ppo": {"safe_completion@0.15": {"mean": v}} for sim, v in (s6 or {}).items()}}
    return C, contact, e3


def test_half_up():
    assert B.h1(70.35) == "70.4" and B.h1(81.325) == "81.3" and B.h1(75.75) == "75.8" and B.h1(0.0) == "0.0"


def test_common_rule_replaces_s5_s6_s7_only():
    C, ct, e3 = fake({"cf": [80, 100, 100, 82, 51, 46.6, 97.8, 93.4]}, {"cf_S5_ppo": 40.2, "cf_S7_ppo": 10.8}, {"cf": 32.4})
    own, com = B.scenario_means(C, ct, e3, "cf")
    assert own == [80, 100, 100, 82, 51, 46.6, 97.8, 93.4]
    assert com == [80, 100, 100, 82, 40.2, 32.4, 10.8, 93.4]


def test_isaaclab_without_cell_keeps_its_own_headline():
    C, ct, e3 = fake({"il": [40, 60, 0, 0, 4, 0, 0, 32.8]}, {}, {"il": 0.0})
    own, com = B.scenario_means(C, ct, e3, "il")
    assert com[E.SCEN.index("S5")] == 4 and com[E.SCEN.index("S7")] == 0


def test_isaaclab_cell_that_differs_from_its_headline_refuses():
    # maintainer 2026-11-28: IL-R S5 is the one exempt cell (printed as measured, with its note); S7 stays under the equality check
    C, ct, e3 = fake({"il": [40, 60, 0, 0, 4, 0, 0, 32.8]}, {"il_S5_ppo": 4.0, "il_S7_ppo": 3.0}, {"il": 0.0})
    with pytest.raises(SystemExit):
        B.scenario_means(C, ct, e3, "il")


def test_the_e3_exemption_is_exactly_il_r_s5_printed_as_measured_with_its_note():
    assert B.E3_EXEMPT == (("il", "S5"),)
    assert B.E3_EXEMPT_NOTE == "The IsaacLab re-score under one clearance rule ran on the other GPU from training; the seed-4 headline re-scores 69 against the stored 71"
    C, ct, e3 = fake({"il": [40, 60, 0, 0, 4, 0, 0, 32.8]}, {"il_S5_ppo": 3.0, "il_S7_ppo": 0.0}, {"il": 0.0})
    own, com = B.scenario_means(C, ct, e3, "il")
    assert com[E.SCEN.index("S5")] == 3.0                  # the E3 value as measured, not the headline 4
    body = B.rows({"il": (1.0, 0.0, 1.0, 0.0)}, exempt_used=True)
    assert body.splitlines()[0].startswith("IsaacLab\\textsuperscript{b} & ") and B.E3_EXEMPT_NOTE in body


def test_other_stack_without_cell_refuses():
    C, ct, e3 = fake({"fm": [100] * 8}, {"fm_S5_ppo": 25.6}, {"fm": 31.0})
    with pytest.raises(SystemExit):
        B.scenario_means(C, ct, e3, "fm")


def test_rows_bold_the_column_maximum_and_ties():
    T = {"gpb": (64.0, 20.0, 63.7, 20.0), "cf": (81.3, 46.6, 67.3, 10.8), "pas": (75.8, 32.8, 72.4, 20.0)}
    r = B.rows(T).splitlines()
    assert r[1] == "CrazyFlow & \\textbf{81.3} & \\textbf{46.6} & 67.3 & 10.8 \\\\"
    assert r[0].endswith("\\textbf{20.0} \\\\") and r[2].endswith("\\textbf{72.4} & \\textbf{20.0} \\\\")


def test_check_detects_drift(tmp_path, monkeypatch):
    # the supplement block holds both rules and the 20 M row; the main-text block is retired (2026-11-24), so a main.tex is never read
    monkeypatch.setattr(B, "RETIRED", False)     # r14: the block left the supplement; the drift logic is still tested
    monkeypatch.setattr(B, "table", lambda: {"cf": (81.3, 46.6, 67.3, 10.8)})
    monkeypatch.setattr(B, "il20", lambda: None)
    monkeypatch.setattr(B, "intervals", lambda: None)
    s = tmp_path / "supp.tex"
    s.write_text(f"y\n{B.SBEGIN}\nCrazyFlow & 81.3 & 46.6 & 67.3 & 10.8 \\\\\n{B.SEND}\n")
    args = ["--supp", str(s)]
    assert B.main(["--check"] + args) == 1          # the bold is missing
    assert B.main(["--paste"] + args) == 0
    assert B.main(["--check"] + args) == 0
    assert s.read_text().count("&") == 4 and s.read_text().count("\\textbf") == 4
    s.write_text(s.read_text().replace("67.3", "67.4"))
    assert B.main(["--check"] + args) == 1          # drift is caught
    s.write_text("no block here\n")
    with pytest.raises(SystemExit):
        B.main(["--check"] + args)                  # a missing block refuses


def test_the_interval_follows_the_own_rule_average_and_the_20m_row_prints_a_dash():
    T = {"gpb": (64.0, 20.0, 63.7, 20.0), "cf": (81.3, 46.6, 67.3, 10.8)}
    r = B.rows(T, (60.1, 0.0, 60.1, 0.0), {"gpb": (55.3, 72.7), "cf": (75.2, 86.2)}).splitlines()
    assert r[0] == "gym-pybullet & 64.0 & 55.3--72.7 & 20.0 & 63.7 & \\textbf{20.0} \\\\"
    assert r[1] == "CrazyFlow & \\textbf{81.3} & 75.2--86.2 & \\textbf{46.6} & \\textbf{67.3} & 10.8 \\\\"
    assert r[3] == "IsaacLab, 20\\,M\\textsuperscript{a} & 60.1 & -- & 0.0 & 60.1 & 0.0 \\\\"


def test_the_main_text_block_is_retired():
    assert not hasattr(B, "BEGIN") and not hasattr(B, "MAIN")
    text = open(os.path.join(E.ROOT, "opendiscovery_ai", "main.tex"), encoding="utf-8").read()
    assert "V6_BALANCE_BEGIN" not in text and "tab:balance" not in text


def test_il20_row_from_column_c_and_never_bold():
    rec = {"cells": {f"C_{sc}": {"final": {"mean": v}} for sc, v in zip(E.SCEN, [99.6, 87.2, 100.0, 62.4, 0.2, 42.6, 0.0, 88.4])}}
    x = B.il20(rec)
    assert B.h1(x[0]) == "60.1" and x[1] == 0.0 and x[2:] == x[:2]
    r = B.rows({"cf": (81.3, 46.6, 67.3, 10.8)}, x).splitlines()
    assert r[1] == "\\midrule" and r[2] == "IsaacLab, 20\\,M\\textsuperscript{a} & 60.1 & 0.0 & 60.1 & 0.0 \\\\"


def test_il20_refuses_an_incomplete_column():
    rec = {"cells": {f"C_{sc}": {"final": {"mean": None}} for sc in E.SCEN}}
    with pytest.raises(SystemExit):
        B.il20(rec)
