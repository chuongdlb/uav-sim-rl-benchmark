import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_supp_per_seed as P  # noqa: E402


def test_blocks_have_sixteen_rows_and_the_recorded_values():
    B = P.blocks()
    assert set(B) == {"FINAL", "BEST"}
    for b in B.values():
        assert sum(1 for ln in b.splitlines() if ln.rstrip().endswith("\\\\")) == 16
    first = B["FINAL"].splitlines()[0]
    assert first.startswith("S1 waypoint") and "& PPO &" in first
    assert "100~100~100~100~100" in first          # gym-pybullet S1 PPO, every seed 100


def test_pas_is_the_fifth_column_and_every_pas_cell_is_filled():
    import emit_v6_tables as E
    assert P.SIMS == E.SIMS_ALL and not hasattr(P, "PAS_MARK")          # no note mark: every pas cell is filled
    rows = [ln for ln in P.blocks()["FINAL"].splitlines() if ln.rstrip().endswith("\\\\")]
    assert all(ln.count(" & ") == 6 for ln in rows)                      # label, algorithm, five stacks
    cells = [ln.rpartition(" \\\\")[0].split(" & ")[-1] for ln in rows]
    assert cells[0] == "0~100~100~100~0" and cells[1] == "0~0~0~0~0"     # S1: PPO, and TD3 (2026-10-21)
    assert cells[6] == "100~100~100~100~100" and cells[7] == "100~0~100~90~99"   # S4: both from the course-reward arms
    assert "--" not in cells
    assert cells[10] == "37~48~40~43~42" and cells[12] == "100~100~100~100~0"  # S6 completion, S7 task completion (r73g: resultsV4 task arm, pas S7 PPO seeds 1-5)


def test_paste_and_check_round_trip(tmp_path, monkeypatch):
    f = tmp_path / "supp.tex"
    f.write_text("a\n%% V6_PERSEED_FINAL_BEGIN x\nold\n%% V6_PERSEED_FINAL_END\n%% V6_PERSEED_BEST_BEGIN\n%% V6_PERSEED_BEST_END\n")
    monkeypatch.setattr(P, "SUPP", str(f))
    assert P.main(["--check"]) == 1
    assert P.main(["--paste"]) == 0
    assert P.main(["--check"]) == 0
