import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_supp_library as P  # noqa: E402


def test_fisher_matches_the_recorded_post_hoc_values():
    assert round(P.fisher_two_sided(5, 0), 3) == 0.008
    assert round(P.fisher_two_sided(5, 1), 3) == 0.048
    assert P.fisher_two_sided(3, 3) == 1.0


def test_blocks_carry_the_recorded_values():
    B = P.blocks()
    s2 = [ln for ln in B["LIBRARY"].splitlines() if ln.startswith(r"\makecell[l]{S2 random waypoint")][0]
    assert "60.0$\\pm$" in s2 and "34.6$\\pm$" in s2
    rows = {ln.split("&")[0].strip(): [x.strip(" \\") for x in ln.split("&")[1:]] for ln in B["LIBBASIN"].splitlines()}
    # r73g: the 45 default runs of S5/S7/S8 are the task-reward retrain and all survive (before: skrl 20/3/17, rl-games 19/5/16, RSL-RL 1/0/39)
    assert rows["skrl"] == ["10", "3", "27", "0"] and rows["rl-games"] == ["9", "5", "26", "1"]
    assert rows["RSL-RL"] == ["0", "0", "40", "5"]
    assert "p=0.008" in B["LIBP"] and "p=0.048" in B["LIBP"] and "not pre-registered" in B["LIBP"]


def test_task_scenarios_carry_the_task_arm_values_and_the_completion_label():
    L = {ln.split("&")[0].strip(): ln for ln in P.blocks()["LIBRARY"].splitlines() if ln.startswith(r"\makecell[l]")}
    s5 = [v for k, v in L.items() if k.startswith(r"\makecell[l]{S5 obstacles")][0]
    s8 = [v for k, v in L.items() if k.startswith(r"\makecell[l]{S8 pursuit")][0]
    assert r"(completion\%)" in s5 and "22.6$\\pm$7.4\\\\29.6$\\pm$5.9" in s5       # RSL-RL final / best
    assert "61.8$\\pm$15.8\\\\67.0$\\pm$15.6" in s8 and "32.8$\\pm$30.2\\\\31.8$\\pm$32.7" in s8   # RSL-RL and SB3


def test_paste_and_check_round_trip(tmp_path, monkeypatch):
    f = tmp_path / "supp.tex"
    f.write_text("".join(f"%% V6_{k}_BEGIN\nold\n%% V6_{k}_END\n" for k in P.ACTIVE))   # r14: only LIBRARY is a supplement block
    monkeypatch.setattr(P, "SUPP", str(f))
    assert P.main(["--check"]) == 1
    assert P.main(["--paste"]) == 0
    assert P.main(["--check"]) == 0
