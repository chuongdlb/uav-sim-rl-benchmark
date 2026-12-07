"""emit_rubric_table: the main-text rubric table prints every factor the rubric figure drew, formatted by the figure's own column
definitions; --check catches a drifted cell, a stale block and a dropped factor."""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_rubric_table as E  # noqa: E402

R = json.load(open(E.RUBRIC, encoding="utf-8"))


def block(rows):
    return "x\n%% V6_RUBRIC_TABLE_BEGIN (generated)\n" + "\n".join(rows) + "\n%% V6_RUBRIC_TABLE_END\ny"


def test_rows_print_pairs_dashes_marks_and_lists():
    rows = E.rows(R)
    # M1 (the PI 2026-11-14): the IsaacLab PPO row is the shared-recipe control, 4 (1), with its own sample efficiency (build_se_il)
    assert "Learned of 8 (reliable) & 7 (3) & 6 (4) & 6 (5) & 4 (2) & 6 (4) \\\\" in rows
    # r76: the H3 sample efficiency (task-reward S5/S7/S8 ladder). ROTOR (2026-11-28): the rotor ladders, TD3 pending where a TD3 cell is
    # pending, no mark b (CrazyFlow is per rotor), the survival row a v3 range per stack (was '... 20.5\\textsuperscript{a}')
    assert "Sample efficiency & 0.37 & 0.59 & 0.43 & 0.17 & 0.60 \\\\" in rows      # 2026-11-29: PPO only, ProjectAirSim's 0.60 on 39 runs
    assert "Random-policy survival, steps & 20.1--25.9 & 20.1--24.8 & 19.2--24.4 & 20.9--23.0 & 18.8--24.0 \\\\" in rows
    # r97 (referee T5): the ratio and transitions-per-second rows are gone, both follow from the hours
    assert not any(r.startswith(("Ratio to the fastest", "Transitions per second")) for r in rows)
    assert "Separate simulator server & no & no & no & no & yes \\\\" in rows
    assert "\\quad ROS~1 &  &  & \\checkmark &  & \\checkmark \\\\" in rows


def test_check_passes_on_its_own_block_and_fails_on_a_drift():
    rows = E.rows(R)
    assert E.check(block(rows), R) == []
    assert E.check(block(rows).replace("7 (3) & 6 (4)", "7 (3) & 6 (3)"), R)
    R2 = copy.deepcopy(R)
    R2["factors"]["wallclock"]["values"]["cf|ppo"]["median_h"] = 5.0
    assert E.check(block(rows), R2)
    assert E.check("no block", R)


def test_a_factor_the_figure_drew_cannot_be_dropped(monkeypatch):
    assert E.dropped(R) == []
    monkeypatch.setattr(E, "ROWS", [r for r in E.ROWS if r[3] != ("se", "ppo")])
    assert ("se", "ppo") in E.dropped(R) and ("se", "td3") not in E.dropped(R)     # 2026-11-29: the rubric is PPO only, so the TD3 columns are omitted by design
    monkeypatch.setattr(E, "ROWS", [r for r in E.ROWS if not (r[2] == "grid" and r[3][0] == "sensing")])
    assert any(k[0].startswith("sensing.") for k in E.dropped(R))


def test_the_real_block_matches_rubric_json():
    assert E.main(["--check"]) == 0


# r46 (review 2026-11-01): hours print to two decimals, b marks CrazyFlow's interface-bound cells. r73g (H1): the count of five ("Attained
# of 5", factor coverage_aligned) is gone; the count of eight prints without the star and reads its own factor
def test_count_of_eight_is_the_only_count_and_reads_its_own_factor():
    rows = E.rows(R)
    assert not any(r.startswith("Learned of 5") for r in rows)                       # the removed row must not come back
    assert "coverage_aligned" not in R["factors"] and ("coverage_aligned", "ppo") not in E.EXTRA_COLS
    assert not any("$^{*}$" in r for r in rows)                                       # no star on the count of eight
    i8 = rows.index("Learned of 8 (reliable) & 7 (3) & 6 (4) & 6 (5) & 4 (2) & 6 (4) \\\\")
    assert sum(r.startswith("Learned of") for r in rows) == 1 and i8 == 1
    R2 = copy.deepcopy(R)
    R2["factors"]["coverage"]["values"]["gpb|ppo"] = [6, 2]
    assert E.check(block(rows), R2)                                   # a changed count of eight is drift
    del R2["factors"]["coverage"]
    assert "Learned of 8 (reliable) & -- & -- & -- & -- & -- \\\\" in E.rows(R2)    # a missing factor prints dashes, never a stale count


def test_hours_print_three_figures_and_the_figure_formatting_is_untouched():
    rows = E.rows(R)
    # 2026-11-29: the rubric is PPO only; walltime_rotor.json (gpb 1.77, cf 3.96, fm 0.726, IL-R 0.493, pas 2.60)
    assert any(r.startswith("Median operational hours per run & 1.77 & 3.96 & 0.726 & 0.493 & 2.60") for r in rows)
    col = [c for p in E.P.PANELS for g in p for c in g["cols"] if c.key == "wallclock.median_h"][0]
    assert col.fmt(0.2641) == "0.3"                                   # the retired figure's own one-decimal formatting is not changed


def test_mark_b_sits_on_crazyflow_cells_only():
    """ROTOR (2026-11-28): CrazyFlow is per rotor and IsaacLab is IL-R, so marks b (attitude interface) and c (script recipe) are gone;
    before, b sat on CrazyFlow's sample efficiency and survival cells only."""
    rows = E.rows(R)
    # r12: footnotes are lettered from a, so b and c now mark the two measured Deployment rows, and nothing else
    assert [r.split(" &")[0] for r in rows if "\\textsuperscript{b}" in r or "\\textsuperscript{c}" in r] == [
        "Obstacles in camera frames\\textsuperscript{b}", "IMU noise at rest\\textsuperscript{c}"]


def test_the_lever_row_names_the_collection_shape():
    """IsaacLab: library 100, collection shape 60 (reference against script recipe). Flightmare (r94 F): library '--', collection shape 20
    (16 x 512 against 4 x 2048 on S3 and S5, from the registered readout of fm-ppo-recipe); the rest were not run."""
    assert "\\quad library / shape, body wrench & -- & -- & -- / 20 & 100 / 60 & -- \\\\" in E.rows(R)


def test_the_ratio_and_throughput_rows_are_gone_and_not_reported_as_dropped():
    """r97 (referee T5, the PI 2026-11-23): both rows follow from the printed median hours. They are listed in OMITTED, so --check does
    not call them a dropped factor, and the rubric keeps the columns."""
    rows = E.rows(R)
    assert not any("Ratio to the fastest" in r or "Transitions per second" in r for r in rows)
    assert not any(r[3] in ("wallclock.ratio_to_fastest", "wallclock.steps_per_s") for r in E.ROWS)
    assert {("wallclock.ratio_to_fastest", "ppo"), ("wallclock.ratio_to_fastest", "td3"),
            ("wallclock.steps_per_s", "ppo"), ("wallclock.steps_per_s", "td3")} <= E.OMITTED
    assert E.dropped(R) == []
    assert any(r.startswith("Median operational hours per run &") for r in rows)       # the hours stay
    assert "ratio_to_fastest" in R["factors"]["wallclock"]["values"]["cf|ppo"]            # rubric.json is unchanged by the row removal


def test_coverage_row_follows_the_blind_floor_rule():
    """r97 (referee T1): CrazyFlow 8 -> 7 (S6 mean 46.6 against a floor of 43), Flightmare 7 -> 6 (S5 mean 34.2 against 38); the
    reliable counts do not move. ROTOR (2026-11-28): CrazyFlow per rotor 6 (4) (S6 mean 45.6 against a floor of 44; S1 no seed at 50),
    IL-R 4 (2) (S5 mean 43.8 against 37)."""
    rows = E.rows(R)
    assert "Learned of 8 (reliable) & 7 (3) & 6 (4) & 6 (5) & 4 (2) & 6 (4) \\\\" in rows


def test_sig3_rounds_half_up_to_three_figures():
    assert [E.sig3(v) for v in (0.2641, 2.325, 21.466, 0.744, 32.1985, 5.8399)] == ["0.264", "2.33", "21.5", "0.744", "32.2", "5.84"]


# r64: the sensor rows follow the sensor check (refctrl PREREG section 9, Amendment 3)
S = E.sensor_records()


def test_sensor_rows_print_the_reading_and_the_two_measured_rows():
    rows = E.rows(R, S)
    assert "\\multicolumn{6}{@{}l}{Sensors read as pinned} \\\\" in rows
    assert "\\quad segmentation & \\checkmark &  & \\checkmark & \\checkmark & \\checkmark \\\\" in rows
    assert not any(r.startswith("Sensing, capability") for r in rows)
    assert E.sensor_disagreements(R, S) == []
    # r94 F (2026-11-24): the usable-model grid is gone; two measured rows follow the sensors (sensor step 0, IMU step 1)
    assert not any("Usable sensor-error models" in r or "LiDAR drift" in r or "IMU noise and bias" in r for r in rows)
    assert not any(r[1] == "noise" for r in E.ROWS)
    i = rows.index("\\quad LiDAR, IMU &  &  &  & \\checkmark & \\checkmark \\\\")
    assert rows[i + 1] == "Obstacles in camera frames\\textsuperscript{b} & \\checkmark &  & -- &  &  \\\\"
    assert rows[i + 2] == "IMU noise at rest\\textsuperscript{c} &  &  &  & none & MEMS level \\\\"


def test_saturated_and_unchanged_models_are_not_usable():
    assert E.usable(S["il"]["sensors"]["rgb"]["noise"]) is False          # the ISP changed the frame but saturated it
    assert E.usable(S["il"]["sensors"]["lidar"]["noise"]) is True
    assert E.usable(S["pas"]["sensors"]["rgb"]["noise"]) is False         # left the frame unchanged
    assert E.usable(S["pas"]["sensors"]["imu"]["noise"]) is True
    n = copy.deepcopy(S["il"]["sensors"]["rgb"]["noise"])
    n["noise_on_frame_values"]["min"] = 10
    assert E.usable(n) is True


def test_check_refuses_when_the_sensor_row_and_the_check_disagree():
    rows = E.rows(R, S)
    S2 = copy.deepcopy(S)
    S2["cf"]["sensors"]["depth"]["status"] = "fails"                       # marked present but did not read
    assert any("cf depth" in b for b in E.check(block(rows), R, S2))
    S2 = copy.deepcopy(S)
    S2["cf"]["sensors"]["segmentation"]["status"] = "runs"                 # marked absent but read
    assert any("cf segmentation" in b for b in E.check(block(rows), R, S2))
    R2 = copy.deepcopy(R)
    R2["factors"]["sensing"]["values"]["fm"]["event camera"] = True        # an item the check never read
    assert any("fm event camera" in b for b in E.check(block(rows), R2, S))
    S2 = copy.deepcopy(S)
    del S2["gpb"]                                                          # no record: a dash, and --check refuses
    assert E.noise_labels(S2, "gpb") is None
    assert E.noise_items(S2)[0][1][0] == "--" or all(c[0] == "--" for _, c in E.noise_items(S2))
    assert any("gpb: no sensor-check record" in b for b in E.check(block(rows), R, S2))


def test_a_usable_model_needs_a_word_and_a_word_needs_a_usable_model():
    rows = E.rows(R, S)
    S2 = copy.deepcopy(S)
    S2["gpb"]["sensors"]["rgb"]["noise"] = {"state": "model_offered_and_changes_frame"}
    assert any("gpb rgb" in b for b in E.check(block(rows), R, S2))
    assert "UNNAMED rgb" in E.noise_labels(S2, "gpb")
    S2 = copy.deepcopy(S)
    S2["pas"]["sensors"]["imu"]["noise"]["state"] = "offered_but_leaves_frame_unchanged"
    bad = E.check(block(rows), R, S2)
    assert any("pas imu: NOISE_WORDS names" in b for b in bad)
    # (r94 F: the usable-model row is no longer printed in the main table, so there is no stale row to differ from)


# r67t5 (the PI: the comma lists wrapped to three or four lines): checklists are checkmark grids
def row_of(rows, label):
    return next(r for r in rows if r.startswith("\\quad " + label + " &"))


def test_true_false_none_print_checkmark_empty_and_dash():
    R2 = copy.deepcopy(R)
    R2["factors"]["completeness"]["values"]["gpb"]["ground effect"] = True
    R2["factors"]["completeness"]["values"]["cf"]["ground effect"] = None
    cells = lambda r: [c.strip() for c in r[:-3].split("&")[1:]]  # noqa: E731
    c = cells(row_of(E.rows(R2, S), "ground effect"))
    assert c[0] == "\\checkmark" and c[1] == "--" and c[2] == ""                  # gpb True, cf None, fm False
    del R2["factors"]["completeness"]["values"]["pas"]                          # a stack with no record at all
    assert cells(row_of(E.rows(R2, S), "ground effect"))[4] == "--"


def test_identical_consecutive_items_merge_and_different_ones_do_not():
    rows = E.rows(R, S)
    assert any(r.startswith("\\quad drag, gyroscopic torque &") for r in rows)           # same five cells in the data
    assert any(r.startswith("\\quad RGB, depth &") for r in rows)
    assert not any(r.startswith("\\quad motor lag,") for r in rows)               # motor lag and rotor dynamics differ on IsaacLab
    R2 = copy.deepcopy(R)
    R2["factors"]["completeness"]["values"]["il"]["gyroscopic (propeller)"] = True   # drag and gyroscopic now differ
    rows2 = E.rows(R2, S)
    assert any(r.startswith("\\quad drag &") for r in rows2) and any(r.startswith("\\quad gyroscopic torque &") for r in rows2)
    assert E.check(block(rows), R2, S)                                              # and the old block is drift


def test_a_merged_item_is_still_printed_and_a_missing_item_fails(monkeypatch):
    assert E.unprinted(R, S) == []
    real = E.rows
    monkeypatch.setattr(E, "rows", lambda R_, S_=None: [r for r in real(R_, S_) if not r.startswith("\\quad ROS~2")])
    assert any("ROS~2" in b for b in E.unprinted(R, S))
    assert any("ROS~2" in b for b in E.check(block(E.rows(R, S)), R, S))
    monkeypatch.undo()
    monkeypatch.setattr(E, "ROWS", [r for r in E.ROWS if not (r[2] == "grid" and r[3][0] == "hardware_path")])
    assert any(k[0].startswith("hardware_path.") for k in E.dropped(R))


def test_command_level_prints_short_and_an_unmapped_one_is_refused():
    rows = E.rows(R, S)
    # ROTOR: CrazyFlow and IsaacLab command rotors (was '& attitude &' and '& body wrench &')
    assert "Command level & motor speed & rotor thrust & rotor thrust & rotor thrust, mixed & rotor thrust \\\\" in rows
    R2 = copy.deepcopy(R)
    R2["factors"]["hardware_path"]["values"]["fm"]["command level"] = "wheel speeds"
    assert any("wheel speeds" in b and "CMD_SHORT" in b for b in E.check(block(E.rows(R2, S)), R2, S))
    assert any("UNMAPPED wheel speeds" in r for r in E.rows(R2, S))


def test_the_camera_row_prints_a_checkmark_blank_or_dash_from_the_record():
    """flag: True -> checkmark, False -> blank, None (no frame through the harness env) -> '--'; a stack without a value prints '--'."""
    assert [E.measured_cell("flag", v, "imaged") for v in (R["factors"]["camera_obstacles"]["values"][k] for k in E.STACKS)] == \
        ["\\checkmark", "", "--", "", ""]
    R2 = copy.deepcopy(R)
    R2["factors"]["camera_obstacles"]["values"]["cf"]["imaged"] = True               # a drift in rubric.json shows in the block
    assert E.check(block(E.rows(R, S)), R2, S)
    assert E.measured_cell("flag", None, "imaged") == "--"


def test_the_imu_row_prints_the_word_the_record_gives_and_refuses_an_unmapped_one():
    assert [E.measured_cell("text", R["factors"]["imu_noise"]["values"][k], "label") for k in E.STACKS] == ["", "", "", "none", "MEMS level"]
    assert E.IMU_WORDS["no IMU"] == ""                                               # a release with no IMU prints blank, as an absent item does
    R2 = copy.deepcopy(R)
    R2["factors"]["imu_noise"]["values"]["il"]["label"] = "noisy"
    try:
        E.rows(R2, S)
        assert False, "must refuse"
    except ValueError as e:
        assert "UNMAPPED imu word" in str(e)
    R3 = copy.deepcopy(R)
    R3["factors"]["imu_noise"]["values"]["pas"]["label"] = "none"
    assert E.check(block(E.rows(R, S)), R3, S)                                        # rubric.json says none, the block says MEMS level


def test_the_block_in_main_tex_is_exactly_what_rubric_json_prints_and_a_paste_is_a_no_op(tmp_path):
    text = open(E.MAIN, encoding="utf-8").read()
    p = tmp_path / "main.tex"
    p.write_text(text, encoding="utf-8")
    assert E.main(["--paste", "--main", str(p)]) == 0
    assert p.read_text(encoding="utf-8") == text


def test_the_usable_model_rule_follows_the_records_though_the_main_table_no_longer_prints_it():
    """The supplement's sensor table reads this rule (emit_sensor_table); the main rubric table dropped the row (r94 F)."""
    items = dict(E.noise_items(S))
    assert items["LiDAR drift"] == ["", "", "", "\\checkmark", ""]
    S2 = copy.deepcopy(S)
    S2["il"]["sensors"]["lidar"]["noise_on_frame_values"] = {}
    S2["il"]["sensors"]["lidar"]["noise"]["noise_on_frame_values"] = {"min": 251, "max": 255}   # saturated: no longer usable
    assert E.usable(S2["il"]["sensors"]["lidar"]["noise"]) is False
    assert any("il lidar: NOISE_WORDS names" in b for b in E.check(block(E.rows(R, S)), R, S2))      # NOISE_WORDS names a model no longer usable
    S3 = copy.deepcopy(S2)
    S3["pas"]["sensors"]["imu"]["noise"]["state"] = "offered_but_leaves_frame_unchanged"
    assert E.noise_items(S3) == [("none", ["none"] * 5)]


def test_an_all_absent_item_is_omitted_and_comes_back_when_true_or_none():
    rows = E.rows(R, S)
    for w in ("ground effect", "event camera"):                                        # False on every stack, never None
        assert not any(r.startswith("\\quad " + w + " &") for r in rows)
    assert E.unprinted(R, S) == []                                                    # deliberate omission is not a drop
    R2 = copy.deepcopy(R)
    R2["factors"]["completeness"]["values"]["gpb"]["ground effect"] = True
    assert row_of(E.rows(R2, S), "ground effect").split("&")[1].strip() == "\\checkmark"   # printed once it is True on one stack
    R3 = copy.deepcopy(R)
    R3["factors"]["completeness"]["values"]["il"]["ground effect"] = None
    assert row_of(E.rows(R3, S), "ground effect").split("&")[4].strip() == "--"     # and once it is None on one stack
    real = E.rows                                                                     # a reappearing item with no row fails
    import pytest
    mp = pytest.MonkeyPatch()
    mp.setattr(E, "rows", lambda R_, S_=None: [r for r in real(R_, S_) if not r.startswith("\\quad ground effect")])
    assert any("ground effect" in b for b in E.unprinted(R2, S))
    mp.undo()


# r90 (the PI 2026-11-14): contact leaves the main text, so the main rubric table prints neither the contact share nor the contact-rule
# lever; both stay omitted on purpose (OMITTED), and the supplement keeps them
def test_contact_rows_are_omitted_from_the_main_table():
    rows = E.rows(R)
    assert not any(r.startswith("Contact share") or r.startswith("\\quad contact rule") for r in rows)
    assert {("contact_share", "ppo"), ("contact_share", "td3"), ("protocol_sensitivity.contact", "ppo"),
            ("protocol_sensitivity.contact", "td3")} <= E.OMITTED
    assert any(r.startswith("\\quad checkpoint rule") for r in rows) and any(r.startswith("\\quad evaluation redraw") for r in rows)


def test_the_contract_rows_round_in_the_builder_and_rubric_json_keeps_the_exact_values():
    """the PI 2026-11-28: no immaterial per-stack precision in main. Thrust and angular-acceleration error print '<0.1' below 0.1, else one
    decimal; the rotor time constant prints two significant figures. rubric.json (and the supplement) keep the exact values."""
    rows = E.rows(R)
    assert "Thrust error, \\% of weight & $<$0.1 & $<$0.1 & $<$0.1 & $<$0.1 & $<$0.1 \\\\" in rows
    assert "Angular accel. error, \\% & 2.8 & 1.5 & $<$0.1 & 3.7 & 0.1 \\\\" in rows
    assert "Command lag, measured, s & 0.066 & 0.058 & 0.067 & 0.065 & -- \\\\" in rows
    cm = R["factors"]["contract_match"]["values"]
    assert [cm[s]["thrust_pct"] for s in E.STACKS] == [0.0, 0.0012, 0.0503, 0.0147, 0.0338]
    assert [cm[s]["angacc_pct"] for s in E.STACKS] == [2.833, 1.475, 0.055, 3.685, 0.138]
    assert [cm[s]["tau_s"] for s in ("gpb", "cf", "fm", "il")] == [0.0662, 0.0583, 0.0666, 0.0649]
    assert E.below_or_1dp(0.099) == "$<$0.1" and E.below_or_1dp(0.1) == "0.1" and E.below_or_1dp(0.15) == "0.2"
    assert E.sig2(0.0665) == "0.067" and E.sig2(0.0535) == "0.054"
