#!/usr/bin/env python3
"""Emit the body rows of the main text's rubric table (tab:rubric) from tables/rubric.json (chart review F7, 2026-11-01): the rubric
figure becomes a table with the stacks as columns and the factors as rows.

    .venv/bin/python analysis/emit_rubric_table.py            # print the rows
    .venv/bin/python analysis/emit_rubric_table.py --check    # diff of the block in main.tex; exit 1 on drift or a dropped factor
    .venv/bin/python analysis/emit_rubric_table.py --paste    # rewrite the block in opendiscovery_ai/main.tex

Block between `%% V6_RUBRIC_TABLE_BEGIN` and `%% V6_RUBRIC_TABLE_END`. Every printed value is formatted by the column definitions of
experiments/plot_v6_rubric.py (PANELS: the formatting the rubric figure used, imported, not copied), so the table prints what the
figure printed, with three additions made here (r46, after the 2026-11-01 review): the row "Attained of 5" (factor coverage_aligned,
the five scenarios the main text does not flag; EXTRA_COLS), operational hours printed to three significant figures (FMT; audit r46 F2: at two decimals IsaacLab PPO's 0.2641 h printed 0.26
and 2.33 / 0.26 gave 9.0, not the printed 8.8; r97: the ratio and transitions-per-second rows themselves left the table, referee T5,
because both follow from the printed hours), and the raised b on CrazyFlow's sample efficiency and random-policy survival, read at its attitude-setpoint
interface (CELL_NOTE; before a pair cell, so it marks both halves, after a single value). Where a factor has both algorithms the cell reads "PPO / TD3"; "--" is not run or not measured (both halves "--"
print one "--"); a yes/no factor prints yes or no; a checklist is a grid (r67t5, the PI: the comma lists wrapped to three or four lines): a sub-heading row, then one row per item with
\\checkmark where present, an empty cell where absent and "--" where not measured, consecutive items with identical cells merged into one row
(labels joined by ", "); the command level prints a short form (CMD_SHORT). ProjectAirSim's
random-policy survival carries the raised a (worst of S1-S3 only), as in the figure.

--check also refuses when a factor, item or algorithm the figure drew (plot_v6_rubric.active_panels) has no row here, so no part
of the rubric can be dropped silently.

r64: the sensor row is checked against the sensor check's records (analysis/inputs/refctrl/sensors/data/<stack>/<stack>.json): "Sensors read
as pinned" prints rubric.json's sensing items and --check (and --paste) refuse unless the check read every item marked present and
recorded every item marked absent as not offered.

r94 step F (2026-11-24): the row "Usable sensor-error models" is gone from the table (its rule, usable and NOISE_WORDS, stays here: the supplement's
sensor table, refctrl/sensors/emit_sensor_table.py, reads it); the Deployment block prints two measured rows instead, "Obstacles in
camera frames" (factor camera_obstacles, sensor step 0: a checkmark where depth and RGB both image an S5 obstacle in the harness environment,
blank where neither does, "--" where the stack returns no frame, i.e. Flightmare) and "IMU noise at rest" (factor imu_noise, IMU step 1:
"none", "MEMS level", blank where the release offers no IMU). Both are computed from the records by rubric_v6.py, never typed here.
"""
import argparse
import copy
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def repo_root():
    d = HERE
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import plot_v6_rubric as P  # noqa: E402  (the factor columns and their formatting)

MAIN = os.path.join(ROOT, "opendiscovery_ai", "main.tex")
RUBRIC = os.path.join(ROOT, "analysis", "inputs", "tables", "rubric.json")
BLOCK_RE = re.compile(r"(%% V6_RUBRIC_TABLE_BEGIN[^\n]*\n)(.*?)(%% V6_RUBRIC_TABLE_END)", re.S)
STACKS = P.STACKS
DASH = "--"
PENDING = "\\textit{pending}"

COMPLETE_WORDS = {"motor lag": "motor lag", "rotor dynamics": "rotor dynamics", "drag": "drag",
                  "gyroscopic (propeller)": "gyroscopic torque", "ground effect": "ground effect", "contact physics": "contact"}
SENSING_WORDS = {"RGB": "RGB", "depth": "depth", "segmentation": "segmentation", "LiDAR": "LiDAR", "IMU": "IMU",
                 "event camera": "event camera"}
# r64 (the PI "ok r64", 2026-11-05): the sensor check of analysis/inputs/refctrl/sensors (PREREG section 9 and Amendment 3).
# The sensor row keeps its documentation-sourced items from rubric.json, and --check refuses unless every item marked present
# returned a reading in the check and every item marked absent was recorded as not offered (the event camera, which the check
# did not read, must be absent on every stack). The sensor-error row reads the check's records: a model is usable when switching
# it on changed the reading and the changed reading is not saturated (an 8-bit frame whose every value is at least SATURATED,
# as IsaacLab's camera ISP gave at its defaults, or at most 255 - SATURATED). Every usable model needs a word in NOISE_WORDS, or --check refuses.
SENSOR_DATA = os.path.join(ROOT, "analysis", "inputs", "refctrl", "sensors", "data")
SENSOR_KEYS = {"RGB": "rgb", "depth": "depth", "segmentation": "segmentation", "LiDAR": "lidar", "IMU": "imu"}
NOISE_WORDS = {("il", "lidar"): "LiDAR drift", ("pas", "imu"): "IMU noise and bias"}
SATURATED = 250
HARDWARE_WORDS = {"ROS 1": "ROS~1", "ROS 2": "ROS~2", "autopilot firmware in the loop (SITL)": "SITL",
                  "autopilot firmware in the loop (HITL)": "HITL"}
# r67t5: the command level prints short; a value of rubric.json's hardware_path "command level" with no entry here is refused by --check
CMD_KEY = "hardware_path.command level"
CMD_SHORT = {"motor speeds": "motor speed", "attitude setpoints": "attitude", "rotor thrusts": "rotor thrust",
             "body thrust and torque": "body wrench",
             # ROTOR (restructure 2026-11-28, E8): IL-R commands four rotor thrusts that the interface mixes into the body wrench
             "rotor thrusts, mixed to body thrust and torque": "rotor thrust, mixed"}
CHECK = "\\checkmark"
IMU_WORDS = {"no IMU": "", "none": "none", "MEMS level": "MEMS level"}     # the release offers no IMU: blank, as for an absent item

# (block, label, kind, spec): kind pair = (key) with PPO and TD3; one = (key, algo or None); grid = (factor, words), a sub-heading row
# and one row per item (merged when identical); flag = (factor, field) a checkmark / blank / "--" per stack from a measured record;
# text = (factor, field) a word per stack (IMU_WORDS); head = a spanning sub-heading row
ROWS = [
    ("Outcomes", "Learned of 8 (reliable)", "one", ("coverage", "ppo")),
    ("Outcomes", "Sample efficiency", "one", ("se", "ppo")),
    ("Cost", "Median operational hours per run", "one", ("wallclock.median_h", "ppo")),
    ("Trust", "Training repeats bit for bit", "one", ("reproducibility.train_deterministic", "ppo")),
    ("Trust", "Evaluation repeats, observed", "one", ("reproducibility.eval_deterministic", "ppo")),
    ("Trust", "Random-policy survival, steps", "one", ("forgiveness.steps", None)),
    ("Trust", "Largest change of a five-seed cell mean, points", "head", None),
    ("Trust", "\\quad checkpoint rule", "one", ("protocol_sensitivity.checkpoint", "ppo")),
    ("Trust", "\\quad evaluation redraw", "one", ("protocol_sensitivity.redraw", "ppo")),
    ("Trust", "\\quad library / shape, body wrench", "one", ("protocol_sensitivity.library_recipe", None)),
    ("Modeled physics", "Terms modeled, as run", "grid", ("completeness", COMPLETE_WORDS)),
    ("Modeled physics", "Thrust error, \\% of weight", "one", ("contract_match.thrust_pct", None)),
    ("Modeled physics", "Angular accel. error, \\%", "one", ("contract_match.angacc_pct", None)),
    ("Modeled physics", "Command lag, measured, s", "one", ("contract_match.tau_s", None)),
    ("Deployment", "Command level", "one", ("hardware_path.command level", None)),
    ("Deployment", "Sensors read as pinned", "grid", ("sensing", SENSING_WORDS)),
    ("Deployment", "Obstacles in camera frames\\textsuperscript{b}", "flag", ("camera_obstacles", "imaged")),
    ("Deployment", "IMU noise at rest\\textsuperscript{c}", "text", ("imu_noise", "label")),
    ("Deployment", "Flight-software routes", "grid", ("hardware_path", HARDWARE_WORDS)),
    ("Deployment", "Training device", "one", ("requirements.training device in the benchmark", None)),
    ("Deployment", "Separate simulator server", "one", ("requirements.separate simulator server process", None)),
]


# Columns the table prints that the retired rubric figure never drew (the figure is not rewritten)
EXTRA_COLS = {}   # r73g: the "Attained of 5" column (coverage_aligned) is gone (H1)
def sig3(v):
    """Three significant figures, rounding half up as plot_v6_rubric.rnd does (0.2641 -> 0.264, 2.325 -> 2.33, 21.466 -> 21.5)."""
    import math
    return P.rnd(v, max(0, 2 - int(math.floor(math.log10(abs(v)))))) if v else "0"


# Printing that differs from the figure: hours to three significant figures (the figure printed one decimal: IsaacLab PPO 0.3)
def lever_1dp(v):
    """r12 (review r11): the lever rows print one decimal, as Table S35 does (19.8, not 20)."""
    from decimal import Decimal, ROUND_HALF_UP
    return format((Decimal(repr(float(v))) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP), "f")


FMT = {"wallclock.median_h": sig3, "protocol_sensitivity.checkpoint": lever_1dp, "protocol_sensitivity.redraw": lever_1dp}
# Raised marks on whole cells, explained in the caption: b = read at CrazyFlow's attitude-setpoint interface
# r71: c marks IsaacLab's attained count, explained in the caption; M1 (the PI 2026-11-14): the caption gives the count under IsaacLab's
# script recipe, 3 (0), beside the shared-recipe count of the matrix (pinned in check_prose_v6_rubric.se_caption_fragments)
# ROTOR (restructure 2026-11-28, E8/E10): b (CrazyFlow read at its attitude-setpoint interface) and c (IsaacLab's count under its script
# recipe) no longer mark a cell: the CrazyFlow row is commanded per rotor and IsaacLab's row is IL-R; the script-recipe count is a wrench-row
# (RQ2) note now. d is kept.
CELL_NOTE = {("reproducibility.train_deterministic", "il"): "a"}   # r12: footnotes lettered from a (journal rule)   # r77 (the PI 2026-11-13): IsaacLab PPO, same GPU and thread count


def columns():
    """{(key, algo): Col} of every column the rubric figure defines (all panels, active or not), plus EXTRA_COLS, with FMT applied."""
    out = {}
    for panel in P.PANELS:
        for g in panel:
            for c in g["cols"]:
                out[(c.key, c.algo)] = c
    out.update(EXTRA_COLS)
    for (k, a), c in list(out.items()):
        if k in FMT:
            c = copy.copy(c)
            c.fmt = FMT[k]
            out[(k, a)] = c
    return out


def tex_text(s):
    s = s.replace("%", "\\%")
    return re.sub(r"(\d)x$", r"\1$\\times$", s)


def _half_up(v, q):
    from decimal import Decimal, ROUND_HALF_UP
    return format(Decimal(repr(v)).quantize(Decimal(q), rounding=ROUND_HALF_UP), "f")


def below_or_1dp(v):
    """the PI 2026-11-28 (no immaterial precision in main): '<0.1' below 0.1, else one decimal, half up."""
    return "$<$0.1" if v < 0.1 else _half_up(v, "0.1")


def sig2(v):
    """Two significant figures, half up (0.0662 -> 0.066)."""
    import math
    if not v:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    return _half_up(v, "1e%d" % (e - 1)) if e - 1 < 0 else _half_up(v, "1")


# the PI 2026-11-28: the main-text table rounds these three contract rows in the builder; rubric.json and the supplement keep the exact values
MAIN_ROUND = {"contract_match.thrust_pct": below_or_1dp, "contract_match.angacc_pct": below_or_1dp, "contract_match.tau_s": sig2}


def one_cell(R, col, sim):
    v = P.raw(R, col, sim)
    if v is None:
        return DASH
    fv = R["factors"].get("forgiveness", {}).get("values", {}).get(sim) if col.key == "forgiveness.steps" else None
    if fv and "lo" in fv and "hi" in fv:          # ROTOR (E7): the cell holds the range of the eight scenario means
        return f"{P.rnd(fv['lo'], 1)}--{P.rnd(fv['hi'], 1)}"
    if col.kind == "glyph":
        return "yes" if v else "no"
    if col.key == CMD_KEY:
        return CMD_SHORT.get(v, f"UNMAPPED {v}")
    s = MAIN_ROUND[col.key](float(v)) if col.key in MAIN_ROUND else tex_text(col.fmt(v))
    if col.note and col.note(sim):
        s += f"\\textsuperscript{{{col.note(sim)}}}"
    return s


def item_cell(R, factor, item, sim):
    """One cell of a checklist grid: the checkmark where the item is present, empty where absent, "--" where not measured."""
    f = R["factors"].get(factor)
    v = f["values"].get(sim) if f else None
    x = None if v is None else v.get(item)
    return DASH if x is None else (CHECK if x else "")


def grid_items(R, spec):
    """[(word, [five cells])] of every item of a grid row, before merging and before the omission of all-absent items."""
    return [(w, [item_cell(R, spec[0], item, sim) for sim in STACKS]) for item, w in spec[1].items()]


def all_absent(cells):
    """False on every stack and never None: the item is deliberately not printed (r67t5, the PI: a blank row says nothing). One
    None, or one True, brings the row back."""
    return all(c == "" for c in cells)


def grid_rows(label, items):
    """items = [(word, [five cells])]: the sub-heading row, then one row per item, consecutive items with identical cells merged
    (labels joined by ", ")."""
    out = [f"\\multicolumn{{6}}{{@{{}}l}}{{{label}}} \\\\"]
    merged = []
    for word, cells in items:
        if merged and merged[-1][1] == cells:
            merged[-1][0].append(word)
        else:
            merged.append(([word], cells))
    for words, cells in merged:
        out.append("\\quad " + ", ".join(words) + " & " + " & ".join(cells) + " \\\\")
    return out


def sensor_records(root=None):
    """{stack: record} of the sensor check; a stack without a record is absent."""
    root = root or SENSOR_DATA
    out = {}
    for sim in STACKS:
        p = os.path.join(root, sim, f"{sim}.json")
        if os.path.exists(p):
            out[sim] = json.load(open(p, encoding="utf-8"))
    return out


def saturated(noise):
    """An 8-bit frame clipped at either end: every value at least SATURATED, or every value at most 255 - SATURATED."""
    v = noise.get("noise_on_frame_values")
    return bool(v) and (v.get("min", 0) >= SATURATED or v.get("max", 255) <= 255 - SATURATED)


def usable(noise):
    """A sensor-error model that changed the reading and left it unsaturated. Only the sensor's own noise block counts; nested
    blocks such as IsaacLab's generic observation noise on the IMU tensor are not read."""
    return noise.get("state") == "model_offered_and_changes_frame" and not saturated(noise)


def usable_models(rec):
    return [k for k in SENSOR_KEYS.values() if usable(rec["sensors"][k]["noise"])]


def noise_labels(S, sim):
    """The words of the usable sensor-error models of one stack, or None when the stack has no record."""
    if sim not in S:
        return None
    return [NOISE_WORDS.get((sim, k), f"UNNAMED {k}") for k in usable_models(S[sim])]


def noise_items(S):
    """[(word, cells)] of the usable-model grid, from the records: a row per model any stack has, in the order of first appearance;
    a stack without a record prints "--"; with no usable model on any stack, one row "none"."""
    per = {sim: noise_labels(S, sim) for sim in STACKS}
    words = []
    for sim in STACKS:
        for w in per[sim] or []:
            if w not in words:
                words.append(w)
    if not words:
        return [("none", [DASH if per[sim] is None else "none" for sim in STACKS])]
    return [(w, [DASH if per[sim] is None else (CHECK if w in per[sim] else "") for sim in STACKS]) for w in words]


def command_disagreements(R):
    """Values of the hardware_path "command level" with no short form in CMD_SHORT."""
    f = R["factors"].get("hardware_path", {}).get("values", {})
    return [f"{sim}: command level '{(f.get(sim) or {}).get('command level')}' has no short form in CMD_SHORT" for sim in STACKS
            if (f.get(sim) or {}).get("command level") not in CMD_SHORT and (f.get(sim) or {}).get("command level") is not None]


def sensor_disagreements(R, S):
    """Where the sensor row (rubric.json) and the sensor check disagree, or a usable model has no word (the supplement's sensor table, emit_sensor_table, reads that rule)."""
    bad = []
    f = R["factors"].get("sensing", {}).get("values", {})
    for sim in STACKS:
        if sim not in S:
            bad.append(f"{sim}: no sensor-check record")
            continue
        v = f.get(sim) or {}
        for item in SENSING_WORDS:
            k = SENSOR_KEYS.get(item)
            if k is None:
                if v.get(item):
                    bad.append(f"{sim} {item}: marked present, but the sensor check did not read it")
                continue
            status = S[sim]["sensors"][k]["status"]
            if v.get(item) is True and status != "runs":
                bad.append(f"{sim} {item}: marked present, sensor check status {status}")
            if v.get(item) is not True and status != "not_offered":
                bad.append(f"{sim} {item}: marked absent, sensor check status {status}")
        for k in usable_models(S[sim]):
            if (sim, k) not in NOISE_WORDS:
                bad.append(f"{sim} {k}: a usable sensor-error model with no word in NOISE_WORDS")
    for (sim, k) in NOISE_WORDS:
        if sim in S and k not in usable_models(S[sim]):
            bad.append(f"{sim} {k}: NOISE_WORDS names a model the sensor check does not count as usable")
    return bad


def measured_cell(kind, v, field):
    """One cell of a measured row: a flag prints a checkmark (True), blank (False) or "--" (None, not read); a text prints its word
    (IMU_WORDS), "--" when the stack has no value, and refuses a word the table has no print for."""
    if v is None:
        return DASH
    x = v.get(field)
    if kind == "flag":
        return DASH if x is None else (CHECK if x else "")
    if x is None:
        return DASH
    if x not in IMU_WORDS:
        raise ValueError(f"UNMAPPED imu word {x!r}")
    return IMU_WORDS[x]


def rows(R, S=None):
    S = sensor_records() if S is None else S
    cols = columns()
    out, block = [], None
    for b, label, kind, spec in ROWS:
        if b != block:
            out.append(("" if block is None else "\\addlinespace[3pt]\n") + f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{b}}}}} \\\\")
            block = b
        if kind == "head":
            out.append(f"\\multicolumn{{6}}{{@{{}}l}}{{{label}}} \\\\")
            continue
        if kind == "grid":
            out += grid_rows(label, [(w, c) for w, c in grid_items(R, spec) if not all_absent(c)])
            continue
        if kind in ("flag", "text"):
            factor, field = spec
            vals = R["factors"][factor]["values"]
            cells = [measured_cell(kind, vals.get(sim), field) for sim in STACKS]
            out.append(f"{label} & " + " & ".join(cells) + " \\\\")
            continue
        cells = []
        for sim in STACKS:
            if kind == "pair":
                a, t = (one_cell(R, cols[(spec, al)], sim) for al in ("ppo", "td3"))
                # ROTOR (decision b): a TD3 half whose rotor cells are pending prints the marker, never a dash
                if f"{sim}|td3" in (R.get("rotor") or {}).get("pending", []):
                    t = PENDING
                cells.append(DASH if a == t == DASH else f"{a} / {t}")
            elif kind == "one":
                cells.append(one_cell(R, cols[spec], sim))
            key = spec if kind == "pair" else (spec[0] if spec else kind)
            if (key, sim) in CELL_NOTE and cells[-1] != DASH:
                mark = f"$^{{{CELL_NOTE[(key, sim)]}}}$" if CELL_NOTE[(key, sim)].startswith("\\") else f"\\textsuperscript{{{CELL_NOTE[(key, sim)]}}}"
                cells[-1] = mark + cells[-1] if kind == "pair" else cells[-1] + mark
        out.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return out


# Columns the figure drew that the main-text table leaves out on purpose, each with its reason. r70 (the PI 2026-11-05): the
# release numbers of the stacks stay in the supplement, not the main text.
OMITTED = {("requirements.pinned release", None),
           # the PI 2026-11-29 (the rubric is PPO only; the TD3 halves left Table 5, rubric.json keeps them): every pair row is a single PPO value now
           ("se", "td3"), ("wallclock.median_h", "td3"), ("reproducibility.train_deterministic", "td3"), ("reproducibility.eval_deterministic", "td3"),
           ("protocol_sensitivity.checkpoint", "td3"), ("protocol_sensitivity.redraw", "td3"),
           # r73e: the reward lever (course against harmonized reward) left the paper; the retired rubric figure still draws it
           ("protocol_sensitivity.reward", "ppo"), ("protocol_sensitivity.reward", "td3"),
           # r90 (the PI 2026-11-14): contact leaves the main text. The contact share and the contact-rule lever stay in the supplement
           # (rubric definitions, Outcomes paragraph, and Table stab:levers, emitted by rubric_v6.py), not in the main rubric table
           ("contact_share", "ppo"), ("contact_share", "td3"),
           ("protocol_sensitivity.contact", "ppo"), ("protocol_sensitivity.contact", "td3"),
           # r97 (referee T5, the PI 2026-11-23): both are derivable from the median hours of the row above (5 M transitions over the
           # run time; the ratio of two printed hours), so the rows left the main table; rubric.json and the figure keep the columns
           ("wallclock.ratio_to_fastest", "ppo"), ("wallclock.ratio_to_fastest", "td3"),
           ("wallclock.steps_per_s", "ppo"), ("wallclock.steps_per_s", "td3")}


def dropped(R):
    """Columns the figure drew (active panels) that no row prints: (key, algo) pairs and checklist items."""
    used = set()
    for _, _, kind, spec in ROWS:
        if kind == "pair":
            used |= {(spec, "ppo"), (spec, "td3")}
        elif kind == "one":
            used.add(spec)
        elif kind == "grid":
            used |= {(f"{spec[0]}.{it}", None) for it in spec[1]}
    drew = {(c.key, c.algo) for panel in P.active_panels(R) for g in panel for c in g["cols"]}
    return sorted(drew - used - OMITTED, key=str)


def unprinted(R, S=None):
    """Grid items (the words of every grid row) that no printed row label names: merging must never hide an item. An item that is
    False on every stack and never None is deliberately omitted (all_absent) and is not reported; it is reported again the moment
    it is True or None anywhere and still has no row. dropped() needs no change: an omitted item keeps its entry in ROWS."""
    S = sensor_records() if S is None else S
    labels = set()
    for r in rows(R, S):
        if r.startswith("\\quad "):
            labels |= set(r[len("\\quad "):].split(" & ")[0].split(", "))
    return [f"the grid item '{w}' of '{lab}' is in no printed row" for _, lab, kind, spec in ROWS if kind == "grid"
            for w, c in grid_items(R, spec) if w not in labels and not all_absent(c)]


def check(text, R, S=None):
    S = sensor_records() if S is None else S
    bad = sensor_disagreements(R, S) + command_disagreements(R)
    m = BLOCK_RE.search(text)
    if m is None:
        return ["%% V6_RUBRIC_TABLE_BEGIN / %% V6_RUBRIC_TABLE_END not found in main.tex"]
    want = "\n".join(rows(R, S)) + "\n"
    if m.group(2) != want:
        bad.append("the V6_RUBRIC_TABLE block differs from rubric.json:\n--- file\n" + m.group(2) + "--- rubric.json\n" + want)
    for k in dropped(R):
        bad.append(f"the rubric figure drew {k} but no table row prints it")
    bad += unprinted(R, S)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--paste", action="store_true")
    ap.add_argument("--main", default=MAIN)
    ap.add_argument("--rubric", default=RUBRIC)
    a = ap.parse_args(argv)
    R = json.load(open(a.rubric, encoding="utf-8"))
    if a.check:
        bad = check(open(a.main, encoding="utf-8").read(), R)
        for b in bad:
            print("XX", b)
        print(f"{len(rows(R))} rows; --check: {'OK' if not bad else 'FAIL'}")
        return 1 if bad else 0
    if a.paste:
        text = open(a.main, encoding="utf-8").read()
        m = BLOCK_RE.search(text)
        if m is None:
            print("REFUSE: no V6_RUBRIC_TABLE block in main.tex")
            return 1
        bad = sensor_disagreements(R, sensor_records()) + command_disagreements(R)
        if bad:
            for b in bad:
                print("XX", b)
            print("REFUSE: the sensor row and the sensor check disagree, or a command level has no short form")
            return 1
        open(a.main, "w", encoding="utf-8").write(text[:m.start(2)] + "\n".join(rows(R)) + "\n" + text[m.end(2):])
        print("pasted")
        return 0
    print("\n".join(rows(R)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
