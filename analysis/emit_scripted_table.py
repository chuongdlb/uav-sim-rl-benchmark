#!/usr/bin/env python3
"""Emit the body rows of the scripted-policy reward-check table (stab:scripted) from the stored probe payloads (revision r40).

    .venv/bin/python analysis/emit_scripted_table.py            # print the rows, the statistic of every column, the S5/S8 details
    .venv/bin/python analysis/emit_scripted_table.py --check    # reproduction of the printed S4/S6/S7 rows + diff of the block
    .venv/bin/python analysis/emit_scripted_table.py --paste    # rewrite the block in opendiscovery_ai/supplementary.tex

Block pasted between `%% V6_SCRIPTED_BEGIN` and `%% V6_SCRIPTED_END`, the body rows of the table (the caption and the paragraph around
it are hand-written and are not touched). Rows S4, S5, S6, S7, S8 by gym-pybullet, CrazyFlow, Flightmare. Columns: Completed (%),
Solving, Parking, Parking / solving, Doing nothing. A dash is "not applicable".

SOURCES (stored payloads, 20 episodes each, evaluation seed 900, the harmonized reward of the main article, no training):
  S4, S5, S7, S8  analysis/inputs/probes/align_v6_20260929/{sim}_{S}_{tag}.json  (align_v6 payloads: probes/align_v6/align_probe.py)
  gpb S8          analysis/inputs/probes/align_v6_20261202_gpbS8/host_A/full_fix_host_A/ (R2: the spawn-fixed S8 tree)
  S6              analysis/inputs/probes/s6_scripted_20260928/full/{sim}_{mode}.json (s6_probe.py payloads, another schema: course and
                  course_fast are the solvers, park and park_tight the camps, null, replay; normalized here into the align_v6 shape)
The reading rules are those of probes/align_v6/summarize.py (imported, not copied; stack_reading): a solver variant is valid when it meets
the evaluator predicate in at least half the episodes (at least 10 of 20); the solver is the valid variant with the highest mean return over
its successful episodes; the camp is the live camp (not void, not supplementary) with the highest mean return.

STATISTIC of every column (one convention for all five scenarios, the one the printed S4/S6/S7 rows follow, caption "undiscounted episode
returns averaged over all episodes"):
  Completed (%)     the success rate of the chosen solver variant: S4, S6, S7, S8 the evaluator's predicate (all gates, all gates in order
                    with no contact, all checkpoints, catch for 0.5 m and 1.0 s); S5 the solver's native arrival success rate (native_rule_pct)
  Solving           mean_ret of the chosen solver variant, the mean over ALL its episodes (not only the successes; the two are equal where
                    the variant completes every episode)
  Parking           mean_ret of the best camp: S4 and S6 the park camps (park, park_tight), S5 the annulus camp (holds 0.40 m from the goal),
                    S7 hold_cp1 (the first checkpoint); dash on S8
  Parking / solving Parking over Solving, one decimal; dash on S7 (Solving is negative) and S8
  Doing nothing     mean_ret of the null policy (zero action): shown on S5, S7, S8; dash on S4 and S6, as printed before r40
Numbers are rounded to integers with a thousands group in braces, {,}, and negatives in math mode.

--check refuses unless the S4, S6, and S7 rows computed here equal the rows as printed before r40 (PRINTED_BEFORE_R40) and the block in the
supplement equals the emit. A variant whose solver is invalid (fewer than half the episodes meet the predicate on every variant) is
flagged in the output; its row is still printed from the variant with the most successes.
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def repo_root():
    d = HERE
    while d != "/":
        if os.path.exists(os.path.join(d, ".git")):
            return d
        d = os.path.dirname(d)
    sys.exit("no .git marker above this file")


ROOT = repo_root()
PROBES = os.path.join(ROOT, "analysis", "inputs", "probes")
ALIGN_DIR = os.path.join(PROBES, "align_v6_20260929")
S6_DIR = os.path.join(PROBES, "s6_scripted_20260928", "full")
# R2 (the PI 2026-12-02): the gym-pybullet S8 row is read from the re-measure on the spawn-fixed S8 tree (contract b7e8165b, the tree
# of the matrix cell); the 20260929 gpb S8 payloads were measured on the tree before the spawn fix (contract 4eac6643). host_A payloads;
# the host_B repeat (../host_B/full_fix_host_B) is identical episode by episode.
GPB_S8_DIR = os.path.join(PROBES, "align_v6_20261202_gpbS8", "host_A", "full_fix_host_A")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")

SCENARIOS = ("S4", "S5", "S6", "S7", "S8")
STACKS = (("gpb", "gym-pybullet"), ("cf", "CrazyFlow"), ("fm", "Flightmare"))
# which of the last three columns a scenario prints (everything else is a dash)
SHOW = {"S4": dict(park=True, ratio=True, null=False), "S5": dict(park=True, ratio=True, null=True),
        "S6": dict(park=True, ratio=True, null=False), "S7": dict(park=True, ratio=False, null=True),
        "S8": dict(park=False, ratio=False, null=True)}
S6_ROLE = {"course": "solver", "course_fast": "solver", "park": "camp", "park_tight": "camp", "null": "null", "replay": "replay"}
DASH = "--"

# The rows as printed in the hand-written table before r40 (S4, S6, S7): completed, solving, parking, parking/solving, doing nothing.
PRINTED_BEFORE_R40 = {
    ("S4", "gpb"): ("100", "892", r"8{,}694", "9.7", DASH), ("S4", "cf"): ("100", "721", r"8{,}666", "12.0", DASH),
    ("S4", "fm"): ("100", "799", r"8{,}670", "10.8", DASH),
    ("S6", "gpb"): ("90", r"1{,}399", r"13{,}481", "9.6", DASH), ("S6", "cf"): ("65", r"1{,}296", r"13{,}439", "10.4", DASH),
    ("S6", "fm"): ("90", "712", r"9{,}164", "12.9", DASH),
    ("S7", "gpb"): ("100", "$-373$", "708", DASH, "614"), ("S7", "cf"): ("100", "$-394$", "699", DASH, "612"),
    ("S7", "fm"): ("100", "$-376$", "706", DASH, "$-46$"),
}


def _load_summarize():
    """probes/align_v6/summarize.py by path (another summarize.py sits in probes/s6_scripted_20260928, so no plain import)."""
    path = os.path.join(PROBES, "align_v6", "summarize.py")
    spec = importlib.util.spec_from_file_location("align_v6_summarize", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load_summarize()


class Refuse(Exception):
    pass


# ------------------------------------------------------------------------------------------------ payloads
def load_align(directory, sim, sc):
    """The align_v6 payloads of one stack and scenario in `directory`."""
    ps = [p for p in A.load(directory) if p.get("sim") == sim and p.get("scenario") == sc]
    if not ps:
        raise Refuse(f"no align_v6 payloads for {sim} {sc} in {directory}")
    return ps


def load_s6(directory, sim):
    """The s6_probe payloads of one stack, normalized to the align_v6 shape that summarize.stack_reading reads."""
    out = []
    for path in sorted(glob.glob(os.path.join(directory, f"{sim}_*.json"))):
        mode = os.path.basename(path)[len(sim) + 1:-5]
        if mode not in S6_ROLE:
            continue
        d = json.load(open(path))
        eps = [{"ret": e["ret"], "pred": bool(e["completed"]), "native_rule": bool(e["completed"])} for e in d["eps"]]
        out.append({"probe": "align_v6", "sim": sim, "scenario": "S6", "tag": mode, "role": S6_ROLE[mode], "n": len(eps),
                    "mean_ret": d["mean_ret"], "sd_ret": d["sd_ret"], "n_success": sum(e["pred"] for e in eps),
                    "success_pct": d["completion_pct"], "native_rule_pct": d["completion_pct"], "eps": eps, "void": False,
                    "supplementary": False, "_file": os.path.basename(path)})
    if not out:
        raise Refuse(f"no s6_probe payloads for {sim} in {directory}")
    return out


def pick_solver(payloads):
    """(variant payload, valid): the valid variant with the highest mean return over its successes (summarize.stack_reading);
    with no valid variant, the variant with the most successes (ties: the higher mean return), valid False."""
    reading = A.stack_reading(payloads)
    by_tag = {p["tag"]: p for p in payloads}
    if "solver" in reading:
        return by_tag[reading["solver"]["tag"]], True, reading
    solvers = [p for p in payloads if p["role"] == "solver" and not p.get("void") and not p.get("supplementary")]
    if not solvers:
        raise Refuse(f"{payloads[0]['sim']} {payloads[0]['scenario']}: no solver payload")
    return max(solvers, key=lambda p: (p["n_success"], p["mean_ret"])), False, reading


def row_values(payloads, sc):
    """One row's numbers (floats, unrounded) and the provenance of each column."""
    solver, valid, reading = pick_solver(payloads)
    live = [p for p in payloads if not p.get("void") and not p.get("supplementary")]
    camps = [p for p in live if p["role"] == "camp"]
    nulls = [p for p in live if p["role"] == "null"]
    camp = max(camps, key=lambda p: p["mean_ret"]) if camps else None
    null = nulls[0] if nulls else None
    done = solver["native_rule_pct"] if sc == "S5" else solver["success_pct"]
    row = {"completed": done, "solving": solver["mean_ret"], "solver_tag": solver["tag"], "solver_valid": valid,
           "solver_success_mean": reading.get("solver", {}).get("mean_success"),
           "parking": camp["mean_ret"] if camp else None, "camp_tag": camp["tag"] if camp else None,
           "camp_pred_pct": camp["success_pct"] if camp else None,
           "camp_eval_pct": camp.get("success_eval_pct") if camp else None,
           "camp_native_pct": camp["native_rule_pct"] if camp else None,
           "null": null["mean_ret"] if null else None, "verdict": reading.get("verdict")}
    return row


# ------------------------------------------------------------------------------------------------ formatting
def num(x):
    """An integer with a thousands group in braces, negatives in math mode: 8{,}694, $-373$."""
    n = int(round(x))
    body = f"{abs(n):,}".replace(",", "{,}")
    return f"$-{body}$" if n < 0 else body


def cells(row, sc):
    """The five printed cells of a row."""
    show = SHOW[sc]
    solving = row["solving"]
    park = num(row["parking"]) if show["park"] and row["parking"] is not None else DASH
    ratio = f"{row['parking'] / solving:.1f}" if show["ratio"] and row["parking"] is not None and solving > 0 else DASH
    null = num(row["null"]) if show["null"] and row["null"] is not None else DASH
    return (f"{row['completed']:.0f}", num(solving), park, ratio, null)


def collect(align_dir=ALIGN_DIR, s6_dir=S6_DIR, gpb_s8_dir=GPB_S8_DIR):
    """{(scenario, sim): row} for the 15 rows. gpb_s8_dir (default: the R2 re-measure) replaces align_dir for the gym-pybullet S8 row;
    None reads every row from align_dir (the 20260929 payloads, pre-R2)."""
    out = {}
    for sc in SCENARIOS:
        for sim, _ in STACKS:
            d = gpb_s8_dir if (gpb_s8_dir and (sc, sim) == ("S8", "gpb")) else align_dir
            ps = load_s6(s6_dir, sim) if sc == "S6" else load_align(d, sim, sc)
            out[(sc, sim)] = row_values(ps, sc)
    return out


def rows_tex(data):
    lines = []
    for si, sc in enumerate(SCENARIOS):
        for k, (sim, name) in enumerate(STACKS):
            c = cells(data[(sc, sim)], sc)
            lines.append(f"{sc if k == 0 else ''} & {name} & " + " & ".join(c) + r" \\")
        if si < len(SCENARIOS) - 1:
            lines.append(r"\midrule")
    return "\n".join(lines) + "\n"


def reproduction_problems(data):
    """The rows computed for S4, S6, S7 against the rows as printed before r40: a list of differences (empty = reproduced)."""
    bad = []
    for key, want in PRINTED_BEFORE_R40.items():
        got = cells(data[key], key[0])
        if got != want:
            bad.append(f"{key[0]} {key[1]}: computed {got}, printed {want}")
    return bad


def invalid_solvers(data):
    return sorted(f"{sc} {sim}" for (sc, sim), r in data.items() if not r["solver_valid"])


# ------------------------------------------------------------------------------------------------ the block
def _block_re():
    return re.compile(r"(%% V6_SCRIPTED_BEGIN[^\n]*\n)(.*?)(%% V6_SCRIPTED_END)", re.S)


def check_file(data, supp):
    text = open(supp, encoding="utf-8").read()
    m = _block_re().search(text)
    if m is None:
        return ["V6_SCRIPTED markers not found"]
    return [] if m.group(2) == rows_tex(data) else ["V6_SCRIPTED differs from the emit"]


def paste_file(data, supp):
    text = open(supp, encoding="utf-8").read()
    if _block_re().search(text) is None:
        raise Refuse("V6_SCRIPTED markers not found: nothing written")
    want = rows_tex(data)
    open(supp, "w", encoding="utf-8").write(_block_re().sub(lambda mm: mm.group(1) + want + mm.group(3), text))


def verdict_lines(summary_path=None):
    """{(sim, scenario): the '=> ...' verdict line} read from probes/align_v6_20260929/summary.txt."""
    path = summary_path or os.path.join(ALIGN_DIR, "summary.txt")
    out = {}
    cur = None
    for ln in open(path, encoding="utf-8"):
        m = re.match(r"=== (\w+) (S\d)\s", ln)
        if m:
            cur = (m.group(1), m.group(2))
        elif ln.strip().startswith("=>") and cur:
            out[cur] = ln.strip()
    return out


def describe(data):
    lines = []
    for (sc, sim), r in data.items():
        lines.append(f"{sc} {sim}: solver {r['solver_tag']}{'' if r['solver_valid'] else ' (INVALID: fewer than half the episodes complete)'} "
                     f"completed {r['completed']:.1f}% return {r['solving']:.1f} (success-only mean {r['solver_success_mean']}); "
                     f"camp {r['camp_tag']} {r['parking']} (pred/eval/native % {r['camp_pred_pct']}/{r['camp_eval_pct']}/{r['camp_native_pct']}); "
                     f"null {r['null']}; verdict {r['verdict']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="reproduction of the printed rows and diff of the block; exit 1 on drift")
    g.add_argument("--paste", action="store_true", help="rewrite the block")
    ap.add_argument("--supp", default=SUPP)
    ap.add_argument("--align-dir", default=ALIGN_DIR)
    ap.add_argument("--s6-dir", default=S6_DIR)
    ap.add_argument("--gpb-s8-dir", default=GPB_S8_DIR)
    a = ap.parse_args(argv)
    try:
        data = collect(a.align_dir, a.s6_dir, a.gpb_s8_dir)
    except Refuse as e:
        print(f"REFUSE  {e}")
        return 1
    bad = reproduction_problems(data)
    for b in bad:
        print(f"XX does not reproduce the printed row: {b}")
    for i in invalid_solvers(data):
        print(f"!! {i}: no valid solver variant (fewer than half the episodes meet the predicate); row printed from the variant with most successes")
    if a.check:
        bad += check_file(data, a.supp)
        for b in bad:
            if not b.startswith("S") or ": computed" not in b:
                print(f"XX {b}")
        print(f"--check: {'OK' if not bad else str(len(bad)) + ' item(s) differ'}")
        return 1 if bad else 0
    if bad:
        print("REFUSE  the S4/S6/S7 rows computed from the payloads differ from the printed ones: nothing written")
        return 1
    if a.paste:
        try:
            paste_file(data, a.supp)
        except Refuse as e:
            print(f"REFUSE  {e}")
            return 1
        print(f"pasted V6_SCRIPTED: {len(rows_tex(data).splitlines())} lines -> {os.path.basename(a.supp)}")
        return 0
    print(rows_tex(data))
    print(describe(data))
    vl = verdict_lines()
    for sim, _ in STACKS:
        print(f"summary.txt S8 {sim}: {vl.get((sim, 'S8'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
