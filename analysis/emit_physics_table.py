#!/usr/bin/env python3
"""Emit the body rows of the main text's drag-test table (tab:physics) from the two folded drag arms (chart review P4, 2026-11-01).

RETIRED from main.tex (r17g, the PI 2026-12-02, page cut M4): the table left the main text, whose drag paragraph points to the per-seed
Tables S20.2 and S20.3 of Online Resource 1 (pinned by check_prose_v6_physics). With no V6_PHYSICS block in main.tex, --check verifies only
that no row is detected (the paragraph says none is); if the markers come back, the block is checked against the arms as before.

    .venv/bin/python analysis/emit_physics_table.py            # print the rows
    .venv/bin/python analysis/emit_physics_table.py --check    # diff of the block in main.tex; exit 1 on drift
    .venv/bin/python analysis/emit_physics_table.py --paste    # rewrite the block in opendiscovery_ai/main.tex

r73g: S1, S3 and S4 of CrazyFlow are read from resultsV4/arms/physics_cf_drag_off (the V3 rows that stay current); S8 is read from the
task-reward retrain of its two legs, resultsV4/arms/task_physics_{gpb_drag,cf_drag_off} (metric task_completion_rate, base and
variant). The old-reward S8 rows (resultsV4/reference/s578_old_reward/arms/) are no longer read.

2026-11-23 (gym-pybullet S1, S3, S4): read from the host_A drag arm resultsV4/arms/physics_gpb_drag_host_A (cells gpb_S*_ppo_gpb_drag_host_A), which
has no base rows of its own. The gym-pybullet column "without drag" is the headline matrix rows gpb_S1/S3/S4_ppo of resultsV4/per_seed.csv
(the final checkpoint; resultsV4/v5rule/per_seed.csv holds the best checkpoint), through physics_stats.load_host_A. The VM arm
resultsV4/arms/physics_gpb_drag stays as a record and is not read. The emitter prints the main table only; the supplement's stab:physics
is pinned by check_prose_v6_physics.table_rows from the same loader.

Block between `%% V6_PHYSICS_BEGIN` and `%% V6_PHYSICS_END`: one row per scenario, S1 (the control), S3, S4, S8. Columns: for
gym-pybullet and for CrazyFlow, the five-seed mean headline at the final checkpoint without drag and with drag, and the exact
two-sided permutation p over the 252 splits of the two arms. Without drag: gym-pybullet's matrix configuration (arm base) and
CrazyFlow with its linear drag switched off (arm cf_drag_off); with drag: gym-pybullet with its own drag model (arm gpb_drag) and
CrazyFlow as shipped, the matrix configuration (arm base). Sources: the per_seed.csv of the four arms named above, read by analysis/physics_stats.py (load_fold, perm_p), the reader of
both registered readouts. Means print as integers when whole and with one decimal otherwise; p with two decimals.
--check also refuses if any row is detected by the registered rule (p < 0.05 and |diff| >= 10): the caption says none is.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "physics"))
import physics_stats as PS  # noqa: E402


def repo_root():
    d = HERE
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
MAIN = os.path.join(ROOT, "opendiscovery_ai", "main.tex")
GPB = os.path.join(ROOT, "resultsV4", "arms", "physics_gpb_drag_host_A")      # the host_A drag arm: S1/S3/S4, drag cells only
MATRIX = os.path.join(ROOT, "resultsV4")                                  # its comparator: the headline matrix rows gpb_S1/S3/S4_ppo
CF = os.path.join(ROOT, "resultsV4", "arms", "physics_cf_drag_off")
GPB_TASK = os.path.join(ROOT, "resultsV4", "arms", "physics_gpb_drag_s8_sfx")      # r17c: the S8 pair on the spawn-fixed env (replaces task_physics_gpb_drag)
CF_TASK = os.path.join(ROOT, "resultsV4", "arms", "task_physics_cf_drag_off")
CURRENT_SCENS = ("S1", "S3", "S4")          # the rows of the V3 arms that stay current
TASK_SC = "S8"                               # the leg retrained on the task reward
TASK_HEADLINE = {TASK_SC: "task_completion_rate"}
LABEL = {"S1": "S1 Reach, control", "S3": "S3 Track", "S4": "S4 completion", "S8": "S8 Catch"}
BLOCK_RE = re.compile(r"(%% V6_PHYSICS_BEGIN[^\n]*\n)(.*?)(%% V6_PHYSICS_END)", re.S)


def num(x):
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.1f}"


def load(gpb=GPB, cf=CF, gpb_task=GPB_TASK, cf_task=CF_TASK, rule="final", matrix=MATRIX):
    """(g, c): physics_stats-shaped {sc: {"base": [..], variant: [..]}}: gym-pybullet S1/S3/S4 from the host_A arm against the matrix rows,
    CrazyFlow S1/S3/S4 from its V3 arm, and S8 of both from the task arms."""
    g = PS.load_host_A(gpb, matrix, rule, scens=CURRENT_SCENS)
    c = PS.load_fold(cf, rule, "cf_drag_off", scens=CURRENT_SCENS)
    g.update(PS.load_fold(gpb_task, rule, "gpb_drag", scens=(TASK_SC,), headline=TASK_HEADLINE))
    c.update(PS.load_fold(cf_task, rule, "cf_drag_off", scens=(TASK_SC,), headline=TASK_HEADLINE))
    return g, c


def arms(gpb=GPB, cf=CF, gpb_task=GPB_TASK, cf_task=CF_TASK, matrix=MATRIX):
    """{sc: (gp_without, gp_with, cf_without, cf_with)} five-value lists, final checkpoint."""
    g, c = load(gpb, cf, gpb_task, cf_task, matrix=matrix)
    return {sc: (g[sc]["base"], g[sc]["gpb_drag"], c[sc]["cf_drag_off"], c[sc]["base"]) for sc in PS.SCENS}


def rows(A):
    out = []
    for sc in PS.SCENS:
        g0, g1, c0, c1 = A[sc]
        out.append(f"{LABEL[sc]} & {num(PS.mean(g0))} & {num(PS.mean(g1))} & {PS.perm_p(g0, g1):.2f} & "
                   f"{num(PS.mean(c0))} & {num(PS.mean(c1))} & {PS.perm_p(c0, c1):.2f} \\\\")
    return out


def detected_rows(A):
    return [f"{sc} {stack}" for sc in PS.SCENS for stack, (a, b) in (("gym-pybullet", A[sc][:2]), ("CrazyFlow", A[sc][2:]))
            if PS.detected(PS.classify(a, b))]


def check(text, A):
    bad = []
    m = BLOCK_RE.search(text)
    if m is None:     # r17g: retired from main.tex; the paragraph's "no difference is detected" still rests on these rows
        det = detected_rows(A)
        return [f"rows detected by the registered rule: {det}; the drag paragraph says no difference is detected"] if det else []
    want = "\n".join(rows(A)) + "\n"
    if m.group(2) != want:
        bad.append("the V6_PHYSICS block differs from the arms:\n--- file\n" + m.group(2) + "--- arms\n" + want)
    det = detected_rows(A)
    if det:
        bad.append(f"rows detected by the registered rule: {det}; the caption says no difference is detected")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--paste", action="store_true")
    ap.add_argument("--main", default=MAIN)
    a = ap.parse_args(argv)
    try:
        A = arms()
    except PS.Refuse as e:
        print(f"REFUSE: {e}")
        return 1
    if a.check:
        bad = check(open(a.main, encoding="utf-8").read(), A)
        for b in bad:
            print("XX", b)
        retired = BLOCK_RE.search(open(a.main, encoding="utf-8").read()) is None
        print(f"{len(PS.SCENS)} rows; {'retired from main.tex; ' if retired else ''}--check: {'OK' if not bad else 'FAIL'}")
        return 1 if bad else 0
    if a.paste:
        text = open(a.main, encoding="utf-8").read()
        m = BLOCK_RE.search(text)
        if m is None:
            print("REFUSE: no V6_PHYSICS block in main.tex")
            return 1
        new = text[:m.start(2)] + "\n".join(rows(A)) + "\n" + text[m.end(2):]
        open(a.main, "w", encoding="utf-8").write(new)
        print("pasted")
        return 0
    print("\n".join(rows(A)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
