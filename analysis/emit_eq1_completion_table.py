#!/usr/bin/env python3
"""emit_eq1_completion_table.py: what the replaced rewards attained under design completion on S4-S8 (r92 R5, the PI 2026-11-17; M11).

Before the task reward, S4-S8 were trained under the harmonized reward, Eq. 1 of the main article (and S7 also under the course
reward), and their folded rows (resultsV4/reference/) carry the Reach proxy on S4-S7 and Catch on S8. This table reads, for every
one of those rows, the DESIGN COMPLETION of the payload the row's `source` names, the headline predicate of S4-S8:
  S4  all gates in order                    completion_rate with completion_metric all_gates
  S5  reach without contact                 completion_rate with completion_metric reach_no_collision
  S6  all gates in order without contact    completion_rate with completion_metric all_gates_no_collision
  S7  all checkpoints in order, no contact  completion_rate_nocontact (ProjectAirSim's payloads carry it)
  S8  catch, 0.5 m held 1.0 s               completion_rate with completion_metric catch_0.5m_1.0s; IsaacLab: catch_success_rate,
                                            the same predicate (emit_v6_tables.py: equal on all 60 CPU S8 payloads)
A payload that does not record its scenario's design predicate gives a seed value only through a field the predicate implies: when
that superset field is 0, the design completion is 0 (IsaacLab S4/S6/S7 completion_rate, S5 reach_success_rate; the S7
completion_rate of gym-pybullet, CrazyFlow and Flightmare, all checkpoints with contact allowed). Otherwise the seed is UNRESOLVED,
it falls back to the accepted evaluation-only re-score of the same checkpoint (OVERLAY: the course-reward S7 cells of gym-pybullet,
CrazyFlow and Flightmare from probes/course_arm/rescore_s7/data, completion_rate_nocontact; IsaacLab S5 from probes/rescore_il/data,
completion_rate), accepted only when it names the same checkpoint and every scalar field shared with the source payload is equal (wall_s
aside). A seed still without a value is UNRESOLVED: its cell prints a dash and is listed by --check and in the json ("unresolved").
Each cell records its "source" (source payloads, or re-score overlay) and each overlaid seed the overlay file.

Row files (final, then best = v5rule/):
  harm46   resultsV4/reference/s46_harmonized_reward/{,v5rule/}per_seed.csv         S4, S6 under Eq. 1
  harm578  resultsV4/reference/s578_old_reward/harmonized/{,v5rule/}per_seed.csv     S5, S7, S8 under Eq. 1
  course7  resultsV4/reference/s578_old_reward/course_s7/{,v5rule/}per_seed.csv      S7 under the course reward
A row is refused unless its payload exists, has evaluation seed 900, n 100, jitter 0.1, its sim and scenario, and the row's headline
value equals the payload's value of the row's metric. Five seeds per cell, seeds 1-5.

    .venv/bin/python analysis/emit_eq1_completion_table.py            # print the block and the unresolved cells
    .venv/bin/python analysis/emit_eq1_completion_table.py --check    # exit 1 if tables/eq1_completion.json or the block differs
    .venv/bin/python analysis/emit_eq1_completion_table.py --paste    # write tables/eq1_completion.json and the block
Block (supplementary.tex): %% V6_EQ1_COMPL_BEGIN ... END (stab:eq1_completion).
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
SIMS = ("gpb", "cf", "fm", "il", "pas")
NAMES = {"gpb": "gym-pybullet", "cf": "CrazyFlow", "fm": "Flightmare", "il": "IsaacLab", "pas": "ProjectAirSim"}
ALGOS = ("ppo", "td3")
RULES = ("final", "best")
SEEDS = (1, 2, 3, 4, 5)
SOURCES = {"harm46": os.path.join("resultsV4", "reference", "s46_harmonized_reward"),
           "harm578": os.path.join("resultsV4", "reference", "s578_old_reward", "harmonized"),
           "course7": os.path.join("resultsV4", "reference", "s578_old_reward", "course_s7")}
ROWS = (("S4", "harm46"), ("S5", "harm578"), ("S6", "harm46"), ("S7", "harm578"), ("S7", "course7"), ("S8", "harm578"))
REWARD = {"harm46": "Eq.~1", "harm578": "Eq.~1", "course7": "course"}
DESIGN_METRIC = {"S4": "all_gates", "S5": "reach_no_collision", "S6": "all_gates_no_collision", "S8": "catch_0.5m_1.0s"}
BLOCK = ("%% V6_EQ1_COMPL_BEGIN", "%% V6_EQ1_COMPL_END")
# r92 review (maintainer 2026-11-17): a seed the source payload leaves unresolved falls back to the accepted evaluation-only re-score of the
# same checkpoint (the overlays emit_v6_tables._overlay applies), accepted only when it names the same checkpoint and every scalar field
# the two payloads share is equal (wall_s aside). {(row key, sim, scenario): (directory under analysis/inputs/probes, field)}
OVERLAY = {**{("course7", sim, "S7"): (os.path.join("course_arm", "rescore_s7", "data"), "completion_rate_nocontact") for sim in ("gpb", "cf", "fm")},
           ("harm578", "il", "S5"): (os.path.join("rescore_il", "data"), "completion_rate")}
OVERLAY_IGNORE = ("wall_s",)


class Refuse(Exception):
    pass


def repo_root(start=HERE):
    d = os.path.abspath(start)
    while not os.path.exists(os.path.join(d, ".git")):
        up = os.path.dirname(d)
        if up == d:
            raise RuntimeError("no .git above " + start)
        d = up
    return d


ROOT = repo_root()
TABLE = os.path.join(HERE, "tables", "eq1_completion.json")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")


def design(sim, sc, d):
    """-> (value or None, how): the payload's design completion, 0 through a zero superset, or None (unresolved)."""
    num = lambda k: d.get(k) if isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool) else None  # noqa: E731
    if sc == "S7":
        if num("completion_rate_nocontact") is not None:
            return float(d["completion_rate_nocontact"]), "completion_rate_nocontact"
        sup = "completion_rate"
    elif sc == "S8" and sim == "il":
        if num("catch_success_rate") is None:
            raise Refuse("IsaacLab S8 payload without catch_success_rate")
        return float(d["catch_success_rate"]), "catch_success_rate"
    elif d.get("completion_metric") is not None:
        if d["completion_metric"] != DESIGN_METRIC[sc] or num("completion_rate") is None:
            raise Refuse(f"{sc}: completion_metric {d['completion_metric']!r}, not {DESIGN_METRIC[sc]!r}")
        return float(d["completion_rate"]), "completion_rate"
    else:
        sup = "reach_success_rate" if sc == "S5" else "completion_rate"
    v = num(sup)
    if v is None:
        raise Refuse(f"{sc}: neither the design predicate nor {sup} recorded")
    return (0.0, f"zero {sup}") if v == 0 else (None, f"{sup} {v:g}, design predicate not recorded")


def overlay(root, key, sim, sc, al, rule, s, d):
    """-> (value, how, relpath) from the accepted re-score of this checkpoint, or None when there is no overlay for the cell; Refuse when
    the re-score exists and does not match the source payload."""
    if (key, sim, sc) not in OVERLAY:
        return None
    sub, field = OVERLAY[(key, sim, sc)]
    rel = os.path.join("analysis", "inputs", "probes", sub, rule, f"{sim}_{sc}_{al}_s{s}.json")
    p = os.path.join(root, rel)
    if not os.path.isfile(p):
        return None
    n = json.load(open(p, encoding="utf-8"))
    if n.get("ckpt") != d.get("ckpt"):
        raise Refuse(f"{rel}: re-scored {n.get('ckpt')!r}, the source payload {d.get('ckpt')!r}")
    diff = [k for k in d if k in n and k not in OVERLAY_IGNORE and not isinstance(d[k], (dict, list)) and d[k] != n[k]]
    if diff:
        raise Refuse(f"{rel}: shared fields differ from the source payload: {diff[:4]}")
    v = n.get(field)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise Refuse(f"{rel}: no {field}")
    return float(v), f"re-score {field}", rel


def read_rows(root, key, rule):
    p = os.path.join(root, SOURCES[key], *(("v5rule",) if rule == "best" else ()), "per_seed.csv")
    return list(csv.DictReader(open(p, encoding="utf-8"))), os.path.relpath(p, root)


# r16 (the PI 2026-12-01, fold-eq1): the CrazyFlow and IsaacLab PPO cells of S4, S6, S7 under Eq. 1 now come from the per-rotor, shared-recipe
# arms (the matrix's configuration with only the reward changed), not from the earlier attitude-level / script-recipe runs. Their value is the
# arm row's value, which fold_r98 derived and checked (IsaacLab S6/S7 are predicates counted from per-episode fields, not payload fields).
ROTOR_EQ1 = {"cf": os.path.join("resultsV4", "arms", "cf_motor_ppo_eq1"), "il": os.path.join("resultsV4", "arms", "il_ppo_rotor_eq1")}
ROTOR_EQ1_CELLS = {(sim, "ppo", sc) for sim in ROTOR_EQ1 for sc in ("S4", "S6", "S7")}
# r17d: the TD3 cells retrained per rotor under Eq. 1 (CrazyFlow S4; IsaacLab S4, S6) and gym-pybullet S8 under Eq. 1 on
# the spawn-fixed env (PPO and TD3; its old-env rows moved to archive/resultsV4-invalidated/harm578_gpb_S8). {(sim, algo, scenario): (arm, reward)}
EQ1_ARM = {**{(sim, "ppo", sc): (ROTOR_EQ1[sim], "dnorm") for sim, _a, sc in ROTOR_EQ1_CELLS},
           ("cf", "td3", "S4"): (os.path.join("resultsV4", "arms", "cf_motor_td3_eq1"), "dnorm"),
           **{("il", "td3", sc): (os.path.join("resultsV4", "arms", "il_td3_rotor_eq1"), "dnorm") for sc in ("S4", "S6")},
           **{("gpb", al, "S8"): (os.path.join("resultsV4", "arms", "gpb_s8_spawnfix_eq1"), "absclip") for al in ALGOS}}


def rotor_eq1_seeds(root, sim, sc, rule, al="ppo"):
    arm, reward = EQ1_ARM[(sim, al, sc)]
    rel = os.path.join(arm, *(("v5rule",) if rule == "best" else ()), "per_seed.csv")
    rows = [r for r in csv.DictReader(open(os.path.join(root, rel), encoding="utf-8")) if (r["sim"], r["scenario"], r["algo"]) == (sim, sc, al)]
    if sorted(int(r["seed"]) for r in rows) != list(SEEDS):
        raise Refuse(f"{rel}: {sim} {sc} {al} seeds {sorted(int(r['seed']) for r in rows)}")
    seeds = {}
    for r in rows:
        if (r["eval_seed"], r["episodes"], r["spawn_jitter"], r["train_reward_mode"]) != ("900", "100", "0.1", reward):
            raise Refuse(f"{rel} {sim} {sc} {al} s{r['seed']}: protocol fields or reward mode")
        pp = os.path.join(root, r["source"])
        if not os.path.isfile(pp):
            raise Refuse(f"{rel} {sim} {sc} {al} s{r['seed']}: source payload {r['source']} missing")
        if sc == "S8":                                  # the design predicate of S8, read from the payload itself (the arm's metric is the same field)
            d = json.load(open(pp, encoding="utf-8"))
            v, how = design(sim, sc, d)
            if v != float(r["value"]):
                raise Refuse(f"{rel} {sim} S8 {al} s{r['seed']}: design completion {v} != the arm row {r['value']}")
        seeds[r["seed"]] = {"value": float(r["value"]), "how": f"Eq. 1 retrain arm row ({r['metric']})", "row": float(r["value"]),
                            "row_metric": r["metric"], "source": r["source"], "sha256": hashlib.sha256(open(pp, "rb").read()).hexdigest()}
    return seeds, rel


def build(root=ROOT):
    cells, unresolved, files, batch, reach = {}, [], {}, {}, {}
    for sc, key in ROWS:
        for rule in RULES:
            rows, rel = read_rows(root, key, rule)
            files[rel] = hashlib.sha256(open(os.path.join(root, rel), "rb").read()).hexdigest()
            for sim in SIMS:
                for al in ALGOS:
                    if key != "course7" and (sim, al, sc) in EQ1_ARM:      # r16, r17d: the Eq. 1 retrain arms
                        seeds, rrel = rotor_eq1_seeds(root, sim, sc, rule, al)
                        files[rrel] = hashlib.sha256(open(os.path.join(root, rrel), "rb").read()).hexdigest()
                        vals = [x["value"] for x in seeds.values()]
                        cells[f"{key}|{sc}|{sim}|{al}|{rule}"] = {"mean": sum(vals) / len(vals), "seeds": seeds, "source": "Eq. 1 retrain arm"}
                        continue
                    got = {int(r["seed"]): r for r in rows if (r["sim"], r["scenario"], r["algo"]) == (sim, sc, al)}
                    if sorted(got) != list(SEEDS):
                        raise Refuse(f"{rel}: {sim} {sc} {al} has seeds {sorted(got)}")
                    seeds = {}
                    for s in SEEDS:
                        r = got[s]
                        pp = os.path.join(root, r["source"])
                        if not os.path.isfile(pp):
                            raise Refuse(f"{rel} {sim} {sc} {al} s{s}: source payload {r['source']} missing locally")
                        raw = open(pp, "rb").read()
                        d = json.loads(raw.decode("utf-8"))
                        if (d.get("eval_seed"), d.get("n"), d.get("spawn_jitter"), d.get("sim"), d.get("scenario")) != (900, 100, 0.1, sim, sc):
                            raise Refuse(f"{r['source']}: evaluation seed, n, jitter, sim or scenario differ from the row")
                        if d.get(r["metric"]) is None or float(d[r["metric"]]) != float(r["value"]):
                            raise Refuse(f"{r['source']}: {r['metric']} {d.get(r['metric'])!r} differs from the row's {r['value']}")
                        v, how = design(sim, sc, d)
                        ov = overlay(root, key, sim, sc, al, rule, s, d) if v is None else None
                        if ov is not None:
                            v, how, ovrel = ov
                        batch.setdefault(f"{sim}|{al}", set()).add(d.get("train_batch_size"))
                        if r["metric"] == "reach_success_rate":
                            reach.setdefault(f"{key}|{sc}|{sim}|{al}|{rule}", []).append(float(r["value"]))
                        seeds[str(s)] = {"value": v, "how": how, "row": float(r["value"]), "row_metric": r["metric"],
                                         **({"overlay": ovrel} if ov is not None else {}),
                                         "source": r["source"], "sha256": hashlib.sha256(raw).hexdigest()}
                    vals = [x["value"] for x in seeds.values()]
                    k = f"{key}|{sc}|{sim}|{al}|{rule}"
                    cells[k] = {"mean": None if None in vals else sum(vals) / len(vals), "seeds": seeds,
                                "source": "re-score overlay" if any("overlay" in x for x in seeds.values()) else "source payloads"}
                    if None in vals:
                        unresolved.append(k + ": " + "; ".join(f"s{s} {x['how']}" for s, x in seeds.items() if x["value"] is None))
    return {"rows": [list(r) for r in ROWS], "cells": cells, "unresolved": unresolved, "files": files,
            "train_batch_size": {k: sorted(v, key=str) for k, v in batch.items()},
            "reach_mean": {k: sum(v) / len(v) for k, v in reach.items()},
            "note": "design completion of the S4-S8 runs trained before the task reward, from the payloads their resultsV4/reference rows name; "
                    "five seeds, mean; None where a seed's payload does not record the design predicate and its superset is not 0."}


def dumps(t):
    return json.dumps(t, indent=1, sort_keys=True) + "\n"


def h1(x):
    return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def rows_block(t):
    out = []
    for i, (sc, key) in enumerate(t["rows"]):
        if i:
            out.append("\\addlinespace[2pt]")
        for j, al in enumerate(ALGOS):
            cells = []
            for sim in SIMS:
                pair = [t["cells"][f"{key}|{sc}|{sim}|{al}|{rule}"]["mean"] for rule in RULES]
                cells.append(" / ".join("--" if v is None else h1(v) for v in pair))
            lead = f"{sc} & {REWARD[key]}" if j == 0 else " & "
            out.append(f"{lead} & {al.upper()} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


def block(text):
    i, j = text.find(BLOCK[0]), text.find(BLOCK[1])
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"no {BLOCK[0]} ... {BLOCK[1]} block")
    k = text.index("\n", i) + 1
    return text[k:j].rstrip("\n"), k, j


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--paste", action="store_true")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--table", default=TABLE)
    ap.add_argument("--supp", default=SUPP)
    a = ap.parse_args(argv)
    try:
        t = build(a.root)
    except Refuse as e:
        print("REFUSE:", e)
        return 1
    text, rows = dumps(t), rows_block(t)
    for u in t["unresolved"]:
        print("UNRESOLVED", u)
    if not (a.check or a.paste):
        print(rows)
        return 0
    supp = open(a.supp, encoding="utf-8").read()
    if a.check:
        bad = []
        if not (os.path.isfile(a.table) and open(a.table, encoding="utf-8").read() == text):
            bad.append("tables/eq1_completion.json differs from a rebuild")
        if block(supp)[0] != rows:
            bad.append("block V6_EQ1_COMPL differs")
        for b in bad:
            print("XX", b)
        print(f"{len(t['cells'])} cells, {len(t['unresolved'])} unresolved; --check: {'OK' if not bad else 'FAIL'}")
        return 1 if bad else 0
    with open(a.table, "w", encoding="utf-8") as f:
        f.write(text)
    _, k, j = block(supp)
    with open(a.supp, "w", encoding="utf-8") as f:
        f.write(supp[:k] + rows + "\n" + supp[j:])
    print(f"wrote {a.table} and the block: {len(t['cells'])} cells, {len(t['unresolved'])} unresolved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
