#!/usr/bin/env python3
"""pas E1 + nulls: the pre-registered report (PREREG.md sections 5 and 6), recomputed independently of e1_compare.py.

    python3 pas_e1_report.py --redraw <.../v6_pas_redraw_e1> --nulls <.../v6_pas_nulls_v2> --repo <repo root holding the folded
                             payloads named in finals80_raw.json> --out <dir>      # writes runs.csv, nulls.csv, summary.json
    python3 pas_e1_report.py ... --tables                                          # also prints the markdown tables of REPORT.md

Read-only on its inputs. Steps:
  0. every line of each tree's SHA256SUMS is re-hashed from the file bytes; any mismatch or missing file refuses.
  1. every redraw and null payload is checked against its queue intent (sim, scenario, algo, eval seed, 100 episodes, jitter 0.1,
     reward mode, baseline, checkpoint, course parameters, per-scenario contract hash, scorer sha256, non-null headline, no error key,
     side record with the pinned Blocks / hub / evaluator shas); the folded payloads are checked against their recorded sha256.
  2. seed-900 gate (PREREG 5), own implementation of the rule: over every key except wall_s and train_*; EXACT class = the headline,
     every rate (*_rate, *_rate_*, frac_*), the counts n, episodes, eval_seed, termination_reasons, track_horizon_steps, and every
     non-numeric value (string, dict, list, bool, None, absent); CONTINUOUS = every other numeric field. Verdicts IDENTICAL /
     CONT_ONLY / FAIL; the two cross-host rows are reported, not judged.
  3. redraw (PREREG 6): |h(901)-h(900)| and |h(902)-h(900)| against the NEW host_A seed-900 payload, per algorithm and pooled; the same
     against the folded value as a second reading; five-seed cell means; leaders per scenario.
  4. the 16 floors beside the learned cells (no test).
"""
import argparse
import csv
import hashlib
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS_EVAL = (900, 901, 902)
CROSS_HOST = ("pas_S3_td3_s1", "pas_S5_td3_s1")
COUNT_KEYS = {"n", "episodes", "eval_seed", "termination_reasons", "track_horizon_steps"}
EVSHA = "1996e23095d410bd97759dc178c8e85babf02d4644db6012d8675e7820d3f213"
HUBSHA = "57da71d210e33fe8734419cb7d4a4d50310f86893409f406746ca7f140c24d23"
BLOCKS = "0f68a06b5428491ef5d051d9965f985f6cac22d9980b775f9e036de83b951f1d"
CONTRACT = {"S1": "d01e984150da794f", "S2": "5623a3b987bf9a3a", "S3": "87857e048e1c204f", "S4": "be383a5f1fa8ca26",
            "S5": "67a6a98673702599", "S6": "a6baa81576c05cd0", "S7": "6d59fb67954f3597", "S8": "d96120328824ea46"}
HEAD = {"S1": "reach_success_rate", "S2": "reach_success_rate", "S5": "reach_success_rate", "S3": "track_success_rate_gated",
        "S8": "catch_success_rate", "S4": "completion_rate", "S6": "completion_rate", "S7": "completion_rate_nocontact"}
RMODE = {"S1": "dnorm", "S2": "dnorm", "S5": "dnorm", "S3": "absclip", "S8": "absclip", "S4": "course", "S6": "course", "S7": "course"}
COURSE = {"K_P": 80.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 800.0}
SCEN = [f"S{i}" for i in range(1, 9)]
ALGOS = ("ppo", "td3")
NULL_FILE = {("zero", sc): f"pas_{sc}_zero{'_course' if sc in ('S4', 'S6', 'S7') else ''}.json" for sc in SCEN}
NULL_FILE.update({("random", sc): f"pas_{sc}_random.json" for sc in SCEN})


class Refuse(Exception):
    pass


# ------------------------------------------------------------------ small statistics
def p90(xs):
    """Linear interpolation between order statistics at position 0.9 (n - 1): numpy's default percentile."""
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = 0.9 * (len(s) - 1)
    lo = int(pos)
    return s[lo] + (pos - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def dist(xs):
    xs = list(xs)
    return {"n": len(xs), "mean": statistics.mean(xs), "median": statistics.median(xs), "p90": p90(xs), "max": max(xs),
            "n_over_10": sum(x > 10 for x in xs), "n_identical": sum(x == 0 for x in xs)}


# ------------------------------------------------------------------ inputs
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_sums(tree):
    """Re-hash every file named in <tree>/SHA256SUMS from its bytes. Returns the number of files checked; refuses on any mismatch."""
    p = os.path.join(tree, "SHA256SUMS")
    if not os.path.isfile(p):
        raise Refuse(f"no SHA256SUMS in {tree}")
    n, bad = 0, []
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        want, name = line.rstrip("\n").split(None, 1)
        name = name.lstrip("*")
        f = os.path.join(tree, name)
        n += 1
        if not os.path.isfile(f):
            bad.append(f"missing {name}")
        elif sha256(f) != want:
            bad.append(f"sha256 differs {name}")
    if bad:
        raise Refuse(f"{tree}: {len(bad)} of {n} SHA256SUMS lines fail: {bad[:5]}")
    return n


def load_rows(path=os.path.join(HERE, "finals80_raw.json")):
    rows = json.load(open(path, encoding="utf-8"))
    for r in rows:
        r["run"] = f"pas_{r['sc']}_{r['algo']}_s{r['seed']}"
    return rows


def check_payload(d, sc, algo, es, policy, ckpt=None, side=None):
    """Problems of one payload against its queue intent ([] = good). policy: ckpt | zero | random."""
    bad = []

    def eq(k, want, got="__get__"):
        got = d.get(k) if got == "__get__" else got
        if got != want:
            bad.append(f"{k}: {got!r} != {want!r}")
    if "error" in d:
        bad.append("error key")
    eq("sim", "pas")
    eq("scenario", sc)
    eq("algo", algo)
    eq("eval_seed", es)
    eq("episodes", 100)
    eq("spawn_jitter", 0.1)
    eq("reward_mode", RMODE[sc])
    if policy == "ckpt":
        eq("baseline", "none")
        eq("ckpt", ckpt)
    else:
        eq("baseline", policy)
        if d.get("ckpt"):
            bad.append("baseline payload names a checkpoint")
    if policy == "random":
        eq("random_action_seed", 900)
    if RMODE[sc] == "course":
        eq("course_params", COURSE)
    eq("contract_hash", CONTRACT[sc], (d.get("contract") or {}).get("contract_hash"))
    eq("scorer_sha256", EVSHA, (d.get("scorer") or {}).get("sha256"))
    if d.get(HEAD[sc]) is None:
        bad.append(f"headline {HEAD[sc]} null")
    if side is None:
        bad.append("no side record")
    else:
        for k, want in (("blocks_binary_sha256", BLOCKS), ("ablation_train_sha256", HUBSHA), ("ablation_eval_sha256", EVSHA)):
            if side.get(k) != want:
                bad.append(f"side {k} differs")
    return bad


def load_redraw(redraw, rows):
    """{run: {900: payload, 901: ..., 902: ...}} after check_payload on every one; refuses on any problem."""
    out, bad = {}, []
    for r in rows:
        out[r["run"]] = {}
        for e in SEEDS_EVAL:
            p = os.path.join(redraw, f"seed{e}", r["run"] + ".json")
            sp = os.path.join(redraw, "side", f"{r['run']}.e{e}.json")
            if not os.path.isfile(p):
                bad.append(f"missing {p}")
                continue
            d = json.load(open(p, encoding="utf-8"))
            side = json.load(open(sp, encoding="utf-8")) if os.path.isfile(sp) else None
            bad += [f"{r['run']} e{e}: {x}" for x in check_payload(d, r["sc"], r["algo"], e, "ckpt", r["ckpt"], side)]
            out[r["run"]][e] = d
    if bad:
        raise Refuse(f"{len(bad)} redraw payload problem(s): {bad[:6]}")
    return out


def load_folded(repo, rows):
    out, bad = {}, []
    for r in rows:
        p = os.path.join(repo, r["src"])
        if not os.path.isfile(p):
            bad.append(f"missing folded {r['src']}")
            continue
        if sha256(p) != r["src_sha"]:
            bad.append(f"folded sha256 differs {r['src']}")
            continue
        d = json.load(open(p, encoding="utf-8"))
        if abs(float(d[r["metric"]]) - float(r["value"])) > 1e-9:
            bad.append(f"folded headline {d[r['metric']]} != finals list {r['value']} ({r['run']})")
        out[r["run"]] = d
    if bad:
        raise Refuse(f"{len(bad)} folded payload problem(s): {bad[:6]}")
    return out


def load_nulls(nulls):
    out, bad = {}, []
    for (pol, sc), fn in sorted(NULL_FILE.items()):
        p = os.path.join(nulls, fn)
        sp = os.path.join(nulls, "side", fn)
        if not os.path.isfile(p):
            bad.append(f"missing {fn}")
            continue
        d = json.load(open(p, encoding="utf-8"))
        side = json.load(open(sp, encoding="utf-8")) if os.path.isfile(sp) else None
        bad += [f"{fn}: {x}" for x in check_payload(d, sc, "ppo", 900, pol, side=side)]
        out[(pol, sc)] = (d, sha256(p))
    if bad:
        raise Refuse(f"{len(bad)} null payload problem(s): {bad[:6]}")
    return out


# ------------------------------------------------------------------ gate (PREREG 5)
def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_exact(k, a, b, headline):
    if k == headline or k in COUNT_KEYS:
        return True
    if k.endswith("_rate") or "_rate_" in k or k.startswith("frac_"):
        return True
    return not (_num(a) and _num(b))          # strings, dicts, lists, bools, None, absent, None <-> number


def gate_diff(old, new, headline):
    """-> (exact {key: [old, new]}, continuous {key: [old, new, |delta|]}) over every key except wall_s and train_*."""
    ex, co = {}, {}
    for k in sorted(set(old) | set(new)):
        if k == "wall_s" or k.startswith("train_"):
            continue
        a, b = old.get(k, "<absent>"), new.get(k, "<absent>")
        if a == b:
            continue
        if is_exact(k, a, b, headline):
            ex[k] = [a, b]
        else:
            co[k] = [a, b, abs(a - b)]
    return ex, co


def gate(rows, folded, redraw):
    verdicts, cont, cross = {}, {}, {}
    for r in rows:
        ex, co = gate_diff(folded[r["run"]], redraw[r["run"]][900], r["metric"])
        v = "FAIL" if ex else ("CONT_ONLY" if co else "IDENTICAL")
        if r["run"] in CROSS_HOST:
            cross[r["run"]] = {"would_be": v, "exact": ex, "continuous": {k: c[2] for k, c in co.items()}}
            continue
        verdicts[r["run"]] = {"verdict": v, "exact": ex, "continuous": {k: c[2] for k, c in co.items()}}
        for k, c in co.items():
            e = cont.setdefault(k, {"rows": 0, "max": 0.0, "row": None})
            e["rows"] += 1
            if c[2] > e["max"]:
                e["max"], e["row"] = c[2], r["run"]
    counts = {x: sum(v["verdict"] == x for v in verdicts.values()) for x in ("IDENTICAL", "CONT_ONLY", "FAIL")}
    return {"judged": len(verdicts), "counts": counts, "verdicts": verdicts, "continuous_fields": cont, "cross_host": cross}


# ------------------------------------------------------------------ redraw (PREREG 6)
def headlines(rows, folded, redraw):
    """{run: {"folded": h, 900: h, 901: h, 902: h}}"""
    return {r["run"]: {"folded": float(folded[r["run"]][r["metric"]]),
                       **{e: float(redraw[r["run"]][e][r["metric"]]) for e in SEEDS_EVAL}} for r in rows}


def redraw_stats(rows, H, base=900):
    out = {}
    for algo in ("ppo", "td3", "all"):
        for e in (901, 902):
            out[f"{algo}|{e}"] = dist(abs(H[r["run"]][e] - H[r["run"]][base]) for r in rows if algo in ("all", r["algo"]))
    return out


def cell_means(rows, H):
    cm = {}
    for r in rows:
        cm.setdefault((r["sc"], r["algo"]), []).append(H[r["run"]])
    return {k: {e: statistics.mean(h[e] for h in v) for e in ("folded",) + SEEDS_EVAL} for k, v in cm.items()}


def cell_stats(cm, base=900, top=5):
    out = {}
    for algo in ("ppo", "td3", "all"):
        for e in (901, 902):
            d = [abs(c[e] - c[base]) for k, c in cm.items() if algo in ("all", k[1])]
            out[f"{algo}|{e}"] = {"n": len(d), "mean": statistics.mean(d), "median": statistics.median(d), "p90": p90(d),
                                  "max": max(d), "n_over_5": sum(x > 5 for x in d)}
    big = sorted(((abs(c[e] - c[base]), f"{k[0]} {k[1]}", e, c[base], c[e]) for k, c in cm.items() for e in (901, 902)),
                 key=lambda t: (-t[0], t[1], t[2]))[:top]
    out["largest"] = [[name, e, round(a, 2), round(b, 2)] for _, name, e, a, b in big]
    return out


def leaders(cm):
    out = {}
    for sc in SCEN:
        if (sc, "ppo") not in cm or (sc, "td3") not in cm:
            continue
        lead = {}
        for e in ("folded",) + SEEDS_EVAL:
            a, b = cm[(sc, "ppo")][e], cm[(sc, "td3")][e]
            lead[str(e)] = "=" if a == b else ("ppo" if a > b else "td3")
        out[sc] = {"leader": lead, "ppo": [round(cm[(sc, "ppo")][e], 2) for e in ("folded",) + SEEDS_EVAL],
                   "td3": [round(cm[(sc, "td3")][e], 2) for e in ("folded",) + SEEDS_EVAL],
                   "changes": len(set(lead.values())) > 1}
    return out


# ------------------------------------------------------------------ nulls beside the learned cells
def floors(N, cm):
    out = {}
    for sc in SCEN:
        z, r = N[("zero", sc)][0], N[("random", sc)][0]
        out[sc] = {"metric": HEAD[sc], "zero": float(z[HEAD[sc]]), "random": float(r[HEAD[sc]]),
                   "zero_reach": z.get("reach_success_rate"), "random_reach": r.get("reach_success_rate"),
                   "zero_collision": z.get("collision_rate"), "random_collision": r.get("collision_rate"),
                   "zero_ep_len": z.get("mean_ep_len"), "random_ep_len": r.get("mean_ep_len"),
                   "ppo_final_mean": cm.get((sc, "ppo"), {}).get("folded"), "td3_final_mean": cm.get((sc, "td3"), {}).get("folded")}
    return out


# ------------------------------------------------------------------ driver
def build(redraw_dir, nulls_dir, repo, rows=None):
    rows = rows or load_rows()
    for r in rows:
        r.setdefault("run", f"pas_{r['sc']}_{r['algo']}_s{r['seed']}")
    n_sums ={"redraw": verify_sums(redraw_dir), "nulls": verify_sums(nulls_dir)}
    folded = load_folded(repo, rows)
    redraw = load_redraw(redraw_dir, rows)
    N = load_nulls(nulls_dir)
    G = gate(rows, folded, redraw)
    H = headlines(rows, folded, redraw)
    cm = cell_means(rows, H)
    rep = {"sha256sums_checked": n_sums, "rows": len(rows), "gate": G,
           "redraw_vs_new900": redraw_stats(rows, H, 900), "redraw_vs_folded": redraw_stats(rows, H, "folded"),
           "repeat900_vs_folded": dist(abs(H[r["run"]][900] - H[r["run"]]["folded"]) for r in rows),
           "cells_vs_new900": cell_stats(cm, 900), "cells_vs_folded": cell_stats(cm, "folded"),
           "leaders": leaders(cm), "floors": floors(N, cm),
           "headline_moves_at_900": {r["run"]: [H[r["run"]]["folded"], H[r["run"]][900]] for r in rows
                                     if H[r["run"]]["folded"] != H[r["run"]][900]}}
    return rep, rows, H, N


def write(out, rep, rows, H, N):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "scenario", "algo", "seed", "headline_key", "folded", "e900", "e901", "e902", "gate"])
        for r in rows:
            h = H[r["run"]]
            g = rep["gate"]["verdicts"].get(r["run"], {}).get("verdict", "CROSS_HOST")
            w.writerow([r["run"], r["sc"], r["algo"], r["seed"], r["metric"], f"{h['folded']:g}", f"{h[900]:g}", f"{h[901]:g}",
                        f"{h[902]:g}", g])
    with open(os.path.join(out, "nulls.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["scenario", "policy", "headline_key", "headline", "reach_success_rate", "collision_rate", "mean_ep_len",
                    "payload_sha256"])
        for (pol, sc), (d, sh) in sorted(N.items(), key=lambda kv: (kv[0][1], kv[0][0] != "zero")):
            w.writerow([sc, pol, HEAD[sc], f"{float(d[HEAD[sc]]):g}", f"{d.get('reach_success_rate'):g}",
                        f"{d.get('collision_rate'):g}", f"{d.get('mean_ep_len'):g}", sh])
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, sort_keys=True, default=str)
        f.write("\n")


def _f1(x):
    return "--" if x is None else f"{x:.1f}"


def tables(rep):
    """The markdown tables of REPORT.md, from the summary only."""
    L = []
    g = rep["gate"]
    L.append(f"Gate: {g['judged']} judged rows: IDENTICAL {g['counts']['IDENTICAL']}, CONT_ONLY {g['counts']['CONT_ONLY']}, "
             f"FAIL {g['counts']['FAIL']}\n")
    L.append("| row | exact-class field | folded | seed-900 re-evaluation |\n|---|---|---|---|")
    for run, v in sorted(g["verdicts"].items()):
        if v["verdict"] == "FAIL":
            for k, (a, b) in v["exact"].items():
                L.append(f"| {run} | {k} | {a} | {b} |")
    L.append("\n| continuous field | rows that differ | largest abs. difference | row |\n|---|---|---|---|")
    for k, c in sorted(g["continuous_fields"].items()):
        L.append(f"| {k} | {c['rows']} | {c['max']:.6g} | {c['row']} |")
    L.append("\n| cross-host row | exact-class differences | continuous differences |\n|---|---|---|")
    for run, c in sorted(g["cross_host"].items()):
        L.append(f"| {run} | {c['exact'] or 'none'} | {({k: float(f'{v:.3g}') for k, v in c['continuous'].items()}) or 'none'} |")
    for name in ("redraw_vs_new900", "redraw_vs_folded"):
        L.append(f"\n{name}\n\n| algo | pair | n | mean | median | p90 | max | >10 | identical |\n|---|---|---|---|---|---|---|---|---|")
        for k, d in rep[name].items():
            a, e = k.split("|")
            L.append(f"| {a} | {e}-900 | {d['n']} | {d['mean']:.2f} | {d['median']:g} | {d['p90']:.1f} | {d['max']:g} | "
                     f"{d['n_over_10']} | {d['n_identical']} |")
    for name in ("cells_vs_new900", "cells_vs_folded"):
        L.append(f"\n{name}\n\n| algo | pair | cells | mean | median | p90 | max | >5 |\n|---|---|---|---|---|---|---|---|")
        for k, d in rep[name].items():
            if k == "largest":
                continue
            a, e = k.split("|")
            L.append(f"| {a} | {e}-900 | {d['n']} | {d['mean']:.2f} | {d['median']:.1f} | {d['p90']:.1f} | {d['max']:.1f} | "
                     f"{d['n_over_5']} |")
        L.append("largest: " + "; ".join(f"{n} e{e}: {a} -> {b}" for n, e, a, b in rep[name]["largest"]))
    L.append("\n| scenario | leader folded / 900 / 901 / 902 | PPO mean folded / 900 / 901 / 902 | TD3 mean |\n|---|---|---|---|")
    for sc, v in rep["leaders"].items():
        ld = v["leader"]
        L.append(f"| {sc} | {ld['folded']} / {ld['900']} / {ld['901']} / {ld['902']} | "
                 f"{' / '.join(f'{x:g}' for x in v['ppo'])} | {' / '.join(f'{x:g}' for x in v['td3'])} |")
    L.append("\n| scenario | headline | zero | random | zero / random Reach | learned PPO | learned TD3 |\n|---|---|---|---|---|---|---|")
    for sc, f in rep["floors"].items():
        L.append(f"| {sc} | {f['metric']} | {f['zero']:g} | {f['random']:g} | {f['zero_reach']:g} / {f['random_reach']:g} | "
                 f"{_f1(f['ppo_final_mean'])} | {_f1(f['td3_final_mean'])} |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--redraw", required=True)
    ap.add_argument("--nulls", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", action="store_true")
    a = ap.parse_args(argv)
    try:
        rep, rows, H, N = build(a.redraw, a.nulls, a.repo)
    except Refuse as e:
        print(f"REFUSE  {e}")
        return 1
    write(a.out, rep, rows, H, N)
    g = rep["gate"]
    print(f"sha256sums {rep['sha256sums_checked']}; gate {g['judged']} judged: {g['counts']}; wrote {a.out}")
    if a.tables:
        print(tables(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
