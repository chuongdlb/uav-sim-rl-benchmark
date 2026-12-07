#!/usr/bin/env python3
"""E1 analysis, exactly as pre-registered in PREREG.md. Read-only; needs the repo's emit_v6_* modules.

    .venv/bin/python analysis/e1_analyze.py --out <dir holding gate900/, seed901/, stored/>   # writes report.json

What it reports, and nothing else:
  1. the distribution of |headline at seed 901 - headline at seed 900| over the rows that have both (per seed and per cell);
  2. how many of the 16 per-scenario orders of Table 5a change when each redrawn headline replaces its seed-900 value
     (rows without a redraw keep the stored value; the count of substituted rows is reported);
  3. which invariant relations of Table S19 are lost or gained under the same substitution;
  4. the leaders of the aggregation rules and the profile counts under the substitution;
  5. for IsaacLab rows that fail gate900: stored-versus-GPU-1 headline difference and the GPU-1 seed effect, as two numbers.
The checkpoint-rule "best" is not re-scored and stays as stored.
"""
import argparse
import copy
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import e1_run as R  # noqa: E402
import emit_v6_scoring as S  # noqa: E402
import emit_v6_tables as E  # noqa: E402


def substitute(C, values):
    """A copy of C whose final-checkpoint per-seed headlines are replaced by values {(sim, sc, al, seed): v}; returns (copy, n)."""
    new = copy.deepcopy(C)
    n = 0
    for (s, sc, al, k), v in values.items():
        new[(s, sc, al)]["final"]["per_seed"][k] = v
        n += 1
    return new, n


def orders(C):
    return {(al, sc): S.render({s: S.seeds_of(C, s, sc, al, "final") for s in E.SIMS})[0] for al in E.ALGOS for sc in E.SCEN}


def ordering_changes(C0, C1):
    o0, o1 = orders(C0), orders(C1)
    return [(k, o0[k], o1[k]) for k in sorted(o0) if o0[k] != o1[k]]


def layers_of(text):
    """'G ≈ C ≈ F > I' -> [{'G','C','F'}, {'I'}]; the special rows have no layers."""
    if text in ("all at floor", "all high", "none detected"):
        return text
    return [set(x.strip().rstrip("†").strip() for x in layer.split("≈")) for layer in text.split(" > ")]


def is_substantive(a, b):
    """An order changed substantively when its LAYERS differ; a reordering of stacks inside one layer (by mean) is not."""
    return layers_of(a) != layers_of(b)


def paired_baseline(rows, stored, gate):
    """The seed-900 value a redraw is measured against: the stored value for CPU rows, but for IsaacLab rows the GPU-1 gate900
    value (pre-registered section 7: the IsaacLab seed effect is paired on GPU 1; stored values come from other cards)."""
    out = dict(stored)
    for r in rows:
        k = (*R.parts(r)[:3], r["seed"])
        if R.family(r)["il"] and k in gate:
            out[k] = gate[k]
    return out


def order_trace(C0, redraws):
    """{ 'ppo_S1': {'900': text, '901': text, ...} } for every cell whose order differs under any redraw. redraws: {seed: cells}."""
    base = orders(C0)
    per = {s: orders(c) for s, c in redraws.items()}
    out = {}
    for k in sorted(base):
        if any(o[k] != base[k] for o in per.values()):
            out[f"{k[0]}_{k[1]}"] = {"900": base[k], **{str(s): o[k] for s, o in sorted(per.items())}}
    return out


def delta_by_stack(stored, new):
    """{ 'sim_algo': {n, mean, p90, max, zero} } of |headline(new) - headline(stored)| per seed, over the rows both have."""
    groups = {}
    for k, v in new.items():
        if k in stored:
            groups.setdefault(f"{k[0]}_{k[2]}", []).append(abs(stored[k] - v))
    out = {}
    for g, xs in groups.items():
        xs = sorted(xs)
        out[g] = {"n": len(xs), "mean": round(statistics.mean(xs), 4), "p90": round(p90(xs), 4),
                  "max": xs[-1], "zero": sum(x == 0 for x in xs)}
    return out


def invariant_changes(C0, C1):
    a, b = set(S.invariant(C0).items()), set(S.invariant(C1).items())
    return sorted(k for k, _ in a - b), sorted(k for k, _ in b - a)


def delta_stats(pairs):
    d = sorted(abs(a - b) for a, b in pairs)
    if not d:
        return {"n": 0}
    return {"n": len(d), "mean": statistics.mean(d), "median": statistics.median(d), "p90": round(p90(d), 4), "max": d[-1],
            "n_over_10": sum(x > 10 for x in d), "n_zero": sum(x == 0 for x in d)}


def p90(xs):
    """The 90th percentile, one method for every figure in the report: linear interpolation between order statistics at position
    0.9 (n - 1) (numpy's default). The nearest-rank form first used for the cell means differed from a recompute (the auditor, 10-10)."""
    s = sorted(xs)
    pos = 0.9 * (len(s) - 1)
    lo = int(pos)
    return s[lo] + (pos - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def cell_mean_stats(base, new, top=5):
    """How far the five-seed cell mean (what Table 5 and the aggregation rules read) moves between two draws: |mean(new) - mean(base)| over the
    seeds both have, per (sim, scenario, algo) cell. `largest` lists the cells that move most as [cell, base mean, new mean]."""
    groups = {}
    for k, v in new.items():
        if k in base:
            groups.setdefault(k[:3], []).append((base[k], v))
    moves = []
    for g, ps in groups.items():
        mb, mn = statistics.mean(a for a, _ in ps), statistics.mean(b for _, b in ps)
        moves.append((abs(mn - mb), "_".join(g), mb, mn))
    moves.sort(key=lambda t: (-t[0], t[1]))
    d = sorted(m[0] for m in moves)
    if not d:
        return {"n": 0}
    return {"n": len(d), "mean": round(statistics.mean(d), 2), "median": statistics.median(d),
            "p90": round(p90(d), 2), "max": round(d[-1], 2), "n_over_5": sum(x > 5 for x in d),
            "largest": [[m[1], round(m[2], 1), round(m[3], 1)] for m in moves[:top]]}


def card_effect(rows):
    """rows: (run, stored seed-900 headline, GPU-1 seed-900 headline, GPU-1 seed-901 headline)."""
    return [{"run": r, "stored_vs_gpu1": abs(st - g0), "seed_effect_gpu1": abs(g1 - g0)} for r, st, g0, g1 in rows]


def payload_value(path, key):
    d = json.load(open(path, encoding="utf-8"))
    if "error" in d or d.get(key) is None:
        raise R.Refuse(f"{path}: no usable {key}")
    return float(d[key])


def stored_headlines(rows, repo):
    return {(*R.parts(r)[:1], R.parts(r)[1], R.parts(r)[2], r["seed"]): payload_value(os.path.join(repo, R.stored_path(r)), R.headline_key(r))
            for r in rows}


def phase_headlines(rows, out, phase, only_ok=True):
    vals, vp = {}, os.path.join(out, phase, "verdicts.jsonl")
    ok = {d["run"]: d["ok"] for d in map(json.loads, open(vp))} if os.path.isfile(vp) else {}
    for r in rows:
        run = R.run_name(r)
        p = os.path.join(out, phase, run + ".json")
        if os.path.isfile(p) and (not only_ok or ok.get(run)):
            vals[(R.parts(r)[0], R.parts(r)[1], R.parts(r)[2], r["seed"])] = payload_value(p, R.headline_key(r))
    return vals


NOTES = {"gpb_S5_ppo": "the module this row runs (ObstacleNavigationV5_env) changed after training; "
                       "all 5 seeds are bit-equal over 100 episodes"}      # the auditor, 2026-10-10


def provenance_table(out):
    """cell -> stored hashes -> new hash -> changed modules, for the gate rows that differ in the contract stamp alone."""
    cells = {}
    p = os.path.join(out, "gate900", "verdicts.jsonl")
    for line in open(p, encoding="utf-8"):
        v = json.loads(line)
        if not v.get("provenance_only"):
            continue
        c = v["run"].rsplit("_s", 1)[0]
        e = cells.setdefault(c, {"cell": c, "n": 0, "stored": set(), "new": set(), "changed_modules": set(), "note": NOTES.get(c, "")})
        e["n"] += 1
        e["stored"].add(v["provenance"]["stored_hash"][:8])
        e["new"].add(v["provenance"]["new_hash"][:8])
        e["changed_modules"].update(v["provenance"]["changed_modules"])
    return [dict(e, stored=sorted(e["stored"]), new=sorted(e["new"]), changed_modules=sorted(e["changed_modules"]))
            for _, e in sorted(cells.items())]


def fold_check(out, repo):
    """Offline: how many provenance-only rows have BOTH the stored and the new hash accepted by fold_v3._hash_ok (the repo's rule)."""
    sys.path.insert(0, os.path.join(repo, "experiments"))
    import fold_v3
    n = ok = 0
    for line in open(os.path.join(out, "gate900", "verdicts.jsonl"), encoding="utf-8"):
        v = json.loads(line)
        if v.get("provenance_only"):
            sim, sc, al = v["run"].rsplit("_s", 1)[0].split("_")
            n += 1
            ok += bool(fold_v3._hash_ok(sim, sc, al, v["provenance"]["stored_hash"])[0]
                       and fold_v3._hash_ok(sim, sc, al, v["provenance"]["new_hash"])[0])
    return {"n": n, "both_accepted": ok}


def _head(path, key):
    if not os.path.isfile(path):
        return None
    d = json.load(open(path, encoding="utf-8"))
    return None if "error" in d else d.get(key)


def same_card_floor(runs, out):
    """runs: [(run, headline key)]. How far does GPU 1 move when it repeats seed 900 (repeat900 against gate900)? A noise floor
    to report next to every IsaacLab seed effect (addition D)."""
    per = {}
    for run, key in runs:
        a, b = _head(os.path.join(out, "gate900", run + ".json"), key), _head(os.path.join(out, "repeat900", run + ".json"), key)
        if a is not None and b is not None:
            per[run] = abs(a - b)
    return {"n": len(per), "identical": sum(v == 0 for v in per.values()), "max_headline_delta": max(per.values(), default=0.0), "per_run": per}


def cross_card_table(runs, out):
    """Stored headline against the GPU-1 seed-900 headline for IsaacLab rows: a cross-card reproducibility result of its own."""
    ch, mx, n = {}, 0.0, 0
    for run, key in runs:
        a, b = _head(os.path.join(out, "stored", run + ".json"), key), _head(os.path.join(out, "gate900", run + ".json"), key)
        if a is None or b is None:
            continue
        n += 1
        if a != b:
            ch[run] = [a, b]
        mx = max(mx, abs(a - b))
    return {"n": n, "unchanged": n - len(ch), "max": mx, "changed": ch}


def redraw_values(rows, out, seed, vp):
    """{(sim, sc, al, seed_of_run): headline} of the redraw payloads: CPU rows whose gate passed or was provenance-only, and every
    IsaacLab row that produced a payload."""
    vals = {}
    for r in rows:
        key = (*R.parts(r)[:3], r["seed"])
        p = os.path.join(out, f"seed{seed}", R.run_name(r) + ".json")
        if os.path.isfile(p) and (vp.get(R.run_name(r)) or R.family(r)["il"]):
            vals[key] = payload_value(p, R.headline_key(r))
    return vals


def pair_p(C, al, sc, a, b):
    return S.perm_p(S.seeds_of(C, a, sc, al, "final"), S.seeds_of(C, b, sc, al, "final"))


def report(rows, out, repo, seeds=None):
    """The pre-registered analysis for every redraw seed found under out (901, then 902 if it ran). The top-level keys describe the first
    redraw; `redraws` holds one block per seed; `order_trace` lists every order that differs under any redraw."""
    C = E.cells(E.load())
    stored = stored_headlines(rows, repo)
    gate = phase_headlines(rows, out, "gate900", only_ok=False)
    base = paired_baseline(rows, stored, gate)          # IsaacLab seed effects are paired on GPU 1 (section 7, amendment G)
    vp = {d["run"]: d["ok"] or bool(d.get("provenance_only"))      # amendment C: a contract-stamp-only gate failure still goes to the redraw
          for d in map(json.loads, open(os.path.join(out, "gate900", "verdicts.jsonl")))}
    seeds = seeds or [x for x in (901, 902) if os.path.isdir(os.path.join(out, f"seed{x}"))]
    wall = json.load(open(S.WALL))
    R0 = S.aggregators(C, "final")
    cells, blocks = {}, {}
    for sd in seeds:
        vals = redraw_values(rows, out, sd, vp)
        new, n = substitute(C, vals)
        cells[sd] = new
        lost, gained = invariant_changes(C, new)
        R1 = S.aggregators(new, "final")
        il_fail = [(R.run_name(r), stored[(*R.parts(r)[:3], r["seed"])], gate[(*R.parts(r)[:3], r["seed"])], vals[(*R.parts(r)[:3], r["seed"])])
                   for r in rows if R.family(r)["il"] and not vp.get(R.run_name(r)) and (*R.parts(r)[:3], r["seed"]) in vals]
        blocks[str(sd)] = {
            "n_substituted": n, "delta_per_seed": delta_stats([(base[k], v) for k, v in vals.items()]),
            "delta_by_stack": delta_by_stack(base, vals), "cell_means": cell_mean_stats(base, vals),
            "ordering_changes": [[list(k), a, b] for k, a, b in ordering_changes(C, new)],
            "ordering_changes_substantive": [[list(k), a, b] for k, a, b in ordering_changes(C, new) if is_substantive(a, b)],
            "invariants_lost": [list(k) for k in lost], "invariants_gained": [list(k) for k in gained],
            "leaders": {k: S.leader(v) for k, v in R1.items()},
            "profile": {f"{k[0]}_{k[1]}": v[:3] for k, v in S.profile(new, wall).items()},
            "isaaclab_gate_failures": card_effect(il_fail)}
    first = blocks[str(seeds[0])] if seeds else {}
    il_runs = [(R.run_name(r), R.headline_key(r)) for r in rows if R.family(r)["il"]]
    rep = {"rows": len(rows), "gate_ok": sum(bool(v) for v in vp.values()), "seeds": seeds, "redraws": blocks,
           "leaders_900": {k: S.leader(v) for k, v in R0.items()},
           "profile_900": {f"{k[0]}_{k[1]}": v[:3] for k, v in S.profile(C, wall).items()},
           "order_trace": order_trace(C, cells),
           "ppo_S1_gpb_vs_il_p": {"900": pair_p(C, "ppo", "S1", "gpb", "il"), **{str(sd): pair_p(c, "ppo", "S1", "gpb", "il") for sd, c in cells.items()}},
           "ppo_S1_il_seeds": {"900": list(S.seeds_of(C, "il", "S1", "ppo", "final")),
                               **{str(sd): list(S.seeds_of(c, "il", "S1", "ppo", "final")) for sd, c in cells.items()}},
           "provenance_only": {"table": provenance_table(out), "fold_v3": fold_check(out, repo)},
           "cross_card_headline": cross_card_table(il_runs, out),
           "gpu1_repeat": same_card_floor(il_runs, out) if os.path.isdir(os.path.join(out, "repeat900")) else None}
    for k, v in first.items():                      # keep the first redraw's keys at the top level
        rep.setdefault(k, v)
    rep["leaders_901"] = first.get("leaders")
    rep["profile_901"] = first.get("profile")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=os.path.join(HERE, "e1_final_manifest.csv"))
    ap.add_argument("--repo", default=E.ROOT)
    a = ap.parse_args(argv)
    rep = report(R.load_manifest(a.manifest), a.out, a.repo)
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, sort_keys=True)
    print(json.dumps({k: rep[k] for k in ("rows", "gate_ok", "n_substituted", "delta_per_seed", "ordering_changes",
                                          "invariants_lost", "invariants_gained")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
