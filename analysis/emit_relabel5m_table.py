#!/usr/bin/env python3
"""emit_relabel5m_table.py: ProjectAirSim S3 TD3 with kills relabeled as terminations, trained to 5 M (r92 R7, the PI 2026-11-17 on branch main, judged there by judge_relabel5m.py).

Reads analysis/inputs/campaign/relabel5m_scores/score/{final,best,rl5m}_s{1.5}.json (nothing is written there) and the stored matrix pas S3 TD3
seeds (resultsV4/per_seed.csv for the final rule and rl_5000000, resultsV4/v5rule/per_seed.csv for the best rule). Per checkpoint: the
five relabeled values against the five matrix values, exact two-sided permutation test over all C(10, 5) splits, detected = p < 0.05
and |difference| >= 10 points; attained = some seed >= 50, reliable = every seed (rubric_v6.ATTAIN).

A payload is REFUSED unless the last row of its job in the tree's verdicts.jsonl is OK with its sha256, its scorer is the matrix pas S3
TD3 evaluator (sha256 1996e230...), its plant contract hash is 87857e048e1c204f, it is a pas S3 TD3 absclip payload at evaluation
seed 900 with 100 episodes, n 100 and jitter 0.1, and its checkpoint is seed s's final_model.zip, best_eval_model/best_model.zip or
ckpt/rl_5000000_steps.zip. A stored matrix row is refused unless its metric is track_success_rate_gated.

    .venv/bin/python analysis/emit_relabel5m_table.py            # print the block
    .venv/bin/python analysis/emit_relabel5m_table.py --check    # exit 1 if tables/relabel5m.json or the block differs
    .venv/bin/python analysis/emit_relabel5m_table.py --paste    # write tables/relabel5m.json and the block
Block (supplementary.tex): %% V6_RELABEL5M_BEGIN ... END (stab:relabel5m).
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
METRIC = "track_success_rate_gated"
SCORER = "1996e23095d410bd97759dc178c8e85babf02d4644db6012d8675e7820d3f213"
CONTRACT = "87857e048e1c204f"
SEEDS = (1, 2, 3, 4, 5)
ATTAIN, ALPHA, MARGIN = 50.0, 0.05, 10.0
CKPTS = (("final", "final_model.zip", "final"), ("best", "best_model.zip", "best"), ("rl5m", "rl_5000000_steps.zip", "final"))
LABEL = {"final": "Final", "best": "Best", "rl5m": "5\\,M step checkpoint"}
TREE = os.path.join("results", "campaign", "relabel5m_scores")
BLOCK = ("%% V6_RELABEL5M_BEGIN", "%% V6_RELABEL5M_END")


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
TABLE = os.path.join(HERE, "tables", "relabel5m.json")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")


def perm_test(a, b):
    """Exact two-sided permutation test on mean(a) - mean(b) -> (difference, p)."""
    pool, k = list(a) + list(b), len(a)
    tot, obs = sum(pool), sum(a) / len(a) - sum(b) / len(b)
    hit = cnt = 0
    for idx in itertools.combinations(range(len(pool)), k):
        s = sum(pool[i] for i in idx)
        cnt += 1
        hit += abs(s / k - (tot - s) / (len(pool) - k)) >= abs(obs) - 1e-9
    return obs, hit / cnt


def problems(d, ckpt, s):
    bad = []
    if (d.get("scorer") or {}).get("sha256") != SCORER:
        bad.append("scorer is not the matrix pas S3 TD3 evaluator")
    if (d.get("contract") or {}).get("contract_hash") != CONTRACT:
        bad.append("contract hash")
    for k, w in (("sim", "pas"), ("scenario", "S3"), ("algo", "td3"), ("reward_mode", "absclip"), ("eval_seed", 900),
                 ("spawn_jitter", 0.1), ("episodes", 100), ("n", 100)):
        if d.get(k) != w:
            bad.append(f"{k} {d.get(k)!r}, not {w!r}")
    path = str(d.get("ckpt", ""))
    if (os.path.basename(path) != ckpt or f"_s{s}/" not in path or (ckpt == "best_model.zip" and "/best_eval_model/" not in path)
            or (ckpt.startswith("rl_") and "/ckpt/" not in path)):
        bad.append(f"checkpoint {path!r} is not seed {s}'s {ckpt}")
    v = d.get(METRIC)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 100.0:
        bad.append(f"no headline {METRIC} in 0-100")
    if "error" in d:
        bad.append("error record")
    return bad


def verdicts(tree):
    last = {}
    p = os.path.join(tree, "verdicts.jsonl")
    if os.path.isfile(p):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if "verdict" in d:
                    last[d["id"]] = d
    return last


def stored(root, rule):
    p = os.path.join(root, "resultsV4", *(("v5rule",) if rule == "best" else ()), "per_seed.csv")
    rows = {int(r["seed"]): r for r in csv.DictReader(open(p, encoding="utf-8")) if r["cell"] == "pas_S3_td3"}
    if sorted(rows) != list(SEEDS) or any(r["metric"] != METRIC for r in rows.values()):
        raise Refuse(f"{os.path.relpath(p, root)}: pas_S3_td3 is not five {METRIC} rows")
    return [float(rows[s]["value"]) for s in SEEDS], os.path.relpath(p, root)


def build(root=ROOT, tree=None):
    tree = tree or os.path.join(root, TREE)
    vs = verdicts(tree)
    out = {"checkpoints": {}, "order": [c[0] for c in CKPTS], "rule": {"alpha": ALPHA, "margin": MARGIN, "attain": ATTAIN}}
    for name, ckpt, rule in CKPTS:
        vals, src = [], {}
        for s in SEEDS:
            job = f"{name}_s{s}"
            p = os.path.join(tree, "score", f"{job}.json")
            if not os.path.isfile(p):
                raise Refuse(f"score/{job}.json missing")
            raw = open(p, "rb").read()
            h = hashlib.sha256(raw).hexdigest()
            v = vs.get(job)
            if not (v and v.get("verdict") == "OK" and v.get("payload_sha256") == h):
                raise Refuse(f"score/{job}.json: the last verdict of {job} is not OK with this payload's sha256")
            d = json.loads(raw.decode("utf-8"))
            bad = problems(d, ckpt, s)
            if bad:
                raise Refuse(f"score/{job}.json: {bad[:2]}")
            vals.append(float(d[METRIC]))
            src[str(s)] = h
        mat, mat_src = stored(root, rule)
        diff, p = perm_test(vals, mat)
        out["checkpoints"][name] = {"values": vals, "mean": sum(vals) / len(vals), "matrix": mat, "matrix_source": mat_src,
                                    "matrix_mean": sum(mat) / len(mat), "diff": diff, "p": p,
                                    "detected": bool(p < ALPHA and abs(diff) >= MARGIN - 1e-9),
                                    "attained": max(vals) >= ATTAIN, "reliable": min(vals) >= ATTAIN, "sha256": src}
    return out


def dumps(t):
    return json.dumps(t, indent=1, sort_keys=True) + "\n"


def h1(x):
    return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def pval(p):
    return str(Decimal(repr(p)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def rows_block(t):
    out = []
    for name in t["order"]:
        c = t["checkpoints"][name]
        sign = "+" if c["diff"] > 0 else "-"
        out.append(f"{LABEL[name]} & " + " & ".join(f"{v:g}" for v in c["values"]) + f" & {h1(c['mean'])} & {h1(c['matrix_mean'])} & "
                   f"${sign}{h1(abs(c['diff']))}$ & {pval(c['p'])} & {'yes' if c['detected'] else 'no'} \\\\")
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
    if not (a.check or a.paste):
        print(rows)
        return 0
    supp = open(a.supp, encoding="utf-8").read()
    if a.check:
        bad = []
        if not (os.path.isfile(a.table) and open(a.table, encoding="utf-8").read() == text):
            bad.append("tables/relabel5m.json differs from a rebuild")
        if block(supp)[0] != rows:
            bad.append("block V6_RELABEL5M differs")
        for b in bad:
            print("XX", b)
        print("--check:", "OK" if not bad else "FAIL")
        return 1 if bad else 0
    with open(a.table, "w", encoding="utf-8") as f:
        f.write(text)
    _, k, j = block(supp)
    with open(a.supp, "w", encoding="utf-8") as f:
        f.write(supp[:k] + rows + "\n" + supp[j:])
    print(f"wrote {a.table} and the block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
