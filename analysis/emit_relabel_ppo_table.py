#!/usr/bin/env python3
"""emit_relabel_ppo_table.py: S3 PPO with the episode-end label of a kill switched (label-flip arm, registration prereg/labelflip/PREREG.md,
judged by labelflip/judge.py).

Flightmare relabels its kills as truncations and ProjectAirSim as terminations. Reads the scored run trees under
results/campaign/labelflip_pull/ (one Flightmare tree and two ProjectAirSim trees; nothing is written there) through judge.py's own reader and per-run checks
(scoring contract and G3), and the stored matrix seeds of fm_S3_ppo and pas_S3_ppo (resultsV4/per_seed.csv for the final rule,
resultsV4/v5rule/per_seed.csv for the best rule). A run that fails a judge check, or a stored row that differs from judge.COMP, is REFUSED.
Per stack and checkpoint: the five values against the five matrix values, exact two-sided permutation p over C(10,5), detected = p < 0.05
and |difference| >= 10 points (the detection rule of the main article; the lever family uses this, not the judge's direction clause,
which agrees here); seeds attained = seeds at or above 50; kills relabeled in training per seed (meta.json label_switch.live).

    .venv/bin/python analysis/emit_relabel_ppo_table.py            # print the block
    .venv/bin/python analysis/emit_relabel_ppo_table.py --check    # exit 1 if tables/relabel_ppo.json or the block differs
    .venv/bin/python analysis/emit_relabel_ppo_table.py --paste    # write tables/relabel_ppo.json and the block
Block (supplementary.tex): %% V6_RELABEL_PPO_BEGIN ... END (stab:relabel_ppo).
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (os.path.join(HERE, "labelflip"), os.path.join(HERE, os.pardir, "labelflip")):   # the repo tree, and the release tree (labelflip/ at its top)
    if os.path.isfile(os.path.join(_d, "judge.py")):
        sys.path.insert(0, _d)
        break
import judge as J  # noqa: E402
from emit_relabel5m_table import h1, pval, repo_root  # noqa: E402

ROOT = repo_root()
TABLE = os.path.join(HERE, "tables", "relabel_ppo.json")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
PULL = os.path.join("results", "campaign", "labelflip_pull")
STACKS = ("fm", "pas")   # each stack's scored trees are the subfolders <stack>_* of the pull folder that hold eval_final/
NAME = {"fm": "Flightmare", "pas": "ProjectAirSim"}
LABEL = {"fm": "truncations", "pas": "terminations"}
BLOCK = ("%% V6_RELABEL_PPO_BEGIN", "%% V6_RELABEL_PPO_END")
SEEDS = [1, 2, 3, 4, 5]


class Refuse(Exception):
    pass


def stored(root, stack, rule):
    p = os.path.join(root, "resultsV4", *(("v5rule",) if rule == "best" else ()), "per_seed.csv")
    rows = {int(r["seed"]): r for r in csv.DictReader(open(p, encoding="utf-8")) if r["cell"] == f"{stack}_S3_ppo"}
    if sorted(rows) != SEEDS or any(r["metric"] != J.METRIC or r["contract_hash"] != J.HASH[stack] for r in rows.values()):
        raise Refuse(f"{os.path.relpath(p, root)}: {stack}_S3_ppo is not five {J.METRIC} rows at contract {J.HASH[stack]}")
    vals = [float(rows[s]["value"]) for s in SEEDS]
    if vals != J.COMP[stack]:
        raise Refuse(f"{stack} {rule}: the stored matrix seeds {vals} differ from the registered comparator {J.COMP[stack]}")
    return vals


def build(root=ROOT):
    out = {"stacks": {}, "rule": {"alpha": 0.05, "margin": 10.0, "attain": 50.0}}
    pull = os.path.join(root, PULL)
    for stack in STACKS:
        dirs = sorted(os.path.join(pull, t) for t in os.listdir(pull) if t.startswith(stack + "_") and os.path.isdir(os.path.join(pull, t, "eval_final")))
        if not dirs:
            raise Refuse(f"no {stack}_* tree with eval_final/ under {PULL}")
        st = {"checkpoints": {}, "relabeled": None}
        for which in ("final", "best"):
            pay = J.read(dirs, which, stack)
            if sorted(pay) != SEEDS:
                raise Refuse(f"{stack} {which}: seeds {sorted(pay)}, not 1-5")
            rel = {}
            for s in SEEDS:
                bad, ne = J.run_problems(stack, which, pay[s])
                if bad or ne:
                    raise Refuse(f"{stack} {which} s{s}: {bad[:2] or ['label not exercised']}")
                rel[s] = pay[s]["_relabelled"]
            if which == "final":
                st["relabeled"] = [rel[s] for s in SEEDS]
            vals = [float(pay[s][J.METRIC]) for s in SEEDS]
            mat = stored(root, stack, which)
            p = J.perm_p(vals, mat)
            diff = sum(vals) / 5 - sum(mat) / 5
            st["checkpoints"][which] = {"values": vals, "mean": sum(vals) / 5, "matrix": mat, "matrix_mean": sum(mat) / 5, "diff": diff, "p": p,
                                        "detected": bool(p < 0.05 and abs(diff) >= 10 - 1e-9),
                                        "attained": sum(v >= 50 for v in vals), "matrix_attained": sum(v >= 50 for v in mat)}
        out["stacks"][stack] = st
    return out


def dumps(t):
    return json.dumps(t, indent=1, sort_keys=True) + "\n"


def rows_block(t):
    out = []
    for stack in ("fm", "pas"):
        st = t["stacks"][stack]
        for i, which in enumerate(("final", "best")):
            c = st["checkpoints"][which]
            sign = "+" if c["diff"] > 0 else ("-" if c["diff"] < 0 else "+")
            head = f"{NAME[stack]}, kills as {LABEL[stack]}" if i == 0 else ""
            out.append(f"{head} & {which.capitalize()} & " + " & ".join(f"{v:g}" for v in c["values"])
                       + f" & {h1(c['mean'])} & {h1(c['matrix_mean'])} & ${sign}{h1(abs(c['diff']))}$ & {pval(c['p'])} & {'yes' if c['detected'] else 'no'} \\\\")
        out.append(" & Kills & " + " & ".join(f"{n:,}".replace(",", "{,}") for n in st["relabeled"]) + " & & & & & \\\\")
        if stack == "fm":
            out.append("\\midrule")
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
            bad.append("tables/relabel_ppo.json differs from a rebuild")
        if block(supp)[0] != rows:
            bad.append("block V6_RELABEL_PPO differs")
        for b in bad:
            print("FAIL", b)
        print("--check:", "OK" if not bad else f"{len(bad)} FAIL")
        return 1 if bad else 0
    open(a.table, "w", encoding="utf-8").write(text)
    _, k, j = block(supp)
    open(a.supp, "w", encoding="utf-8").write(supp[:k] + rows + "\n" + supp[j:])
    print("pasted", os.path.relpath(a.table, a.root), "and the block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
