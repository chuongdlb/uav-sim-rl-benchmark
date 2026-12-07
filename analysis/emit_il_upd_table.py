#!/usr/bin/env python3
"""emit_il_upd_table.py: update against data on IsaacLab S3 (r92 R3, the PI 2026-11-17; fig4 kit items U and U3).

Five groups of ten IsaacLab S3 PPO runs under the shared recipe (batch 256, orthogonal initialization, absclip reward), every value the
gated Track of 100 episodes at evaluation seed 900, all scored by the redraw-fixed evaluator fe932660 (the fig4 plans' evaluator pin):
  base5   the 20 M runs of the S3 budget table (v6_s3_20m_il) re-scored at their 5 M checkpoint   (v6_fig4_base_s3/eval_points/*.5M.json)
  u1      128 x 32, 10 epochs, 5 M: rollouts of 4,096, twice as many rollouts, the gradient steps of 5 M      (v6_fig4_upd/eval_final)
  u2      128 x 64, 20 epochs, 5 M: the rollouts of 5 M, twice the gradient steps                            (v6_fig4_upd/eval_final)
  u3      256 x 32, 10 epochs, 5 M: rollouts of 8,192 as at 5 M, the per-env length halved, on card 1         (fig4_upd3/eval_final)
  base10  the same 20 M runs re-scored at their 10 M checkpoint                                       (v6_fig4_base_s3/eval_points/*.10M.json)
u1, u2 and base ran on card 0. The re-scored base points must equal the stored budget-table payloads (v6_s3_20m_il/eval_points) on the
headline; a difference is refused. The arms' finals are their 5 M ends.

Tests: the groups are separate trainings, so each comparison is 10 v 10 independent runs, exact two-sided permutation test on the
difference of means over all C(20, 10) splits (judge_r2.perm_test); detected = p < 0.05 and |difference| >= 10 points.

A payload is REFUSED (nothing is written) unless its evaluation seed is 900, n and episodes are 100, the jitter is 0.1, the headline is a
number in 0-100, it is an S3 PPO payload of IsaacLab of its seed, its training fields (envs, per-env length, batch, timesteps) are its
arm's, its checkpoint is its run's (final_model.zip, or the step checkpoint of its point), and the last verdict row of its job carries
OK and the payload's sha256. Each arm's runs must have trained on its card (train__ verdict rows). The plans (plan_fig4_upd.json,
plan_fig4_upd3_c1.json, plan_fig4_base_s3.json, read from branch main or --plans-dir) must give the same envs, per-env length, epochs
and gradient steps as ARMS below, and pin the evaluator fe932660.

    .venv/bin/python analysis/emit_il_upd_table.py            # rebuild tables/il_upd.json and print the two blocks
    .venv/bin/python analysis/emit_il_upd_table.py --check    # rebuild in memory; exit 1 if the json or a block differs
    .venv/bin/python analysis/emit_il_upd_table.py --paste    # write tables/il_upd.json and the two supplementary blocks
Blocks (supplementary.tex): %% V6_IL_UPD_ARMS_BEGIN ... END (stab:il_upd) and %% V6_IL_UPD_TESTS_BEGIN ... END (stab:il_upd_tests).
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
METRIC = "track_success_rate_gated"
ATTAIN = 50.0
ALPHA, MARGIN = 0.05, 10.0
BATCH = 256
SEEDS = tuple(range(1, 11))
EVALUATOR = "fe932660"
PLAN_PATH = "analysis/inputs/il_r2/fig4"
ORDER = ("base5", "u1", "u2", "u3", "base10")
ARMS = {
    "base5": dict(tree="v6_fig4_base_s3", stored="v6_s3_20m_il", run="il_S3_ppo_20m_s{s}", point="5M", ckpt="ppo_4999680_steps.zip",
                  num_envs=128, n_steps=64, n_epochs=10, timesteps=20_000_000, card=None, plan="plan_fig4_base_s3.json",
                  name="5\\,M point", rollouts_note="the budget runs at 5\\,M"),
    "u1": dict(tree="v6_fig4_upd", run="il_S3_ppo_u1_s{s}", num_envs=128, n_steps=32, n_epochs=10, timesteps=5_000_000, card=0,
               plan="plan_fig4_upd.json", name="Twice the rollouts"),
    "u2": dict(tree="v6_fig4_upd", run="il_S3_ppo_u2_s{s}", num_envs=128, n_steps=64, n_epochs=20, timesteps=5_000_000, card=0,
               plan="plan_fig4_upd.json", name="Twice the gradient steps"),
    "u3": dict(tree="fig4_upd3", run="il_S3_ppo_u3_s{s}", num_envs=256, n_steps=32, n_epochs=10, timesteps=5_000_000, card=1,
               plan="plan_fig4_upd3_c1.json", name="Twice the environments"),
    "base10": dict(tree="v6_fig4_base_s3", stored="v6_s3_20m_il", run="il_S3_ppo_20m_s{s}", point="10M", ckpt="ppo_9999360_steps.zip",
                   num_envs=128, n_steps=64, n_epochs=10, timesteps=20_000_000, card=None, plan="plan_fig4_base_s3.json",
                   name="10\\,M point"),
}
COMPARE = (("u1", "base5"), ("u2", "base5"), ("u3", "base5"), ("u1", "base10"), ("u2", "base10"), ("u3", "base10"),
           ("u1", "u2"), ("u3", "u1"), ("u3", "u2"))
BLOCKS = {"arms": ("%% V6_IL_UPD_ARMS_BEGIN", "%% V6_IL_UPD_ARMS_END"), "tests": ("%% V6_IL_UPD_TESTS_BEGIN", "%% V6_IL_UPD_TESTS_END")}


class Refuse(Exception):
    pass


def repo_root(start=HERE):
    d = os.path.abspath(start)
    while not os.path.exists(os.path.join(d, ".git")):          # a directory in a clone, a file in a worktree
        up = os.path.dirname(d)
        if up == d:
            raise RuntimeError("no .git above " + start)
        d = up
    return d


ROOT = repo_root()
TABLE = os.path.join(HERE, "tables", "il_upd.json")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------------------------- the test (judge_r2.perm_test)
def perm_test(a, b):
    """Exact two-sided permutation test on mean(a) - mean(b) -> (difference, p): the share of all splits of the pooled values whose
    |difference| >= the observed one (ties counted, tolerance 1e-9)."""
    n, m = len(a), len(b)
    pool = list(a) + list(b)
    tot = sum(pool)
    obs = sum(a) / n - sum(b) / m
    hit = cnt = 0
    for idx in itertools.combinations(range(n + m), n):
        sa = sum(pool[i] for i in idx)
        cnt += 1
        hit += abs(sa / n - (tot - sa) / m) >= abs(obs) - 1e-9
    return obs, hit / cnt


def detected(diff, p):
    return bool(p < ALPHA and abs(diff) >= MARGIN - 1e-9)


# ---------------------------------------------------------------------------------------------- reading
def rollout(arm):
    return ARMS[arm]["num_envs"] * ARMS[arm]["n_steps"]


def updates(arm):
    """(transitions, rollouts completed, gradient steps) of the policy scored: a point checkpoint has completed floor(step / rollout)
    rollouts; a 5 M final has run until the budget was reached, ceil(5 M / rollout) rollouts."""
    a, r = ARMS[arm], rollout(arm)
    if "point" in a:
        step = int(re.match(r"^ppo_(\d+)_steps\.zip$", a["ckpt"]).group(1))
        k = step // r
    else:
        step = a["timesteps"]
        k = math.ceil(step / r)
    return step, k, k * a["n_epochs"] * (r // BATCH)


def read_plans(plans_dir=None):
    """{plan file: (dict, sha256 of its bytes)} from --plans-dir, or from branch main of this repository."""
    out = {}
    for f in sorted({a["plan"] for a in ARMS.values()}):
        if plans_dir:
            raw = open(os.path.join(plans_dir, f), "rb").read()
        else:
            raw = subprocess.run(["git", "-C", ROOT, "show", f"main:{PLAN_PATH}/{f}"], capture_output=True, check=True).stdout
        out[f] = (json.loads(raw.decode("utf-8")), sha256_bytes(raw))
    return out


def check_plans(plans):
    for arm in ORDER:
        a = ARMS[arm]
        plan = plans[a["plan"]][0]
        if not str(plan.get("pins", {}).get("evaluator", {}).get("sha256", "")).startswith(EVALUATOR):
            raise Refuse(f"{a['plan']}: the evaluator pin is not {EVALUATOR}")
        if a["card"] is not None and plan.get("card") != a["card"]:
            raise Refuse(f"{a['plan']}: card {plan.get('card')!r}, not {a['card']}")
        for s in SEEDS:
            r = next((x for x in plan["runs"] if x["name"] == a["run"].format(s=s)), None)
            if r is None:
                raise Refuse(f"{a['plan']}: no run {a['run'].format(s=s)}")
            got = (r["num_envs"], r["n_steps"], r.get("n_epochs", 10), r["batch_size"], r["timesteps"], r["seed"], r["scenario"], r["metric"])
            want = (a["num_envs"], a["n_steps"], a["n_epochs"], BATCH, a["timesteps"], s, "S3", METRIC)
            if got != want:
                raise Refuse(f"{a['plan']} {r['name']}: (envs, length, epochs, batch, timesteps, seed, scenario, metric) {got}, not {want}")
            if "point" not in a and r["grad_steps"] != updates(arm)[2]:
                raise Refuse(f"{a['plan']} {r['name']}: grad_steps {r['grad_steps']}, not {updates(arm)[2]}")


def _verdicts(tree_dir, cache):
    if tree_dir not in cache:
        last = {}
        p = os.path.join(tree_dir, "verdicts.jsonl")
        if os.path.isfile(p):
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    if "verdict" in d:
                        last[d["id"]] = d
        cache[tree_dir] = last
    return cache[tree_dir]


def read_value(campaign, arm, s, vcache):
    a = ARMS[arm]
    run = a["run"].format(s=s)
    if "point" in a:
        rel, job = f"{a['tree']}/eval_points/{run}.{a['point']}.json", f"point_{a['point']}__{run}"
    else:
        rel, job = f"{a['tree']}/eval_final/{run}.json", f"final__{run}"
    path = os.path.join(campaign, rel)
    if not os.path.isfile(path):
        raise Refuse(f"{rel}: missing")
    raw = open(path, "rb").read()
    h = sha256_bytes(raw)
    v = _verdicts(os.path.join(campaign, a["tree"]), vcache).get(job)
    if not (v and v.get("verdict") == "OK" and v.get("payload_sha256") == h):
        raise Refuse(f"{rel}: the last verdict of {job} is not OK with this payload's sha256")
    d = json.loads(raw.decode("utf-8"))
    val = d.get(METRIC)
    checks = [(d.get("eval_seed") == 900, "evaluation seed"), (d.get("n") == 100 and d.get("episodes") == 100, "n / episodes"),
              (d.get("spawn_jitter") == 0.1, "spawn jitter"),
              (isinstance(val, (int, float)) and not isinstance(val, bool) and 0.0 <= val <= 100.0, f"headline {METRIC}"),
              ((d.get("sim"), d.get("scenario"), d.get("train_algo")) == ("il", "S3", "ppo"), "not an IsaacLab S3 PPO payload"),
              (d.get("train_seed") == s, "train seed"),
              ((d.get("train_num_envs"), d.get("train_n_steps"), d.get("train_batch_size"), d.get("train_timesteps"))
               == (a["num_envs"], a["n_steps"], BATCH, a["timesteps"]), "training fields")]
    for ok, what in checks:
        if not ok:
            raise Refuse(f"{rel}: {what}")
    parts = str(d.get("ckpt", "")).split("/")
    want = a.get("ckpt", "final_model.zip")
    if parts[-1] != want or run not in parts[:-1]:
        raise Refuse(f"{rel}: checkpoint {d.get('ckpt')!r} is not {want} of {run}")
    if a["card"] is not None:
        t = _verdicts(os.path.join(campaign, a["tree"]), vcache).get(f"train__{run}")
        if not (t and t.get("verdict") == "OK" and t.get("card") == a["card"]):
            raise Refuse(f"{a['tree']}: train__{run} is not OK on card {a['card']}")
    row = {"value": float(val), "source": rel, "sha256": h}
    if "stored" in a:                                                   # gate E: the re-scored point equals the stored one
        srel = f"{a['stored']}/eval_points/{run}.{a['point']}.json"
        sp = os.path.join(campaign, srel)
        if not os.path.isfile(sp):
            raise Refuse(f"{srel}: missing (the re-scored base cannot be compared with the stored point)")
        sv = json.load(open(sp, encoding="utf-8")).get(METRIC)
        if sv != val:
            raise Refuse(f"{rel}: re-scored {val} differs from the stored {srel} {sv}")
        row["stored"] = srel
    return row


def build(campaign, plans_dir=None):
    plans = read_plans(plans_dir)
    check_plans(plans)
    vcache, arms = {}, {}
    for arm in ORDER:
        rows = {s: read_value(campaign, arm, s, vcache) for s in SEEDS}
        vals = [rows[s]["value"] for s in SEEDS]
        step, k, g = updates(arm)
        arms[arm] = {"name": ARMS[arm]["name"], "num_envs": ARMS[arm]["num_envs"], "n_steps": ARMS[arm]["n_steps"],
                     "n_epochs": ARMS[arm]["n_epochs"], "rollout": rollout(arm), "transitions": step, "rollouts": k, "grad_steps": g,
                     "card": ARMS[arm]["card"], "n": len(vals), "mean": sum(vals) / len(vals), "n_attain": sum(v >= ATTAIN for v in vals),
                     "seeds": {str(s): rows[s]["value"] for s in SEEDS},
                     "sources": {str(s): {k2: rows[s][k2] for k2 in ("source", "sha256", "stored") if k2 in rows[s]} for s in SEEDS}}
    tests = []
    for x, y in COMPARE:
        diff, p = perm_test([arms[x]["seeds"][str(s)] for s in SEEDS], [arms[y]["seeds"][str(s)] for s in SEEDS])
        tests.append({"a": x, "b": y, "diff": diff, "p": p, "detected": detected(diff, p)})
    return {"metric": METRIC, "attain": ATTAIN, "rule": {"alpha": ALPHA, "margin": MARGIN, "test": "exact two-sided permutation, 10 v 10"},
            "evaluator": EVALUATOR, "plans": {f: h for f, (_, h) in plans.items()}, "arms": arms, "order": list(ORDER), "tests": tests,
            "min_p": 2 / math.comb(20, 10),
            "note": "IsaacLab S3 PPO, shared recipe; u1/u2/u3 are 5 M runs (finals), base5/base10 the S3 budget runs re-scored at 5 and "
                    "10 M by the same evaluator; 100 episodes, evaluation seed 900."}


def dumps(t):
    return json.dumps(t, indent=1, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------------------------- the blocks
def h1(x):
    return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def signed(x):
    s = h1(abs(x))
    return "0.0" if s == "0.0" else f"${'+' if x > 0 else '-'}{s}$"


def pval(p):
    s = str(Decimal(repr(p)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
    if s != "0.000":
        return s
    s = str(Decimal(repr(p)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    return s if s != "0.0000" else "$<0.0001$"


def comma(n):
    return f"{n:,}".replace(",", "{,}")


def budget(step):
    """The budget a policy was trained to: a checkpoint lies within one rollout below it, a final at or just above it."""
    m = round(step / 1e6)
    if abs(step - m * 1e6) > 8192:
        raise ValueError(f"{step} transitions are not within one rollout of a whole budget")
    return f"{m}\\,M"


def seeds_text(a):
    on = [s for s in SEEDS if a["seeds"][str(s)] >= ATTAIN]
    return "none" if not on else "all" if len(on) == len(SEEDS) else ", ".join(map(str, on))


def rows_arms(t):
    out = []
    for arm in t["order"]:
        a = t["arms"][arm]
        budget(a["transitions"])                       # refuses a policy that is not within one rollout of a whole budget
        out.append(f"{a['name']} & ${a['num_envs']}\\times{a['n_steps']}$ & {a['n_epochs']} & {comma(a['rollouts'])} & "
                   f"{comma(a['grad_steps'])} & {h1(a['mean'])} & {a['n_attain']}/{a['n']} & {seeds_text(a)} \\\\")
    return "\n".join(out)


def rows_tests(t):
    return "\n".join(f"{t['arms'][r['a']]['name']} & {t['arms'][r['b']]['name']} & {signed(r['diff'])} & {pval(r['p'])} & "
                     f"{'yes' if r['detected'] else 'no'} \\\\" for r in t["tests"])


EMIT = {"arms": rows_arms, "tests": rows_tests}


def block(text, begin, end):
    i, j = text.find(begin), text.find(end)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"no {begin} ... {end} block")
    k = text.index("\n", i) + 1
    return text[k:j].rstrip("\n"), k, j


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--paste", action="store_true")
    ap.add_argument("--campaign", default=os.path.join(ROOT, "results", "campaign"))
    ap.add_argument("--plans-dir", default=None, help="read the three plans from this directory instead of branch main")
    ap.add_argument("--table", default=TABLE)
    ap.add_argument("--supp", default=SUPP)
    a = ap.parse_args(argv)
    try:
        t = build(a.campaign, a.plans_dir)
    except Refuse as e:
        print("REFUSE:", e)
        return 1
    text = dumps(t)
    line = "; ".join(f"{arm} {h1(t['arms'][arm]['mean'])} ({t['arms'][arm]['n_attain']}/10)" for arm in ORDER)
    if not (a.check or a.paste):
        print(line)
        for name, fn in EMIT.items():
            print(f"-- {name}\n{fn(t)}")
        return 0
    supp = open(a.supp, encoding="utf-8").read()
    if a.check:
        bad = []
        if not (os.path.isfile(a.table) and open(a.table, encoding="utf-8").read() == text):
            bad.append("tables/il_upd.json differs from a rebuild")
        for name, fn in EMIT.items():
            if block(supp, *BLOCKS[name])[0] != fn(t):
                bad.append(f"block {name} differs")
        for b in bad:
            print("XX", b)
        print(f"{line}; --check: {'OK' if not bad else 'FAIL'}")
        return 1 if bad else 0
    with open(a.table, "w", encoding="utf-8") as f:
        f.write(text)
    for name, fn in EMIT.items():
        cur, k, j = block(supp, *BLOCKS[name])
        supp = supp[:k] + fn(t) + "\n" + supp[j:]
    with open(a.supp, "w", encoding="utf-8") as f:
        f.write(supp)
    print(f"wrote {a.table} and the two blocks: {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
