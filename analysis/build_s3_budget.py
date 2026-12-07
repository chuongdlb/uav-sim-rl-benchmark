#!/usr/bin/env python3
"""build_s3_budget.py: the S3 budget table (r91 part B, the PI 2026-11-16): S3 PPO under the shared recipe on the five stacks, every
run scored at its 5, 10, 15 and 20 M checkpoints (100 episodes, evaluation seed 900, headline track_success_rate_gated).

Re-run it as points arrive: a point that is not scored yet is absent from the table (the emitter prints a dash) and every cell
carries its own n. Reads the pulled campaign trees directly (--campaign, default <repo>/analysis/inputs/campaign; nothing is written
there) and writes analysis/inputs/tables/s3_budget.json.

    .venv/bin/python analysis/build_s3_budget.py             # write tables/s3_budget.json
    .venv/bin/python analysis/build_s3_budget.py --check     # rebuild in memory; exit 1 if the stored table differs

A payload is REFUSED (the build stops, nothing is written) unless
  * its evaluation seed is 900, n and episodes are 100, the spawn jitter is 0.1, and track_success_rate_gated is a number in 0-100,
  * it is an S3 PPO payload of its stack, its checkpoint lies in the run's own directory and is the checkpoint of its budget
    (rl_<B>000000_steps.zip; IsaacLab ppo_<step>_steps.zip within one rollout below B M; final_model.zip for a 20 M final),
  * the LAST verdict row of its job in the tree's verdicts.jsonl (then its other verdicts*.jsonl files, as verdicts_resume.jsonl)
    is OK and carries the payload's sha256.
Two payloads for one stack, seed and budget are refused unless they agree (the checkpoint evaluation is preferred to the final).

Per stack and budget: n, mean, seeds at or above 50 (the rubric's attained threshold, rubric_v6.ATTAIN). One test, with the number
of pairs and the smallest p that number can reach:
  paired   the runs scored at both budgets, exact two-sided sign-flip test on the mean paired difference, 5 M against 10, 15, 20 M.
detected = p < 0.05 and |difference| >= 10 points, the thresholds of the paper's detection rule. Five pairs cannot go below
p = 0.0625, so a five-run stack (Flightmare) is reported by its effect only. The new runs are NOT compared with the stored matrix
cells (r91 review, 2026-11-16): seeds 1-5 of the budget runs repeat the matrix runs' seeds, bit for bit on the CPU-bound stacks,
so the two sets are the same trajectories up to 5 M and a two-sample test of them is not a test of independent samples.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STACKS = ("gpb", "cf", "fm", "il", "pas")
BUDGETS = ("5M", "10M", "15M", "20M")
STEP = {"5M": 5_000_000, "10M": 10_000_000, "15M": 15_000_000, "20M": 20_000_000}
METRIC = "track_success_rate_gated"
ATTAIN = 50.0
ALPHA, MARGIN = 0.05, 10.0
IL_ROLLOUT = 8192                                  # an IsaacLab checkpoint lies at most one rollout below its budget (4,999,680 for 5 M)


def _runs():
    """{stack: {seed: [(tree relative to the campaign root, run name), ...]}}: where each planned run's payloads are pulled to."""
    v2 = "host_B2_budget_sync/data"
    out = {"gpb": {s: [("s3_20m_cpu", f"gpb_S3_ppo_20m_s{s}")] for s in range(1, 11)},
           "fm": {s: [("s3_20m_cpu", f"fm_S3_ppo_20m_s{s}")] for s in range(1, 6)},
           "il": {s: [("v6_s3_20m_il", f"il_S3_ppo_20m_s{s}")] for s in range(1, 11)},
           "cf": {s: [("v6_s3_budget_cf", f"cf_S3_ppo_bud_host_A_s{s}")] for s in (1, 2, 3)},
           "pas": {1: [("v6_s3_budget_pas_host_B", "pas_S3_ppo_bud_host_B_s1")],          # trained on the first rented server, scored on host_A
                   2: [("v6_s3_budget_pas", "pas_S3_ppo_bud_host_A_s2")],
                   3: [("v6_s3_budget_pas", "pas_S3_ppo_bud_host_A_s3"), ("v6_s3_budget_pas", "pas_S3_ppo_bud_host_A_s3_res19m")]}}
    for s in (4, 5):
        out["cf"][s] = [(f"{v2}/v6_s3_budget_cf_host_B2", f"cf_S3_ppo_bud_host_B2_s{s}")]
        out["pas"][s] = [(f"{v2}/v6_s3_budget_pas_host_B2", f"pas_S3_ppo_bud_host_B2_s{s}")]
    return out


RUNS = _runs()

# ROTOR (restructure 2026-11-28, E9): the S3 budget rows of the rotor-level matrix. IsaacLab is IL-R at 20 M (arm
# resultsV4/arms/il_ppo_rotor_interface_s3_20m, seeds 1-5): 5 M, 10 M and 15 M are the nearest periodic checkpoints (4,999,680, 9,999,360
# and 14,999,040 transitions; il_interface/lead_row/data/g1_s3_20m, each in its payload_sha256.txt; the 5 M readings scored 2026-11-28 on
# card 0 like the 10 M and 15 M ones, ilr_lead/s3_5m), 20 M the arm's finals. The figure reads
# the FINAL rule; the best-checkpoint 20 M rule of the arm has n = 4 (seed 3 best not scored), recorded as il_best_20M. CrazyFlow
# per-rotor has no S3 budget run: its row is empty (not_run), never the attitude runs.
ILR20_ARM = "resultsV4/arms/il_ppo_rotor_interface_s3_20m"
ILR_G1 = "analysis/inputs/il_interface/lead_row/data"
ILR_G1_STEP = {"5M": 4_999_680, "10M": 9_999_360, "15M": 14_999_040}


def rotor_on(root):
    return os.path.isfile(os.path.join(root, ILR20_ARM, "per_seed.csv"))


def read_ilr_points(root):
    """{(il, seed, budget): row} of IL-R at 20 M (10 M / 15 M nearest checkpoints, 20 M finals) and the best-rule summary, or Refuse."""
    import csv
    sums = {}
    for ln in open(os.path.join(root, ILR_G1, "payload_sha256.txt")):
        if ln.strip():
            h, pth = ln.split(None, 1)
            sums[pth.strip()] = h
    out = {}
    for s in range(1, 6):
        for b, st in ILR_G1_STEP.items():
            rel = f"g1_s3_20m/il_S3_ppo_s{s}_r_20m.g1ckpt{st}.json"
            pth = os.path.join(root, ILR_G1, rel)
            h = sha256(pth)
            if sums.get(rel) != h:
                raise Refuse(f"{rel}: sha256 not in payload_sha256.txt")
            d = json.load(open(pth))
            if d.get("eval_seed") != 900 or d.get("episodes") != 100 or d.get("spawn_jitter") != 0.1 or f"ppo_{st}_steps.zip" not in str(d.get("ckpt")) \
                    or f"/ifc20/runs/il_S3_ppo_s{s}_r/" not in str(d.get("ckpt")):
                raise Refuse(f"{rel}: not the {b} checkpoint of IL-R S3 20 M seed {s} at seed 900, 100 episodes, jitter 0.1")
            out[("il", s, b)] = {"sim": "il", "seed": s, "budget": b, "value": float(d[METRIC]), "run": f"il_S3_ppo_s{s}_r_20m", "kind": "point",
                                 "ckpt": f"ppo_{st}_steps.zip", "resumed_from": None, "source": f"{ILR_G1}/{rel}", "sha256": h, "also": []}
    fin = {int(r["seed"]): r for r in csv.DictReader(open(os.path.join(root, ILR20_ARM, "per_seed.csv")))}
    best = [float(r["value"]) for r in csv.DictReader(open(os.path.join(root, ILR20_ARM, "v5rule", "per_seed.csv")))]
    for s, r in fin.items():
        if r["metric"] != METRIC or r["ckpt_rule"] != "final_model":
            raise Refuse(f"{ILR20_ARM} seed {s}: not a final {METRIC} row")
        if json.load(open(os.path.join(root, r["source"]))).get("ckpt") != f"/<home-A>/ifc20/runs/il_S3_ppo_s{s}_r/final_model.zip":
            raise Refuse(f"{ILR20_ARM} seed {s}: its final payload is not the run of the 10 M / 15 M checkpoints")
        out[("il", s, "20M")] = {"sim": "il", "seed": s, "budget": "20M", "value": float(r["value"]), "run": f"il_S3_ppo_s{s}_r_20m", "kind": "final",
                                 "ckpt": "final_model.zip", "resumed_from": None, "source": r["source"], "sha256": sha256(os.path.join(root, r["source"])),
                                 "also": []}
    return out, {"n": len(best), "mean": sum(best) / len(best), "note": "best-checkpoint rule (v5rule_screen), seed 3 not scored: n = 4"}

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


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- exact tests
def sign_flip(diffs):
    """Exact two-sided sign-flip test on the mean of paired differences -> (mean difference, p)."""
    n = len(diffs)
    obs = sum(diffs) / n
    hit = sum(abs(sum(s * d for s, d in zip(signs, diffs)) / n) >= abs(obs) - 1e-9 for signs in itertools.product((1, -1), repeat=n))
    return obs, hit / 2 ** n


def detected(diff, p):
    return bool(p < ALPHA and abs(diff) >= MARGIN)


# ---------------------------------------------------------------------------------------------- payloads
def _verdicts(tree_dir, cache):
    if tree_dir not in cache:
        last = {}
        names = sorted(n for n in (os.listdir(tree_dir) if os.path.isdir(tree_dir) else []) if re.match(r"^verdicts[A-Za-z0-9_]*\.jsonl$", n))
        for name in (["verdicts.jsonl"] if "verdicts.jsonl" in names else []) + [n for n in names if n != "verdicts.jsonl"]:
            for line in open(os.path.join(tree_dir, name), encoding="utf-8"):      # verdicts.jsonl, then the tree's later files (verdicts_resume.jsonl)
                if line.strip():
                    d = json.loads(line)
                    if "verdict" in d:                             # a start-event row carries no verdict
                        last[d["id"]] = d                          # a later row of the same job wins
        cache[tree_dir] = last
    return cache[tree_dir]


def _ckpt_ok(sim, budget, kind, base):
    if kind == "final":
        return base == "final_model.zip"
    if sim == "il":
        m = re.match(r"^ppo_(\d+)_steps\.zip$", base)
        return bool(m) and STEP[budget] - IL_ROLLOUT < int(m.group(1)) <= STEP[budget]
    return base == f"rl_{STEP[budget]}_steps.zip"


def _resumed_from(tree_dir, run):
    """The step a run was resumed from (its meta.json resumed_from, or a _res<k>m run name), or None when it ran uninterrupted or
    its meta was not pulled."""
    m = re.search(r"_res(\d+)m$", run)
    if m:
        return int(m.group(1)) * 1_000_000
    p = os.path.join(tree_dir, "runs", run, "meta.json")
    if os.path.isfile(p):
        r = json.load(open(p, encoding="utf-8")).get("resumed_from")
        m = re.match(r"^rl_(\d+)_steps\.zip$", str(r)) if r else None
        if r and not m:
            raise Refuse(f"{p}: resumed_from {r!r} is not a step checkpoint")
        return int(m.group(1)) if m else None
    return None


def read_point(campaign, sim, seed, budget, tree, run, kind, vcache):
    """One payload -> its row, None when the file does not exist, Refuse when it exists and is not usable."""
    tree_dir = os.path.join(campaign, tree)
    if kind == "final":
        rel, job = os.path.join(tree, "eval_final", f"{run}.json"), f"final__{run}"
    else:
        rel, job = os.path.join(tree, "eval_points", f"{run}.{budget}.json"), f"point_{budget}__{run}"
    path = os.path.join(campaign, rel)
    if not os.path.isfile(path):
        return None
    h = sha256(path)
    v = _verdicts(tree_dir, vcache).get(job)
    if not (v and v.get("verdict") == "OK" and v.get("payload_sha256") == h):
        raise Refuse(f"{rel}: the last verdict of {job} is not OK with this payload's sha256")
    d = json.load(open(path, encoding="utf-8"))
    if d.get("eval_seed") != 900:
        raise Refuse(f"{rel}: evaluation seed {d.get('eval_seed')!r}, not 900")
    if d.get("n") != 100 or d.get("episodes") != 100:
        raise Refuse(f"{rel}: n {d.get('n')!r} / episodes {d.get('episodes')!r}, not 100")
    val = d.get(METRIC)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= val <= 100.0:
        raise Refuse(f"{rel}: no headline {METRIC} in 0-100")
    if d.get("spawn_jitter") != 0.1:
        raise Refuse(f"{rel}: spawn jitter {d.get('spawn_jitter')!r}, not 0.1")
    if (d.get("sim"), d.get("scenario")) != (sim, "S3") or "ppo" not in (d.get("algo"), d.get("train_algo")):
        raise Refuse(f"{rel}: not an S3 PPO payload of {sim}")
    if d.get("train_seed") is not None and d["train_seed"] != seed:
        raise Refuse(f"{rel}: train seed {d['train_seed']!r}, not {seed}")
    ck = str(d.get("ckpt", ""))
    parts = ck.split("/")
    if run not in parts[:-1] or not _ckpt_ok(sim, budget, kind, parts[-1]):
        raise Refuse(f"{rel}: checkpoint {ck!r} is not the {budget} checkpoint of {run}")
    rf = _resumed_from(tree_dir, run)
    return {"sim": sim, "seed": seed, "budget": budget, "value": float(val), "run": run, "kind": kind, "ckpt": parts[-1],
            "resumed_from": rf if (rf is not None and STEP[budget] > rf) else None, "source": rel.replace(os.sep, "/"), "sha256": h}


def read_points(campaign):
    """{(sim, seed, budget): row} of every point that exists; Refuse on a defective or contradictory payload."""
    out, vcache = {}, {}
    for sim in STACKS:
        for seed, runs in sorted(RUNS[sim].items()):
            for b in BUDGETS:
                got = []
                for tree, run in runs:
                    for kind in (("point", "final") if b == "20M" else ("point",)):
                        r = read_point(campaign, sim, seed, b, tree, run, kind, vcache)
                        if r is not None:
                            got.append(r)
                if len({r["value"] for r in got}) > 1:
                    raise Refuse(f"{sim} seed {seed} {b}: payloads disagree: " + ", ".join(f"{r['source']} {r['value']}" for r in got))
                if got:
                    out[(sim, seed, b)] = dict(got[0], also=[r["source"] for r in got[1:]])
    return out


# ---------------------------------------------------------------------------------------------- the table
def build(campaign, rotor=None):
    root = repo_root()
    rotor = rotor_on(root) if rotor is None else rotor
    pts = read_points(campaign)
    runs = {k: dict(v) for k, v in RUNS.items()}
    il_best = None
    if rotor:
        pts = {k: v for k, v in pts.items() if k[0] not in ("il", "cf")}
        ilr, il_best = read_ilr_points(root)
        pts.update(ilr)
        runs["il"] = {s: [] for s in range(1, 6)}
        runs["cf"] = {}
    stacks = {}
    for sim in STACKS:
        seeds = sorted(runs[sim])
        cells, tests = {}, {"paired": {}}
        for b in BUDGETS:
            vals = {s: pts[(sim, s, b)]["value"] for s in seeds if (sim, s, b) in pts}
            cells[b] = {"n": len(vals), "mean": (sum(vals.values()) / len(vals)) if vals else None,
                        "n_attain": sum(v >= ATTAIN for v in vals.values()), "seeds": {str(s): v for s, v in vals.items()}}
        for b in BUDGETS[1:]:
            both = [s for s in seeds if (sim, s, "5M") in pts and (sim, s, b) in pts]
            if both:
                diffs = [pts[(sim, s, b)]["value"] - pts[(sim, s, "5M")]["value"] for s in both]
                diff, p = sign_flip(diffs)
                tests["paired"][b] = {"n": len(both), "seeds": both, "diff": diff, "p": p, "min_p": 2 / 2 ** len(both), "detected": detected(diff, p)}
        full = [b for b in BUDGETS if cells[b]["n"] == len(seeds)]
        stacks[sim] = {"planned_seeds": seeds, "cells": cells, "tests": tests, "largest_full_budget": full[-1] if full else None}
    points = [pts[k] for k in sorted(pts, key=lambda k: (STACKS.index(k[0]), k[1], BUDGETS.index(k[2])))]
    missing = [f"{sim} s{s} {b}" for sim in STACKS for s in sorted(runs[sim]) for b in BUDGETS if (sim, s, b) not in pts]
    if rotor:
        stacks["cf"]["not_run"] = "no per-rotor S3 budget run (the CrazyFlow attitude-interface budget runs are not the rotor row)"
        stacks["il"]["il_best_20M"] = il_best
        stacks["il"]["row"] = "IL-R at 20 M (il_ppo_rotor_interface_s3_20m); 5 / 10 / 15 M = nearest periodic checkpoints (5 M scored 2026-11-28)"
    return {"rotor": bool(rotor),"metric": METRIC, "attain": ATTAIN, "rule": {"alpha": ALPHA, "margin": MARGIN}, "budgets": list(BUDGETS), "stacks": stacks,
            "points": points, "missing": missing,
            "note": "S3 PPO, shared recipe, each run scored at its 5, 10, 15 and 20 M checkpoints; 100 episodes, evaluation seed 900. "
                    "n is the number of runs scored at that budget; a missing point is not scored yet."}


def dumps(table):
    return json.dumps(table, indent=1, sort_keys=True) + "\n"


def main(argv=None):
    root = repo_root()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", default=os.path.join(root, "results", "campaign"))
    ap.add_argument("--out", default=os.path.join(HERE, "tables", "s3_budget.json"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    try:
        table = build(a.campaign)
    except Refuse as e:
        print("REFUSE:", e)
        return 1
    text = dumps(table)
    line = "; ".join(f"{sim} " + " ".join(f"{c['n_attain']}/{c['n']}" if c["n"] else "-" for c in (table["stacks"][sim]["cells"][b] for b in BUDGETS)) for sim in STACKS)
    if a.check:
        ok = os.path.isfile(a.out) and open(a.out, encoding="utf-8").read() == text
        print(f"{len(table['points'])} points, {len(table['missing'])} missing ({line}); --check: {'OK' if ok else 'FAIL (the stored table differs from a rebuild)'}")
        return 0 if ok else 1
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {a.out}: {len(table['points'])} points, {len(table['missing'])} missing ({line})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
