#!/usr/bin/env python3
"""Evaluation-return curves of the 200 PPO runs behind the matrix (five stacks x S1-S8 x seeds 1-5): the input of the RQ1
training-curve figure (experiments/plot_v6_ppo_curves.py). The only reader of the raw curve files for that figure.

    .venv/bin/python analysis/build_ppo_curves_input.py            # write analysis/inputs/tables/figure_inputs/ppo_curves.npz
    .venv/bin/python analysis/build_ppo_curves_input.py --check    # rebuild in memory, compare the arrays, exit 1 on drift

Sources (git-ignored, under analysis/inputs/campaign/):
  v6_ppo_curves_cpu/<run>/evaluations.npz   gym-pybullet, CrazyFlow, Flightmare, ProjectAirSim: the runs' own SB3 EvalCallback
      history, 10 deterministic episodes every 15,000 transitions (333 points, 15,000 to 4,995,000); `results` is the per-episode
      sum of the training reward. Every file's sha256 must equal both SHA256SUMS and MANIFEST.tsv, and the run directory MANIFEST.tsv
      names must be the directory of the checkpoint the matrix scores for that seed (the final-rule payloads of resultsV4: S1-S3 the
      harmonized rows, S4/S6 the course arm, S5/S7/S8 the task arm), so every curve is the training run of a matrix seed.
  v6_il_ladder_eval_mu/il_ladder_curve.tsv  IsaacLab: the 20 periodic checkpoints of each run (249,984 to 4,999,680 transitions)
      re-scored after training, one fresh process per checkpoint, 10 deterministic episodes with the same initial conditions at every
      checkpoint of a run (branch s578-task). r91 part B (the PI 2026-11-16): the ladder of the 40
      SHARED-RECIPE runs, the IsaacLab PPO row of the matrix since M1 (kit il_r2/ladder_mu, branch r2-kits; the TSV is written by
      il_ladder/il_ladder_collect.py from the pulled payloads with the kit's ckpt_manifest.tsv and runs.tsv). Before r91 the file read
      was v6_il_ladder_eval/il_ladder_curve.tsv, the script-recipe runs' ladder; both TSVs name their runs il_S<n>_ppo_s<k>, so the
      prose checker pins the sha256 this file records for the TSV. Absent: the IsaacLab curves are left out and the file records
      il = "absent". Present: all 40 runs with all 20 steps, or a refusal (never a partial IsaacLab set).
Output keys: "<sim>_<sc>_s<seed>_t" (int64 transitions) and "_r" (float64 mean return of the point's 10 episodes), "meta" (JSON:
the source sha256 of every CPU file, the IsaacLab TSV's sha256 or null, il present/absent).
Environment: PPO_CURVES_CPU / PPO_CURVES_IL override the two source paths, FIG_IN the output directory (tests).
"""
import csv
import hashlib
import json
import math
import os
import re
import sys

import numpy as np


def repo_root():
    d = os.environ.get("UAV_REPO") or os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):     # a directory in a clone, a file in a git worktree
        parent = os.path.dirname(d)
        if parent == d:
            raise RuntimeError("no .git marker above " + d)
        d = parent
    return d


ROOT = repo_root()
CPU_DIR = os.environ.get("PPO_CURVES_CPU") or os.path.join(ROOT, "results", "campaign", "v6_ppo_curves_cpu")
IL_TSV = os.environ.get("PPO_CURVES_IL") or os.path.join(ROOT, "results", "campaign", "v6_il_ladder_eval_mu", "il_ladder_curve.tsv")
OUT = os.environ.get("FIG_IN") or os.path.join(ROOT, "analysis", "inputs", "tables", "figure_inputs")
FILE = os.path.join(OUT, "ppo_curves.npz")

CPU_SIMS = ("gpb", "cf", "fm", "pas")
SCENS = tuple(f"S{i}" for i in range(1, 9))
SEEDS = ("1", "2", "3", "4", "5")
CPU_STEPS = np.arange(15_000, 5_000_000, 15_000)            # 15,000 ... 4,995,000: 333 points
IL_STEPS = np.arange(1, 21) * 249_984                       # 249,984 ... 4,999,680: 20 points
EPISODES = 10
# where the matrix reads each scenario's PPO seeds (final rule); the run directory of each payload's checkpoint is the curve's run
MATRIX_SOURCES = {"harm": ("resultsV4/per_seed.csv", "resultsV4/arms/pas_ppo/per_seed.csv"),
                  "course": ("resultsV4/arms/course_f800_ppo/per_seed.csv", "resultsV4/arms/pas_course_f800_ppo/per_seed.csv"),
                  "task": ("resultsV4/arms/task_s578_ppo/per_seed.csv",)}
# r16 (the PI 2026-12-01; audit, 1.2): the task arm's gym-pybullet S8 PPO rows (the S8
# env before the spawn fix) were moved to archive/resultsV4-invalidated/task_s578_gpb_S8/; the curves of those runs are still drawn, read by this explicit
# path, so the curve input does not change (the matrix's gpb S8 cell is arms/gpb_s8_spawnfix_ppo; its curves are not in this input).
_ARC_TASK = "archive/resultsV4-invalidated/task_s578_gpb_S8/arms/task_s578_ppo/per_seed.csv"
if os.path.isfile(os.path.join(ROOT, _ARC_TASK)):
    MATRIX_SOURCES["task"] += (_ARC_TASK,)
KIND = {"S1": "harm", "S2": "harm", "S3": "harm", "S4": "course", "S6": "course", "S5": "task", "S7": "task", "S8": "task"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_name(sim, sc, seed):
    return f"{sim}_{sc}_ppo_s{seed}"


def matrix_run_dirs(root=ROOT):
    """{run name: directory of the checkpoint the matrix scores} for the CPU-bound stacks and ProjectAirSim, final rule."""
    out = {}
    for kind, files in MATRIX_SOURCES.items():
        for rel in files:
            for r in csv.DictReader(open(os.path.join(root, rel), newline="")):
                if r["algo"] != "ppo" or r["sim"] not in CPU_SIMS or KIND[r["scenario"]] != kind:
                    continue
                ck = json.load(open(os.path.join(root, r["source"].strip())))["ckpt"]
                name, d = run_name(r["sim"], r["scenario"], r["seed"]), os.path.dirname(ck)
                if out.setdefault(name, d) != d:
                    raise ValueError(f"{name}: two matrix checkpoints in different run directories ({out[name]}, {d})")
    return out


def load_cpu(cpu_dir, matrix_dirs):
    """{(sim, sc, seed): (t, r)} and {run: sha256}; ValueError on any problem (never a partial set)."""
    man = {r["run"]: r for r in csv.DictReader(open(os.path.join(cpu_dir, "MANIFEST.tsv"), newline=""), delimiter="\t")}
    sums = {}
    for line in open(os.path.join(cpu_dir, "SHA256SUMS")):
        if line.strip():
            h, p = line.split(None, 1)
            sums[p.strip().lstrip("*")] = h
    curves, shas, bad = {}, {}, []
    want = {run_name(sim, sc, s) for sim in CPU_SIMS for sc in SCENS for s in SEEDS}
    if set(man) != want:
        bad.append(f"MANIFEST.tsv runs differ from the 160 expected: missing {sorted(want - set(man))[:3]}, extra {sorted(set(man) - want)[:3]}")
    for sim in CPU_SIMS:
        for sc in SCENS:
            for s in SEEDS:
                name = run_name(sim, sc, s)
                rel = f"{name}/evaluations.npz"
                path = os.path.join(cpu_dir, rel)
                if not os.path.exists(path):
                    bad.append(f"{rel} missing")
                    continue
                h = sha256(path)
                if sums.get(rel) != h:
                    bad.append(f"{rel}: sha256 {h[:12]} is not SHA256SUMS' {str(sums.get(rel))[:12]}")
                if name in man and man[name]["sha256"] != h:
                    bad.append(f"{rel}: sha256 {h[:12]} is not MANIFEST.tsv's {man[name]['sha256'][:12]}")
                if name in man and os.path.dirname(man[name]["host_A_path"]) != matrix_dirs.get(name):
                    bad.append(f"{name}: curve run {os.path.dirname(man[name]['host_A_path'])} is not the matrix run {matrix_dirs.get(name)}")
                d = np.load(path)
                t, res = np.asarray(d["timesteps"]), np.asarray(d["results"], dtype=float)
                if not np.array_equal(t, CPU_STEPS):
                    bad.append(f"{rel}: timesteps are not 15,000 to 4,995,000 every 15,000 ({len(t)} points)")
                    continue
                if res.shape != (len(CPU_STEPS), EPISODES) or not np.isfinite(res).all():
                    bad.append(f"{rel}: results shape {res.shape} or a non-finite return")
                    continue
                curves[(sim, sc, s)] = (t.astype(np.int64), res.mean(axis=1))
                shas[name] = h
    if bad:
        raise ValueError("; ".join(bad[:6]) + (f" (+{len(bad) - 6} more)" if len(bad) > 6 else ""))
    return curves, shas


def load_il(path):
    """{(sc, seed): (t, r)} from the ladder TSV; ValueError unless all 40 runs carry the 20 steps with finite returns."""
    rows = list(csv.DictReader(open(path, newline=""), delimiter="\t"))
    need = {"run", "step", "mean_return"}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f"{path}: needs the columns {sorted(need)}")
    pts, bad = {}, []
    for i, r in enumerate(rows, 2):
        m = re.match(r"^il_(S[1-8])_ppo_s([1-5])$", r["run"])
        if not m:
            bad.append(f"line {i}: run {r['run']!r} is not il_S<1-8>_ppo_s<1-5>")
            continue
        for col, val in (("scenario", m.group(1)), ("seed", m.group(2))):
            if col in r and r[col] != val:
                bad.append(f"line {i}: {col} {r[col]!r} does not match run {r['run']}")
        step, ret = int(r["step"]), float(r["mean_return"])
        if not math.isfinite(ret):
            bad.append(f"line {i}: mean_return {r['mean_return']}")
        if "n_episodes" in r and int(r["n_episodes"]) != EPISODES:
            bad.append(f"line {i}: {r['n_episodes']} episodes, not {EPISODES}")
        key = (m.group(1), m.group(2))
        if step in pts.setdefault(key, {}):
            bad.append(f"line {i}: {r['run']} step {step} twice")
        pts[key][step] = ret
    out = {}
    for sc in SCENS:
        for s in SEEDS:
            got = pts.get((sc, s), {})
            if sorted(got) != list(IL_STEPS):
                bad.append(f"il_{sc}_ppo_s{s}: steps {sorted(got)[:2]}... ({len(got)}), not the 20 of 249,984 to 4,999,680")
                continue
            out[(sc, s)] = (IL_STEPS.astype(np.int64), np.array([got[int(k)] for k in IL_STEPS], dtype=float))
    extra = set(pts) - {(sc, s) for sc in SCENS for s in SEEDS}
    if extra:
        bad.append(f"runs outside the 40: {sorted(extra)[:3]}")
    if bad:
        raise ValueError("; ".join(bad[:6]) + (f" (+{len(bad) - 6} more)" if len(bad) > 6 else ""))
    return out


def build(cpu_dir=None, il_tsv=None, matrix_dirs=None):
    cpu_dir, il_tsv = cpu_dir or CPU_DIR, il_tsv or IL_TSV
    curves, shas = load_cpu(cpu_dir, matrix_run_dirs() if matrix_dirs is None else matrix_dirs)
    out = {}
    for (sim, sc, s), (t, r) in curves.items():
        out[f"{sim}_{sc}_s{s}_t"], out[f"{sim}_{sc}_s{s}_r"] = t, r
    il_sha = None
    if os.path.exists(il_tsv):
        for (sc, s), (t, r) in load_il(il_tsv).items():
            out[f"il_{sc}_s{s}_t"], out[f"il_{sc}_s{s}_r"] = t, r
        il_sha = sha256(il_tsv)
    out["meta"] = np.array(json.dumps({"cpu_sha256": dict(sorted(shas.items())), "il_tsv_sha256": il_sha,
                                       "il": "present" if il_sha else "absent"}, sort_keys=True))
    return out


def diff(old, new):
    """Keys whose arrays differ (or exist on one side only)."""
    bad = [k for k in new if k not in old.files or not (str(old[k]) == str(new[k]) if k == "meta" else np.array_equal(old[k], new[k]))]
    return bad + [k for k in old.files if k not in new]


def main(argv):
    try:
        new = build()
    except (ValueError, OSError, KeyError) as e:
        print(f"REFUSE: {e}")
        return 1
    meta = json.loads(str(new["meta"]))
    if "--check" in argv:
        if not os.path.exists(FILE):
            print(f"XX {FILE} missing")
            return 1
        bad = diff(np.load(FILE), new)
        for k in bad[:10]:
            print("XX differs:", k)
        print(f"{len(new) - 1} arrays, IsaacLab {meta['il']}; --check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(FILE, **new)
    print(f"wrote {FILE}: {len(new) - 1} arrays, IsaacLab {meta['il']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
