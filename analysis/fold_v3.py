#!/usr/bin/env python3
"""Fold v6 eval payloads into `resultsV3`, refusing anything that cannot prove it is v6.

    python3 fold_v3.py --src <dir of eval json> [--out resultsV3] [--dry-run]

WHY THE REFUSAL IS THE POINT. v6 changes the aircraft, not just the numbers, so a v6 value filed
beside a v5 one is not a slightly different measurement -- it is a different experiment. Nothing in a
v5 payload says which plant it flew, and the evidence (the imported source) is gone once the process
exits. So this fold accepts a payload ONLY if it carries a `contract` stamp taken from the loaded env
modules, with `protocol == "v6"`. Everything else is refused, loudly, by name.

Order matters: the hollow check runs first. A failed eval still writes a payload -- `{"error":
"missing ckpt"}` -- and reporting that as "unstamped" would blame the wrong thing.

`resultsV3` is a SIBLING of `resultsV2`, never merged into one table. The two measure different
aircraft and a single table would imply otherwise.

AND IT REFUSES DUPLICATES. One (cell, seed) may be folded exactly once. Measured 2026-09-13: pointed
at a tree holding more than one arm, this fold accepted **48 rows for a 36-run pilot** and said
nothing -- gym-pybullet's pre-lag and post-lag runs both landed, and IsaacLab S1's frozen and
unfrozen runs landed with the SAME `contract_hash`, because that change was in the trainer and the
stamp fingerprints the plant. The per-stack hash warning cannot catch that case even in principle.
This is the `agg_unified.py` first-wins collision that the project notes warns about, in a new place. A
second row for a (cell, seed) is now refused by name, with both source paths printed, and the fold
exits non-zero.

Precedence between arms is NOT inferred. Where a cell has been legitimately re-run, pass `--src`
once per tree in the order you want them considered and the FIRST tree given wins, with every later
duplicate refused by name -- so a superseded run cannot quietly outvote the run that replaced it.

AND IT KNOWS WHICH ARM AND WHICH CHECKPOINT (2026-09-16, audit F2). The contract hash fingerprints the
plant, not the collection: IsaacLab PPO was trained at 256 x 16 and again at 128 x 64 on one plant,
so both arms carry one hash per scenario. Every row therefore carries the training shape the TRAINER
recorded (copied into the payload by `analysis/inputs/probes/restamp_train_meta.py`), and an `arm`
label derived from it. A payload without that shape is refused. One output holds one arm per
(sim, algo) -- a gap in the preferred tree can no longer be filled silently from another arm -- and
one checkpoint rule: `--ckpt-rule final` (final_model.zip) or `--ckpt-rule v5rule`
(v5's selection: EvalCallback best on the CPU stacks, the return screen on IsaacLab), never both.
Resumed runs are refused, and so is a payload whose eval reward mode disagrees with its training
reward mode. `eval_seed` is required, except for arms named with --allow-missing-eval-seed (the
IsaacLab 256 x 16 payloads predate the evaluator recording it).
"""
import argparse
import collections
import re
import csv
import glob
import json
import os
import sys

METRIC = {"S3": "track_success_rate_gated", "S8": "catch_success_rate"}
DEFAULT_METRIC = "reach_success_rate"

FIELDS = ["cell", "sim", "scenario", "algo", "seed", "metric", "value",
          "protocol", "contract_hash", "uav_root", "reward_mode", "spawn_jitter",
          "episodes", "eval_seed", "arm", "ckpt_rule", "chosen_ckpt", "train_num_envs",
          "train_n_steps", "train_rollout", "train_reward_mode", "source"]

# --ckpt-rule -> the payload checkpoint kinds it accepts
RULES = {"final": {"final_model"}, "v5rule": {"v5rule_screen", "v5rule_best_eval"}}


def headline_key(scenario):
    return METRIC.get(scenario, DEFAULT_METRIC)


# IsaacLab writes through its own launcher and uses a different schema: `task` instead of
# sim/scenario/algo. Silently skipping those payloads would drop the whole IsaacLab column from the
# fold and say nothing, so they are normalised here and anything that looks like an eval but cannot
# be normalised is REFUSED by name rather than skipped.
_IL_TASK = {
    "Isaac-Uav-S1-Waypoint-v0": "S1", "Isaac-Uav-S2-RandomWaypoint-v0": "S2",
    "Isaac-Uav-S3-Figure8-v0": "S3", "Isaac-Uav-S4-GateRacing-v0": "S4",
    "Isaac-Uav-S5-ObstacleNav-v0": "S5", "Isaac-Uav-S6-ObstacleGateRacing-v0": "S6",
    "Isaac-Uav-S7-MazeNavigation-v0": "S7", "Isaac-Uav-S8-DynamicPursuit-v0": "S8",
}


_SEED_RE = re.compile(r"_s(\d+)\b")


def _seed_from(rec):
    """IsaacLab's eval payload carries no seed; its checkpoint path does (`..._s1/final_model.zip`).
    Without this every IsaacLab seed folds to the same row and the cell silently loses its spread."""
    s = rec.get("seed")
    if s not in (None, ""):
        return s
    m = _SEED_RE.findall(str(rec.get("ckpt", "")))      # the LAST one: the run directory, not a parent such as pas_s5/
    return int(m[-1]) if m else ""


def ckpt_rule_of(rec):
    """Which checkpoint the payload scored, read from the payload itself."""
    ck = str(rec.get("ckpt", ""))
    if rec.get("select_by") is not None or "screened" in rec:
        return "v5rule_screen"              # IsaacLab: periodic + final screened on return
    if "best_eval_model" in ck:
        return "v5rule_best_eval"           # CPU stacks: SB3 EvalCallback's online best
    if os.path.basename(ck) == "final_model.zip":
        return "final_model"
    return "unknown"


def arm_of(rec):
    """Training arm from the shape the trainer recorded. None when the payload does not carry it.
    A CPU-stack run whose update ran on a GPU (restamp copies meta `device` into `train_device`) carries `_cudaupd` after the shape; a
    payload with no `train_device`, or `cpu`, keeps its label byte for byte, and the vectorised-CrazyFlow and IsaacLab labels never change."""
    ne = rec.get("train_num_envs")
    if ne in (None, ""):
        return None
    algo = rec.get("train_algo") or rec.get("algo")
    stack = "il" if rec.get("sim") == "il" else ("cfvec" if rec.get("train_cf_vec") else "cpu")
    if algo == "ppo":
        label = f"{stack}_ppo_{ne}x{rec.get('train_n_steps')}"
    else:
        label = f"{stack}_{algo}_{ne}env"
    return label + ARM_DEVICE_SUFFIX if stack == "cpu" and rec.get("train_device") == "cuda" else label


def normalise(rec):
    """Give every payload sim/scenario/algo, whichever launcher wrote it. None if not an eval."""
    if not isinstance(rec, dict):
        return None
    if "sim" in rec and "scenario" in rec:
        return rec
    task = rec.get("task")
    if task in _IL_TASK:
        r = dict(rec)
        r["sim"], r["scenario"] = "il", _IL_TASK[task]
        r.setdefault("algo", "ppo")
        return r
    # A failed eval can write ONLY {"error": ...}. Returning None for it filed a hollow payload as
    # "not an eval" -- skipped without a count, so the row it stood for vanished and nothing said so.
    if "contract" in rec or "reach_success_rate" in rec or rec.get("error"):
        r = dict(rec)
        r.setdefault("sim", "?")
        r.setdefault("scenario", "?")
        r.setdefault("algo", "?")
        r["_unrecognised_schema"] = True
        return r
    return None


# Refusal KINDS, as stable machine tokens on the front of the reason. The write-block used to match
# prose ("is not one this cell may carry"), and the load-failure messages contained none of the
# matched phrases -- so a table that could not be imported refused all 60 payloads and then WROTE a
# header-only per_seed.csv. Pointed at resultsV3 that wipes the canonical table. Prose is not an API.
R_HASH = "[hash]"          # this payload's stamp is not one its cell may carry, or the cell is absent
R_TABLE = "[hash-table]"   # the expected-hash table itself could not be loaded
R_COUNT = "[row-count]"    # --expect-rows was given and the accepted count is not it
R_STRICT = "[strict]"      # --strict was given and at least one payload was refused
R_OBJECTIVE = "[objective]"  # a `course`-arm payload in this HARMONIZED fold (or trained on one, scored on the other)
R_ALLOW = "[allow]"        # --allow-resumed / --allow-mixed-arms was given something that does not fit the payloads

# The one resumed checkpoint the fold will accept, and only for a run named by --allow-resumed: pas TD3 seed 1 of S3 and S7 were killed by
# a power loss and resumed from their 4.25M checkpoint (restamp_train_meta.py copies meta.resumed_from verbatim into train_resumed_from).
ALLOWED_RESUME_CKPT = "rl_4250000_steps.zip"
ARM_DEVICE_SUFFIX = "_cudaupd"      # the TD3/PPO update ran on a GPU (the simulator and the scorer are CPU either way)

# resultsV3 is the harmonized (dnorm/absclip) table. The course reward arm (
# §4.4) is a DIFFERENT OBJECTIVE and lives in its own result tree; it must never be folded here. Its payloads
# say so: reward_mode "course" (ablation_eval) or train_reward_mode "course" (the IsaacLab evaluator / restamp).
FOLD_OBJECTIVE = "harmonized"


def objective_of(rec):
    """'course' if the payload was trained OR scored on the course reward, 'task' if on the task reward (S5/S7/S8 re-run),
    else 'harmonized'. Neither is the matrix fold's objective, so classify() refuses both: a task payload must never be
    read as a harmonized one (it would have been, before this, since 'task' is not 'course')."""
    modes = (rec.get("reward_mode"), rec.get("train_reward_mode"))
    if "course" in modes:
        return "course"
    return "task" if "task" in modes else "harmonized"


def _repo_root():
    """Walk up to the `.git` marker. NEVER count directories to find the root: this repo documents
    that moving a file one level deeper makes a fixed number of `..` hops land on a directory that
    EXISTS but is the wrong one, silently."""
    d = os.path.dirname(os.path.abspath(__file__))
    while True:
        if os.path.exists(os.path.join(d, ".git")):
            return d
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up


def _want_for():
    """The validator's per-cell expected-hash lookup, imported — SINGLE SOURCE, never a copy.

    A second copy of the expected hashes would drift from `check_stage11_run.py`'s, and the drift
    would be silent and in the worst direction: this table only ever *accepts*, so a stale copy keeps
    blessing a plant the validator has already retired.

    If it cannot be loaded, every payload is REFUSED rather than folded unchecked. The alternative is
    a fold that silently stops checking which plant its rows flew, which is the defect this function
    exists to close.
    """
    global _WANT_FOR, _CHECKER
    if _WANT_FOR is not None:
        return _WANT_FOR
    root = _repo_root()
    path = (os.path.join(root, "analysis", "inputs", "probes", "check_stage11_run.py")
            if root else None)
    if not path or not os.path.exists(path):
        _WANT_FOR = (R_TABLE + " check_stage11_run.py not found (repo root %s) -- refusing rather "
                     "than folding rows whose plant nothing checked" % (root or "not found",))
        return _WANT_FOR
    import importlib.util
    spec = importlib.util.spec_from_file_location("_check_stage11_run", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        _WANT_FOR = mod.want_for
        _CHECKER = mod
    except Exception as e:                       # noqa: BLE001 -- name it, do not fold past it
        _WANT_FOR = R_TABLE + " could not import check_stage11_run.py (%s: %s)" % (type(e).__name__, e)
    return _WANT_FOR


_WANT_FOR = None
_CHECKER = None             # the validator module itself (PAS_RESUMED_TD3 is read from it, never copied)


def _hash_ok(sim, scenario, algo, h):
    """Is this payload's contract hash one this CELL is allowed to carry?

    Added 2026-09-24. Before this, the fold only counted distinct hashes per SIM and printed a
    WARNING when there was more than one -- which for gym-pybullet is 8 or more by design, so the
    warning was permanent noise, and **a gpb S5 TD3 payload stamped 53c446a7 (the retired
    collision-terminating plant) would have been folded.** Per SIM is the wrong granularity: the
    plant is a property of the cell.
    """
    want_for = _want_for()
    if not callable(want_for):
        return False, want_for                    # the load failure, verbatim
    want = want_for(sim, scenario, algo)
    if not want:
        return False, (f"{R_HASH} no expected contract hash for ({sim}, {scenario}, {algo}) -- add "
                       f"one to check_stage11_run.HASH before folding this cell")
    if not any(h.startswith(w) for w in want):
        return False, (f"{R_HASH} contract hash {h or '(none)'} is not one this cell may carry "
                       f"({', '.join(sorted(want))}) -- it flew a different plant")
    return True, ""


def run_name_of(rec):
    return f"{rec.get('sim')}_{rec.get('scenario')}_{rec.get('algo')}_s{_seed_from(rec)}"


def classify(rec, rule="final", lenient_arms=(), allow_resumed=()):
    """(ok, reason). Hollow first: a failed eval is not an unstamped one."""
    if rec.get("error"):
        return False, f"hollow eval: {rec['error']}"
    if rec.get("_unrecognised_schema"):
        return False, "looks like an eval but carries no recognisable sim/scenario"
    if objective_of(rec) != FOLD_OBJECTIVE:
        return False, (f"{R_OBJECTIVE} a {objective_of(rec)!r} payload (reward_mode {rec.get('reward_mode')!r}, "
                       f"train_reward_mode {rec.get('train_reward_mode')!r}) in the {FOLD_OBJECTIVE} fold: the "
                       f"course arm is a different objective with its own result tree")
    c = rec.get("contract")
    if not isinstance(c, dict) or not c.get("contract_hash"):
        return False, "no contract stamp -- cannot prove which plant it flew"
    if c.get("protocol") != "v6":
        return False, f"protocol={c.get('protocol')!r}, not v6"
    ok_hash, why = _hash_ok(rec.get("sim"), rec.get("scenario"), rec.get("algo"),
                            str(c.get("contract_hash", "")))
    if not ok_hash:
        return False, why
    k = headline_key(rec.get("scenario", ""))
    if rec.get(k) is None:
        return False, f"no headline metric {k}"
    kind = ckpt_rule_of(rec)
    if kind not in RULES[rule]:
        return False, f"checkpoint rule {kind}; this fold takes --ckpt-rule {rule}"
    arm = arm_of(rec)
    if arm is None:
        return False, "no training shape (train_num_envs) -- run restamp_train_meta.py on its tree"
    if rec.get("train_algo") not in (None, rec.get("algo")):
        return False, f"trained {rec.get('train_algo')} but scored as {rec.get('algo')}"
    if rec.get("train_seed") not in (None, "") and rec.get("train_seed") != _seed_from(rec):
        return False, f"train_seed {rec.get('train_seed')} but checkpoint path says {_seed_from(rec)}"
    if rec.get("sim") == "pas" and rec.get("algo") == "td3" and rec.get("train_device") not in ("cpu", "cuda"):
        return False, (f"train_device {rec.get('train_device')!r}, not cpu or cuda -- the update device is part of the arm; "
                       f"run restamp_train_meta.py on its tree")
    if rec.get("train_device") not in (None, "cpu", "cuda"):
        return False, f"train_device {rec.get('train_device')!r}, not cpu or cuda"
    if rec.get("train_resumed_from"):
        # Only a pas TD3 run NAMED by --allow-resumed (and declared in the validator's PAS_RESUMED_TD3), only the declared checkpoint,
        # only the grid-continuing resume (resume_segments 0). Everything else resumed is refused as before.
        named = rec.get("sim") == "pas" and rec.get("algo") == "td3" and run_name_of(rec) in allow_resumed
        if not named:
            return False, f"trained from a resumed checkpoint ({rec['train_resumed_from']})"
        if rec["train_resumed_from"] != ALLOWED_RESUME_CKPT:
            return False, (f"trained from a resumed checkpoint ({rec['train_resumed_from']}); --allow-resumed accepts only "
                           f"{ALLOWED_RESUME_CKPT}")
        if rec.get("train_resume_segments") not in (None, 0):
            return False, f"trained from a resumed checkpoint with resume_segments {rec.get('train_resume_segments')}; --allow-resumed accepts only 0"
    tr, ev = rec.get("train_reward_mode"), rec.get("reward_mode")
    if not tr:
        return False, "no training reward mode"
    if ev and ev != tr:
        return False, f"scored with reward_mode {ev} but trained with {tr}"
    if rec.get("eval_seed") in (None, "") and arm not in lenient_arms:
        return False, f"no eval_seed (arm {arm})"
    return True, ""


def fold(srcs, out_dir, dry_run=False, rule="final", lenient_arms=(), only_arm=None,
         expect_rows=None, strict=False, allow_resumed=(), allow_mixed_arms=()):
    if isinstance(srcs, str):
        srcs = [srcs]
    # Refusing every payload one at a time and THEN writing an empty table is not failing closed.
    # Establish the table first, or do nothing at all.
    _wf = _want_for()
    if not callable(_wf):
        print(f"\n{_wf}\nNOTHING WRITTEN -- the expected-hash table must load before anything is "
              f"folded.", file=sys.stderr)
        return [], [("<fold>", _wf)]
    # --allow-resumed: names must be runs the validator declares resumed. Checked BEFORE anything is read or written.
    allow_resumed = tuple(allow_resumed)
    declared = getattr(_CHECKER, "PAS_RESUMED_TD3", {})
    bad_names = [n for n in allow_resumed if n not in declared]
    if bad_names:
        msg = (f"{R_ALLOW} --allow-resumed {', '.join(bad_names)}: not a declared resumed run "
               f"(check_stage11_run.PAS_RESUMED_TD3: {', '.join(sorted(declared))})")
        print(f"\n{msg}\nNOTHING WRITTEN.", file=sys.stderr)
        return [], [("<fold>", msg)]
    bad_mix = [a for a in allow_mixed_arms if not re.fullmatch(r"[a-z0-9]+:[a-z0-9]+", a)]
    if bad_mix:
        msg = f"{R_ALLOW} --allow-mixed-arms {', '.join(bad_mix)}: expected sim:algo (for example pas:td3)"
        print(f"\n{msg}\nNOTHING WRITTEN.", file=sys.stderr)
        return [], [("<fold>", msg)]
    names_seen, names_resumed = set(), set()
    rows, refused = [], []
    seen = {}                   # (cell, seed) -> (path, which --src tree claimed it)
    superseded = []             # expected: a lower-precedence tree re-offering a claimed run
    other_arm = 0               # skipped by --only-arm
    arms = collections.defaultdict(set)     # (sim, algo) -> arms folded
    # Per-STACK, not global: each stack has its own plant, so a global count of distinct hashes is
    # always >1 and would cry wolf on every fold. What matters is one stack changing mid-campaign.
    hashes = collections.defaultdict(collections.Counter)
    blocking_mixed = {}
    paths = []
    for rank, s_dir in enumerate(srcs):         # --src order IS the precedence order
        paths.extend((p, rank, s_dir) for p in
                     sorted(glob.glob(os.path.join(s_dir, "**", "*.json"), recursive=True)))
    for p, rank, s_dir in paths:
        try:
            rec = json.load(open(p))
        except (ValueError, OSError) as e:
            refused.append((p, f"unreadable: {e}"))
            continue
        rec = normalise(rec)
        if rec is None:
            continue                                    # genuinely not an eval payload
        names_seen.add(run_name_of(rec))
        if only_arm and arm_of(rec) != only_arm:
            other_arm += 1
            continue
        cell = f"{rec['sim']}_{rec['scenario']}_{rec['algo']}"
        seed = _seed_from(rec)
        # A run already claimed by a HIGHER-precedence tree is superseded whatever state this copy is
        # in -- judging it first would report a superseded payload as a refusal.
        if (cell, seed) in seen and seen[(cell, seed)][1] != rank:
            superseded.append((p, f"{cell} seed {seed} -- superseded by {seen[(cell, seed)][0]}"))
            continue
        ok, why = classify(rec, rule, lenient_arms, allow_resumed)
        if not ok:
            refused.append((p, why))
            continue
        if rec.get("train_resumed_from"):
            names_resumed.add(run_name_of(rec))         # classify let it through: it was named
        c = rec["contract"]
        k = headline_key(rec["scenario"])

        # One (cell, seed), one row -- but WHY it is a second matters, and the two cases are not
        # the same fault:
        #   across trees  the caller stated precedence by --src order, so a lower-precedence tree
        #                 re-offering a claimed run is EXPECTED. First wins (handled above).
        #   within a tree nothing states which of the two is right, and a trainer change leaves the
        #                 contract hash identical between them. Refuse, and write nothing.
        key = (cell, seed)
        if key in seen:
            refused.append((p, f"duplicate {cell} seed {seed} WITHIN {s_dir} "
                               f"-- also at {seen[key][0]}; nothing states which is right"))
            continue
        seen[key] = (p, rank)

        hashes[rec["sim"]][c["contract_hash"]] += 1
        arm = arm_of(rec)
        arms[(rec["sim"], rec["algo"])].add(arm)
        ne, ns = rec.get("train_num_envs"), rec.get("train_n_steps")
        rows.append({
            "cell": cell,
            "sim": rec["sim"], "scenario": rec["scenario"], "algo": rec["algo"],
            "seed": seed, "metric": k, "value": rec[k],
            "protocol": c["protocol"], "contract_hash": c["contract_hash"],
            "uav_root": c.get("uav_root", ""),
            "reward_mode": rec.get("reward_mode") or rec.get("train_reward_mode", ""),
            "spawn_jitter": rec.get("spawn_jitter", ""), "episodes": rec.get("episodes", ""),
            "eval_seed": rec.get("eval_seed", ""),
            "arm": arm, "ckpt_rule": ckpt_rule_of(rec),
            "chosen_ckpt": os.path.basename(str(rec.get("ckpt", ""))),
            "train_num_envs": ne, "train_n_steps": "" if ns is None else ns,
            "train_rollout": ne * ns if isinstance(ne, int) and isinstance(ns, int) else "",
            "train_reward_mode": rec.get("train_reward_mode", ""),
            "source": p,
        })

    dups = [(p, w) for p, w in refused if "WITHIN" in w]
    # A hash refusal BLOCKS THE WRITE, exactly as a duplicate does. It means one of two things --
    # a wrong-plant payload sitting in a tree the fold was told is canonical, or a cell missing from
    # the expected-hash table -- and both need a human. Neither may shrink the canonical table.
    # Without this, the first version of the guard would have silently rewritten resultsV3 from 160
    # rows to 122: refused rows were merely dropped and the file was still written.
    wrong_plant = [(p, w) for p, w in refused if w.startswith(R_HASH) or w.startswith(R_TABLE)]
    # An objective refusal BLOCKS THE WRITE too: a course payload inside a harmonized source tree means the
    # trees were mixed, and a person has to separate them. Dropping it silently would hide the mix.
    wrong_objective = [(p, w) for p, w in refused if w.startswith(R_OBJECTIVE)]
    for p, why in refused:
        print(f"REFUSE {p}: {why}", file=sys.stderr)
    if superseded:
        print(f"\nsuperseded by --src precedence ({len(superseded)}):", file=sys.stderr)
        for p, why in superseded:
            print(f"  skip {p}: {why}", file=sys.stderr)
    print(f"\naccepted {len(rows)}   refused {len(refused)}"
          + (f"   other arms skipped {other_arm}" if only_arm else ""))
    mixed = {k: v for k, v in arms.items() if len(v) > 1}
    arm_rows = collections.Counter((r["sim"], r["algo"], r["arm"]) for r in rows)
    for (sim, algo), v in sorted(mixed.items()):
        # --allow-mixed-arms sim:algo lets ONE kind of mix through: arms that differ only by where the update ran (cpu_td3_1env beside
        # cpu_td3_1env_cudaupd). Any other mix (a different shape, a different collection) is the hazard this guard exists for.
        by_dev = {a[:-len(ARM_DEVICE_SUFFIX)] if a.endswith(ARM_DEVICE_SUFFIX) else a for a in v}
        if f"{sim}:{algo}" in allow_mixed_arms and len(by_dev) == 1:
            counts = ", ".join(f"{a} x{arm_rows[(sim, algo, a)]}" for a in sorted(v))
            print(f"MIXED ARMS ALLOWED (--allow-mixed-arms {sim}:{algo}): {sim} {algo} folds {len(v)} arms: {counts}. "
                  f"The update device differs between them; every row keeps its own arm label.", file=sys.stderr)
            continue
        print(f"MIXED ARMS: {sim} {algo} folds {sorted(v)} -- one output holds one arm per "
              f"(sim, algo). Nothing written.", file=sys.stderr)
        if f"{sim}:{algo}" in allow_mixed_arms:
            print(f"  (--allow-mixed-arms {sim}:{algo} was given, but these arms differ by more than the update device)", file=sys.stderr)
        blocking_mixed[(sim, algo)] = v
    for a in allow_mixed_arms:
        if a not in {f"{k[0]}:{k[1]}" for k in mixed}:
            print(f"note: --allow-mixed-arms {a} given but {a.replace(':', ' ')} folds a single arm", file=sys.stderr)
    # Per-SIM hash counts are INFORMATIONAL, not a warning. gym-pybullet legitimately carries 8 or
    # more distinct hashes (one per unified cell, plus the shim's extra module on the td3 side), so
    # "more than one" fired on every gpb fold and was permanent noise -- output nobody reads is
    # output that hides the line that matters. The real check is per CELL, in _hash_ok(), which
    # refuses rather than warns.
    for sim, counts in sorted(hashes.items()):
        if len(counts) > 1:
            print(f"note: {sim} folded {len(counts)} distinct contract hashes "
                  f"({', '.join(f'{h} x{n}' for h, n in counts.most_common())}) -- each was checked "
                  f"against its own cell's expected set", file=sys.stderr)

    if dups:
        print(f"\n{len(dups)} AMBIGUOUS duplicate(s) inside a single --src tree. Nothing written.\n"
              "Split the tree, or pass the trees separately in precedence order -- the files cannot\n"
              "settle it, and a trainer change leaves the contract hash identical between a\n"
              "superseded run and the run that replaced it.", file=sys.stderr)
        return rows, refused
    if wrong_objective:
        print(f"\n{len(wrong_objective)} course-arm payload(s) in the {FOLD_OBJECTIVE} fold. NOTHING WRITTEN.\n"
              "The course arm is a different objective (course-reward-arm.md §4.4); fold it into its own tree.",
              file=sys.stderr)
        for pth, why in wrong_objective[:10]:
            print(f"  {os.path.basename(pth)}", file=sys.stderr)
        return rows, refused
    # A name given to --allow-resumed must fit a payload that WAS resumed and was accepted. A name that matches no payload, or only a
    # payload that never resumed, is a wrong tree or a typo, and the exception is for exactly those two runs: say so and write nothing.
    unused = [n for n in allow_resumed if n not in names_resumed]
    if unused:
        for n in unused:
            why = ("matches no payload" if n not in names_seen else "has no resumed payload among the accepted ones")
            msg = f"{R_ALLOW} --allow-resumed {n}: {why}"
            refused.append(("<fold>", msg))
            print(f"\n{msg}", file=sys.stderr)
        print("NOTHING WRITTEN.", file=sys.stderr)
        return rows, refused
    if wrong_plant:
        print(f"\n{len(wrong_plant)} payload(s) refused on the contract hash. NOTHING WRITTEN.\n"
              "Either a payload flew a plant this cell may not carry, or the cell is missing from\n"
              "check_stage11_run.HASH. Both need a person; neither may silently shrink the table.",
              file=sys.stderr)
        for pth, why in wrong_plant[:10]:
            print(f"  {os.path.basename(pth)}: {why}", file=sys.stderr)
        if len(wrong_plant) > 10:
            print(f"  ... +{len(wrong_plant) - 10} more", file=sys.stderr)
        return rows, refused
    if blocking_mixed:
        return rows, refused + [("<fold>", "mixed arms")]

    if not rows:
        # A blanket rule, deliberately below the specific ones: an empty table is never an answer.
        # Whatever the reason, writing a header-only per_seed.csv over a canonical one destroys it.
        print("\n0 rows accepted. NOTHING WRITTEN -- an empty table is not a fold result.",
              file=sys.stderr)
        return rows, refused

    # Only the hash, duplicate and mixed-arm refusals above block the write. Every other refusal --
    # no training shape (an un-restamped or late-restamped tree), hollow, no eval_seed, wrong
    # checkpoint rule, resumed -- DROPS the row and the table is still written, exit 0. A close-out
    # fold whose last runs were restamped late would lose them silently. These two flags make the
    # expected shape of the fold an assertion instead of a sentence in ARM.md.
    if strict and refused:
        print(f"\n--strict: {len(refused)} payload(s) refused. NOTHING WRITTEN.", file=sys.stderr)
        return rows, refused + [("<fold>", f"{R_STRICT} {len(refused)} refused")]
    if expect_rows is not None and len(rows) != expect_rows:
        print(f"\n--expect-rows {expect_rows}: accepted {len(rows)}. NOTHING WRITTEN.",
              file=sys.stderr)
        return rows, refused + [("<fold>", f"{R_COUNT} expected {expect_rows}, accepted {len(rows)}")]

    if dry_run:
        print("(dry run -- nothing written)")
        return rows, refused

    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, "per_seed.csv")
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {dst}")
    return rows, refused


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, action="append",
                    help="eval-payload tree; repeat for a composite arm. ORDER IS PRECEDENCE: the "
                         "first --src to claim a (cell, seed) keeps it, later ones are refused.")
    ap.add_argument("--out", default="resultsV3")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ckpt-rule", choices=sorted(RULES), default="final",
                    help="final = final_model.zip -> resultsV3/per_seed.csv; v5rule = v5's checkpoint "
                         "selection -> resultsV3/v5rule/. v6 reports BOTH, side by side (the PI "
                         "2026-09-21); neither is 'the headline'. Never both in one output.")
    ap.add_argument("--allow-missing-eval-seed", action="append", default=[], metavar="ARM",
                    help="accept payloads of this arm without eval_seed (older evaluator)")
    ap.add_argument("--only-arm", help="fold only payloads of this arm (a comparison-arm table)")
    ap.add_argument("--expect-rows", type=int, metavar="N",
                    help="write nothing, and exit 1, unless exactly N rows are accepted (checked on "
                         "--dry-run too)")
    ap.add_argument("--strict", action="store_true",
                    help="write nothing, and exit 1, if ANY payload is refused, whatever the reason "
                         "(superseded-by-precedence skips are not refusals)")
    ap.add_argument("--allow-resumed", action="append", default=[], metavar="RUN[,RUN...]",
                    help="accept train_resumed_from for these pas TD3 runs only (names declared in check_stage11_run.PAS_RESUMED_TD3), and only "
                         f"the checkpoint {ALLOWED_RESUME_CKPT}. A name that matches no resumed payload is an error")
    ap.add_argument("--allow-mixed-arms", action="append", default=[], metavar="SIM:ALGO",
                    help="fold arms that differ ONLY by the update device (cpu_td3_1env beside cpu_td3_1env_cudaupd) for this sim:algo, "
                         "printing the mix; any other mix still blocks the write")
    a = ap.parse_args()
    rows, refused = fold(a.src, a.out, a.dry_run, a.ckpt_rule, tuple(a.allow_missing_eval_seed),
                         a.only_arm, a.expect_rows, a.strict,
                         allow_resumed=tuple(x for v in a.allow_resumed for x in v.split(",") if x),
                         allow_mixed_arms=tuple(x for v in a.allow_mixed_arms for x in v.split(",") if x))
    # A BLOCKED WRITE MUST NOT EXIT 0. This used to look only for WITHIN / "mixed arms", so a fold
    # stopped by the hash guard printed "NOTHING WRITTEN" and returned success -- a shell chain would
    # have read it as a completed fold.
    bad = any("WITHIN" in w or w == "mixed arms" or w.startswith(R_HASH) or w.startswith(R_TABLE)
              or w.startswith(R_COUNT) or w.startswith(R_STRICT) or w.startswith(R_OBJECTIVE) or w.startswith(R_ALLOW)
              for _, w in refused)
    sys.exit(1 if (bad or not rows) else 0)
