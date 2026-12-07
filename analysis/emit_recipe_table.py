#!/usr/bin/env python3
"""Emit the rows of Table 7 (tab:recipe), "IsaacLab PPO under three configurations".

    .venv/bin/python analysis/emit_recipe_table.py                    # write tables/recipe_rows.tex + recipe_summary.json
    .venv/bin/python analysis/emit_recipe_table.py --allow-partial    # same, cells with fewer than 5 seeds allowed
    .venv/bin/python analysis/emit_recipe_table.py --check MAIN.tex   # diff the marked block, exit 1 on any difference
    .venv/bin/python analysis/emit_recipe_table.py --paste MAIN.tex   # rewrite the marked block in place

Rows = S1.S8 with the matrix's row labels. Columns, each cell `\\makecell[r]{final$\\pm$std\\\\{\\scriptsize best}}` (final: mean, sample std (n-1) over
seeds; best: mean only, in \\scriptsize, its std is in the supplement; one decimal, no bold):
  A  matrix column, 128 envs x 64 steps, 5M transitions: the IsaacLab PPO values of emit_v6_tables.py, by its own load/cells
     code path (S5/S7/S8 of kind task, the G3 fold), so A equals Table 5's IsaacLab PPO column cell for cell.
  B  reference recipe, 256 x 16, 5M: S1/S2/S3 from the arm resultsV4/arms/il_ppo_256x16 (per_seed.csv = final rule,
     v5rule/per_seed.csv = best rule), S4/S6 from course-reward payloads c256_<S>_s<seed>_{F,B}.json, S5/S7/S8 from the task-reward
     arm resultsV4/arms/task_il_ppo_256x16 (final and v5rule/per_seed.csv; metric task_completion_rate).
  C  reference recipe, 256 x 16, 20M: payloads u_<S>_s<seed>_{F,B}.json for S1/S2/S3/S4/S6 (fresh runs), S5/S7/S8 from the task-reward
     arm resultsV4/arms/task_il_ppo_256x16_20m.
r15 (the PI 2026-11-30): column C left the supplement's table (analysis/inputs/supp_moved_r14.tex). The block renders SHOWN = A, B;
build, summary and n_table still carry C (emit_balance_table.il20, check_prose_v6's 20 M guards and plot_v6_levers read it).
r73g: the old-reward S5/S7/S8 payloads (u_S5/S7/S8, c256_S7, b256_S5/S8, resultsV3's S5/S7/S8 arm rows) stay on disk but are no longer read.
With --b256-dir (default analysis/inputs/data/recipe/b256) holding b256_<S>_s<seed>_{F,B}.json (the arm's 25 runs re-scored by the paper's
evaluator: F = final_model.zip, B = the best-rule screen over the 21 saved checkpoints; the run directory of each unit is pinned in
vision/arm_b256_cells.py), the S1/S2/S3 cells of column B take their BEST half from the B payloads, while the FINAL half is
the arm's per_seed.csv, whose S1/S2/S3 rows are these F payloads (folded 2026-10-23 by analysis/inputs/b256_fold/fold_b256_arm.py),
so the re-score check compares the F payload with itself and prints no difference. The check stays: every difference from the
arm's final is printed and listed in the summary (b256_deltas); a difference beyond B256_REFUSE = 20 points refuses (not the same
checkpoint). Without b256 payloads the arm CSV gives the final half and the best half renders `--`.
Headline keys: S1/S2 reach_success_rate, S3 track_success_rate_gated, S4/S6 completion_rate (no fallback: a payload without the key
refuses and the message names the completion keys it does have); S5/S7/S8 task_completion_rate, read from the task arms through
emit_v6_tables._row (the matrix's own task-row checks: reward, constants, completion metric, payload agreement).

REFUSES (exit 1, nothing written) on any of:
  * a payload carrying an `error` key; S4/S6 payload whose reward_mode is not `course`; S1/S2/S3 payload on the course reward;
  * a payload whose `ckpt` path lacks `/jobs/<unit>/` for its own unit (a selection run standing in for a fresh run);
  * train_num_envs / train_n_steps / train_timesteps present and different from the column's configuration;
  * a payload whose `scenario` (or `task`) or train_seed disagrees with its file name;
  * a checkpoint rule that is not the file's rule (final_model under F, a return-screened checkpoint under B);
  * the arm's rows: protocol != v6, jitter != 0.1, episodes != 100, eval_seed (when recorded) != 900, uav_root not uav_v6, a contract
    hash fold_v3._hash_ok does not allow, a CSV value that differs from its payload, a cell without exactly seeds 1-5, a duplicate seed;
  * column C with missing units, unless --allow-partial (the list of missing units is printed).
Column B never refuses on missing data: a missing S4/S6/S7 unit, a missing arm file or a missing v5rule/per_seed.csv renders `--`
and prints a warning that lists what is missing. Under --allow-partial a cell with 1-4 seeds renders from those seeds; --paste
refuses to paste any block that has a partial or `--` half.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_v6_tables as E  # noqa: E402  (loading, formatting, labels: reused, not copied)

fold_v3 = E.fold_v3
Refuse = E.Refuse

SCEN = E.SCEN
SEEDS = E.SEEDS
RULES = E.RULES                       # final, best
COURSE_SC = ["S4", "S6"]              # r73g: S7 is a task scenario now; the course payloads of columns B and C are S4 and S6
TASK_SC = E.TASK_SC                   # S5 S7 S8: columns B and C read these from the task arms
ARM_SC = ["S1", "S2", "S3"]           # column B reads these from the arm il_ppo_256x16 (its S5/S8 rows moved to resultsV4/reference)
FRESH_C_SC = ["S1", "S2", "S3", "S4", "S6"]   # column C's own payloads u_<S>_s<seed>
HEADLINE = {"S1": "reach_success_rate", "S2": "reach_success_rate", "S3": "track_success_rate_gated",
            "S4": "completion_rate", "S6": "completion_rate"}
TASK_HEADLINE = E.TASK_METRIC          # task_completion_rate
RULE_FILE = {"final": "F", "best": "B"}
RULE_CKPT = {"final": "final_model", "best": "v5rule_screen"}          # fold_v3.ckpt_rule_of vocabulary
IL_TASK = fold_v3._IL_TASK

# column -> configuration. B and C share the reference recipe's shape; the budget tells them apart.
COLUMNS = {
    "A": {"label": "128x64, 5M (matrix)"},
    "B": {"label": "256x16, 5M", "envs": 256, "steps": 16, "timesteps": 5_000_000, "prefix": "c256", "fresh": COURSE_SC,
          "task_arm": "task_il_ppo_256x16"},
    "C": {"label": "256x16, 20M", "envs": 256, "steps": 16, "timesteps": 20_000_000, "prefix": "u", "fresh": FRESH_C_SC,
          "task_arm": "task_il_ppo_256x16_20m"},
}
ARM_NAME = "il_ppo_256x16"

# The three payload sets live in the repository, under the root that emit_v6_tables.repo_root() finds by walking up from the
# script to the repository marker (never by counting parent directories), so the table regenerates from inputs that are tracked.
RECIPE_DATA = os.path.join(E.ROOT, "analysis", "inputs", "data", "recipe")
DEFAULT_C256 = os.path.join(RECIPE_DATA, "c256")
DEFAULT_U = os.path.join(RECIPE_DATA, "u")
DEFAULT_B256 = os.path.join(RECIPE_DATA, "b256")
B256_HOME = "/<home-A>"          # the host home the b256 run directories (vision/arm_b256_cells.py UNIT_TABLE) are relative to
B256_REFUSE = 20.0                 # a re-scored final farther than this from the arm's recorded final is not the same checkpoint: refuse (smaller differences are printed)
_B256_IMPORT_ERROR = None
try:
    sys.path.insert(1, os.path.join(HERE, "vision"))
    import arm_b256_cells as B256  # noqa: E402  (the pinned 25-unit table: unit -> run directory, and the 21-candidate screen)
except Exception as _e:  # pragma: no cover
    B256 = None
    _B256_IMPORT_ERROR = _e

OUT_DEFAULT = os.path.join(E.ROOT, "analysis", "inputs", "tables", "recipe_rows.tex")
SHOWN = "AB"     # r15: the columns the V6_RECIPE block renders; the 20 M column C left the supplement (it is still built)
BEGIN, END = "%% V6_RECIPE_BEGIN", "%% V6_RECIPE_END"
BLOCK_RE = re.compile(rf"({re.escape(BEGIN)}[^\n]*\n)(.*?)({re.escape(END)})", re.S)


# ------------------------------------------------------------------------------------------------ roots
def find_data_root(root=None):
    """The tree that holds analysis/inputs/campaign (ignored by git, so a worktree does not have it): this checkout if it does, else
    the main working tree of the same repository."""
    root = root or E.ROOT
    if os.path.isdir(os.path.join(root, "results", "campaign")):
        return root
    try:
        common = subprocess.run(["git", "-C", root, "rev-parse", "--git-common-dir"], capture_output=True, text=True,
                                check=True).stdout.strip()
        cand = os.path.dirname(os.path.abspath(os.path.join(root, common)))
        if os.path.isdir(os.path.join(cand, "results", "campaign")):
            return cand
    except (OSError, subprocess.CalledProcessError):
        pass
    return root


# ------------------------------------------------------------------------------------------------ payload checks
def _load_json(path):
    try:
        d = json.load(open(path))
    except (OSError, ValueError) as e:
        raise Refuse(f"{path}: unreadable ({e})")
    if not isinstance(d, dict):
        raise Refuse(f"{path}: not a JSON object")
    if d.get("error"):
        raise Refuse(f"{path}: payload carries an error ({d.get('error')})")
    return d


def _scenario_of(d):
    sc = d.get("scenario")
    if sc in (None, ""):
        sc = IL_TASK.get(d.get("task"))
    return sc


def _common_checks(d, path, sc, seed, rule, envs, steps, timesteps, need_eval_seed):
    """Checks shared by the fresh payloads and the arm payloads. Returns the headline value."""
    got = _scenario_of(d)
    if got != sc:
        raise Refuse(f"{path}: file name says {sc}, payload says {got!r}")
    if d.get("sim") not in (None, "il"):
        raise Refuse(f"{path}: sim {d.get('sim')!r}, want il")
    for k, want in (("algo", "ppo"), ("train_algo", "ppo"), ("train_seed", int(seed))):
        if d.get(k) is not None and d.get(k) != want:
            raise Refuse(f"{path}: payload {k}={d.get(k)!r}, file name says {want!r}")
    for k, want in (("train_num_envs", envs), ("train_n_steps", steps), ("train_timesteps", timesteps)):
        if k in d and d[k] != want:
            raise Refuse(f"{path}: {k}={d[k]!r}, this column is {want}")
    if d.get("spawn_jitter") != 0.1 or d.get("episodes", d.get("n")) != 100:
        raise Refuse(f"{path}: jitter/episodes {d.get('spawn_jitter')}/{d.get('episodes', d.get('n'))}, want 0.1/100")
    es = d.get("eval_seed")
    if es != 900 and not (es is None and not need_eval_seed):
        raise Refuse(f"{path}: eval_seed {es!r}, want 900")
    c = d.get("contract") or {}
    if c.get("protocol") != "v6":
        raise Refuse(f"{path}: protocol {c.get('protocol')!r}, want v6")
    if not str(c.get("uav_root", "")).rstrip("/").endswith("uav_v6"):
        raise Refuse(f"{path}: uav_root {c.get('uav_root')!r}")
    ok, why = fold_v3._hash_ok("il", sc, "ppo", str(c.get("contract_hash", "")))
    if not ok:
        raise Refuse(f"{path}: {why}")
    kind = fold_v3.ckpt_rule_of(d)
    if kind != RULE_CKPT[rule]:
        raise Refuse(f"{path}: checkpoint rule {kind} (ckpt {d.get('ckpt')}), a {rule}-rule file needs {RULE_CKPT[rule]}")
    key = HEADLINE[sc]
    if d.get(key) is None:
        have = sorted(k for k in d if "complet" in k)
        raise Refuse(f"{path}: no headline key {key} on {sc}; completion keys present: {have or 'none'} -- not falling back")
    return float(d[key])


def _course(d):
    return d.get("reward_mode") == "course" or d.get("train_reward_mode") == "course"


def read_fresh(path, col, sc, seed, rule):
    """One fresh-run payload (columns B S4/S6/S7 and C) -> headline value, or Refuse."""
    cfg = COLUMNS[col]
    d = _load_json(path)
    unit = f"{cfg['prefix']}_{sc}_s{seed}"
    if f"/jobs/{unit}/" not in str(d.get("ckpt", "")):
        raise Refuse(f"{path}: ckpt {d.get('ckpt')!r} is not from /jobs/{unit}/ -- a selection run standing in for a fresh run?")
    if sc in COURSE_SC:
        if d.get("reward_mode") != "course" or d.get("train_reward_mode") not in (None, "course"):
            raise Refuse(f"{path}: {sc} needs the course reward, got reward_mode={d.get('reward_mode')!r} "
                         f"train_reward_mode={d.get('train_reward_mode')!r}")
    elif _course(d):
        raise Refuse(f"{path}: {sc} is a harmonized-reward scenario but the payload is on the course reward")
    return _common_checks(d, path, sc, seed, rule, cfg["envs"], cfg["steps"], cfg["timesteps"], need_eval_seed=True)


def read_b256(path, sc, seed, rule):
    """One b256 payload (column B S1/S2/S3: the arm's run re-scored under one rule) -> headline value, or Refuse."""
    if B256 is None:
        raise Refuse(f"{path}: the b256 unit table (vision/arm_b256_cells.py) cannot be imported: {_B256_IMPORT_ERROR}")
    d = _load_json(path)
    unit = f"b256_{sc}_s{seed}"
    try:
        run = f"{B256_HOME}/{B256.rundir_rel(unit)}"
    except ValueError as e:
        raise Refuse(f"{path}: {e}")
    ck = str(d.get("ckpt", ""))
    if rule == "final":
        if ck != f"{run}/final_model.zip":
            raise Refuse(f"{path}: ckpt {ck!r} is not {run}/final_model.zip (the pinned run of {unit})")
    else:
        if not (ck == f"{run}/final_model.zip" or os.path.dirname(ck) == f"{run}/ckpt"):
            raise Refuse(f"{path}: ckpt {ck!r} is not the final model of {unit} or a checkpoint directly below {run}/ckpt/")
        if d.get("select_by") != "reward" or d.get("screen_n_candidates") != B256.N_CANDIDATES:
            raise Refuse(f"{path}: select_by {d.get('select_by')!r} over screen_n_candidates {d.get('screen_n_candidates')!r}; "
                         f"want 'reward' over exactly {B256.N_CANDIDATES} candidates")
    if _course(d):
        raise Refuse(f"{path}: {sc} is a harmonized-reward scenario but the payload is on the course reward")
    return _common_checks(d, path, sc, seed, rule, 256, 16, 5_000_000, need_eval_seed=True)


def scan_b256(directory, problems, warnings):
    """{(sc, rule): {seed: (value, path)}} for column B's five harmonized scenarios from the b256 payloads, and the missing list.
    No b256 payload at all returns ({}, []): the caller then uses the arm CSV (a directory that exists but holds none is warned
    about; a directory that does not exist is the state before the screen ran and is silent)."""
    pat = re.compile(r"^b256_(S\d+)_s(\d+)_([FB])\.json$")
    names = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
    if not any(pat.match(n) for n in names):
        if os.path.isdir(directory):
            warnings.append(f"B: no b256 payloads under {directory} -- the best half of S1/S2/S3 renders `--` (arm CSV only)")
        return {}, []
    for name in names:
        m = pat.match(name)
        if not name.endswith(".json"):
            continue
        if not m:
            warnings.append(f"B: {directory}/{name} does not match b256_<S>_s<seed>_<F|B>.json, ignored")
        elif m.group(1) in TASK_SC:
            continue                       # r73g: the old-reward S5/S8 re-scores stay on disk, no longer read
        elif m.group(1) not in ARM_SC:
            problems.append(f"B: {name}: {m.group(1)} is not one of the arm's harmonized scenarios (S1/S2/S3)")
        elif m.group(2) not in SEEDS:
            problems.append(f"B: {name}: seed {m.group(2)} outside 1-5")
    found, missing = {}, []
    for sc in ARM_SC:
        for rule in RULES:
            vals = {}
            for s in SEEDS:
                unit = f"b256_{sc}_s{s}_{RULE_FILE[rule]}"
                p = os.path.join(directory, unit + ".json")
                if not os.path.exists(p):
                    missing.append(unit)
                    continue
                try:
                    vals[s] = (read_b256(p, sc, s, rule), p)
                except Refuse as e:
                    problems.append(str(e))
            found[(sc, rule)] = vals
    return found, missing


# ------------------------------------------------------------------------------------------------ sources
def scan_fresh(directory, col, scenarios, problems, warnings):
    """{(sc, rule): {seed: (value, path)}} for the scenarios this column reads from `directory`, plus the list of missing units."""
    cfg = COLUMNS[col]
    found = {}
    missing = []
    pat = re.compile(rf"^{cfg['prefix']}_(S\d+)_s(\d+)_([FB])\.json$")
    if os.path.isdir(directory):
        for name in sorted(os.listdir(directory)):
            m = pat.match(name)
            if not name.endswith(".json"):
                continue
            if not m:
                warnings.append(f"{col}: {directory}/{name} does not match {cfg['prefix']}_<S>_s<seed>_<F|B>.json, ignored")
            elif m.group(1) in TASK_SC:
                continue                   # r73g: the old-reward unit stays on disk, no longer read (the task arm supplies the cell)
            elif m.group(1) not in scenarios:
                warnings.append(f"{col}: {name} is a {m.group(1)} unit; this column does not read {m.group(1)} from here, ignored")
            elif m.group(2) not in SEEDS:
                problems.append(f"{col}: {name}: seed {m.group(2)} outside 1-5")
    else:
        warnings.append(f"{col}: payload directory {directory} does not exist")
    for sc in scenarios:
        for rule in RULES:
            vals = {}
            for s in SEEDS:
                unit = f"{cfg['prefix']}_{sc}_s{s}_{RULE_FILE[rule]}"
                p = os.path.join(directory, unit + ".json")
                if not os.path.exists(p):
                    missing.append(unit)
                    continue
                try:
                    vals[s] = (read_fresh(p, col, sc, s, rule), p)
                except Refuse as e:
                    problems.append(str(e))
            found[(sc, rule)] = vals
    return found, missing


def _arm_rows(path, rule, data_root, problems):
    """{(sc, seed): (value, source)} for the arm's five harmonized scenarios under one rule's CSV."""
    out, bad = {}, set()
    for r in csv.DictReader(open(path)):
        sc = r["scenario"]
        if r.get("arm") != ARM_NAME:
            problems.append(f"{path} {r['cell']} s{r['seed']}: arm {r.get('arm')!r}, want {ARM_NAME}")
            continue
        if sc not in ARM_SC:
            continue                       # S4/S6/S7 rows of the arm are harmonized-reward; column B takes them from c256
        where = f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)} {r['cell']} s{r['seed']}"
        try:
            if r["sim"] != "il" or r["algo"] != "ppo":
                raise Refuse(f"{r['sim']}/{r['algo']} row")
            if r["protocol"] != "v6":
                raise Refuse(f"protocol {r['protocol']}")
            if float(r["spawn_jitter"]) != 0.1 or int(r["episodes"]) != 100 or r["eval_seed"] not in ("", "900"):
                raise Refuse(f"jitter/episodes/eval_seed {r['spawn_jitter']}/{r['episodes']}/{r['eval_seed']}")
            if not r["uav_root"].rstrip("/").endswith("uav_v6"):
                raise Refuse(f"uav_root {r['uav_root']}")
            if (r["train_num_envs"], r["train_n_steps"]) != ("256", "16"):
                raise Refuse(f"training shape {r['train_num_envs']}x{r['train_n_steps']}, want 256x16")
            if r["ckpt_rule"] not in ({"final_model"} if rule == "final" else {"v5rule_best_eval", "v5rule_screen"}):
                raise Refuse(f"ckpt_rule {r['ckpt_rule']} in the {rule} table")
            if r["reward_mode"] == "course" or r["train_reward_mode"] == "course":
                raise Refuse("course reward on a harmonized scenario")
            if r["metric"] != HEADLINE[sc]:
                raise Refuse(f"metric {r['metric']}, want {HEADLINE[sc]}")
            ok, why = fold_v3._hash_ok("il", sc, "ppo", r["contract_hash"])
            if not ok:
                raise Refuse(why)
            src = r["source"] if os.path.isabs(r["source"]) else os.path.join(data_root, r["source"])
            if not os.path.exists(src):
                raise Refuse(f"payload missing: {r['source']}")
            d = _load_json(src)
            if _course(d):
                raise Refuse("payload on the course reward")
            v = float(r["value"])
            pv = _common_checks(d, src, sc, r["seed"], rule, 256, 16, 5_000_000, need_eval_seed=False)
            if abs(pv - v) > 1e-6:
                raise Refuse(f"CSV value {v} != payload {HEADLINE[sc]} {pv}")
            if (sc, r["seed"]) in out:
                raise Refuse("duplicate seed")
            out[(sc, r["seed"])] = (v, r["source"])
        except Refuse as e:
            problems.append(f"{where}: {e}")
            bad.add(sc)
    for sc in ARM_SC:
        got = sorted(s for (c, s) in out if c == sc)
        if got != SEEDS and sc not in bad:
            problems.append(f"{os.path.basename(path)} il_{sc}_ppo ({rule}): seeds {got}, want 1-5")
    return out


def scan_arm(arm_dir, data_root, problems, warnings):
    """{(sc, rule): {seed: (value, source)}} for column B's five harmonized scenarios, and the missing list."""
    found, missing = {}, []
    paths = {"final": os.path.join(arm_dir, "per_seed.csv"), "best": os.path.join(arm_dir, "v5rule", "per_seed.csv")}
    for rule in RULES:
        rows = {}
        if os.path.exists(paths[rule]):
            rows = _arm_rows(paths[rule], rule, data_root, problems)
        else:
            warnings.append(f"B: {paths[rule]} does not exist -- the {rule}-rule half of S1/S2/S3 renders `--`")
            missing.append(f"arm/{rule}:{os.path.relpath(paths[rule], arm_dir)}")
        for sc in ARM_SC:
            found[(sc, rule)] = {s: rows[(sc, s)] for s in SEEDS if (sc, s) in rows}
    return found, missing


def scan_task_arm(arm_dir, col, data_root, problems, warnings):
    """{(sc, rule): {seed: (value, source)}} for S5/S7/S8 of column `col` from its task arm (resultsV4/arms/task_il_ppo_256x16[_20m]),
    and the missing list. Every row goes through emit_v6_tables._row with kind "task" (the matrix's own task-row checks: protocol,
    jitter/episodes/eval_seed, uav_root, hash, reward fields of the row and of the payload, metric task_completion_rate, the task
    constants and completion metric, the CSV value equal to the payload's), then the column's own checks: arm name, training shape
    and budget, exactly seeds 1-5 on exactly S5/S7/S8."""
    cfg = COLUMNS[col]
    name = f"task_{ARM_NAME}" + ("_20m" if col == "C" else "")
    found, missing = {}, []
    paths = {"final": os.path.join(arm_dir, "per_seed.csv"), "best": os.path.join(arm_dir, "v5rule", "per_seed.csv")}
    for rule in RULES:
        rows = {}
        if not os.path.exists(paths[rule]):
            warnings.append(f"{col}: {paths[rule]} does not exist -- the {rule}-rule half of S5/S7/S8 renders `--`")
            missing.append(f"{col}-task/{rule}")
        else:
            for r in csv.DictReader(open(paths[rule])):
                where = f"{os.path.basename(arm_dir)}/{'v5rule/' if rule == 'best' else ''}per_seed.csv {r['cell']} s{r['seed']}"
                try:
                    if r.get("arm") != name:
                        raise Refuse(f"arm {r.get('arm')!r}, want {name}")
                    if r["sim"] != "il" or r["algo"] != "ppo":
                        raise Refuse(f"{r['sim']}/{r['algo']} row")
                    if r["scenario"] not in TASK_SC:
                        raise Refuse(f"scenario {r['scenario']}: the task arm is S5/S7/S8 only")
                    if r["reward_mode"] != "task" or r["train_reward_mode"] != "task":
                        raise Refuse(f"reward {r['reward_mode']}/{r['train_reward_mode']}, a task-arm row is task/task")
                    if (r["train_num_envs"], r["train_n_steps"]) != (str(cfg["envs"]), str(cfg["steps"])):
                        raise Refuse(f"training shape {r['train_num_envs']}x{r['train_n_steps']}, want {cfg['envs']}x{cfg['steps']}")
                    rec = E._row("task", rule, r, {}, data_root)
                    d = E._payload(r["source"], data_root)
                    if d.get("train_timesteps") not in (None, cfg["timesteps"]):
                        raise Refuse(f"payload train_timesteps {d.get('train_timesteps')}, this column is {cfg['timesteps']}")
                    if d.get("train_num_envs") not in (None, cfg["envs"]) or d.get("train_n_steps") not in (None, cfg["steps"]):
                        raise Refuse(f"payload training shape {d.get('train_num_envs')}x{d.get('train_n_steps')}")
                    key = (r["scenario"], r["seed"])
                    if key in rows:
                        raise Refuse("duplicate seed")
                    rows[key] = (rec["head"], r["source"])
                except Refuse as e:
                    problems.append(f"{where}: {e}")
        for sc in TASK_SC:
            got = {s: rows[(sc, s)] for s in SEEDS if (sc, s) in rows}
            found[(sc, rule)] = got
            if rows and sorted(got) != SEEDS and not any(sc in w for w in problems):
                problems.append(f"{os.path.basename(arm_dir)} il_{sc}_ppo ({rule}): seeds {sorted(got)}, want 1-5")
    return found, missing


def scan_column_a(data_root, sources=None):
    """Column A through emit_v6_tables' own load()/cells(): {(sc, rule): {seed: (value, source)}}. r73g: S5/S7/S8 are kind task when
    the sources name the task arm (the default: resultsV4/arms), exactly as emit_v6_tables.cells() picks them."""
    sources = sources or E.default_sources(E.ROOT)
    D = E.load(sources, root=data_root)
    out = {}
    task_on = any(k[0] == "task" for k in D)
    if not task_on:
        raise Refuse("column A: the sources carry no task-reward arm (resultsV4/arms/task_s578_{ppo,td3}); S5/S7/S8 would read the "
                     "old reward")
    for sc in SCEN:
        kind = "task" if sc in TASK_SC else "course" if sc in COURSE_SC else "harm"
        for rule in RULES:
            # M1: column A is the script-default recipe; with the shared-recipe control in the matrix it loads as "script_<kind>"
            recs = D.get(("script_" + kind, rule, "il", sc, "ppo")) or D[(kind, rule, "il", sc, "ppo")]
            out[(sc, rule)] = {s: (recs[s]["head"], recs[s]["source"]) for s in SEEDS}
    return out


# ------------------------------------------------------------------------------------------------ build
class Table:
    def __init__(self):
        self.cells = {}          # (col, sc) -> {rule: {seed: (value, source)}}
        self.missing = {"B": [], "C": []}
        self.warnings = []
        self.partial = False
        self.b256 = False        # True when column B's S1/S2/S3 best half comes from the b256 payloads
        self.b256_deltas = []    # (sc, seed, recorded final, re-scored final) for every re-scored final that differs from the arm's


def build(data_root=None, arm_dir=None, c256_dir=None, u_dir=None, allow_partial=False, column_a=None, b256_dir=None,
          task_b_dir=None, task_c_dir=None):
    """Assemble all 24 cells. Raises Refuse on any bad payload and on missing column-C units (unless allow_partial)."""
    data_root = data_root or find_data_root()
    arm_dir = arm_dir or os.path.join(E.ROOT, "resultsV4", "arms", ARM_NAME)
    task_b_dir = task_b_dir or os.path.join(E.ROOT, "resultsV4", "arms", COLUMNS["B"]["task_arm"])
    task_c_dir = task_c_dir or os.path.join(E.ROOT, "resultsV4", "arms", COLUMNS["C"]["task_arm"])
    t = Table()
    problems = []
    a = column_a(data_root) if column_a else scan_column_a(data_root)
    for sc in SCEN:
        t.cells[("A", sc)] = {rule: a[(sc, rule)] for rule in RULES}

    arm_found, arm_missing = scan_arm(arm_dir, data_root, problems, t.warnings)
    c256_found, c256_missing = scan_fresh(c256_dir or DEFAULT_C256, "B", COURSE_SC, problems, t.warnings)
    u_found, u_missing = scan_fresh(u_dir or DEFAULT_U, "C", FRESH_C_SC, problems, t.warnings)
    tb_found, tb_missing = scan_task_arm(task_b_dir, "B", data_root, problems, t.warnings)
    tc_found, tc_missing = scan_task_arm(task_c_dir, "C", data_root, problems, t.warnings)
    b256_found, b256_missing = scan_b256(b256_dir or DEFAULT_B256, problems, t.warnings)
    if b256_found:
        # the best half comes from the b256 screen; the final half stays the arm's recorded value (the value the text reports), and the
        # re-scored finals are the consistency check: every difference is printed and kept, one beyond B256_REFUSE refuses
        for sc in ARM_SC:
            for s, (v, p) in sorted(b256_found[(sc, "final")].items()):
                ref = arm_found.get((sc, "final"), {}).get(s)
                if ref is None:
                    problems.append(f"B {sc} s{s}: b256 final {v} has no arm final to check against ({ARM_NAME}/per_seed.csv)")
                elif abs(v - ref[0]) > B256_REFUSE + 1e-9:
                    problems.append(f"B {sc} s{s}: b256 final {v} differs from the arm's recorded final {ref[0]} by more than {B256_REFUSE} points: "
                                    f"not the same checkpoint? ({p})")
                elif v != ref[0]:
                    t.b256_deltas.append((sc, s, ref[0], v))
                    t.warnings.append(f"B {sc} s{s}: re-scored final {v} vs the arm's recorded final {ref[0]} "
                                      f"(difference {v - ref[0]:+.1f}; the table keeps the recorded value)")
        t.b256 = True
        # the arm's best-rule CSV is not read when the b256 payloads give the best half: its absence is no longer a warning
        t.warnings = [w for w in t.warnings if "the best-rule half of S1/S2/S3 renders `--`" not in w]
        b_harm = {}
        for sc in ARM_SC:
            b_harm[(sc, "final")] = arm_found.get((sc, "final"), {})
            b_harm[(sc, "best")] = b256_found[(sc, "best")]
        b_missing = [m for m in arm_missing if m.startswith("arm/final")] + [m for m in b256_missing if m.endswith("_B")]
        for m in b256_missing:
            if m.endswith("_F"):
                t.warnings.append(f"B: {m}.json missing -- that re-scored final is not checked against the arm")
    else:
        b_harm, b_missing = arm_found, arm_missing
    for sc in SCEN:
        for col, src in (("B", b_harm if sc in ARM_SC else tb_found if sc in TASK_SC else c256_found),
                         ("C", tc_found if sc in TASK_SC else u_found)):
            t.cells[(col, sc)] = {rule: src[(sc, rule)] for rule in RULES}
    t.missing["B"] = b_missing + c256_missing + tb_missing
    t.missing["C"] = u_missing + tc_missing
    if problems:
        raise Refuse(f"{len(problems)} problem(s):\n  " + "\n  ".join(problems[:40]) +
                     (f"\n  ... +{len(problems) - 40} more" if len(problems) > 40 else ""))
    if t.missing["C"] and not allow_partial:
        miss = t.missing["C"]
        raise Refuse(f"column C: {len(miss)} unit(s) missing (use --allow-partial to render cells with fewer than 5 seeds):\n  "
                     + "\n  ".join(miss[:60]) + (f"\n  ... +{len(miss) - 60} more" if len(miss) > 60 else ""))
    t.partial = bool(t.missing["C"]) and allow_partial
    for col in ("B", "C"):
        for (c, sc), halves in sorted(t.cells.items()):
            if c != col:
                continue
            for rule, vals in halves.items():
                if len(vals) < 5:
                    if col == "B" and not allow_partial:
                        t.warnings.append(f"B {sc} {rule}: {len(vals)}/5 seeds -- renders `--`")
                    else:
                        t.partial = True
                        t.warnings.append(f"{col} {sc} {rule}: {len(vals)}/5 seeds" + (" -- renders `--`" if not vals else ""))
    return t


def half_stats(t, col, sc, rule, allow_partial):
    vals = t.cells[(col, sc)][rule]
    xs = [vals[s][0] for s in SEEDS if s in vals]
    if not xs or (col == "B" and len(xs) < 5 and not allow_partial):
        return None, None
    return E.ms(xs)


def render_cell(t, col, sc, allow_partial):
    f = E.fmt(*half_stats(t, col, sc, "final", allow_partial))
    b = E.fmt_mean(half_stats(t, col, sc, "best", allow_partial)[0])
    return E.pair_light(f, b)


def _label(sc):
    """The matrix's row label (emit_v6_tables._matrix_label in task mode): S5's headline is completion under the task reward."""
    return E._matrix_label({"task": {"kind": "task"}}, sc)


def render_rows(t, allow_partial=False):
    lines = []
    for sc in SCEN:
        cols = [render_cell(t, c, sc, allow_partial) for c in SHOWN]     # r15: A and B only
        lines.append(f"{_label(sc):<44} & " + " & ".join(cols) + r" \\")
    return "\n".join(lines) + "\n"


def n_table(t):
    """One line per scenario: seeds behind the final / best half of each column."""
    lines = []
    for sc in SCEN:
        parts = [f"{c} {len(t.cells[(c, sc)]['final'])}/{len(t.cells[(c, sc)]['best'])}" for c in "ABC"]
        lines.append(f"n {sc}  " + "   ".join(parts) + "   (final/best)")
    return "\n".join(lines)


def summary(t, allow_partial, data_root):
    out = {"columns": {c: COLUMNS[c]["label"] for c in "ABC"}, "allow_partial": allow_partial, "partial": t.partial,
           "b256": t.b256, "b256_refuse": B256_REFUSE,
           "b256_deltas": [{"scenario": sc, "seed": s, "recorded_final": a, "rescored_final": b} for (sc, s, a, b) in t.b256_deltas],
           "data_root": data_root, "headline": HEADLINE, "missing": t.missing, "warnings": t.warnings, "cells": {}}
    for (col, sc), halves in sorted(t.cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        cell = {}
        for rule in RULES:
            vals = halves[rule]
            xs = [vals[s][0] for s in SEEDS if s in vals]
            m, s_ = E.ms(xs)
            shown = half_stats(t, col, sc, rule, allow_partial)[0] is not None
            cell[rule] = {"n": len(xs), "shown": shown, "mean": m, "sd": s_,
                          "per_seed": {s: vals[s][0] for s in SEEDS if s in vals},
                          "source": {s: vals[s][1] for s in SEEDS if s in vals}}
        out["cells"][f"{col}_{sc}"] = cell
    return out


# ------------------------------------------------------------------------------------------------ main.tex block
def wrap(rows):
    return f"{BEGIN} (generated by analysis/emit_recipe_table.py; do not edit by hand)\n{rows}{END}\n"


def check_block(rows, main_path):
    text = open(main_path, encoding="utf-8").read()
    m = BLOCK_RE.search(text)
    if m is None:
        print(f"?? {BEGIN} / {END} markers not found in {main_path}")
        return 1
    if m.group(2) == rows:
        print("ok V6_RECIPE")
        return 0
    print("XX V6_RECIPE differs from the emit")
    print("--- main.tex:\n" + m.group(2) + "--- emit:\n" + rows)
    return 1


def paste_block(rows, main_path):
    text = open(main_path, encoding="utf-8").read()
    if BLOCK_RE.search(text) is None:
        print(f"?? {BEGIN} / {END} markers not found in {main_path}; nothing written")
        return 1
    new = BLOCK_RE.sub(lambda mm: mm.group(1) + rows + mm.group(3), text)
    open(main_path, "w", encoding="utf-8").write(new)
    print(f"pasted V6_RECIPE: {len(rows.splitlines())} rows -> {main_path}")
    return 0


def main(argv=None, column_a=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=OUT_DEFAULT, help="rows file; recipe_summary.json is written beside it")
    ap.add_argument("--allow-partial", action="store_true", help="render cells with fewer than 5 seeds (default: refuse)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", metavar="MAIN_TEX", help="compare with the marked block; exit 1 on any difference")
    g.add_argument("--paste", metavar="MAIN_TEX", help="replace the marked block (refuses a block with a partial or -- half)")
    ap.add_argument("--data-root", help="tree holding analysis/inputs/campaign (default: this checkout, else the main working tree)")
    ap.add_argument("--arm-dir", help=f"default resultsV4/arms/{ARM_NAME} (S1/S2/S3 of column B)")
    ap.add_argument("--task-b-dir", help="default resultsV4/arms/task_il_ppo_256x16 (S5/S7/S8 of column B)")
    ap.add_argument("--task-c-dir", help="default resultsV4/arms/task_il_ppo_256x16_20m (S5/S7/S8 of column C)")
    ap.add_argument("--c256-dir", default=DEFAULT_C256)
    ap.add_argument("--u-dir", default=DEFAULT_U)
    ap.add_argument("--b256-dir", default=DEFAULT_B256, help="b256_<S>_s<seed>_{F,B}.json of the arm re-scored under both rules (column B S1/S2/S3)")
    a = ap.parse_args(argv)
    data_root = a.data_root or find_data_root()
    try:
        t = build(data_root, a.arm_dir, a.c256_dir, a.u_dir, a.allow_partial, column_a, b256_dir=a.b256_dir,
                  task_b_dir=a.task_b_dir, task_c_dir=a.task_c_dir)
    except Refuse as e:
        print(f"REFUSE  {e}")
        return 1
    rows = render_rows(t, a.allow_partial)
    for w in t.warnings:
        print(f"WARNING {w}")
    print(n_table(t))
    if a.check:
        return check_block(rows, a.check)
    if a.paste:
        if t.partial or t.missing["B"] or t.missing["C"]:
            print("REFUSE paste: the block has partial or `--` halves; nothing written")
            return 1
        return paste_block(rows, a.paste)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write(wrap(rows))
    json.dump(summary(t, a.allow_partial, data_root), open(os.path.join(os.path.dirname(os.path.abspath(a.out)),
              "recipe_summary.json"), "w"), indent=1, sort_keys=True)
    print(f"wrote {a.out} and recipe_summary.json" + ("  [PARTIAL: do not paste]" if t.partial else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
