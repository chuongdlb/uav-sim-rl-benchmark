#!/usr/bin/env python3
"""The units of the EVAL-ONLY package "b256": the 25 existing IsaacLab PPO runs of the 256 x 16 / 5 M arm (S1 S2 S3 S5 S8 x seeds 1-5) scored with the paper's IL scorer, the latched evaluator
(md5 18b0b829, run_job.sh eval_nc), under BOTH rules from one scorer: F = final_model.zip, B = the best-rule screen over the 21 candidates (the 20 periodic checkpoints of ckpt/ plus final_model.zip,
--select_by reward), with exactly the arguments of the NAME_F and NAME_B jobs of u_series.sh. Their list, the evaluator's arguments, the run-directory pre-flight and the payload check of one unit.
Standard library only (u_cells.py and scenario_table.py beside it; the runner is arm_b256_series.sh). It reads files and writes nothing.

THE ALLOWANCE. These runs come from an older trainer (their meta.json has no recipe, lane, python_exe, lib_versions or num_timesteps_done, and three different key sets). The checks of u_check.py (C-1) would
refuse them; this package accepts them under ONE explicit allowance: the table below IS the allowance. A directory that is not one of these 25, a scenario or seed that is not the table's, or a meta value that
differs from the table's is refused. The contract block of the meta is pinned per unit: the six pilot_b units (NO_CONTRACT_BLOCK) record none (their pinned hash is None: a block they do carry must hold the
scenario's hash); every other unit must carry a block with the pinned hash, and a meta of one of those that lacks the block is refused. EVERY new payload (F and B) must carry its own contract hash equal to the
scenario's CURRENT hash (SCENARIO_HASH, the hash of the plant the evaluator imported) and the band DC 0.7992 / DD 0.1004.

  arm_b256_cells.py list --home DIR                      one line per unit: unit, run directory under DIR, the F job name, the B job name; tab separated
  arm_b256_cells.py args UNIT F|B --home DIR             the evaluator's arguments for the unit and rule, one line
  arm_b256_cells.py admit RELDIR                         prints the unit name of a run directory (relative to $HOME) or REFUSEs (exit 2)
  arm_b256_cells.py preflight --home DIR UNIT...         the run directories of the units (including the sha256 of final_model.zip against FINAL_SHA256): exit 0 (every line "UNIT: OK"), 1 (REFUSE lines), 2 (a name that is not in the table)
  arm_b256_cells.py check UNIT F|B --home DIR --out-dir DIR   checks OUT/<UNIT>_<F|B>.json (and the run directory, pins included), prints one JSON record; exit 0 ok, 1 problems, 2 usage
  arm_b256_cells.py halves B|C                           the units of one lane's half of the 25 (alternating by position: B the odd positions 1 3 5 ..., C the even ones), space separated
"""
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # the runner runs this under `python3 -I -B`, which puts no directory on the path
import scenario_table as stb  # noqa: E402
import u_cells as uc  # noqa: E402

# THE PINNED UNIT TABLE (generated from fixtures_arm_b256/arm25_metas.json, the meta.json of the 25 run directories as measured on the host on 2026-10-15; a test compares it with that file):
# (unit name, scenario, seed, run directory relative to $HOME, reward mode, the contract hash the meta records or None for "records none", task)
UNIT_TABLE = (
    ("b256_S1_s1", "S1", 1, "v6_pilot_d/il_S1_ppo_s1", "dnorm", "c333949222059afd", "Isaac-Uav-S1-Waypoint-v0"),
    ("b256_S1_s2", "S1", 2, "v6_pilot_d/il_S1_ppo_s2", "dnorm", "c333949222059afd", "Isaac-Uav-S1-Waypoint-v0"),
    ("b256_S1_s3", "S1", 3, "v6_pilot_d/il_S1_ppo_s3", "dnorm", "c333949222059afd", "Isaac-Uav-S1-Waypoint-v0"),
    ("b256_S1_s4", "S1", 4, "v6_stage10/il_S1_ppo_s4", "dnorm", "c333949222059afd", "Isaac-Uav-S1-Waypoint-v0"),
    ("b256_S1_s5", "S1", 5, "v6_stage10/il_S1_ppo_s5", "dnorm", "c333949222059afd", "Isaac-Uav-S1-Waypoint-v0"),
    ("b256_S2_s1", "S2", 1, "v6_pilot_b/il_S2_ppo_s1", "dnorm", None, "Isaac-Uav-S2-RandomWaypoint-v0"),
    ("b256_S2_s2", "S2", 2, "v6_pilot_b/il_S2_ppo_s2", "dnorm", None, "Isaac-Uav-S2-RandomWaypoint-v0"),
    ("b256_S2_s3", "S2", 3, "v6_pilot_b/il_S2_ppo_s3", "dnorm", None, "Isaac-Uav-S2-RandomWaypoint-v0"),
    ("b256_S2_s4", "S2", 4, "v6_stage10/il_S2_ppo_s4", "dnorm", "c674aab2183f16ca", "Isaac-Uav-S2-RandomWaypoint-v0"),
    ("b256_S2_s5", "S2", 5, "v6_stage10/il_S2_ppo_s5", "dnorm", "c674aab2183f16ca", "Isaac-Uav-S2-RandomWaypoint-v0"),
    ("b256_S3_s1", "S3", 1, "v6_pilot_b/il_S3_ppo_s1", "absclip", None, "Isaac-Uav-S3-Figure8-v0"),
    ("b256_S3_s2", "S3", 2, "v6_pilot_b/il_S3_ppo_s2", "absclip", None, "Isaac-Uav-S3-Figure8-v0"),
    ("b256_S3_s3", "S3", 3, "v6_pilot_b/il_S3_ppo_s3", "absclip", None, "Isaac-Uav-S3-Figure8-v0"),
    ("b256_S3_s4", "S3", 4, "v6_stage10/il_S3_ppo_s4", "absclip", "d49ef82cf8762ecf", "Isaac-Uav-S3-Figure8-v0"),
    ("b256_S3_s5", "S3", 5, "v6_stage10/il_S3_ppo_s5", "absclip", "d49ef82cf8762ecf", "Isaac-Uav-S3-Figure8-v0"),
    ("b256_S5_s1", "S5", 1, "v6_stage9/il_S5_ppo_s1", "dnorm", "c3c24df176d7011d", "Isaac-Uav-S5-ObstacleNav-v0"),
    ("b256_S5_s2", "S5", 2, "v6_stage9/il_S5_ppo_s2", "dnorm", "c3c24df176d7011d", "Isaac-Uav-S5-ObstacleNav-v0"),
    ("b256_S5_s3", "S5", 3, "v6_stage9/il_S5_ppo_s3", "dnorm", "c3c24df176d7011d", "Isaac-Uav-S5-ObstacleNav-v0"),
    ("b256_S5_s4", "S5", 4, "v6_stage10/il_S5_ppo_s4", "dnorm", "c3c24df176d7011d", "Isaac-Uav-S5-ObstacleNav-v0"),
    ("b256_S5_s5", "S5", 5, "v6_stage10/il_S5_ppo_s5", "dnorm", "c3c24df176d7011d", "Isaac-Uav-S5-ObstacleNav-v0"),
    ("b256_S8_s1", "S8", 1, "v6_stage9/il_S8_ppo_s1", "absclip", "8d3ee729a7edc893", "Isaac-Uav-S8-DynamicPursuit-v0"),
    ("b256_S8_s2", "S8", 2, "v6_stage9/il_S8_ppo_s2", "absclip", "8d3ee729a7edc893", "Isaac-Uav-S8-DynamicPursuit-v0"),
    ("b256_S8_s3", "S8", 3, "v6_stage9/il_S8_ppo_s3", "absclip", "8d3ee729a7edc893", "Isaac-Uav-S8-DynamicPursuit-v0"),
    ("b256_S8_s4", "S8", 4, "v6_stage10/il_S8_ppo_s4", "absclip", "8d3ee729a7edc893", "Isaac-Uav-S8-DynamicPursuit-v0"),
    ("b256_S8_s5", "S8", 5, "v6_stage10/il_S8_ppo_s5", "absclip", "8d3ee729a7edc893", "Isaac-Uav-S8-DynamicPursuit-v0"),
)
UNITS = tuple(r[0] for r in UNIT_TABLE)
# THE PINNED FINAL MODELS: the sha256 of final_model.zip of each of the 25 runs, from the audited record analysis/inputs/audits/2026-10-08-final-audit/t1_rows.csv (ledger resultsV3/arms/il_ppo_256x16/per_seed.csv, rule final,
# cell il_<S>_ppo, seed k = unit b256_<S>_s<k>; the ckpt path of each row ends in the unit's run directory) and verified against the live files on the host (25 of 25, 2026-10-15). preflight_problems checks every unit
# against it, so the runner's start (also in a dry run), the start of each lane and every `check` (which re-runs the preflight: after the F job and after the B job) refuse a final model whose bytes differ.
# The 20 periodic checkpoints are NOT pinned: they have no audited record (only their names and sizes are checked). ONE literal table, one entry per line (a test compares it with the CSV and rewrites it in a scratch copy).
# NO RUN-TIME OVERRIDE: nothing reads an environment variable, a flag or an argument to change this table. The tests replace it only in their own process (a monkeypatch of this module constant) or in a scratch copy of this file.
FINAL_SHA256 = {
    "b256_S1_s1": "bc954828af9f21b94e95a50e36c330de13d26ef42b60e3de736186c0677528fe",
    "b256_S1_s2": "c2597afa9c5cb05909541b4a23eba485b0ebdace345762924926e90e9304f3c3",
    "b256_S1_s3": "44ced9740305774535b0984380476d76ee2c94f87c0b80ffc826167bfc42442d",
    "b256_S1_s4": "cf0017904d8dfdb54ece1b1ef5ad8b5a5c84a1a00dc1120229a92cc339ca5b41",
    "b256_S1_s5": "d6e08895790b272df2e68774239f87d368b6af0f408e603e7d398b5e0b7f4244",
    "b256_S2_s1": "54aa9d96534e40a8f1a9947507250973f170535c008ee9445ed8c8cf8aca1100",
    "b256_S2_s2": "f9eeb3c281872de54f6446b2341715a2a49f7611db387301d31e3e90cfb233c5",
    "b256_S2_s3": "8c0932af52b300a6854980a47429bc2499c5db1e28182bb226fbdefc630caff2",
    "b256_S2_s4": "3763150341195af4e4b9c2d224feb921c601711c5bac529df712d99eecde2edd",
    "b256_S2_s5": "4052785f9aaea984215e0e0e942aaf9a32751551d7658939a1cedfa86eb35c5f",
    "b256_S3_s1": "81ff7419d3e79f136ec456e70eb770942d30d0311edd1d10b163b71c8a02e8ff",
    "b256_S3_s2": "668cde5d0de34f3d09c4f39eb2eaa3eac84479ca980db68394787133b775e91e",
    "b256_S3_s3": "1e084cd36af87da7dc0acce890517d19ec0f0da148b47e772d6d80214a1cd9fa",
    "b256_S3_s4": "5df4f173fd162f8d13f7957edacf7f3d8c5d43245e2c8984c1bf1f0aa5f2cc92",
    "b256_S3_s5": "0f10ecdaddb4315026ce1e47709b14358a82cdf5da357183469742cafbda322f",
    "b256_S5_s1": "fd31b5dc2c8e3b670dfc36673a55684833d0fa4729d8d70546527e8c5b63d8c0",
    "b256_S5_s2": "932acf96b55301d8e220422e42d87de67c482e0ad468a38f4d8b48f4c97daf9a",
    "b256_S5_s3": "69411b405ff208d8bb2752776a68d52ff8d16c2e55747709d13b2cc3e9c767bc",
    "b256_S5_s4": "f9ed37cd3bc69ba6948bacb0f4c11729388c4f766a752475f78faa34c5f33347",
    "b256_S5_s5": "fcfa4347e2a4b724ad48d399b05e6ec6034d348f7f6f73944dba21ceb6d64332",
    "b256_S8_s1": "b257fb89b960278b022a99493162f5ceccf0ff5ce10e24c77f3159f16f2c2a54",
    "b256_S8_s2": "368ed52a4bee8ebe4a8ae4fd8024a22fd13452d51bfc31645655b13e4ed251ac",
    "b256_S8_s3": "b28ddd62391921b864f95c90eefd67d23ee6803dc12734d61dd4f0aa1b192f2b",
    "b256_S8_s4": "1c1f30a552da1b068d52bcc0f9d133c168fec5e723f8b7fce3e9f04123ddc338",
    "b256_S8_s5": "7f5fc7ee2fd6d4b5285ddf85d4eac600a6003d4204350e368930b55b102425f8",
}
# the ONLY units whose meta.json may lack the contract block (their pinned hash is None); written out once more on purpose, the table above must agree
NO_CONTRACT_BLOCK = ("b256_S2_s1", "b256_S2_s2", "b256_S2_s3", "b256_S3_s1", "b256_S3_s2", "b256_S3_s3")
# the CURRENT contract hash of the plant of each scenario (scenario_table.SCENARIOS[S]["hash"]; what the U-run payloads carry): what every new payload must carry
SCENARIO_HASH = {"S1": "c333949222059afd", "S2": "c674aab2183f16ca", "S3": "d49ef82cf8762ecf", "S5": "c3c24df176d7011d", "S8": "8d3ee729a7edc893"}
# the meta values every one of the 25 carries (measured), beyond the table's task, reward mode and seed
EXPECTED_META = {"algo": "ppo", "framework": "sb3", "num_envs": 256, "n_steps": 16, "batch_size": 4096, "timesteps": 5_000_000, "env_overrides": {}}
ASIDE_PREFIX = "_refused_b256_"                     # the runner's move-aside directories: _refused_b256_<unit>_<F|B>_try1; no other series names anything like it
RULES = ("F", "B")
SCORER_SHA256 = "227c8228057ce581a7777e0290f0b4c4b0fdb2ccb529063a24b48540408e3f4e"      # the latched evaluator (md5 18b0b829...), u_check.SCORER_SHA256
UAV_ROOT = "/<home-A>/uav_v6"                     # u_check.UAV_ROOT
BAND = {"DC": 0.7992, "DD": 0.1004}                 # u_check.BAND
EVAL_EPISODES, EVAL_SEED, JITTER = 100, 900, 0.1    # u_cells
CKPT_NAMES = tuple(uc.ckpt_names({"recipe": "r256", "flags": {}, "budget": 5_000_000}))      # the 20 periodic checkpoints of a 256 x 16 / 5 M run
FINAL = "final_model.zip"
N_CANDIDATES = len(CKPT_NAMES) + 1                  # 21: the screen covers the 20 periodic checkpoints and the final model
MISSING = object()

assert len(UNITS) == 25 and len(set(UNITS)) == 25 and len(CKPT_NAMES) == 20
assert tuple(r[0] for r in UNIT_TABLE if r[5] is None) == NO_CONTRACT_BLOCK
assert tuple(FINAL_SHA256) == UNITS and all(len(s) == 64 and set(s) <= set("0123456789abcdef") for s in FINAL_SHA256.values()) and len(set(FINAL_SHA256.values())) == 25
assert all(r[0] == f"b256_{r[1]}_s{r[2]}" and r[5] in (None, SCENARIO_HASH[r[1]]) for r in UNIT_TABLE)
assert all(SCENARIO_HASH[s] == stb.entry(s)["hash"] for s in SCENARIO_HASH) and all(r[6] == stb.entry(r[1])["task"] and r[4] == stb.entry(r[1])["reward_mode"] for r in UNIT_TABLE)


def row(unit):
    """The table row of a unit name; ValueError for a name that is not one of the 25."""
    for r in UNIT_TABLE:
        if r[0] == unit:
            return r
    raise ValueError(f"{unit!r} is not one of the {len(UNIT_TABLE)} units of the b256 table")


def rundir_rel(unit):
    return row(unit)[3]


def final_model_rel(unit):
    return rundir_rel(unit) + "/" + FINAL


def admit(rel):
    """The allowance for a run directory: its path relative to $HOME, spelled exactly as the table has it, is one of the 25 -> the unit name; anything else is a ValueError."""
    for r in UNIT_TABLE:
        if r[3] == rel:
            return r[0]
    raise ValueError(f"{rel!r} is not one of the {len(UNIT_TABLE)} run directories of the b256 table (the table is the allowance)")


def out_name(unit, rule):
    row(unit)
    _rule(rule)
    return f"{unit}_{rule}"


def _rule(rule):
    if rule not in RULES:
        raise ValueError(f"the rule must be F or B, got {rule!r}")
    return rule


def halves(lane):
    """B gets the odd positions (1, 3, 5, ...) of the list, C the even ones."""
    if lane == "B":
        return UNITS[0::2]
    if lane == "C":
        return UNITS[1::2]
    raise ValueError(f"the lane must be B or C, got {lane!r}")


def eval_args(unit, rule, home):
    """The arguments of the NAME_F / NAME_B job of u_series.sh (u_cells.eval_args) with this unit's final model (F: --ckpt) or checkpoint directory (B: --ckpt_dir, --select_by reward)."""
    r = row(unit)
    run = os.path.join(home, r[3])
    if _rule(rule) == "F":
        return uc.eval_args(r[1]) + ["--ckpt", os.path.join(run, FINAL)]
    return uc.eval_args(r[1]) + ["--ckpt_dir", os.path.join(run, "ckpt"), "--select_by", "reward"]


# ---------------------------------------------------------------- the helpers (u_check.py's, copied)
def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _same(a, b):
    """u_check._same: equal, and the same kind of number or string (a number equals a number, a bool only a bool)."""
    if a is MISSING or b is MISSING:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def _need(d, k, v, what=""):
    got = d.get(k, MISSING)
    if got is MISSING:
        return [f"{what}{k} is missing (needs {v!r})"]
    return [] if _same(got, v) else [f"{what}{k} = {got!r}, needs {v!r}"]


# ---------------------------------------------------------------- the allowance for the meta of a run
def meta_problems(unit, meta):
    """Why this meta.json is not the one the table allows for the unit (empty: it is)."""
    r = row(unit)
    if not isinstance(meta, dict):
        return ["meta.json is not a JSON object"]
    p = []
    want = dict(EXPECTED_META, task=r[6], reward_mode=r[4], seed=r[2])
    for k, v in want.items():
        p += _need(meta, k, v, "meta ")
    con = meta.get("contract", MISSING)
    if r[5] is None:                                  # the six pilot_b units record no contract block; a block they do carry must hold the scenario's hash
        if con is not MISSING:
            if not isinstance(con, dict):
                p.append(f"meta contract = {con!r} is not a block")
            elif con.get("contract_hash") != SCENARIO_HASH[r[1]]:
                p.append(f"meta contract hash {con.get('contract_hash')!r}, needs {SCENARIO_HASH[r[1]]} (the plant of {r[1]}) or no contract block at all")
    elif con is MISSING:
        p.append(f"meta has no contract block (only the six units {', '.join(NO_CONTRACT_BLOCK)} may lack it); the unit needs hash {r[5]}")
    elif not isinstance(con, dict) or con.get("contract_hash") != r[5]:
        p.append(f"meta contract hash {con.get('contract_hash') if isinstance(con, dict) else con!r}, needs {r[5]} (the plant of {r[1]})")
    return p


def _read_json(path):
    try:
        with open(path, "rb") as f:
            return json.loads(f.read().decode("utf-8")), None
    except FileNotFoundError:
        return None, f"{path} is missing"
    except (OSError, UnicodeDecodeError, ValueError) as e:
        return None, f"{path} cannot be read as JSON ({type(e).__name__})"


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def final_model_sha_problems(unit, fm):
    """The final model of the unit against its pinned sha256 (FINAL_SHA256, read at call time): empty if the bytes are the audited ones, else one line naming the unit, the pinned and the found short sha."""
    want = FINAL_SHA256.get(unit)
    if want is None:
        return [f"unit {unit}: final_model.zip has no pinned sha256 (the pin table has no entry for it)"]
    try:
        got = file_sha256(fm)
    except OSError as e:
        return [f"unit {unit}: {fm} cannot be read to check its sha256 ({type(e).__name__})"]
    if got != want:
        return [f"unit {unit}: {fm} has sha256 {got[:12]} (found), not the pinned {want[:12]}: it is not the audited final model"]
    return []


def preflight_problems(unit, home):
    """The run directory of the unit under HOME (read only): it is there, it is not a link, final_model.zip is a non-empty file with the pinned sha256 (FINAL_SHA256), ckpt/ holds EXACTLY the 20 periodic
    checkpoints (non-empty files; they are not pinned) and nothing else, and meta.json is what the allowance says."""
    r = row(unit)
    run = os.path.join(home, r[3])
    if os.path.islink(run) or not os.path.isdir(run):
        return [f"the run directory {run} ({r[3]}) is missing or is a link"]
    p = []
    fm = os.path.join(run, FINAL)
    if not (os.path.isfile(fm) and os.path.getsize(fm) > 0):
        p.append(f"{fm}: final_model.zip is missing or empty")
    else:
        p += final_model_sha_problems(unit, fm)
    ck = os.path.join(run, "ckpt")
    if not os.path.isdir(ck):
        p.append(f"{ck}: ckpt is not a directory")
    else:
        names = sorted(os.listdir(ck))
        if names != sorted(CKPT_NAMES):
            miss = sorted(set(CKPT_NAMES) - set(names))
            extra = sorted(set(names) - set(CKPT_NAMES))
            p.append(f"{ck}: ckpt/ holds {len(names)} files, needs exactly the {len(CKPT_NAMES)} periodic checkpoints (zips); missing: {miss[:4]}; unexpected: {extra[:4]}")
        for n in CKPT_NAMES:
            f = os.path.join(ck, n)
            if n in names and not (os.path.isfile(f) and os.path.getsize(f) > 0):
                p.append(f"{ck}/{n} is empty or is not a file")
    meta, why = _read_json(os.path.join(run, "meta.json"))
    if why:
        p.append(f"meta.json: {why}")
    else:
        p += meta_problems(unit, meta)
    return p


# ---------------------------------------------------------------- the payload check (rescore_s1_cells.py's, u_check.py's C-4 and its screen test)
def payload_path(unit, rule, out_dir):
    return os.path.join(out_dir, out_name(unit, rule) + ".json")


def load_payload(path):
    """-> (payload dict or None, problem or None)."""
    try:
        with open(path, "rb") as f:
            raw = f.read().decode("utf-8")
    except FileNotFoundError:
        return None, f"the payload {path} is missing"
    except (OSError, UnicodeDecodeError) as e:
        return None, f"the payload {path} cannot be read: {type(e).__name__}"
    try:
        d = json.loads(raw)
    except ValueError as e:
        return None, f"the payload {path} is not valid JSON: {e}"
    if not isinstance(d, dict):
        return None, f"the payload {path} is not a JSON object"
    return d, None


def payload_problems(pl, unit, rule, home):
    r = row(unit)
    _rule(rule)
    scen, seed = r[1], r[2]
    ent = stb.entry(scen)
    run = os.path.join(home, r[3])
    p = []
    if "error" in pl:
        p.append(f"the evaluator payload has an error: {pl['error']}")                  # a hollow eval
    for k, v in (("n", EVAL_EPISODES), ("episodes", EVAL_EPISODES), ("eval_seed", EVAL_SEED), ("algo", "ppo"), ("framework", "sb3"), ("spawn_jitter", JITTER), ("task", ent["task"]),
                 ("scenario", scen), ("sim", "il"), ("baseline", "none"), ("uav_root", UAV_ROOT)):
        p += _need(pl, k, v)
    if "policy_mode" in pl:
        p.append(f"the payload is a policy_mode {pl['policy_mode']!r} diagnostic, not a mean-action score")
    scorer = pl.get("scorer")
    sha = scorer.get("sha256") if isinstance(scorer, dict) else None
    if sha != SCORER_SHA256:
        p.append(f"scorer.sha256 {sha!r} is not the latched evaluator's {SCORER_SHA256}")
    con = pl.get("contract") if isinstance(pl.get("contract"), dict) else {}                # the payload's OWN stamp of the plant the evaluator imported, never the meta's
    if con.get("contract_hash") != SCENARIO_HASH[scen]:
        p.append(f"contract hash {con.get('contract_hash')!r}, needs {SCENARIO_HASH[scen]} (the current plant of {scen})")
    if con.get("band") != BAND:
        p.append(f"contract band {con.get('band')!r}, needs {BAND!r}")
    p += _need(pl, "env_overrides", {})
    p += _need(pl, "env_overrides_source", "none")
    for k in ("reward_mode", "course_params", "course_k_mismatch"):                      # none of these scenarios uses the course reward
        if k in pl:
            p.append(f"{k} = {pl[k]!r} on a scenario that does not use the course reward")
    for k, v in (("train_algo", "ppo"), ("train_seed", seed), ("train_num_envs", EXPECTED_META["num_envs"]), ("train_n_steps", EXPECTED_META["n_steps"]), ("train_batch_size", EXPECTED_META["batch_size"]),
                 ("train_timesteps", EXPECTED_META["timesteps"]), ("train_reward_mode", r[4])):
        p += _need(pl, k, v)
    for k in uc.required_keys(scen):
        if not _finite(pl.get(k)):
            p.append(f"{k} = {pl.get(k)!r} is not a finite number")
    hl = uc.headline(scen)
    if _finite(pl.get(hl)) and not 0.0 <= pl[hl] <= 100.0:
        p.append(f"headline {hl} = {pl[hl]!r} is not a percentage")
    ml = pl.get("mean_ep_steps")
    if _finite(ml) and not ml > 0:
        p.append(f"mean_ep_steps = {ml!r} is not positive")
    if rule == "F":
        want = os.path.join(run, FINAL)
        if pl.get("ckpt") != want:                                                                           # the payload names its own checkpoint (the evaluator, md5 18b0b829, writes the PATH only, no hash of it):
            p.append(f"ckpt {pl.get('ckpt')!r} is not the checkpoint asked for, {want!r}")                 # path equality with the pinned unit's final model; the BYTES are the pin of preflight_problems, re-run by check_record
        for k in ("select_by", "screen_n_candidates", "screened"):
            if k in pl:
                p.append(f"{k} is in a payload of a single checkpoint (it was not a screen)")
    else:
        p += _screen_problems(pl, run)
    return list(dict.fromkeys(p))


def _screen_problems(pl, run):
    """u_check._best_problems with the b256 numbers (exactly 21 candidates), and the chosen checkpoint: the final model or one of the 20 directly below ckpt/, on disk, and the best of the screen by reward."""
    p = []
    if pl.get("select_by") != "reward":
        p.append(f"select_by {pl.get('select_by')!r}, needs 'reward'")
    n = pl.get("screen_n_candidates")
    if not (isinstance(n, int) and not isinstance(n, bool) and n == N_CANDIDATES):
        p.append(f"screen_n_candidates = {n!r}, needs exactly {N_CANDIDATES} (the {len(CKPT_NAMES)} periodic checkpoints and the final model)")
    scr = pl.get("screened")
    entries_ok = isinstance(scr, list) and all(isinstance(x, dict) for x in scr)
    if not entries_ok:
        p.append("screened is missing or is not a list of candidates")
    else:
        got = sorted(str(x.get("ckpt")) for x in scr)
        if got != sorted(CKPT_NAMES + (FINAL,)):
            p.append(f"the screen covered {len(got)} candidates {got[:2]}..{got[-2:]}, needs each of the {len(CKPT_NAMES)} periodic checkpoints and the final model once")
        if isinstance(n, int) and not isinstance(n, bool) and n != len(scr):
            p.append(f"screen_n_candidates {n} is not the length of the screened list ({len(scr)})")
        for i, x in enumerate(scr):
            if not _finite(x.get("mean_reward_full")):
                p.append(f"screened[{i}] ({x.get('ckpt')!r}): mean_reward_full = {x.get('mean_reward_full')!r} is not a finite number")
    b = pl.get("ckpt")
    pre = os.path.join(run, "ckpt") + "/"
    final = os.path.join(run, FINAL)
    if b == final:
        name = FINAL
    elif isinstance(b, str) and b.startswith(pre) and b[len(pre):] in CKPT_NAMES:                  # the names have no slash, so the file is directly below ckpt/
        name = b[len(pre):]
    else:
        name = None
        p.append(f"ckpt {b!r} is neither {final} nor one of the unit's {len(CKPT_NAMES)} periodic checkpoints directly below {pre}")
    if name is not None and not os.path.isfile(b):
        p.append(f"ckpt {b!r} does not exist")
    vals = [x.get("mean_reward_full") for x in scr] if entries_ok else []
    if entries_ok and vals and all(_finite(v) for v in vals):
        top = max(vals)
        sb = pl.get("screen_best_mean_reward_full")
        if not (_finite(sb) and sb == top):
            p.append(f"screen_best_mean_reward_full = {sb!r} is not the highest mean_reward_full of the screen, {top!r}")
        if name is not None:
            mine = [x.get("mean_reward_full") for x in scr if x.get("ckpt") == name]
            if len(mine) != 1:
                p.append(f"the chosen checkpoint {name} is not in the screened list exactly once")
            elif mine[0] != top:
                p.append(f"the chosen checkpoint {name} (mean_reward_full {mine[0]!r}) is not the best by reward ({top!r})")
    return p


def check_record(unit, rule, home, out_dir):
    """-> (problems, payload or None): the payload OUT/<unit>_<rule>.json and the run directory it scored."""
    row(unit)
    _rule(rule)
    pl, why = load_payload(payload_path(unit, rule, out_dir))
    run = [f"run directory: {x}" for x in preflight_problems(unit, home)]
    if why:
        return [why] + run, None
    return payload_problems(pl, unit, rule, home) + run, pl


def check_unit(unit, rule, home, out_dir):
    return check_record(unit, rule, home, out_dir)[0]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    def opt(name, required):
        if name in argv:
            i = argv.index(name)
            if i + 1 >= len(argv):
                raise ValueError(f"{name} needs a value")
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        if required:
            raise ValueError(f"{name} is required")
        return None
    try:
        if not argv:
            print(__doc__)
            return 2
        cmd = argv.pop(0)
        if cmd == "list":
            home = opt("--home", True)
            if argv:
                raise ValueError(f"unexpected arguments {argv}")
            for r in UNIT_TABLE:
                print(f"{r[0]}\t{os.path.join(home, r[3])}\t{r[0]}_F\t{r[0]}_B")
        elif cmd == "args":
            home = opt("--home", True)
            if len(argv) != 2:
                raise ValueError("args takes UNIT and F|B")
            print(" ".join(eval_args(argv[0], argv[1], home)))
        elif cmd == "admit":
            if len(argv) != 1:
                raise ValueError("admit takes one RELDIR")
            print(admit(argv[0]))
        elif cmd == "preflight":
            home = opt("--home", True)
            if not argv:
                raise ValueError("preflight takes at least one UNIT")
            for u in argv:
                row(u)
            bad = 0
            for u in argv:
                ps = preflight_problems(u, home)
                if ps:
                    bad = 1
                    for x in ps:
                        print(f"REFUSE: {u}: {x}")
                else:
                    print(f"{u}: OK")
            return bad
        elif cmd == "check":
            home, out_dir = opt("--home", True), opt("--out-dir", True)
            if len(argv) != 2:
                raise ValueError("check takes UNIT and F|B")
            unit, rule = argv
            ps, pl = check_record(unit, rule, home, out_dir)
            pl = pl or {}
            rec = {"ok": not ps, "problems": ps, "unit": unit, "rule": rule, "payload": out_name(unit, rule) + ".json"}
            hl = uc.headline(row(unit)[1])
            for k in (hl, "mean_reward", "mean_ep_steps"):
                rec[k] = pl.get(k) if _finite(pl.get(k)) else None
            rec["ckpt"] = pl.get("ckpt") if isinstance(pl.get("ckpt"), str) else None
            print(json.dumps(rec, indent=1))
            return 0 if not ps else 1
        elif cmd == "halves":
            if len(argv) != 1:
                raise ValueError("halves takes B or C")
            print(" ".join(halves(argv[0])))
        else:
            print(__doc__)
            return 2
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
