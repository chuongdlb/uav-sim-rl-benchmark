#!/usr/bin/env python3
"""The cells of the U run (IL_S6_DEPTH_PLAN.md section 33): ONE chosen recipe on all eight scenarios x five seeds, the ONE table the launcher (u_series.sh), the checker (u_check.py) and the
tests read. Standard library only (grid_recipe.py, grid_cells.py and scenario_table.py beside it).

The recipe is not in this file: it is read from a SPEC, a JSON file written later by another tool (rule33.py), and that file's sha256 is pinned by the launcher.

  {"rule": "33", "candidate": "V3", "recipe": "r256", "flags": {"activation": "elu", "ortho": "on"}, "budget": 5000000, ...}

  rule     must be the string "33"; candidate must be one of CANDIDATES (V1 V3 V4 V5 V6 VAB VN V20), and the spec's recipe, flags and budget must EQUAL that candidate's own (the grid's cell row
           of grid_cells.CELLS: the S1 cell, for V20 the S4 cell RB2); a spec that names a candidate but carries another recipe, other flags or another budget is refused
  recipe   must be "r256" (the U run starts from the end of the grid whose rollout is 256 environments x 16 steps)
  flags    only keys of grid_recipe.FLAGS, and only values grid_recipe.resolve accepts (a flag passed with the recipe's own value is allowed: the trainer records it in `overrides`)
  budget   a positive integer, 5000000 or 20000000 (transitions per unit)
  any other key (notes, the selection's own record) is allowed and ignored; a duplicate key, a missing key, a wrong type or a value outside the vocabulary is a ValueError (the CLI prints REFUSE: ..., exit 2).

  u_cells.py --spec FILE (or env U_SPEC; no default) COMMAND ...
    validate                      prints OK and the resolved recipe's one-line summary
    order                         the 40 unit names, seed by seed (1..5), S1..S8 within a seed
    unit SCEN SEED                u_<SCEN>_s<SEED>
    args SCEN SEED                the trainer's arguments for run_job.sh grid_train, one line: --task --algo ppo --seed --recipe r256 <flags in grid_recipe.FLAGS order> --timesteps B
                                  --reward_mode M [--course_K_P 80 --course_F 800] --spawn_jitter 0.1
    task SCEN                     the gym id
    evalargs SCEN                 the arguments of the eval_nc jobs: --task T --algo ppo --episodes 100 --seed 900 --spawn_jitter 0.1
    headline SCEN                 the key of the payload the scenario is reported on (S7: completion_rate_nocontact, plan 29.7 / 30.6)
    resolved                      the resolved recipe as JSON
    expected_meta SCEN SEED       the meta.json fields a finished unit must carry, as JSON
    wall                          the training wall in seconds: 3600 for a 5 M budget, 10800 for 20 M
    final_transitions             where the training log must end: whole rollouts, rounded up from the budget
    ckpt_names                    the periodic checkpoint files the parent trainer writes, space separated
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # the series runs this under `python3 -I -B`, which puts no directory on the path
import grid_cells as gc  # noqa: E402
import grid_recipe as gr  # noqa: E402
import scenario_table as stb  # noqa: E402

RECIPE = "r256"
BUDGETS = (5_000_000, 20_000_000)
WALL_TRAIN = {5_000_000: 3600, 20_000_000: 10800}
SCENARIOS = tuple(stb.SCENARIOS)                      # S1 .. S8, in this order
assert SCENARIOS == ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
SEEDS = (1, 2, 3, 4, 5)
EVAL_EPISODES, EVAL_SEED, JITTER = 100, 900, 0.1
CKPTS_PER_RUN = 20                                    # the parent trainer's PPO cadence: _ckpts = 20
COURSE_SHA256 = "9aa4d318ebd80e0bf4379a9353930b987968411d5367f9dad072d670d54698d1"        # il_course_arm.py beside the trainer
REQUIRED = ("recipe", "flags", "budget")
RULE = "33"
# The candidates of rule33.CANDIDATES (V1 V3 V4 V5 V6 VAB VN V20) with the recipe, flags and budget of their grid_cells.CELLS row: the S1 cell of RA1 RA3 RA4 RA5 RA6 RAB R2 (the S4 cell of the same
# candidate is identical in recipe and flags) and, for V20, the S4 cell RB2 (20 M). rule33.py is not shipped in stage_u, so the table is restated here; test_u_cells.py compares it with rule33.CANDIDATES
# and with grid_cells.CELLS.
CANDIDATES = {
    "V1": ("r256", {"ent_coef": 0.0}, 5_000_000),
    "V3": ("r256", {"activation": "elu", "ortho": "on"}, 5_000_000),
    "V4": ("r256", {"n_steps": 24}, 5_000_000),
    "V5": ("r256", {"num_envs": 2048}, 5_000_000),
    "V6": ("r256", {"n_epochs": 5, "minibatches": 4}, 5_000_000),
    "VAB": ("r256", {"num_envs": 2048, "reward_norm": "on"}, 5_000_000),
    "VN": ("r256", {"reward_norm": "on"}, 5_000_000),
    "V20": ("r256", {}, 20_000_000),
}


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _no_duplicates(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"the spec has the key {k!r} twice")
        d[k] = v
    return d


def validate_fields(d):
    """The spec's three fields (recipe, flags, budget), checked against the vocabulary only; returns {"recipe", "flags", "budget"} (a copy). Raises ValueError for anything outside the vocabulary."""
    if not isinstance(d, dict):
        raise ValueError("the spec must be a JSON object")
    for k in REQUIRED:
        if k not in d:
            raise ValueError(f"the spec has no {k!r}")
    if d["recipe"] != RECIPE or not isinstance(d["recipe"], str):
        raise ValueError(f"recipe must be {RECIPE!r}, got {d['recipe']!r}")
    flags = d["flags"]
    if not isinstance(flags, dict):
        raise ValueError(f"flags must be a JSON object, got {flags!r}")
    for k in flags:
        if k not in gr.FLAGS:
            raise ValueError(f"flag {k!r} is not one of {gr.FLAGS}")
        if flags[k] is None:                           # resolve() reads None as "not passed", and the command line would carry the text "None"
            raise ValueError(f"flag {k!r} is null: leave it out to keep the recipe's value")
    gr.resolve(RECIPE, **flags)                        # ValueError for a value the grid's vocabulary does not accept
    b = d["budget"]
    if not _is_int(b) or b <= 0:
        raise ValueError(f"budget must be a positive integer, got {b!r}")
    if b not in BUDGETS:
        raise ValueError(f"budget must be one of {BUDGETS}, got {b!r}")
    return {"recipe": d["recipe"], "flags": dict(flags), "budget": b}


def _same(a, b):
    """Equality that is exact: the same JSON text (0 is not 0.0, 1 is not True), keys in any order."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def validate_spec(d):
    """The whole spec: its three fields (validate_fields), its rule label ("33"), its candidate (one of CANDIDATES) and the candidate's own recipe, flags and budget, exactly.
    Returns {"recipe", "flags", "budget"} (a copy). Raises ValueError."""
    out = validate_fields(d)                                       # also raises for a non-object and for a missing recipe, flags or budget
    for k in ("rule", "candidate"):
        if k not in d:
            raise ValueError(f"the spec has no {k!r}")
    if not isinstance(d["rule"], str) or d["rule"] != RULE:
        raise ValueError(f"rule must be {RULE!r}, got {d['rule']!r}")
    c = d["candidate"]
    if not isinstance(c, str) or c not in CANDIDATES:
        raise ValueError(f"candidate must be one of {tuple(CANDIDATES)}, got {c!r}")
    recipe, flags, budget = CANDIDATES[c]
    for k, got, want in (("recipe", out["recipe"], recipe), ("flags", out["flags"], flags), ("budget", out["budget"], budget)):
        if not _same(got, want):
            raise ValueError(f"the spec's {k} {got!r} does not equal candidate {c}'s {want!r}")
    return out


def load_spec(path):
    """Reads and validates the spec file. Raises ValueError (also for a file that cannot be read or is not JSON)."""
    if not path:
        raise ValueError("no spec: pass --spec FILE or set U_SPEC")
    try:
        with open(path, "rb") as f:
            raw = f.read().decode("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"the spec {path!r} cannot be read: {type(e).__name__}") from None
    try:
        d = json.loads(raw, object_pairs_hook=_no_duplicates, parse_constant=_refuse_constant)
    except ValueError as e:
        raise ValueError(f"the spec {path!r} is not valid JSON: {e}") from None
    return validate_spec(d)


def _refuse_constant(name):
    raise ValueError(f"the constant {name} is not allowed in the spec")


def _check_scen(scen):
    if scen not in stb.SCENARIOS:
        raise ValueError(f"unknown scenario {scen!r}; scenarios: {', '.join(SCENARIOS)}")
    return scen


def _check_seed(seed):
    if not _is_int(seed) or seed < 1:
        raise ValueError(f"seed must be a positive integer, got {seed!r}")
    return seed


def unit_name(scen, seed):
    return f"u_{_check_scen(scen)}_s{_check_seed(seed)}"


def units(seeds=SEEDS, scenarios=SCENARIOS):
    """The ordered unit list: seed by seed, the scenarios in the given order within a seed."""
    return [unit_name(s, k) for k in seeds for s in scenarios]


def task(scen):
    return stb.entry(_check_scen(scen))["task"]


def reward_mode(scen):
    return stb.entry(_check_scen(scen))["reward_mode"]


def headline(scen):
    """The payload key a scenario is reported on, for the final-model rule and for the best rule alike: scenario_table's headline, and for S7 the contact-free completion."""
    _check_scen(scen)
    return stb.NC_HEADLINES.get(scen, stb.entry(scen)["headline"])


def required_keys(scen):
    """The payload keys that must be finite numbers for the scenario (fail closed: a missing key is a problem)."""
    ent = stb.entry(_check_scen(scen))
    keys = ["reach_success_rate", "mean_reward", "mean_ep_steps", ent["headline"], headline(scen)]
    if ent["reward_mode"] == "course":
        keys += ["course_completion_rate", "completion_rate", "mean_goals_reached"]
    return list(dict.fromkeys(keys))


def resolved(spec):
    return gr.resolve(RECIPE, **spec["flags"])


def train_args(spec, scen, seed):
    """The trainer's arguments for run_job.sh grid_train."""
    _check_seed(seed)
    args = ["--task", task(scen), "--algo", "ppo", "--seed", str(seed), "--recipe", RECIPE] + gc.flag_args(spec["flags"]) + ["--timesteps", str(spec["budget"])]
    return args + stb.reward_flags(scen) + ["--spawn_jitter", "0.1"]


def eval_args(scen):
    return ["--task", task(scen), "--algo", "ppo", "--episodes", str(EVAL_EPISODES), "--seed", str(EVAL_SEED), "--spawn_jitter", "0.1"]


def wall_train(spec):
    return WALL_TRAIN[spec["budget"]]


def final_transitions(spec):
    """Where the training log must end: whole rollouts, rounded up from the budget."""
    r = resolved(spec)
    return math.ceil(spec["budget"] / r["rollout"]) * r["rollout"]


def ckpt_every(spec):
    """Transitions between two periodic checkpoints: the parent trainer's save_freq = max(timesteps // (num_envs * 20), 1) steps PER ENV, times num_envs
    (probes/course_arm/train_v6_isaac_sb3.py: `save_freq = max(args.timesteps // (args.num_envs * _ckpts), 1)`, _ckpts = 20 for PPO; SB3's CheckpointCallback fires when its call
    counter, one per env step, is a multiple of save_freq and names the file by model.num_timesteps = calls * num_envs)."""
    r = resolved(spec)
    return max(spec["budget"] // (r["num_envs"] * CKPTS_PER_RUN), 1) * r["num_envs"]


def ckpt_names(spec):
    """The periodic checkpoint files a finished unit holds: one at every multiple of save_freq calls up to the last call of the last rollout (iterations x n_steps calls)."""
    r = resolved(spec)
    save_freq = max(spec["budget"] // (r["num_envs"] * CKPTS_PER_RUN), 1)
    iterations = math.ceil(spec["budget"] / r["rollout"])
    n = (iterations * r["n_steps"]) // save_freq
    return [f"ppo_{save_freq * r['num_envs'] * k}_steps.zip" for k in range(1, n + 1)]


def expected_meta(spec, scen, seed):
    """The meta.json fields a finished unit must carry (the checker compares exactly these; the contract block, the card and the lane are the checker's)."""
    r = resolved(spec)
    ent = stb.entry(_check_scen(scen))
    m = {"task": ent["task"], "algo": "ppo", "framework": "sb3", "seed": _check_seed(seed), "num_envs": r["num_envs"], "reward_mode": ent["reward_mode"], "timesteps": spec["budget"],
         "recipe": RECIPE, "overrides": r["overrides"], "n_steps": r["n_steps"], "batch_size": r["batch_size"], "minibatches": r["minibatches"], "n_epochs": r["n_epochs"],
         "grad_steps_per_iteration": r["grad_steps_per_iteration"], "net_arch": r["net_arch"], "activation": {"tanh": "Tanh", "elu": "ELU"}[r["activation"]],
         "ortho_init": r["ortho_init"], "log_std_init": r["log_std_init"], "learning_rate": r["learning_rate"], "gamma": r["gamma"], "gae_lambda": r["gae_lambda"],
         "clip_range": r["clip_range"], "ent_coef": r["ent_coef"], "vf_coef": r["vf_coef"], "max_grad_norm": r["max_grad_norm"], "target_kl": r["target_kl"],
         "reward_norm": r["reward_norm"], "env_overrides": dict(ent["env_overrides"])}
    if ent["reward_mode"] == "course":
        m.update(course_params=dict(stb.COURSE_PARAMS), il_course_arm_sha256=COURSE_SHA256, course_k_mismatch=0)
    return m


def summary(spec):
    r = resolved(spec)
    return (f"{RECIPE} {json.dumps(spec['flags'], sort_keys=True)} budget {spec['budget']}: N {r['num_envs']} x {r['n_steps']} steps, rollout {r['rollout']}, batch {r['batch_size']}, "
            f"epochs {r['n_epochs']}, {r['activation']}, reward_norm {'on' if r['reward_norm'] else 'off'}, final {final_transitions(spec)}, {len(ckpt_names(spec))} checkpoints of {ckpt_every(spec)}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    path = os.environ.get("U_SPEC") or None
    if len(argv) >= 2 and argv[0] == "--spec":
        path, argv = argv[1], argv[2:]
    try:
        if not argv:
            print(__doc__)
            return 2
        cmd, rest = argv[0], argv[1:]
        spec = load_spec(path)
        if cmd == "validate" and not rest:
            print("OK " + summary(spec))
        elif cmd == "order" and not rest:
            print(" ".join(units()))
        elif cmd == "unit" and len(rest) == 2:
            print(unit_name(rest[0], int(rest[1])))
        elif cmd == "args" and len(rest) == 2:
            print(" ".join(train_args(spec, rest[0], int(rest[1]))))
        elif cmd == "task" and len(rest) == 1:
            print(task(rest[0]))
        elif cmd == "evalargs" and len(rest) == 1:
            print(" ".join(eval_args(rest[0])))
        elif cmd == "headline" and len(rest) == 1:
            print(headline(rest[0]))
        elif cmd == "resolved" and not rest:
            print(json.dumps(resolved(spec), sort_keys=True))
        elif cmd == "expected_meta" and len(rest) == 2:
            print(json.dumps(expected_meta(spec, rest[0], int(rest[1])), sort_keys=True))
        elif cmd == "wall" and not rest:
            print(wall_train(spec))
        elif cmd == "final_transitions" and not rest:
            print(final_transitions(spec))
        elif cmd == "ckpt_names" and not rest:
            print(" ".join(ckpt_names(spec)))
        else:
            print(__doc__)
            return 2
    except (ValueError, IndexError) as e:
        print(f"REFUSE: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
