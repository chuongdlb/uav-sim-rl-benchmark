#!/usr/bin/env python3
"""Build the tracked CSV inputs of the v6 data figures. The ONLY reader of payloads and ledgers for figures.

    .venv/bin/python analysis/build_figure_inputs.py            # write analysis/inputs/tables/figure_inputs/
    .venv/bin/python analysis/build_figure_inputs.py --check    # rebuild in memory, diff against the files, exit 1 on drift

Outputs (analysis/inputs/tables/figure_inputs/):
  cells_per_seed.csv   one row per (kind, rule, sim, scenario, algo, seed): head, compl, prog, ge1, contact, hash.
                       kind = harm | course; read through emit_v6_tables.load (every refusal check of the table emitter).
                       Every cell has seeds 1-5 (pas TD3 harm S4/S6/S7 too since the 2026-10-30 fold; seed 1 only before it).
  floor.csv            trivial-policy headline per (sim, scenario, policy) from the verified null payloads; ProjectAirSim's
                       rows (since 2026-10-22) from emit_v6_tables.pas_nulls, after the row block of the four stacks.
  library_per_seed.csv IsaacLab learning-library study: one row per (library, scenario, rule, seed): value, metric.
                       S1-S4/S6: SB3 rows are the PPO IsaacLab rows of resultsV3 (same seeds, same protocol shape); the other
                       libraries are read from analysis/inputs/campaign/il_library_arm (gitignored) and sha256-stamped.
                       S5/S7/S8 (r73g, task reward): SB3 rows are the matrix's kind-task IsaacLab PPO rows (resultsV4/per_seed.csv,
                       through emit_v6_tables.load); the other libraries are resultsV4/arms/task_il_{rslrl,skrl,rlg}_ppo_128x64
                       (final and v5rule per_seed.csv, metric task_completion_rate), sha256-stamped from their staged payloads.
  library_basin.csv    crash-early-basin outcome of every library run, from each run's train_trace.json (the rule of
                       probes/il_library_arm/wave5_basin/basin_summary.py): the 120 default-settings runs (arm
                       "defaults": S1-S4/S6 from il_library_arm, S5/S7/S8 from the task-arm stage traces), the 15 identical-network S1 runs (arms RS256, SK256S, RG256S) and the 5 SB3 retrainings
                       of the reported IsaacLab S1 PPO seeds (arm SB256).
Refuses (exit 1) on a missing seed, a payload that is not the expected framework/scenario/seed, or a metric absent.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys


def repo_root():
    d = os.environ.get("UAV_REPO") or os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import emit_v6_tables as E  # noqa: E402

OUT = os.path.join(ROOT, "analysis", "inputs", "tables", "figure_inputs")
LIB_ROOT = os.path.join(ROOT, "results", "campaign", "il_library_arm", "host_A")
LIB_METRIC = {"S1": "reach_success_rate", "S2": "reach_success_rate", "S3": "track_success_rate_gated",
              "S4": "completion_rate", "S5": "reach_success_rate", "S6": "completion_rate",
              "S7": "completion_rate_nocontact", "S8": "catch_success_rate"}
# library -> (payload tag, framework string in the payload, wave dirs)
LIBS = {"rsl_rl": ("rslrl", "rsl_rl", ["wave1_r2", "wave4_rslrl_gpu0", "wave4_rslrl_gpu1"]),
        "skrl": ("skrl", "skrl", ["wave2_gpu0", "wave2_gpu1", "wave4_skrl_gpu0", "wave4_skrl_gpu1"]),
        "rl_games": ("rlg", "rl_games", ["wave3_rlg_gpu0", "wave3_rlg_gpu1", "wave4_rlg_gpu0", "wave4_rlg_gpu1"])}
RULE_DIR = {"final": "final", "best": "best"}
TASK_SC = E.TASK_SC                                  # S5 S7 S8: the library arm is read from the task-reward retrain
OLD_SC = [sc for sc in E.SCEN if sc not in TASK_SC]  # S1 S2 S3 S4 S6: il_library_arm, as before
TASK_METRIC = E.TASK_METRIC
# library -> (task arm directory under resultsV4/arms, run-name tag of the stage directory)
TASK_LIB_ARMS = {"rsl_rl": ("task_il_rslrl_ppo_128x64", "rslrl"), "skrl": ("task_il_skrl_ppo_128x64", "skrl"),
                 "rl_games": ("task_il_rlg_ppo_128x64", "rlg")}
V4_ARMS = os.path.join(ROOT, "resultsV4", "arms")


class Refuse(Exception):
    pass


def _csv(rows, cols):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: ("" if r.get(c) is None else r[c]) for c in cols})
    return buf.getvalue()


def cells_csv():
    D = E.load()
    rows = []
    for (kind, rule, sim, sc, al), seeds in sorted(D.items()):
        for s in E.SEEDS:
            if s not in seeds:
                continue        # a cell of E.PAS_TD3_HARM_ONE_SEED: seed 1 only (none since the 2026-10-30 fold; load() refuses any other gap)
            r = seeds[s]
            rows.append(dict(kind=kind, rule=rule, sim=sim, scenario=sc, algo=al, seed=s, head=r.get("head"),
                             compl=r.get("compl"), prog=r.get("prog"), ge1=r.get("ge1"), contact=r.get("contact"),
                             hash=r.get("hash")))
    return _csv(rows, ["kind", "rule", "sim", "scenario", "algo", "seed", "head", "compl", "prog", "ge1",
                       "contact", "hash"])


def floor_csv():
    d = E.default_sources()["nulls"]
    sys.path.insert(0, os.path.join(ROOT, "analysis", "inputs", "probes", "nulls_v6"))
    import verify_nulls as VN
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        ok = VN.main([d]) == 0
    if not ok:
        raise Refuse(f"verify_nulls.py refuses {d}")
    # r76: in task mode S5, S7 and S8 are the task-reward floors of the evaluation-only bundle (emit_v6_tables.h3_floor, the NULLS
    # block's source), metric "task_completion", on the five stacks
    C = E.cells(E.load())
    task = E._task_mode(C)
    H = json.load(open(E.H3_FLOORS, encoding="utf-8")) if task else None
    # ROTOR (E4): the rotor rows' own floors (emit_v6_tables.rotor_nulls, the NULLS block's); a floor that does not exist is left out
    rn = E.rotor_nulls() if ("rotor" in E.default_sources() or any(c.get("rotor_pending") for c in C.values())) else {}   # on whenever the rotor arms are (2026-11-29)
    rows = []
    for sim in E.SIMS:
        for sc in E.SCEN:
            for pol in ("zero", "random"):
                if (sim, sc, pol) in rn:
                    if rn[(sim, sc, pol)] is not None:
                        m = ("task_completion" if (H is not None and sc in E.TASK_SC) else VN.headline("main", sim, sc))
                        rows.append(dict(sim=sim, scenario=sc, policy=pol, metric=m, value=rn[(sim, sc, pol)]))
                    continue
                if H is not None and sc in E.TASK_SC:
                    rows.append(dict(sim=sim, scenario=sc, policy=pol, metric="task_completion", value=E.h3_floor(H, sim, sc, pol)))
                    continue
                r = json.load(open(VN.path(d, "main", sim, sc, pol)))
                m = VN.headline("main", sim, sc)
                rows.append(dict(sim=sim, scenario=sc, policy=pol, metric=m, value=float(r[m])))
    P = E._e1_pas()
    pas = E.pas_nulls()                    # ProjectAirSim's floors (the PI 2026-10-22), after the same checks as its NULLS column
    for sc in E.SCEN:
        for pol in ("zero", "random"):
            if H is not None and sc in E.TASK_SC:
                rows.append(dict(sim=E.PAS, scenario=sc, policy=pol, metric="task_completion", value=E.h3_floor(H, E.PAS, sc, pol)))
                continue
            rows.append(dict(sim=E.PAS, scenario=sc, policy=pol, metric=P.HEAD[sc], value=pas[(sc, pol)]))
    return _csv(rows, ["sim", "scenario", "policy", "metric", "value"])


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def library_csv():
    rows = []
    allrows = list(csv.DictReader(io.StringIO(cells_csv())))
    # M1: the SB3 library rows are the script-default recipe the library arm was run at; with the shared-recipe control in the matrix
    # those rows load as kind "script_<kind>", so read them under the matrix kind name here
    if any(r["kind"].startswith("script_") for r in allrows):
        allrows = [dict(r, kind=r["kind"][len("script_"):]) if r["kind"].startswith("script_") else
                   dict(r, kind="shared_" + r["kind"]) if (r["sim"], r["algo"]) == ("il", "ppo") and
                   any(q["kind"] == "script_" + r["kind"] and q["scenario"] == r["scenario"] for q in allrows) else r
                   for r in allrows]
    for r in allrows:
        if r["sim"] == "il" and r["algo"] == "ppo" and r["kind"] == "harm":
            # SB3 at the protocol shape: the harmonized-reward rows for S1/S2/S3 only. r73g: S5/S8 (and S7) of kind harm are the
            # old reward and are never read; S4/S6/S7 harmonized rows are not comparable to the library arm either
            if r["scenario"] not in ("S1", "S2", "S3"):
                continue
            rows.append(dict(library="sb3", scenario=r["scenario"], rule=r["rule"], seed=r["seed"],
                             metric=LIB_METRIC[r["scenario"]], value=r["head"], source="resultsV3", sha256=""))
        if r["sim"] == "il" and r["algo"] == "ppo" and r["kind"] == "course" and r["scenario"] in OLD_SC:
            rows.append(dict(library="sb3", scenario=r["scenario"], rule=r["rule"], seed=r["seed"],
                             metric=LIB_METRIC[r["scenario"]], value=r["head"], source="resultsV3/arms/course_f800_ppo",
                             sha256=""))
        if r["sim"] == "il" and r["algo"] == "ppo" and r["kind"] == "task":
            rows.append(dict(library="sb3", scenario=r["scenario"], rule=r["rule"], seed=r["seed"],
                             metric=TASK_METRIC, value=r["head"], source="resultsV4/per_seed.csv (task)", sha256=""))
    for lib, (tag, fw, waves) in LIBS.items():
        for sc in OLD_SC:
            for rule in E.RULES:
                for seed in E.SEEDS:
                    name = f"il_{sc}_ppo_{tag}_s{seed}.json"
                    hits = [os.path.join(LIB_ROOT, w, "eval", RULE_DIR[rule], name) for w in waves]
                    hits = [h for h in hits if os.path.exists(h)]
                    if len(hits) != 1:
                        raise Refuse(f"{lib} {sc} {rule} s{seed}: {len(hits)} payloads named {name}, want 1")
                    d = json.load(open(hits[0]))
                    if d.get("framework") != fw or d.get("scenario") != sc or d.get("train_seed") != int(seed):
                        raise Refuse(f"{hits[0]}: identity {d.get('framework')}/{d.get('scenario')}/{d.get('train_seed')}")
                    m = LIB_METRIC[sc]
                    if d.get(m) is None:
                        raise Refuse(f"{hits[0]}: no {m}")
                    rows.append(dict(library=lib, scenario=sc, rule=rule, seed=seed, metric=m, value=float(d[m]),
                                     source=os.path.relpath(hits[0], ROOT), sha256=_sha(hits[0])))
    rows += task_library_rows()
    rows.sort(key=lambda r: (r["library"], r["scenario"], r["rule"], r["seed"]))
    return _csv(rows, ["library", "scenario", "rule", "seed", "metric", "value", "source", "sha256"])


def task_library_rows(arms_dir=None):
    """S5/S7/S8 rows of the three non-SB3 libraries from resultsV4/arms/task_il_{rslrl,skrl,rlg}_ppo_128x64 (final per_seed.csv and
    v5rule/per_seed.csv). Each row goes through emit_v6_tables._row("task", ...), the matrix's own task-row checks (protocol, jitter,
    episodes, eval seed, uav_root, plant hash, both reward fields, metric, the task constants and completion metric, the CSV value
    equal to the payload's), then: the arm name, the 128 x 64 shape, the payload's framework and train_seed, and exactly seeds 1-5
    on exactly S5/S7/S8 per rule. The value is the CSV's; the stamp is the sha256 of the staged payload the row names."""
    arms_dir = arms_dir or V4_ARMS
    rows = []
    for lib, (arm, tag) in TASK_LIB_ARMS.items():
        fw = LIBS[lib][1]
        for rule, sub in (("final", ""), ("best", "v5rule")):
            path = os.path.join(arms_dir, arm, sub, "per_seed.csv")
            if not os.path.exists(path):
                raise Refuse(f"{lib} {rule}: {path} does not exist")
            got = {}
            for r in csv.DictReader(open(path)):
                where = f"{arm}/{sub + '/' if sub else ''}per_seed.csv {r['cell']} s{r['seed']}"
                try:
                    if r.get("arm") != arm:
                        raise Refuse(f"arm {r.get('arm')!r}, want {arm}")
                    if r["scenario"] not in TASK_SC or r["sim"] != "il" or r["algo"] != "ppo":
                        raise Refuse(f"{r['sim']}/{r['scenario']}/{r['algo']}: the task library arm is IsaacLab PPO S5/S7/S8")
                    if r["reward_mode"] != "task" or r["train_reward_mode"] != "task":
                        raise Refuse(f"reward {r['reward_mode']}/{r['train_reward_mode']}, want task/task")
                    if (r["train_num_envs"], r["train_n_steps"]) != ("128", "64"):
                        raise Refuse(f"training shape {r['train_num_envs']}x{r['train_n_steps']}, want 128x64")
                    E._row("task", rule, r, {}, ROOT)
                    d = E._payload(r["source"], ROOT)
                    if d.get("framework") != fw or d.get("train_seed") != int(r["seed"]):
                        raise Refuse(f"payload identity {d.get('framework')}/{d.get('train_seed')}, want {fw}/{r['seed']}")
                    key = (r["scenario"], r["seed"])
                    if key in got:
                        raise Refuse("duplicate seed")
                    p = r["source"] if os.path.isabs(r["source"]) else os.path.join(ROOT, r["source"])
                    got[key] = dict(library=lib, scenario=r["scenario"], rule=rule, seed=r["seed"], metric=TASK_METRIC,
                                    value=float(r["value"]), source=r["source"], sha256=_sha(p))
                except E.Refuse as e:
                    raise Refuse(f"{where}: {e}")
            want = {(sc, s) for sc in TASK_SC for s in E.SEEDS}
            if set(got) != want:
                raise Refuse(f"{arm} ({rule}): (scenario, seed) set differs from S5/S7/S8 x 1-5: missing {sorted(want - set(got))}, "
                             f"extra {sorted(set(got) - want)}")
            rows += list(got.values())
    return rows


COLLAPSE, SURVIVE, RATIO = 20.0, 100.0, 0.85       # wave5_basin/basin_summary.py, pre-registered rule


def _klass(last, ratio):
    if last < COLLAPSE:
        return "COLLAPSED" if ratio <= RATIO else "STAGNANT"
    return "SURVIVES" if last >= SURVIVE else "INTERMEDIATE"


# arm -> (library, run-name template, wave dirs)
NET_ARMS = {"RS256": ("rsl_rl", "il_S1_ppo_rslrl_RS256_s{seed}", ["wave9_rslrl_gpu0", "wave9_rslrl_gpu1"]),
            "SK256S": ("skrl", "il_S1_ppo_skrl_SK256S_s{seed}", ["wave10_skrl_gpu0", "wave10_skrl_gpu1"]),
            "RG256S": ("rl_games", "il_S1_ppo_rlg_RG256S_s{seed}", ["wave10_rlg_gpu0", "wave10_rlg_gpu1"]),
            # SB3 retrained under the reported configuration (128 x 64, dnorm, [256, 256, 128] Tanh, contract c3339492):
            # seeds 1-5 are the retraining of the reported IsaacLab S1 PPO seeds
            "SB256": ("sb3", "il_S1_ppo_sb3_SB256_s{seed}", ["wave9_sb3_gpu0", "wave9_sb3_gpu1"])}


TASK_STAGE = os.path.join(ROOT, "results", "campaign", "v6_task_arms", "stage")     # git-ignored mirror of the task arms' staged runs


def _trace(waves, run, stage=None):
    """waves: the il_library_arm wave dirs holding runs/<run>/train_trace.json; stage: instead the task arms' stage dir, holding
    <stage>/<run>/train_trace.json (S5/S7/S8 of the three libraries, r73g)."""
    if stage:
        hits = [os.path.join(stage, run, "train_trace.json")]
    else:
        hits = [os.path.join(LIB_ROOT, w, "runs", run, "train_trace.json") for w in waves]
    hits = [h for h in hits if os.path.exists(h)]
    if len(hits) != 1:
        raise Refuse(f"{run}: {len(hits)} train_trace.json files, want 1")
    tr = json.load(open(hits[0]))
    L = [x["mean_episode_length"] for x in tr if x.get("mean_episode_length") is not None]
    if len(L) < 55:
        raise Refuse(f"{hits[0]}: only {len(L)} updates")
    last, first5 = sum(L[-50:]) / 50, sum(L[:5]) / 5
    return dict(len_first5=round(first5, 3), len_last50=round(last, 3), ratio=round(last / first5, 4),
                outcome=_klass(last, last / first5), source=os.path.relpath(hits[0], ROOT), sha256=_sha(hits[0]))


def basin_csv():
    rows = []
    for lib, (tag, fw, waves) in LIBS.items():
        for sc in E.SCEN:
            for seed in E.SEEDS:
                if sc in TASK_SC:        # r73g: the task-reward retrain's own runs, whose stage directories carry their traces
                    rows.append(dict(arm="defaults", library=lib, scenario=sc, seed=seed,
                                     **_trace(None, f"il_{sc}_ppo_s{seed}_{TASK_LIB_ARMS[lib][1]}", stage=TASK_STAGE)))
                    continue
                rows.append(dict(arm="defaults", library=lib, scenario=sc, seed=seed,
                                 **_trace(waves, f"il_{sc}_ppo_{tag}_s{seed}")))
    for arm, (lib, tmpl, waves) in NET_ARMS.items():
        for seed in E.SEEDS:
            rows.append(dict(arm=arm, library=lib, scenario="S1", seed=seed, **_trace(waves, tmpl.format(seed=seed))))
    return _csv(rows, ["arm", "library", "scenario", "seed", "len_first5", "len_last50", "ratio", "outcome", "source",
                       "sha256"])


BUILDERS = {"cells_per_seed.csv": cells_csv, "floor.csv": floor_csv, "library_per_seed.csv": library_csv, "library_basin.csv": basin_csv}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    try:
        want = {n: f() for n, f in BUILDERS.items()}
    except (Refuse, E.Refuse) as e:
        print(f"REFUSE  {e}")
        return 1
    bad = 0
    for n, text in want.items():
        p = os.path.join(OUT, n)
        if a.check:
            have = open(p).read() if os.path.exists(p) else None
            if have != text:
                print(f"XX {n}: differs from a rebuild" if have is not None else f"XX {n}: missing")
                bad += 1
            else:
                print(f"ok {n} ({text.count(chr(10)) - 1} rows)")
        else:
            os.makedirs(OUT, exist_ok=True)
            open(p, "w").write(text)
            print(f"wrote {n} ({text.count(chr(10)) - 1} rows)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
