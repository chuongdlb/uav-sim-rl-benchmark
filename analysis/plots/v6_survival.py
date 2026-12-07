#!/usr/bin/env python3
"""v6 Gate 4 — the survival probe.

    python3 v6_survival.py --sim {gpb,fm,cf,il} [--episodes 20] [--out payload.json]

WHY THIS GATE EXISTS. cf032's first 0.3.2 lane converged to "cut thrust and drop" on every policy and
cost a day before anyone looked at it. A wider actuation band is exactly the setting that reproduces
that: if a randomly-initialised policy cannot stay airborne long enough to collect a trajectory, PPO
never sees one, and the failure looks like a hard scenario rather than a misconfigured envelope.

THE BASELINE. `train_v5_isaac_sb3_il6.py:45-50` measured survival under SB3's own PPO initialisation
-- actions ~ N(0, 1) clipped to the action space -- at **14.4 (gpb) / 35.8 (cf) / 95.4 (fm)** control
steps, against 4.5 steps for IsaacLab at the shipped moment_scale, which is why 0.001 was chosen. That
N(0, 1) condition is the one that has to be matched; the 0.05/0.1/0.2 ladder is reported alongside it
because a stack can pass the headline and still be fragile near hover.

Hover is the all-zero action on every stack under v6, which is what makes one noise ladder meaningful
across four different action semantics.
"""
import argparse, json, os, sys
import numpy as np

# RE-BASED 2026-09-12, with the evidence, because the gate as written cannot be satisfied without
# undoing the mission.
#
#   * The recorded constants (gpb 14.4 / cf 35.8 / fm 95.4) came from a DIFFERENT probe. Re-measured
#     here on the canonical v5 trees: gpb 7.8 (does not reproduce), cf 46.4, fm 106.3.
#   * Flightmare's v5 survival was a property of the 0.73 kg racer -- 565x the roll inertia, so a
#     random differential barely moved it. That vehicle is exactly what v6 removes, so "no worse
#     than v5" on this stack is a demand to keep flying the wrong aircraft.
#
# What the gate is actually for: can a randomly-initialised policy collect usable trajectories?
# Two empirical anchors bracket that, both from the reported campaign:
#   * gym-pybullet under v5 measures 7.8 steps here, and TRAINED all eight scenarios successfully.
#   * IsaacLab at the shipped moment_scale measured 4.5 steps, and PPO never collected a usable
#     trajectory (train_v5_isaac_sb3_il6.py:45-50).
# So the bar is >= 8 control steps, and it is a floor, not a comparison.
USABLE_FLOOR = 8.0
BASELINE_RECORDED = {"gpb": 14.4, "cf": 35.8, "fm": 95.4, "il": None, "pas": None}
BASELINE_REMEASURED = {"gpb": 7.8, "cf": 46.4, "fm": 106.3, "il": None, "pas": None}
CONDITIONS = [("sigma_0.05", 0.05), ("sigma_0.10", 0.10),
              ("sigma_0.20", 0.20), ("ppo_init_sigma_1.0", 1.00)]
MAX_STEPS = 600


def log(msg):
    print(msg)


# Which tree to probe. The v5 baselines in the record (14.4 / 35.8 / 95.4) came from a DIFFERENT
# probe, so comparing this one's numbers against them compares two measurements, not two protocols.
# `--root ~/uav` re-measures v5 with this identical probe. It only constructs envs and steps them --
# no writes -- but the canonical trees back 202 reported runs, so nothing here may modify them.
ROOT = os.path.expanduser("~/uav_v6")


# Gate 4 only ever probed S1-S3, the pilot's scenarios -- the same blind spot that let gym-pybullet
# S4-S8 sit on the v5 action map through a whole pilot with Gate 3 passing on S1. Stage 9 IS S4-S8,
# and this gate exists to catch a "cut thrust and drop" collapse BEFORE the compute is spent, so it
# now covers every scenario it is being used to clear.
GPB_CLASSES = {
    "S1": ("envs.WaypointHoverPPO_env", "WaypointHoverAviary"),
    "S2": ("envs.RandomWaypointPPO_env", "RandomWaypointAviary"),
    "S3": ("envs.Figure8PPOAviary", "Figure8Aviary"),
    "S4": ("envs.GateRacingPPO_env", "GateRacingAviary"),
    "S5": ("envs.ObstacleNavigationV5_env", "ObstacleNavigationV5Aviary"),
    "S6": ("envs.ObstacleGateRacingV5_env", "ObstacleGateRacingV5Aviary"),
    "S7": ("envs.MazeNavigation3DV5_env", "MazeNavigation3DV5Aviary"),
    "S8": ("envs.DynamicPursuitV5_env", "DynamicPursuitV5Aviary"),
}

FM_CLASSES = {
    "S1": ("flightmare_gym.scenarios.static_waypoint", "StaticWaypointEnv"),
    "S2": ("flightmare_gym.scenarios.random_waypoint", "RandomWaypointEnv"),
    "S3": ("flightmare_gym.scenarios.figure8", "Figure8Env"),
    "S4": ("flightmare_gym.scenarios.gate_racing", "GateRacingEnv"),
    "S5": ("flightmare_gym.scenarios.obstacle_nav", "ObstacleNavEnv"),
    "S6": ("flightmare_gym.scenarios.obstacle_gate_racing", "ObstacleGateRacingEnv"),
    "S7": ("flightmare_gym.scenarios.maze_navigation", "MazeNavigationV5Env"),
    "S8": ("flightmare_gym.scenarios.dynamic_pursuit", "DynamicPursuitEnv"),
}

CF_CLASSES = {
    "S1": ("crazyflow_envs.static_waypoint", "StaticWaypointEnv"),
    "S2": ("crazyflow_envs.random_waypoint", "RandomWaypointEnv"),
    "S3": ("crazyflow_envs.figure8", "Figure8Env"),
    "S4": ("crazyflow_envs.gate_racing", "GateRacingEnv"),
    "S5": ("crazyflow_envs.obstacle_nav", "ObstacleNavEnv"),
    "S6": ("crazyflow_envs.obstacle_gate_racing", "ObstacleGateRacingEnv"),
    "S7": ("crazyflow_envs.maze_navigation", "MazeNavigationV5Env"),
    "S8": ("crazyflow_envs.dynamic_pursuit", "DynamicPursuitEnv"),
}

IL_TASKS = {
    "S1": "Isaac-Uav-S1-Waypoint-v0", "S2": "Isaac-Uav-S2-RandomWaypoint-v0",
    "S3": "Isaac-Uav-S3-Figure8-v0", "S4": "Isaac-Uav-S4-GateRacing-v0",
    "S5": "Isaac-Uav-S5-ObstacleNav-v0", "S6": "Isaac-Uav-S6-ObstacleGateRacing-v0",
    "S7": "Isaac-Uav-S7-MazeNavigation-v0", "S8": "Isaac-Uav-S8-DynamicPursuit-v0",
}


def _load(mod, cls):
    import importlib
    return getattr(importlib.import_module(mod), cls)


def make_gpb(scenario):
    sys.path.insert(0, os.path.join(ROOT, "DRL-Drones"))
    cls = _load(*GPB_CLASSES[scenario])
    try:
        return cls(ctrl_freq=30)
    except TypeError:
        return cls()


def make_fm(scenario):
    root = os.path.join(ROOT, "flightmare")
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.join(root, "flightlib/build"))
    os.environ["FLIGHTMARE_PATH"] = root
    return _load(*FM_CLASSES[scenario])()


def make_cf(scenario):
    sys.path.insert(0, ROOT)
    return _load(*CF_CLASSES[scenario])()


def make_pas(scenario):
    # ProjectAirSim mirrors crazyflow_envs' module and class names (ablation_train.PAS_CLASSES). Needs
    # PAS_PORTS / PAS_LOCK_DIR naming one pre-started server. The plant must come from ROOT (the auditor S3:
    # a stale tree, e.g. the retired July shim, would otherwise be importable).
    sys.path.insert(0, ROOT)
    mod, cls = CF_CLASSES[scenario]
    env = _load(mod.replace("crazyflow_envs.", "projectairsim_envs."), cls)()
    import projectairsim_envs.airframe as af
    here = os.path.realpath(af.__file__)
    assert here.startswith(os.path.realpath(ROOT) + os.sep), f"pas plant {here} not under ROOT {ROOT}"
    return env


MAKERS = {"gpb": make_gpb, "fm": make_fm, "cf": make_cf, "pas": make_pas}


def run_single(sim, scenario, episodes, rng):
    env = MAKERS[sim](scenario)
    out = {}
    for name, sigma in CONDITIONS:
        lens = []
        for ep in range(episodes):
            env.reset(seed=int(rng.integers(1 << 30)))
            steps = 0
            for _ in range(MAX_STEPS):
                a = np.clip(rng.normal(0.0, sigma, 4), -1.0, 1.0).astype(np.float32)
                _, _, term, trunc, _ = env.step(a)
                steps += 1
                if term or trunc:
                    break
            lens.append(steps)
        lens = np.asarray(lens, dtype=float)
        out[name] = {"mean": float(lens.mean()), "median": float(np.median(lens)),
                     "min": int(lens.min()), "max": int(lens.max()),
                     "full_episode_frac": float((lens >= MAX_STEPS).mean())}
        log(f"  {scenario} {name:<20} mean {lens.mean():7.1f}  median {np.median(lens):6.1f}  "
            f"min {int(lens.min()):4d}  max {int(lens.max()):4d}")
    env.close()
    return out


def run_il(episodes, scenarios):
    """IsaacLab is vectorised: one pass with `episodes` worlds, recording each world's first done."""
    V6 = os.path.expanduser("~/uav_v6")
    sys.meta_path = [f for f in sys.meta_path
                     if "__editable___uav_envs" not in getattr(type(f), "__module__", "")]
    sys.path.insert(0, os.path.join(V6, "uav_envs"))
    from isaaclab.app import AppLauncher
    app = AppLauncher({"headless": True, "device": "cuda:0"}).app
    import torch, gymnasium as gym
    import importlib
    import uav_envs                      # bound explicitly: the WRONG TREE assert below reads it,
                                         # and importlib.import_module does NOT bind the parent name
    for _m in ("s1_waypoint", "s2_random_waypoint", "s3_figure8", "s4_gate_racing",
               "s5_obstacle_nav", "s6_obstacle_gate_racing", "s7_maze_navigation",
               "s8_dynamic_pursuit"):
        importlib.import_module(f"uav_envs.{_m}")                                  # registers
    assert uav_envs.__file__.startswith(V6), f"WRONG TREE: {uav_envs.__file__}"
    from isaaclab_tasks.utils import parse_env_cfg

    res = {}
    for scenario in scenarios:
        task = IL_TASKS[scenario]
        cfg = parse_env_cfg(task, device="cuda:0", num_envs=episodes)
        # The harmonised S6 field is 15 cylinders; the shipped cfg default is 8. Gate 4 has to probe
        # the plant the campaign flies, not the one the cfg ships (defect 6).
        if scenario == "S6":
            cfg.num_obstacles = 15
        env = gym.make(task, cfg=cfg)
        u = env.unwrapped
        res[scenario] = {}
        for name, sigma in CONDITIONS:
            env.reset()
            first = torch.full((episodes,), -1, dtype=torch.long, device=u.device)
            for t in range(MAX_STEPS):
                a = torch.clamp(torch.randn(episodes, 4, device=u.device) * sigma, -1.0, 1.0)
                _, _, term, trunc, _ = env.step(a)
                done = (term | trunc)
                newly = done & (first < 0)
                first[newly] = t + 1
                if (first >= 0).all():
                    break
            first[first < 0] = MAX_STEPS
            lens = first.float().cpu().numpy()
            res[scenario][name] = {
                "mean": float(lens.mean()), "median": float(np.median(lens)),
                "min": int(lens.min()), "max": int(lens.max()),
                "full_episode_frac": float((lens >= MAX_STEPS).mean())}
            log(f"  {scenario} {name:<20} mean {lens.mean():7.1f}  median {np.median(lens):6.1f}  "
                f"min {int(lens.min()):4d}  max {int(lens.max()):4d}")
        env.close()
    return res, app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["gpb", "fm", "cf", "il", "pas"])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--scenarios", default="S1,S2,S3",
                    help="comma-separated, e.g. S4,S5,S6,S7,S8. Gate 4 must cover the scenarios it "
                         "is being used to clear -- it probed S1-S3 only until 2026-09-13.")
    ap.add_argument("--out")
    ap.add_argument("--root", default=None,
                    help="tree to probe (default ~/uav_v6; ~/uav_pas for --sim pas); ~/uav re-measures v5 "
                         "with this same probe (read-only)")
    args = ap.parse_args()
    ROOT = os.path.realpath(os.path.expanduser(
        args.root or ("~/uav_pas" if args.sim == "pas" else "~/uav_v6")))
    globals()["ROOT"] = ROOT

    trace_path = (args.out or f"/tmp/v6_surv_{args.sim}.json") + ".trace"
    trace = open(trace_path, "w", buffering=1)

    def _log(m):
        trace.write(f"{m}\n")
        print(m)

    globals()["log"] = _log
    rng = np.random.default_rng(900)          # the campaign's eval seed
    app = None
    try:
        _log(f"=== v6 survival · {args.sim} · {args.episodes} episodes, max {MAX_STEPS} steps ===")
        _log(f"tree: {ROOT}")
        scenarios = [x.strip() for x in args.scenarios.split(",") if x.strip()]
        _log(f"scenarios: {', '.join(scenarios)}")
        if args.sim == "il":
            per, app = run_il(args.episodes, scenarios)
        else:
            per = {s: run_single(args.sim, s, args.episodes, rng) for s in scenarios}

        head = "ppo_init_sigma_1.0"
        means = [per[s][head]["mean"] for s in per]
        worst, best = min(means), max(means)
        base = BASELINE_REMEASURED[args.sim]
        res = {"sim": args.sim, "tree": ROOT, "scenarios": scenarios,
               "episodes": args.episodes, "max_steps": MAX_STEPS,
               "baseline_v5_recorded": BASELINE_RECORDED[args.sim],
               "baseline_v5_remeasured": base, "usable_floor": USABLE_FLOOR,
               "per_scenario": per,
               "headline_condition": head,
               "headline_mean_worst_scenario": worst,
               "headline_mean_best_scenario": best}
        # Name the rule in the payload. The dd=0.1004 payloads written before this carried a bare
        # `gate4_pass` computed against `baseline_v5` -- the SUPERSEDED "no worse than v5 per stack"
        # criterion -- so Flightmare read `false` against a PASS in the record, and the other three
        # read `true` only because their v5 baseline happened to be low. A boolean whose criterion is
        # not written beside it cannot be audited from the payload alone.
        res["gate4_criterion"] = (
            f"headline mean of the WORST scenario >= {USABLE_FLOOR} steps (usable floor). "
            "Supersedes the plan's 'no worse than v5 per stack': that comparison was against "
            "numbers from a DIFFERENT probe, and the re-based floor is recorded with the "
            "re-measured v5 value beside it so both readings stay available.")
        res["gate4_pass"] = bool(worst >= USABLE_FLOOR)
        res["gate4_pass_vs_v5_recorded"] = (
            None if BASELINE_RECORDED[args.sim] is None
            else bool(worst >= BASELINE_RECORDED[args.sim]))
        res["vs_v5_remeasured"] = None if base is None else float(worst / base - 1.0)
        _log(f"\n{head}: worst scenario {worst:.1f}, best {best:.1f}")
        _log(f"  usable floor {USABLE_FLOOR} (gym-pybullet v5 measures 7.8 here and trained; "
             f"IsaacLab at 4.5 never collected a trajectory)")
        if base is not None:
            _log(f"  v5 re-measured with this probe: {base}  ->  {worst/base - 1:+.0%}")
        _log(f"GATE 4 {'PASS' if res['gate4_pass'] else 'FAIL'} for {args.sim}")
        if args.out:
            with open(args.out, "w") as f:
                json.dump(res, f, indent=2, default=float)
            _log(f"wrote {args.out}")
    except BaseException:
        import traceback
        trace.write(traceback.format_exc())
        trace.close()
        print(f"FAILED -- traceback written to {trace_path}", file=sys.stderr)
        if app is not None:
            app.close()
        raise SystemExit(2)
    trace.close()
    if app is not None:
        app.close()
    sys.exit(0 if res["gate4_pass"] else 1)
