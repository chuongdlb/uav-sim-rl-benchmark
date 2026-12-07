#!/usr/bin/env python3
"""Evaluate an arbitrary checkpoint (multi-seed / ablation) in its native env:
reward + task-success. Works for gym-pybullet (--sim gpb) and Flightmare (--sim fm).

Records BOTH:
  * native success  -- each env's own success predicate (is_success)
  * harmonized reach-target success -- episode reached within --reach_thresh metres
    of that sim's S1 goal at ANY step (episode-min of the per-step distance-to-target).
The harmonized metric gives an apples-to-apples cross-sim criterion for the Major-4
ablation, where harmonized REWARD does not imply harmonized native SUCCESS."""
import os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("LD_LIBRARY_PATH", "/usr/local/lib")
import warnings; warnings.filterwarnings("ignore")
import argparse, importlib, sys, json, time
from pathlib import Path
import numpy as np

GPB = {  # scenario -> algo -> (module, class)
 "S1": {"ppo": ("envs.WaypointHoverPPO_env","WaypointHoverAviary"),
        "td3": ("envs.WaypointHoverTD3_env","WaypointHoverTD3Aviary")},
 "S5": {"ppo": ("envs.ObstacleNavigationPPO_env","ObstacleNavigationAviary"),
        "td3": ("envs.ObstacleNavigationTD3_env","ObstacleNavigationTD3Aviary")},
 "S8": {"ppo": ("envs.DynamicPursuitPPO_env","DynamicPursuitAviary"),
        "td3": ("envs.DynamicPursuitTD3_env","DynamicPursuitTD3Aviary")},
}
FM = {"S1": "StaticWaypointEnv", "S5": "ObstacleNavEnv"}
SUCCESS_REASONS = {"mission_complete","goal_reached","caught","all_gates_passed","completed"}
# Per-sim distance-to-target keys, tried in order. gpb reports 3D distance_to_waypoint
# (present from reset); fm reports `distance` (present from step 1). Verified 2026-06-27.
DIST_KEYS = {"gpb": ("distance_to_waypoint","distance"), "fm": ("distance","distance_to_waypoint")}

def is_success(info):
    if not isinstance(info, dict): return False
    if info.get("success") or info.get("is_success") or info.get("completed"): return True
    if info.get("goal_reached") or info.get("caught"): return True
    if info.get("reason") in SUCCESS_REASONS: return True
    return False

def get_dist(info, sim):
    """Return per-step scalar distance-to-target, or None if no usable key present."""
    if not isinstance(info, dict): return None
    for k in DIST_KEYS[sim]:
        if k in info:
            v = info[k]
            try:
                fv = float(np.asarray(v).reshape(-1)[0]) if not np.isscalar(v) else float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv): return fv
    return None

def make_env(sim, scenario, algo):
    if sim == "gpb":
        sys.path.insert(0, os.path.expanduser("~/uav/gym-pybullet"))
        mod, cls = GPB[scenario][algo]
        return getattr(importlib.import_module(mod), cls)()
    else:
        os.environ["FLIGHTMARE_PATH"] = os.path.expanduser("~/uav/flightmare")
        sys.path.insert(0, os.path.expanduser("~/uav/flightmare"))
        sys.path.insert(0, os.path.expanduser("~/uav/flightmare/flightlib/build"))
        from flightmare_gym import scenarios as SC
        return getattr(SC, FM[scenario])()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["gpb","fm"])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--algo", required=True, choices=["ppo","td3"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--reach_thresh", type=float, default=0.5,
                    help="harmonized success: episode-min distance-to-target below this (metres)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rec = {"sim":args.sim,"scenario":args.scenario,"algo":args.algo,"ckpt":args.ckpt,
           "reach_thresh":args.reach_thresh}
    if not Path(args.ckpt).exists():
        rec["error"]="missing ckpt"; json.dump(rec,open(args.out,"w")); print(rec); return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO, TD3
    AlgoCls = PPO if args.algo=="ppo" else TD3
    custom = {"learning_rate":1e-3,"lr_schedule":lambda _:1e-3,"clip_range":lambda _:0.2}
    try:
        env = make_env(args.sim, args.scenario, args.algo)
        model = AlgoCls.load(args.ckpt, device="cpu", custom_objects=custom)
    except Exception as e:
        rec["error"]=f"{type(e).__name__}: {str(e)[:140]}"; json.dump(rec,open(args.out,"w")); print(rec); return
    rewards, succ = [], 0
    ep_min_dists = []            # episode-min distance-to-target (None if no reading that ep)
    reach_succ = 0              # episodes that reached within reach_thresh
    eps_with_dist = 0           # episodes that had >=1 usable distance reading (coverage)
    t0=time.time()
    for ep in range(args.episodes):
        obs,info=env.reset(); ep_r=0.0; ep_l=0; done=False; last={}
        d0=get_dist(info, args.sim); ep_min = d0 if d0 is not None else np.inf
        while not done:
            a,_=model.predict(obs,deterministic=True)
            obs,r,term,trunc,info=env.step(a)
            ep_r+=float(np.asarray(r).sum()); ep_l+=1; done=bool(term or trunc)
            last=info if isinstance(info,dict) else {}
            d=get_dist(last, args.sim)
            if d is not None and d < ep_min: ep_min = d
            if ep_l>6000: break
        rewards.append(ep_r)
        if is_success(last): succ+=1
        if np.isfinite(ep_min):
            ep_min_dists.append(float(ep_min)); eps_with_dist += 1
            if ep_min < args.reach_thresh: reach_succ += 1
    try: env.close()
    except Exception: pass
    md = np.array(ep_min_dists, dtype=float)
    rec.update({"mean_reward":float(np.mean(rewards)),"std_reward":float(np.std(rewards)),
                "success_rate":100.0*succ/args.episodes,                       # native predicate
                "reach_success_rate":100.0*reach_succ/args.episodes,           # harmonized <thresh
                "mean_min_dist":float(md.mean()) if md.size else None,
                "median_min_dist":float(np.median(md)) if md.size else None,
                "min_dist_overall":float(md.min()) if md.size else None,
                "dist_coverage":round(eps_with_dist/args.episodes,3),          # <1.0 => key missing somewhere
                "n":args.episodes,"wall_s":round(time.time()-t0,1)})
    json.dump(rec,open(args.out,"w"),indent=2)
    mds = f"{rec['mean_min_dist']:.2f}" if rec['mean_min_dist'] is not None else "n/a"
    print(f"[{args.sim}/{args.scenario}/{args.algo}] {Path(args.ckpt).parent.parent.name} "
          f"reward={rec['mean_reward']:.1f} native_succ={rec['success_rate']:.0f}% "
          f"reach<{args.reach_thresh}m={rec['reach_success_rate']:.0f}% "
          f"mean_min_dist={mds}m cov={rec['dist_coverage']}")

if __name__=="__main__":
    main()
