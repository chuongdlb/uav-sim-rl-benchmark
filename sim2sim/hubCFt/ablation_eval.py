#!/usr/bin/env python3
"""Evaluate an ablation checkpoint in its harmonized-reward env (matches training).

Reuses build_env from ablation_train so the reported reward IS the v5 reward the policy
optimized, and harmonized reach-success uses the wrapper's per-step `harm_distance`
(apples-to-apples across sims). Native success is recorded separately (secondary metric).

  --sim {gpb,fm,cf} --scenario {S1,S2,S4} --algo {ppo,td3} --ckpt <best_eval_model.zip>
  [--reward_mode {dnorm,absclip,course,task}] [--obs_canon] [--episodes 100] [--reach_thresh 0.5]
The reward_mode / obs_canon flags MUST match the cell's training config (read meta.json).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("LD_LIBRARY_PATH", "/usr/local/lib")
import warnings; warnings.filterwarnings("ignore")
import argparse, collections, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation_train import build_env, course_params_of_run, task_params_of_run, TASK_DEFAULTS, PHYSICS_VARIANTS, physics_kwargs

SUCCESS_REASONS = {"mission_complete", "goal_reached", "caught", "all_gates_passed", "completed"}
CATCH_HOLD_S = 1.0   # S8 harmonized catch: hold d < thresh for >= this many SECONDS.
                     # Time-based because native predicates count 30 steps at unequal
                     # control rates (gpb/cf 30 Hz = 1.0 s, fm 50 Hz = 0.6 s).


def _scorer_stamp():
    """Which evaluator wrote this payload, by CONTENT. The contract stamp fingerprints the plant, never
    the scorer, so a payload could say which aircraft it measured but not which evaluator measured it
    (mid-audit 2026-09-27 A-F12, stage 11 end audit B-F10). Read ONCE, at import: it is the file that
    ran, even if the file on disk is replaced mid-sweep. Never raises -- a payload is not lost over
    its own provenance, and a failed read says so instead of omitting the key."""
    p = os.path.abspath(__file__)
    try:
        with open(p, "rb") as fh:
            return {"path": p, "sha256": hashlib.sha256(fh.read()).hexdigest()}
    except Exception as e:                       # noqa: BLE001
        return {"path": p, "sha256": None, "error": f"{type(e).__name__}: {e}"}


_SCORER = _scorer_stamp()


def is_success(info):
    if not isinstance(info, dict):
        return False
    if info.get("success") or info.get("is_success") or info.get("completed"):
        return True
    if info.get("goal_reached") or info.get("caught"):
        return True
    return info.get("reason") in SUCCESS_REASONS


def episode_track_stats(dists):
    """Return (episode_min_distance, episode_mean_distance) from a list of per-step
    physical distances. Empty -> (inf, None)."""
    if not dists:
        return float("inf"), None
    arr = np.asarray(dists, dtype=float)
    return float(arr.min()), float(arr.mean())


def max_hold_seconds(dists, dt, thresh):
    """Longest consecutive run of per-step distances below `thresh`, in seconds
    (run length x dt). Empty or never-below -> 0.0."""
    best = run = 0
    for d in dists:
        run = run + 1 if d < thresh else 0
        if run > best:
            best = run
    return best * dt


def ctrl_dt(env, sim):
    """Per-step control period in seconds, read from the sim-native env."""
    base = env.unwrapped
    if sim == "gpb":
        return float(base.CTRL_TIMESTEP)
    if sim in ("cf", "pas"):
        return 1.0 / float(base.CTRL_FREQ)
    if sim == "fm":
        return float(base.SIM_DT)
    raise ValueError(f"unknown sim {sim}")


def is_collision(info):
    """Native collision flag, best-effort across sims. gpb/cf expose an explicit
    `collision` / `obstacle_collision` key; fm folds obstacle collisions into
    reason=='crash' (which also covers OOB/attitude crashes -- upper bound)."""
    if not isinstance(info, dict):
        return False
    if info.get("collision") or info.get("obstacle_collision"):
        return True
    return info.get("reason") == "crash"


# --- design completion predicates (scenarios.md success spec; distance-hold, no velocity/attitude
#     term because the scenario design specifies none) ---
HOVER_DIST = 0.3    # S1/S2: "Distance < 0.3 m for 1.0 s"
TRACK_HORIZON_FRAC = 0.95   # "reached the horizon"; healthy trackers run 599/600


def step_contact(info):
    """The env's own obstacle-contact flag on one step's info. Same keys collision_rate_explicit reads."""
    return bool(isinstance(info, dict) and (info.get("collision") or info.get("obstacle_collision")))


def course_done_nocontact(seq, ep_contact):
    """Every gate/checkpoint passed in order (seq = (passed_index, n_total), see completed_sequence) AND no
    contact on any step of the episode -- S6's design predicate, available on S4/S6/S7 alike."""
    return seq is not None and seq[0] >= seq[1] and not ep_contact


def gated_count(lengths, horizon, frac=TRACK_HORIZON_FRAC):
    """How many of `lengths` reached at least `frac` of `horizon`. None when there is no
    horizon to gate on -- never 'everything passes'. One helper for Track and for S3
    completion, so the two layers cannot drift apart on what 'survived' means."""
    if not horizon:
        return None
    return sum(1 for L in lengths if L >= frac * horizon)
HOVER_HOLD_S = 1.0  # ... the 1.0 s hold
TRACK_DIST = 0.4    # S3: mean per-step tracking error < 0.4 m (design target)
COMPLETION_METRIC = {
    "S1": "hover_0.3m_1.0s", "S2": "hover_0.3m_1.0s", "S3": "track_0.4m", "S4": "all_gates",
    "S5": "reach_no_collision", "S6": "all_gates_no_collision",
    "S7": "all_checkpoints", "S8": "catch_0.5m_1.0s",
}


TASK_COMPLETION_METRIC = {"S5": "reach_no_contact", "S7": "all_checkpoints_no_contact", "S8": "catch_0.5m_1.0s"}


def completed_sequence(env, sim, scenario):
    """(passed_index, n_total) for sequential gate/checkpoint scenarios, read from the
    sim-native counter at episode end (the index runs one past the last entry once the
    final gate/checkpoint is cleared). None for non-sequential scenarios or unknown sims."""
    e = env.unwrapped
    try:
        if scenario in ("S4", "S6"):
            if sim == "gpb":
                return int(e.current_target_gate), len(e.gate_positions)
            if sim == "fm":
                return int(e._current_gate), len(e.GATE_POSITIONS)
            if sim in ("cf", "pas"):
                idx = e.current_gate if scenario == "S6" else e.current_target_gate
                return int(idx), len(e.gate_positions)
        elif scenario == "S7":
            if sim == "gpb":
                return int(e.current_cp_index), len(e.checkpoints)
            if sim == "fm":
                return int(e._current_checkpoint), len(e.CHECKPOINTS)
            if sim in ("cf", "pas"):
                return int(e.current_cp), len(e.CHECKPOINT_POSITIONS)
    except Exception:
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["gpb", "fm", "cf", "pas"])
    ap.add_argument("--scenario", required=True, choices=["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"])
    ap.add_argument("--algo", required=True, choices=["ppo", "td3"])
    ap.add_argument("--ckpt", default="")  # required unless --baseline is set
    ap.add_argument("--reward_mode", choices=["dnorm", "absclip", "course", "task"], default="dnorm")
    for _k in ("K_P", "G", "C", "c_rem", "F"):
        ap.add_argument(f"--course_{_k}", type=float, default=None,
                        help="course arm magnitude; only for --baseline runs. A checkpoint's own "
                             "meta.json course_params always win")
    ap.add_argument("--obs_canon", action="store_true")
    ap.add_argument("--physics_variant", choices=PHYSICS_VARIANTS, default="base",
                    help="MUST match the run's training physics (meta.json physics_variant; absent = base)")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--reach_thresh", type=float, default=0.5)
    ap.add_argument("--baseline", choices=["none", "zero", "hover", "random"], default="none",
                    help="trivial-policy control (no checkpoint): zero/hover = zero action "
                         "(= hover thrust for the normalized RPM envs), random = uniform action. "
                         "Referee round-2 baselines.")
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--transfer_ckpt", default=None, help="sim2sim Tier 2: the SOURCE checkpoint; --ckpt (a run of the target stack and scenario) only locates the run whose meta.json is read")
    ap.add_argument("--transfer_source", choices=["gpb", "il", "ilm", "fm", "cf"], default=None); ap.add_argument("--transfer_python", default=None)
    ap.add_argument("--transfer_harness", default=None); ap.add_argument("--transfer_uav_root", default=None); ap.add_argument("--transfer_map", default="0,1,2,3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spawn_jitter", type=float, default=0.1,
                    help="Uniform +/- spawn perturbation (m) applied at eval. Default 0.1 "
                         "matches fm's native C++ jitter. Without it, the fixed-geometry "
                         "scenarios (S1/S3/S4/S7) yield 100 IDENTICAL episodes on gpb/cf/il "
                         "(std_reward == 0.0) -- an effective sample size of 1. Pass 0.0 to "
                         "reproduce the original (degenerate) campaign evaluation.")
    ap.add_argument("--gpb_fixed_target", action="store_true",
                    help="gpb S1 only: pin the 5-phase curriculum to phase 4 (the 6.52 m "
                         "target) instead of leaving it frozen at phase 0 (0.87 m). Without "
                         "this the evaluator scores gpb S1 on a ~7x easier task than "
                         "fm/cf/il -- the bug reeval_gpb_s1_phase4.py was written to work "
                         "around. Set it and that workaround is unnecessary.")
    args = ap.parse_args()
    # Record the protocol, not just the result. agg_ext.py buckets cells by
    # rec["spawn_jitter"] to catch a matrix assembled from two different evaluation
    # protocols -- but nothing ever wrote that key, so every cell landed in the same
    # "UNRECORDED" bucket and the warning could not fire. These four fields are what
    # distinguishes one eval protocol from another; they are set before the early
    # returns below so a failed eval carries them too.
    rec = dict(sim=args.sim, scenario=args.scenario, algo=args.algo, ckpt=args.ckpt,
               reward_mode=args.reward_mode, obs_canon=args.obs_canon, reach_thresh=args.reach_thresh,
               baseline=args.baseline, spawn_jitter=args.spawn_jitter, episodes=args.episodes,
               eval_seed=args.seed, gpb_fixed_target=args.gpb_fixed_target,
               physics_variant=args.physics_variant,
               # Set before the early returns, like uav_root: a hollow payload names its scorer too.
               scorer=_SCORER,
               # UAV_ROOT decides which plant gets imported, so a payload that does not record it
               # cannot say which aircraft it measured. Set here, before the early returns, so even
               # a failed eval carries it; the full module fingerprint is added after build_env,
               # because until then there are no env modules to fingerprint.
               uav_root=os.path.realpath(os.path.expanduser(
                   os.environ.get("UAV_ROOT", "~/uav"))))
    if args.transfer_ckpt:
        rec["transfer"] = dict(source_stack=args.transfer_source, source_ckpt=args.transfer_ckpt, source_scenario=args.scenario, channel_map=args.transfer_map, plant_meta_from=args.ckpt, target=args.sim)
    if args.baseline == "none" and not Path(args.ckpt).exists():
        rec["error"] = "missing ckpt"; json.dump(rec, open(args.out, "w"), indent=2); print(rec); return
    try:
        physics_kwargs(args.sim, args.physics_variant)
    except ValueError as e:
        rec["error"] = str(e); json.dump(rec, open(args.out, "w"), indent=2); print(rec); return
    if args.ckpt:
        # A variant run scored on the base plant (or the reverse) is a different experiment: the flag must
        # match the run's own meta.json (absent key = a run from before the flag = base).
        for _m in [p / "meta.json" for p in list(Path(args.ckpt).resolve().parents)[:2]]:
            if _m.exists():
                _pv = json.load(open(_m)).get("physics_variant", "base")
                if _pv != args.physics_variant:
                    rec["error"] = (f"--physics_variant {args.physics_variant!r} disagrees with the run's "
                                    f"meta.json physics_variant {_pv!r}")
                    json.dump(rec, open(args.out, "w"), indent=2); print(rec); return
                break
    course_params = None
    if args.reward_mode == "course":
        # The course magnitudes are part of the objective: score with the run's own, never a default.
        given = {k: getattr(args, f"course_{k}") for k in ("K_P", "G", "C", "c_rem", "F")
                 if getattr(args, f"course_{k}") is not None}
        metas = [p / "meta.json" for p in list(Path(args.ckpt).resolve().parents)[:2]] if args.ckpt else []
        found = next((json.load(open(m)) for m in metas if m.exists()), None)
        if found is not None and found.get("reward_mode") != "course":
            rec["error"] = f"checkpoint meta reward_mode {found.get('reward_mode')!r} is not course"
        elif found is not None and "course_params" in found:
            course_params = found["course_params"]
            try:           # every magnitude recorded, except F on a meta from before the F flag (spec §8)
                resolved, f_note = course_params_of_run(course_params)
            except ValueError as e:
                rec["error"] = str(e)
            else:
                if f_note:
                    course_params, rec["course_F_note"] = resolved, f_note
            if "error" not in rec and any(float(v) != float(course_params[k]) for k, v in given.items()):
                rec["error"] = f"--course_* {given} disagree with the run's meta {course_params}"
        elif args.baseline != "none":
            course_params = given
        else:
            rec["error"] = "course eval needs the run's meta.json course_params"
        if "error" in rec:
            json.dump(rec, open(args.out, "w"), indent=2); print(rec); return
        rec["course_params"] = course_params

    if args.ckpt:
        # The task arm is a different objective (S5/S7/S8): a task checkpoint scored in another mode, or the reverse, is a
        # different experiment. Checked only where a task run or a task flag is involved, so every other eval is as before.
        _tm = next((json.load(open(m)) for m in [p / "meta.json" for p in list(Path(args.ckpt).resolve().parents)[:2]]
                    if m.exists()), None)
        if _tm is not None and ((_tm.get("reward_mode") == "task") != (args.reward_mode == "task")):
            rec["error"] = (f"checkpoint meta reward_mode {_tm.get('reward_mode')!r} disagrees with --reward_mode "
                            f"{args.reward_mode!r}: a task run is scored in task mode and only that")
            json.dump(rec, open(args.out, "w"), indent=2); print(rec); return
    if args.reward_mode == "task":
        # The task magnitudes are part of the objective: score with the run's own, never a default.
        given = {k: getattr(args, f"course_{k}") for k in ("K_P", "G", "C", "c_rem", "F")
                 if getattr(args, f"course_{k}") is not None}
        metas = [p / "meta.json" for p in list(Path(args.ckpt).resolve().parents)[:2]] if args.ckpt else []
        found = next((json.load(open(m)) for m in metas if m.exists()), None)
        if found is not None and "course_params" in found:
            try:
                course_params = task_params_of_run(found["course_params"])
            except ValueError as e:
                rec["error"] = str(e)
            else:
                if any(float(v) != float(course_params[k]) for k, v in given.items()):
                    rec["error"] = f"--course_* {given} disagree with the run's meta {course_params}"
        elif args.baseline != "none":
            try:
                course_params = task_params_of_run({**TASK_DEFAULTS, **given})
            except ValueError as e:
                rec["error"] = str(e)
        else:
            rec["error"] = "task eval needs the run's meta.json course_params"
        if "error" in rec:
            json.dump(rec, open(args.out, "w"), indent=2); print(rec); return
        rec["course_params"] = course_params

    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO, TD3
    AlgoCls = PPO if args.algo == "ppo" else TD3
    custom = {"learning_rate": 1e-3, "lr_schedule": lambda _: 1e-3, "clip_range": lambda _: 0.2}
    try:
        env = build_env(args.sim, args.scenario, args.algo, args.reward_mode, args.obs_canon,
                        args.seed, 0, gpb_fixed_target=args.gpb_fixed_target,
                        spawn_jitter=args.spawn_jitter, course_params=course_params,
                        physics_variant=args.physics_variant)
        model = None if args.baseline != "none" else AlgoCls.load(args.ckpt, device="cpu", custom_objects=custom)
        if args.transfer_ckpt:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import s2s_tier2
            model = s2s_tier2.make_model(env, args)
        if args.baseline == "random":
            # Seed the random policy's draws from the eval seed so a random-action control reproduces
            # (Stage 12 null set). Touches nothing on any other path.
            env.action_space.seed(args.seed)
            rec["random_action_seed"] = args.seed
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:160]}"; json.dump(rec, open(args.out, "w"), indent=2); print(rec); return

    rewards, mins, track_errs, holds, ep_clears = [], [], [], [], []
    mins_pre = []; reach_pre = 0   # closest approach to the goal active at step START
    ep_lens, ep_terms = [], 0        # episode length, and how many ended by termination
    track_hits = []                  # episode length of every Track success (survival gate)
    s3_compl_lens = []               # episode length of every S3 design-completion hit (same gate)
    succ = reach = track_reach = catch = coll = completion = 0
    dt = ctrl_dt(env, args.sim)
    t0 = time.time()
    # --- PARTIAL progress on the sequential scenarios (S4/S6/S7) ---------------------------
    # completion_rate is all-or-nothing: a policy parked short of gate 1 and a policy that clears
    # three gates of four BOTH score 0.0. That makes completion_rate useless as a RANKING signal
    # on these scenarios -- anything tie-breaking below it falls through to mean return, which is
    # the anti-aligned quantity the selection work exists to stop selecting on. These fields are
    # ADDITIVE; no existing field changes, so the reported matrix is untouched.
    progress, n_targets = [], None
    # --- WHY an episode ended, counted ------------------------------------------------------
    # `collision_rate` keys on `reason == "crash"` for Flightmare, which folds obstacle contact
    # together with out-of-bounds and attitude kills. Its docstring has always called that an
    # upper bound, but nothing downstream could tell the parts apart -- so fm S6 reports
    # collision_rate 100% alongside a 0.628 m mean minimum clearance, and the reading that
    # survives is "it keeps hitting things" when in fact 87% of episodes end at the tilt limit.
    # The histogram is ADDITIVE and collision_rate is untouched, so every existing payload stays
    # comparable; this only makes the composition legible.
    reasons = collections.Counter()
    coll_explicit = 0
    # --- Contact-free course completion (Stage 12, the PI 2026-10-03) ----------------------------------
    # completion_rate on S7 is "all checkpoints in order" with no contact test, and contact does not end
    # an S7 episode, so a course flown through obstacles counts as complete. completion_rate_nocontact
    # adds S6's no-contact condition. Contact is read on EVERY step (step_contact) rather than from the
    # last step's info; on the CPU S7 envs the flag is already latched for the episode (gpb `collided`,
    # cf `_collision_occurred`, fm `_collided`), so contact_any_rate is expected to equal
    # collision_rate_explicit there -- it is recorded so that equality is checked, not assumed.
    # ADDITIVE: every existing field, and so every reported number, is computed exactly as before.
    contact_any = 0
    completion_nocontact = 0
    task_done = 0                    # task runs: completion with no contact under the training latch, the wrapper's own record
    fp_episodes = fp_disagree = 0    # task S8: episodes with a float32-boundary resync, and evaluator-vs-latch disagreements at the boundary
    for _ep in range(args.episodes):
        obs, info = env.reset(); ep_r = 0.0; ep_l = 0; done = False; last = {}
        ep_contact = False
        ep_dists = []; ep_min_clr = float("inf"); ep_dists_pre = []
        d0 = info.get("harm_distance") if isinstance(info, dict) else None
        if d0 is not None:
            ep_dists.append(float(d0))
        while not done:
            if args.baseline == "none":
                a, _ = model.predict(obs, deterministic=True)
            elif args.baseline == "random":
                a = env.action_space.sample()
            else:  # zero / hover -> zero action (= hover thrust for the normalized RPM envs)
                a = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
            obs, r, term, trunc, info = env.step(a)
            ep_r += float(r); ep_l += 1; done = bool(term or trunc)
            last = info if isinstance(info, dict) else {}
            if step_contact(last):
                ep_contact = True
            d = last.get("harm_distance")
            if d is not None:
                ep_dists.append(float(d))
            dp = last.get("harm_distance_pre")
            if dp is not None:
                ep_dists_pre.append(float(dp))
            c = last.get("harm_clearance")
            if c is not None and float(c) < ep_min_clr:
                ep_min_clr = float(c)
            if ep_l > 6000:
                break
        rewards.append(ep_r)
        # Episode length is what tells a short successful episode from a short suicide.
        # Track thresholds the episode-MEAN tracking error, so a policy that dies at step
        # 40 is scored on 40 steps of easy early trajectory and can out-score one that
        # flies the whole reference -- and without this field there is no way to see it
        # in the results. ep_terms counts terminations (crash / goal), so
        # ep_terms == episodes with a short mean length is the signature to look for.
        ep_lens.append(ep_l)
        if term:
            ep_terms += 1
        if is_success(last):
            succ += 1
        if is_collision(last):
            coll += 1
        if np.isfinite(ep_min_clr):
            ep_clears.append(ep_min_clr)
        hold = max_hold_seconds(ep_dists, dt, args.reach_thresh)
        holds.append(hold)
        if hold >= CATCH_HOLD_S:
            catch += 1
        ep_min, ep_mean = episode_track_stats(ep_dists)
        if np.isfinite(ep_min):
            mins.append(ep_min)
            if ep_min < args.reach_thresh:
                reach += 1
        # Companion measurement against the goal active at the START of each step. Added
        # alongside, never in place of, the headline: adopting it stays a decision.
        ep_min_pre, _ = episode_track_stats(ep_dists_pre)
        if np.isfinite(ep_min_pre):
            mins_pre.append(ep_min_pre)
            if ep_min_pre < args.reach_thresh:
                reach_pre += 1
        if ep_mean is not None:
            track_errs.append(ep_mean)
            if ep_mean < args.reach_thresh:
                track_reach += 1
                track_hits.append(ep_l)      # length of each Track hit, for the survival gate
        # --- true episode-level completion at DESIGN predicates (same rollout as the headline) ---
        ep_reach = np.isfinite(ep_min) and ep_min < args.reach_thresh
        ep_coll = is_collision(last)
        _r = last.get("reason") if isinstance(last, dict) else None
        reasons[str(_r) if _r is not None else "unset"] += 1
        if isinstance(last, dict) and (last.get("collision") or last.get("obstacle_collision")):
            coll_explicit += 1
        hold_hover = max_hold_seconds(ep_dists, dt, HOVER_DIST)   # design 0.3 m hold
        sc = args.scenario
        if sc in ("S1", "S2"):
            ep_done = hold_hover >= HOVER_HOLD_S                  # 0.3 m held >= 1.0 s
        elif sc == "S3":
            # 0.4 m design track -- but ep_mean is a per-step MEAN over the steps survived, so a
            # policy that reaches the reference and crashes at step 6 'completes' here. Gated on
            # survival after the loop, once the horizon is known, exactly like Track.
            ep_done = False
            if ep_mean is not None and ep_mean < TRACK_DIST:
                s3_compl_lens.append(ep_l)
        elif sc == "S5":
            ep_done = ep_reach and not ep_coll
        elif sc in ("S4", "S6"):
            seq = completed_sequence(env, args.sim, sc)
            ep_done = seq is not None and seq[0] >= seq[1]
            if sc == "S6":                       # S6 completion also requires collision-free
                ep_done = ep_done and not ep_coll
            if seq is not None:
                progress.append(seq[0]); n_targets = seq[1]
        elif sc == "S7":
            seq = completed_sequence(env, args.sim, sc)
            ep_done = seq is not None and seq[0] >= seq[1]
            if seq is not None:
                progress.append(seq[0]); n_targets = seq[1]
        elif sc == "S8":
            ep_done = hold >= CATCH_HOLD_S
        else:
            ep_done = False
        if args.reward_mode == "task" and sc in ("S5", "S7", "S8"):
            # One headline for task runs on every stack: the wrapper's final record (harm_k >= harm_n, no latched contact). S7's
            # completion_rate above has no contact test, so it is NOT the task headline.
            _td = bool(last.get("harm_k", 0) >= last.get("harm_n", 1) and not last.get("harm_collided", False))
            task_done += int(_td)
            fp_episodes += int(last.get("harm_fp_boundary", 0) > 0)
            if sc == "S8" and (hold >= CATCH_HOLD_S) != _td:
                # The evaluator's float64 hold and the plant's own (fixed) latch may disagree only within the float32 boundary band around
                # 0.5 m (fm computes the catch distance in float32): counted and REPORTED. Any other disagreement is a read from the wrong state.
                if last.get("harm_fp_boundary", 0) > 0:
                    fp_disagree += 1
                else:
                    raise RuntimeError(f"task S8: evaluator hold {hold:.4f} s vs the plant's catch latch ({_td}) disagree with no step "
                                       f"near the 0.5 m boundary")
        if ep_done:
            completion += 1
        if ep_contact:
            contact_any += 1
        if sc in ("S4", "S6", "S7") and course_done_nocontact(seq, ep_contact):
            completion_nocontact += 1
    try:
        env.close()
    except Exception:
        pass
    md = np.array(mins, dtype=float)
    # Survival-gated Track, reported ALONGSIDE the ungated value.
    #
    # Track thresholds the episode-MEAN reference error over the steps an episode survived,
    # with no survival requirement, so a policy that flies to the trajectory's start and
    # crashes is scored on the easy opening slice. On IsaacLab that inflates S3 PPO from 0
    # to ~87. All three CPU S3 envs
    # can also end an episode early -- gpb-PPO and cf report it as TRUNCATION, not
    # termination, so terminated_rate alone does not reveal it -- hence the gate keys on
    # episode length, and the horizon is read from the env rather than assumed (fm's S3 runs
    # 1000 steps where gpb/cf run ~600).
    _horizon, _horizon_src = 0, "none"
    _u = getattr(env, "unwrapped", env)
    for _a in ("_max_episode_steps", "max_episode_steps"):
        _v = getattr(_u, _a, None)
        if isinstance(_v, (int, float)) and _v > 0:
            _horizon, _horizon_src = int(_v), _a
            break
    if not _horizon:
        _sec = getattr(_u, "EPISODE_LEN_SEC", None)
        _hz = getattr(_u, "CTRL_FREQ", None) or getattr(_u, "SIM_FREQ", None)
        if _sec and _hz:
            _horizon, _horizon_src = int(round(float(_sec) * float(_hz))), "EPISODE_LEN_SEC*freq"
    if not _horizon:
        # Flightmare states its rate as a PERIOD (SIM_DT), not a frequency, so the lookup above
        # misses it and the vacuous observed_max fallback fires: a Flightmare S3 run whose every
        # episode CRASHED (terminated 100%, collision 100%) scored a gated Track of 98.0, because
        # the longest crash defined the horizon every crash then "survived". Reading the period
        # closes that. Harmless where the frequency is already found.
        _sec = getattr(_u, "EPISODE_LEN_SEC", None)
        _dt = getattr(_u, "SIM_DT", None)
        if _sec and _dt:
            _horizon, _horizon_src = int(round(float(_sec) / float(_dt))), "EPISODE_LEN_SEC/SIM_DT"
    if not _horizon and ep_lens:
        # Last resort. VACUOUS if no episode reached the horizon -- then the longest early
        # death defines it and every episode "survives". frac_full_horizon exposes that:
        # a value of 100.0 from this source is not evidence.
        _horizon, _horizon_src = int(max(ep_lens)), "observed_max"

    # S3 completion, survival-gated. Falls back to the ungated count only when no horizon could
    # be determined, and track_horizon_source="none" then says so in the record.
    s3_compl_ungated = len(s3_compl_lens)
    if args.scenario == "S3":
        _g = gated_count(s3_compl_lens, _horizon)
        completion = _g if _g is not None else s3_compl_ungated

    rec.update(mean_reward=float(np.mean(rewards)), std_reward=float(np.std(rewards)),
               success_rate=100.0 * succ / args.episodes,
               reach_success_rate=100.0 * reach / args.episodes,
               mean_min_dist=float(md.mean()) if md.size else None,
               median_min_dist=float(np.median(md)) if md.size else None,
               min_dist_overall=float(md.min()) if md.size else None,
               dist_coverage=round(md.size / args.episodes, 3),
               reach_success_rate_pre=100.0 * reach_pre / args.episodes,
               mean_min_dist_pre=float(np.mean(mins_pre)) if mins_pre else None,
               median_min_dist_pre=float(np.median(mins_pre)) if mins_pre else None,
               min_dist_pre_overall=float(np.min(mins_pre)) if mins_pre else None,
               dist_pre_coverage=round(len(mins_pre) / args.episodes, 3),
               mean_track_err=float(np.mean(track_errs)) if track_errs else None,
               track_success_rate=100.0 * track_reach / args.episodes,
               track_success_rate_gated=(100.0 * gated_count(track_hits, _horizon) / args.episodes
                   if _horizon else None),
               track_horizon_steps=_horizon or None,
               track_horizon_source=_horizon_src,
               track_horizon_frac=TRACK_HORIZON_FRAC,
               frac_full_horizon=(100.0 * gated_count(ep_lens, _horizon) / args.episodes
                   if _horizon else None),
               catch_success_rate=100.0 * catch / args.episodes,
               catch_hold_s=CATCH_HOLD_S, ctrl_dt=dt,
               mean_hold_s=float(np.mean(holds)) if holds else None,
               collision_rate=100.0 * coll / args.episodes,
               # The composition behind collision_rate. `collision_rate_explicit` counts only an
               # env's own collision flag; the gap between the two is what `reason == "crash"`
               # is absorbing (out-of-bounds and attitude kills included).
               collision_rate_explicit=100.0 * coll_explicit / args.episodes,
               # Any-step contact (see above); >= collision_rate_explicit by construction.
               contact_any_rate=100.0 * contact_any / args.episodes,
               completion_rate_nocontact=(100.0 * completion_nocontact / args.episodes
                                          if args.scenario in ("S4", "S6", "S7") else None),
               termination_reasons=dict(reasons),
               mean_min_clearance=float(np.mean(ep_clears)) if ep_clears else None,
               completion_rate=100.0 * completion / args.episodes,
               # S3 only: the pre-gate count, so the gate's effect on completion is auditable.
               completion_rate_ungated=(100.0 * s3_compl_ungated / args.episodes
                                        if args.scenario == "S3" else None),
               progress_mean=(float(np.mean(progress)) if progress else None),
               progress_ge1_rate=(100.0 * float(np.mean(np.asarray(progress) >= 1))
                                  if progress else None),
               progress_n_targets=n_targets,
               mean_ep_len=float(np.mean(ep_lens)) if ep_lens else None,
               median_ep_len=float(np.median(ep_lens)) if ep_lens else None,
               min_ep_len=int(np.min(ep_lens)) if ep_lens else None,
               terminated_rate=100.0 * ep_terms / args.episodes,
               completion_metric=(TASK_COMPLETION_METRIC[args.scenario] if args.reward_mode == "task"
                                  else COMPLETION_METRIC.get(args.scenario)),

               n=args.episodes, wall_s=round(time.time() - t0, 1))
    if args.reward_mode == "task":       # task runs only: a default-mode payload keeps its exact key set
        rec["task_completion_rate"] = 100.0 * task_done / args.episodes
        if args.scenario == "S8":
            rec["task_s8_fp_boundary_episodes"] = fp_episodes
            rec["task_s8_evaluator_boundary_disagreements"] = fp_disagree
    # The full plant fingerprint, taken from sys.modules now that build_env has imported the env.
    # Additive; the v6 fold refuses payloads without it.
    try:
        from contract_stamp import contract_stamp
        rec["contract"] = contract_stamp()
    except Exception as e:                       # never lose a completed eval over provenance
        rec["contract"] = {"error": f"{type(e).__name__}: {e}"}
    if args.sim in ("cf", "gpb"):
        # Beside the stamp (plant_library.py): the library and the airframe of the env this payload scored.
        try:
            from plant_library import plant_library_stamp
            rec["plant_library"] = plant_library_stamp(env, args.sim)
        except Exception as e:                   # never lose a completed eval over provenance
            rec["plant_library"] = {"ok": False, "errors": [f"{type(e).__name__}: {e}"]}
    if args.transfer_ckpt and hasattr(model, "stats"):
        rec["transfer_stats"] = model.stats()
    json.dump(rec, open(args.out, "w"), indent=2)
    mmd = f"{rec['mean_min_dist']:.2f}" if rec["mean_min_dist"] is not None else "n/a"
    print(f"[{args.sim}/{args.scenario}/{args.algo}] reward={rec['mean_reward']:.1f} "
          f"native={rec['success_rate']:.0f}% reach<{args.reach_thresh}m={rec['reach_success_rate']:.0f}% "
          f"mean_min_dist={mmd}m")


if __name__ == "__main__":
    main()
