#!/usr/bin/env python3
"""Post-hoc checkpoint selection for a finished training run.

WHY THIS EXISTS
---------------
`ablation_train.py` selects the checkpoint it reports with SB3's `EvalCallback` (:595-600),
which ranks candidates by **mean harmonized-v5 return** over 10 deterministic episodes at
spawn_jitter 0.0. On the sequential-goal scenarios that ranking is anti-aligned with the task:
a policy parked inside the `d<0.5` proximity band collects the band bonus plus the +1/step alive
stream indefinitely, while a policy that advances the goal forfeits the band, pays the
advance-step clip, and -- on success -- terminates the episode and gives up the rest of the
stream. Scoring the surviving periodic checkpoints of the harmonized campaign on the task
metric instead found runs whose reported checkpoint passes zero gates while a discarded rung
from the same run passes most of them.

The fix is NOT to re-rank inside the training loop:

  * the in-loop eval env is built without jitter (`ablation_train.py:532-535`; the trainer has no
    --spawn_jitter argument at all), so its effective sample size is 1 -- ranking a better
    quantity on a degenerate distribution just moves the pathology;
  * a run makes ~333 selection decisions, so an in-loop argmax over a noisy metric is a
    max-over-many-comparisons bias by construction;
  * the cross-segment re-selection at `ablation_train.py:651-676` re-ranks resumed runs by max
    mean v5 return from `evaluations.npz`, and would silently undo any in-loop change.

So selection moves OUT of the loop, to here. Training is left byte-identical, `best_eval_model`
keeps being written (so the old and new choices are both recoverable and the change is
auditable), and this script picks the reported checkpoint afterwards.

WHAT IT RANKS ON
----------------
The scenario's own DESIGN predicate, as already computed by the canonical evaluator
`ablation_eval.py` -- this script shells out to it rather than reimplementing any success
definition:

    (completion_rate, headline_metric, mean_reward)   lexicographic, descending

`completion_rate` alone is not enough: on S4-S7 it is 0.0 for a camper and for a
three-of-four-gates racer alike, and a bare return tiebreak would then re-elect the camper.
The headline metric breaks that tie in favour of task progress, and v5 return is used only to
separate candidates that are indistinguishable on both.

PROTOCOL
--------
n>=50 episodes at spawn_jitter 0.1 -- the reporting protocol, not the degenerate one -- on a
SELECTION seed that must be disjoint from the reporting seed (900) and from the holdout seeds
used to confirm the audit (5000/7000). Selecting and reporting on the same episodes would make
the reported number a max-over-rungs statistic. The disjointness is asserted, not documented.

USAGE
-----
    python select_checkpoint.py --run_dir <run> --sim gpb --scenario S4 --algo ppo \
        --evaluator /path/to/ablation_eval.py [--reward_mode dnorm] [--gpb_fixed_target]

Writes `<run_dir>/selection.json` (every candidate, the rule version, the seed) and copies the
winner to `<run_dir>/selected_model.zip`. `ablation_eval.py` should then be pointed at
`selected_model.zip` and run at seed 900 exactly as before.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile, time

# v1 ranked S3 on the ungated track_success_rate, which is length-exposed (see RANK). v2 ranks
# the survival-gated rate and breaks gated-zero ties on survival before error. Every other
# scenario's tuple is unchanged from the post-2026-08-31 v1.
RULE_VERSION = "postselect-v2"

# Reporting seed (ablation_eval.py --seed default) and the audit holdout seeds. Selecting on any
# of these would contaminate the number the selection is supposed to feed.
FORBIDDEN_SEEDS = {900, 5000, 7000}
DEFAULT_SELECTION_SEED = 500

# Per-scenario ranking tuple, most significant first, all from ablation_eval.py's own record.
#
# The first draft of this ranked (completion_rate, headline, mean_reward) with headline ==
# completion_rate on S4/S6/S7. MEASURED on gpb_S4_ppo_s3: every one of 22 candidates scored
# completion_rate 0.0 -- the all-gates predicate is 0 for a camper AND for a policy that clears
# 2.8 gates of 4 -- so the tuple collapsed to mean return and the selector re-elected the very
# camper the campaign shipped. A ranking rule whose tiebreak is the same field as its primary key
# has no tiebreak.
#
# So each scenario gets: the design predicate, then a GRADED measure of task progress, then a
# continuous proximity measure, and only then return. `-` prefixes a field to be minimised.
RANK = {
    "S1": ["completion_rate", "reach_success_rate", "-mean_min_dist", "mean_reward"],
    "S2": ["completion_rate", "reach_success_rate", "-mean_min_dist", "mean_reward"],
    # S3: Track is a per-step MEAN over the steps an episode survived, so a policy that reaches
    # the reference and crashes at step 6 of 600 posts a near-zero error and 100% UNGATED Track.
    # Ranking on that (v1) selected exactly such a rung on gpb_S3_ppo_s4 (mean_ep_len 6.0,
    # ungated 46, gated 0.0). The gated rate leads; and when every candidate is gated-zero the
    # tie must fall to SURVIVAL, not to the ungated error, or the same pathology recurs one key
    # down. completion_rate is gated in ablation_eval.py for the same reason.
    "S3": ["track_success_rate_gated", "completion_rate", "frac_full_horizon",
           "-mean_track_err", "mean_reward"],
    "S4": ["completion_rate", "progress_mean", "progress_ge1_rate", "mean_reward"],
    "S5": ["completion_rate", "reach_success_rate", "-mean_min_dist", "mean_reward"],
    "S6": ["completion_rate", "progress_mean", "progress_ge1_rate", "mean_reward"],
    "S7": ["completion_rate", "progress_mean", "progress_ge1_rate", "mean_reward"],
    # S8's completion predicate and catch_success_rate are the SAME quantity, so mean hold time
    # is what actually separates a near-catch from a policy that never closes.
    "S8": ["completion_rate", "catch_success_rate", "mean_hold_s", "mean_reward"],
}
# The field quoted in log lines and stored as the run's headline number.
HEADLINE = {
    "S1": "reach_success_rate", "S2": "reach_success_rate",
    "S3": "track_success_rate_gated", "S4": "progress_mean",
    "S5": "reach_success_rate", "S6": "progress_mean",
    "S7": "progress_mean",      "S8": "catch_success_rate",
}


def evaluate(evaluator, py, sim, scenario, algo, ckpt, episodes, seed, jitter,
             reward_mode, gpb_fixed_target):
    """Run the canonical evaluator on one checkpoint and return its record."""
    fd, out = tempfile.mkstemp(suffix=".json"); os.close(fd)
    cmd = [py, evaluator, "--sim", sim, "--scenario", scenario, "--algo", algo,
           "--ckpt", ckpt, "--episodes", str(episodes), "--seed", str(seed),
           "--spawn_jitter", str(jitter), "--reward_mode", reward_mode, "--out", out]
    if gpb_fixed_target:
        cmd.append("--gpb_fixed_target")
    p = subprocess.run(cmd, capture_output=True, text=True)
    try:
        rec = json.load(open(out))
    except Exception:
        return {"error": f"evaluator produced no JSON (rc={p.returncode}): "
                         f"{(p.stderr or p.stdout)[-300:]}"}
    finally:
        try: os.unlink(out)
        except OSError: pass
    return rec


def candidate_row(tag, ckpt, rec, scenario):
    """One candidate's row: the ranked fields at top level (so selection.json reads at a
    glance) AND the whole evaluator payload under `record`. v1 kept only the ranked fields,
    which meant a rule change (S3 gated Track) could not be applied to an existing
    selection.json offline -- no gated rate, no episode length -- and cost a full
    re-evaluation. Storing the payload makes the next rule change a re-rank."""
    row = {"tag": tag, "ckpt": ckpt}
    for f in set(RANK[scenario]) | {"completion_rate", "mean_reward", "mean_min_dist",
                                    "collision_rate", "progress_n_targets"}:
        f = f[1:] if f.startswith("-") else f
        row[f] = rec.get(f)
    row["record"] = dict(rec)
    return row


def rank_key(row, scenario):
    """Descending lexicographic order over RANK[scenario]. A missing field ranks WORST, never
    zero -- a candidate the evaluator could not measure must not outrank one it could."""
    key = []
    for f in RANK[scenario]:
        neg = f.startswith("-")
        v = row.get(f[1:] if neg else f)
        if v is None:
            key.append(float("-inf"))
        else:
            key.append(-float(v) if neg else float(v))
    return tuple(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--sim", required=True, choices=["gpb", "fm", "cf", "pas"])
    ap.add_argument("--scenario", required=True, choices=list(RANK))
    ap.add_argument("--algo", required=True, choices=["ppo", "td3"])
    ap.add_argument("--evaluator", required=True, help="path to ablation_eval.py")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--spawn_jitter", type=float, default=0.1)
    ap.add_argument("--selection_seed", type=int, default=DEFAULT_SELECTION_SEED)
    ap.add_argument("--reward_mode", default="dnorm", choices=["dnorm", "absclip"])
    ap.add_argument("--gpb_fixed_target", action="store_true")
    ap.add_argument("--dry_run", action="store_true",
                    help="score and write selection.json but do not copy selected_model.zip")
    ap.add_argument("--out_dir", default=None,
                    help="write selection.json / selected_model.zip HERE instead of into the run "
                         "dir. The run trees are the canonical campaign record; a sensitivity "
                         "analysis must not deposit files in them. Outputs are named by run.")
    a = ap.parse_args()

    if a.selection_seed in FORBIDDEN_SEEDS:
        sys.exit(f"REFUSING: seed {a.selection_seed} is a reporting or audit-holdout seed "
                 f"({sorted(FORBIDDEN_SEEDS)}). Selecting and reporting on the same episodes "
                 f"would make the reported value a max-over-checkpoints statistic.")
    if a.episodes < 20:
        sys.exit(f"REFUSING: --episodes {a.episodes} is too few to rank ~21 candidates; "
                 f"the argmax would be dominated by episode noise. Use >= 20 (50 recommended).")
    if a.spawn_jitter <= 0.0:
        sys.exit("REFUSING: --spawn_jitter 0.0 reproduces the degenerate campaign eval "
                 "(std_reward == 0.0, effective sample size 1). Select under the protocol "
                 "the run will be reported at.")

    rd = a.run_dir
    rungs = sorted(glob.glob(os.path.join(rd, "ckpt", "rl_*_steps.zip")),
                   key=lambda p: int(re.search(r"rl_(\d+)_steps", p).group(1)))
    cands = []
    legacy = os.path.join(rd, "best_eval_model", "best_model.zip")
    if os.path.exists(legacy):
        cands.append(("best_eval_model", legacy))
    final = os.path.join(rd, "final_model.zip")
    if os.path.exists(final):
        cands.append(("final_model", final))
    cands += [(re.search(r"rl_(\d+)_steps", p).group(1), p) for p in rungs]
    if not cands:
        sys.exit(f"no candidates under {rd} -- neither a ladder, a best_eval_model nor a "
                 f"final_model. Nothing to select from.")

    print(f"# select_checkpoint {RULE_VERSION}: {len(cands)} candidates, {a.episodes} ep "
          f"@ jitter {a.spawn_jitter}, seed {a.selection_seed}", flush=True)
    rows = []
    for tag, ck in cands:
        t0 = time.time()
        rec = evaluate(a.evaluator, a.python, a.sim, a.scenario, a.algo, ck, a.episodes,
                       a.selection_seed, a.spawn_jitter, a.reward_mode, a.gpb_fixed_target)
        if "error" in rec:
            # An errored candidate is NOT a zero-scoring candidate. Recording it as 0.0 would
            # silently drop a possibly-winning checkpoint and manufacture a confident result
            # out of a broken environment.
            print(f"{tag:>16}  ERROR {rec['error']}", flush=True)
            rows.append({"tag": tag, "ckpt": ck, "error": rec["error"]})
            continue
        row = candidate_row(tag, ck, rec, a.scenario)
        rows.append(row)
        print(f"{tag:>16}  compl={row['completion_rate']}  "
              f"{HEADLINE[a.scenario]}={row.get(HEADLINE[a.scenario])}  "
              f"ret={row['mean_reward']:.1f}  ({time.time()-t0:.0f}s)", flush=True)

    scored = [r for r in rows if "error" not in r]
    n_err = len(rows) - len(scored)
    if not scored:
        sys.exit("REFUSING to select: every candidate errored. This is an environment failure, "
                 "not a policy result -- fix the venv/env before trusting any output here.")
    if n_err:
        print(f"WARNING: {n_err} of {len(rows)} candidates errored and were excluded from "
              f"ranking; the winner below is the best of what could be scored.", flush=True)

    winner = max(scored, key=lambda r: rank_key(r, a.scenario))
    legacy_row = next((r for r in scored if r["tag"] == "best_eval_model"), None)
    changed = legacy_row is not None and winner["tag"] != "best_eval_model"

    out = {"rule_version": RULE_VERSION, "run_dir": rd, "sim": a.sim, "scenario": a.scenario,
           "algo": a.algo, "rank": RANK[a.scenario],
           "episodes": a.episodes, "spawn_jitter": a.spawn_jitter,
           "selection_seed": a.selection_seed, "reward_mode": a.reward_mode,
           "gpb_fixed_target": a.gpb_fixed_target, "n_candidates": len(rows),
           "n_errored": n_err, "selected": winner["tag"], "selected_ckpt": winner["ckpt"],
           "legacy_best_eval_model": legacy_row, "differs_from_legacy": changed,
           "candidates": rows}
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        stem = os.path.basename(os.path.normpath(rd))
        sel_json = os.path.join(a.out_dir, f"{stem}_selection.json")
        sel_ckpt = os.path.join(a.out_dir, f"{stem}_selected_model.zip")
    else:
        sel_json = os.path.join(rd, "selection.json")
        sel_ckpt = os.path.join(rd, "selected_model.zip")
    out["selection_json"] = sel_json
    out["selected_model"] = None if a.dry_run else sel_ckpt
    json.dump(out, open(sel_json, "w"), indent=2)

    if not a.dry_run:
        shutil.copy2(winner["ckpt"], sel_ckpt)
    print(f"\n## selected {winner['tag']}  "
          f"(differs from EvalCallback's choice: {changed})", flush=True)
    if changed:
        _h = HEADLINE[a.scenario]
        print(f"   legacy  compl={legacy_row['completion_rate']} {_h}="
              f"{legacy_row.get(_h)} ret={legacy_row['mean_reward']:.1f}", flush=True)
        print(f"   chosen  compl={winner['completion_rate']} {_h}="
              f"{winner.get(_h)} ret={winner['mean_reward']:.1f}", flush=True)


if __name__ == "__main__":
    main()
