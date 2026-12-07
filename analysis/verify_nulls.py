#!/usr/bin/env python3
"""Accept or refuse the Stage 12 null set (nulls_v6.sh). Run where the payloads were pulled:

    .venv/bin/python analysis/verify_nulls.py [--no-harm467] <dir>

<dir> holds {main,harm467,anchor}/{zero,random}/<sim>_<sc>.json and il_{main,harm467}/{zero,random}/il_<sc>.json.
Every payload must exist and be non-hollow; carry the reporting protocol (100 episodes, eval seed 900, jitter 0.1,
uav_root .../uav_v6); name its baseline and load no checkpoint; score its set's objective (main: course on S4/S6/S7,
absclip on S8 and on cf/fm/il S3, dnorm otherwise; harm467: dnorm) with the exact course constants where the
objective is course; carry a plant hash fold_v3._hash_ok allows; record its random-action seed (CPU random);
for IsaacLab, name the intended env-locator run and (S6) num_obstacles 15.
Anchors: the two CPU anchors must equal the earlier 100-episode nulls in analysis/inputs/nulls/ on every shared
field; the IsaacLab main zero payloads on S1/S2/S3/S5/S8 must match the earlier IsaacLab nulls on the headline
(their return differences are printed, not gated: those were scored on another card).
Exit 1 on any defect.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.exists(os.path.join(ROOT, ".git")):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import fold_v3  # noqa: E402

OLD_NULLS = os.path.join(ROOT, "analysis", "inputs", "nulls")
SIMS, SCEN, POLS = ("gpb", "cf", "fm", "il"), tuple(f"S{i}" for i in range(1, 9)), ("zero", "random")
COURSE_SC = ("S4", "S6", "S7")
COURSE_PARAMS = {"K_P": 80.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 800.0}
HEAD = {"S3": "track_success_rate_gated", "S8": "catch_success_rate"}
ANCHORS = (("gpb", "S5"), ("cf", "S5"))
IL_ANCHOR_SC = ("S1", "S2", "S3", "S5", "S8")
VOLATILE = {"scorer", "wall_s", "random_action_seed"}


def objective(set_, sim, sc):
    if set_ in ("harm467", "anchor"):
        return "dnorm"
    if sc in COURSE_SC:
        return "course"
    if sc == "S8" or (sc == "S3" and sim != "gpb"):
        return "absclip"
    return "dnorm"


def path(d, set_, sim, sc, pol):
    return os.path.join(d, f"il_{set_}" if sim == "il" else set_, pol, f"{sim}_{sc}.json")


def headline(set_, sim, sc):
    if set_ == "main" and sc == "S7" and sim != "il":
        return "completion_rate_nocontact"
    if set_ == "main" and sc in COURSE_SC:
        return "completion_rate"
    return HEAD.get(sc, "reach_success_rate")


def locator(set_, sc):
    if set_ == "main" and sc in COURSE_SC:
        return f"/course_arm/arm_td3/il_{sc}_td3_s1/final_model.zip"
    return f"/v6_il_ppo128/il_{sc}_ppo_s1/final_model.zip"


def check(d, set_, sim, sc, pol):
    p = path(d, set_, sim, sc, pol)
    if not os.path.exists(p):
        return None, ["missing"]
    r = json.load(open(p))
    if "error" in r:
        return r, [f"error: {r['error']!r}"]
    bad = []
    if r.get("baseline") != pol:
        bad.append(f"baseline {r.get('baseline')!r}")
    if r.get("ckpt") not in (None, ""):
        bad.append(f"ckpt {r.get('ckpt')!r}: a null loads no checkpoint")
    for k, want in (("episodes", 100), ("eval_seed", 900), ("spawn_jitter", 0.1), ("sim", sim), ("scenario", sc)):
        if r.get(k) != want:
            bad.append(f"{k} {r.get(k)!r} != {want!r}")
    if not str(r.get("uav_root", "")).rstrip("/").endswith("uav_v6"):
        bad.append(f"uav_root {r.get('uav_root')!r}")
    obj = objective(set_, sim, sc)
    rm = r.get("reward_mode") or (r.get("train_reward_mode") if sim == "il" else None)
    if rm != obj:
        bad.append(f"objective {rm!r} != {obj!r}")
    if obj == "course" and r.get("course_params") != COURSE_PARAMS:
        bad.append(f"course_params {r.get('course_params')!r} != {COURSE_PARAMS}")
    h = (r.get("contract") or {}).get("contract_hash", "")
    algo = r.get("algo") or r.get("train_algo") or "ppo"
    ok, why = fold_v3._hash_ok(sim, sc, algo, h)
    if not ok:
        bad.append(why)
    if sim != "il" and pol == "random" and r.get("random_action_seed") != 900:
        bad.append("random policy without a recorded action seed")
    if sim == "il":
        if not str(r.get("baseline_env_from") or "").endswith(locator(set_, sc)):
            bad.append(f"baseline_env_from {r.get('baseline_env_from')!r}, want ...{locator(set_, sc)}")
        if sc == "S6" and r.get("env_overrides") != {"num_obstacles": 15}:
            bad.append(f"env_overrides {r.get('env_overrides')!r}, want num_obstacles 15")
    m = headline(set_, sim, sc)
    if r.get(m) is None:
        bad.append(f"no {m}")
    return r, bad


def anchors(d):
    bad, notes = [], []
    for sim, sc in ANCHORS:
        p, q = path(d, "anchor", sim, sc, "zero"), os.path.join(OLD_NULLS, f"{sim}_{sc}_null_baseline_probe.json")
        if not os.path.exists(p):
            bad.append(f"anchor {sim}_{sc}: missing")
            continue
        new, old = json.load(open(p)), json.load(open(q))
        diffs = [k for k in sorted(set(new) & set(old) - VOLATILE) if new[k] != old[k]]
        if "error" in new or diffs:
            bad.append(f"anchor {sim}_{sc}: differs from the earlier null on {diffs or ['error']}")
        else:
            notes.append(f"anchor {sim}_{sc}: {len(set(new) & set(old) - VOLATILE)} shared fields bit-equal "
                         f"(return {new.get('mean_reward')})")
    for sc in IL_ANCHOR_SC:
        p, q = path(d, "main", "il", sc, "zero"), os.path.join(OLD_NULLS, f"il_{sc}_null_baseline_probe.json")
        if not (os.path.exists(p) and os.path.exists(q)):
            bad.append(f"IL anchor {sc}: missing")
            continue
        new, old = json.load(open(p)), json.load(open(q))
        m = HEAD.get(sc, "reach_success_rate")
        if new.get(m) != old.get(m):
            bad.append(f"IL anchor {sc}: {m} {new.get(m)} != earlier {old.get(m)}")
        else:
            notes.append(f"IL anchor {sc}: {m} {new.get(m)} = earlier; return {new.get('mean_reward')} vs "
                         f"{old.get('mean_reward')} (not gated)")
    return bad, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-harm467", action="store_true", help="the PI declined the harmonized S4/S6/S7 nulls")
    ap.add_argument("dir")
    a = ap.parse_args(argv)
    jobs = [("main", sim, sc, pol) for pol in POLS for sim in SIMS for sc in SCEN]
    if not a.no_harm467:
        jobs += [("harm467", sim, sc, pol) for pol in POLS for sim in SIMS for sc in COURSE_SC]
    n_bad, rows = 0, []
    for j in jobs:
        r, bad = check(a.dir, *j)
        if bad:
            n_bad += 1
            print(f"BAD  {j[0]:7} {j[3]:6} {j[1]}_{j[2]}: " + "; ".join(bad))
        else:
            m = headline(j[0], j[1], j[2])
            rows.append(f"OK   {j[0]:7} {j[3]:6} {j[1]}_{j[2]}: {m} {r[m]}  return {r.get('mean_reward')}")
    abad, notes = anchors(a.dir)
    for b in abad:
        print("BAD  " + b)
    print("\n".join(rows + notes))
    n_bad += len(abad)
    print(f"nulls: {len(rows)} accepted, {n_bad} refused, of {len(jobs)} + anchors")
    return 0 if n_bad == 0 and len(rows) == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
