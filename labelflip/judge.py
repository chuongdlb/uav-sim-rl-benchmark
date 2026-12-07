#!/usr/bin/env python3
"""judge.py: the PREREG.md rule, applied to the scored payloads of an arm. No judgement is left to the reader.

  judge.py --fm-dir DIR --pas-dir DIR [--pas-dir DIR2 ...] [--out report.md]
DIR is a run tree: eval_final/ and eval_best/ with one payload per seed (<stack>_S3_ppo_<arm>_s<seed>.json) and runs/<run>/meta.json. The pas seeds may sit in several trees.
Before a number is read every run is checked (G3 and the scoring contract); a run that fails a check refuses the verdict (exit 3), except "label not exercised" (< 100 relabelled episodes),
which is reported per run and does not stand as a null. Comparators are the matrix rows (PREREG): fm 0x5, pas 100x5.
Decision rule: exact two-sided permutation test of the difference of the two five-seed means over C(10,5)=252 splits; detected iff p < 0.05 AND |difference| >= 10 points,
and in the stated direction (fm up, pas down). The decision uses final_model; best_eval_model is reported beside it.
"""
import argparse
import glob
import itertools
import json
import os
import sys

COMP = {"fm": [0.0] * 5, "pas": [100.0] * 5}
DIRECTION = {"fm": +1, "pas": -1}
HASH = {"fm": "4bf95cdde2d7cdc5", "pas": "87857e048e1c204f"}        # the contract hash of the comparator rows (per_seed.csv)
FLAG = {"fm": "kill_as_truncation", "pas": "kill_as_termination"}
METRIC = "track_success_rate_gated"
SURV = ["mean_ep_len", "median_ep_len", "frac_full_horizon", "terminated_rate"]


def perm_p(a, b):
    """Exact two-sided permutation p of |mean(a)-mean(b)| over all splits of the pooled values into groups of len(a), len(b)."""
    pool = list(a) + list(b)
    n, k = len(pool), len(a)
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    hit = tot = 0
    for idx in itertools.combinations(range(n), k):
        g = [pool[i] for i in idx]
        h = [pool[i] for i in range(n) if i not in idx]
        d = abs(sum(g) / len(g) - sum(h) / len(h))
        tot += 1
        hit += d >= obs - 1e-12
    return hit / tot


def decide(stack, values):
    comp = COMP[stack]
    diff = sum(values) / len(values) - sum(comp) / len(comp)
    p = perm_p(values, comp)
    det = p < 0.05 and abs(diff) >= 10 and diff * DIRECTION[stack] > 0
    moved = sum(1 for v in values if (v >= 50 if stack == "fm" else v < 50))        # attained (PREREG): fm a seed at or above 50 where the comparator has none; pas a seed below 50 where the comparator is all at 100
    return dict(values=values, comparator=comp, diff=diff, p=p, detected=bool(det), flipped_seeds_ge50=moved, attained_any_ge50=moved > 0)


def read(dirs, which, stack):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, f"eval_{which}", f"{stack}_S3_ppo_*_s*.json"))):
            s = int(os.path.basename(f).rsplit("_s", 1)[1].split(".")[0])
            if s in out:
                raise SystemExit(f"seed {s} of {stack} {which} in two trees")
            pay = json.load(open(f))
            pay["_run_dir"] = os.path.join(d, "runs", os.path.basename(f)[:-5])
            out[s] = pay
    return out


def run_problems(stack, which, pay):
    """The scoring contract and G3 of one run. -> (problems, not_exercised)"""
    bad, ne = [], False
    rd = pay["_run_dir"]
    try:
        meta = json.load(open(os.path.join(rd, "meta.json")))
    except (OSError, ValueError):
        return [f"no readable meta.json in {rd}"], False
    for k, want in (("timesteps", 5_000_000), ("reward_mode", "absclip"), ("spawn_jitter", 0.1), ("n_envs", 4)):
        if meta.get(k) != want:
            bad.append(f"meta {k} {meta.get(k)!r} is not {want!r}")
    ls = meta.get("label_switch") or {}
    live = ls.get("live") or {}
    if ls.get("requested") != {FLAG[stack]: True}:
        bad.append("label_switch.requested is not the arm's flag")
    if ls.get("errors"):
        bad.append(f"label_switch.errors {ls['errors']}")
    tf = live.get("train_flag") or []
    if len(tf) != 4 or not all(tf):
        bad.append(f"flag not True on all four training envs: {tf}")
    if int(live.get("train_n_kill_relabelled", 0)) < 100:
        ne = True
    pay["_relabelled"] = int(live.get("train_n_kill_relabelled", 0))
    try:
        pay["_host"] = json.load(open(os.path.join(rd, "lf_host.json"))).get("host")
    except (OSError, ValueError):
        pay["_host"] = None
    for k, want in (("eval_seed", 900), ("episodes", 100), ("spawn_jitter", 0.1)):
        if pay.get(k) != want:
            bad.append(f"payload {k} {pay.get(k)!r} is not {want!r}")
    if not str((pay.get("scorer") or {}).get("sha256", "")).startswith("0d322bb6"):
        bad.append("payload scorer is not 0d322bb6")
    want_ck = "final_model.zip" if which == "final" else "best_eval_model/best_model.zip"
    if not str(pay.get("ckpt", "")).replace("\\", "/").endswith(os.path.basename(rd) + "/" + want_ck):
        bad.append(f"payload ckpt {pay.get('ckpt')!r} is not the run's own {want_ck}")
    if (pay.get("contract") or {}).get("contract_hash") != HASH[stack]:
        bad.append(f"payload contract hash {(pay.get('contract') or {}).get('contract_hash')!r} is not the comparator's {HASH[stack]}")
    return bad, ne


def reading(fm_det, pas_det):
    return {(True, True): "the label explains the S3 PPO order in both directions: the order follows the kill label, not the stacks",
            (True, False): "the label is sufficient to lift a terminating stack (fm), but pas tracks with either label: the order is partly the label; no claim about gym-pybullet and IsaacLab (not run)",
            (False, True): "the label can break a tracking stack, but is not what holds fm at 0: fm's zero has another cause; the order is partly the label",
            (False, False): "the order is not attributed to the label; the budget reading (15 M, gym-pybullet) stands for what it covers"}[(fm_det, pas_det)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fm-dir", required=True)
    ap.add_argument("--pas-dir", required=True, action="append")
    ap.add_argument("--fm-go", action="append", default=[], help="GO.json of the fm tree (prints the PREREG sha it was launched under)")
    ap.add_argument("--pas-go", action="append", default=[], help="GO.json of each pas tree")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rep, lines, refuse, not_ex = {}, ["# label-flip readout (judge.py; the rule is PREREG.md)\n"], [], []
    per_seed = {}
    for stack, d in (("fm", [a.fm_dir]), ("pas", a.pas_dir)):
        for which in ("final", "best"):
            pay = read(d, which, stack)
            for s_, p_ in sorted(pay.items()):
                bad, ne = run_problems(stack, which, p_)
                refuse += [f"{stack} {which} s{s_}: {b}" for b in bad]
                if ne and which == "final":
                    not_ex.append((stack, s_))
                if which == "final":
                    per_seed.setdefault(stack, {})[s_] = (p_.get("_host"), p_.get("_relabelled"))
            if sorted(pay) != [1, 2, 3, 4, 5] or any(METRIC not in v for v in pay.values()):
                print(f"{stack} {which}: seeds {sorted(pay)} (need 1-5 with {METRIC}); no verdict")
                return 2
            vals = [float(pay[s][METRIC]) for s in sorted(pay)]
            r = decide(stack, vals)
            r["survival"] = {s: {k: pay[s].get(k) for k in SURV} for s in sorted(pay)}
            rep[(stack, which)] = r
            lines.append(f"- **{stack} {which}**: seeds {vals}, comparator {COMP[stack][0]:.0f}x5, diff {r['diff']:+.1f}, p {r['p']:.4f}, detected **{r['detected']}**, seeds attained (fm >= 50, pas < 50) {r['flipped_seeds_ge50']}/5")
    if refuse:
        print("REFUSED, no verdict:\n  " + "\n  ".join(refuse))
        return 3
    status = {}
    for stack in ("fm", "pas"):
        flagged = sorted(s_ for st, s_ in not_ex if st == stack)
        det = rep[(stack, "final")]["detected"]
        if not flagged:
            status[stack] = "detected" if det else "not detected"
        elif det:
            vals = rep[(stack, "final")]["values"]
            moved = [i + 1 for i, v in enumerate(vals) if (v >= 50 if stack == "fm" else v < 50)]
            status[stack] = f"detected (seed(s) {flagged} had < 100 relabelled episodes; the flagged seed(s) {'ARE' if set(flagged) & set(moved) else 'are not'} among the moved seeds {moved})"
        else:
            status[stack] = f"not readable: label not exercised (seed(s) {flagged} had < 100 relabelled episodes; no null is read)"
    lines.append("\n**Per run (final): host, relabelled episodes**")
    for stack in ("fm", "pas"):
        lines.append(f"- {stack}: " + ", ".join(f"s{k} {h or '?'} {n}" for k, (h, n) in sorted(per_seed[stack].items())))
    for lab, g in (("fm", a.fm_go), ("pas", a.pas_go)):
        for path in g:
            try:
                lines.append(f"- {lab} launched under PREREG {json.load(open(path))['kit']['PREREG.md'][:8]} ({path})")
            except (OSError, ValueError, KeyError):
                lines.append(f"- {lab} GO file {path} unreadable")
    lines.append("\n**Arm status (final rule):** " + "; ".join(f"{k}: {v}" for k, v in status.items()))
    readable = all(not v.startswith("not readable") for v in status.values())
    if readable:
        txt = "\n".join(lines) + f"\n\n**Reading (final rule decides):** {reading(rep[('fm','final')]['detected'], rep[('pas','final')]['detected'])}\n"
    else:
        txt = "\n".join(lines) + "\n\n**Reading: none. An arm is not readable (label not exercised); no row of the reading table is printed.**\n"
    if rep[("fm", "final")]["detected"] != rep[("fm", "best")]["detected"] or rep[("pas", "final")]["detected"] != rep[("pas", "best")]["detected"]:
        txt += "\nNote: the best-checkpoint rule reads differently from the final rule for at least one arm (reported, not decisive).\n"
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)
        json.dump({f"{k[0]}_{k[1]}": v for k, v in rep.items()}, open(a.out + ".json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
