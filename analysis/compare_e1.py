#!/usr/bin/env python3
"""E1 comparators. Stdlib only; sibling of probes/compare_rescore.py (whose md5 is pinned by the finished re-score
launchers, so it is not edited).

compare_gate(old, new, il=False, expect_sha=None)
    The seed-900 gate: does the new payload reproduce EVERY field of the stored one? Rules, all pre-registered in PREREG.md:
      * numbers, strings, nested dicts and lists must be exactly equal, with host paths normalised (/<home-B>/ and
        /<home-A>/ -> ~/, and a staged copy ~/uav_e1/ckpt/<host>/ -> ~/) so a copy on another host compares equal;
      * wall_s and train_meta_restamp are not compared (timing; keys added after scoring), `scorer` is checked by its
        sha256 (the stored one if there is one, and the pinned one if expect_sha is given);
      * keys the new payload adds are allowed and listed by new_keys();
      * IsaacLab rows (il=True) differ only in this: a float whose key is not a rate may differ by 1e-6 relative
        (S8's return differs at 1e-7 across runs); rates, counts and flags stay exact. A row that fails only on that tolerance
        is reported by il_report() (rates equal? how large is the float difference?), which is the card effect.
compare_seed(new, gate_new, metric, seed=901)
    The redraw sanity check (any eval seed other than 900; 901 and 902 are used) against the same row's seed-900 re-run: eval_seed is 901, the key set and the provenance
    (strings, booleans, contract, configuration numbers) are those of the gate run, the scorer sha is the same, and the
    headline metric is present. The outcome fields are free: they are the point of the redraw.
Both return a list of defects; an empty list is a pass.
"""
import re

IGNORE = {"wall_s", "scorer", "train_meta_restamp"}
EXACT_KEYS = {"n", "episodes", "eval_seed", "spawn_jitter"}
CONFIG_KEYS = {"n", "episodes", "spawn_jitter", "ctrl_dt", "step_dt", "max_ep_steps", "track_horizon_steps",
               "reach_thresh", "num_envs"}
REL_TOL = 1e-6


def norm(v):
    if isinstance(v, str):
        v = re.sub(r"/home/(?:ai|user)/", "~/", v)
        v = re.sub(r"~/uav_e1/ckpt/[^/]+/", "~/", v)
        return v.replace("~/source/uav/", "~/uav/")        # host_A's ~/uav is a symlink to ~/source/uav (pilot, 2026-10-09)
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [norm(x) for x in v]
    return v


def exact_key(k):
    return k in EXACT_KEYS or "rate" in k or "success" in k


def equal(key, a, b, il):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(k, a[k], b[k], il) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(key, x, y, il) for x, y in zip(a, b))
    if il and isinstance(a, float) and isinstance(b, float) and not exact_key(key):
        return abs(a - b) <= REL_TOL * max(1.0, abs(a))
    return a == b and type(a) is type(b) or (isinstance(a, (int, float)) and isinstance(b, (int, float))
                                              and not isinstance(a, bool) and not isinstance(b, bool) and a == b)


def scorer_sha(p):
    s = p.get("scorer")
    return s.get("sha256") if isinstance(s, dict) else None


def il_report(old, new):
    """For an IsaacLab gate: are all rate, count and flag fields exactly equal, and how large is the card effect on the floats?
    (A different card changes floats at 1e-7 to 1e-2 relative; the pre-registered rule reports it, it does not hide it.)"""
    rates_equal, n, worst = True, 0, 0.0
    for k, v in old.items():
        if k in IGNORE or k not in new:
            continue
        a, b = norm(v), norm(new[k])
        if exact_key(k) and a != b:
            rates_equal = False
        elif isinstance(a, float) and isinstance(b, float) and a != b and not exact_key(k):
            n += 1
            worst = max(worst, abs(a - b) / max(1.0, abs(a)))
    return {"rates_equal": rates_equal, "n_float_diff": n, "max_rel_float": worst}


def provenance_only(old, new, il=False):
    """True iff the gate fails ONLY because the contract stamp differs: contract_hash and the per-module sha256s changed, while
    every other field, every other contract field (protocol, uav_root, band, data_files and their count, runtime_overrides) and
    the SET of modules are equal. (The stamp hashes every scenario module,
    including ones a row never runs, so a later fix to another scenario's module changes it without touching the rollout;
    found in the full gate900 of 2026-10-10, amendment C.) A numeric difference anywhere makes this False."""
    if "error" in new:
        return False
    bad = compare_gate(old, new, il=il)
    if not bad or any(not d.startswith("contract:") for d in bad):
        return False
    o, n = old.get("contract"), new.get("contract")
    if not isinstance(o, dict) or not isinstance(n, dict) or set(o) != set(n):
        return False
    o, n = norm(o), norm(n)
    for k in o:
        if k == "contract_hash":
            continue
        if k == "modules":
            if not (isinstance(o[k], dict) and isinstance(n[k], dict) and set(o[k]) == set(n[k])):
                return False
        elif o[k] != n[k]:
            return False
    return True


def contract_changes(old, new):
    """What changed in the stamp: both contract hashes and the modules whose sha256 differs (sorted)."""
    o, n = old.get("contract") or {}, new.get("contract") or {}
    om, nm = o.get("modules") or {}, n.get("modules") or {}
    return {"stored_hash": o.get("contract_hash"), "new_hash": n.get("contract_hash"),
            "changed_modules": sorted(k for k in om if k in nm and om[k] != nm[k])}


def new_keys(old, new):
    return sorted(set(new) - set(old) - IGNORE)


def compare_gate(old, new, il=False, expect_sha=None):
    if "error" in new:
        return [f"new payload carries error: {new['error']}"]
    bad = []
    rs = old.get("train_meta_restamp") or {}
    restamped = set(rs.get("added") or []) | set(rs.get("filled_null") or [])
    for k, v in old.items():
        if k in IGNORE or (k in restamped and k not in new):
            continue
        if k not in new:
            bad.append(f"key {k} missing from the re-run")
        elif not equal(k, norm(v), norm(new[k]), il):
            bad.append(f"{k}: stored {str(norm(v))[:60]} != new {str(norm(new[k]))[:60]}")
    old_sha, new_sha = scorer_sha(old), scorer_sha(new)
    if old_sha is not None and new_sha != old_sha:
        bad.append(f"scorer sha256 {str(new_sha)[:16]} != stored {old_sha[:16]}")
    if expect_sha is not None and new_sha is not None and new_sha != expect_sha:
        bad.append(f"scorer sha256 {new_sha[:16]} != pinned {expect_sha[:16]}")
    return bad


def compare_seed(new, gate, metric, seed=901):
    if "error" in new:
        return [f"seed payload carries error: {new['error']}"]
    bad = []
    if seed == 900:
        return ["seed 900 is the gate, not a redraw"]
    if new.get("eval_seed") != seed:
        bad.append(f"eval_seed {new.get('eval_seed')}, want {seed}")
    for k, v in gate.items():
        if k in IGNORE:
            continue
        if k not in new:
            bad.append(f"key {k} missing from the seed run")
            continue
        a, b = norm(v), norm(new[k])
        numeric = isinstance(a, (int, float)) and not isinstance(a, bool)
        if numeric:
            if (k in CONFIG_KEYS or k.startswith("train_")) and a != b:
                bad.append(f"{k}: gate {a} != seed {b}")
        elif isinstance(a, list):
            continue
        elif isinstance(a, dict) and a and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a.values()):
            continue                      # a dict of counts (termination_reasons) is an outcome and changes with the eval seed
        elif a != b:
            bad.append(f"{k}: gate {str(a)[:60]} != seed {str(b)[:60]}")
    if new.get(metric) is None:
        bad.append(f"headline {metric} is null or absent")
    g, s = scorer_sha(gate), scorer_sha(new)
    if g is not None and s != g:
        bad.append(f"scorer sha256 {str(s)[:16]} != gate run {g[:16]}")
    return bad
