#!/usr/bin/env python3
"""emit_r93_tables.py: two supplementary tables of r93 (the PI 2026-11-18).

ROWD     IsaacLab PPO, shared recipe, seeds 1-10, headline at 5 M and at 10 M, S1-S3, S5, S7, S8 (ROWD_SCEN), paired exact sign-flip test, detected iff
         p < 0.05 and |mean difference| >= 10. S1, S2, S5, S7, S8 read resultsV4/arms/il_rowD_10m/per_seed.csv (ckpt_rule rl_5M, final_model); its
         S4 and S6 rows (K_P 20 / F 30) were moved to archive/resultsV4-invalidated/il_rowD_10m_S4_S6/ on 2026-12-01 and are not read;
         S3 reads resultsV4/arms/s3_budget/per_seed.csv (IsaacLab rows, ckpt_rule rl_5M and rl_10M, the same 20 M runs).
PASDRAG  ProjectAirSim drag pre-check: analysis/inputs/campaign/pas_drag_tree/pas_drag_precheck/pas_drag_gate2.json (kit, branch pas-drag).

A cell is REFUSED (nothing written) unless ten seeds are present, eval_seed 900, episodes 100, jitter 0.1, and for PASDRAG the gate json has
three flights, no early end, a base-against-base floor of at most 0.01 m, and trains == (max(dash, turn) > 0.1).

    emit_r93_tables.py            print both blocks
    emit_r93_tables.py --check    exit 1 if a block in supplementary.tex differs from a rebuild
    emit_r93_tables.py --paste    write both blocks
Blocks: %% V6_ROWD_BEGIN ... END (stab:rowd), %% V6_PASDRAG_BEGIN ... END (stab:pasdrag).
"""
import argparse, csv, itertools, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def repo_root(d=HERE):
    d = os.path.abspath(d)
    while not os.path.exists(os.path.join(d, ".git")):
        u = os.path.dirname(d)
        if u == d:
            raise RuntimeError("no .git")
        d = u
    return d


ROOT = repo_root()
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
CAMPAIGN = os.environ.get("CAMPAIGN", "/<repo>/analysis/inputs/campaign")
GATE = "pas_drag_tree/pas_drag_precheck/pas_drag_gate2.json"
SCEN = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
# r16 (the PI 2026-12-01, reviewer resultsV4 audit (a)): the S4/S6 rows of il_rowD_10m were trained with K_P 20 / F 30, not the protocol's 80 / 800; invalid, not printed
ROWD_SCEN = ("S1", "S2", "S3", "S5", "S7", "S8")
METRIC = {"S1": "reach_success_rate", "S2": "reach_success_rate", "S3": "track_success_rate_gated", "S4": "completion_rate",
          "S5": "task_completion_rate", "S6": "completion_rate", "S7": "task_completion_rate", "S8": "task_completion_rate"}
BLOCKS = {"rowd": ("%% V6_ROWD_BEGIN", "%% V6_ROWD_END"), "pasdrag": ("%% V6_PASDRAG_BEGIN", "%% V6_PASDRAG_END")}


class Refuse(Exception):
    pass


def sign_flip(d):
    n = len(d)
    obs = abs(sum(d))
    hit = sum(abs(sum(s * x for s, x in zip(sg, d))) >= obs - 1e-9 for sg in itertools.product((1, -1), repeat=n))
    return hit / 2 ** n


def load(arm, ckpt_ok, scen, sim=None):
    p = os.path.join(ROOT, "resultsV4", "arms", arm, "per_seed.csv")
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["scenario"] != scen or (sim and r["sim"] != sim) or r["algo"] != "ppo" or r["ckpt_rule"] not in ckpt_ok:
                continue
            if (r["eval_seed"], r["episodes"], r["spawn_jitter"]) != ("900", "100", "0.1") or r["metric"] != METRIC[scen]:
                raise Refuse(f"{arm} {scen} seed {r['seed']}: protocol fields")
            out.setdefault(ckpt_ok[r["ckpt_rule"]], {})[int(r["seed"])] = float(r["value"])
    return out


def build():
    rows = []
    for s in ROWD_SCEN:
        if s == "S3":
            g = load("s3_budget", {"rl_5M": "a", "rl_10M": "b"}, s, "il")
        else:
            g = load("il_rowD_10m", {"rl_5M": "a", "final_model": "b"}, s)
        a, b = g.get("a", {}), g.get("b", {})
        if sorted(a) != list(range(1, 11)) or sorted(b) != list(range(1, 11)):
            raise Refuse(f"{s}: need seeds 1-10 at both budgets, have {sorted(a)} / {sorted(b)}")
        d = [b[k] - a[k] for k in range(1, 11)]
        ma, mb = sum(a.values()) / 10, sum(b.values()) / 10
        p = sign_flip(d)
        rows.append(dict(scen=s, m5=ma, m10=mb, diff=mb - ma, p=p, det=bool(p < 0.05 and abs(mb - ma) >= 10 - 1e-9)))
    g = json.load(open(os.path.join(CAMPAIGN, GATE), encoding="utf-8"))
    tr = g["trajectories"]
    if set(tr) != {"hover", "dash", "turn"} or any(v["early_end"] or v["base_early_end"] for v in tr.values()):
        raise Refuse("pas drag: flights")
    if g["noise_floor_m"] > 0.01:
        raise Refuse("pas drag: noise floor")
    mx = max(tr["dash"]["max_dev_m"], tr["turn"]["max_dev_m"])
    if g["gate"]["trains"] != (mx > 0.1):
        raise Refuse("pas drag: gate disagrees with the rule")
    return dict(rowd=rows, pas=dict(dev={k: tr[k]["max_dev_m"] for k in ("hover", "dash", "turn")}, noise=g["noise_floor_m"], trains=g["gate"]["trains"]))


def pv(p):
    return "$<0.0001$" if p < 0.0001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def sg(x):
    return f"${x:+.1f}$".replace("-", "-") if abs(x) >= 0.05 else "0.0"


def rows_rowd(t):
    return "\n".join(f"{r['scen']} & {r['m5']:.1f} & {r['m10']:.1f} & {sg(r['diff'])} & {pv(r['p'])} & {'yes' if r['det'] else 'no'} \\\\" for r in t["rowd"])


def rows_pas(t):
    d = t["pas"]["dev"]
    return "\n".join([f"Hover & 10\\,s at 1\\,m & {d['hover']:.3f} \\\\", f"Dash & 2\\,m/s over 3\\,m, 2\\,s hold & {d['dash']:.3f} \\\\",
                      f"Turn & 1.5\\,m/s, 3\\,m, $90^\\circ$, 3\\,m, 1\\,s hold & {d['turn']:.3f} \\\\"])


EMIT = {"rowd": rows_rowd, "pasdrag": rows_pas}


def block(text, b, e):
    i, j = text.find(b), text.find(e)
    if i < 0 or j < i:
        raise SystemExit(f"no {b} block")
    k = text.index("\n", i) + 1
    return text[k:j].rstrip("\n"), k, j


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--paste", action="store_true")
    ap.add_argument("--supp", default=SUPP)
    a = ap.parse_args(argv)
    try:
        t = build()
    except Refuse as e:
        print("REFUSE:", e)
        return 1
    if not (a.check or a.paste):
        for k, fn in EMIT.items():
            print("--", k)
            print(fn(t))
        return 0
    supp = open(a.supp, encoding="utf-8").read()
    if a.check:
        bad = [k for k, fn in EMIT.items() if block(supp, *BLOCKS[k])[0] != fn(t)]
        print("--check:", "FAIL " + ",".join(bad) if bad else "OK")
        return 1 if bad else 0
    for k, fn in EMIT.items():
        _, i, j = block(supp, *BLOCKS[k])
        supp = supp[:i] + fn(t) + "\n" + supp[j:]
    open(a.supp, "w", encoding="utf-8").write(supp)
    print("pasted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
