#!/usr/bin/env python3
"""Sim-to-sim transfer tables (the PI 2026-11-27 D9, written 2026-12-02 r17n) from the folded resultsV4 records.

    .venv/bin/python analysis/emit_sim2sim_table.py            # print the main S4 grid, the supplement table and every cell
    .venv/bin/python analysis/emit_sim2sim_table.py --check    # exit 1 if a pasted block differs from the emit
    .venv/bin/python analysis/emit_sim2sim_table.py --paste    # rewrite the blocks in main.tex and supplementary.tex

Blocks: `%% V6_S2S_MAIN_BEGIN/END` (main.tex, body rows of the S4 grid) and `%% V6_S2S_SUPP_BEGIN/END` (supplementary.tex, body rows
of the full table). Captions and prose around them are hand-written.

SOURCES (read, never re-scored):
  target scores  resultsV4/arms/s2s_<src>_to_<tgt>/per_seed.csv, final checkpoint, seeds 1-5 (fold_r98; record analysis/inputs/sim2sim/data)
  home scores    the source stack's own matrix row, final checkpoint, seeds 1-5:
                   gym-pybullet, Flightmare  resultsV4/per_seed.csv           cells gpb_S<n>_ppo, fm_S<n>_ppo; S3 sources are the 20 M
                                             runs (sim2sim Amendment 3), read from resultsV4/arms/s3_budget at ckpt_rule rl_20M, seeds 1-5
                   CrazyFlow per rotor       resultsV4/arms/cf_motor_ppo    (S3, S4) and cf_motor_ppo_ext (S1, S2)
                   IsaacLab per rotor        resultsV4/arms/il_ppo_rotor_interface; S3 sources at 20 M from il_ppo_rotor_interface_s3_20m
                                             (the s2s_ilr20_* arms fly those 20 M checkpoints)
  The IsaacLab target is the matrix plant with the rotor commands mixed into the body wrench (the IL-R interface). The sources whose
  IsaacLab checkpoints were trained at the body wrench (s2s_ilmatrix*) are not read: the inverse mixer clamps 73-100% of their steps.

RULE (sim2sim PREREG, the paper's detection rule): a target cell is detected lower than home when the difference of the five-seed means
is at least 10 points and the two-sided exact permutation p of 5 + 5 scores (target seeds against the source's own cell) is below 0.05.
A source whose home scores hold zeros on some seeds and 100 on the others is reported by counts (seeds at 50 or more, home -> target) with
the same rule applied; a source with no seed at 50 or more at home has nothing to transfer and its cells are empty.
"""
import argparse
import csv
import itertools
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def repo_root():
    d = HERE
    while d != "/":
        if os.path.exists(os.path.join(d, ".git")):
            return d
        d = os.path.dirname(d)
    sys.exit("no .git marker above this file")


ROOT = repo_root()
R4 = os.path.join(ROOT, "resultsV4")
MAIN = os.path.join(ROOT, "opendiscovery_ai", "main.tex")
SUPP = os.path.join(ROOT, "opendiscovery_ai", "supplementary.tex")
SEEDS = (1, 2, 3, 4, 5)
ALPHA, MARGIN, ATTAIN = 0.05, 10.0, 50.0
STACKS = ("gpb", "fm", "cf", "il")
NAME = {"gpb": "gym-pybullet", "fm": "Flightmare", "cf": "CrazyFlow", "il": "IsaacLab"}
ARM_KEY = {"gpb": "gpb", "fm": "fm", "cf": "cfmotor", "il": "il"}            # target names in the arm directory
SRC_KEY = {"gpb": "gpb", "fm": "fm", "cf": "cfmotor", "il": "ilr"}           # source names in the arm directory
METRIC = {"S1": "reach_success_rate", "S2": "reach_success_rate", "S3": "track_success_rate_gated", "S4": "completion_rate"}
SCEN = ("S1", "S2", "S3", "S4")


class Refuse(Exception):
    pass


def read_rows(path, cell, metric, ckpt_rule=None):
    """{seed: value} of one cell in a fold_v3 per_seed.csv (final checkpoint rows; ckpt_rule picks one budget point of a ladder arm)."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["cell"] == cell and r["algo"] == "ppo" and r["metric"] == metric and (ckpt_rule is None or r["ckpt_rule"] == ckpt_rule):
                s = int(r["seed"])
                if s in out:
                    raise Refuse(f"{path}: two rows for {cell} seed {s}")
                out[s] = float(r["value"])
    return out


def home(src, sc, r4=R4):
    """The five home scores of a source stack on scenario sc (None if the source was not used on sc)."""
    m = METRIC[sc]
    if src in ("gpb", "fm") and sc == "S3":
        d = read_rows(os.path.join(r4, "arms", "s3_budget", "per_seed.csv"), f"{src}_S3_ppo", m, "rl_20M")
        d = {k: v for k, v in d.items() if k in SEEDS}
    elif src in ("gpb", "fm"):
        d = read_rows(os.path.join(r4, "per_seed.csv"), f"{src}_{sc}_ppo", m)
    elif src == "cf":
        arm = "cf_motor_ppo_ext" if sc in ("S1", "S2") else "cf_motor_ppo"
        d = read_rows(os.path.join(r4, "arms", arm, "per_seed.csv"), f"cf_{sc}_ppo_cf_motor", m)
    else:
        if sc == "S3":
            d = read_rows(os.path.join(r4, "arms", "il_ppo_rotor_interface_s3_20m", "per_seed.csv"), "il_S3_ppo_r_20m", m)
        else:
            d = read_rows(os.path.join(r4, "arms", "il_ppo_rotor_interface", "per_seed.csv"), f"il_{sc}_ppo_r", m)
    if sorted(d) != list(SEEDS):
        raise Refuse(f"home {src} {sc}: seeds {sorted(d)}")
    return [d[s] for s in SEEDS]


def arm_dir(src, tgt, sc):
    s = "ilr20" if (src == "il" and sc == "S3") else SRC_KEY[src]
    return f"s2s_{s}_to_{ARM_KEY[tgt]}"


def target(src, tgt, sc, r4=R4):
    """The five target scores, or None when that pair was not evaluated on sc."""
    arm = arm_dir(src, tgt, sc)
    p = os.path.join(r4, "arms", arm, "per_seed.csv")
    if not os.path.isfile(p):
        return None
    d = read_rows(p, f"{arm}_{sc}", METRIC[sc])
    if not d:
        return None
    if sorted(d) != list(SEEDS):
        raise Refuse(f"{arm} {sc}: seeds {sorted(d)}")
    return [d[s] for s in SEEDS]


def perm_p(a, b):
    """Two-sided exact permutation p of the difference in means over all 5 + 5 splits."""
    pooled = list(a) + list(b)
    n, tot = len(a), sum(pooled)
    obs = abs(sum(a) / n - sum(b) / len(b))
    hit = cnt = 0
    for idx in itertools.combinations(range(len(pooled)), n):
        sa = sum(pooled[i] for i in idx)
        cnt += 1
        hit += abs(sa / n - (tot - sa) / (len(pooled) - n)) >= obs - 1e-9
    return hit / cnt


def cell(src, tgt, sc, r4=R4):
    """One transfer cell: home and target scores, means, p, class (LOWER, HIGHER, none) and kind (empty, counts, means)."""
    t = target(src, tgt, sc, r4)
    if t is None:
        return None
    h = home(src, sc, r4)
    hm, tm = sum(h) / 5, sum(t) / 5
    p = perm_p(t, h)
    det = abs(tm - hm) >= MARGIN - 1e-9 and p < ALPHA
    cls = ("LOWER" if tm < hm else "HIGHER") if det else ""
    kh, kt = sum(v >= ATTAIN for v in h), sum(v >= ATTAIN for v in t)
    kind = "empty" if kh == 0 else ("counts" if any(v < ATTAIN for v in h) else "means")
    return dict(home=h, tgt=t, hm=hm, tm=tm, p=p, cls=cls, kh=kh, kt=kt, kind=kind)


# Every registered rotor-level pair (PREREG Amendments 1-6): the 12 ordered pairs of the four stacks on S1, S2, S3 and S4. A missing one
# is refused (r17n B2: four Amendment 3 S3 pairs were once left out of resultsV4 and the table printed 8 of 12 with no error).
EXPECTED = {(sc, s, t) for sc in SCEN for s in STACKS for t in STACKS if s != t}


def collect(r4=R4, expected=EXPECTED):
    out = {}
    for sc in SCEN:
        for s in STACKS:
            for t in STACKS:
                if s != t:
                    c = cell(s, t, sc, r4)
                    if c is not None:
                        out[(sc, s, t)] = c
    missing = sorted(set(expected) - set(out))
    if missing:
        raise Refuse("registered pairs not in resultsV4: " + ", ".join(f"{sc} {s}->{t}" for sc, s, t in missing))
    return out


def f1(x):
    return f"{x:.1f}"


def main_rows(data, r4=R4):
    """The S4 grid: one row per source, home on the diagonal."""
    lines = []
    for s in STACKS:
        cells = []
        for t in STACKS:
            if s == t:
                cells.append(r"\textbf{" + f1(sum(home(s, "S4", r4)) / 5) + "}")
                continue
            c = data[("S4", s, t)]
            if c["kind"] == "empty":
                cells.append("--")
            elif c["cls"] == "LOWER":
                cells.append(f1(c["tm"]) + r"$^{\downarrow}$")
            elif c["kind"] == "counts":
                # a home cell of zeros and hundreds that the rule cannot see into: mark when the same seeds complete on the target
                same = [v >= ATTAIN for v in c["home"]] == [v >= ATTAIN for v in c["tgt"]]
                cells.append(f1(c["tm"]) + (r"$^{c}$" if same else ""))
            else:
                cells.append(f1(c["tm"]))
        lines.append(f"{NAME[s]} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


def supp_rows(data, r4=R4):
    """Every evaluated pair and scenario: home mean, target mean, seeds at 50 or more home -> target, p, class."""
    lines = []
    for sc in SCEN:
        first = True
        for s in STACKS:
            for t in STACKS:
                c = data.get((sc, s, t))
                if c is None:
                    continue
                if c["kind"] == "empty":
                    p, cls = "--", "nothing to transfer"
                else:
                    p = "$<0.001$" if c["p"] < 0.001 else f"{c['p']:.3f}"
                    cls = {"LOWER": "lower", "HIGHER": "higher", "": "not detected"}[c["cls"]]
                lines.append(f"{sc if first else ''} & {NAME[s]} $\\to$ {NAME[t]} & {f1(c['hm'])} & {f1(c['tm'])} & "
                             f"{c['kh']}/5 $\\to$ {c['kt']}/5 & {p} & {cls} \\\\")
                first = False
        lines.append(r"\midrule")
    return "\n".join(lines[:-1])


def _block(tag):
    return re.compile(r"(%% V6_S2S_" + tag + r"_BEGIN[^\n]*\n)(.*?)(%% V6_S2S_" + tag + r"_END)", re.S)


def check_or_paste(path, tag, body, paste):
    s = open(path, encoding="utf-8").read()
    m = _block(tag).search(s)
    if not m:
        raise Refuse(f"no V6_S2S_{tag} block in {os.path.basename(path)}")
    if m.group(2).rstrip("\n") == body:
        return []
    if paste:
        s = s[:m.start(2)] + body + "\n" + s[m.end(2):]
        open(path, "w", encoding="utf-8").write(s)
        return []
    return [f"V6_S2S_{tag} block in {os.path.basename(path)} differs from the emit"]


def describe(data):
    out = []
    for (sc, s, t), c in sorted(data.items()):
        out.append(f"{sc} {s}->{t}: home {c['home']} ({f1(c['hm'])}) target {c['tgt']} ({f1(c['tm'])}) p {c['p']:.4f} "
                   f"{c['cls'] or '-'} kind {c['kind']} k {c['kh']}->{c['kt']}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--paste", action="store_true")
    ap.add_argument("--main", default=MAIN)
    ap.add_argument("--supp", default=SUPP)
    a = ap.parse_args(argv)
    try:
        data = collect()
        mr, sr = main_rows(data), supp_rows(data)
        if a.check or a.paste:
            bad = check_or_paste(a.main, "MAIN", mr, a.paste) + check_or_paste(a.supp, "SUPP", sr, a.paste)
            for b in bad:
                print(f"XX {b}")
            print(("--check: " if a.check else "--paste: ") + ("OK" if not bad else f"{len(bad)} block(s) differ"))
            return 1 if bad else 0
    except Refuse as e:
        print(f"REFUSE  {e}")
        return 1
    print(mr)
    print()
    print(sr)
    print()
    print(describe(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
