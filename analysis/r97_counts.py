#!/usr/bin/env python3
"""r97 (the PI 2026-11-23, referee T1): the attained counts of the paper under the blind-floor rule (blind_floor.py) beside the counts
under the seed-only rule, printed as plain text (r97_blocks/counts.txt). Read-only.

    .venv/bin/python analysis/r97_counts.py            # print
    .venv/bin/python analysis/r97_counts.py --write    # write r97_blocks/counts.txt
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blind_floor as BF  # noqa: E402
import emit_v6_scoring as S  # noqa: E402
import emit_v6_tables as E  # noqa: E402

OUT = os.path.join(HERE, "r97_blocks", "counts.txt")
THRESHOLDS = (40.0, 50.0, 55.0, 60.0)
NAME = S.NAME


def cell_flags(C, st, sc, al, rule, thr, new):
    v = S.seeds_of(C, st, sc, al, rule)
    return BF.attained_reliable_cell(v, st, sc, thr) if new else BF.old_attained_reliable_cell(v, thr)


def _pending(C, st, al):
    """ROTOR (2026-11-28): True when a cell of this stack and algorithm is a ROTOR_TD3_PENDING cell (a count over it is pending)."""
    return any((st, sc, al) in E.ROTOR_TD3_PENDING and not E.is_filled(C, st, sc, al) for sc in E.SCEN)


def counts(C, al, rule="final", thr=50.0, new=True):
    """{stack: (attained, reliable, [attained scenarios], [reliable scenarios])}; None for a stack with a pending cell."""
    out = {}
    for st in E.SIMS_ALL:
        if _pending(C, st, al):
            out[st] = None
            continue
        a, r = [], []
        for sc in E.SCEN:
            if not E.is_filled(C, st, sc, al):
                continue
            fa, fr = cell_flags(C, st, sc, al, rule, thr, new)
            if fa:
                a.append(sc)
            if fr:
                r.append(sc)
        out[st] = (len(a), len(r), a, r)
    return out


def single_seed(C, new):
    """(attained cells, attained cells on exactly one seed at or above 50) at the final checkpoint over the 80 cells; None when a cell is pending."""
    if any(_pending(C, st, al) for st in E.SIMS_ALL for al in E.ALGOS):
        return None
    att = one = 0
    for sc in E.SCEN:
        for al in E.ALGOS:
            for st, v in S.row_seeds(C, sc, al).items():
                a = BF.attained_reliable_cell(v, st, sc)[0] if new else BF.old_attained_reliable_cell(v)[0]
                att += a
                one += a and sum(x >= BF.ATTAIN for x in v) == 1
    return att, one


def scen_words(n):
    """'one scenario', 'two scenarios', ... as the sentence says it."""
    w = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four"}.get(n, str(n))
    return f"{w} scenario" + ("" if n == 1 else "s")


def _c(v):
    return "pending" if v is None else f"{v[0]} ({v[1]})"


def _tot(c, both=True):
    if any(v is None for v in c.values()):
        return "pending"
    return f"{sum(v[0] for v in c.values())}" + (f" ({sum(v[1] for v in c.values())})" if both else "")


def fmt(c):
    return ", ".join(f"{k} {v[0]} ({v[1]})" for k, v in c.items()) + f"   total {sum(v[0] for v in c.values())} ({sum(v[1] for v in c.values())})"


def build():
    C = E.cells(E.load())
    fl = BF.floors()
    L = []
    P = L.append
    P("r97 counts under the blind-floor rule (referee T1). Rule: on S5 and S6 a cell is attained only when some seed is at or above 50 AND")
    P("its five-seed mean at the same checkpoint is at least 10 points above the stack's blind floor; reliable = every seed at or above 50 and attained.")
    src = "tables/pid_rotor.json" if os.path.isfile(BF.ROTOR) else "tables/pid_r2.json"
    P(f"Blind floors read from {src} (the higher of the blind_fixed and blind_fast PID scores):")
    for sc in BF.BLIND_SC:
        P(f"  {sc}: " + ", ".join(f"{NAME[s]} {fl[(s, sc)]:.0f}" for s in E.SIMS_ALL))
    P("")
    P("1. PPO attained (reliable) per stack, over the eight scenarios, final checkpoint, old -> new")
    o, n = counts(C, "ppo", new=False), counts(C, "ppo", new=True)
    for st in E.SIMS_ALL:
        P(f"  {NAME[st]:<14} {_c(o[st])} -> {_c(n[st])}")
    P(f"  total          {_tot(o)} -> {_tot(n)}")
    P("")
    P("2. TD3 attained (reliable) per stack, old -> new")
    for rule in ("final", "best"):
        o, n = counts(C, "td3", rule, new=False), counts(C, "td3", rule, new=True)
        P(f"  {rule} checkpoint")
        for st in E.SIMS_ALL:
            P(f"    {NAME[st]:<14} {_c(o[st])} -> {_c(n[st])}")
        P(f"    total          {_tot(o, False)} -> {_tot(n, False)}")
    P("  PPO totals, old -> new: " + "; ".join(
        f"{rule} {_tot(counts(C, 'ppo', rule, new=False), False)} -> {_tot(counts(C, 'ppo', rule, new=True), False)}"
        for rule in ("final", "best")))
    P("  TD3 attained cell lists at the final checkpoint (new): " + "; ".join(
        f"{NAME[s]} {'pending' if v is None else (','.join(v[2]) or '-')}" for s, v in counts(C, "td3", "final").items()))
    P("  TD3 attained cell lists at the best checkpoint (new): " + "; ".join(
        f"{NAME[s]} {'pending' if v is None else (','.join(v[2]) or '-')}" for s, v in counts(C, "td3", "best").items()))
    P("")
    P("3. Cells attained under either algorithm (80 cells, final checkpoint) and those resting on a single seed at or above 50")
    so, sn = single_seed(C, False), single_seed(C, True)
    P("  pending (a TD3 cell is pending)" if so is None or sn is None
      else "  old: %d attained, %d on a single seed;  new: %d attained, %d on a single seed" % (*so, *sn))
    P("")
    P("4. Threshold sensitivity, PPO, final checkpoint, seed threshold varied, floor + 10 fixed: attained (reliable) per stack (gpb, cf, fm, il, pas)")
    spans = {}
    for new in (False, True):
        P("  " + ("new" if new else "old") + " rule")
        per = {t: counts(C, "ppo", thr=t, new=new) for t in THRESHOLDS}
        for t in THRESHOLDS:
            P(f"    threshold {t:g}: " + ", ".join(f"{per[t][s][0]} ({per[t][s][1]})" for s in E.SIMS_ALL))
        span = max(max(per[t][s][0] for t in THRESHOLDS) - min(per[t][s][0] for t in THRESHOLDS) for s in E.SIMS_ALL)
        same55 = all(per[55.0][s][1] == per[50.0][s][1] for s in E.SIMS_ALL)
        spans[new] = (span, same55)
        P(f"    largest move of an attained count over 40..60: {span}; reliable count the same at 55 as at 50 on every stack: {same55}")
    P("  sentence, old: The attained counts of Table~\\ref{tab:rubric} move by at most %s between thresholds of 40 and 60, and at 55 %s."
      % (scen_words(spans[False][0]), "no reliable count changes" if spans[False][1] else "a reliable count changes"))
    P("  sentence, new: The attained counts of Table~\\ref{tab:rubric} move by at most %s between thresholds of 40 and 60, and at 55 %s."
      % (scen_words(spans[True][0]), "no reliable count changes" if spans[True][1] else "a reliable count changes"))
    P("")
    P("5. Cells that change status (attained under the seed-only rule, not under the floor rule), with the five-seed mean and the floor")
    changed = []
    for al in E.ALGOS:
        for rule in ("final", "best"):
            for st in E.SIMS_ALL:
                for sc in E.SCEN:
                    if not E.is_filled(C, st, sc, al):
                        continue
                    v = S.seeds_of(C, st, sc, al, rule)
                    oa, orr = BF.old_attained_reliable_cell(v)
                    na, nr = BF.attained_reliable_cell(v, st, sc)
                    if (oa, orr) != (na, nr):
                        changed.append((al, rule, st, sc, oa, orr, na, nr, sum(v) / len(v), fl.get((st, sc))))
    for al, rule, st, sc, oa, orr, na, nr, m, f in changed:
        P(f"  {al.upper()} {rule:<5} {NAME[st]:<14} {sc}: attained {oa} -> {na}, reliable {orr} -> {nr}; mean {m:.1f} vs floor {f:.0f} (+10 = {f + 10:.0f})")
    rf = [(al, rule, st, sc) for al in E.ALGOS for rule in ("final", "best") for st in E.SIMS_ALL for sc in BF.BLIND_SC
          if E.is_filled(C, st, sc, al) and BF.reliable_failing_floor(S.seeds_of(C, st, sc, al, rule), st, sc)]
    P("  reliable cells (every seed at or above 50) that fail the floor rule: " + (", ".join(f"{a.upper()} {r} {NAME[s]} {c}" for a, r, s, c in rf) or "none"))
    return "\n".join(L) + "\n"


def main(argv=None):
    text = build()
    if argv and "--write" in argv:
        open(OUT, "w", encoding="utf-8").write(text)
        print("wrote", OUT)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
