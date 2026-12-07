#!/usr/bin/env python3
"""The blind-floor rule for "attained" (r97, the PI 2026-11-23, after referee item T1).

A cell on S5 or S6 counts as attained only when (a) some seed scores at least the seed threshold (50) AND (b) its five-seed mean, at the
same checkpoint, is at least MARGIN (10) points above that stack's blind floor. The blind floor of a stack and scenario is the
higher of the two gain sets of the cascaded PID controller flown with an empty obstacle map (refctrl/build_pid_r2.py; the floors are read
from tables/pid_r2.json, never typed here; PRINTED_FLOORS pins the numbers main.tex Section 4.1 prints, and `floors()` refuses when the
record disagrees). Every other scenario is unaffected. A cell is reliable (every seed at or above the threshold) only when it is also
attained under this rule, so a reliable count can only fall with an attained count; `reliable_failing_floor` lists the cells where it
does.

Every attained count of the paper (rubric_v6.coverage, emit_v6_stats.attained_reliable, emit_v6_scoring.profile and profile_pas) goes
through attained_reliable_cell, so the tables and the prose checks cannot disagree.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.join(HERE, "tables", "pid_r2.json")
BLIND_SC = ("S5", "S6")
MARGIN = 10.0
ATTAIN = 50.0
EPS = 1e-9
STACKS = ("gpb", "cf", "fm", "il", "pas")
# main.tex Section 4.1: "22, 37, 38, 37, and 37% on S5 and 28, 43, 3, 20, and 44% on S6 on gym-pybullet, CrazyFlow, Flightmare,
# IsaacLab, and ProjectAirSim" (the order of STACKS)
PRINTED_FLOORS = {"S5": (22.0, 37.0, 38.0, 37.0, 37.0), "S6": (28.0, 43.0, 3.0, 20.0, 44.0)}
# ROTOR (restructure 2026-11-28, E4): the floors of the rotor-level rows (tables/pid_rotor.json, refctrl/build_pid_rotor.py: CrazyFlow and
# IsaacLab from the rotor-level reference payloads, the other stacks from pid_r2.json). Only CrazyFlow S6 moves: 44 (blind fast; 43 on the
# attitude interface). When pid_rotor.json exists it is the record floors() reads; main.tex Section 4.1 must then print these.
ROTOR = os.path.join(HERE, "tables", "pid_rotor.json")
PRINTED_FLOORS_ROTOR = {"S5": (22.0, 37.0, 38.0, 37.0, 37.0), "S6": (28.0, 44.0, 3.0, 20.0, 44.0)}

_cache = {}


def floors(path=None, check_printed=True):
    """{(stack, scenario): floor} for S5 and S6 from the round-2 PID record (the higher of the blind_fixed and blind_fast scores).
    Refuses (ValueError) when the record's floor is not that maximum or, with check_printed, when it differs from PRINTED_FLOORS."""
    if path is None:
        path = ROTOR if os.path.isfile(ROTOR) else R2
    printed = PRINTED_FLOORS_ROTOR if os.path.abspath(path) == os.path.abspath(ROTOR) else PRINTED_FLOORS
    if (path, check_printed) in _cache:
        return _cache[(path, check_printed)]
    r2 = json.load(open(path, encoding="utf-8"))
    out = {}
    for s in STACKS:
        for sc in BLIND_SC:
            both = [r2["cells"].get(f"{s}|{sc}|blind_{g}") for g in ("fixed", "fast")]
            fl = r2["floor"].get(f"{s}|{sc}")
            if None in both or fl is None or float(fl) != max(both):
                raise ValueError(f"{path}: the blind floor of {s} {sc} is not the higher of its two gain sets")
            out[(s, sc)] = float(fl)
    if check_printed:
        for sc, want in printed.items():
            got = tuple(out[(s, sc)] for s in STACKS)
            if got != want:
                raise ValueError(f"the blind floors of {sc} in {path} are {got}, not the {want} the paper prints")
    _cache[(path, check_printed)] = out
    return out


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def clears_floor(values, stack, sc, fl=None, margin=MARGIN):
    """True when the cell is not an obstacle scenario, or its mean is at least margin points above the stack's blind floor."""
    if sc not in BLIND_SC:
        return True
    fl = floors() if fl is None else fl
    return mean(values) - fl[(stack, sc)] >= margin - EPS


def attained_reliable_cell(values, stack, sc, threshold=ATTAIN, fl=None, margin=MARGIN):
    """(attained, reliable) of one cell from its five per-seed headlines at one checkpoint and one seed threshold."""
    values = list(values)
    ok = clears_floor(values, stack, sc, fl, margin)
    att = max(values) >= threshold - EPS and ok
    rel = min(values) >= threshold - EPS and ok
    return att, rel


def old_attained_reliable_cell(values, threshold=ATTAIN):
    """The rule before r97: seeds only."""
    values = list(values)
    return max(values) >= threshold - EPS, min(values) >= threshold - EPS


def reliable_failing_floor(values, stack, sc, threshold=ATTAIN, fl=None, margin=MARGIN):
    """True for a cell whose every seed is at or above the threshold but whose mean is not margin points above the floor."""
    return min(values) >= threshold - EPS and not clears_floor(values, stack, sc, fl, margin)
