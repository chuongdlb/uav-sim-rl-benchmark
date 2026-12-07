#!/usr/bin/env python3
"""r97 (the PI 2026-11-23, referee T2/T5: the balance table tab:balance is replaced by a profile figure): one radar chart, six axes, the
five stacks as outlined polygons (a line each, a fill of alpha 0.06), every value computed from analysis/inputs/tables/rubric.json.

Axes, in this order, each scaled to 0-1 with more outward:
  Tasks learned                  PPO attained / 8 (rubric coverage[0]; the blind-floor rule of blind_floor.py applies on S5 and S6)
  Tasks reliable                 PPO reliable / 8 (rubric coverage[1])
  Training speed                 1 - ln(h / 0.25) / ln(20), clipped to [0, 1], h = the PPO median operational hours per run
                                 (0.25 h or less is 1, 5 h or more is 0)
  Checkpoint stability           1 - L / 100, L = the largest change of a PPO five-seed cell mean between the final and the best
                                 checkpoint rule, in points (protocol_sensitivity raw checkpoint max_abs)
  Physics modeled                terms modeled as run / 5 over motor lag, rotor dynamics, drag, gyroscopic torque, and contact
                                 (completeness; ground effect is not counted, drag and gyroscopic torque are separate terms)
  Deployment routes, documented  routes present / 4 over ROS 1, ROS 2, SITL, and HITL (hardware_path)
IsaacLab also carries hollow markers on the first two axes at its script-recipe counts (rubric.json coverage.script_recipe, 3 (0): note c of
the rubric table), keyed "IsaacLab, script recipe".

    .venv/bin/python experiments/plot_v6_profile.py          # write opendiscovery_ai/figures/profile.{pdf,png} and the values json
    .venv/bin/python experiments/plot_v6_profile.py --print  # print every plotted value and the inputs it comes from
    .venv/bin/python experiments/plot_v6_profile.py --check  # recompute and compare with analysis/inputs/tables/profile_values.json; exit 1 on drift
"""
import argparse
import json
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402

NAME = "profile"
RUBRIC = os.path.join(L.ROOT, "analysis", "inputs", "tables", "rubric.json")
VALUES = os.path.join(L.ROOT, "analysis", "inputs", "tables", "profile_values.json")
STACKS = [k for k, _ in L.SIMS]
NAMES = dict(L.SIMS)
AXES = [("learned", "Tasks\nlearned"), ("reliable", "Tasks\nreliable"), ("speed", "Training\nspeed"),
        ("stability", "Checkpoint\nstability"), ("physics", "Physics\nmodeled"), ("routes", "Deployment\nroutes, documented")]
N_SCEN = 8
LABEL_R = 1.12                                  # radius of the axis names, outside the outer ring
H_FAST, H_SLOW = 0.25, 5.0                      # hours: 0.25 h (or less) scores 1, 5 h (or more) scores 0; ln(20) = ln(5 / 0.25)
PHYSICS = ["motor lag", "rotor dynamics", "drag", "gyroscopic (propeller)", "contact physics"]
ROUTES = ["ROS 1", "ROS 2", "autopilot firmware in the loop (SITL)", "autopilot firmware in the loop (HITL)"]


def clip01(x):
    return max(0.0, min(1.0, x))


def speed(h):
    return clip01(1.0 - math.log(h / H_FAST) / math.log(H_SLOW / H_FAST))


def values(R):
    """{"stacks": {stack: {axis: value}}, "script_recipe": {axis: value}, "inputs": {stack: {...}}} from a rubric.json dict."""
    F = R["factors"]
    out, inputs = {}, {}
    for s in STACKS:
        att, rel = F["coverage"]["values"][f"{s}|ppo"]
        h = F["wallclock"]["values"][f"{s}|ppo"]["median_h"]
        chk = F["protocol_sensitivity"]["raw"][f"{s}|ppo"]["checkpoint"]["max_abs"]
        phys = [bool(F["completeness"]["values"][s][t]) for t in PHYSICS]
        routes = [bool(F["hardware_path"]["values"][s][t]) for t in ROUTES]
        out[s] = {"learned": att / N_SCEN, "reliable": rel / N_SCEN, "speed": speed(h), "stability": clip01(1.0 - chk / 100.0),
                  "physics": sum(phys) / len(PHYSICS), "routes": sum(routes) / len(ROUTES)}
        inputs[s] = {"attained": att, "reliable": rel, "median_h": h, "checkpoint_max_abs_points": chk,
                     "physics_terms": [t for t, x in zip(PHYSICS, phys) if x], "routes": [t for t, x in zip(ROUTES, routes) if x]}
    sc = F["coverage"]["script_recipe"]["il|ppo"]
    script = {"learned": sc[0] / N_SCEN, "reliable": sc[1] / N_SCEN}
    inputs["il_script_recipe"] = {"attained": sc[0], "reliable": sc[1]}
    return {"stacks": out, "script_recipe": script, "inputs": inputs}


def load(path=RUBRIC):
    return values(json.load(open(path, encoding="utf-8")))


def rounded(V, nd=6):
    return {"axes": [a for a, _ in AXES],
            "stacks": {s: {a: round(V["stacks"][s][a], nd) for a, _ in AXES} for s in STACKS},
            "script_recipe": {a: round(v, nd) for a, v in V["script_recipe"].items()},
            "inputs": V["inputs"]}


def print_values(V):
    for s in STACKS:
        print(f"{NAMES[s]:<14}", "  ".join(f"{a} {V['stacks'][s][a]:.3f}" for a, _ in AXES))
        print("  inputs", json.dumps(V["inputs"][s]))
    print("IsaacLab script recipe (hollow markers)", {a: round(v, 3) for a, v in V["script_recipe"].items()},
          json.dumps(V["inputs"]["il_script_recipe"]))


def build(V):
    L.style()
    fig = plt.figure(figsize=(5.15, 3.9))
    ax = fig.add_axes([0.25, 0.235, 0.50, 0.66], projection="polar")
    n = len(AXES)
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"], color=L.SYSTEM_GRAY)
    ax.set_rlabel_position(np.degrees(th[4] + th[5]) / 2.0)                  # between Physics modeled and Deployment routes: the emptiest ray
    ax.tick_params(axis="y", length=0, pad=1.0)
    ax.set_xticks(th)
    ax.set_xticklabels([])                                                       # the axis names are placed by hand, outside the outer ring
    for t_, (_, lab) in zip(th, AXES):
        x, y = math.sin(t_), math.cos(t_)                                       # screen direction of the axis (the first axis points up)
        ax.text(t_, LABEL_R, lab, ha="left" if x > 0.3 else "right" if x < -0.3 else "center",
                va="bottom" if y > 0.3 else "top" if y < -0.3 else "center", linespacing=1.0)
    for lab in ax.get_yticklabels():                                            # a halo keeps a radial tick legible over a polygon
        lab.set_bbox(dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.grid(color=L.GUIDE, lw=0.5)
    ax.spines["polar"].set_color(L.GUIDE)
    ax.spines["polar"].set_visible(True)
    ax.spines["polar"].set_linewidth(0.5)
    for s in STACKS:
        c = L.STACK_COLOR[s]
        v = [V["stacks"][s][a] for a, _ in AXES]
        v = v + v[:1]
        t = list(th) + [th[0]]
        ax.plot(t, v, "-", color=c, lw=1.0, zorder=3, solid_joinstyle="round")
        ax.fill(t, v, color=c, alpha=0.06, zorder=1, lw=0)
    il = L.STACK_COLOR["il"]
    for a, x in V["script_recipe"].items():
        i = [k for k, _ in AXES].index(a)
        ax.plot([th[i]], [x], "o", ms=4.2, mfc="white", mec=il, mew=0.9, zorder=5)
    lines = [Line2D([], [], color=L.STACK_COLOR[s], lw=1.2, label=NAMES[s]) for s in STACKS]
    first = fig.legend(handles=lines, loc="lower center", ncol=len(STACKS), handlelength=1.5, columnspacing=1.4, handletextpad=0.5,
                       bbox_to_anchor=(0.5, 0.045))
    key = Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=il, mew=0.9, label="IsaacLab, script recipe")
    fig.legend(handles=[key], loc="lower center", ncol=1, handletextpad=0.4, bbox_to_anchor=(0.5, -0.02))
    fig._profile_legends = [first]                                              # keep the first legend alive beside the key
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rubric", default=RUBRIC)
    ap.add_argument("--values", default=VALUES)
    a = ap.parse_args(argv)
    V = load(a.rubric)
    want = rounded(V)
    if a.print:
        print_values(V)
    if a.check:
        have = json.load(open(a.values, encoding="utf-8")) if os.path.exists(a.values) else None
        if have != json.loads(json.dumps(want)):
            print("XX the plotted values differ from", os.path.relpath(a.values, L.ROOT))
            print(json.dumps(want, indent=1, sort_keys=True))
            return 1
        print("profile values: OK")
        return 0
    fig = build(V)
    bad = L.figure_problems(fig, NAME)                                         # one 8 pt size, no title, printed size inside 8-12 pt
    if bad:
        print("XX figure:", bad)
        return 1
    L.save(fig, NAME)
    with open(a.values, "w", encoding="utf-8") as f:
        f.write(json.dumps(want, indent=1, sort_keys=True) + "\n")
    print("wrote", NAME, "and", os.path.relpath(a.values, L.ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
