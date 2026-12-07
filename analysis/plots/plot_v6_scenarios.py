#!/usr/bin/env python3
"""F1: schematic of the eight benchmark scenarios, a top view (x-y) and a side view (y-z) of each, drawn from the canonical geometry.

    .venv/bin/python experiments/plot_v6_scenarios.py [--check]

Replaces the grid of simulator renders. Every number that is drawn comes from the SPEC dict below, each entry with the source it
was taken from (the supplement by anchor tag, other files by line). Randomized items (S2 goal, S5 and S6 obstacles, S8 target and obstacles) are drawn as their sampling region (a
dashed outline) plus ONE example draw with a fixed seed (hollow star, pale outlined circles); fixed items (S1 goal, S3 reference, S4 gates, S7
checkpoints and obstacles) are drawn solid. A quantity that is a per-stack residual is drawn at its canonical value, never at a
stack's own value. Heights are drawn in the side views (looking along -x, so the courses that run in +y read left to right), not
written. Lettering is one 8 pt size, no figure title; the scenario name is the title of its top view only.

--check rebuilds the figure and reads the geometry back from the figure's own artists (not from the SPEC): every start marker, goal,
gate, checkpoint, obstacle, region and the S3 curve must equal SPEC; the example draws must respect their sampling regions and keep-outs;
the figure must have 16 equal square panels (top and side of each scenario) with a start marker each, and the side views must carry
the SPEC heights; lettering and printed size (8 pt at 1.0 textwidth) must hold. Exit 1 on a mismatch.
Writes opendiscovery_ai/figures/scenarios_schematic.{pdf,png}.
"""
import argparse
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402

NAME = "scenarios_schematic"
FIG_W_PT = 372.0                                       # the cropped PDF must stay <= 372 pt wide

SUP = "opendiscovery_ai/supplementary.tex"
MAIN = "opendiscovery_ai/main.tex"
SCN = "experiments/scenarios.md"
MAZE = "crazyflow_envs/maze_navigation.py"

# ------------------------------------------------------------------------------------------------------------------------------
# SPEC: every coordinate the figure draws, in meters, with where it comes from. Edit a number here and the figure and
# --check follow; --check reads the figure back and compares it with this dict. Lines refer to the tree at the commit of this file
# for scenarios.md and the maze source. The supplement is cited by anchor, not by line number (its line numbers move whenever a
# figure or table is inserted): {SUP}[tag] names the one supplement line that holds a unique anchor phrase, and the tag -> phrase map
# is SUP_ANCHORS in experiments/test_plot_v6_scenarios.py, which checks that every cited tag resolves to exactly one line carrying
# the cited numbers. Tags: canon = the Canonical geometry paragraph; spec123 and spec4..spec8 = the Scenario specifications
# paragraph (S1 to S3 share one line); geom1..geom8 = the rows of the canonical-geometry table (stab:harmonized_geometry);
# resid5..resid8 = the obstacle rows and target8 = the S8 target row of the residual-geometry table; cross4 = the S4 gate-passed row.
#   key -> (value, source)
# ------------------------------------------------------------------------------------------------------------------------------
SPEC = {
    # start of the drone: x, y of (0, 0, 0.5) in every scenario (IsaacLab S3 starts at the reference point (0,0,1.0): same x, y)
    "start_xy": ((0.0, 0.0), f"{SUP}[canon] 'Every scenario spawns the drone at rest at (0,0,0.5)' (canonical-geometry paragraph); {SUP}[spec123] (S1)"),
    # S1
    "start_z": (0.5, f"{SUP}[canon] 'at rest at (0,0,0.5)'; IsaacLab S3 starts at z = 1.0 (residual, not drawn)"),
    "S1.goal_xy": ((4.0, 4.5), f"{SUP}[spec123] and {SUP}[geom1] (table stab:harmonized_geometry)"),
    "S1.goal_z": (3.0, f"{SUP}[spec123], [geom1]"),
    # S2: goal drawn per reset inside x, y in [1, 5], z in [1, 3.5]
    "S2.region_x": ((1.0, 5.0), f"{SUP}[spec123] and [geom2]"),
    "S2.region_y": ((1.0, 5.0), f"{SUP}[spec123] and [geom2]"),
    "S2.goal_z_range": ((1.0, 3.5), f"{SUP}[spec123] and [geom2]"),
    # S3: x = 2 sin(w t), y = 1.5 sin(2 w t), z = 1.0, w = 2 pi / 20 rad/s, one loop per 20 s
    "S3.amp_xy": ((2.0, 1.5), f"{SUP}[spec123] and [geom3]; {SCN}:92"),
    "S3.period_s": (20.0, f"{SUP}[spec123] and [geom3]; {SCN}:92"),
    "S3.z": (1.0, f"{SUP}[spec123] and [geom3]; {SCN}:92"),
    # S4: four 1.2 x 1.2 m gates, centres (x, y, z), passed in order; the gate plane is crossed in +y, so the bar runs along x
    "S4.gates_xy": (((1.2, 1.0), (-1.5, 3.2), (1.8, 5.8), (-2.0, 8.5)), f"{SUP}[spec4] and [geom4]; {SCN}:114; crazyflow_envs/gate_racing.py:38-43"),
    "S4.gate_z": (0.5, f"{SUP}[spec4] and [geom4]; {SCN}:114"),
    "S4.gate_width": (1.2, f"{SUP}[spec4]; {SCN}:115 'Width 1.2 m'"),
    "S4.gate_height": (1.2, f"{SUP}[spec4] ('four 1.2 x 1.2 m gates'); |dz| < 0.6 of the gate centre: {SUP}[cross4], crazyflow_envs/obstacle_gate_racing.py:239 (GATE_HEIGHT_HALF = 0.6)"),
    "S4.cross_axis": ("+y", f"{SUP}[cross4] (S4 gate passed: directed crossing of the gate plane in +y)"),
    # S5: fixed goal, 10 cylinders with centres in [-3, 3]^2, kept >= 0.8 m (centre distance) from start and goal, radius U(0.3, 0.6)
    "S5.goal_xy": ((4.0, 4.5), f"{SUP}[spec5] and [geom5]; {SCN}:120"),
    "S5.goal_z": (3.0, f"{SUP}[spec5] and [geom5]"),
    "S5.n_obstacles": (10, f"{SUP}[spec5] and [geom5]; {SCN}:129"),
    "S5.region_xy": (((-3.0, 3.0), (-3.0, 3.0)), f"{SUP}[spec5] and [geom5]"),
    "S5.keepout": (0.8, f"{SUP}[spec5] and [geom5]"),
    "S5.radius_range": ((0.3, 0.6), f"{SUP}[resid5] (CrazyFlow, ProjectAirSim, Flightmare column); IsaacLab not listed; gym-pybullet fixed 0.45"),
    # S5 / S6 cylinder height: 6 m on gym-pybullet (the only finite value given); the other stacks treat the cylinders as infinite pillars
    "S5.cylinder_z": ((0.0, 6.0), f"{SUP}[resid5] (gym-pybullet '6 m tall'); CrazyFlow: infinite vertical pillars, crazyflow_envs/obstacle_nav.py:5"),
    "S6.cylinder_z": ((0.0, 6.0), f"{SUP}[resid6] (gym-pybullet '6 m tall'); the S5/S6 clearance is an infinite-cylinder XY distance on every stack"),
    # S6: the S4 gates plus 15 cylinders, kept >= 1.0 m from start and every gate; nominal region x in [-4, 4], y in [-1, 10]
    "S6.n_obstacles": (15, f"{SUP}[spec6] and [geom6]; {SCN}:143"),
    "S6.region_xy": (((-4.0, 4.0), (-1.0, 10.0)), f"{SUP}[geom6] (nominal region), [resid6] (CrazyFlow column)"),
    "S6.keepout": (1.0, f"{SUP}[spec6] and [geom6]"),
    "S6.radius_range": ((0.2, 0.4), f"{SUP}[resid6] (CrazyFlow, ProjectAirSim, Flightmare, IsaacLab); gym-pybullet fixed 0.3"),
    # S7: five checkpoints (x, y, z), radius 0.6 m; 28 fixed obstacles (x, y, radius, type), listed in the order of the source
    "S7.checkpoints_xyz": (((2.0, 2.5, 1.5), (-1.5, 4.5, 2.0), (2.5, 6.5, 1.0), (-1.0, 8.5, 2.5), (1.5, 10.5, 1.5)),
                           f"{SUP}[spec7] and [geom7]; {MAZE}:42-48"),
    "S7.checkpoint_radius": (0.6, f"{SCN}:158; {MAZE}:49"),
    "S7.obstacles": ((
        (0.5, 1.5, 0.3, "column"), (-0.8, 2.0, 0.3, "column"), (1.8, 3.5, 0.3, "column"), (-1.8, 3.0, 0.3, "column"),
        (0.3, 5.0, 0.3, "column"), (-0.5, 5.5, 0.3, "column"), (2.0, 7.0, 0.3, "column"), (-2.0, 7.5, 0.3, "column"),
        (0.8, 9.0, 0.3, "column"), (-0.8, 9.5, 0.3, "column"), (1.5, 11.0, 0.3, "column"), (-1.5, 11.5, 0.3, "column"),
        (1.2, 2.0, 0.4, "stump"), (-1.2, 3.5, 0.4, "stump"), (2.2, 4.5, 0.4, "stump"), (-2.2, 5.0, 0.4, "stump"),
        (0.8, 6.5, 0.4, "stump"), (-0.8, 7.0, 0.4, "stump"), (1.8, 8.0, 0.4, "stump"), (-1.8, 8.5, 0.4, "stump"),
        (0.5, 3.0, 0.2, "bar"), (-0.5, 4.0, 0.2, "bar"), (1.5, 5.5, 0.2, "bar"), (-1.5, 6.0, 0.2, "bar"),
        (0.3, 7.5, 0.2, "bar"), (-0.3, 8.0, 0.2, "bar"), (1.0, 9.5, 0.2, "bar"), (-1.0, 10.0, 0.2, "bar")),
        f"{MAZE}:56-87 (the supplement, {SUP}[spec7] and [resid7], gives only the counts, radii and z-caps, and calls this layout canonical)"),
    # S7 vertical extents (CrazyFlow code docstring; IsaacLab column z in [0,4], bars [2.5,4.5]; gym-pybullet differs: columns [0,5], bars [2.5,5])
    "S7.column_z": ((0.0, 4.0), f"{MAZE}:6 ('full height 0-4 m'); {SUP}[resid7] (IsaacLab columns z in [0,4]; gym-pybullet [0,5], CrazyFlow unbounded)"),
    "S7.stump_z": ((0.0, 1.2), f"{MAZE}:7 ('0-1.2 m'); {SUP}[spec7] ('capped below z = 1.2 m'), [resid7] (all stacks)"),
    "S7.bar_z": ((2.5, 4.5), f"{MAZE}:8 ('2.5-4.5 m'); {SUP}[spec7] ('above z = 2.5 m'), [resid7] (IsaacLab bars [2.5,4.5]; gym-pybullet [2.5,5])"),
    # S8: planar target inside a 10 x 10 m walled square (walls at +-5), target start in the +-3 spawn box, 10 moving obstacles r = 0.3
    "S8.wall_half": (5.0, f"{SUP}[spec8] ('10 x 10 m walled square') and [geom8], [target8] (walls at +-5; gym-pybullet frame is shifted by (4, 4))"),
    "S8.spawn_half": (3.0, f"{SUP}[geom8] (target start xy ~ U(-3, 3)^2); {SCN}:32-34"),
    "S8.n_obstacles": (10, f"{SUP}[spec8] and [geom8]; {SCN}:173 (5 oscillating, 5 orbiting)"),
    "S8.obstacle_radius": (0.3, f"{SUP}[geom8] and [resid8]"),
    "S8.speed_range": ((0.3, 0.8), f"{SUP}[spec8] and [geom8]"),
    "S8.target_z_range": ((0.5, 2.5), f"{SUP}[target8] (CrazyFlow, ProjectAirSim column; gym-pybullet U(1.0,1.5), Flightmare U(1.0,3.0): a per-stack residual)"),
    "S8.obstacle_z_range": ((1.0, 3.0), f"{SUP}[resid8] (CrazyFlow column: spheres about z ~ U(1,3); gym-pybullet: vertical cylinders 2.0 m tall)"),
    "S8.oscillate_centre_half": (4.0, f"{SUP}[resid8] (CrazyFlow column): about x, y ~ U(-4, 4)"),
    "S8.oscillate_amp_range": ((0.5, 2.0), f"{SUP}[resid8] (CrazyFlow column)"),
    "S8.orbit_centre_half": (3.0, f"{SUP}[resid8] (CrazyFlow column): about x, y ~ U(-3, 3)"),
    "S8.orbit_radius_range": ((0.8, 2.5), f"{SUP}[resid8] (CrazyFlow column)"),
}


def V(key):
    return SPEC[key][0]


# Fixed seeds of the example draws (an illustration, not a data point; nothing is read from any run).
SEEDS = {"S2": 11, "S5": 7, "S6": 5, "S8": 3}
SEEDS_Z = {"S2": 21, "S8": 23}            # separate streams for the heights of the example draws, so the top views do not change

# Colours: scene colours are Apple HIG system colors, iOS light (figlib_v6); the stack colours are Tableau 10: scene items never use a stack colour; shape repeats the role.
C_GOAL, C_GATE, C_CP = L.SCENE_GOAL, L.SCENE_GATE, L.SCENE_CHECKPOINT
C_OBS_FIXED, C_OBS_EX = L.SCENE_OBSTACLE_FIXED, L.SCENE_OBSTACLE_EXAMPLE      # fixed obstacles (one dark tone); randomized examples (pale)
C_GRID, C_REGION, C_MOVING = L.GUIDE, L.SCENE_REGION, L.SCENE_MOVING     # sampling-region and example-rim outline; moving obstacles and their paths
C_MOVING_EDGE = L.shade(C_MOVING, 0.35)
TITLES = L.SCEN_NAME                                       # one source for the scenario names (figlib_v6)

# Top-view extent (x0, x1, y0, y1) of the data plus margin. Every panel is a square box with equal aspect: the limits are widened to the
# larger span (centred), and the side view of the same scenario takes the same span, its horizontal axis the top view's y limits and its
# vertical axis starting just below the ground (z = 0), so the two views of a scenario share one scale.
VIEW = {"S1": (-0.8, 5.0, -0.8, 5.4), "S2": (-0.8, 5.8, -0.8, 5.8), "S3": (-2.8, 2.8, -2.2, 2.2), "S4": (-3.2, 3.2, -1.0, 9.6),
        "S5": (-3.8, 5.2, -3.8, 5.4), "S6": (-4.6, 4.6, -2.0, 11.2), "S7": (-3.0, 3.6, -0.5, 12.1), "S8": (-5.8, 5.8, -5.8, 5.8)}
SIDE_Z0 = -0.3                                          # lower edge of every side view (the gates reach z = -0.1)
ORDER = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]


# ---------------------------------------------------------------------------------------------------------------- example draws
def _clear(p, r, others, keepout):
    return all(np.hypot(p[0] - o[0], p[1] - o[1]) >= keepout for o in others)


def sample_cylinders(sc, n, region, radius_range, keepout, avoid):
    """n cylinders with centres uniform in region ((x0,x1),(y0,y1)), radius U(radius_range), centre distance >= keepout from every
    point in `avoid` (rejection sampling, fixed seed). Returns [(x, y, r)]."""
    rng = np.random.default_rng(SEEDS[sc])
    out = []
    while len(out) < n:
        p = (rng.uniform(*region[0]), rng.uniform(*region[1]))
        if _clear(p, 0, avoid, keepout):
            out.append((float(p[0]), float(p[1]), float(rng.uniform(*radius_range))))
    return out


def example_s2():
    rng = np.random.default_rng(SEEDS["S2"])
    return (float(rng.uniform(*V("S2.region_x"))), float(rng.uniform(*V("S2.region_y"))))


def example_s5():
    return sample_cylinders("S5", V("S5.n_obstacles"), V("S5.region_xy"), V("S5.radius_range"), V("S5.keepout"),
                            [V("start_xy"), V("S5.goal_xy")])


def example_s6():
    return sample_cylinders("S6", V("S6.n_obstacles"), V("S6.region_xy"), V("S6.radius_range"), V("S6.keepout"),
                            [V("start_xy")] + list(V("S4.gates_xy")))


def example_s8():
    """Target start, heading (rad) and speed; five oscillating obstacles (centre, unit axis, amplitude); five orbiting (centre, radius,
    start angle). Positions are those at t = 0."""
    rng = np.random.default_rng(SEEDS["S8"])
    sh = V("S8.spawn_half")
    tgt = (float(rng.uniform(-sh, sh)), float(rng.uniform(-sh, sh)))
    heading = float(rng.uniform(0, 2 * np.pi))
    speed = float(rng.uniform(*V("S8.speed_range")))
    oc, ob = V("S8.oscillate_centre_half"), V("S8.orbit_centre_half")
    osc = []
    for _ in range(5):
        c = rng.uniform(-oc, oc, 2)
        a = float(rng.uniform(0, np.pi))
        osc.append(((float(c[0]), float(c[1])), (float(np.cos(a)), float(np.sin(a))), float(rng.uniform(*V("S8.oscillate_amp_range")))))
    orb = []
    for _ in range(5):
        c = rng.uniform(-ob, ob, 2)
        orb.append(((float(c[0]), float(c[1])), float(rng.uniform(*V("S8.orbit_radius_range"))), float(rng.uniform(0, 2 * np.pi))))
    return tgt, heading, speed, osc, orb


# --------------------------------------------------------------------------------------------------------------------- drawing
def tag(artist, gid):
    artist.set_gid(gid)
    return artist


def halo(t):
    t.set_path_effects([pe.withStroke(linewidth=1.8, foreground="white")])
    return t




def start_marker(ax, side=False):
    x, y = V("start_xy")
    ax.plot([x if not side else y], [y if not side else V("start_z")], marker="^", ls="", color="black", markersize=4.2, zorder=9,
            gid="start")


def goal_marker(ax, xy, gid, filled=True, size=7.5):
    ax.plot([xy[0]], [xy[1]], marker="*", ls="", markersize=size, zorder=8, gid=gid,
            markerfacecolor=C_GOAL if filled else "white", markeredgecolor=C_GOAL, markeredgewidth=0.7)


def region(ax, xr, yr, gid, color=C_REGION, alpha=0.0):
    r = Rectangle((xr[0], yr[0]), xr[1] - xr[0], yr[1] - yr[0], facecolor=color, alpha=alpha, edgecolor="none", zorder=1, gid=gid)
    ax.add_patch(r)
    ax.add_patch(Rectangle((xr[0], yr[0]), xr[1] - xr[0], yr[1] - yr[0], facecolor="none", edgecolor=color, lw=0.5, ls=(0, (2, 2)),
                           zorder=1.1, gid=gid + "_edge"))


def cylinders(ax, cyl, gid, fixed):
    for i, (x, y, r) in enumerate(cyl):
        ax.add_patch(Circle((x, y), r, facecolor=C_OBS_FIXED if fixed else C_OBS_EX, edgecolor=C_OBS_FIXED if fixed else C_REGION, lw=0.5, zorder=5,
                            gid=f"{gid}:{i}"))


def gates(ax):
    w = V("S4.gate_width")
    for i, (x, y) in enumerate(V("S4.gates_xy")):
        ax.plot([x - w / 2, x + w / 2], [y, y], color=C_GATE, lw=2.4, solid_capstyle="butt", zorder=7, gid=f"gate:{i}")
        halo(ax.text(x, y + 0.45, str(i + 1), ha="center", va="bottom", fontsize=L.FONT, color=C_GATE, zorder=10))
    xs = [V("start_xy")[0]] + [g[0] for g in V("S4.gates_xy")]
    ys = [V("start_xy")[1]] + [g[1] for g in V("S4.gates_xy")]
    ax.plot(xs, ys, color=C_GATE, lw=0.5, ls=(0, (1.5, 2)), zorder=3, gid="route")


def gates_side(ax):
    h = V("S4.gate_height")
    zc = V("S4.gate_z")
    for i, (x, y) in enumerate(V("S4.gates_xy")):
        ax.plot([y, y], [zc - h / 2, zc + h / 2], color=C_GATE, lw=2.4, solid_capstyle="butt", zorder=7, gid=f"gate:{i}")
        halo(ax.text(y, zc + h / 2 + 0.25, str(i + 1), ha="center", va="bottom", fontsize=L.FONT, color=C_GATE, zorder=10))
    ys = [V("start_xy")[1]] + [g[1] for g in V("S4.gates_xy")]
    ax.plot(ys, [V("start_z")] + [zc] * 4, color=C_GATE, lw=0.5, ls=(0, (1.5, 2)), zorder=3, gid="route")


def example_s2_z():
    z0, z1 = V("S2.goal_z_range")
    return float(np.random.default_rng(SEEDS_Z["S2"]).uniform(z0, z1))


def example_s8_z():
    """Heights of the S8 example: target altitude, then the ten obstacles (oscillating first, as in example_s8)."""
    rng = np.random.default_rng(SEEDS_Z["S8"])
    t0, t1 = V("S8.target_z_range")
    o0, o1 = V("S8.obstacle_z_range")
    return float(rng.uniform(t0, t1)), [float(v) for v in rng.uniform(o0, o1, 10)]


def s8_obstacle_xy():
    """The ten example obstacles at t = 0: oscillating (at their centre) then orbiting (on their orbit)."""
    tgt, hd, sp, osc, orb = example_s8()
    pts = [c for c, u, amp in osc]
    pts += [(c[0] + rad * np.cos(a0), c[1] + rad * np.sin(a0)) for c, rad, a0 in orb]
    return pts


def tick_locators(ax):
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 4, 5, 10]))


def limits(sc):
    """Square limits shared by the top and the side view of a scenario: ((x0, x1), (y0, y1)), span."""
    x0, x1, y0, y1 = VIEW[sc]
    span = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - span / 2, cx + span / 2), (cy - span / 2, cy + span / 2), span


def frame(ax, hlim, vlim, xlabel, ylabel):
    ax.set_xlim(*hlim)
    ax.set_ylim(*vlim)
    ax.set_box_aspect(1)
    ax.set_aspect("equal", adjustable="datalim")
    tick_locators(ax)
    ax.grid(True, color=C_GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=1.5)
    ax.set_xlabel(xlabel, labelpad=1)
    ax.set_ylabel(ylabel, labelpad=1)


def draw_top(ax, sc):
    xl, yl, _ = limits(sc)
    frame(ax, xl, yl, "x (m)", "y (m)")
    ax.set_title(TITLES[sc], loc="left", pad=3)
    ax.set_gid(sc)
    if sc == "S1":
        goal_marker(ax, V("S1.goal_xy"), "goal")
    elif sc == "S2":
        region(ax, V("S2.region_x"), V("S2.region_y"), "region")
        goal_marker(ax, example_s2(), "goal_example", filled=False)
    elif sc == "S3":
        ax_, ay_ = V("S3.amp_xy")
        T = V("S3.period_s")
        t = np.linspace(0, T, 401)
        w = 2 * np.pi / T
        ax.plot(ax_ * np.sin(w * t), ay_ * np.sin(2 * w * t), color=C_GOAL, lw=1.3, zorder=4, gid="path")
        tt = 1.6                       # direction of travel at t = 0 (dx/dt, dy/dt) > 0: arrow on the first quarter of the first lobe
        p0 = np.array([ax_ * np.sin(w * tt), ay_ * np.sin(2 * w * tt)])
        p1 = np.array([ax_ * np.sin(w * (tt + 0.3)), ay_ * np.sin(2 * w * (tt + 0.3))])
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=C_GOAL, lw=0.8, mutation_scale=6), zorder=6)
    elif sc == "S4":
        gates(ax)
    elif sc == "S5":
        region(ax, *V("S5.region_xy"), "region")
        cylinders(ax, example_s5(), "obs", fixed=False)
        goal_marker(ax, V("S5.goal_xy"), "goal")
    elif sc == "S6":
        region(ax, *V("S6.region_xy"), "region")
        cylinders(ax, example_s6(), "obs", fixed=False)
        gates(ax)
    elif sc == "S7":
        for i, (x, y, r, kind) in enumerate(V("S7.obstacles")):
            if kind == "column":
                p = Circle((x, y), r, facecolor=C_OBS_FIXED, edgecolor=C_OBS_FIXED, lw=0.5, zorder=4)
            elif kind == "stump":
                p = Circle((x, y), r, facecolor="white", edgecolor=C_OBS_FIXED, lw=0.7, hatch="////", zorder=4)
            else:
                p = Circle((x, y), r, facecolor="white", edgecolor=C_OBS_FIXED, lw=0.7, ls=(0, (1.5, 1)), zorder=4)
            p.set_gid(f"obs:{i}:{kind}")
            ax.add_patch(p)
        rr = V("S7.checkpoint_radius")
        for i, (x, y, z) in enumerate(V("S7.checkpoints_xyz")):
            ax.add_patch(Circle((x, y), rr, facecolor="white", edgecolor=C_CP, lw=1.3, zorder=6, gid=f"cp:{i}"))
            side = -1 if x > 0.5 else 1
            halo(ax.text(x + side * (rr + 0.2), y, str(i + 1), ha="right" if side < 0 else "left", va="center", fontsize=L.FONT,
                         color="black", zorder=10))
    elif sc == "S8":
        wh, sh = V("S8.wall_half"), V("S8.spawn_half")
        ax.add_patch(Rectangle((-wh, -wh), 2 * wh, 2 * wh, facecolor="none", edgecolor=C_OBS_FIXED, lw=1.0, zorder=2, gid="wall"))
        region(ax, (-sh, sh), (-sh, sh), "region", color=C_GOAL, alpha=0.10)
        tgt, hd, sp, osc, orb = example_s8()
        r = V("S8.obstacle_radius")
        for i, (c, u, amp) in enumerate(osc):
            ax.plot([c[0] - amp * u[0], c[0] + amp * u[0]], [c[1] - amp * u[1], c[1] + amp * u[1]], color=C_MOVING, lw=0.6,
                    ls=(0, (1.5, 1.5)), zorder=3)
            ax.add_patch(Circle(c, r, facecolor=C_MOVING, edgecolor=C_MOVING_EDGE, lw=0.5, zorder=5, gid=f"obs:osc:{i}"))
        for i, (c, rad, a0) in enumerate(orb):
            ax.add_patch(Circle(c, rad, facecolor="none", edgecolor=C_MOVING, lw=0.6, ls=(0, (1.5, 1.5)), zorder=3))
            p = (c[0] + rad * np.cos(a0), c[1] + rad * np.sin(a0))
            ax.add_patch(Circle(p, r, facecolor=C_MOVING, edgecolor=C_MOVING_EDGE, lw=0.5, zorder=5, gid=f"obs:orb:{i}"))
        goal_marker(ax, tgt, "goal_example", filled=False)
        ax.annotate("", xy=(tgt[0] + 1.6 * np.cos(hd), tgt[1] + 1.6 * np.sin(hd)), xytext=tgt,
                    arrowprops=dict(arrowstyle="-|>", color=C_GOAL, lw=0.8, mutation_scale=6), zorder=8)
    start_marker(ax)


def side_rect(ax, y0, y1, z0, z1, gid, **kw):
    ax.add_patch(Rectangle((y0, z0), y1 - y0, z1 - z0, gid=gid, **kw))


def draw_side(ax, sc):
    _, yl, span = limits(sc)
    frame(ax, yl, (SIDE_Z0, SIDE_Z0 + span), "y (m)", "z (m)")
    ax.set_gid(sc + ".side")
    ax.axhline(0.0, color=L.KEY, lw=0.8, zorder=2)                   # the ground, z = 0 (the origin of the height axis; no extent claim)
    if sc == "S1":
        goal_marker(ax, (V("S1.goal_xy")[1], V("S1.goal_z")), "goal")
    elif sc == "S2":
        region(ax, V("S2.region_y"), V("S2.goal_z_range"), "region")
        goal_marker(ax, (example_s2()[1], example_s2_z()), "goal_example", filled=False)
    elif sc == "S3":
        ay_ = V("S3.amp_xy")[1]
        T = V("S3.period_s")
        t = np.linspace(0, T, 401)
        w = 2 * np.pi / T
        ax.plot(ay_ * np.sin(2 * w * t), np.full_like(t, V("S3.z")), color=C_GOAL, lw=1.3, zorder=4, gid="path")
    elif sc == "S4":
        gates_side(ax)
    elif sc in ("S5", "S6"):
        z0, z1 = V(f"{sc}.cylinder_z")
        for i, (x, y, r) in enumerate(example_s5() if sc == "S5" else example_s6()):
            side_rect(ax, y - r, y + r, z0, z1, f"obs:{i}", facecolor=to_rgba(C_OBS_EX, 0.6), edgecolor=C_REGION, lw=0.4, zorder=5)
        if sc == "S5":
            goal_marker(ax, (V("S5.goal_xy")[1], V("S5.goal_z")), "goal")
        else:
            gates_side(ax)
    elif sc == "S7":
        zr = {"column": V("S7.column_z"), "stump": V("S7.stump_z"), "bar": V("S7.bar_z")}
        for i, (x, y, r, kind) in enumerate(V("S7.obstacles")):
            z0, z1 = zr[kind]
            if kind == "column":
                kw = dict(facecolor=to_rgba(C_OBS_FIXED, 0.55), edgecolor="none", zorder=4)
            elif kind == "stump":
                kw = dict(facecolor="none", edgecolor=C_OBS_FIXED, lw=0.7, hatch="////", zorder=4.2)
            else:
                kw = dict(facecolor="none", edgecolor=C_OBS_FIXED, lw=0.7, ls=(0, (1.5, 1)), zorder=4.2)
            side_rect(ax, y - r, y + r, z0, z1, f"obs:{i}:{kind}", **kw)
        rr = V("S7.checkpoint_radius")
        for i, (x, y, z) in enumerate(V("S7.checkpoints_xyz")):
            ax.add_patch(Circle((y, z), rr, facecolor="white", edgecolor=C_CP, lw=1.3, zorder=6, gid=f"cp:{i}"))
            halo(ax.text(y, z + rr + 0.15, str(i + 1), ha="center", va="bottom", fontsize=L.FONT, color="black", zorder=10))
    elif sc == "S8":
        wh = V("S8.wall_half")
        top = SIDE_Z0 + span
        for k, yw in enumerate((-wh, wh)):                              # walls edge-on; their height is not given, so no vertical extent
            ax.plot([yw, yw], [0.0, top], color=C_OBS_FIXED, lw=1.0, ls=(0, (3, 2)), zorder=2, gid=f"wall:{k}")
        region(ax, (-wh, wh), V("S8.target_z_range"), "region", color=C_GOAL, alpha=0.10)
        tz, oz = example_s8_z()
        r = V("S8.obstacle_radius")
        for i, ((x, y), z) in enumerate(zip(s8_obstacle_xy(), oz)):
            ax.add_patch(Circle((y, z), r, facecolor=C_MOVING, edgecolor=C_MOVING_EDGE, lw=0.5, zorder=5, gid=f"obs:{i}"))
        goal_marker(ax, (example_s8()[0][1], tz), "goal_example", filled=False)
    start_marker(ax, side=True)


# Layout in points on a page-width figure: a panel's left margin holds its y label and tick labels; the two scenarios of a row are two pairs
# (top | side) with a slightly wider gap between the pairs. Every box is the same square.
BOX = 62.0
LEFT_OVERHEAD = 26.0
PAIR_GAP = 8.0
ROW_TITLE, ROW_FOOT = 12.0, 26.0
ROW_PITCH = ROW_TITLE + BOX + ROW_FOOT
LEGEND_PT = 62.0               # four legend rows
FIG_H_PT = 4 * ROW_PITCH + LEGEND_PT + 2


def build():
    L.style()
    W, H = FIG_W_PT, FIG_H_PT
    fig = plt.figure(figsize=(W / 72, H / 72))
    pairs = [ORDER[0:2], ORDER[2:4], ORDER[4:6], ORDER[6:8]]
    for r, (a, b) in enumerate(pairs):
        top = H - r * ROW_PITCH - ROW_TITLE
        for k, (sc, kind) in enumerate([(a, "top"), (a, "side"), (b, "top"), (b, "side")]):
            left = k * (LEFT_OVERHEAD + BOX) + LEFT_OVERHEAD + (PAIR_GAP if k >= 2 else 0.0) + 1.0
            ax = fig.add_axes([left / W, (top - BOX) / H, BOX / W, BOX / H])
            (draw_top if kind == "top" else draw_side)(ax, sc)
    handles = [       # four columns, read left to right: goals, then course items, then the S7 obstacle kinds, then the obstacles
        Line2D([], [], marker="^", ls="", color="black", markersize=4.2, label="start"),
        Line2D([], [], marker="*", ls="", markersize=7.5, markerfacecolor=C_GOAL, markeredgecolor=C_GOAL, markeredgewidth=0.7,
               label="fixed goal"),
        Line2D([], [], marker="*", ls="", markersize=7.5, markerfacecolor="white", markeredgecolor=C_GOAL, markeredgewidth=0.7,
               label="goal or target, example"),
        Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=C_REGION, lw=0.8, ls=(0, (2, 2)), label="sampling region"),
        Line2D([], [], color=C_GOAL, lw=1.3, label="reference path"),
        Line2D([], [], color=C_GATE, lw=2.4, solid_capstyle="butt", label="gate, 1.2 m square"),
        Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor="white", markeredgecolor=C_CP, markeredgewidth=1.3,
               label="checkpoint, r 0.6 m"),
        Line2D([], [], color=C_OBS_FIXED, lw=1.0, label="wall"),
        Patch(facecolor=C_OBS_FIXED, edgecolor=C_OBS_FIXED, lw=0.5, label="column"),
        Patch(facecolor="white", edgecolor=C_OBS_FIXED, lw=0.7, hatch="////", label="stump"),
        Patch(facecolor="white", edgecolor=C_OBS_FIXED, lw=0.7, ls=(0, (1.5, 1)), label="hanging bar"),
        Patch(facecolor=C_OBS_EX, edgecolor=C_REGION, lw=0.5, label="obstacle, example"),
        Line2D([], [], marker="o", ls="", markersize=5, markerfacecolor=C_MOVING, markeredgecolor=C_MOVING_EDGE, markeredgewidth=0.5,
               label="moving obstacle"),
        Line2D([], [], color=C_MOVING, lw=0.6, ls=(0, (1.5, 1.5)), label="obstacle motion"),
    ]
    L.legend_rows(fig, [handles], ncol=4, bottom=0.0, columnspacing=0.8)     # 1.4 em is wider than the page with 14 keys
    return fig


# ----------------------------------------------------------------------------------------------------------------------- check
def read_back(fig):
    """Geometry read from the figure's own artists: {panel gid: {gid: payload}}."""
    out = {}
    for ax in fig.axes:
        d = {}
        for ln in ax.lines:
            g = ln.get_gid()
            if g:
                d[g] = (np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float), ln.get_marker())
        for p in ax.patches:
            g = p.get_gid()
            if not g:
                continue
            if isinstance(p, Circle):
                d[g] = ("circle", tuple(p.center), p.radius)
            elif isinstance(p, Rectangle):
                d[g] = ("rect", (p.get_x(), p.get_x() + p.get_width()), (p.get_y(), p.get_y() + p.get_height()))
        out[ax.get_gid()] = d
    return out


def _near(a, b, tol=1e-9):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0)


def panel_ids():
    return [sc + suf for sc in ORDER for suf in ("", ".side")]


def problems(fig):
    bad = []
    axes = list(fig.axes)
    if len(axes) != 16 or sorted(a.get_gid() or "" for a in axes) != sorted(panel_ids()):
        return [f"expected 16 panels (S1..S8, top and .side), found {[a.get_gid() for a in axes]}"]
    # equal boxes, equal aspect, square limits
    w0, h0 = axes[0].get_position().width, axes[0].get_position().height
    for a in axes:
        pos = a.get_position()
        if not (abs(pos.width - w0) < 1e-9 and abs(pos.height - h0) < 1e-9):
            bad.append(f"{a.get_gid()}: box differs in size")
        (x0, x1), (y0, y1) = a.get_xlim(), a.get_ylim()
        if a.get_aspect() != 1.0 or a.get_adjustable() != "datalim" or abs((x1 - x0) - (y1 - y0)) > 1e-9:
            bad.append(f"{a.get_gid()}: not an equal-aspect square")
    R = read_back(fig)
    sx, sy = V("start_xy")
    sz = V("start_z")
    for sc in ORDER:                                            # a start marker in every panel, top and side
        s = R[sc].get("start")
        if s is None or not (_near(s[0], [sx]) and _near(s[1], [sy]) and s[2] == "^"):
            bad.append(f"{sc}: start marker missing or not at {V('start_xy')}")
        s = R[sc + ".side"].get("start")
        if s is None or not (_near(s[0], [sy]) and _near(s[1], [sz]) and s[2] == "^"):
            bad.append(f"{sc}.side: start marker missing or not at (y, z) = ({sy}, {sz})")
    # the side view of a scenario shares the top view's scale and horizontal range
    for sc in ORDER:
        t, s = fig.axes[panel_ids().index(sc)], fig.axes[panel_ids().index(sc + ".side")]
        if not (_near(t.get_ylim(), s.get_xlim()) and abs(np.diff(t.get_ylim())[0] - np.diff(s.get_ylim())[0]) < 1e-9):
            bad.append(f"{sc}: top and side views do not share scale")
    for sc in ("S1", "S5"):
        g = R[sc].get("goal")
        want = V(f"{sc}.goal_xy")
        if g is None or not (_near(g[0], [want[0]]) and _near(g[1], [want[1]])):
            bad.append(f"{sc}: goal not at {want}")
        g = R[sc + ".side"].get("goal")
        if g is None or not (_near(g[0], [want[1]]) and _near(g[1], [V(f"{sc}.goal_z")])):
            bad.append(f"{sc}.side: goal not at (y, z) = ({want[1]}, {V(f'{sc}.goal_z')})")
    # S2: region equals the spec; example goal inside it, in both views, with one z
    r = R["S2"].get("region")
    if r is None or not (_near(r[1], V("S2.region_x")) and _near(r[2], V("S2.region_y"))):
        bad.append("S2: goal region differs from SPEC")
    g = R["S2"].get("goal_example")
    if g is None or not (V("S2.region_x")[0] <= g[0][0] <= V("S2.region_x")[1] and V("S2.region_y")[0] <= g[1][0] <= V("S2.region_y")[1]):
        bad.append("S2: example goal outside its region")
    r = R["S2.side"].get("region")
    if r is None or not (_near(r[1], V("S2.region_y")) and _near(r[2], V("S2.goal_z_range"))):
        bad.append("S2.side: goal region differs from SPEC (y range, z range)")
    gs = R["S2.side"].get("goal_example")
    if gs is None or g is None or not (_near(gs[0], [g[1][0]]) and V("S2.goal_z_range")[0] <= gs[1][0] <= V("S2.goal_z_range")[1]):
        bad.append("S2.side: example goal inconsistent with the top view or outside the z range")
    # S3: the plotted curve equals the reference at its own sample times and closes after one period; side view at z = 1.0
    p = R["S3"].get("path")
    if p is None:
        bad.append("S3: path missing")
    else:
        ax_, ay_ = V("S3.amp_xy")
        T = V("S3.period_s")
        t = np.linspace(0, T, len(p[0]))
        w = 2 * np.pi / T
        if not (_near(p[0], ax_ * np.sin(w * t)) and _near(p[1], ay_ * np.sin(2 * w * t))):
            bad.append("S3: path differs from the reference x = 2 sin(wt), y = 1.5 sin(2wt)")
        if not (_near([p[0][0], p[1][0]], [sx, sy]) and _near([p[0][-1], p[1][-1]], [sx, sy])):
            bad.append("S3: path does not start and end at the start point")
        q = R["S3.side"].get("path")
        if q is None or not (_near(q[0], ay_ * np.sin(2 * w * t)) and _near(q[1], V("S3.z"))):
            bad.append(f"S3.side: path is not y = 1.5 sin(2wt) at z = {V('S3.z')}")
    # S4 / S6: gates, centre and width (top) and height (side)
    h = V("S4.gate_height")
    for sc in ("S4", "S6"):
        for i, (x, y) in enumerate(V("S4.gates_xy")):
            g = R[sc].get(f"gate:{i}")
            if g is None or not (_near([g[0].mean(), g[1].mean()], [x, y]) and _near(g[0].max() - g[0].min(), V("S4.gate_width"))
                                 and _near(g[1].max() - g[1].min(), 0.0)):
                bad.append(f"{sc}: gate {i + 1} not at ({x}, {y}) with width {V('S4.gate_width')} along x")
            g = R[sc + ".side"].get(f"gate:{i}")
            if g is None or not (_near(g[0], [y, y]) and _near([g[1].min(), g[1].max()], [V("S4.gate_z") - h / 2, V("S4.gate_z") + h / 2])):
                bad.append(f"{sc}.side: gate {i + 1} not at y = {y}, z = {V('S4.gate_z')} +- {h / 2}")
    # S5 / S6: region, count, radius range, keep-out and in-region for the example draw; side view: same y extent, height from SPEC
    for sc, avoid in (("S5", [V("start_xy"), V("S5.goal_xy")]), ("S6", [V("start_xy")] + list(V("S4.gates_xy")))):
        rg = R[sc].get("region")
        xr, yr = V(f"{sc}.region_xy")
        if rg is None or not (_near(rg[1], xr) and _near(rg[2], yr)):
            bad.append(f"{sc}: obstacle region differs from SPEC")
        key = lambda k: int(k.split(":")[1])  # noqa: E731
        obs = [R[sc][k] for k in sorted((k for k in R[sc] if k.startswith("obs:")), key=key)]
        sobs = [R[sc + ".side"][k] for k in sorted((k for k in R[sc + ".side"] if k.startswith("obs:")), key=key)]
        if len(obs) != V(f"{sc}.n_obstacles") or len(sobs) != len(obs):
            bad.append(f"{sc}: {len(obs)} top and {len(sobs)} side example obstacles, SPEC has {V(f'{sc}.n_obstacles')}")
        r0, r1 = V(f"{sc}.radius_range")
        for o, so in zip(obs, sobs):
            (cx, cy), rad = o[1], o[2]
            if not (xr[0] <= cx <= xr[1] and yr[0] <= cy <= yr[1]):
                bad.append(f"{sc}: example obstacle at ({cx:.2f}, {cy:.2f}) outside its region")
            if not (r0 - 1e-12 <= rad <= r1 + 1e-12):
                bad.append(f"{sc}: example radius {rad:.3f} outside U{(r0, r1)}")
            if any(np.hypot(cx - a[0], cy - a[1]) < V(f"{sc}.keepout") - 1e-9 for a in avoid):
                bad.append(f"{sc}: example obstacle at ({cx:.2f}, {cy:.2f}) inside the keep-out")
            if not (_near(so[1], (cy - rad, cy + rad)) and _near(so[2], V(f"{sc}.cylinder_z"))):
                bad.append(f"{sc}.side: obstacle at y = {cy:.2f} differs from the top view or from the cylinder height {V(f'{sc}.cylinder_z')}")
    # S7: checkpoints and all 28 obstacles, in the order of SPEC, top and side
    for i, (x, y, z) in enumerate(V("S7.checkpoints_xyz")):
        c = R["S7"].get(f"cp:{i}")
        if c is None or not (_near(c[1], [x, y]) and _near(c[2], V("S7.checkpoint_radius"))):
            bad.append(f"S7: checkpoint {i + 1} not at ({x}, {y}) radius {V('S7.checkpoint_radius')}")
        c = R["S7.side"].get(f"cp:{i}")
        if c is None or not (_near(c[1], [y, z]) and _near(c[2], V("S7.checkpoint_radius"))):
            bad.append(f"S7.side: checkpoint {i + 1} not at (y, z) = ({y}, {z}) radius {V('S7.checkpoint_radius')}")
    zr = {"column": V("S7.column_z"), "stump": V("S7.stump_z"), "bar": V("S7.bar_z")}
    for i, (x, y, r, kind) in enumerate(V("S7.obstacles")):
        o = R["S7"].get(f"obs:{i}:{kind}")
        if o is None or not (_near(o[1], [x, y]) and _near(o[2], r)):
            bad.append(f"S7: obstacle {i} ({kind}) not at ({x}, {y}) radius {r}")
        o = R["S7.side"].get(f"obs:{i}:{kind}")
        if o is None or not (_near(o[1], (y - r, y + r)) and _near(o[2], zr[kind])):
            bad.append(f"S7.side: obstacle {i} ({kind}) not at y = {y} +- {r}, z in {zr[kind]}")
    for pid in ("S7", "S7.side"):
        if sum(1 for k in R[pid] if k.startswith("obs:")) != 28:
            bad.append(f"{pid}: not 28 obstacles")
    # S8: wall, spawn box, 10 obstacles of radius 0.3, example target inside the spawn box; side view: altitude band, walls, heights
    wh, sh = V("S8.wall_half"), V("S8.spawn_half")
    w = R["S8"].get("wall")
    if w is None or not (_near(w[1], (-wh, wh)) and _near(w[2], (-wh, wh))):
        bad.append("S8: wall differs from SPEC")
    sb = R["S8"].get("region")
    if sb is None or not (_near(sb[1], (-sh, sh)) and _near(sb[2], (-sh, sh))):
        bad.append("S8: spawn box differs from SPEC")
    g = R["S8"].get("goal_example")
    if g is None or not (abs(g[0][0]) <= sh and abs(g[1][0]) <= sh):
        bad.append("S8: example target outside the spawn box")
    obs = [v for k, v in R["S8"].items() if k.startswith("obs:")]
    if len(obs) != V("S8.n_obstacles") or any(not _near(o[2], V("S8.obstacle_radius")) for o in obs):
        bad.append("S8: obstacle count or radius differs from SPEC")
    for k, yw in enumerate((-wh, wh)):
        q = R["S8.side"].get(f"wall:{k}")
        if q is None or not _near(q[0], [yw, yw]):
            bad.append(f"S8.side: wall {k} not at y = {yw}")
    band = R["S8.side"].get("region")
    if band is None or not (_near(band[1], (-wh, wh)) and _near(band[2], V("S8.target_z_range"))):
        bad.append("S8.side: target altitude band differs from SPEC")
    gs = R["S8.side"].get("goal_example")
    if gs is None or g is None or not (_near(gs[0], [g[1][0]]) and V("S8.target_z_range")[0] <= gs[1][0] <= V("S8.target_z_range")[1]):
        bad.append("S8.side: example target inconsistent with the top view or outside the altitude range")
    sobs = [v for k, v in R["S8.side"].items() if k.startswith("obs:")]
    o0, o1 = V("S8.obstacle_z_range")
    if len(sobs) != V("S8.n_obstacles") or any(not (o0 <= o[1][1] <= o1 and _near(o[2], V("S8.obstacle_radius"))) for o in sobs):
        bad.append("S8.side: obstacle count, radius or height range differs from SPEC")
    # heights are drawn, not written: no panel carries a text that is a height
    for a in axes:
        for t in a.texts:
            if re.search(r"\bm$|^z\b", t.get_text()):
                bad.append(f"{a.get_gid()}: height written as text {t.get_text()!r}")
    # colours: roles stay apart under colour-vision deficiency
    de = L.cvd_min_delta_e([C_GOAL, C_GATE, C_CP, C_OBS_FIXED, C_MOVING])
    if de < 12:
        bad.append(f"role colours min dE {de:.1f} < 12")
    used = {c.lower() for c in (C_GOAL, C_GATE, C_CP, C_OBS_FIXED, C_OBS_EX, C_GRID, C_REGION, C_MOVING)}
    if used & {c.lower() for c in L.STACK_COLOR.values()}:
        bad.append("a scene item uses a stack colour")
    bad += L.figure_problems(fig, NAME)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    fig = build()
    bad = problems(fig)
    if a.check:
        plt.close(fig)
        for b in bad:
            print("XX", b)
        print("panels: 16; SPEC entries:", len(SPEC))
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(fig, NAME)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
