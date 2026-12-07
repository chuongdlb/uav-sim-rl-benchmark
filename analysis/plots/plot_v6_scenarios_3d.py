#!/usr/bin/env python3
"""F1 (3-D alternative): the eight benchmark scenarios as perspective 3-D views, one mplot3d panel each, 4 rows x 2 columns.

    .venv/bin/python experiments/plot_v6_scenarios_3d.py [--check]

Every number comes from the SPEC dict of experiments/plot_v6_scenarios.py (imported, so the two figures cannot disagree), and the example
draws are that module's own seeded draws. Solids are drawn at their sourced extents: gates as 1.2 x 1.2 m frames, cylinders as vertical
cylinders, S7 columns / stumps / hanging bars at their z extents, checkpoints as spheres of radius 0.6 m, the S3 path as a 3-D curve,
goals as stars at their z, the S2 goal region (a dashed outline) and the S8 target altitude band as translucent boxes. Fixed items are
solid; randomized items show their region plus one example draw. Obstacle grammar: every fixed obstacle (S7 column, stump, hanging bar,
S8 wall) is one dark tone, its kind read from its shape (height); the randomized example cylinders (S5, S6) are pale with a rim and
silhouette edges; the moving obstacles (S8) and their paths are one sage accent. The S8 walls have no sourced height, so they are
drawn as a floor outline.
Cylinders are drawn once (only the side quads that face the camera, plus a top rim), so none shows through another and none reads as hatched.
The floor grid steps by the scale bar. Layout: a 4 x 2 grid (four rows of two) of 186 pt cells; each scene is zoomed to fill its cell's width (capped in height) and centred in its cell, measured
from a render of the panel alone; titles sit at the top left of each cell and each row is as tall as its tallest scene.

--check reads the drawn geometry back from the figure's artists (Line3D data, the faces of every Poly3DCollection) and compares it with
SPEC: positions, heights, radii, extents; equal-size panels, box aspect equal to the data spans, a start marker in every panel, the example
draws' regions and keep-outs, lettering (8 pt) and printed size at 1.0 textwidth. Exit 1 on a mismatch.
Writes opendiscovery_ai/figures/scenarios_3d.{pdf,png}.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple, HandlerBase
from matplotlib.patches import Patch, Rectangle, Ellipse
from matplotlib.colors import to_rgba
from matplotlib import patheffects
from mpl_toolkits.mplot3d.art3d import Line3D, Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_v6_scenarios as P  # noqa: E402  (SPEC, the example draws and the colour roles of the 2-D figure)

L = P.L
V = P.V
NAME = "scenarios_3d"
FIG_W_PT = 372.0
C_GOAL, C_GATE, C_CP, C_GRID = P.C_GOAL, P.C_GATE, P.C_CP, P.C_GRID
C_OBS_FIXED, C_OBS_EX, C_REGION, C_MOVING = L.SCENE_OBSTACLE_FIXED, L.SCENE_OBSTACLE_EXAMPLE, L.SCENE_REGION, L.SCENE_MOVING
MOVING_EDGE = L.shade(C_MOVING, 0.35)
A_FIXED, A_EX, A_MOVING = 0.72, 0.60, 0.95     # fill alpha of fixed obstacles, example cylinders, moving obstacles (keys and drawing agree)
EX_LW = 0.4                                      # rim and silhouette edges of the example cylinders
ORDER = P.ORDER
ELEV, AZIM = 38, -62           # +y (the course direction) runs away from the viewer and to the right; +x is to the right
ZOOM = 0.98
CAM = np.array([np.cos(np.radians(ELEV)) * np.cos(np.radians(AZIM)), np.cos(np.radians(ELEV)) * np.sin(np.radians(AZIM)),
                np.sin(np.radians(ELEV))])        # unit vector from the scene to the viewer; larger dot product = nearer


HALO = [patheffects.withStroke(linewidth=2.8, foreground="white", alpha=1.0)]       # a solid white halo: the number reads as a tag over the columns behind it


def depth(x, y, z):
    return float(np.dot(CAM, (x, y, z)))


def order(ax, items):
    """Run (position, draw function) pairs far to near, each solid one zorder step above the previous (the axes use explicit zorder, so
    translucent solids blend in a painter's order); the draw functions return the artist, whose zorder is set here."""
    for k, (pos, fn) in enumerate(sorted(items, key=lambda it: depth(*it[0]))):
        a = fn()
        a.set_zorder(2.0 + k * 0.01)
        if hasattr(a, "_cap"):
            a._cap.set_zorder(2.0 + k * 0.01 + 0.005)               # the top face of a cylinder sits just above its side
        for ln in getattr(a, "_sil", []):
            ln.set_zorder(2.0 + k * 0.01 + 0.006)                   # and its two silhouette edges just above the cap
NROW, NCOL = 4, 2               # 4 x 2 grid, read row by row: S1 S2 / S3 S4 / S5 S6 / S7 S8
CELL_PT = FIG_W_PT / NCOL      # each scene is fitted and centred in its own 186 pt wide cell
AX_PT = 220.0                  # every axes is this square; neighbours overlap (axes are transparent, the scene sits inside its cell)
FILL_W = 0.96                  # a scene fills this share of its cell's width, but is never taller than its row's cap (points):
ROW_H_MAX = (66.0, 68.0, 106.0, 98.0)   # the flat scenes (rows 1-2) are width-limited; the tall obstacle scenes (rows 3-4) get the height
TITLE_PT, ROW_GAP_PT = 11.0, 2.0   # title line above each row of scenes; space between rows
LEGEND_NCOL, LEGEND_COLSP = 4, 0.8   # legend columns and their spacing (em)
LEGEND_BOX = [None]            # (x0, y0, x1, y1) of the legend in points, set by build() for --check
LEGEND_PT = 43.0               # three legend rows
SCALE_CUE = {"S1": 1.0, "S2": 1.0, "S3": 1.0, "S4": 2.0, "S5": 2.0, "S6": 2.0, "S7": 2.0, "S8": 2.0}   # length of the scale bar, m
GRID_STEP = dict(SCALE_CUE)    # one floor-grid square is the scale bar, so the grid cannot be misread as a different scale
ZTOP = {"S1": 3.6, "S2": 3.8, "S3": 1.6, "S4": 1.6, "S5": 6.2, "S6": 6.2, "S7": 4.8, "S8": 3.8}   # top of the drawn volume (m)


def extents(sc):
    """(x0, x1), (y0, y1), (z0, z1) of the drawn volume: the 2-D figure's view extents (not widened to squares) and the floor to ZTOP."""
    x0, x1, y0, y1 = P.VIEW[sc]
    return (x0, x1), (y0, y1), (0.0, ZTOP[sc])


# ----------------------------------------------------------------------------------------------------------------------- solids
def _tag(a, gid):
    a.set_gid(gid)
    return a


def box(ax, xr, yr, zr, gid, color, alpha, edge=None):
    (x0, x1), (y0, y1), (z0, z1) = xr, yr, zr
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    p = Poly3DCollection([[c[i] for i in face] for face in f], facecolor=to_rgba(color, alpha), edgecolor=edge or to_rgba(color, 0.9),
                         linewidths=0.5, linestyles=(0, (2, 2)) if edge is None else "-")
    p.set_zorder(15)
    ax.add_collection3d(_tag(p, gid))
    return p


def cylinder(ax, cx, cy, r, z0, z1, gid, **kw):
    """A vertical cylinder drawn once: only the side quads that face the camera are kept (the far half would show through a translucent
    near half and read as hatching). Vertices at multiples of 22.5 deg, and the kept quads span exactly 180 deg, so the two outermost
    vertices are the diameter: cylinder_geometry() reads the centre and radius back from them."""
    th = np.linspace(0, 2 * np.pi, 17)
    X = np.array([cx + r * np.cos(th)] * 2)
    Y = np.array([cy + r * np.sin(th)] * 2)
    Z = np.array([np.full_like(th, z0), np.full_like(th, z1)])
    mid = (th[:-1] + th[1:]) / 2
    keep = [j for j in range(len(th) - 1) if np.dot((np.cos(mid[j]), np.sin(mid[j])), CAM[:2]) > 0]    # outward normal toward the viewer
    edge, lw = kw.pop("edge", "none"), kw.pop("lw", 0.0)             # the outline goes on the top rim only: edges on every side quad read as hatching
    silhouette = kw.pop("silhouette", False)                         # two vertical lines at the outermost vertices outline the body
    c = _tag(_surface(ax, X, Y, Z, keep=keep, **kw), gid)
    ax.add_collection3d(c)
    cap = Poly3DCollection([[(cx + r * np.cos(t), cy + r * np.sin(t), z1) for t in th[:-1]]], facecolor=to_rgba(kw["color"], kw["alpha"]),
                           edgecolor=edge, linewidths=lw)
    ax.add_collection3d(_tag(cap, f"cap:{gid}"))
    c._cap = cap
    if silhouette and edge != "none":                                # untagged lines, so read_back ignores them
        c._sil = [ax.plot([cx + r * np.cos(t)] * 2, [cy + r * np.sin(t)] * 2, [z0, z1], color=edge, lw=lw, zorder=2.5)[0]
                  for t in (th[keep[0]], th[keep[-1] + 1])]
    return c


def cylinder_geometry(v):
    """(cx, cy, r, (z0, z1)) of a culled cylinder from its drawn vertices (N, 3): the diameter is the longest horizontal chord between
    two vertices, the centre its midpoint."""
    xy = np.unique(np.round(v[:, :2], 9), axis=0)
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    i, j = np.unravel_index(np.argmax(d), d.shape)
    return (xy[i, 0] + xy[j, 0]) / 2, (xy[i, 1] + xy[j, 1]) / 2, d[i, j] / 2, (v[:, 2].min(), v[:, 2].max())


def sphere(ax, cx, cy, cz, r, gid, **kw):
    u = np.linspace(0, 2 * np.pi, 13)
    v = np.linspace(0, np.pi, 7)
    X = cx + r * np.outer(np.cos(u), np.sin(v))
    Y = cy + r * np.outer(np.sin(u), np.sin(v))
    Z = cz + r * np.outer(np.ones_like(u), np.cos(v))
    c = _tag(_surface(ax, X, Y, Z, **kw), gid)
    ax.add_collection3d(c)
    return c


def _surface(ax, X, Y, Z, color, alpha, edge="none", lw=0.0, keep=None):
    """A quad-mesh Poly3DCollection from grid arrays (what plot_surface builds, without adding it to the axes' autoscale); keep lists the
    columns of quads to draw (default all)."""
    quads = []
    for i in range(X.shape[0] - 1):
        for j in (range(X.shape[1] - 1) if keep is None else keep):
            quads.append([(X[i, j], Y[i, j], Z[i, j]), (X[i + 1, j], Y[i + 1, j], Z[i + 1, j]),
                          (X[i + 1, j + 1], Y[i + 1, j + 1], Z[i + 1, j + 1]), (X[i, j + 1], Y[i, j + 1], Z[i, j + 1])])
    return Poly3DCollection(quads, facecolor=to_rgba(color, alpha), edgecolor=edge, linewidths=lw)


def star(ax, x, y, z, gid, filled=True):
    ax.plot([x], [y], [z], marker="*", ls="", markersize=8, markerfacecolor=C_GOAL if filled else "white", markeredgecolor=C_GOAL,
            markeredgewidth=0.7, gid=gid, zorder=20)
    ax.plot([x, x], [y, y], [0.0, z], color=C_GOAL, lw=0.4, ls=(0, (1, 1.5)), zorder=3)         # drop line to the floor, reading aid only


def start(ax):
    sx, sy = V("start_xy")
    ax.plot([sx], [sy], [V("start_z")], marker="^", ls="", color="black", markersize=4.5, gid="start", zorder=21)


def gate(ax, x, y, zc, w, h, i):
    face = [(x - w / 2, y, zc - h / 2), (x + w / 2, y, zc - h / 2), (x + w / 2, y, zc + h / 2), (x - w / 2, y, zc + h / 2)]
    p = Poly3DCollection([face], facecolor=to_rgba(C_GATE, 0.18), edgecolor=C_GATE, linewidths=1.6)
    ax.add_collection3d(_tag(p, f"gate:{i}"))
    ax.text(x, y, zc + h / 2 + 0.15, str(i + 1), ha="center", va="bottom", fontsize=L.FONT, color=C_GATE, zorder=30,
            path_effects=HALO)                                    # a white halo keeps the number readable over the columns behind it
    return p


def gate_items(ax):
    """(position, draw function) pairs of the four gates, for order(); S6 sorts them together with its cylinders."""
    w, h, zc = V("S4.gate_width"), V("S4.gate_height"), V("S4.gate_z")
    return [((x, y, zc), (lambda x=x, y=y, i=i: gate(ax, x, y, zc, w, h, i))) for i, (x, y) in enumerate(V("S4.gates_xy"))]


def gates(ax, extra=()):
    zc = V("S4.gate_z")
    order(ax, gate_items(ax) + list(extra))
    pts = [(V("start_xy")[0], V("start_xy")[1], V("start_z"))] + [(x, y, zc) for x, y in V("S4.gates_xy")]
    ax.plot(*zip(*pts), color=C_GATE, lw=0.5, ls=(0, (1.5, 2)), gid="route", zorder=3)


def floor(ax, sc):
    (x0, x1), (y0, y1), _ = extents(sc)
    ax.add_collection3d(Poly3DCollection([[(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]], facecolor=to_rgba(L.SCENE_FLOOR, 0.7),
                                         edgecolor="none", zorder=0))
    st = GRID_STEP[sc]
    for xv in np.arange(np.ceil(x0 / st) * st, x1 + 1e-9, st):
        ax.plot([xv, xv], [y0, y1], [0, 0], color=C_GRID, lw=0.4, zorder=1)
    for yv in np.arange(np.ceil(y0 / st) * st, y1 + 1e-9, st):
        ax.plot([x0, x1], [yv, yv], [0, 0], color=C_GRID, lw=0.4, zorder=1)
    L0 = SCALE_CUE[sc]                                               # scale cue: a bar of known length on the floor, front-right corner
    ax.plot([x1 - 0.3 - L0, x1 - 0.3], [y0 + 0.3] * 2, [0, 0], color="black", lw=1.4, gid="scale", zorder=22)
    ax.text(x1 - 0.3, y0 + 0.3, 0.0, f"\u2009\u2009{L0:g} m", ha="left", va="center", fontsize=L.FONT, zorder=30)   # right of the bar: clear of the start marker at the front left


# --------------------------------------------------------------------------------------------------------------------------- panels
def draw(ax, sc):
    (x0, x1), (y0, y1), (z0, z1) = extents(sc)
    ax.set_axis_off()
    ax.computed_zorder = False
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0), zoom=ZOOM)
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_gid(sc)
    floor(ax, sc)
    if sc == "S1":
        star(ax, *V("S1.goal_xy"), V("S1.goal_z"), "goal")
    elif sc == "S2":
        box(ax, V("S2.region_x"), V("S2.region_y"), V("S2.goal_z_range"), "region", C_REGION, 0.0)       # a dashed outline, no fill
        x, y = P.example_s2()
        star(ax, x, y, P.example_s2_z(), "goal_example", filled=False)
    elif sc == "S3":
        ax_, ay_ = V("S3.amp_xy")
        T = V("S3.period_s")
        t = np.linspace(0, T, 401)
        w = 2 * np.pi / T
        ax.plot(ax_ * np.sin(w * t), ay_ * np.sin(2 * w * t), np.full_like(t, V("S3.z")), color=C_GOAL, lw=1.5, gid="path", zorder=5)
    elif sc == "S4":
        gates(ax)
    elif sc in ("S5", "S6"):
        z0c, z1c = V(f"{sc}.cylinder_z")
        items = [((x, y, (z0c + z1c) / 2), (lambda x=x, y=y, r=r, i=i: cylinder(ax, x, y, r, z0c, z1c, f"obs:{i}", color=C_OBS_EX, alpha=A_EX,
                                                                                edge=C_REGION, lw=EX_LW, silhouette=True)))
                 for i, (x, y, r) in enumerate(P.example_s5() if sc == "S5" else P.example_s6())]
        if sc == "S5":
            order(ax, items)
            star(ax, *V("S5.goal_xy"), V("S5.goal_z"), "goal")
        else:
            gates(ax, items)                                           # gates and cylinders in one far-to-near order
    elif sc == "S7":
        zr = {"column": V("S7.column_z"), "stump": V("S7.stump_z"), "bar": V("S7.bar_z")}
        items = []
        for i, (x, y, r, kind) in enumerate(V("S7.obstacles")):
            kw = dict(color=C_OBS_FIXED, alpha=A_FIXED)                        # one tone for every fixed kind; the z extent tells them apart
            z0o, z1o = zr[kind]
            items.append(((x, y, (z0o + z1o) / 2), lambda x=x, y=y, r=r, i=i, kind=kind, kw=kw: cylinder(ax, x, y, r, *zr[kind],
                                                                                                f"obs:{i}:{kind}", **kw)))
        for i, (x, y, z) in enumerate(V("S7.checkpoints_xyz")):
            items.append(((x, y, z), lambda x=x, y=y, z=z, i=i: sphere(ax, x, y, z, V("S7.checkpoint_radius"), f"cp:{i}", color=C_CP,
                                                                     alpha=0.9)))
            ax.text(x, y, z, str(i + 1), ha="center", va="center", fontsize=L.FONT, zorder=30)      # the number is inside its sphere (8 pt digit in a 8.5 pt disc), not over the columns behind it
        order(ax, items)
    elif sc == "S8":
        wh, sh = V("S8.wall_half"), V("S8.spawn_half")
        sq = [(-wh, -wh), (wh, -wh), (wh, wh), (-wh, wh), (-wh, -wh)]
        ax.plot([p[0] for p in sq], [p[1] for p in sq], [0.0] * 5, color=C_OBS_FIXED, lw=1.2, gid="wall", zorder=4)   # no sourced wall height
        ax.plot([-sh, sh, sh, -sh, -sh], [-sh, -sh, sh, sh, -sh], [0.0] * 5, color=C_GOAL, lw=0.6, ls=(0, (2, 2)), gid="spawn", zorder=4)
        box(ax, (-wh, wh), (-wh, wh), V("S8.target_z_range"), "region", C_GOAL, 0.08)
        tgt, hd, sp, osc, orb = P.example_s8()
        tz, oz = P.example_s8_z()
        r = V("S8.obstacle_radius")
        order(ax, [((x, y, z), lambda x=x, y=y, z=z, i=i: sphere(ax, x, y, z, r, f"obs:{i}", color=C_MOVING, alpha=A_MOVING, edge=MOVING_EDGE,
                                                                 lw=0.15)) for i, ((x, y), z) in enumerate(zip(P.s8_obstacle_xy(), oz))])
        for i, (c, u, amp) in enumerate(osc):
            ax.plot([c[0] - amp * u[0], c[0] + amp * u[0]], [c[1] - amp * u[1], c[1] + amp * u[1]], [oz[i]] * 2, color=C_MOVING, lw=0.6,
                    ls=(0, (1.5, 1.5)), gid=f"path:{i}", zorder=3)
        th = np.linspace(0, 2 * np.pi, 49)
        for i, (c, rad, a0) in enumerate(orb):
            ax.plot(c[0] + rad * np.cos(th), c[1] + rad * np.sin(th), np.full_like(th, oz[5 + i]), color=C_MOVING, lw=0.6,
                    ls=(0, (1.5, 1.5)), gid=f"path:{5 + i}", zorder=3)
        star(ax, tgt[0], tgt[1], tz, "goal_example", filled=False)
    start(ax)


def scene_box(fig, ax):
    """(x0, y0, x1, y1) in points from the axes' lower-left corner: the inked area of this panel alone (scene, lettering, markers),
    read from a transparent render. mplot3d reports no usable extent for its collections and texts, so the pixels are measured."""
    others = [a for a in fig.axes if a is not ax]
    for a in others:
        a.set_visible(False)
    fc = fig.patch.get_facecolor()
    fig.patch.set_facecolor("none")
    fig.canvas.draw()
    ink = np.asarray(fig.canvas.buffer_rgba())[:, :, 3] > 8
    fig.patch.set_facecolor(fc)
    for a in others:
        a.set_visible(True)
    rows, cols = np.nonzero(ink)
    n = ink.shape[0]
    p = ax.get_window_extent(fig.canvas.get_renderer())
    k = 72.0 / fig.dpi
    return ((cols.min() - p.x0) * k, (n - 1 - rows.max() - p.y0) * k, (cols.max() + 1 - p.x0) * k, (n - rows.min() - p.y0) * k)


class CylKey:
    """Legend handle of the 'fixed obstacle, wall' key: a small dark cylinder (the S7 columns) and a short wall line (the S8 wall), one tone."""


class HandlerCyl(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        w, h = 4.4, height * 1.5                                    # cylinder icon: body, a lighter top, the lower rim
        y0 = ydescent + 0.5 * (height - h)
        body = Rectangle((xdescent, y0 + 1.0), w, h - 2.0, facecolor=to_rgba(C_OBS_FIXED, A_FIXED), edgecolor="none", transform=trans)
        low = Ellipse((xdescent + w / 2, y0 + 1.0), w, 2.0, facecolor=to_rgba(C_OBS_FIXED, A_FIXED), edgecolor="none", transform=trans)
        top = Ellipse((xdescent + w / 2, y0 + h - 1.0), w, 2.0, facecolor=to_rgba(L.shade(C_OBS_FIXED, 0.45), 1.0), edgecolor=C_OBS_FIXED,
                      lw=0.4, transform=trans)
        wall = Line2D([xdescent + w + 2.6, xdescent + width], [y0 + 0.5 * h] * 2, color=C_OBS_FIXED, lw=1.2, transform=trans)
        return [body, low, top, wall]


def legend_keys():
    """(handles, labels) of the 10 legend keys in reading order (four columns, three rows): goals, then course items, then the obstacles.
    "fixed obstacle, wall" is one key with two glyphs (a tuple handle): the S7 column, stump and hanging bar and the S8 wall are one tone."""
    star = lambda fill: Line2D([], [], marker="*", ls="", markersize=8, markerfacecolor=C_GOAL if fill else "white", markeredgecolor=C_GOAL,
                               markeredgewidth=0.7)
    fixed = CylKey()
    keys = [
        (Line2D([], [], marker="^", ls="", color="black", markersize=4.5), "start"),
        (star(True), "fixed goal"),
        (star(False), "example goal"),
        (Patch(facecolor="none", edgecolor=to_rgba(C_REGION, 0.9), lw=0.8, ls=(0, (2, 2))), "sampling region"),
        (Line2D([], [], color=C_GOAL, lw=1.5), "reference path"),
        (Patch(facecolor=to_rgba(C_GATE, 0.18), edgecolor=C_GATE, lw=1.6), "gate, 1.2 m"),
        (Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=to_rgba(C_CP, 0.9), markeredgecolor=C_CP), "checkpoint, r 0.6 m"),
        (fixed, "fixed obstacle, wall"),
        (Patch(facecolor=to_rgba(C_OBS_EX, A_EX), edgecolor=C_REGION, lw=max(EX_LW, 0.5)), "example obstacle"),
        (Line2D([], [], marker="o", ls=(0, (1.5, 1.5)), markersize=6, color=C_MOVING, lw=0.6, markerfacecolor=to_rgba(C_MOVING, A_MOVING),
                markeredgecolor=MOVING_EDGE, markeredgewidth=0.5), "moving obstacle"),
    ]
    return [k[0] for k in keys], [k[1] for k in keys]


def build():
    L.style()
    W = FIG_W_PT
    H0 = 2 * AX_PT + 200                                               # scratch height for measuring; the real one is set below
    fig = plt.figure(figsize=(W / 72, H0 / 72))
    axes = []
    for sc in ORDER:
        ax = fig.add_axes([(W - AX_PT) / 2 / W, (H0 - AX_PT) / 2 / H0, AX_PT / W, AX_PT / H0], projection="3d")
        ax.patch.set_visible(False)
        ax.set_proj_type("persp", focal_length=0.6)
        draw(ax, sc)
        axes.append(ax)
    for k, ax in enumerate(axes):       # zoom each scene to fill its cell's width, capped in height (the projection scales with the zoom)
        x0, y0, x1, y1 = scene_box(fig, ax)
        s = min(FILL_W * CELL_PT / (x1 - x0), ROW_H_MAX[k // NCOL] / (y1 - y0))
        (a0, a1), (b0, b1), (c0, c1) = ax.get_xlim(), ax.get_ylim(), ax.get_zlim()
        ax.set_box_aspect((a1 - a0, b1 - b0, c1 - c0), zoom=ZOOM * s)
    boxes = [scene_box(fig, ax) for ax in axes]
    row_h = [max(b[3] - b[1] for b in boxes[NCOL * r:NCOL * r + NCOL]) for r in range(NROW)]
    row_top = [2.0 + sum(TITLE_PT + h + ROW_GAP_PT for h in row_h[:r]) for r in range(NROW)]   # from the figure top
    H = row_top[-1] + TITLE_PT + row_h[-1] + LEGEND_PT
    fig.set_size_inches(W / 72, H / 72)
    for k, (ax, sc, b) in enumerate(zip(axes, ORDER, boxes)):
        r, c = divmod(k, NCOL)
        top = H - row_top[r]                                               # top of this row's title line
        cx, cy = (c + 0.5) * CELL_PT, top - TITLE_PT - row_h[r] / 2        # centre of the cell's scene area
        left, bottom = cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2
        ax.set_position([left / W, bottom / H, AX_PT / W, AX_PT / H])
        fig.text((c * CELL_PT + 2) / W, top / H, P.TITLES[sc], ha="left", va="top", fontsize=L.FONT, gid=f"title:{sc}")
    handles, labels = legend_keys()
    leg, _ = L.legend_rows(fig, [handles], ncol=LEGEND_NCOL, bottom=0.0, columnspacing=LEGEND_COLSP, labels=[labels],
                           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25), CylKey: HandlerCyl()})
    fig.canvas.draw()
    LEGEND_BOX[:] = [leg.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).extents * 72.0]
    return fig


# ----------------------------------------------------------------------------------------------------------------------- check
def read_back(fig):
    """{panel: {gid: payload}} from the artists: Line3D -> ('line', xs, ys, zs, marker); Poly3DCollection -> ('poly', (N, 3) vertices of all
    faces, number of faces)."""
    out = {}
    for ax in fig.axes:
        d = {}
        for a in ax.lines:
            g = a.get_gid()
            if g and isinstance(a, Line3D):
                xs, ys, zs = (np.asarray(v, float) for v in a.get_data_3d())
                d[g] = ("line", xs, ys, zs, a.get_marker())
        for c in ax.collections:
            g = c.get_gid()
            if g and isinstance(c, Poly3DCollection):
                faces = np.asarray(c._faces, float)
                d[g] = ("poly", faces.reshape(-1, 3), faces.shape[0])
        out[ax.get_gid()] = d
    return out


def _rgba(c):
    return np.asarray(to_rgba(c), float)


def drawn_colours(fig):
    """{panel: {gid: rgba}} read from the artists: the fill of every Poly3DCollection, the colour of every tagged Line3D. read_back() is
    the geometry; this is the colour grammar (fixed obstacles, example cylinders, moving obstacles, the region outline)."""
    out = {}
    for ax in fig.axes:
        d = {}
        for a in ax.lines:
            if a.get_gid() and isinstance(a, Line3D):
                d[a.get_gid()] = _rgba(a.get_color())
        for c in ax.collections:
            if c.get_gid() and isinstance(c, Poly3DCollection):
                d[c.get_gid()] = np.asarray(getattr(c, "_facecolor3d", c.get_facecolor()), float).reshape(-1, 4)[0]
        out[ax.get_gid()] = d
    return out


def legend_keys_read(fig):
    """{label: (rgba of the key's fill or colour, dashed outline?)} from the figure legend's own handles, plus the colours of every line glyph
    in the legend (a tuple handle's second glyph is not in legend_handles)."""
    leg = fig.legends[0]
    keys = {}
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        if not t.get_text().strip():
            continue
        if hasattr(h, "get_markerfacecolor") and h.get_marker() not in (None, "None", ""):
            col = _rgba(h.get_markerfacecolor())
        elif hasattr(h, "get_color"):
            col = _rgba(h.get_color())
        else:
            col = np.asarray(h.get_facecolor(), float)
        dashed = getattr(h, "_unscaled_dash_pattern", (0, None))[1] is not None      # a legend proxy patch keeps its dashes only here
        keys[t.get_text()] = (col, dashed)
    return keys, [_rgba(ln.get_color()) for ln in leg.findobj(Line2D)]


def colour_problems(fig):
    """Every legend key must match what is drawn, and what is drawn must be the grammar: ONE tone for every fixed obstacle (S7 column /
    stump / hanging bar and the S8 wall, the wall's key glyph too), the pale fill for every example cylinder, the sage for every moving
    obstacle and its path, and an outline-only sampling region. A key and its drawing that disagree fail here."""
    bad = []
    D = drawn_colours(fig)
    keys, glyphs = legend_keys_read(fig)
    want = {"fixed obstacle, wall": None, "example obstacle": None, "moving obstacle": None, "sampling region": None}
    gone = [k for k in ("column", "stump", "hanging bar", "wall") if k in keys]
    if gone or any(k not in keys for k in want) or len(keys) != 10:
        bad.append(f"legend keys {sorted(keys)}: expected the 10 keys of the grammar (no {gone or 'column / stump / hanging bar / wall'} key, "
                   f"one 'fixed obstacle, wall')")
        return bad
    same = lambda a, b: np.allclose(a, b, atol=1e-6)  # noqa: E731
    fixed = [v for k, v in D["S7"].items() if k.startswith("obs:")]
    if not fixed or not all(same(c, _rgba(C_OBS_FIXED) * [1, 1, 1, 0] + [0, 0, 0, A_FIXED]) for c in fixed):
        bad.append("S7: a fixed obstacle is not the one fixed-obstacle tone")
    if not same(D["S8"]["wall"], _rgba(C_OBS_FIXED)):
        bad.append("S8: the wall is not the fixed-obstacle tone")
    if not same(keys["fixed obstacle, wall"][0], fixed[0]):
        bad.append("legend key 'fixed obstacle, wall' differs from the S7 fixed obstacles it stands for")
    if not any(same(g, D["S8"]["wall"]) for g in glyphs):
        bad.append("legend key 'fixed obstacle, wall' carries no line glyph in the wall colour")
    ex = [v for sc in ("S5", "S6") for k, v in D[sc].items() if k.startswith("obs:")]
    if not ex or not all(same(c, ex[0]) for c in ex) or not same(ex[0], _rgba(C_OBS_EX) * [1, 1, 1, 0] + [0, 0, 0, A_EX]):
        bad.append("S5 / S6: an example cylinder is not the pale example fill")
    if not same(keys["example obstacle"][0], ex[0]):
        bad.append("legend key 'example obstacle' differs from the example cylinders")
    mv = [v for k, v in D["S8"].items() if k.startswith("obs:")]
    pa = [v for k, v in D["S8"].items() if k.startswith("path:")]
    if len(mv) != V("S8.n_obstacles") or not all(same(c, _rgba(C_MOVING) * [1, 1, 1, 0] + [0, 0, 0, A_MOVING]) for c in mv):
        bad.append("S8: a moving obstacle is not the moving-obstacle accent")
    if len(pa) != V("S8.n_obstacles") or not all(same(c, _rgba(C_MOVING)) for c in pa):
        bad.append("S8: a moving obstacle's path is not the moving-obstacle accent")
    if not same(keys["moving obstacle"][0], mv[0]) or not any(same(g, pa[0]) for g in glyphs):
        bad.append("legend key 'moving obstacle' differs from the S8 spheres or their paths")
    reg = D["S2"]["region"]
    if reg[3] != 0.0:
        bad.append("S2: the sampling region is filled, not an outline")
    if keys["sampling region"][0][3] != 0.0 or not keys["sampling region"][1]:
        bad.append("legend key 'sampling region' is not a dashed outline")
    return bad


def bbox(v):
    return np.array([v[:, 0].min(), v[:, 0].max()]), np.array([v[:, 1].min(), v[:, 1].max()]), np.array([v[:, 2].min(), v[:, 2].max()])


def _near(a, b, tol=1e-9):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0)


def problems(fig):
    bad = []
    axes = list(fig.axes)
    if len(axes) != 8 or [a.get_gid() for a in axes] != ORDER:
        return [f"expected eight 3-D panels S1..S8, found {[a.get_gid() for a in axes]}"]
    p0 = axes[0].get_position()
    for a in axes:
        pos = a.get_position()
        if not (abs(pos.width - p0.width) < 1e-9 and abs(pos.height - p0.height) < 1e-9):
            bad.append(f"{a.get_gid()}: panel differs in size")
        (x0, x1), (y0, y1), (z0, z1) = a.get_xlim(), a.get_ylim(), a.get_zlim()
        ba, span = np.array(a.get_box_aspect()), np.array((x1 - x0, y1 - y0, z1 - z0))
        if not np.allclose(ba / ba.max(), span / span.max()):         # get_box_aspect is scaled by the zoom, so compare ratios
            bad.append(f"{a.get_gid()}: box aspect {ba} is not the data span ratio {span}")
    R = read_back(fig)
    sx, sy, sz = V("start_xy")[0], V("start_xy")[1], V("start_z")
    for sc in ORDER:
        s = R[sc].get("start")
        if s is None or not (_near(s[1], [sx]) and _near(s[2], [sy]) and _near(s[3], [sz]) and s[4] == "^"):
            bad.append(f"{sc}: start marker missing or not at ({sx}, {sy}, {sz})")
        sc_ = R[sc].get("scale")
        if sc_ is None or not _near(abs(sc_[1][1] - sc_[1][0]), SCALE_CUE[sc]):
            bad.append(f"{sc}: scale cue is not {SCALE_CUE[sc]} m long")
    # goals
    for sc in ("S1", "S5"):
        g = R[sc].get("goal")
        want = (*V(f"{sc}.goal_xy"), V(f"{sc}.goal_z"))
        if g is None or not _near([g[1][0], g[2][0], g[3][0]], want):
            bad.append(f"{sc}: goal not at {want}")
    r = R["S2"].get("region")
    if r is None or not all(_near(b, w) for b, w in zip(bbox(r[1]), (V("S2.region_x"), V("S2.region_y"), V("S2.goal_z_range")))):
        bad.append("S2: goal region box differs from SPEC")
    g = R["S2"].get("goal_example")
    if g is None or not (V("S2.region_x")[0] <= g[1][0] <= V("S2.region_x")[1] and V("S2.region_y")[0] <= g[2][0] <= V("S2.region_y")[1]
                         and V("S2.goal_z_range")[0] <= g[3][0] <= V("S2.goal_z_range")[1]):
        bad.append("S2: example goal outside its region box")
    # S3 curve
    p = R["S3"].get("path")
    if p is None:
        bad.append("S3: path missing")
    else:
        ax_, ay_ = V("S3.amp_xy")
        T = V("S3.period_s")
        t = np.linspace(0, T, len(p[1]))
        w = 2 * np.pi / T
        if not (_near(p[1], ax_ * np.sin(w * t)) and _near(p[2], ay_ * np.sin(2 * w * t)) and _near(p[3], V("S3.z"))):
            bad.append("S3: path differs from x = 2 sin(wt), y = 1.5 sin(2wt), z = 1.0")
    # gates
    for sc in ("S4", "S6"):
        for i, (x, y) in enumerate(V("S4.gates_xy")):
            g = R[sc].get(f"gate:{i}")
            zc, h, w = V("S4.gate_z"), V("S4.gate_height"), V("S4.gate_width")
            if g is None or g[2] != 1 or not all(_near(b, v) for b, v in zip(bbox(g[1]), ((x - w / 2, x + w / 2), (y, y), (zc - h / 2, zc + h / 2)))):
                bad.append(f"{sc}: gate {i + 1} is not a {w} x {h} m frame at ({x}, {y}, {zc})")
    # cylinders: S5 / S6 example draw, equal to the 2-D figure's draw, heights from SPEC, region, radius, keep-out
    for sc, ex, avoid in (("S5", P.example_s5(), [V("start_xy"), V("S5.goal_xy")]), ("S6", P.example_s6(), [V("start_xy")] + list(V("S4.gates_xy")))):
        xr, yr = V(f"{sc}.region_xy")
        r0, r1 = V(f"{sc}.radius_range")
        obs = [R[sc].get(f"obs:{i}") for i in range(V(f"{sc}.n_obstacles"))]
        if any(o is None for o in obs) or sum(1 for k in R[sc] if k.startswith("obs:")) != V(f"{sc}.n_obstacles"):
            bad.append(f"{sc}: not {V(f'{sc}.n_obstacles')} example cylinders")
            continue
        for (cx, cy, rad), o in zip(ex, obs):
            gx, gy, gr, gz = cylinder_geometry(o[1])
            if not (_near([gx, gy, gr], [cx, cy, rad]) and _near(gz, V(f"{sc}.cylinder_z"))):
                bad.append(f"{sc}: cylinder at ({cx:.2f}, {cy:.2f}) differs from the example draw or from z {V(f'{sc}.cylinder_z')}")
            if not (xr[0] <= cx <= xr[1] and yr[0] <= cy <= yr[1] and r0 - 1e-12 <= rad <= r1 + 1e-12):
                bad.append(f"{sc}: cylinder at ({cx:.2f}, {cy:.2f}) outside its region or radius range")
            if any(np.hypot(cx - a[0], cy - a[1]) < V(f"{sc}.keepout") - 1e-9 for a in avoid):
                bad.append(f"{sc}: cylinder at ({cx:.2f}, {cy:.2f}) inside the keep-out")
    # S7
    for i, (x, y, z) in enumerate(V("S7.checkpoints_xyz")):
        c = R["S7"].get(f"cp:{i}")
        rr = V("S7.checkpoint_radius")
        if c is None or not all(_near(b, (v - rr, v + rr)) for b, v in zip(bbox(c[1]), (x, y, z))):
            bad.append(f"S7: checkpoint {i + 1} is not a sphere of radius {rr} at ({x}, {y}, {z})")
    zr = {"column": V("S7.column_z"), "stump": V("S7.stump_z"), "bar": V("S7.bar_z")}
    for i, (x, y, r, kind) in enumerate(V("S7.obstacles")):
        o = R["S7"].get(f"obs:{i}:{kind}")
        if o is None or not (_near(cylinder_geometry(o[1])[:3], (x, y, r)) and _near(cylinder_geometry(o[1])[3], zr[kind])):
            bad.append(f"S7: obstacle {i} ({kind}) is not at ({x}, {y}) radius {r}, z {zr[kind]}")
    if sum(1 for k in R["S7"] if k.startswith("obs:")) != 28:
        bad.append("S7: not 28 obstacles")
    # S8
    wh, sh = V("S8.wall_half"), V("S8.spawn_half")
    w = R["S8"].get("wall")
    if w is None or not (_near([w[1].min(), w[1].max(), w[2].min(), w[2].max()], [-wh, wh, -wh, wh]) and _near(w[3], 0.0)):
        bad.append("S8: wall outline differs from SPEC (+-5 at the floor)")
    s = R["S8"].get("spawn")
    if s is None or not _near([s[1].min(), s[1].max(), s[2].min(), s[2].max()], [-sh, sh, -sh, sh]):
        bad.append("S8: spawn box differs from SPEC")
    b = R["S8"].get("region")
    if b is None or not all(_near(a, c) for a, c in zip(bbox(b[1]), ((-wh, wh), (-wh, wh), V("S8.target_z_range")))):
        bad.append("S8: target altitude band differs from SPEC")
    g = R["S8"].get("goal_example")
    if g is None or not (abs(g[1][0]) <= sh and abs(g[2][0]) <= sh and V("S8.target_z_range")[0] <= g[3][0] <= V("S8.target_z_range")[1]):
        bad.append("S8: example target outside the spawn box or the altitude band")
    xy, oz = P.s8_obstacle_xy(), P.example_s8_z()[1]
    o0, o1 = V("S8.obstacle_z_range")
    for i, ((x, y), z) in enumerate(zip(xy, oz)):
        o = R["S8"].get(f"obs:{i}")
        r = V("S8.obstacle_radius")
        if o is None or not all(_near(a, (v - r, v + r)) for a, v in zip(bbox(o[1]), (x, y, z))) or not (o0 <= z <= o1):
            bad.append(f"S8: obstacle {i} is not a sphere of radius {r} at ({x:.2f}, {y:.2f}, {z:.2f}) inside z {o0} to {o1}")
    if sum(1 for k in R["S8"] if k.startswith("obs:")) != V("S8.n_obstacles"):
        bad.append("S8: not 10 obstacles")
    for sc in ORDER:                      # every cylinder is drawn once: half the side quads, all facing the viewer (none seen through another)
        if sc == "S8":
            continue
        for k, v in R[sc].items():
            if v[0] == "poly" and k.startswith("obs:"):
                cx, cy, r, _ = cylinder_geometry(v[1])
                f = v[1].reshape(-1, 4, 3)
                toward = [float(np.dot(q[:, :2].mean(axis=0) - (cx, cy), CAM[:2])) > 0 for q in f]
                if len(f) != 8 or not all(toward):
                    bad.append(f"{sc}: {k} is not drawn once (8 side quads facing the viewer expected, found {len(f)}, {sum(toward)} facing)")
    for sc in ORDER:                      # the floor grid steps by the scale bar
        if GRID_STEP[sc] != SCALE_CUE[sc]:
            bad.append(f"{sc}: grid step {GRID_STEP[sc]} m is not the scale bar {SCALE_CUE[sc]} m")
    lg = LEGEND_BOX[0]
    if lg is None or lg[0] < -1e-6 or lg[2] > FIG_W_PT + 1e-6 or lg[3] - 0.0 > LEGEND_PT:
        bad.append(f"legend {lg} does not fit the page width {FIG_W_PT} pt and its {LEGEND_PT} pt band")
    de = L.cvd_min_delta_e([C_GOAL, C_GATE, C_CP, C_OBS_FIXED, C_MOVING])
    if de < 12:
        bad.append(f"role colours min dE {de:.1f} < 12")
    bad += colour_problems(fig)
    bad += L.lettering_problems(fig)
    if abs(fig.get_figwidth() * 72 - FIG_W_PT) > 1e-6:      # saved uncropped (a tight crop of 3-D axes also counts the unprojected data), so the
        bad.append(f"figure is {fig.get_figwidth() * 72:.1f} pt wide, not {FIG_W_PT} pt")    # printed size is 8 pt x 372 / 372 = 8 pt
    return bad


def save(fig):
    """PDF and PNG of the page-width figure, uncropped: mplot3d's tight bounding box counts the unprojected data and would widen the page."""
    os.makedirs(L.FIGDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(L.FIGDIR, f"{NAME}.{ext}"), dpi=300)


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
        print("panels: 8 (3-D); SPEC entries:", len(P.SPEC))
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    save(fig)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
