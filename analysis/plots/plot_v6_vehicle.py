#!/usr/bin/env python3
"""Vehicle schematic (the PI 2026-11-23): the reference vehicle of Table 1's shared block, drawn in perspective with its body frame.

    .venv/bin/python experiments/plot_v6_vehicle.py          # write opendiscovery_ai/figures/vehicle_frame.{pdf,png} and vehicle_frame_wide.{pdf,png}
    .venv/bin/python experiments/plot_v6_vehicle.py --check  # lettering, one 8 pt size, no title, printed size at 223 pt and 372 pt

An X-configuration quadrotor: four rotors at a distance l = 0.05 m from the centre of mass, each at 45 degrees to the body x axis
(rotor offsets (+-l/sqrt 2, +-l/sqrt 2); the contract's "arm 0.05 m physical" is the centre-to-rotor distance, PROTOCOL.md "The contract",
projectairsim_envs/airframe.py ARM, "centre to rotor"; the roll and pitch authority targets use arm/sqrt 2, v6_contract.alpha_targets).
Frames: the harness's hub frame is right-handed and z up; on ProjectAirSim the NED world and FRD body are rotated 180 deg about x to it
(client_shim.py: x forward, y left, z up in the body), and the other four stacks are z up natively. World frame O_W with z_W up, gravity
along -z_W. Body frame O_B at the centre of mass: x_B forward, y_B left, z_B up. The vehicle is drawn level, its body axes along the
world axes; the tilt limit of 1.2 rad is a small side view beside it: an upright reference line (dotted) and the limit line (dashed) with the arc between them, no z_W or z_B labels, labelled
"tilt limit 1.2 rad" with no formula (the paper's Table 1 calls it the combined roll-pitch tilt; the stacks compute it as sqrt(roll^2 + pitch^2),
Flightmare as acos(cos pitch cos roll), equal for a single-axis tilt). Only quantities the paper uses are lettered, in its own words and
values (mass, arm, inertia, thrust-to-weight, hover at the neutral action, tilt limit, gravity); the frame names are defined by the caption.
The four rotor thrust arrows are unlabelled but for one "rotor thrust". The airframe is a slim fuselage along x_B (a low box about three times as long as it is wide, rounded edges) with four thin arms at 45 degrees
to the rotor centres. No rotor spin is drawn: the per-stack motor numbering and spin sign conventions differ, and the drawing shows the
vehicle, its frames and the quantities of Table 1 only. The thrust arrows start above the rotor discs.
Everything is drawn in one 2-D axes in points from a small perspective projection, so the lettering is exactly 8 pt and the printed size
is the saved width. Neutral palette (grays and black) with one accent, SYSTEM_INDIGO, for the body frame.
"""
import argparse
import io
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib import patheffects

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figlib_v6 as L  # noqa: E402

NAME = "vehicle_frame"
NAME_WIDE = "vehicle_frame_wide"
W_NARROW, W_WIDE = 223.2, L.TEXTWIDTH_PT     # 0.6 and 1.0 of \textwidth: the width the saved PDF is included at
PAD_PT = 14.4                                # L.save crops with bbox_inches='tight' and pad_inches 0.1 in = 7.2 pt a side: canvas = included width - 14.4

# ---- the numbers, as labelled (tested against the contract and main.tex's Table 1) ------------------------------------------------
MASS_KG = 0.0434          # the contract's 0.04338, as Table 1 prints it
ARM_M = 0.05              # centre to rotor
INERTIA_E5 = (2.5, 2.8, 4.9)
TW_BAND = (0.20, 1.80)
TILT_RAD = 1.2
LABELS = {            # the paper's own names and values (main.tex Table 1, "Shared by all five stacks"): no symbol the paper does not use
    "m": "mass 0.0434 kg",
    "J": "inertia diag(2.5, 2.8, 4.9) \u00d7 1e-5 kg\u00b7m",      # the squared unit's exponent is a separate 8 pt "2", raised (SQ_RAISE): mathtext would shrink it to 5.6 pt
    "l": "arm 0.05 m",
    "thrust": "thrust-to-weight 0.20–1.80",
    "hover": "hover at the neutral action",
    "tilt": "tilt limit\n1.2 rad",
    "gravity": "gravity",
    "rotor": "rotor thrust",
}

ACCENT = L.SYSTEM_INDIGO          # the body frame
INK, MID, LIGHT, PALE = "#000000", L.SYSTEM_DARK_GRAY, L.SYSTEM_GRAY2, L.SYSTEM_GRAY5
AZ, EL = np.radians(-24.0), np.radians(28.0)   # camera: from the front (x_B toward the viewer), a little to the left, from above
# One layout per variant (points; the canvas origin is the lower left). The wide variant zooms the vehicle and keeps its text in a column
# on the right; the narrow one wraps the text around the drawing.
LAYOUT = {
    False: dict(axb=0.054, height=164.0, scale=800.0, centre=(104.0, 80.0), ow=(22.0, 40.0), axw=41.6, g=(150.0, 34.0), glen=24.0,
                inset=(160.0, 116.0), ilen=28.0, iarc=20.0, tilt_dxy=(8.0, -14.0), l_dxy=(-16.0, -17.0), ob_dxy=(-17.0, 28.0),
                oww_dxy=(-11, -5), b_dxy=dict(x=(6, -5), y=(6, 4), z=(-9, 2))),
    True: dict(axb=0.043, height=178.0, scale=1280.0, centre=(126.0, 78.0), ow=(24.0, 22.0), axw=26.0, g=(214.0, 14.0), glen=30.0,
               inset=(274.0, 50.0), ilen=34.0, iarc=24.0, tilt_dxy=(8.0, -15.0), l_dxy=(-14.0, -17.0), ob_dxy=(-26.0, 46.0),
               oww_dxy=(-11, -5), b_dxy=dict(x=(6, -5), y=(9, 2), z=(-9, 2))),
}
Y_AXIS_SHORT = 0.78                             # the wide variant's y_B axis is drawn shorter so its label clears both rotor discs and the thrust arrow
WIDE_TRIM = 2.0                                 # the wide canvas is trimmed so the saved PDF is not wider than the text width (prints at >= 8.0 pt)
COLUMN_X = 244.0                                # the wide variant's text column (pt)
LABELS["J_wide"] = ("inertia diag(2.5, 2.8, 4.9)", "\u00d7 1e-5 kg\u00b7m")       # two lines; the exponent 2 follows the second
SQ_RAISE = 3.0                                  # the exponent of kg m^2 stands this far above the baseline (pt); it is an 8 pt digit, not a mathtext superscript
FRAME_FONT = 11.5                               # frame-symbol labels (x_B, O_W ...): mathtext sub- and superscripts shrink to 0.7 of it, i.e. 8.05 pt, so no letter is under 8 pt
SQ_GAP = 0.3
FRAME_RE = re.compile(r"^\$[xyzO]_[BW]\$$")


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def view_basis():
    """Right and up screen axes (unit vectors in the world frame) and the unit vector toward the viewer."""
    to_cam = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])
    right = np.cross([0, 0, 1.0], to_cam)
    right /= np.linalg.norm(right)
    up = np.cross(to_cam, right)
    return right, up, to_cam


RIGHT, UP, TOCAM = view_basis()


def proj(p):
    """World point(s) (m) -> screen (m); depth toward the viewer is returned apart (larger = nearer)."""
    p = np.asarray(p, float)
    return np.stack([p @ RIGHT, p @ UP], axis=-1)


def depth(p):
    return float(np.asarray(p, float) @ TOCAM)


# ---- vehicle geometry in the body frame (m) ---------------------------------------------------------------------------------------
H = ARM_M / np.sqrt(2.0)
ROTORS_B = {1: (+H, -H, 0.0), 2: (+H, +H, 0.0), 3: (-H, +H, 0.0), 4: (-H, -H, 0.0)}   # 1..4 counter-clockwise from above, from front-right
PROP_R = 0.023              # propeller radius (the model's 0.046 m diameter)
BOX_HX, BOX_HY, BOX_HZ = 0.030, 0.0100, 0.0040   # the fuselage: half length along x_B, half width, half height (m); length 2.95 x its width
BOX_R = 0.004                                    # corner radius of the slightly rounded box
ARM_W = 0.0045              # half width of an arm bar
T_OUT = 0.0                 # and this far outward along its arm (m), so no arrow stands over the hub or the body-frame axes
T_LIFT = PROP_R * np.tan(EL) + 0.0005   # the thrust arrow starts at the disc's drawn top edge (the ellipse's half height PROP_R sin EL = T_LIFT cos EL), in front of the body
T_LEN = 0.036               # drawn length of a thrust arrow (m); not to scale of the thrust


def tr(R, pts, origin=(0, 0, 0)):
    return (np.asarray(pts, float) @ np.asarray(R).T) + np.asarray(origin, float)


class Canvas:
    """A point-unit canvas: `put` maps a screen point in metres to figure points."""

    def __init__(self, w, h, scale, origin):
        self.w, self.h, self.s, self.o = w, h, scale, np.asarray(origin, float)
        self.fig = plt.figure(figsize=(w / 72.0, h / 72.0))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.z = 1.0

    def put(self, p):
        return self.o + self.s * np.asarray(p, float)

    def line(self, a, b, color=INK, lw=0.8, ls="-", z=None, cap="round"):
        a, b = self.put(a), self.put(b)
        self.z += 0.001
        self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle=cap, dash_capstyle="round",
                     zorder=z if z is not None else self.z)

    def poly(self, pts, fc, ec, lw=0.6, z=None, alpha=1.0):
        self.z += 0.001
        self.ax.add_patch(Polygon([self.put(p) for p in pts], closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha, joinstyle="round",
                                  zorder=z if z is not None else self.z))

    def arrow(self, a, b, color=INK, lw=1.0, head=4.6, z=None, ls="-"):
        a, b = self.put(a), self.put(b)
        self.z += 0.001
        self.ax.add_patch(FancyArrowPatch(a, b, arrowstyle=f"-|>,head_length={head / 1.6},head_width={head / 3.4}", mutation_scale=1.0,
                                          color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=z if z is not None else self.z,
                                          capstyle="round", joinstyle="miter"))

    def text(self, p, s, ha="center", va="center", color=INK, dxy=(0, 0), z=50, gid=None, halo=False, fs=L.FONT):
        a = self.put(p) + np.asarray(dxy, float)
        t = self.ax.text(a[0], a[1], s, ha=ha, va=va, color=color, fontsize=fs, zorder=z)
        if halo:
            t.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground="white", alpha=0.9)])
        if gid:
            t.set_gid(gid)
        return t

    def text_pt(self, xy, s, ha="left", va="center", color=INK, z=50, gid=None):
        t = self.ax.text(xy[0], xy[1], s, ha=ha, va=va, color=color, fontsize=L.FONT, zorder=z)
        if gid:
            t.set_gid(gid)
        return t

    def text_sq(self, xy, s, ha="left", gid=None):
        """`s` on a baseline at xy followed by an 8 pt "2" raised by SQ_RAISE (the exponent of kg m^2); ha 'left' or 'right' for the pair."""
        r = self.fig.canvas.get_renderer()
        sq = self.ax.text(xy[0], xy[1] + SQ_RAISE, "2", ha=ha, va="baseline", color=INK, fontsize=L.FONT, zorder=50)
        sq.set_gid((gid or "sq") + "_sq")
        w2 = sq.get_window_extent(r).transformed(self.ax.transData.inverted()).width
        t = self.ax.text(xy[0] - (w2 + SQ_GAP if ha == "right" else 0.0), xy[1], s, ha=ha, va="baseline", color=INK, fontsize=L.FONT, zorder=50)
        if gid:
            t.set_gid(gid)
        if ha == "left":
            e = t.get_window_extent(r).transformed(self.ax.transData.inverted())
            sq.set_x(e.x1 + SQ_GAP)
        return t


def circle_pts(centre, R, r, n=36):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    local = np.stack([r * np.cos(th), r * np.sin(th), np.zeros(n)], 1)
    return tr(R, local, centre)


def rounded_rect(centre, R, n=6):
    """Outline (3-D points) of the box's rounded rectangle in the body x-y plane at `centre`."""
    pts = []
    for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0), (1, -1, 270.0)):
        cx, cy = sx * (BOX_HX - BOX_R), sy * (BOX_HY - BOX_R)
        for a in np.radians(np.linspace(a0, a0 + 90.0, n)):
            pts.append((cx + BOX_R * np.cos(a), cy + BOX_R * np.sin(a), 0.0))
    return tr(R, pts, centre)


def hull(pts):
    """Convex hull of 2-D points (monotone chain), counter-clockwise."""
    P = sorted(map(tuple, np.asarray(pts, float)))
    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return np.array(half(P) + half(P[::-1]))


def box_faces(R, c, hx, hy, hz):
    sx, sy, sz = np.array([[-1, 1]]).T, None, None
    v = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    v = tr(R, v, c)
    idx = {"-x": [0, 1, 3, 2], "+x": [4, 5, 7, 6], "-y": [0, 1, 5, 4], "+y": [2, 3, 7, 6], "-z": [0, 2, 6, 4], "+z": [1, 3, 7, 5]}
    return {k: v[i] for k, i in idx.items()}


def mathtext_setup():
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic",
                         "mathtext.bf": "Helvetica:bold", "mathtext.default": "it"})


def build(width=W_NARROW, wide=False):
    """The figure at `width` points: the narrow variant (annotations around the vehicle) or the wide one (the same drawing, the text
    annotations in a column on the right). Returns (fig, record); the record holds the drawn geometry for the tests."""
    L.style()
    mathtext_setup()
    lay = LAYOUT[wide]
    height = lay["height"]
    s = lay["scale"]
    cv = Canvas(width, height, s, lay["centre"])
    R = np.eye(3)                       # level, heading along x_W: the body axes lie along the world axes
    C = np.zeros(3)                     # the centre of mass is the drawing origin
    rec = {"R": R, "rotors_b": ROTORS_B, "texts": {}}

    # ---- world frame O_W, lower left, drawn with the same view -------------------------------------------------------------------
    ow = (np.array(lay["ow"]) - cv.o) / s

    def world_pt(d):
        return ow + proj(np.asarray(d, float))

    for name, d, off in (("x", (1, 0, 0), (6, -5)), ("y", (0, 1, 0), (6, -4)), ("z", (0, 0, 1), (0, 6))):
        tip = world_pt(np.array(d) * lay["axw"] / s)
        cv.arrow(ow, tip, color=INK, lw=0.8, head=4.0)
        cv.text(tip, r"$%s_W$" % name, dxy=off, fs=FRAME_FONT)
    cv.ax.add_patch(plt.Circle(cv.put(ow), 1.3, color=INK, zorder=9))
    cv.text(ow, r"$O_W$", dxy=lay["oww_dxy"], fs=FRAME_FONT)
    g0 = (np.array(lay["g"]) - cv.o) / s
    cv.arrow(g0 + np.array([0, lay["glen"] / s]), g0, color=INK, lw=0.8, head=4.0)
    rec["texts"]["gravity"] = cv.text(g0 + np.array([0, 0.5 * lay["glen"] / s]), LABELS["gravity"], ha="left", dxy=(5, 0), gid="gravity")

    # ---- the vehicle: arms, then plate and rotors far to near, then thrusts and the body frame ------------------------------------
    for i in ROTORS_B:
        w = tr(R, ROTORS_B[i], C)
        d = (w - C) / np.linalg.norm(w - C)
        nrm = np.cross([0, 0, 1.0], d) * ARM_W
        cv.poly(proj([C - nrm, w - nrm, w + nrm, C + nrm]), fc=LIGHT, ec=MID, lw=0.6, z=cv.z + 0.0005)
    items = sorted([(depth(tr(R, ROTORS_B[i], C)), "rotor", i) for i in ROTORS_B] + [(depth(C), "hub", 0)])
    wpos = {}
    for dep, kind, i in items:
        if kind == "rotor":
            w = tr(R, ROTORS_B[i], C)
            wpos[i] = w
            cv.poly(proj(circle_pts(w, R, PROP_R)), fc=PALE, ec=MID, lw=0.7, alpha=0.93)
            cv.ax.add_patch(plt.Circle(cv.put(proj(w)), 1.1, color=MID, zorder=cv.z + 0.002))
        else:
            top, bot = rounded_rect(C + R @ [0, 0, BOX_HZ], R), rounded_rect(C - R @ [0, 0, BOX_HZ], R)
            cv.poly(hull(np.vstack([proj(top), proj(bot)])), fc=MID, ec=MID, lw=0.6)
            cv.poly(proj(top), fc=L.SYSTEM_GRAY3, ec=MID, lw=0.6)
    zb, xb, yb = R @ np.array([0, 0, 1.0]), R @ np.array([1.0, 0, 0]), R @ np.array([0, 1.0, 0])
    for i, w in wpos.items():
        out = np.array([w[0], w[1], 0.0]); out = out / np.linalg.norm(out)
        base = w + out * T_OUT + zb * T_LIFT              # the arrow starts at the rotor disc's top edge and is drawn in front of the body
        tip = base + zb * T_LEN
        cv.arrow(proj(base), proj(tip), color=INK, lw=0.9, head=4.0, z=cv.z + 5)
        if i == 4:
            cv.text(proj(tip), LABELS["rotor"], dxy=(0, 7), gid="rotor_thrust")

    # arm length l: the arm of rotor 4 (rear right), a thin black line over it with a tick at each end
    n = np.array([-1.0, -1.0, 0.0]) / np.sqrt(2.0)        # direction of rotor 4 from the centre
    p = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)         # perpendicular, in the body x-y plane
    a0, a1 = C, C + ARM_M * n
    pa0, pa1 = cv.put(proj(a0)), cv.put(proj(a1))
    cv.ax.add_patch(FancyArrowPatch(pa0, pa1, arrowstyle="<|-|>,head_length=2.2,head_width=1.2", mutation_scale=1.0, color=INK, lw=0.6,
                                    shrinkA=0, shrinkB=0, zorder=cv.z + 6))
    cv.text(proj(a1), LABELS["l"], ha="center", dxy=lay["l_dxy"], gid="l")

    # ---- body frame O_B (accent) ------------------------------------------------------------------------------------------------
    for name, d in (("x", xb), ("y", yb), ("z", zb)):
        tip = C + d * lay["axb"] * (Y_AXIS_SHORT if name == "y" and wide else 1.0)
        cv.arrow(proj(C), proj(tip), color=ACCENT, lw=1.3, head=5.0, z=cv.z + 8)
        cv.text(proj(tip), r"$%s_B$" % name, color=ACCENT, dxy=lay["b_dxy"][name], fs=FRAME_FONT)
    lab = cv.put(proj(C)) + np.array(lay["ob_dxy"])                 # the label stands clear of every arrow; a thin leader joins it to the origin
    cv.ax.plot([lab[0] + 5, cv.put(proj(C))[0] - 0.5], [lab[1] - 5, cv.put(proj(C))[1] + 1], color=ACCENT, lw=0.5, zorder=cv.z + 8)
    cv.text(proj(C), r"$O_B$", color=ACCENT, dxy=lay["ob_dxy"], halo=True, fs=FRAME_FONT)

    # ---- tilt limit, a small side view (the x_W-z_W plane): z_W dotted, the limit of z_B dashed, the arc between them -----------------
    zw = np.array([0, 0, 1.0])
    lim = rot_y(TILT_RAD) @ zw
    ox, oy = lay["inset"]
    ilen, iarc = lay["ilen"], lay["iarc"]
    def ip(v, r):
        return (ox + r * v[0], oy + r * v[2])
    cv.ax.plot([ox, ip(zw, ilen)[0]], [oy, ip(zw, ilen)[1]], color=MID, lw=0.7, ls=(0, (1.2, 2.0)), zorder=20)
    cv.ax.plot([ox, ip(lim, ilen)[0]], [oy, ip(lim, ilen)[1]], color=MID, lw=0.7, ls=(0, (3.0, 2.0)), zorder=20)
    th = np.linspace(0, TILT_RAD, 30)
    arc = [ip(rot_y(t) @ zw, iarc) for t in th]
    cv.ax.plot([q[0] for q in arc], [q[1] for q in arc], color=MID, lw=0.7, zorder=20)
    rec["texts"]["tilt"] = cv.text_pt((ox + lay["tilt_dxy"][0], oy + lay["tilt_dxy"][1]), LABELS["tilt"], ha="left", color=MID, gid="tilt_label")
    rec.update(lim=lim, zw=zw, zb=zb, xb=xb, yb=yb, C=C)

    # ---- annotations -----------------------------------------------------------------------------------------------------------
    if not wide:
        cv.text_pt((4, height - 8), LABELS["thrust"], gid="thrust")
        cv.text_pt((4, height - 20), LABELS["hover"], gid="hover")
        cv.text_pt((width - 1, 17), LABELS["m"], ha="right", gid="m")
        cv.text_sq((width - 1, 4), LABELS["J"], ha="right", gid="J")
    else:
        top = height - 6
        for key, txt, gap in (("m", LABELS["m"], 15), ("J", None, 33), ("thrust", LABELS["thrust"], 15), ("hover", LABELS["hover"], 0)):
            if key == "J":
                cv.text_pt((COLUMN_X, top - 6.0), LABELS["J_wide"][0], va="baseline", gid="J")
                cv.text_sq((COLUMN_X, top - 17.0), LABELS["J_wide"][1], ha="left", gid="J_units")
            else:
                cv.text_pt((COLUMN_X, top), txt, va="top", gid=key)
            top -= gap
    return cv.fig, rec


def pdf_width(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight")
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", buf.getvalue())
    return float(m.group(1)), float(m.group(2))


def lettering_problems(fig):
    """L.lettering_problems with one allowance: the frame-symbol labels (x_B, O_W ...) are FRAME_FONT, so their sub- and superscripts are 8 pt."""
    bad = []
    if fig._suptitle is not None and fig._suptitle.get_text().strip():
        bad.append(f"figure title {fig._suptitle.get_text()[:30]!r}")
    for t in fig.findobj(plt.Text):
        if t.get_visible() and t.get_text().strip():
            want = FRAME_FONT if FRAME_RE.match(t.get_text()) else L.FONT
            if abs(t.get_fontsize() - want) > 1e-6:
                bad.append(f"{t.get_text()[:30]!r} is {t.get_fontsize():g} pt")
    return bad[:8]


def smallest_letter_pt(fig, include_pt):
    """Smallest letter as printed (pt): an 8 pt text, or a frame label's subscript (0.7 FRAME_FONT, matplotlib's mathtext shrink), scaled to the included width."""
    w, _ = pdf_width(fig)
    sizes = [L.FONT] + [0.7 * FRAME_FONT for t in fig.findobj(plt.Text) if FRAME_RE.match(t.get_text())]
    return min(sizes) * include_pt / w


def problems(fig, rec, include_pt):
    bad = list(lettering_problems(fig))
    w, h = pdf_width(fig)
    size = smallest_letter_pt(fig, include_pt)
    if not (8.0 - 1e-6 <= size <= 12.0):
        bad.append(f"the smallest letter prints at {size:.2f} pt (saved {w:.0f} pt wide, included at {include_pt:.0f} pt)")
    # right-handed frames, the tilt limit angle, the X geometry
    if not np.allclose(np.cross(rec["xb"], rec["yb"]), rec["zb"], atol=1e-9):
        bad.append("body frame is not right-handed")
    ang = float(np.arccos(np.clip(rec["lim"] @ rec["zw"], -1, 1)))
    if abs(ang - TILT_RAD) > 1e-9:
        bad.append(f"drawn limit {ang} rad != {TILT_RAD}")
    if float(np.arccos(np.clip(rec["zb"] @ rec["zw"], -1, 1))) >= TILT_RAD:
        bad.append("the drawn vehicle is tilted past the limit")
    for i, p in rec["rotors_b"].items():
        if abs(np.hypot(p[0], p[1]) - ARM_M) > 1e-12 or abs(abs(p[0]) - abs(p[1])) > 1e-12:
            bad.append(f"rotor {i} is not at l = {ARM_M} m on a 45 degree arm")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    bad = []
    for width, name, wide in ((W_NARROW, NAME, False), (W_WIDE, NAME_WIDE, True)):
        fig, rec = build(width - PAD_PT - (WIDE_TRIM if wide else 0.0), wide)
        b = [f"{name}: {x}" for x in problems(fig, rec, width)]
        bad += b
        if not a.check:
            L.save(fig, name)
            print("wrote", name, "%.0f x %.0f pt" % pdf_width(fig))
        plt.close(fig)
    if a.check:
        for b in bad:
            print("XX", b)
        print("--check:", "FAIL" if bad else "OK")
    elif bad:
        for b in bad:
            print("XX", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
