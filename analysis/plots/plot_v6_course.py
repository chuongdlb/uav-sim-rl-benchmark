#!/usr/bin/env python3
"""F3: the harmonized reward against the course reward on the three sequential-course scenarios.

    .venv/bin/python experiments/plot_v6_course.py [--check]

Three side-by-side subpanels (S4, S6, S7; nine rows each, row labels on the first only; one shared x label): graded progress, mean targets passed out of the scenario's targets (S4 4 gates, S6 4 gates, S7 5 checkpoints) as a
share of the course, harmonized-reward run (hollow) -> course-reward run (filled), per stack and algorithm, five-seed means
(final checkpoint). It counts targets passed whether or not the vehicle touched an obstacle on S6 and S7. (The completion panel
was dropped: no harmonized-reward run completes any course, so it carried almost no information; completion stays in the
tables.) Harmonized values are the `harm` rows of cells_per_seed.csv, course values the `course` rows. 8 pt lettering only, no
figure title, no panel letter and no caption inside the figure (the subpanel headings are the scenario names); set at 0.8 textwidth, so the cropped PDF stays <= 297.6 pt wide.
--check: every arrow can be seen (arrow_problems: one too short to carry a head between its markers is drawn as a plain join); both kinds present for every (stack, algo, scenario); the plotted progress means equal the table cells
(summary.json, both reward arms); the figure uses 8 pt lettering only and prints at 8-12 pt at its include width; exit 1 otherwise.
pas (ProjectAirSim) has both arms under both algorithms (PPO, the PI 2026-10-17; TD3, 2026-10-21), so its rows pair them like the
four other stacks. Its TD3 harmonized-reward points are five-seed means since the 2026-10-30 fold of seeds 2-5 (seed 1 alone before).
Writes opendiscovery_ai/figures/course_vs_harmonized.{pdf,png}.
"""
import csv
import json
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase

import figlib_v6 as L

N_TARGETS = {"S4": 4, "S6": 4, "S7": 5}
LAB = L.SCEN_NAME
NAME = dict(L.SIMS)


KINDS = {r["kind"] for r in L.read("cells_per_seed.csv")}


def means():
    rows = L.read("cells_per_seed.csv")
    # M1: IsaacLab PPO's harmonized rows are the script-default recipe; when the matrix holds the shared-recipe control, the course
    # side of this harmonized-vs-course comparison reads the script recipe's course rows (kind script_course), never the control
    if any(r["kind"] == "script_course" for r in rows):
        rows = [dict(r, kind="course") if r["kind"] == "script_course" else r for r in rows
                if not (r["kind"] == "course" and (r["sim"], r["algo"]) == ("il", "ppo") and r["scenario"] in ("S4", "S6"))]
    acc = {}
    for r in rows:
        if r["rule"] != "final" or r["scenario"] not in L.COURSE:
            continue
        acc.setdefault((r["kind"], r["sim"], r["scenario"], r["algo"]), []).append(r)
    out = {}
    for k, v in acc.items():
        # every cell has five seeds (pas TD3 on the harmonized reward too, since the 2026-10-30 fold)
        assert len(v) == 5, k
        out[k] = dict(head=np.mean([float(x["head"]) for x in v]), compl=np.mean([float(x["compl"]) for x in v]),
                      prog=np.mean([float(x["prog"]) for x in v]))
    return out


HEAD = {sc: L.SCEN_NAME[sc].replace(" ", "\n", 1) for sc in L.COURSE}      # "S4\nGates", "S6\nObstacle gates", "S7\nMaze"


def lanes():
    """([(y, scenario, algo, sim)], [(scenario, heading)]): the ten rows of one subpanel (PPO then TD3, the five stacks under
    each, a small gap between the algorithms), repeated for each of the three scenarios; y is the row within the subpanel."""
    rows, y = [], 0.0
    for al, _ in L.ALGOS:
        for sim, _ in L.SIMS:
            rows.append((y, al, sim))
            y -= 1.0
        y -= 0.4
    return [(y, sc, al, sim) for sc in L.COURSE for y, al, sim in rows], [(sc, HEAD[sc]) for sc in L.COURSE]


class _RewardKey:
    """Legend placeholder for the one fill rule: hollow (harmonized reward) -> filled (course reward), drawn by _HandleReward."""


class _HandleReward(HandlerBase):
    """r56 (external audit figure review 2026-11-02): the reward is a fill rule, so its key is one hollow -> filled pair in the neutral
    key grey, drawn with a shape no algorithm uses here (a plain dot pair joined by the arrow), and the algorithm keys keep circle /
    square; no glyph states two things."""

    def create_artists(self, legend, orig, x0, y0, w, h, fontsize, trans):
        y = y0 + h / 2
        a = Line2D([x0 + 1.5], [y], marker="o", ls="", markerfacecolor="white", markeredgecolor=L.KEY, markersize=4.0,
                   markeredgewidth=0.6, transform=trans)
        b = Line2D([x0 + w - 1.5], [y], marker="o", ls="", color=L.KEY, markersize=2.8, transform=trans)
        c = Line2D([x0 + 4.0, x0 + w - 4.0], [y, y], color=L.KEY, lw=0.6, transform=trans)
        return [c, a, b]


NAME_FIG = "course_vs_harmonized"
FIG_W, FIG_H = 4.1, 2.45                              # inches; the cropped PDF must stay <= 0.8 x 372 pt = 297.6 pt wide
XLABEL = "targets passed (% of course)"
LEFT, RIGHT, BOTTOM, TOP, WSPACE = 0.285, 0.99, 0.26, 0.80, 0.2
XLIM = (-6, 106)
R_HOLLOW, R_FILLED = np.sqrt(L.S_HOLLOW) / 2, np.sqrt(L.S_FILLED) / 2      # marker radii (pt)
ARROW_LW, HEAD_SCALE = 0.9, 7                         # r68: head 2.8 pt long (mutation_scale was 5)
HEAD_PT = 0.4 * HEAD_SCALE                            # length of a "-|>" head, pt
LEGEND_LABEL = "harmonized reward $\\rightarrow$ course reward, five-seed final means"


def pt_per_unit():
    """Points per percentage point on the x axis of one subpanel (the three subpanels share the figure width with WSPACE gaps)."""
    return FIG_W * 72 * (RIGHT - LEFT) / (3 + 2 * WSPACE) / (XLIM[1] - XLIM[0])


def arrow_headless(h, c):
    """True when the shaft between the two marker edges is shorter than the arrowhead, so that between the markers the head
    would be hidden under them (IsaacLab PPO on S4, the one arrow that points left, is 7 points of course, about 3.8 pt)."""
    return abs(c - h) * pt_per_unit() - R_HOLLOW - R_FILLED < HEAD_PT


def build(M):
    L.style()
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, FIG_H), sharey=True, gridspec_kw={"wspace": WSPACE})
    ls, heads = lanes()
    for ax, (sc, head) in zip(axes, heads):
        for y, s2, al, sim in ls:
            if s2 != sc:
                continue
            col = L.STACK_COLOR[sim]
            h = 100 * M[("harm", sim, sc, al)]["prog"] / N_TARGETS[sc]
            c = 100 * M[("course", sim, sc, al)]["prog"] / N_TARGETS[sc]
            ax.plot([0, 100], [y, y], color=L.GUIDE, lw=0.5, zorder=1)
            if arrow_headless(h, c):                               # too short for a head between its markers: hollow -> filled carries the direction
                ax.annotate("", xy=(c, y), xytext=(h, y),
                            arrowprops=dict(arrowstyle="-", color=col, lw=ARROW_LW, shrinkA=0, shrinkB=0), zorder=2)
            else:                                                  # edge to edge: the head is not covered by the filled point
                ax.annotate("", xy=(c, y), xytext=(h, y),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=ARROW_LW, shrinkA=R_HOLLOW, shrinkB=R_FILLED,
                                            mutation_scale=HEAD_SCALE), zorder=2)
            mk = L.ALGO_MARKER[al]                                    # circle = PPO, square = TD3
            ax.scatter(h, y, s=L.S_HOLLOW, marker=mk, facecolors="white", edgecolors=col, linewidths=0.6, zorder=3)
            ax.scatter(c, y, s=L.S_FILLED, marker=mk, color=col, zorder=4)
        ax.set_xlim(*XLIM)
        ax.set_xticks([0, 50, 100])
        ax.set_title(head, loc="center", linespacing=1.1)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    first = [y for y, sc, *_ in ls if sc == L.COURSE[0]]
    axes[0].set_yticks(first)
    axes[0].set_yticklabels([f"{NAME[sim]} {al.upper()}" for y, sc, al, sim in ls if sc == L.COURSE[0]])
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)             # one set of row labels, on the first subpanel
    axes[0].set_ylim(min(first) - 0.7, 0.7)
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=TOP, bottom=BOTTOM)
    fig.text((LEFT + RIGHT) / 2, BOTTOM - 0.12, XLABEL, ha="center", va="top", fontsize=L.FONT)
    # r68: the rows name stack and algorithm, so the legend is the one reward key (hollow harmonized -> filled course)
    fig.legend(handles=[_RewardKey()], labels=[LEGEND_LABEL], loc="lower center", ncol=1, handlelength=1.6, handletextpad=0.4,
               bbox_to_anchor=(0.5, 0.0), handler_map={_RewardKey: _HandleReward()})
    return fig


def arrow_problems(fig):
    """Read-back of the drawn arrows: one per row (30), each tail on the harmonized point and head on the course point; an arrow
    whose shaft between the marker edges is shorter than its head (it would sit under the markers) is drawn as a plain join on
    its row, without a head (hollow -> filled carries the direction); every arrow lies on its row."""
    from matplotlib.patches import ArrowStyle
    from matplotlib.text import Annotation
    rows = {y for y, *_ in lanes()[0]}
    bad, n = [], 0
    for ax in fig.axes:
        for a in ax.texts:
            if not isinstance(a, Annotation) or a.arrow_patch is None:
                continue
            n += 1
            (xe, ye), (xs, ys) = a.xy, a.xyann
            shaft = abs(xe - xs) * pt_per_unit() - R_HOLLOW - R_FILLED
            headless = isinstance(a.arrow_patch.get_arrowstyle(), ArrowStyle.Curve)   # "-" has no head
            if not headless and shaft < HEAD_PT:
                bad.append(f"arrow at x {xs:.1f}->{xe:.1f} has {shaft:.1f} pt of shaft between its markers and keeps its head")
            if headless and shaft >= HEAD_PT:
                bad.append(f"arrow at x {xs:.1f}->{xe:.1f} has room for a head and has none")
            if not headless and (a.arrow_patch.shrinkA != R_HOLLOW or a.arrow_patch.shrinkB != R_FILLED):
                bad.append(f"arrow at x {xs:.1f}->{xe:.1f} ends under a marker")
            if a.xy[1] != a.xyann[1] or not any(abs(ye - r) < 1e-9 for r in rows):
                bad.append(f"arrow at x {xs:.1f}->{xe:.1f} is not on its row")
    if n != 30:
        bad.append(f"{n} arrows drawn, want 30")
    return bad


INTERNAL = os.path.join(L.ROOT, "opendiscovery_ai", "internal_supp.tex")
# r73h: the course figure is internal-only (internal_supp.tex, never submitted). Its S4/S6 "course" values are the matrix's own cells
# (summary.json); S7 left the matrix for the task reward, so its "course" (earlier-reward) values are read from the course arms
# directly, resultsV3/arms/{course_f800,pas_course_f800}_{ppo,td3}/measures.csv, final checkpoint, progress_mean.
ARM_DIRS = {"four": "course_f800_{al}", "pas": "pas_course_f800_{al}"}


def course_arm_progress(root=None):
    """{(sim, scenario, algo): five-seed mean progress_mean at the final checkpoint} from the earlier-reward course arms."""
    root = root or os.path.join(L.ROOT, "resultsV3", "arms")
    acc = {}
    for al, _ in L.ALGOS:
        for d in (ARM_DIRS["four"], ARM_DIRS["pas"]):
            path = os.path.join(root, d.format(al=al), "measures.csv")
            for r in csv.DictReader(open(path, newline="")):
                if r["ckpt_rule"] == "final_model":
                    acc.setdefault((r["sim"], r["scenario"], r["algo"]), []).append(float(r["progress_mean"]))
    return {k: sum(v) / len(v) for k, v in acc.items() if len(v) == 5}


def internal_problems(M, tex):
    """The figure sits in internal_supp.tex with its label, and the sentence beside it ("Only IsaacLab PPO on S4 passes fewer gates
    under the course reward than under the harmonized one") equals the data: among the 30 (stack, algorithm, scenario) rows of the
    figure exactly the S4 IsaacLab PPO row has a course mean below its harmonized mean."""
    bad = []
    if "figures/course_vs_harmonized.pdf" not in tex or "\\label{ifig:course_vs_harmonized}" not in tex:
        bad.append("opendiscovery_ai/internal_supp.tex does not hold the course figure (figures/course_vs_harmonized.pdf, ifig:course_vs_harmonized)")
    lower = sorted((sc, sim, al) for (kind, sim, sc, al), v in M.items() if kind == "course"
                   and v["prog"] < M[("harm", sim, sc, al)]["prog"])
    if lower != [("S4", "il", "ppo")] or "Only IsaacLab PPO on S4 passes fewer gates under the course reward than under the harmonized one" not in re.sub(r"\s+", " ", tex):
        bad.append(f"internal_supp.tex says only IsaacLab PPO on S4 passes fewer gates under the course reward; the data's rows with a lower course mean: {lower}")
    return bad


def main(argv):
    M = means()
    S = json.load(open(L.SUMMARY))["cells"]
    A = course_arm_progress()
    bad = []
    for sc in L.COURSE:
        for al, _ in L.ALGOS:
            for sim, _ in L.SIMS:
                for kind in ("harm", "course"):
                    if (kind, sim, sc, al) not in M:
                        bad.append(f"missing {kind} {sim}_{sc}_{al}")
                for kind in ("harm", "course"):
                    if (kind, sim, sc, al) in M:
                        e = S[f"{sim}_{sc}_{al}"]
                        if kind == "harm":
                            want = e["harm"]["final"]["prog"][0]
                        elif sc == "S7":                                   # r73h: the matrix's S7 is the task reward; read the earlier-reward arm itself
                            want = A.get((sim, sc, al))
                        elif (sim, al) == ("il", "ppo") and "script_course" in KINDS:
                            continue                                       # M1: the script recipe's course rows are not a table cell
                        else:
                            want = e["final"]["prog"][0]
                        got = M[(kind, sim, sc, al)]["prog"]
                        if want is None or abs(got - want) > 1e-3:        # the table prints progress to 3 decimals
                            bad.append(f"{sim}_{sc}_{al}/{kind}: figure progress {got:.3f} != table {want}")
    if not bad:
        bad += internal_problems(M, open(INTERNAL, encoding="utf-8").read())
        fig = build(M)
        bad += L.figure_problems(fig, NAME_FIG)
        bad += arrow_problems(fig)
        plt.close(fig)
    if "--check" in argv:
        for b in bad:
            print("XX", b)
        print("--check:", "FAIL" if bad else "OK")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    L.save(build(M), NAME_FIG)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
