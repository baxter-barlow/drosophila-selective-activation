"""Figure 1. One address in the model brain, and why finding one is a linear program.

(a) The single-spike sensory address nearest the medians of the 72 (extract_main_figures.py): its
    sensory neurons and its target, drawn from their skeletons; the inset shows where in the brain.
(b) The same stimulus in time: the forced spikes, the one evoked spike, and the membrane potential of
    the target and of every other neuron that is not stimulated and receives a synapse from the
    volley or from the target. Until a neuron fires its potential is the model's kernel times its
    synapse counts (Lemma 1), so the curves are computed from the wiring; the stored simulation of
    this stimulus has the same single spike. At the right, one mark for every neuron at the synapses
    that the volley activates onto it.
(c) Two stimulated neurons a and b. Neuron j has 6 and 2 synapses from them, neuron k has 3 and 6;
    the threshold is 5 synapses. Where j alone is above threshold, where it is above it first.
(d) Neuron j with 4 and 4 synapses beside k (8, 0) and m (0, 8): wherever j is above threshold,
    one of the two others has received at least as much.

Reads source-data/volley_example.csv, volley_members.csv and anatomy.npz. (c) and (d) are worked
cases, not data.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))

import anatomy  # noqa: E402
import diagram  # noqa: E402
import style  # noqa: E402

STEP = 0.1  # ms
MEMBRANE, SYNAPSE = 20.0, 5.0  # ms
DELAY = 18  # steps
THRESHOLD_SYNAPSES = 161.6277169204011
TAU = 5.0  # threshold of the worked cases, in synapses

ALONE = style.SENSES  # only the target is above threshold
FIRST = style.SENSES_PALE  # the target and another neuron are; the target receives more
BEHIND = "#c4c4c4"  # the target and another neuron are; the other receives more
OTHER = "#e4e4e4"  # only another neuron is
SIZE = 6.5


def kernel(steps: np.ndarray) -> np.ndarray:
    """Potential that one unit of synaptic input gives a resting neuron, q steps after it arrives."""
    keep, fade = np.exp(-STEP / MEMBRANE), np.exp(-STEP / SYNAPSE)
    q = np.clip(steps, 0, None).astype(float)
    return np.where(steps > 0, (keep**q - fade**q) / (MEMBRANE / SYNAPSE - 1.0), 0.0)


def read(name: str) -> list[dict[str, str]]:
    with (style.SOURCE / name).open() as handle:
        return list(csv.DictReader(handle))


def plane(ax: plt.Axes, y_labels: bool) -> None:
    """Axes for the plane of two activities: the unit square, drawn as a box."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"] if y_labels else ["", "", ""])
    ax.set_xlabel("Activity of $a$, $z_a$")
    if y_labels:
        ax.set_ylabel("Activity of $b$, $z_b$")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    for side in ax.spines.values():
        side.set_zorder(8)


def along(ax: plt.Axes, where: tuple[float, float], slope: float, text: str, above: bool, away: float = 0.031) -> None:
    """A label written along a line of the given slope through `where`, set off from the line by `away`."""
    angle = np.arctan(slope)
    normal = np.array([-np.sin(angle), np.cos(angle)]) * (away if above else -away)
    ax.text(where[0] + normal[0], where[1] + normal[1], text, rotation=float(np.degrees(angle)), rotation_mode="anchor",
            ha="center", va="bottom" if above else "top", fontsize=SIZE, color=style.INK, zorder=7)


def wiring(ax: plt.Axes, sources: dict[str, float], targets: dict[str, tuple[float, str]], edges: list[tuple[str, str, int, float, float]]) -> None:
    """A wiring diagram: the stimulated neurons below, the neurons that receive from them above; every
    connection has a width in proportion to its synapses and their number beside it."""
    low, high = 0.16, 0.80
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for source, target, count, place, side in edges:
        diagram.edge(ax, (sources[source], low), (targets[target][0], high), width=0.3 + 0.15 * count, colour=style.GREY_DARK,
                     gap=(6.6, 7.2), label=str(count), at=place, side=side, away=5.7 if count in (2, 3, 8) else 5.0)
    for name, x in sources.items():
        ax.plot([x], [low], marker="o", ms=10.0, mfc=style.SENSES, mec=style.SENSES, mew=0.6, zorder=4, clip_on=False)
        ax.text(x, low - 0.012, f"${name}$", ha="center", va="center", fontsize=7, color="white", zorder=5)
    for name, (x, colour) in targets.items():
        ax.plot([x], [high], marker="o", ms=10.0, mfc="white", mec=colour, mew=1.0 if colour == style.INK else 0.8, zorder=4, clip_on=False)
        ax.text(x, high - 0.012, f"${name}$", ha="center", va="center", fontsize=7, color=style.INK, zorder=5)


def main() -> None:
    style.use()
    width, height = style.TWO_COLUMNS, 3.00
    fig = plt.figure(figsize=(width, height))

    def axes(left: float, bottom: float, w: float, h: float, **keywords) -> plt.Axes:
        return fig.add_axes((left / width, bottom / height, w / width, h / height), **keywords)

    # ================================================================ (a) the address in the brain
    data = anatomy.load()
    members = read("volley_members.csv")
    received = read("volley_example.csv")
    target = next(row for row in received if row["is_target"] == "1")
    on_target = int(target["synapses"])
    stimulated = {row["neuron"] for row in members}
    others = [row for row in received if row["is_target"] == "0" and row["neuron"] not in stimulated]
    most = max(int(row["synapses"]) for row in others)
    assert sum(int(row["synapses_on_target"]) for row in members) == on_target and len(members) == 52
    assert max(int(row["synapses"]) for row in received if row["neuron"] in stimulated) < most

    aw, ah = 2.96, 1.30
    view_x = (381.0, 683.0)
    view_y = (254.0, 254.0 + (view_x[1] - view_x[0]) * ah / aw)
    ax = axes(0.06, height - 0.036 - ah, aw, ah)
    anatomy.outline(ax, data, fill="#f5f5f5", edge="#a9a9a9", width=0.5)
    anatomy.neurons(ax, data, "fig1_volley", style.SENSES, width=0.33, zorder=3)
    anatomy.neurons(ax, data, "fig1_target", style.INK, width=0.42, zorder=4)
    anatomy.frame(ax, view_x, view_y)
    ax.add_patch(Rectangle((view_x[0], view_y[0]), view_x[1] - view_x[0], view_y[1] - view_y[0], fill=False, edgecolor=style.GREY_MID, linewidth=0.6, zorder=9, clip_on=False))
    anatomy.scale_bar(ax, view_x[1] - 60.0, view_y[1] - 7.0, 50.0, "50 µm")
    anatomy.leader(ax, f"{len(members)} stimulated\nneurons", (418.0, view_y[1] - 12.0), (468.0, 345.0), "center")
    anatomy.leader(ax, f"target {target['cell_type']}", (505.0, view_y[1] - 13.0), (507.0, 346.0), "center")
    fig.text(0.10 / width, 1.0 - 0.142 / height, "(a)", ha="left", va="center", fontsize=9, color=style.INK, zorder=10)
    # where in the brain this is, with all sensory neurons
    whole_x, whole_y = (170.0, 892.0), (70.0, 403.0)
    iw = 0.72
    ix = axes(0.06 + aw - iw - 0.05, height - 0.036 - 0.05 - iw * (whole_y[1] - whole_y[0]) / (whole_x[1] - whole_x[0]), iw, iw * (whole_y[1] - whole_y[0]) / (whole_x[1] - whole_x[0]))
    ix.add_patch(Rectangle((whole_x[0], whole_y[0]), whole_x[1] - whole_x[0], whole_y[1] - whole_y[0], facecolor="white", edgecolor=style.GREY_MID, linewidth=0.5, zorder=-1))
    anatomy.outline(ix, data, fill="#ececec", edge="#8f8f8f", width=0.35)
    ix.add_patch(Rectangle((view_x[0], view_y[0]), view_x[1] - view_x[0], view_y[1] - view_y[0], fill=False, edgecolor=style.INK, linewidth=0.6, zorder=5))
    anatomy.frame(ix, whole_x, whole_y)

    # ================================================================ (b) the same stimulus in time
    px, pw, pb, ph = 0.50, 2.06, 0.40, 0.84
    bx = axes(px, pb, pw, ph)
    rx = axes(px, pb + ph + 0.04, pw, 0.22, sharex=bx)
    mx = axes(px + pw + 0.05, pb, 0.13, ph)

    steps = np.arange(0, 451)
    time = steps * STEP
    peak = kernel(np.arange(1, 6001)).max()
    unit = kernel(steps - DELAY) / peak / THRESHOLD_SYNAPSES  # potential, in thresholds, per synapse of the volley
    rise = on_target * unit
    fired = int(np.argmax(rise > 1.0))
    assert rise[fired] > 1.0 >= rise[fired - 1]
    after = kernel(steps - fired - DELAY) / peak / THRESHOLD_SYNAPSES  # per synapse from the target, once it has fired
    curves = np.array([int(row["synapses"]) * unit + int(row["synapses_from_target"]) * after for row in others])
    tops = curves.max(axis=1)
    assert tops.max() < 1.0, "another neuron reaches threshold"
    for curve in curves[np.argsort(tops)]:
        bx.plot(time, curve, color=style.GREY_DARK, lw=0.3, alpha=0.22, zorder=2, solid_capstyle="butt")
    bx.plot(time, curves[int(np.argmax(tops))], color=style.GREY_DARK, lw=0.8, zorder=3)
    bx.axhline(1.0, color=style.RULE, lw=0.5, zorder=1)
    bx.plot(time[: fired + 1], rise[: fired + 1], color=style.INK, lw=1.2, zorder=5)
    top = 1.36
    bx.plot([time[fired], time[fired]], [rise[fired], top], color=style.INK, lw=1.2, zorder=5, solid_capstyle="butt", clip_on=False)
    bx.set_xlim(0, 40)
    bx.set_ylim(-0.04, top)
    bx.set_xticks([0, 10, 20, 30, 40])
    bx.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    bx.set_xlabel("Time after the volley (ms)")
    bx.set_ylabel(r"Potential, $v/\theta$")
    bx.text(39.6, 1.03, "threshold", ha="right", va="bottom", fontsize=SIZE, color=style.SECONDARY)
    bx.text(time[fired] + 1.2, 1.13, f"target, {on_target} synapses", ha="left", va="center", fontsize=SIZE, color=style.INK)  # beside its spike, above the threshold, apart from the label of the others
    bx.text(39.6, 0.56, f"{len(others)} other neurons,\nat most {most} synapses", ha="right", va="bottom", fontsize=SIZE, color=style.INK, linespacing=1.12)

    # the spikes
    rx.vlines([0.12], [1.15], [2.0], color=style.SENSES, lw=1.2, zorder=3)
    rx.vlines([time[fired]], [0.0], [0.85], color=style.INK, lw=1.2, zorder=3)
    rx.set_ylim(-0.1, 2.1)
    rx.axis("off")
    rx.text(1.3, 1.575, f"{len(members)} forced spikes", ha="left", va="center", fontsize=SIZE, color=style.INK)
    rx.text(time[fired] + 1.2, 0.425, "the only evoked spike", ha="left", va="center", fontsize=SIZE, color=style.INK)

    # one mark for every neuron, at the synapses that the volley activates onto it
    volley = np.array([int(row["synapses"]) for row in others])
    mx.hlines(volley[volley > 0] / THRESHOLD_SYNAPSES, 0.0, 1.0, color=style.GREY_DARK, lw=0.45, alpha=0.3, zorder=2)
    mx.hlines([on_target / THRESHOLD_SYNAPSES], 0.0, 1.0, color=style.INK, lw=1.2, zorder=3)
    mx.set_xlim(0, 1)
    mx.set_ylim(*bx.get_ylim())
    mx.set_xticks([])
    mx.spines["bottom"].set_visible(False)
    mx.spines["left"].set_visible(False)
    mx.spines["right"].set_visible(True)
    mx.yaxis.tick_right()
    mx.yaxis.set_label_position("right")
    marks = [0, most, 162, on_target]
    mx.set_yticks([m / THRESHOLD_SYNAPSES for m in marks], [str(m) for m in marks])
    mx.axhline(1.0, color=style.RULE, lw=0.5, zorder=1)
    mx.tick_params(axis="y", left=False, labelleft=False, right=True, labelright=True)
    mx.annotate("synapses", (1.0, 1.0), xycoords="axes fraction", xytext=(0.0, 9.0), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=style.INK)  # axis-title size, above the line of the spike labels
    diagram.corner_label(fig, "b", 0.10, top=height - (pb + ph + 0.04 + 0.14))
    assert abs(tops.max() - most / THRESHOLD_SYNAPSES) < 1e-9
    print(f"(a, b) {len(members)} sensory neurons, {on_target} synapses on the target ({target['cell_type']}, {target['side']}), at most {most} on another neuron; "
          f"the target fires {time[fired]:.1f} ms after the volley; {len(others)} other neurons that are not stimulated receive a synapse from the volley "
          f"({int((volley > 0).sum())}) or only from the target ({int((volley == 0).sum())}); the highest potential among them is {tops.max():.3f} of the threshold")

    # ================================================================ (c) a neuron that can fire first
    square, bottom, gutter = 1.34, 0.40, 0.60
    c_left = 3.62
    d_left = c_left + square + gutter
    cx = axes(c_left, bottom, square, square)
    dx = axes(d_left, bottom, square, square)
    cw = axes(c_left, bottom + square + 0.12, square, 0.84)
    dw = axes(d_left, bottom + square + 0.12, square, 0.84)

    meet = (2.0 / 3.0, 0.5)
    plane(cx, True)
    cx.add_patch(Polygon([(TAU / 6, 0), (1, 0), (1, (TAU - 3) / 6), meet], closed=True, facecolor=ALONE, edgecolor="none", zorder=2))
    cx.add_patch(Polygon([meet, (1, (TAU - 3) / 6), (1, 0.75)], closed=True, facecolor=FIRST, edgecolor="none", zorder=2))
    cx.add_patch(Polygon([(0, TAU / 6), meet, (0.5, 1), (0, 1)], closed=True, facecolor=OTHER, edgecolor="none", zorder=2))
    cx.add_patch(Polygon([meet, (1, 0.75), (1, 1), (0.5, 1)], closed=True, facecolor=BEHIND, edgecolor="none", zorder=2))
    cx.plot([0, 1], [0, 0.75], color=style.INK, lw=0.5, dashes=(3.0, 2.0), zorder=4)
    cx.plot([0, 1], [TAU / 6, (TAU - 3) / 6], color=style.GREY_DARK, lw=1.0, zorder=5)
    cx.plot([TAU / 6, 0.5], [0, 1], color=style.INK, lw=1.1, zorder=6)
    along(cx, (0.225, 0.721), -0.5, "$k$ at threshold", above=True)
    along(cx, (0.566, 0.802), -3.0, "$j$ at threshold", above=False)
    along(cx, (0.32, 0.24), 0.75, "equal input", above=False)
    cx.text(0.865, 0.25, "only $j$", ha="center", va="center", fontsize=SIZE, color="white", zorder=7)  # where the region is widest
    cx.text(0.89, 0.555, "$j$ first", ha="center", va="center", fontsize=SIZE, color=style.INK, zorder=7)
    cx.text(0.73, 0.67, "$k$ first", ha="center", va="center", fontsize=SIZE, color=style.INK, zorder=7)
    cx.text(0.22, 0.44, "no neuron\nfires", ha="center", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1, zorder=7)
    cx.plot([1.0], [0.75], marker="o", ms=3.8, mfc=style.INK, mec="white", mew=0.5, clip_on=False, zorder=9)
    cx.annotate("ceiling of $j$:\n7.5 > $\\tau$", (1.0, 0.75), xytext=(0.91, 0.785), ha="right", va="bottom", fontsize=SIZE, color=style.INK, linespacing=1.1, zorder=9,
                arrowprops=dict(arrowstyle="-", lw=0.45, color=style.INK, shrinkA=0.5, shrinkB=2.2, relpos=(1.0, 0.0)))
    cx.text(0.25, 0.93, "only $k$", ha="center", va="center", fontsize=SIZE, color=style.INK, zorder=7)
    wiring(cw, {"a": 0.26, "b": 0.74}, {"j": (0.26, style.INK), "k": (0.74, style.GREY_DARK)},
           [("a", "j", 6, 0.5, 1.0), ("b", "j", 2, 0.78, 1.0), ("a", "k", 3, 0.78, -1.0), ("b", "k", 6, 0.5, -1.0)])
    diagram.corner_label(fig, "c", c_left - 0.46, top=0.142)

    # ================================================================ (d) a dominated neuron
    plane(dx, True)  # its own axis title: the same activities as in (c)
    edge = TAU / 8
    dx.add_patch(Polygon([(edge, 0), (1, 0), (1, 1), (0, 1), (0, edge), (edge, edge)], closed=True, facecolor=OTHER, edgecolor="none", zorder=2))
    dx.add_patch(Polygon([(TAU / 4 - 1, 1), (1, TAU / 4 - 1), (1, 1)], closed=True, facecolor=BEHIND, edgecolor="none", zorder=3))
    # lines are drawn where they bound a region: above the line of j, where j is behind everywhere, the thresholds of k and m
    # and the line of equal input bound none, and no ceiling has to be found, so (d) has no dashed line
    dx.plot([edge, edge], [0, edge], color=style.GREY_DARK, lw=1.0, zorder=5)
    dx.plot([0, edge], [edge, edge], color=style.GREY_DARK, lw=1.0, zorder=5)
    dx.plot([TAU / 4 - 1, 1], [1, TAU / 4 - 1], color=style.INK, lw=1.1, zorder=6)
    dx.text(edge - 0.024, 0.06, "$k$ at threshold", rotation=90, ha="right", va="bottom", fontsize=SIZE, color=style.INK, zorder=7)
    dx.text(0.03, edge + 0.022, "$m$ at threshold", ha="left", va="bottom", fontsize=SIZE, color=style.INK, zorder=7)
    along(dx, (0.8625, 0.3875), -1.0, "$j$ at threshold", above=False)
    dx.text(0.765, 0.85, "$j$ fires,\nnever first:\n$j$ = ½$k$ + ½$m$", ha="center", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1, zorder=7)
    dx.text(0.83, 0.12, "only $k$", ha="center", va="center", fontsize=SIZE, color=style.INK, zorder=7)
    dx.text(0.15, 0.86, "only $m$", ha="center", va="center", fontsize=SIZE, color=style.INK, zorder=7)
    dx.text(0.22, 0.44, "no neuron\nfires", ha="center", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1, zorder=7)
    wiring(dw, {"a": 0.27, "b": 0.73}, {"k": (0.07, style.GREY_DARK), "j": (0.50, style.INK), "m": (0.93, style.GREY_DARK)},
           [("a", "k", 8, 0.5, 1.0), ("a", "j", 4, 0.5, 1.0), ("b", "j", 4, 0.5, -1.0), ("b", "m", 8, 0.5, -1.0)])
    diagram.corner_label(fig, "d", d_left - 0.30, top=0.142)
    cw.text(0.0, 0.80, r"$\tau=5$", ha="left", va="center", fontsize=SIZE, color=style.INK)
    dw.text(0.285, 0.80, r"$\tau=5$", ha="center", va="center", fontsize=SIZE, color=style.INK)  # between k and j, as in (c)

    style.save(fig, "fig1_concept")


if __name__ == "__main__":
    main()
