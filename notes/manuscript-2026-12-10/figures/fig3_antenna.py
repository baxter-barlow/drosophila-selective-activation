"""Figure 3. Touch on the antenna and two inhibitory neurons (FlyWire).

(a) The neurons of the result, from their skeletons, seen from the front: the afferents of Johnston's
    organ, the afferents of the antennal bristles, the two CB1231b neurons and the five output neurons
    that they close; below, the same groups as a wiring diagram with excitatory or inhibitory synapse
    counts, and where in the brain the view lies.
(b) The factor by which one stroke of the antennal bristles raises the number of receptors of
    Johnston's organ that a pulse must recruit, against the interval from the start of the stroke to
    the pulse: geometric mean over the 15 outputs with a factor of at least 1.1, intact and with the
    two CB1231b neurons silenced.
(c) The same stroke given to other sensory classes: factor for the named types.
(d) Each of the 15 outputs, 10 to 30 ms after the stroke: factor with a pair silenced against the
    factor intact, for the two CB1231b neurons and for a comparison pair.
(e) Output neurons that can no longer fire first while a pair of inhibitory neurons fires at 100 Hz:
    the two CB1231b neurons and 40 matched pairs, counted by cell of the grid.
(f) Lead of the five closed outputs at rest and while the two neurons fire, and how many of 100,000
    random stimuli succeed at rest.

Reads source-data/antenna_*.csv and anatomy.npz (extract_main_figures.py, ../antenna/extract.py,
extract_anatomy.py).
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))

import anatomy  # noqa: E402
import diagram  # noqa: E402
import style  # noqa: E402

SIZE = 6.5
ORGAN = style.SENSES_MID
BRISTLES = style.SENSES
TWO = style.INHIBITION
OUTPUT = style.INK
ORGAN_NAME = "Johnston’s organ"
LAGS_READ = (10, 20, 30)
FACTOR_TICKS = [1, 1.5, 2, 3]


def read(name: str) -> list[dict[str, str]]:
    with (style.SOURCE / name).open() as handle:
        return list(csv.DictReader(handle))


def factor_axis(ax: plt.Axes) -> None:
    ax.set_yscale("log")
    ax.set_ylim(0.75, 3.3)  # room under 1 for the stroke, on the time axis of (c)
    ax.yaxis.set_major_locator(FixedLocator(FACTOR_TICKS))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in FACTOR_TICKS])
    ax.axhline(1.0, color=style.RULE, lw=0.5, zorder=0)


def swarm(ax: plt.Axes, centre: float, values: np.ndarray, diameter_in: float) -> np.ndarray:
    """Horizontal places for points at the given heights so that no two overlap (a beeswarm about `centre`)."""
    order = np.argsort(values)
    width_in = ax.bbox.width / ax.figure.dpi / (ax.get_xlim()[1] - ax.get_xlim()[0])
    heights = np.array([ax.transData.transform((0, v))[1] for v in values]) / ax.figure.dpi
    placed: list[tuple[float, float]] = []
    offsets = np.zeros(len(values))
    for i in order:
        candidate = 0.0
        for step in range(40):
            candidate = ((step + 1) // 2) * (1 if step % 2 else -1) * diameter_in
            if all(np.hypot(candidate - x, heights[i] - y) >= diameter_in * 0.98 for x, y in placed):
                break
        placed.append((candidate, heights[i]))
        offsets[i] = candidate / width_in
    return centre + offsets


def main() -> None:
    style.use()
    course = read("antenna_timecourse.csv")
    each = read("antenna_timecourse_outputs.csv")
    stimuli = read("antenna_stimuli.csv")
    pairs = read("antenna_pairs.csv")
    closed = read("antenna_closed.csv")
    circuit = read("antenna_circuit.csv")

    # the numbers that the text quotes
    intact = {int(r["lag_ms"]): float(r["geometric_mean_factor"]) for r in course if r["arm"] == "intact"}
    assert abs(intact[30] - 2.76) < 0.01 and abs(intact[150] - 1.02) < 0.01
    antenna = [r for r in stimuli if r["kind"] == "antennal bristles"][0]
    assert abs(float(antenna["named_types_factor"]) - 2.75) < 0.01
    others = [r for r in stimuli if r["kind"] in ("other head bristles", "other sensory class")]
    assert len(others) == 18 and max(float(r["named_types_factor"]) for r in others) < 2.12
    two, matched = pairs[0], pairs[1:]
    assert (int(two["ear_outputs_closed"]), int(two["other_outputs_closed"])) == (5, 0) and len(matched) == 40
    assert max(int(r["ear_outputs_closed"]) for r in matched) == 3 and max(int(r["other_outputs_closed"]) for r in matched) == 4
    assert len(closed) == 5 and all(float(r["lead_at_rest"]) > 1 > float(r["lead_with_two_cells"]) for r in closed)
    assert sum(int(r["random_patterns_that_lead"]) == 0 for r in closed) == 4

    width, height = style.TWO_COLUMNS, 3.12
    fig = plt.figure(figsize=(width, height))

    def axes(left: float, bottom: float, w: float, h: float, **keywords) -> plt.Axes:
        return fig.add_axes((left / width, bottom / height, w / width, h / height), **keywords)

    # ================================================================ (a) the neurons
    data = anatomy.load()
    view_x, view_y = (360.0, 700.0), (166.0, 378.0)
    aw = 2.10
    ah = aw * (view_y[1] - view_y[0]) / (view_x[1] - view_x[0])
    ax = axes(0.05, height - 0.036 - ah, aw, ah)
    anatomy.outline(ax, data, fill="#f5f5f5", edge="#a9a9a9", width=0.5)
    anatomy.territory(ax, data, "organ_front", fill="#cfe2f8", edge=ORGAN, width=0.6, zorder=2, edge_zorder=5.5)  # the edge drawn over the other neurons
    anatomy.leader(ax, "Johnston\u2019s\norgan", (365.0, 229.0), (414.0, 261.0), "left", start=(0.3, 0.0))
    anatomy.leader(ax, "closed\noutputs", (563.0, 187.5), (606.0, 219.5), "center", start=(0.85, 0.0))  # on a neurite of an output
    anatomy.neurons(ax, data, "fig3_closed", OUTPUT, width=0.26, zorder=3)
    anatomy.neurons(ax, data, "fig3_bristles", BRISTLES, width=0.30, zorder=4)
    anatomy.neurons(ax, data, "fig3_two", TWO, width=0.32, zorder=5)
    anatomy.frame(ax, view_x, view_y)
    ax.add_patch(Rectangle((view_x[0], view_y[0]), view_x[1] - view_x[0], view_y[1] - view_y[0], fill=False, edgecolor=style.GREY_MID, linewidth=0.6, zorder=9, clip_on=False))
    anatomy.scale_bar(ax, view_x[1] - 60.0, view_y[0] + 27.0, 50.0, "50 µm")
    anatomy.leader(ax, "antennal\nbristles", (402.0, 356.5), (483.0, 325.0), "center", start=(1.0, 0.75))  # on the bundle, 10 µm from any other group
    anatomy.leader(ax, "CB1231b", (643.5, 365.0), (643.0, 314.7), "center", start=(0.5, 1.0))  # on a CB1231b neurite 14 µm outside the territory of Johnston's organ, 6.7 µm from the outline, 4.3 µm from other neurons
    fig.text(0.09 / width, 1.0 - 0.142 / height, "(a)", ha="left", va="center", fontsize=9, color=style.INK, zorder=10)

    # ---------------------------------------------------------------- the same groups as a wiring diagram
    to_two = lambda source: sum(int(r["synapses"]) for r in circuit if r["source"] == source and r["target"].startswith("CB1231b"))
    to_closed = lambda source: sum(int(r["synapses"]) for r in circuit if r["source"] == source and not r["target"].startswith("CB1231b"))
    to_two_touch = to_two("antennal bristles (excitatory)")
    to_two_organ = to_two("Johnston's organ (excitatory)")
    two_to_closed = -to_closed("the two CB1231b neurons")
    organ_to_closed = to_closed("Johnston's organ (excitatory)")
    assert (to_two_touch, to_two_organ, two_to_closed, organ_to_closed) == (287, 623, 134, 369)
    wx = axes(0.05, 0.10, aw, height - 0.05 - ah - 0.20)
    wx.set_xlim(-15, 100)  # room on the left for the letter of the diagram
    wx.set_ylim(0, 53)
    wx.axis("off")
    top_box = diagram.inches(wx, (-15.0, 50.0))  # the top edge of the upper boxes
    fig.text(0.09 / width, (0.50 + 0.88 + 0.12) / height, "(b)", ha="left", va="center", fontsize=9, color=style.INK, zorder=10)  # level with the letters of the lower row
    boxes = {
        "touch": (15.8, 44.0, "antennal\nbristles (41)", BRISTLES),
        "organ": (15.8, 10.0, "Johnston\u2019s\norgan (1,092)", ORGAN),
        "two": (61.0, 44.0, "CB1231b\n(2)", TWO),
        "closed": (84.0, 10.0, "closed\noutputs (5)", OUTPUT),
    }
    half_h = 6.0
    for name, (x, y, text, colour) in boxes.items():
        half_w = {"touch": 16.8, "organ": 16.8, "two": 14.2, "closed": 15.0}[name]
        wx.add_patch(Rectangle((x - half_w, y - half_h), 2 * half_w, 2 * half_h, facecolor="white", edgecolor=colour, linewidth=0.8, zorder=3))
        wx.text(x, y, text, ha="center", va="center", fontsize=SIZE, color=style.INK, linespacing=1.08, zorder=4)
    thick = lambda n: 0.9  # one width for every connection: the numbers on the arrows say how many synapses
    diagram.edge(wx, (33.0, 44.0), (46.4, 44.0), width=thick(to_two_touch), colour=style.GREY_DARK, gap=(1.5, 1.5), label=f"{to_two_touch}", at=0.5, side=1.0, away=6.0)
    diagram.edge(wx, (24.2, 16.0), (51.0, 38.0), width=thick(to_two_organ), colour=style.GREY_DARK, gap=(1.5, 1.5), label=f"{to_two_organ}", at=0.45, side=1.0, away=8.7)
    diagram.edge(wx, (68.0, 38.0), (82.0, 16.0), width=thick(two_to_closed), colour=style.GREY_DARK, ending="bar", bar_direction=(1.0, 0.0), gap=(1.5, 1.6), label=f"{two_to_closed}", at=0.5, side=1.0, away=9.8)
    diagram.edge(wx, (33.0, 10.0), (68.6, 10.0), width=thick(organ_to_closed), colour=style.GREY_DARK, gap=(1.5, 1.5), label=f"{organ_to_closed}", at=0.5, side=1.0, away=5.5)
    # where in the brain the view lies
    whole_x, whole_y = (160.0, 900.0), (55.0, 461.0)  # a margin, so that the outline stays inside the frame of the inset
    iw = 0.35  # narrow enough to leave the nearest neurite (x 460 µm) uncovered
    ih = iw * (whole_y[1] - whole_y[0]) / (whole_x[1] - whole_x[0])
    corner = diagram.inches(ax, (view_x[0], view_y[0]))  # upper left corner of the anatomy
    ix = fig.add_axes(((corner[0] + 0.235) / width, (corner[1] - 0.015 - ih) / height, iw / width, ih / height))
    ix.add_patch(Rectangle((whole_x[0], whole_y[0]), whole_x[1] - whole_x[0], whole_y[1] - whole_y[0], facecolor="white", edgecolor=style.GREY_MID, linewidth=0.5, zorder=-1))
    anatomy.outline(ix, data, fill="#ececec", edge="#8f8f8f", width=0.35)
    anatomy.territory(ix, data, "organ_front", fill="#cfe2f8", edge=ORGAN, width=0.3, zorder=2)
    ix.add_patch(Rectangle((view_x[0], view_y[0]), view_x[1] - view_x[0], view_y[1] - view_y[0], fill=False, edgecolor=style.INK, linewidth=0.6, zorder=5))
    anatomy.frame(ix, whole_x, whole_y)
    print(f"(a) excitatory synapses: bristles onto the two {to_two_touch}, {ORGAN_NAME} onto the two {to_two_organ}, onto the five closed outputs {organ_to_closed}; "
          f"inhibitory synapses of the two onto the five {two_to_closed}")

    # ================================================================ (b) the factor in time
    top_bottom, top_h = 2.02, 0.84
    b_left, b_w = 2.86, 1.12
    bx = axes(b_left, top_bottom, b_w, top_h)
    arms = {}
    for arm in ("intact", "the two cells silenced"):
        arms[arm] = np.array(sorted((int(r["lag_ms"]), float(r["geometric_mean_factor"])) for r in course if r["arm"] == arm))
    lags = arms["intact"][:, 0]
    assert np.array_equal(lags, arms["the two cells silenced"][:, 0])
    bx.fill_between(lags, arms["the two cells silenced"][:, 1], arms["intact"][:, 1], color=style.INHIBITION_PALE, alpha=0.7, linewidth=0, zorder=1)
    bx.plot(lags, arms["intact"][:, 1], color=style.INK, lw=1.2, marker="o", ms=2.6, mec="none", zorder=4)
    bx.plot(lags, arms["the two cells silenced"][:, 1], color=TWO, lw=1.2, marker="o", ms=3.0, mfc="white", mec=TWO, mew=0.7, zorder=3)  # open: silenced
    factor_axis(bx)
    bx.set_xlim(-6, 156)
    bx.set_xticks([0, 50, 100, 150])
    bx.xaxis.set_minor_locator(NullLocator())
    bx.set_xlabel("Interval from stroke to pulse (ms)")
    bx.set_ylabel("Relative receptors\nneeded, $n/n_0$", linespacing=1.2)
    for y, colour, text in ((2.95, style.INK, "intact"), (2.35, TWO, "CB1231b\nsilenced")):  # a key in the empty upper right
        bx.plot([78, 90], [y, y], color=colour, lw=1.2, solid_capstyle="butt")
        bx.plot([84], [y], marker="o", ms=2.6 if colour == style.INK else 3.0, mfc=colour if colour == style.INK else "white", mec=colour, mew=0.7, zorder=5)
        lines = text.count("\n") + 1
        bx.text(95, y / 1.09 ** (lines - 1), text, ha="left", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1)
    # the stroke: every bristle neuron fires 5 spikes 5 ms apart, the first within the first 10 ms
    bx.add_patch(Rectangle((0.0, 0.847), 30.0, 0.039, facecolor=BRISTLES, edgecolor="none", zorder=5))
    bx.text(36.0, 0.866, "stroke", ha="left", va="center", fontsize=SIZE, color=style.INK)
    diagram.corner_label(fig, "c", b_left - 0.52, top=0.142)  # at the outer edge of its axis title

    # ================================================================ (c) other sensory classes
    c_left, c_w = 4.52, 1.15
    cx = axes(c_left, top_bottom, c_w, top_h)
    factor_axis(cx)
    cx.set_xlim(-0.47, 2.52)
    places = (0.0, 1.0, 2.0)  # columns 0.385 in apart: the names stay apart, and the eleven ties at 1 in the third stay clear of the second
    groups = [("antennal bristles", "antennal\nbristles"), ("other head bristles", "other\nbristles"), ("other sensory class", "other\nclasses")]
    for position, (kind, _label) in enumerate(groups):
        values = np.array([float(r["named_types_factor"]) for r in stimuli if r["kind"] == kind])
        chosen = kind == "antennal bristles"
        spots = swarm(cx, places[position], values, diameter_in=0.034)
        cx.scatter(spots, values, s=7 if chosen else 5.5, color=BRISTLES if chosen else style.GREY_DARK, linewidths=0, zorder=3)
        top = int(np.argmax(values))
        if kind != "other sensory class":
            cx.annotate(f"{values[top]:.2f}", (spots[top], values[top]), xytext=(4.0, 0), textcoords="offset points", ha="left", va="center", fontsize=SIZE, color=style.INK)
    cx.set_xticks(places)
    cx.set_xticklabels([label for _kind, label in groups], fontsize=SIZE, linespacing=1.05)
    cx.tick_params(axis="x", length=0, pad=3)
    cx.set_xlabel("Stroke given to", labelpad=2.0)
    cx.set_ylabel("$n/n_0$")  # the six named types, as the caption says
    diagram.corner_label(fig, "d", c_left - 0.42, top=0.142)

    # ================================================================ (d) each output with a pair silenced
    bottom, low_h = 0.50, 0.88
    by_arm: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for r in each:
        if r["raised"] == "1" and int(r["lag_ms"]) in LAGS_READ:
            by_arm[(r["arm"], r["place"])][int(r["lag_ms"])] = float(np.log(float(r["factor"])))
    places = sorted({r["place"] for r in each if r["raised"] == "1"}, key=int)
    assert len(places) == 15

    def peak(arm: str, place: str) -> float:
        values = by_arm.get((arm, place), {})
        return float(np.mean([values[lag] for lag in LAGS_READ if lag in values])) if values else float("nan")

    base = np.array([peak("intact", p) for p in places])
    cells = np.array([peak("the two cells silenced", p) for p in places])
    pair = np.array([peak("the two strongest other inhibitors silenced", p) for p in places])
    known = np.isfinite(pair)
    lower_two, higher_two = int((cells < base - 1e-9).sum()), int((cells > base + 1e-9).sum())
    lower_pair, higher_pair = int((pair[known] < base[known] - 1e-9).sum()), int((pair[known] > base[known] + 1e-9).sum())
    share_two = 1 - cells.sum() / base.sum()
    share_pair = 1 - pair[known].sum() / base[known].sum()
    assert (lower_two, higher_two, lower_pair, higher_pair, int(known.sum())) == (13, 0, 5, 2, 14)
    assert abs(share_two - 0.22) < 0.005 and abs(share_pair - 0.03) < 0.005
    d_left, d_w = 6.08, 0.84
    dx = axes(d_left, top_bottom, d_w, top_h)
    dx.plot([0.95, 6.0], [0.95, 6.0], color=style.RULE, lw=0.5, zorder=1)
    dx.scatter(np.exp(base[known]), np.exp(pair[known]), s=6, color=style.GREY_MID, linewidths=0, zorder=3)  # small filled gray, seen through the open red rings drawn over them
    dx.scatter(np.exp(base), np.exp(cells), s=9, facecolors="none", edgecolors=TWO, linewidths=0.8, zorder=4)  # open: silenced; on top, unfilled
    dx.set_xscale("log")
    dx.set_yscale("log")
    for axis in (dx.xaxis, dx.yaxis):
        axis.set_minor_locator(NullLocator())
    dx.set_xlim(0.95, 6.0)
    dx.set_ylim(0.95, 6.0)
    dx.set_xticks([1, 2, 3, 5], ["1", "2", "3", "5"])
    dx.set_yticks([1, 2, 3, 5], ["1", "2", "3", "5"])
    dx.set_aspect("equal")
    dx.set_xlabel("$n/n_0$, intact")
    dx.set_ylabel("$n/n_0$, pair silenced")
    for row, (face, edge, text) in enumerate((("none", TWO, "CB1231b"), (style.GREY_MID, "none", "comparison"))):
        y = 5.45 / 1.25**row
        dx.scatter([1.08], [y], s=9 if edge == TWO else 6, facecolors=face, edgecolors=edge, linewidths=0.8 if edge == TWO else 0, zorder=4)
        dx.text(1.22, y, text, ha="left", va="center", fontsize=SIZE, color=style.INK)
    diagram.corner_label(fig, "e", d_left - 0.38, top=0.142)
    print(f"(d) 10 to 30 ms: with the two CB1231b silenced {lower_two} of 15 lower, {higher_two} higher (summed logarithm {share_two:.3f} lower); "
          f"with the comparison pair {lower_pair} lower, {higher_pair} higher of {int(known.sum())} ({share_pair:.3f})")

    # ================================================================ (e) the two neurons against matched pairs
    e_left, e_w = 3.06, 1.16
    ex = axes(e_left, bottom, e_w, low_h)
    grid = Counter((int(r["ear_outputs_closed"]), int(r["other_outputs_closed"])) for r in matched)
    assert sum(grid.values()) == 40
    most = max(grid.values())
    for (x, y), n in grid.items():
        shade = 0.88 - 0.50 * (np.log(n) / np.log(most))
        ex.add_patch(Rectangle((x - 0.46, y - 0.46), 0.92, 0.92, facecolor=str(shade), edgecolor="none", zorder=2))
        ex.text(x, y, str(n), ha="center", va="center", fontsize=SIZE, color="white" if shade < 0.55 else style.INK, zorder=3)
    ex.add_patch(Rectangle((5 - 0.46, 0 - 0.46), 0.92, 0.92, facecolor=TWO, edgecolor="none", zorder=2))
    ex.text(5, 0, "1", ha="center", va="center", fontsize=SIZE, color="white", zorder=3)  # one pair, counted like the others
    ex.plot([5.0, 5.0], [0.56, 1.47], color=style.INK, lw=0.45, zorder=3)
    ex.text(5.46, 1.62, "CB1231b\npair at\n100 Hz", ha="right", va="bottom", fontsize=SIZE, linespacing=1.08, color=style.INK)
    ex.set_xlim(-0.6, 5.6)
    ex.set_ylim(-0.6, 4.6)
    ex.set_xticks(range(6))
    ex.set_yticks(range(5))
    ex.tick_params(length=0, pad=5.5)
    for side in ("left", "bottom"):
        ex.spines[side].set_visible(False)
    ex.set_xlabel("Closed among the 71 fed\nby Johnston\u2019s organ", linespacing=1.2)
    ex.set_ylabel("Closed among\nthe other 123", linespacing=1.2)
    ex.text(5.6, 4.15, "40 matched pairs", ha="right", va="center", fontsize=SIZE, color=style.SECONDARY)
    diagram.corner_label(fig, "f", b_left - 0.52, top=height - (bottom + low_h + 0.12))  # under the letter of (c)

    # ================================================================ (f) the five closed outputs
    f_left, f_w = 5.42, 0.86
    fx = axes(f_left, bottom, f_w, low_h)
    names = [r["output"].replace("_", " ") for r in closed]
    for name in set(names):  # two neurons of one type and side get a letter
        spots = [i for i, n in enumerate(names) if n == name]
        if len(spots) > 1:
            for number, i in zip("12", spots):
                names[i] = f"{name}{number}"
    fx.axvspan(0.54, 1.0, color=style.GREY_PALE, zorder=0, linewidth=0)
    fx.axvline(1.0, color=style.RULE, lw=0.5, zorder=1)
    fx.set_xlim(0.54, 1.40)
    fx.set_ylim(-0.6, len(closed) - 0.25)
    for i, r in enumerate(closed):
        y = len(closed) - 1 - i
        rest, gated = float(r["lead_at_rest"]), float(r["lead_with_two_cells"])
        diagram.edge(fx, (rest, y), (gated, y), width=0.6, colour=style.GREY_DARK, ending="none", gap=(2.4, 2.9), zorder=2)
        fx.scatter([rest], [y], s=12, color=style.INK, linewidths=0, zorder=3)
        fx.scatter([gated], [y], s=12, color=TWO, linewidths=0, zorder=3)
        fx.text(gated - 0.075, y, f"{gated:.2f}", ha="right", va="center", fontsize=SIZE, color=style.INK, zorder=4)
        fx.text(1.62, y, r["random_patterns_that_lead"], ha="right", va="center", fontsize=SIZE, color=style.INK, clip_on=False)
    top_row = len(closed) - 0.25
    fx.text(0.745, top_row, "cannot\nfire first", ha="center", va="bottom", fontsize=SIZE, color=style.INK, linespacing=1.1)  # same spacing as the header beside it, so the lines align
    fx.text(1.63, top_row, "successes\nper 100,000", ha="right", va="bottom", fontsize=SIZE, color=style.INK, linespacing=1.1, clip_on=False)  # two lines, level with "cannot fire first", clear of (e)
    fx.set_xticks([0.6, 1.0, 1.4], ["0.6", "1.0", "1.4"])
    fx.set_yticks(range(len(closed) - 1, -1, -1), names)
    fx.tick_params(axis="y", length=0, pad=6, labelsize=SIZE)
    fx.spines["left"].set_visible(False)
    fx.set_xlabel("Lead, $V_j/T$")
    from matplotlib.lines import Line2D
    for x, face, edge, text in ((5.06, style.INK, style.INK, "at rest"), (5.48, TWO, TWO, "CB1231b at 100 Hz")):  # the key, on its own line
        fig.add_artist(Line2D([x], [0.095], transform=fig.dpi_scale_trans, marker="o", ms=3.5, mfc=face, mec=edge, mew=0.9, linestyle="none"))
        fig.text(x + 0.065, 0.095, text, transform=fig.dpi_scale_trans, ha="left", va="center", fontsize=SIZE, color=style.INK)
    diagram.corner_label(fig, "g", f_left - 0.66, top=height - (bottom + low_h + 0.12))
    print(f"(f) leads at rest {[float(r['lead_at_rest']) for r in closed]}, with the two firing {[float(r['lead_with_two_cells']) for r in closed]}")

    style.save(fig, "fig3_antenna")


if __name__ == "__main__":
    main()
