"""Figure 2. Limits of sensory stimulation, neuron by neuron and in total.

(a) Every output neuron with excitatory sensory input: its ceiling against the number of excitatory
    sensory synapses it receives. A neuron can fire first in a rate class only if its ceiling exceeds
    T/Y, the level of the class; to the right of the vertical line of a class it has enough synapses
    to reach threshold. Dark: a sensory address was found. The dominated neurons have a ceiling of
    zero and are drawn below the break.
(b) On the same vertical axis, the number of output neurons whose ceiling exceeds a level (those
    that can fire first) and the number whose synapses do (those with enough synapses), with the
    number that can fire first under random wiring with the same degrees (100 draws) at the level of
    each class. Below the break: all rates.
(c) The stored certificate of one dominated neuron, a proboscis motor neuron: from every sensory
    neuron, a weighted combination of two other neurons receives at least as many synapses.

Reads source-data/outputs_status.csv, stimulus_classes.csv, limits_random_wiring.csv, senses_attained.csv,
certificate_example.csv and certificate_example.json.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as effects
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import diagram  # noqa: E402
import style  # noqa: E402

SIZE = 6.5
CLASSES = [("one spike", "one spike"), ("150 a second", "150 Hz trains"), ("gap of 23 steps", "2.3 ms apart")]


def read(name: str) -> list[dict[str, str]]:
    with (style.SOURCE / name).open() as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    style.use()
    status = read("outputs_status.csv")
    supply = np.array([float(row["sensory_synapses"]) for row in status])
    ceiling = np.array([float(row["ceiling"]) for row in status])
    address = np.array([row["volley_address"] == "1" or row["train_address"] == "1" for row in status])
    taus = {row["class"]: float(row["tau"]) for row in read("stimulus_classes.csv")}
    draws = read("limits_random_wiring.csv")
    attained = {row["class"]: row for row in read("senses_attained.csv")}
    number = lambda text: int(text) if text else 0
    total = len(status)
    assert total == 1409 and int(address.sum()) == 159 and len(draws) == 100

    width, height = style.TWO_COLUMNS, 3.00
    fig = plt.figure(figsize=(width, height))

    def axes(left: float, bottom: float, w: float, h: float, **keywords) -> plt.Axes:
        return fig.add_axes((left / width, bottom / height, w / width, h / height), **keywords)

    left, wide, base, tall, strip = 0.54, 2.16, 0.76, 1.98, 0.26
    b_left, b_wide = 3.50, 1.62
    ax = axes(left, base, wide, tall)
    rug = axes(left, 0.40, wide, strip, sharex=ax)
    bx = axes(b_left, base, b_wide, tall, sharey=ax)
    bar = axes(b_left, 0.40, b_wide, strip, sharex=bx)

    # ================================================================ (a) ceiling against synapses
    touched = supply > 0
    free = touched & (ceiling > 0)
    dominated = touched & (ceiling <= 0)
    assert int(touched.sum()) == 747 and int(dominated.sum()) == 377 and not (address & ~free).any()
    low, high = 0.2, 6000.0
    ax.plot([1, high], [1, high], color=style.RULE, lw=0.5, zorder=1)
    slope = float(np.degrees(np.arctan((tall / np.log10(high / low)) / (wide / np.log10(high / 0.8)))))
    ax.text(150.0, 330.0, "ceiling = synapses", rotation=slope, rotation_mode="anchor", ha="right", va="bottom", fontsize=SIZE, color=style.SECONDARY)
    for key, _short in CLASSES:
        tau = taus[key]
        ax.plot([tau, high], [tau, tau], color=style.RULE, lw=0.5, zorder=2)
        ax.plot([tau, tau], [low, tau], color=style.RULE, lw=0.5, zorder=2)
        rug.plot([tau, tau], [0, 1], color=style.RULE, lw=0.5, zorder=2)
    sought = free & (ceiling > taus["150 a second"])  # addresses were sought only within the limit for trains of up to 150 Hz
    missing = sought & ~address
    unsought = free & ~sought
    assert not (address & ~sought).any() and (int(missing.sum()), int(unsought.sum())) == (35, 176)
    ax.scatter(supply[unsought], ceiling[unsought], s=5.0, facecolors="white", edgecolors=style.GREY_MID, linewidths=0.5, zorder=3)
    ax.scatter(supply[missing], ceiling[missing], s=6.5, marker="s", facecolors="white", edgecolors=style.INK, linewidths=0.55, zorder=5)  # drawn over the others
    ax.scatter(supply[address], ceiling[address], s=5.5, color=style.SENSES, edgecolors="white", linewidths=0.2, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, high)
    ax.set_ylim(low, high)
    decades = [1, 10, 100, 1000]
    ax.yaxis.set_major_locator(FixedLocator(decades))
    ax.yaxis.set_major_formatter(FuncFormatter(style.thousands))
    ax.yaxis.set_minor_locator(FixedLocator([m * 10.0**e for e in range(-1, 4) for m in range(2, 10)]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Ceiling (synapses)")
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    legend = ((style.SENSES, f"address found ({int(address.sum())})"), (style.INK, f"no address found ({int(missing.sum())})"),
              (style.GREY_MID, f"not sought ({int(unsought.sum())})"), (style.GREY_DARK, f"dominated ({int(dominated.sum())})"))
    for (colour, text), y in zip(legend, (1700.0, 800.0, 380.0, 180.0)):  # above the diagonal, where no neuron can lie; below the DNg57 label
        if colour == style.GREY_MID:  # not sought: open
            ax.scatter([1.25], [y], s=6.0, facecolors="white", edgecolors=style.GREY_MID, linewidths=0.5, zorder=5)
        elif colour == style.GREY_DARK:  # dominated: as in the strip below the break
            ax.scatter([1.25], [y], s=4.5, color=colour, alpha=0.75, linewidths=0, zorder=5)  # as the strip looks where its points overlap
        elif colour == style.INK:  # no address found: open square
            ax.scatter([1.25], [y], s=7.0, marker="s", facecolors="white", edgecolors=style.INK, linewidths=0.55, zorder=5)
        else:
            ax.scatter([1.25], [y], s=7.0, marker="o", color=colour, linewidths=0, zorder=5)
        ax.text(1.62, y, text, ha="left", va="center", fontsize=SIZE, color=style.INK)

    certificate_neuron = json.loads((style.SOURCE / "certificate_example.json").read_text())["dominated"]["neuron"]
    names_of_shown = [i for i, row in enumerate(status) if row["neuron"] == str(certificate_neuron)][0]
    spread = np.random.default_rng(20261210).uniform(0.14, 0.86, int(dominated.sum()))
    shown_row = int(np.flatnonzero(np.flatnonzero(dominated) == names_of_shown)[0])
    spread[shown_row] = 0.5  # the neuron of (c) sits on its ring
    rug.scatter(supply[dominated], spread, s=3.6, color=style.GREY_DARK, alpha=0.5, linewidths=0, zorder=3)
    rug.set_ylim(0, 1)
    rug.set_yticks([0.5], ["0"])
    rug.xaxis.set_major_locator(FixedLocator(decades))
    rug.xaxis.set_major_formatter(FuncFormatter(style.thousands))
    rug.xaxis.set_minor_locator(FixedLocator([m * 10.0**e for e in range(0, 4) for m in range(2, 10)]))
    rug.xaxis.set_minor_formatter(NullFormatter())
    rug.set_xlabel("Excitatory sensory synapses")
    for axis, y, scale in ((ax, 0.0, 1.0), (rug, 1.0, tall / strip)):  # the break between the logarithmic part and zero
        axis.plot([-0.020, 0.020], [y - 0.010 * scale, y + 0.010 * scale], transform=axis.transAxes, color=style.INK, lw=0.6, clip_on=False)

    # the example of (c) and the example of Fig. 1, marked and named in place
    names = {row["neuron"]: place for place, row in enumerate(status)}
    certificate = json.loads((style.SOURCE / "certificate_example.json").read_text())
    shown = names[str(certificate["dominated"]["neuron"])]
    assert dominated[shown]
    rug.scatter([supply[shown]], [0.5], s=15, facecolors="none", edgecolors=style.INK, linewidths=0.7, zorder=6)
    rug.text(supply[shown] * 1.32, 0.5, f"{certificate['dominated']['cell_type']} (c)", ha="left", va="center", fontsize=SIZE, color=style.INK, zorder=6)
    example = names["115612"]
    assert status[example]["cell_type"] == "DNg57" and address[example]
    # DNg57: its own dot edged in ink (a ring would touch the square of the neuron beside it), named by a leader that ends on that edge
    ax.scatter([supply[example]], [ceiling[example]], s=5.5, color=style.SENSES, edgecolors=style.INK, linewidths=0.6, zorder=6)
    note = ax.annotate("DNg57 (Fig. 1)", xy=(supply[example], ceiling[example]), xytext=(supply[example] * 1.04, ceiling[example] * 7.5), ha="right", va="center", fontsize=SIZE,
                       color=style.INK, arrowprops=dict(arrowstyle="-", lw=0.45, color=style.INK, shrinkA=1.0, shrinkB=1.6, relpos=(1.0, 0.2)), zorder=6)  # ends on the edge of the dot
    diagram.corner_label(fig, "a", 0.09, top=0.142)
    print(f"(a) {int(touched.sum())} output neurons with excitatory sensory synapses: {int(free.sum())} with a ceiling above zero, {int(dominated.sum())} dominated; "
          f"{int(address.sum())} with a sensory address; marked: {certificate['dominated']['cell_type']} ({supply[shown]:.0f} synapses) and DNg57 ({supply[example]:.0f}, ceiling {ceiling[example]:.0f})")

    # ================================================================ (b) how many neurons exceed a level
    # exact steps: between two neighbouring values that occur, the count of neurons above a level is constant
    inside = lambda v: v[(v > low) & (v < high)]
    edges = np.unique(np.concatenate([[low, high], inside(ceiling), inside(supply)]))
    above_ceiling = np.array([(ceiling > e).sum() for e in edges[:-1]])
    above_supply = np.array([(supply > e).sum() for e in edges[:-1]])
    assert (above_supply >= above_ceiling).all()
    top_supply = int(np.flatnonzero(above_supply >= 1)[-1]) + 1
    top_ceiling = int(np.flatnonzero(above_ceiling >= 1)[-1]) + 1
    bx.fill_betweenx(edges[: top_supply + 1], np.append(above_ceiling[:top_supply], above_ceiling[top_supply - 1]),
                     np.append(above_supply[:top_supply], above_supply[top_supply - 1]), step="post", color=style.GREY_PALE, linewidth=0, zorder=1)
    bx.stairs(above_supply[:top_supply], edges[: top_supply + 1], orientation="horizontal", baseline=None, color=style.GREY_DARK, lw=0.9, zorder=3)
    bx.stairs(above_ceiling[:top_ceiling], edges[: top_ceiling + 1], orientation="horizontal", baseline=None, color=style.SENSES, lw=1.4, zorder=4)
    span = 780.0
    shown_addresses: list[int] = []
    shown_first: list[str] = []
    for key, short in CLASSES:
        tau = taus[key]
        can, enough = int((ceiling > tau).sum()), int((supply > tau).sum())
        random = np.array([int(row[key]) for row in draws])
        bx.plot([0, enough], [tau, tau], color=style.RULE, lw=0.5, zorder=2)
        made = number(attained[key]["made_first_in_a_run"])  # neurons that a stimulus of this class made fire first in a simulation
        if made:  # thin: fired first in a run; thick: fired alone (an address)
            assert made <= can
            bx.plot([0, made], [tau, tau], color=style.SENSES, lw=1.1, solid_capstyle="butt", zorder=4.6)
            shown_first.append(f"{made}" if made == can else f"{made} of {can}")  # 193 of 194: one did not
        addressed = number(attained[key]["alone_whole_run_nothing_silenced"])  # neurons with an address made of stimuli of this class
        if addressed:  # addresses were sought for single spikes and for trains up to 150 Hz only
            bx.plot([0, addressed], [tau, tau], color=style.SENSES, lw=2.6, solid_capstyle="butt", zorder=5)
            shown_addresses.append(addressed)
        bx.plot([can], [tau], marker="o", ms=3.8, mfc=style.SENSES, mec="white", mew=0.5, zorder=6)
        bx.plot([random.mean()], [tau], marker="D", ms=3.3, mfc="white", mec=style.INK, mew=0.75, zorder=6)
        bx.annotate(f"{can}", xy=(can, tau), xytext=(can - 46, tau / 2.05), ha="right", va="center", fontsize=SIZE, color=style.INK, zorder=7,
                    arrowprops=dict(arrowstyle="-", lw=0.45, color=style.INK, shrinkA=0.5, shrinkB=2.3))
        # the level of the class runs across from (a), with its name in between
        start = diagram.inches(ax, (high, tau))
        stop = diagram.inches(bx, (0.0, tau))
        fig.add_artist(Line2D([start[0], stop[0]], [start[1], stop[1]], transform=fig.dpi_scale_trans, color=style.RULE, lw=0.5, zorder=1))
        ax.text(high / 1.12, tau * 1.17, {"gap of 23 steps": "435 Hz trains"}.get(key, short), ha="right", va="bottom", fontsize=SIZE, color=style.INK)  # each name sits on its level, inside (a)
        print(f"(b) {key}: level {tau:.2f}; can fire first {can}; fired first in a run {made}; fired alone {addressed}; enough synapses {enough}; random wiring {random.mean():.1f} ({random.min()} to {random.max()})")
    bx.set_xlim(0, span)
    bx.spines["left"].set_visible(False)  # the scale of (b) is on the right
    bx.tick_params(axis="y", which="both", left=False, labelleft=False)  # the levels come across from (a)
    bx.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    bx.yaxis.set_major_formatter(FuncFormatter(style.thousands))
    bx.tick_params(axis="y", which="major", right=True, labelright=True, length=3.0)  # its own scale, on the right, where nothing crosses
    bx.yaxis.set_label_position("right")
    bx.set_ylabel("Level (synapses)", rotation=90, labelpad=3.0)  # along its own spine, the gutter widened so that it stands apart from the title of (c)
    bx.spines["right"].set_visible(True)
    bx.tick_params(axis="y", which="minor", left=False)
    bx.plot([int(touched.sum())] * 2, [low, 175.0], color=style.RULE, lw=0.5, zorder=1)  # the 747 with input; stops below the key
    bx.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    bx.spines["bottom"].set_visible(False)
    bx.text(185, 0.50, "can\nfire first", ha="center", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1)
    bx.text(560, 0.50, "cannot\nfire first", ha="center", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1)
    bx.text(727, 185, f"{int(touched.sum())} with\nsensory input", ha="right", va="top", fontsize=SIZE, color=style.SECONDARY, linespacing=1.1)
    # the two curves named where they run apart
    at = 2.2
    bx.text(int((ceiling > at).sum()) - 26, at, "ceiling", ha="right", va="center", fontsize=SIZE, color=style.INK)
    at = 560.0  # where the curve of synapses is clear of everything else
    bx.text(int((supply > at / 1.6).sum()) + 14, at, "sensory\nsynapses", ha="left", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1)
    for y, (face, edge, text) in zip((4200.0, 2400.0, 1370.0), (("white", style.INK, "random wiring"),
                                                                      (1.1, None, "fired first in a run"), (2.6, None, "fired alone (address)"))):  # a key only; the counts are on the bars and in the caption
        if edge is None:
            bx.plot([292, 320], [y, y], color=style.SENSES, lw=face, solid_capstyle="butt", zorder=6)
        else:
            bx.plot([306], [y], marker="D" if face == "white" else "o", ms=3.3 if face == "white" else 3.8, mfc=face, mec=edge, mew=0.75 if face == "white" else 0.5, zorder=6)
        lines = text.count("\n") + 1
        bx.text(338, y / 1.30 ** (lines - 1), text, ha="left", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1)  # first line level with its marker

    # unbounded rates: the same two counts at a level just above zero
    random = np.array([int(row["no bound"]) for row in draws])
    can, enough = int(free.sum()), int(touched.sum())
    bar.add_patch(Rectangle((can, 0.22), enough - can, 0.56, facecolor=style.GREY_PALE, edgecolor="none", zorder=1))
    bar.plot([enough, enough], [0.22, 0.78], color=style.GREY_DARK, lw=0.9, zorder=5, solid_capstyle="butt")
    bar.plot([can], [0.5], marker="o", ms=3.8, mfc=style.SENSES, mec="white", mew=0.5, zorder=7)
    bar.plot([random.mean()], [0.5], marker="D", ms=5.6, mfc="none", mec=style.INK, mew=0.75, zorder=6)
    bar.text(can - 50, 0.58, f"unbounded rates:\n{can} (random {random.mean():.0f})", ha="right", va="center", fontsize=SIZE, color=style.INK, linespacing=1.2, zorder=7)
    bar.text((can + enough) / 2, 0.5, f"{enough - can}\ndominated", ha="center", va="center", fontsize=SIZE, color=style.INK, linespacing=1.05, zorder=7)
    start = diagram.inches(rug, (high, 0.5))
    stop = diagram.inches(bar, (0.0, 0.5))
    bar.set_ylim(0, 1)
    bar.set_yticks([0.5], ["0"])  # the level of the strip, as below the break in (a)
    bar.tick_params(axis="y", left=False, labelleft=False, right=True, labelright=True, length=3.0)
    bar.spines["left"].set_visible(False)
    bar.spines["right"].set_visible(True)
    bar.set_xticks([0, 200, 400, 600])
    bar.set_xlabel("Output neurons above each level")
    diagram.corner_label(fig, "b", b_left - 0.20, top=0.142)
    from matplotlib.transforms import ScaledTranslation
    for axis, y, scale in ((bx, 0.0, 1.0), (bar, 1.0, tall / strip)):  # the break on the right spine, drawn as in (a)
        axis.plot([0.980, 1.020], [y - 0.010 * scale, y + 0.010 * scale], transform=axis.transAxes, color=style.INK, lw=0.6, clip_on=False)
    print(f"(b) unbounded rates: {can} with a ceiling above zero, {enough - can} dominated; random wiring {random.mean():.1f} ({random.min()} to {random.max()})")

    # ================================================================ (c) one certificate
    rows = [row for row in read("certificate_example.csv") if int(row["onto_dominated"]) > 0]
    rows.sort(key=lambda row: (-int(row["onto_dominated"]), -float(row["cover"])))
    first, second = certificate["others"]
    onto = np.array([int(row["onto_dominated"]) for row in rows])
    part_one = first["weight"] * np.array([int(row[f"onto_{first['cell_type']}"]) for row in rows])
    part_two = second["weight"] * np.array([int(row[f"onto_{second['cell_type']}"]) for row in rows])
    assert np.allclose(part_one + part_two, [float(row["cover"]) for row in rows], atol=1e-5) and (part_one + part_two >= onto - 1e-6).all()
    assert all(row["sign"] == "1" for row in rows) and int(onto.sum()) == int(certificate["dominated"]["excitatory_sensory_synapses"])
    c_left = 6.02  # the gutter to (b) widened, the key of (c) still inside the figure
    cx = axes(c_left, 0.40, width - c_left - 0.10, base + tall - 0.40)
    places = np.arange(len(rows))
    cx.barh(places, part_two, height=0.80, color=style.GREY_MID, linewidth=0, zorder=2)
    cx.barh(places, part_one, left=part_two, height=0.80, color=style.GREY_LIGHT, linewidth=0, zorder=2)
    cx.barh(places, onto, height=0.36, color=style.INK, linewidth=0, zorder=3)
    cx.set_ylim(len(rows) - 0.4, -0.6)
    cx.set_xlim(0, 86)
    cx.set_xticks([0, 40, 80])
    cx.set_yticks([])
    cx.set_xlabel("Synapses")
    cx.set_ylabel(f"{len(rows)} presynaptic sensory neurons", labelpad=4)
    key = (
        (style.INK, f"{certificate['dominated']['cell_type']}", 0.36),
        (style.GREY_MID, f"{second['weight']:.4f} × {second['cell_type']}", 0.80),
        (style.GREY_LIGHT, f"{first['weight']:.4f} × {first['cell_type']}", 0.80),
    )
    y = 24.7
    for colour, text, thick in key:
        lines = text.count("\n") + 1
        if colour is not None:
            cx.add_patch(plt.Rectangle((11.4, y - thick / 2), 3.4, thick, facecolor=colour, edgecolor="none", zorder=4))
        cx.text(17.4, y + (lines - 1) * 0.62, text, ha="left", va="center", fontsize=SIZE, color=style.INK, linespacing=1.1)
        y += 1.40 + (lines - 1) * 1.25
    diagram.corner_label(fig, "c", c_left - 0.30, top=0.142)
    longest = float((part_one + part_two)[24:].max())
    assert longest < 10.0, longest  # the key sits right of the bars of its rows
    print(f"(c) longest bar beside the key {longest:.1f}")
    print(f"(c) {certificate['dominated']['cell_type']}: {len(rows)} sensory neurons, {int(onto.sum())} synapses; weights {first['weight']:.4f} ({first['cell_type']}) and {second['weight']:.4f} ({second['cell_type']}), "
          f"total {certificate['total_weight']:.4f}; least room {float((part_one + part_two - onto).min()):.6f}")

    style.save(fig, "fig2_limits")


if __name__ == "__main__":
    main()
