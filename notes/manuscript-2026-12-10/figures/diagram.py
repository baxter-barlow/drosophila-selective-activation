"""Arrows, bars and labels of the wiring diagrams, placed in inches so that every head has one size.

Matplotlib's own arrow heads grow with the width of the line and join it with rounded corners. Here
the shaft is a line with a square end and the head a separate triangle of fixed size.
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

import style

POINT = 1.0 / 72.0  # inches


def inches(ax: Axes, point: tuple[float, float]) -> np.ndarray:
    """A point given in the data units of an axes, in inches from the lower left corner of the figure."""
    return ax.figure.dpi_scale_trans.inverted().transform(ax.transData.transform(point))


def edge(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float = 0.8,
    colour: str = style.INK,
    ending: str = "arrow",
    gap: tuple[float, float] = (0.0, 0.0),
    label: str | None = None,
    at: float = 0.5,
    side: float = 1.0,
    away: float = 5.0,
    size: float = 6.5,
    zorder: float = 2.0,
    bar_direction: tuple[float, float] | None = None,
) -> None:
    """A connection from start to end (data units of ax; set the limits of ax first).

    ending: "arrow" (excitation), "bar" (inhibition) or "none". gap: points left free at the two ends.
    bar_direction: for "bar", the direction of the bar in the figure (default: across the shaft).
    label: text set beside the shaft, `away` points to its left (side = 1) or right (side = -1), at the
    fraction `at` of the way.
    """
    fig = ax.figure
    a, b = inches(ax, start), inches(ax, end)
    along = (b - a) / np.hypot(*(b - a))
    across = np.array([-along[1], along[0]])
    a, b = a + along * gap[0] * POINT, b - along * gap[1] * POINT
    head, half = 4.4 * POINT, 1.8 * POINT
    stop = b - along * head * 0.9 if ending == "arrow" else b
    fig.add_artist(Line2D([a[0], stop[0]], [a[1], stop[1]], transform=fig.dpi_scale_trans, color=colour, lw=width, solid_capstyle="butt", zorder=zorder))
    if ending == "arrow":
        base = b - along * head
        fig.add_artist(Polygon([b, base + across * half, base - across * half], closed=True, transform=fig.dpi_scale_trans, facecolor=colour, edgecolor="none", zorder=zorder))
    elif ending == "bar":
        reach = 2.7 * POINT
        if bar_direction is not None:
            across = np.array(bar_direction, dtype=float) / np.hypot(*bar_direction)
        fig.add_artist(Line2D([b[0] - across[0] * reach, b[0] + across[0] * reach], [b[1] - across[1] * reach, b[1] + across[1] * reach],
                              transform=fig.dpi_scale_trans, color=colour, lw=1.1, solid_capstyle="butt", zorder=zorder))
    if label is not None:
        where = a + (b - a) * at + across * side * away * POINT
        fig.text(where[0], where[1], label, transform=fig.dpi_scale_trans, ha="center", va="center", fontsize=size, color=style.INK, zorder=zorder + 1)


def corner_label(fig, letter: str, left: float, top: float = 0.115) -> None:
    """A panel label "(a)" with its left edge `left` inches from the left of the figure and its middle
    `top` inches below the top, the same in every figure."""
    width, height = fig.get_size_inches()
    fig.text(left / width, 1.0 - top / height, f"({letter})", ha="left", va="center", fontsize=9, color=style.INK)
