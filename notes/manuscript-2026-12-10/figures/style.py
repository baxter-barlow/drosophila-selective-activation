"""One style for every figure of the paper.

Sizes follow the two-column layout of Physical Review: a figure is one column
(3.375 in) or the full text width (7.0 in) wide, lettering is 7 to 8 pt at that size,
lines are thin, and nothing is drawn that the data do not need.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source-data"

ONE_COLUMN = 3.375
TWO_COLUMNS = 7.0

# Two hues carry identity throughout: which neurons are driven.
# Checked for colour-vision deficiency and contrast (see README.md beside this file).
SENSES = "#1b64be"
INPUTS = "#e76624"

# Lighter steps of the same two hues, for "allowed by the bound, not yet built".
SENSES_MID = "#6aabf1"
SENSES_PALE = "#b6d5f8"
INPUTS_MID = "#f4a37b"
INPUTS_PALE = "#fad9c8"

# A third hue, used only where inhibitory neurons are drawn (Fig. 3 of the main text).
INHIBITION = "#c2255c"
INHIBITION_PALE = "#eab3c8"

INK = "#191919"
SECONDARY = "#5c5c5c"
GREY_DARK = "#7d7d7d"
GREY_MID = "#b3b3b3"
GREY_LIGHT = "#d9d9d9"
GREY_PALE = "#ececec"
RULE = "#9a9a9a"


def use() -> None:
    """Sets the defaults. Call once, before any figure is made."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
            "font.size": 7.5,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "mathtext.cal": "Liberation Sans:italic",
            "mathtext.sf": "Liberation Sans",
            "mathtext.tt": "Liberation Sans",
            "mathtext.fallback": "stixsans",
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "axes.linewidth": 0.6,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelpad": 3.0,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.7,
            "ytick.minor.size": 1.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "lines.linewidth": 1.2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "patch.linewidth": 0.0,
            "legend.frameon": False,
            "legend.fontsize": 7,
            "legend.handlelength": 1.2,
            "legend.handletextpad": 0.5,
            "legend.borderaxespad": 0.0,
            "text.color": INK,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "hatch.linewidth": 0.5,
        }
    )


def panel_label(ax: Axes, letter: str, dx: float = -0.02, dy: float = 1.04) -> None:
    """Puts "(a)" above the top left corner of a panel, as Physical Review sets it."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK)


def thousands(value: float, _position: int | None = None) -> str:
    """Tick label with a comma for thousands."""
    return f"{value:,.0f}"


def save(fig: Figure, name: str) -> None:
    """Writes the figure as a vector PDF for the paper and a PNG for looking at."""
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"{name}.pdf and {name}.png written")
