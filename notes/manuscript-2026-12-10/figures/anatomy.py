"""Drawing of neurons and of the outline of the brain from source-data/anatomy.npz.

The file holds, in micrometres and seen from the front, line segments of the neurons that the figures
name and counts of skeleton nodes of whole groups in bins of one micrometre (extract_anatomy.py).
Skeletons: Schlegel et al., Nature 2024, FlyWire release 783 (CC BY 4.0).
"""

from __future__ import annotations

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from scipy.ndimage import gaussian_filter

import style


def load() -> dict[str, np.ndarray]:
    with np.load(style.SOURCE / "anatomy.npz") as stored:
        return {name: stored[name] for name in stored.files}


def _grid(data: dict[str, np.ndarray], image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    (x0, x1), (y0, y1) = data["x_range_um"], data["y_range_um"]
    rows, columns = image.shape
    return x0 + (np.arange(columns) + 0.5) * (x1 - x0) / columns, y0 + (np.arange(rows) + 0.5) * (y1 - y0) / rows


def _brain(data: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """All skeleton nodes seen from the front, smoothed over 3.5 micrometres, and the level of the outline;
    stray islands outside the brain (single axons that leave it) are dropped."""
    from scipy.ndimage import label

    image = gaussian_filter(data["all_front"], 3.5)
    level = float(np.percentile(image[image > 0], 35))
    parts, count = label(image > level)
    if count > 1:
        sizes = np.bincount(parts.ravel())
        sizes[0] = 0
        image = np.where((parts == 0) | (parts == int(np.argmax(sizes))), image, 0.0)
    return image, level


def outline(ax: Axes, data: dict[str, np.ndarray], fill: str = "#f3f3f3", edge: str = style.GREY_MID, width: float = 0.5) -> None:
    """The brain as the region that the skeletons of all neurons cover."""
    image, level = _brain(data)
    x, y = _grid(data, image)
    ax.contourf(x, y, image, levels=[level, float(image.max())], colors=[fill], zorder=0)
    ax.contour(x, y, image, levels=[level], colors=[edge], linewidths=width, zorder=1)


def density(ax: Axes, data: dict[str, np.ndarray], name: str, colour: str, strongest: float = 0.9, smooth: float = 1.0, top: float = 99.5, power: float = 0.6, zorder: float = 2) -> None:
    """A group of neurons as the density of its skeleton nodes: one colour, opacity by density."""
    image = gaussian_filter(data[name], smooth)
    scale = float(np.percentile(image[image > 0], top))
    rgba = np.zeros(image.shape + (4,))
    rgba[..., :3] = mcolors.to_rgb(colour)
    rgba[..., 3] = strongest * np.clip(image / scale, 0, 1) ** power
    whole, level = _brain(data)
    rgba[..., 3] *= np.clip((whole - 0.6 * level) / (0.8 * level), 0, 1)  # nothing outside the outline
    (x0, x1), (y0, y1) = data["x_range_um"], data["y_range_um"]
    ax.imshow(rgba, extent=(x0, x1, y1, y0), interpolation="bilinear", zorder=zorder, rasterized=True)


def neurons(ax: Axes, data: dict[str, np.ndarray], name: str, colour: str, width: float, alpha: float = 1.0, zorder: float = 3, only: list[int] | None = None) -> None:
    """Skeletons of the named group as thin lines, seen from the front."""
    segments = data[name]
    if only is not None:
        segments = segments[np.isin(data[name + "_owner"], only)]
    lines = LineCollection(segments[:, [0, 1, 3, 4]].reshape(-1, 2, 2), colors=colour, linewidths=width, alpha=alpha, zorder=zorder, capstyle="round", rasterized=True)
    ax.add_collection(lines)


def frame(ax: Axes, x: tuple[float, float], y: tuple[float, float]) -> None:
    """A view without axes: x and y in micrometres, dorsal up."""
    ax.set_xlim(*x)
    ax.set_ylim(y[1], y[0])
    ax.set_aspect("equal")
    ax.axis("off")


def scale_bar(ax: Axes, x: float, y: float, length: float, label: str, size: float = 6.5) -> None:
    ax.plot([x, x + length], [y, y], color=style.INK, lw=1.0, solid_capstyle="butt", zorder=6)
    ax.annotate(label, (x + length / 2, y), xytext=(0, 3.0), textcoords="offset points", ha="center", va="bottom", fontsize=size, color=style.INK, zorder=6)


def leader(ax: Axes, text: str, at: tuple[float, float], to: tuple[float, float], ha: str, size: float = 6.5, va: str = "center",
           start: tuple[float, float] = (0.5, 0.5)) -> None:
    """A label with a thin line to what it names; the line has a white casing so that it stays visible on dark neurons."""
    import matplotlib.patheffects as effects

    note = ax.annotate(text, xy=to, xytext=at, ha=ha, va=va, fontsize=size, color=style.INK, linespacing=1.12, zorder=8,
                       arrowprops=dict(arrowstyle="-", lw=0.5, color=style.INK, shrinkA=2.0, shrinkB=0.0, relpos=start))
    note.arrow_patch.set_path_effects([effects.Stroke(linewidth=1.5, foreground="white"), effects.Normal()])
    ax.plot([to[0]], [to[1]], marker="o", ms=1.6, mfc=style.INK, mec="white", mew=0.4, zorder=9)


def region(ax: Axes, data: dict[str, np.ndarray], name: str, colour: str, fraction: float = 0.18, smooth: float = 2.5, width: float = 0.45, zorder: float = 2.5) -> None:
    """The territory of a group of neurons: the edge of the area where its smoothed node density exceeds
    `fraction` of its 99.5th percentile, drawn as a thin line."""
    image = gaussian_filter(data[name], smooth)
    level = fraction * float(np.percentile(image[image > 0], 99.5))
    x, y = _grid(data, image)
    ax.contour(x, y, image, levels=[level], colors=[colour], linewidths=width, zorder=zorder)


def territory(ax: Axes, data: dict[str, np.ndarray], name: str, fill: str, edge: str, fraction: float = 0.18, smooth: float = 2.5,
              width: float = 0.4, zorder: float = 2.0, edge_zorder: float | None = None) -> None:
    """The territory of a group of neurons as a flat tint with a thin edge: the area where its smoothed node density
    exceeds `fraction` of its 99.5th percentile, inside the brain outline."""
    image = gaussian_filter(data[name], smooth)
    level = fraction * float(np.percentile(image[image > 0], 99.5))
    whole, brain = _brain(data)
    image = np.where(whole > brain, image, 0.0)
    from scipy.ndimage import label as parts_of
    parts, count = parts_of(image > level)
    if count > 1:  # drop islands smaller than a twentieth of the largest part: they are specks, not territory
        sizes = np.bincount(parts.ravel())
        sizes[0] = 0
        keep = sizes >= 0.05 * sizes.max()
        image = np.where(keep[parts], image, 0.0)
    x, y = _grid(data, image)
    ax.contourf(x, y, image, levels=[level, float(image.max()) + 1.0], colors=[fill], zorder=zorder)
    ax.contour(x, y, image, levels=[level], colors=[edge], linewidths=width, zorder=zorder + 0.1 if edge_zorder is None else edge_zorder)
