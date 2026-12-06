"""Shared visual language for every figure in Project 2.

One palette, one typography and one set of helpers are used by tasks.py and
extension.py, so that a species always has the same colour and every axis is
labelled the same way across all figures.

Importing this module applies the Matplotlib rcParams once (before main.py
creates any figure, because main.py imports tasks.py first).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import matplotlib as mpl
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------------
SPECIES = ("setosa", "versicolor", "virginica")
# One saturated colour per species (class id 0, 1, 2). Blue / orange / teal is
# distinguishable for the common forms of colour blindness.
SPECIES_COLORS = {0: "#3A6EA5", 1: "#E07A2F", 2: "#17917F"}

INK = "#22303C"      # text, boundary lines, outlines
MUTED = "#6B7785"    # tick labels, secondary text
FAINT = "#C9D0D7"    # spines
GRID = "#E6EAEE"     # grid lines and 3D pane edges
PANE = "#F7F8FA"     # 3D pane background
PLANE = "#7D8A97"    # the q = 0.5 decision plane


def mix(color: str, other: str = "#FFFFFF", amount: float = 0.5) -> tuple[float, float, float]:
    """Linear blend of two colours: amount=0 -> color, amount=1 -> other."""
    c, o = np.array(to_rgb(color)), np.array(to_rgb(other))
    return tuple((1 - amount) * c + amount * o)


# Light tints for predicted regions (the flowers keep the saturated colour).
REGION_COLORS = [mix(SPECIES_COLORS[k], amount=0.78) for k in range(3)]
REGION_CMAP = ListedColormap(REGION_COLORS, name="species_regions")
REGION_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], REGION_CMAP.N)

# Sequential map per species for P(class): near-white -> species colour -> dark.
PROB_CMAPS = [
    LinearSegmentedColormap.from_list(
        f"p_{SPECIES[k]}",
        ["#FAFBFC", mix(SPECIES_COLORS[k], amount=0.55), SPECIES_COLORS[k],
         mix(SPECIES_COLORS[k], INK, 0.55)])
    for k in range(3)
]

# Diverging map for the binary model q = P(virginica):
# versicolor orange (q=0) -> neutral grey (q=0.5, a tie) -> virginica teal (q=1).
Q_CMAP = LinearSegmentedColormap.from_list(
    "q_virginica",
    [mix(SPECIES_COLORS[1], INK, 0.25), SPECIES_COLORS[1], "#D9DDE2",
     SPECIES_COLORS[2], mix(SPECIES_COLORS[2], INK, 0.25)])

PROB_LEVELS = np.linspace(0.0, 1.0, 11)  # common 0-1 scale, steps of 0.1

# ----------------------------------------------------------------------------
# Axis labels (feature xk follows the lecture notation, all in centimetres)
# ----------------------------------------------------------------------------
LABELS = {
    "x2": "x₂ · sepal width (cm)",
    "x3": "x₃ · petal length (cm)",
    "x4": "x₄ · petal width (cm)",
}

# ----------------------------------------------------------------------------
# Global Matplotlib style
# ----------------------------------------------------------------------------
STYLE = {
    "font.family": "sans-serif",
    # Segoe UI on Windows; the rest are fallbacks (also for the ₂₃₄ subscripts).
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.edgecolor": FAINT,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "white",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.fontsize": 8.5,
    "legend.title_fontsize": 8.5,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "none",
    "legend.fancybox": True,
    "legend.borderpad": 0.6,
    "figure.facecolor": "white",
    "figure.titlesize": 13,
    "figure.titleweight": "semibold",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",      # main.py calls savefig without bbox_inches
    "savefig.pad_inches": 0.12,
    "axes3d.xaxis.panecolor": PANE,
    "axes3d.yaxis.panecolor": PANE,
    "axes3d.zaxis.panecolor": PANE,
}
mpl.rcParams.update(STYLE)


# ----------------------------------------------------------------------------
# Small helpers shared by the plotting functions
# ----------------------------------------------------------------------------
def species_handles(classes: Sequence[int] = (0, 1, 2), label_suffix: str = "") -> list[Line2D]:
    """Legend handles: one saturated dot per species."""
    return [Line2D([], [], ls="", marker="o", ms=6.5, mfc=SPECIES_COLORS[k], mec="white",
                   mew=0.8, label=SPECIES[k] + label_suffix) for k in classes]


def region_handles(classes: Sequence[int] = (0, 1, 2)) -> list[tuple[Patch, Line2D]]:
    """Legend handles combining a region tint and a dot of the same species."""
    return [(Patch(fc=REGION_COLORS[k], ec=FAINT, lw=0.5),
             Line2D([], [], ls="", marker="o", ms=5.5, mfc=SPECIES_COLORS[k], mec="white", mew=0.8))
            for k in classes]


def ring_handle(label: str) -> Line2D:
    """Legend handle for the dark ring that marks a disagreement / error."""
    return Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec=INK, mew=1.2, label=label)


def style_3d(ax, elev: float = 18, azim: float = -58) -> None:
    """Consistent 3D look: light panes, thin grid, padded labels, fixed view."""
    ax.view_init(elev=elev, azim=azim)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_edgecolor(GRID)
        axis.label.set_color(INK)
    ax.tick_params(axis="both", which="major", labelsize=8, pad=1, colors=MUTED)
    ax.set_xlabel(LABELS["x2"], labelpad=7)
    ax.set_ylabel(LABELS["x3"], labelpad=7)
    ax.set_zlabel(LABELS["x4"], labelpad=5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.set_box_aspect(None, zoom=0.9)


def title_3d(ax, title: str, subtitle: str | None = None) -> None:
    """Left-aligned title (and muted subtitle) matching the 2D figures."""
    ax.text2D(0.0, 1.0, title, transform=ax.transAxes, ha="left", va="top",
              fontsize=mpl.rcParams["axes.titlesize"], fontweight="semibold", color=INK)
    if subtitle:
        ax.text2D(0.0, 0.955, subtitle, transform=ax.transAxes, ha="left", va="top",
                  fontsize=9, color=MUTED)


def padded_range(values: np.ndarray, pad: float = 0.08) -> tuple[float, float]:
    """(min, max) of the data widened by a fraction of its span."""
    lo, hi = float(np.min(values)), float(np.max(values))
    span = hi - lo
    return lo - pad * span, hi + pad * span
