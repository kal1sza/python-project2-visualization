"""Complete the four original visualization tasks. Keep plotting separate from fitting.

Every function below only *draws*: models are fitted in main.py (or
extension.py) and passed in. Colours, fonts and labels come from viz_style.py
so all figures share one visual language.

Shapes used throughout (from main.py):
  xx, yy        (120, 160) probe grid, petal length / width in cm
  region        (120, 160) predicted class id 0/1/2 at each probe
  probabilities (120, 160, 3) predict_proba reshaped onto the grid
  X, y          2D task: (150, 2) [petal length, petal width] in cm, true ids 0/1/2
                3D task: (100, 3) [sepal width, petal length, petal width] in cm, ids 1/2
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

from viz_style import (INK, LABELS, MUTED, PLANE, PROB_CMAPS, PROB_LEVELS, Q_CMAP,
                       REGION_CMAP, REGION_COLORS, REGION_NORM, SPECIES, SPECIES_COLORS,
                       padded_range, region_handles, ring_handle, species_handles, style_3d,
                       title_3d)

if TYPE_CHECKING:                      # imported only for the type annotations
    from mpl_toolkits.mplot3d.axes3d import Axes3D
    from sklearn.linear_model import LogisticRegression


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------
def _grid_lookup(xx: np.ndarray, yy: np.ndarray, region: np.ndarray,
                 points: np.ndarray) -> np.ndarray:
    """Class of the grid cell nearest to each (x, y) point.

    The probe grid is regular, so the nearest probe is found independently
    along each axis. This reads the prediction *shown in the background*
    under every flower, without refitting or re-predicting anything.
    """
    ix = np.abs(xx[0][None, :] - points[:, [0]]).argmin(axis=1)
    iy = np.abs(yy[:, 0][None, :] - points[:, [1]]).argmin(axis=1)
    return region[iy, ix]


def _smooth(a: np.ndarray, width: int = 3, passes: int = 2) -> np.ndarray:
    """Separable box blur (numpy only). Two passes approximate a Gaussian.

    Contouring a 0/1 class indicator gives a 45-degree staircase one probe
    wide; blurring first and contouring at 0.5 keeps straight boundaries in
    place but removes the staircase.
    """
    a = a.astype(float)
    kernel = np.ones(width) / width
    half = width // 2
    for _ in range(passes):
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (half, half)
            a = np.apply_along_axis(np.convolve, axis, np.pad(a, pad, mode="edge"),
                                    kernel, mode="valid")
    return a


def _class_boundaries(ax: Axes, xx: np.ndarray, yy: np.ndarray, region: np.ndarray,
                      **line_style) -> None:
    """Draw a line wherever the predicted class changes.

    For every class k the (smoothed) indicator region == k is contoured at
    0.5, i.e. halfway between neighbouring probes of different classes.
    """
    for k in np.unique(region):
        ax.contour(xx, yy, _smooth(region == k), levels=[0.5], **line_style)


def _positive_column(model: LogisticRegression, positive: int = 2) -> int:
    """Index of the probability column that belongs to class `positive`.

    The binary model has classes_ == [1, 2], so virginica is column 1 here
    (and column 2 in the three-class models). Never hard-code it.
    """
    return int(np.flatnonzero(model.classes_ == positive)[0])


def plane_mesh(model: LogisticRegression, X: np.ndarray,
               n: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points (x2, x3, x4) on the plane  w2*x2 + w3*x3 + w4*x4 + b = 0.

    For a binary logistic model q = sigmoid(s), so q = 0.5 exactly where the
    linear score s is zero. We choose a grid over two features and solve the
    equation for the third. Solving for the feature with the largest |w|
    keeps the plane inside the data box (no clipped, ragged edges); for the
    supplied model that is x3, petal length.
    """
    w, b = model.coef_[0], model.intercept_[0]
    j = int(np.argmax(np.abs(w)))                 # feature to solve for
    i1, i2 = [i for i in range(3) if i != j]      # the two grid features
    g1, g2 = np.meshgrid(np.linspace(*padded_range(X[:, i1], 0.03), n),
                         np.linspace(*padded_range(X[:, i2], 0.03), n))
    solved = -(w[i1] * g1 + w[i2] * g2 + b) / w[j]
    lo, hi = padded_range(X[:, j], 0.03)
    solved = np.where((solved >= lo) & (solved <= hi), solved, np.nan)
    coords = [None] * 3
    coords[i1], coords[i2], coords[j] = g1, g2, solved
    return tuple(coords)                          # (x2_grid, x3_grid, x4_grid)


def probe_grid_3d(X: np.ndarray, shape: tuple[int, int, int] = (11, 15, 11)) -> np.ndarray:
    """Synthetic probes filling the data box: shape[i] values per feature."""
    axes = [np.linspace(*padded_range(X[:, i], 0.02), n) for i, n in enumerate(shape)]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh])  # (11*15*11, 3) = (1815, 3)


def draw_plane(ax: Axes3D, model: LogisticRegression, X: np.ndarray) -> None:
    """Translucent q = 0.5 plane with a light wireframe that shows its tilt."""
    x2g, x3g, x4g = plane_mesh(model, X)
    ax.plot_surface(x2g, x3g, x4g, color=PLANE, alpha=0.30, edgecolor="none", shade=False)
    ax.plot_wireframe(x2g, x3g, x4g, rcount=7, ccount=7, color=PLANE, linewidth=0.5, alpha=0.55)


def plane_equation(model: LogisticRegression) -> str:
    """Human-readable plane equation with the fitted (raw-centimetre) weights."""
    (w2, w3, w4), b = model.coef_[0], model.intercept_[0]
    return f"s = {w2:+.2f}·x₂ {w3:+.2f}·x₃ {w4:+.2f}·x₄ {b:+.2f} = 0"


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax: Axes, xx: np.ndarray, yy: np.ndarray, region: np.ndarray,
                 X: np.ndarray, y: np.ndarray,
                 title: str | None = "Predicted regions and observed species",
                 legend: bool = True, highlight: np.ndarray | None = None,
                 highlight_label: str = "flower ≠ region") -> np.ndarray:
    """Task #1: predicted class regions with the measured flowers on top.

    ax         2D axes to draw on
    xx, yy     probe grid (cm); region: predicted class id at every probe
    X, y       measured flowers (cm) and their true class ids
    title, legend   switched off when the panel is reused (extension E1, E3)
    highlight  optional boolean mask of flowers to ring; by default a flower is
               ringed when its colour differs from the region under it
    Returns the boolean mask of ringed flowers.
    """
    # Starter brief A: contourf for predicted labels, scatter for measured labels, axis units.
    # 1) Exact background: one tile per probe, coloured by the predicted class.
    ax.pcolormesh(xx, yy, region, cmap=REGION_CMAP, norm=REGION_NORM,
                  shading="nearest", rasterized=True)
    # 2) contourf of each class indicator smooths the 0.04 cm staircase of the
    #    tiles, so straight (logistic) boundaries look straight.
    for k in np.unique(region):
        ax.contourf(xx, yy, _smooth(region == k), levels=[0.5, 1.5],
                    colors=[REGION_COLORS[k]], antialiased=True)
    # 3) Thin dark lines where the winning species changes.
    _class_boundaries(ax, xx, yy, region, colors=INK, linewidths=1.0, alpha=0.75)

    # 4) Measured flowers in the saturated species colour. Flowers whose colour
    #    disagrees with the background under them are drawn last (Iris has
    #    repeated measurements, so a correct flower could otherwise hide them)
    #    and get a dark ring.
    wrong = _grid_lookup(xx, yy, region, X) != y
    if highlight is not None:          # caller-supplied mask, e.g. validation errors
        wrong = np.asarray(highlight, bool)
    for subset, z in ((~wrong, 3), (wrong, 4)):
        ax.scatter(X[subset, 0], X[subset, 1], c=[SPECIES_COLORS[k] for k in y[subset]],
                   s=30, edgecolors="white", linewidths=0.7, zorder=z)
    ax.scatter(X[wrong, 0], X[wrong, 1], s=120, facecolors="none",
               edgecolors=INK, linewidths=1.2, zorder=5)

    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(LABELS["x3"])
    ax.set_ylabel(LABELS["x4"])
    if title:
        ax.set_title(title)
    if legend:
        handles = region_handles() + [ring_handle("")]
        labels = list(SPECIES) + [f"{highlight_label} ({wrong.sum()})"]
        ax.legend(handles, labels, loc="upper left", title="region  ·  flower",
                  handler_map={tuple: HandlerTuple(ndivide=1)})
    return wrong


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes: np.ndarray, xx: np.ndarray, yy: np.ndarray,
                       probabilities: np.ndarray, class_names: list[str],
                       X: np.ndarray | None = None, y: np.ndarray | None = None) -> None:
    """Task #1: one probability map per species on a common 0-1 scale.

    axes           three 2D axes (one per class, in model.classes_ order)
    probabilities  (rows, cols, 3) predict_proba on the probe grid
    class_names    species names used in the panel titles
    X, y           optional: overlay the measured flowers
    """
    # Starter brief B: one panel per class, same 0..1 levels and meaningful colorbars.
    axes = np.ravel(axes)
    fig = axes[0].figure
    for k, (ax, name) in enumerate(zip(axes, class_names)):
        # Column k of predict_proba belongs to model.classes_[k] == k here.
        cs = ax.contourf(xx, yy, probabilities[..., k], levels=PROB_LEVELS,
                         cmap=PROB_CMAPS[k], vmin=0, vmax=1)
        # Decision boundaries (where class k stops being the most probable):
        # margin = P_k - max_j!=k P_j changes sign there. The probabilities are
        # smooth, so these lines are exact. They link the maps to the region figure.
        others = np.delete(probabilities, k, axis=-1).max(axis=-1)
        ax.contour(xx, yy, probabilities[..., k] - others, levels=[0], colors=INK,
                   linewidths=0.9, linestyles=[(0, (4, 2))], alpha=0.7)
        if X is not None and y is not None:   # optional overlay of the flowers
            own = y == k
            ax.scatter(X[~own, 0], X[~own, 1], s=8, c=MUTED, alpha=0.55, linewidths=0)
            ax.scatter(X[own, 0], X[own, 1], s=18, c="white", edgecolors=INK, linewidths=0.6)
        cbar = fig.colorbar(cs, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1], fraction=0.05, pad=0.03)
        cbar.set_label("predicted probability", color=MUTED, fontsize=8.5)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(size=0, labelsize=8)
        ax.set_title(f"P({name} | x₃, x₄)", color=SPECIES_COLORS[k])
        ax.set_xlabel(LABELS["x3"])
        ax.set_ylabel(LABELS["x4"] if k == 0 else "")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
    fig.suptitle("Class probabilities on the petal plane  ·  common 0–1 scale; "
                 "dashed lines = decision boundaries", x=0.01, ha="left",
                 fontsize=10.5, fontweight="normal", color=MUTED)


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax: Axes3D, model: LogisticRegression, X: np.ndarray,
                     y: np.ndarray) -> None:
    """Task #2: the plane where P(virginica) = 0.5, with the 100 measured flowers.

    model  binary LogisticRegression, classes_ == [1, 2], fitted in raw cm
    X, y   (100, 3) [sepal width, petal length, petal width] and ids 1/2
    """
    # Starter brief C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    style_3d(ax)
    neg, pos = model.classes_           # [1, 2] -> versicolor, virginica
    draw_plane(ax, model, X)

    for k in (neg, pos):                # measured flowers, one colour per species
        m = y == k
        ax.scatter(*X[m].T, s=26, c=SPECIES_COLORS[k], edgecolors="white",
                   linewidths=0.5, depthshade=False, alpha=1)
    # Fitted on all 100 flowers, so these are training errors (wrong side of the plane).
    wrong = model.predict(X) != y
    ax.scatter(*X[wrong].T, s=95, facecolors="none", edgecolors=INK,
               linewidths=1.1, depthshade=False)

    title_3d(ax, f"Decision plane where P({SPECIES[pos]}) = 0.5",
             plane_equation(model) + "   (inputs in cm)")
    handles = species_handles((neg, pos), " (measured)") + [
        Patch(fc=PLANE, alpha=0.45, label="plane  q = 0.5  (s = 0)"),
        ring_handle(f"wrong side of plane ({wrong.sum()})")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.90))


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax: Axes3D, model: LogisticRegression, X: np.ndarray,
                        y: np.ndarray) -> None:
    """Task #3: q = P(virginica) at 1815 synthetic probes, fixed 0-1 colour scale.

    Same arguments as plot_boundary_3d. Probes are chosen model inputs filling
    the data box, not measured flowers.
    """
    # Starter brief D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    style_3d(ax)
    probes = probe_grid_3d(X)                               # (1815, 3) synthetic inputs
    q = model.predict_proba(probes)[:, _positive_column(model, 2)]  # P(virginica)

    ax.scatter(*probes.T, c=q, cmap=Q_CMAP, vmin=0, vmax=1, s=6, marker="s",
               alpha=0.5, linewidths=0, depthshade=False)
    for k in model.classes_:            # measured flowers, outlined so they stand out
        m = y == k
        ax.scatter(*X[m].T, s=34, c=SPECIES_COLORS[k], edgecolors=INK,
                   linewidths=0.7, depthshade=False)

    # Colorbar from an opaque mappable so the scale is not faded by the probe alpha.
    fig = ax.figure
    cbar = fig.colorbar(ScalarMappable(Normalize(0, 1), Q_CMAP), ax=ax,
                        shrink=0.55, pad=0.04, aspect=24, ticks=[0, 0.25, 0.5, 0.75, 1])
    cbar.ax.set_yticklabels(["0   versicolor", "0.25", "0.5   tie", "0.75", "1   virginica"])
    cbar.set_label("q = P(virginica | x₂, x₃, x₄) at each probe", color=MUTED, fontsize=8.5)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(size=0, labelsize=8)

    title_3d(ax, "P(virginica) throughout the feature space",
             f"{len(probes)} synthetic probes (11 × 15 × 11 grid) coloured on a fixed 0–1 scale")
    handles = species_handles(model.classes_, " (measured)") + [
        plt.Line2D([], [], ls="", marker="s", ms=5, mfc="#D9DDE2", mec="none",
                   label="synthetic probe")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.90))


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax: Axes, state: dict, grid: np.ndarray, shape: tuple[int, int],
               X: np.ndarray, y: np.ndarray, legend: bool = True) -> np.ndarray:
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    """Draw the decision regions of one saved softmax-regression state.

    state : dict with W (2, 3), b (3,), the training-split scaler statistics
            `mean`, `scale` (2,), and optionally `epoch`.
    grid  : raw probe coordinates in cm, shape (n, 2) = [petal length, petal width]
    shape : 2D shape of the probe grid, e.g. xx.shape
    """
    z = (grid - state["mean"]) / state["scale"]      # same standardisation as training
    classes = (z @ state["W"] + state["b"]).argmax(axis=1)
    region = classes.reshape(shape)
    xx, yy = grid[:, 0].reshape(shape), grid[:, 1].reshape(shape)
    title = f"Epoch {state['epoch']}" if "epoch" in state else None
    return plot_regions(ax, xx, yy, region, X, y, title=title, legend=legend)
