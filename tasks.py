"""Complete the four original visualization tasks. Keep plotting separate from fitting.

Every function below only *draws*: models are fitted in main.py (or
extension.py) and passed in. Colours, fonts and labels come from viz_style.py
so all figures share one visual language.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

from viz_style import (INK, LABELS, MUTED, PLANE, PROB_CMAPS, PROB_LEVELS, Q_CMAP,
                       REGION_CMAP, REGION_COLORS, REGION_NORM, SPECIES, SPECIES_COLORS,
                       padded_range, region_handles, ring_handle, species_handles, style_3d,
                       title_3d)


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------
def _grid_lookup(xx, yy, region, points):
    """Class of the grid cell nearest to each (x, y) point.

    The probe grid is regular, so the nearest probe is found independently
    along each axis. This reads the prediction *shown in the background*
    under every flower, without refitting or re-predicting anything.
    """
    ix = np.abs(xx[0][None, :] - points[:, [0]]).argmin(axis=1)
    iy = np.abs(yy[:, 0][None, :] - points[:, [1]]).argmin(axis=1)
    return region[iy, ix]


def _smooth(a, width=3, passes=2):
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


def _class_boundaries(ax, xx, yy, region, **line_style):
    """Draw a line wherever the predicted class changes.

    For every class k the (smoothed) indicator region == k is contoured at
    0.5, i.e. halfway between neighbouring probes of different classes.
    """
    for k in np.unique(region):
        ax.contour(xx, yy, _smooth(region == k), levels=[0.5], **line_style)


def _positive_column(model, positive=2):
    """Index of the probability column that belongs to class `positive`.

    The binary model has classes_ == [1, 2], so virginica is column 1 here
    (and column 2 in the three-class models). Never hard-code it.
    """
    return int(np.flatnonzero(model.classes_ == positive)[0])


def plane_mesh(model, X, n=40):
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


def probe_grid_3d(X, shape=(11, 15, 11)):
    """Synthetic probes filling the data box: shape[i] values per feature."""
    axes = [np.linspace(*padded_range(X[:, i], 0.02), n) for i, n in enumerate(shape)]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh])  # (11*15*11, 3) = (1815, 3)


def draw_plane(ax, model, X):
    """Translucent q = 0.5 plane with a light wireframe that shows its tilt."""
    x2g, x3g, x4g = plane_mesh(model, X)
    ax.plot_surface(x2g, x3g, x4g, color=PLANE, alpha=0.30, edgecolor="none", shade=False)
    ax.plot_wireframe(x2g, x3g, x4g, rcount=7, ccount=7, color=PLANE, linewidth=0.5, alpha=0.55)


def plane_equation(model):
    """Human-readable plane equation with the fitted (raw-centimetre) weights."""
    (w2, w3, w4), b = model.coef_[0], model.intercept_[0]
    return f"s = {w2:+.2f}·x₂ {w3:+.2f}·x₃ {w4:+.2f}·x₄ {b:+.2f} = 0"


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y,
                 title="Predicted regions and observed species", legend=True,
                 highlight=None, highlight_label="flower ≠ region"):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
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
def plot_probabilities(axes, xx, yy, probabilities, class_names, X=None, y=None):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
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
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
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
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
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
def draw_frame(ax, state, grid, shape, X, y, legend=True):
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
