"""Task #4 — extensions (student contribution).

Run after main.py:   python extension.py            (all figures + GIF)
                     python extension.py --no-gif   (skip the slow animation)

Outputs (in outputs/):
  E1  classifier_comparison.png   logistic vs. forest on the same axes, the 45
                                  held-out flowers, validation errors ringed
  E2  plane_margin.png            "Which locations are close to the decision plane?"
                                  3D plane + probability probes, and the same model
                                  collapsed onto the plane's normal (distance in cm)
  E3  learning_snapshots.png      saved softmax states replayed at four epochs
                                  + train / validation accuracy curves
  E4  learning_replay.gif         the full replay as an animation

The data split, scaler and models are rebuilt exactly as in main.py
(same test_size, stratify and random_state), so every number matches.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (draw_frame, draw_plane, plot_regions, probe_grid_3d, plane_equation,
                   _positive_column)
from viz_style import (FAINT, INK, MUTED, Q_CMAP, SPECIES, SPECIES_COLORS,
                       region_handles, ring_handle, species_handles, style_3d)

DATA = Path(__file__).with_name("data")
TRAIN_C, VAL_C = "#3A4A5C", "#E07A2F"   # accuracy-curve colours (ink / accent)


# ----------------------------------------------------------------------------
# The supplied pipeline, rebuilt (identical parameters to main.py)
# ----------------------------------------------------------------------------
def pipeline() -> dict:
    """Data split, scaler, probe grid and the 3D binary model, exactly as in main.py."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    return dict(X=X, y=y, train=train, val=val, scaler=scaler, xx=xx, yy=yy, grid=grid,
                X3=X3, y3=y3, model3=model3)


# ----------------------------------------------------------------------------
# E1 — side-by-side comparison on the held-out flowers
# ----------------------------------------------------------------------------
def classifier_comparison(d: dict, out: Path) -> None:
    """E1: both classifiers side by side; only held-out (validation) errors ringed."""
    X, y, tr, va, sc = d["X"], d["y"], d["train"], d["val"], d["scaler"]
    models = [("Logistic regression", LogisticRegression(max_iter=500)),
              ("Random forest", RandomForestClassifier(n_estimators=100, random_state=42))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained", sharey=True)
    for ax, (name, model) in zip(axes, models):
        model.fit(sc.transform(X[tr]), y[tr])
        p = model.predict_proba(sc.transform(d["grid"]))
        region = model.classes_[p.argmax(1)].reshape(d["xx"].shape)
        pred_val = model.predict(sc.transform(X[va]))
        errors = np.zeros(len(y), bool)
        errors[va[pred_val != y[va]]] = True           # ring only held-out mistakes
        n_ok = int((pred_val == y[va]).sum())
        plot_regions(ax, d["xx"], d["yy"], region, X, y, legend=False, highlight=errors,
                     title=f"{name}   ·   validation {n_ok}/{len(va)} = {n_ok / len(va):.1%}")
        if ax is axes[1]:
            ax.set_ylabel("")
    handles = region_handles() + [ring_handle("")]
    labels = list(SPECIES) + ["validation error  (dot = true species,\n region under it = prediction)"]
    axes[0].legend(handles, labels, loc="upper left", title="region  ·  flower",
                   handler_map={tuple: HandlerTuple(ndivide=1)})
    fig.suptitle("Same split (105 train / 45 validation), same scaler, same probe grid",
                 x=0.01, ha="left", fontsize=10.5, fontweight="normal", color=MUTED)
    fig.savefig(out / "classifier_comparison.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# E2 — how far is each location from the q = 0.5 plane?
# ----------------------------------------------------------------------------
def plane_margin(d: dict, out: Path, band: float = 0.25) -> dict:
    """q = sigmoid(s) with s = w·x + b.  The signed distance of x to the plane
    is s / ||w|| (cm), so q depends on that single number only:
        q = sigmoid(||w|| * distance).
    The uncertain band  band < q < 1 - band  is |s| < logit(1 - band), i.e. a
    slab of constant thickness around the plane."""
    model, X3, y3 = d["model3"], d["X3"], d["y3"]
    w, b = model.coef_[0], model.intercept_[0]
    norm = np.linalg.norm(w)
    col = _positive_column(model, 2)
    s_cut = np.log((1 - band) / band)                  # |s| below this -> uncertain
    half = s_cut / norm                                # half-thickness of the slab (cm)

    fig = plt.figure(figsize=(13.5, 5.6), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])
    ax3 = fig.add_subplot(gs[0], projection="3d")
    ax2 = fig.add_subplot(gs[1])

    # Left: plane + probes; probes inside the slab are drawn large, the rest faint.
    style_3d(ax3)
    probes = probe_grid_3d(X3)
    q = model.predict_proba(probes)[:, col]
    near = np.abs(q - 0.5) < 0.5 - band
    ax3.scatter(*probes[~near].T, c=q[~near], cmap=Q_CMAP, vmin=0, vmax=1, s=3, marker="s",
                alpha=0.25, linewidths=0, depthshade=False)
    draw_plane(ax3, model, X3)
    ax3.scatter(*probes[near].T, c=q[near], cmap=Q_CMAP, vmin=0, vmax=1, s=11, marker="s",
                alpha=0.85, linewidths=0, depthshade=False)
    for k in model.classes_:
        m = y3 == k
        ax3.scatter(*X3[m].T, s=22, c=SPECIES_COLORS[k], edgecolors="white",
                    linewidths=0.4, depthshade=False)
    ax3.set_title(f"3D view · bold probes: {band:.2f} < q < {1 - band:.2f}  "
                  f"({near.sum()} of {len(q)})", fontsize=10.5)
    ax3.legend(handles=species_handles(model.classes_) + [
        Patch(fc=Q_CMAP(0.5), label="probe inside the uncertain slab")],
        loc="upper left", bbox_to_anchor=(0.0, 1.0))

    # Right: collapse 3D onto the normal of the plane.
    dist = (X3 @ w + b) / norm                          # signed distance per flower (cm)
    qf = model.predict_proba(X3)[:, col]
    t = np.linspace(min(dist.min(), -3 * half) - 0.1, max(dist.max(), 3 * half) + 0.1, 400)
    ax2.axvspan(-half, half, color="#ECEFF2", zorder=0)
    ax2.axhline(0.5, color=FAINT, lw=0.8, zorder=1)
    ax2.axvline(0, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax2.plot(t, 1 / (1 + np.exp(-norm * t)), color=INK, lw=1.6, zorder=2,
             label="q = σ(‖w‖ · distance)")
    rng = np.random.default_rng(0)                       # small vertical jitter: overlaps
    jitter = rng.uniform(-0.025, 0.025, len(qf))
    wrong = model.predict(X3) != y3
    for k in model.classes_:
        m = y3 == k
        ax2.scatter(dist[m], np.clip(qf[m] + jitter[m], -0.03, 1.03), s=30,
                    c=SPECIES_COLORS[k], edgecolors="white", linewidths=0.6, zorder=3,
                    label=f"{SPECIES[k]} (measured)")
    ax2.scatter(dist[wrong], np.clip(qf[wrong] + jitter[wrong], -0.03, 1.03), s=115,
                facecolors="none", edgecolors=INK, linewidths=1.1, zorder=4,
                label=f"wrong side of plane ({wrong.sum()})")
    inside = np.abs(dist) < half
    ax2.text(0, 0.06, f"uncertain slab\n|distance| < {half:.2f} cm\n"
             f"{inside.sum()} of {len(dist)} flowers",
             ha="center", va="bottom", fontsize=8.5, color=INK, linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=FAINT, lw=0.6), zorder=5)
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(-0.06, 1.06)
    ax2.set_xlabel("signed distance to the plane (cm)     ← versicolor side   |   virginica side →")
    ax2.set_ylabel("q = P(virginica | x₂, x₃, x₄)")
    ax2.legend(loc="center right", bbox_to_anchor=(1.0, 0.35))
    ax2.set_title("Along the plane's normal · q depends only on the distance", fontsize=10.5)
    ax2.text(0.02, 0.97, plane_equation(model) + f"\n‖w‖ = {norm:.2f} per cm,  "
             f"distance = s / ‖w‖", transform=ax2.transAxes, va="top", fontsize=8.5,
             color=MUTED, linespacing=1.5)
    fig.suptitle("Which locations are close to the decision plane?", x=0.01, ha="left")
    fig.savefig(out / "plane_margin.png", dpi=200)
    plt.close(fig)
    return dict(half=half, inside=int(inside.sum()), probes_near=int(near.sum()))


# ----------------------------------------------------------------------------
# E3 / E4 — replay of the saved softmax-regression states
# ----------------------------------------------------------------------------
def load_states(d: dict) -> tuple[Callable[[int], dict], np.ndarray, int]:
    """Load the saved (W, b) states and accuracy history; verify the replay.

    Returns state(epoch) -> dict for draw_frame, the history table and the
    number of saved epochs.
    """
    st = np.load(DATA / "learning_states.npz")
    hist = np.genfromtxt(DATA / "learning_history.csv", delimiter=",", names=True)
    W, B = st["weights"], st["biases"]                 # (301, 2, 3), (301, 3)
    sc = d["scaler"]

    def state(e):
        return dict(W=W[e], b=B[e], mean=sc.mean_, scale=sc.scale_, epoch=e)

    # Sanity check: recompute the accuracies from the saved (W, b) and compare.
    Z = sc.transform(d["X"])
    acc = np.array([[((Z[idx] @ W[e] + B[e]).argmax(1) == d["y"][idx]).mean()
                     for idx in (d["train"], d["val"])] for e in range(len(W))])
    gap = np.abs(acc - np.c_[hist["train_accuracy"], hist["val_accuracy"]]).max()
    print(f"replay check: max |recomputed - recorded accuracy| = {gap:.2e}")
    return state, hist, len(W)


def accuracy_axes(ax: Axes, hist: np.ndarray, upto: int | None = None,
                  marks: Sequence[int] = ()) -> None:
    """Train / validation accuracy against epoch, optionally only up to `upto`."""
    ep, tr, va = hist["epoch"], hist["train_accuracy"], hist["val_accuracy"]
    n = len(ep) if upto is None else upto + 1
    ax.plot(ep[:n], tr[:n], color=TRAIN_C, lw=1.6, label="training (105 flowers)")
    ax.plot(ep[:n], va[:n], color=VAL_C, lw=1.6, ls=(0, (5, 2)), label="validation (45 flowers)")
    for e in marks:
        ax.axvline(e, color=FAINT, lw=0.8, zorder=0)
        ax.plot([e, e], [tr[e], va[e]], ls="", marker="o", ms=4.5, mfc="white", mec=INK, mew=0.9)
    if upto is not None:
        ax.plot([ep[upto]] * 2, [tr[upto], va[upto]], ls="", marker="o", ms=6, mfc="white",
                mec=INK, mew=1.2)
    ax.set_xlim(-5, ep[-1] + 5)
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y")
    ax.set_xlabel("epoch (one pass through the training flowers)")
    ax.set_ylabel("accuracy")


def learning_snapshots(d: dict, out: Path, state: Callable[[int], dict],
                       hist: np.ndarray) -> list[int]:
    """E3: decision regions at four data-chosen epochs + accuracy curves."""
    va = hist["val_accuracy"]
    # Data-driven epochs: start, early, first time validation reaches 90 %, end.
    first90 = int(np.flatnonzero(va >= 0.9)[0])
    epochs = [0, 15, first90, len(va) - 1]
    fig = plt.figure(figsize=(13, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1])
    for i, e in enumerate(epochs):
        ax = fig.add_subplot(gs[0, i])
        draw_frame(ax, state(e), d["grid"], d["xx"].shape, d["X"], d["y"], legend=False)
        ax.set_title(f"Epoch {e}", loc="left")
        ax.text(1.0, 1.02, f"val {va[e]:.1%}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=9, color=VAL_C)
        ax.set_ylabel(ax.get_ylabel() if i == 0 else "")
        ax.xaxis.label.set_size(8.5)
    ax = fig.add_subplot(gs[1, :])
    accuracy_axes(ax, hist, marks=epochs)
    ax.legend(loc="lower right")
    fig.legend(region_handles() + [ring_handle("")],
               list(SPECIES) + ["flower ≠ region"], loc="outside upper right", ncols=4,
               handler_map={tuple: HandlerTuple(ndivide=1)})
    fig.suptitle("Replaying saved softmax-regression states  (W, b) — no retraining",
                 x=0.01, ha="left")
    fig.savefig(out / "learning_snapshots.png", dpi=200)
    plt.close(fig)
    return epochs


def learning_gif(d: dict, out: Path, state: Callable[[int], dict], hist: np.ndarray,
                 n_states: int) -> None:
    """E4: the full replay as a GIF (every epoch up to 40, then every 4th)."""
    frames = list(range(0, 40)) + list(range(40, n_states, 4))
    if frames[-1] != n_states - 1:
        frames.append(n_states - 1)
    frames += [n_states - 1] * 18                        # hold the final state ~1.5 s
    fig, (axm, axa) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained",
                                   gridspec_kw=dict(width_ratios=[1.05, 1]))

    def update(e):
        axm.clear(); axa.clear()
        draw_frame(axm, state(e), d["grid"], d["xx"].shape, d["X"], d["y"], legend=True)
        axm.set_title(f"Epoch {e:3d}", loc="left")
        accuracy_axes(axa, hist, upto=e)
        axa.set_title(f"train {hist['train_accuracy'][e]:.1%}   ·   "
                      f"validation {hist['val_accuracy'][e]:.1%}", loc="left")
        axa.legend(loc="lower right")
        return []

    FuncAnimation(fig, update, frames=frames, blit=False).save(
        out / "learning_replay.gif", writer=PillowWriter(fps=12), dpi=90)
    plt.close(fig)


def main() -> None:
    """Command line entry point: python extension.py [--out DIR] [--no-gif]."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    d = pipeline()
    classifier_comparison(d, args.out); print("SAVED classifier_comparison")
    info = plane_margin(d, args.out); print("SAVED plane_margin", info)
    state, hist, n = load_states(d)
    print("SAVED learning_snapshots at epochs", learning_snapshots(d, args.out, state, hist))
    if not args.no_gif:
        learning_gif(d, args.out, state, hist, n); print("SAVED learning_replay.gif")


if __name__ == "__main__":
    main()
