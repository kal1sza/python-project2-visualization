"""Pipeline overview illustration for the README and the report (docs/overview.png).

Run from the project root after main.py and extension.py:
    python docs/make_overview.py

The figure is drawn at its printed size (6.3 in = the report's text width), so
the font sizes below are the sizes on paper. Boxes outlined in grey are the
supplied course material; boxes outlined in red are the student's own work.
Thumbnails are the real PNG files in outputs/.

Needs a Chinese font (Microsoft YaHei on Windows; Noto Sans CJK / PingFang as
fallbacks). The plotting code in tasks.py does not need one.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

# Same ink colours as viz_style.py, plus one red for "my part".
INK, MUTED, FAINT = "#22303C", "#6B7785", "#C9D0D7"
SPECIES_COLORS = ("#3A6EA5", "#E07A2F", "#17917F")
MINE = "#D0021B"              # red outline / text = student's own work
GIVEN_FC, MINE_FC = "#F4F6F8", "#FFF6F6"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC",
                        "Segoe UI", "DejaVu Sans"],
    "font.monospace": ["Consolas", "DejaVu Sans Mono"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "custom",          # $x_3$ etc. in Segoe UI, like the plots
    "mathtext.it": "Segoe UI:italic",
    "mathtext.rm": "Segoe UI",
})

W, H = 6.3, 3.3                               # inches = printed size in the report
COLS = [(0.00, 1.30), (1.47, 2.90), (3.07, 4.27), (4.43, 6.30)]   # x ranges (in)
LANES = [(2.27, 3.02), (1.37, 2.12), (0.47, 1.22)]               # y ranges (in)


def box(ax, col: int, lane: int, title: str, body: str, mine: bool = False,
        mono: bool = False) -> None:
    """Rounded box filling one (column, lane) cell, with a title and body text."""
    (x0, x1), (y0, y1) = COLS[col], LANES[lane]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.07",
                                fc=MINE_FC if mine else GIVEN_FC,
                                ec=MINE if mine else FAINT, lw=1.1 if mine else 0.8))
    cx = (x0 + x1) / 2
    ax.text(cx, y1 - 0.09, title, ha="center", va="top", fontsize=7.4,
            fontweight="bold", color=MINE if mine else INK,
            family="monospace" if mono else None, linespacing=1.25)
    ax.text(cx, y0 + 0.08, body, ha="center", va="bottom", fontsize=6.3,
            color=INK if mine else MUTED, linespacing=1.45)


def arrow(ax, col: int, lane: int, red: bool = False) -> None:
    """Arrow from the right edge of column `col` to the next column, mid-lane."""
    y = sum(LANES[lane]) / 2
    ax.add_patch(FancyArrowPatch((COLS[col][1] + 0.025, y), (COLS[col + 1][0] - 0.025, y),
                                 arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                 color=MINE if red else MUTED, shrinkA=0, shrinkB=0))


def thumb(fig, name: str, x: float, y: float, h: float | None = None, w: float | None = None,
          crop: tuple[float, float, float, float] | None = None) -> tuple[float, float]:
    """Place outputs/<name> with its lower-left corner at (x, y) inches.

    Give the height or the width; the other follows from the image aspect.
    `crop` = (left, top, right, bottom) as fractions of the image.
    """
    img = plt.imread(OUT / name)
    if crop:
        r, c = img.shape[:2]
        l, t, rr, b = crop
        img = img[int(t * r):int(b * r), int(l * c):int(rr * c)]
    aspect = img.shape[1] / img.shape[0]
    w = h * aspect if w is None else w
    h = w / aspect if h is None else h
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.imshow(img, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(FAINT); s.set_linewidth(0.6)
    return w, h


def main() -> None:
    """Draw the overview and save docs/overview.png."""
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # Column headers
    for (x0, x1), label in zip(COLS, ["数据", "模型 / 分析",
                                      "绘图函数（本人实现）", "输出图（outputs/）"]):
        ax.text((x0 + x1) / 2, 3.17, label, ha="center", va="center", fontsize=7.4,
                color=MINE if "本人" in label else MUTED, fontweight="bold")
        ax.plot([x0 + 0.05, x1 - 0.05], [3.07, 3.07], color=FAINT, lw=0.6)

    # Lane 1 - Task 1, two features, three species
    box(ax, 0, 0, "Task 1 · 二维 · 三类", "Iris 150 朵花\n$x_3$ 花瓣长、$x_4$ 花瓣宽（cm）\n分层划分 105 训练 / 45 验证")
    box(ax, 1, 0, "逻辑回归  vs  随机森林", "StandardScaler 只在训练集上拟合\n160 × 120 探针网格\npredict_proba → 区域与概率")
    box(ax, 2, 0, "plot_regions\nplot_probabilities", "区域底色 + 实测点 + 错分圈\n三类概率图，统一 0–1",
        mine=True, mono=True)
    # Lane 2 - Tasks 2 and 3, three features, two species
    box(ax, 0, 1, "Task 2–3 · 三维 · 二类", "versicolor + virginica 100 朵\n$x_2$ 萼宽、$x_3$ 瓣长、$x_4$ 瓣宽\n全部用于拟合，无验证集")
    box(ax, 1, 1, "二分类逻辑回归", "q = P(virginica) = σ(w·x + b)\nclasses_ = [1, 2]\n→ virginica 在第 1 列")
    box(ax, 2, 1, "plot_boundary_3d\nplot_probability_3d", "q = 0.5 平面 + 实测点\n11×15×11 探针按 q 着色",
        mine=True, mono=True)
    # Lane 3 - Task 4, the extension (supplied data, own analysis)
    box(ax, 0, 2, "Task 4 · 扩展", "learning_states.npz\n301 组 (W, b) 与准确率记录\n同一 105 / 45 划分")
    box(ax, 1, 2, "回放与几何分析", "不重新训练，逐 epoch 回放参数\n三维模型沿平面法向压成一维\nq = σ(‖w‖ · 距离)", mine=True)
    box(ax, 2, 2, "draw_frame\nextension.py", "两模型对比 · 不确定带\n训练快照 · 准确率曲线 · GIF",
        mine=True, mono=True)

    for lane in range(3):
        for col in range(3):
            arrow(ax, col, lane, red=col >= 1 or lane == 2)   # red = into my box

    # Thumbnails of the real outputs (right column)
    x0, x1 = COLS[3]
    gap = 0.05
    # lane 1: region map + the two probability strips
    yb, yt = LANES[0]
    w, _ = thumb(fig, "logistic_regions.png", x0, yb, h=yt - yb)
    pw = x1 - x0 - w - gap
    ph = pw * 665 / 1943
    mid = (yb + yt) / 2
    thumb(fig, "logistic_probabilities.png", x0 + w + gap, mid + 0.02, w=pw)
    thumb(fig, "forest_probabilities.png", x0 + w + gap, mid - 0.02 - ph, w=pw)
    # lane 2: the two 3D views, centred
    yb, yt = LANES[1]
    h = yt - yb
    w1 = h * 806 / 777
    w2 = h * 970 / 777
    left = x0 + (x1 - x0 - w1 - w2 - gap) / 2
    thumb(fig, "boundary_3d.png", left, yb, h=h)
    thumb(fig, "probability_3d.png", left + w1 + gap, yb, h=h)
    # lane 3: replay snapshots + the right half of the plane-margin figure
    yb, yt = LANES[2]
    h = yt - yb
    w1, _ = thumb(fig, "learning_snapshots.png", x0, yb, h=h)
    thumb(fig, "plane_margin.png", x0 + w1 + gap, yb, h=h, crop=(0.54, 0.04, 1.0, 1.0))

    # Legend row: who wrote what, and the shared species colours
    y = 0.20
    ax.add_patch(FancyBboxPatch((0.02, y - 0.06), 0.20, 0.12, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=GIVEN_FC, ec=FAINT, lw=0.8))
    ax.text(0.28, y, "课程提供", va="center", fontsize=6.6, color=MUTED)
    ax.add_patch(FancyBboxPatch((0.86, y - 0.06), 0.20, 0.12, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=MINE_FC, ec=MINE, lw=1.1))
    ax.text(1.12, y, "本人实现（报告中以红色标出）", va="center", fontsize=6.6, color=MINE)
    ax.text(3.07, y, "viz_style.py 统一配色：", va="center", fontsize=6.6, color=MINE)
    for x, name, c in zip((4.43, 5.05, 5.82), ("setosa", "versicolor", "virginica"),
                          SPECIES_COLORS):
        ax.scatter([x], [y], s=16, c=c, edgecolors="white", linewidths=0.5)
        ax.text(x + 0.07, y, name, va="center", fontsize=6.6, color=INK)

    out = Path(__file__).with_name("overview.png")
    fig.savefig(out, dpi=300, facecolor="white")
    print("SAVED", out)


if __name__ == "__main__":
    main()
