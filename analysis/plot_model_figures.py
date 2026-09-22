# The model diagrams: both GNNs in one pipeline (fig 4.2) and the three linear
# baselines (fig 4.4). Neither figure carries prose -- the LaTeX caption does that --
# and every dimension shown is read off the actual implementations.
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parent.parent
FIGURES = REPO / "figures"

INK, MUTED = "#1a1a1a", "#6b6b6b"
IMG_FILL, IMG_EDGE = "#c9dcee", "#1f4e79"          # RQ1 / plain imaging
COG_FILL, COG_EDGE = "#dde9d6", "#5c8a4a"          # cognitive input
NEW_FILL, NEW_EDGE = "#f7e7cf", "#c8791f"          # RQ2 / the exception
SHARED_FILL, SHARED_EDGE = "#e9e9ee", "#6b6b78"    # shared by both

plt.rcParams.update({
    "font.size": 11, "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "text.color": INK,
    "figure.dpi": 200, "savefig.facecolor": "white",
})


# Rounded stage box.
def rbox(ax, x, y, w, h, fill, edge, lw=1.1):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.010",
        linewidth=lw, facecolor=fill, edgecolor=edge, zorder=3))


# Straight connector between two stages.
def arrow(ax, p0, p1, color=MUTED, lw=1.1, scale=11):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale,
                                 linewidth=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=2))


# Right-angled connector: out horizontally, then turn.
def elbow(ax, p0, p1, color=MUTED, lw=1.15):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=14, linewidth=lw, color=color,
        shrinkA=0, shrinkB=0, zorder=5,
        connectionstyle="angle,angleA=0,angleB=90,rad=6"))


# Bold caption with an optional italic sub-caption underneath.
def label(ax, x, y, title, sub=None, fs=9.8, sub_fs=8.2):
    if sub is None:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK, zorder=4)
    else:
        ax.text(x, y + 0.026, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK, zorder=4)
        ax.text(x, y - 0.030, sub, ha="center", va="center", fontsize=sub_fs,
                color=MUTED, style="italic", zorder=4)


# A stage that differs between the models: RQ1 above, RQ2 below.
def split_box(ax, x, y, w, h, top, bottom, aspect):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y), w, h / 2, boxstyle="round,pad=0.004,rounding_size=0.010",
        linewidth=0, facecolor=IMG_FILL, zorder=3))
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h / 2,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        linewidth=0, facecolor=NEW_FILL, zorder=3))
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        linewidth=1.2, facecolor="none", edgecolor=MUTED, zorder=4))
    ax.plot([x - w / 2, x + w / 2], [y, y], lw=1.0, color=MUTED, zorder=4)
    ax.text(x - w / 2 + 0.012, y + h / 4 + 0.055, "RQ1", fontsize=7.0,
            fontweight="bold", color=IMG_EDGE, ha="left", va="center", zorder=5)
    ax.text(x - w / 2 + 0.012, y - h / 4 + 0.055, "RQ2", fontsize=7.0,
            fontweight="bold", color=NEW_EDGE, ha="left", va="center", zorder=5)
    for (a, b), yy in ((top, y + h / 4), (bottom, y - h / 4)):
        ax.text(x, yy + 0.004, a, ha="center", va="center", fontsize=9.2,
                fontweight="bold", color=INK, zorder=5)
        ax.text(x, yy - 0.046, b, ha="center", va="center", fontsize=7.6,
                color=MUTED, style="italic", zorder=5)


# Small colour swatch plus its meaning, for the legend row.
def legend_chip(ax, x, y, fill, edge, text):
    ax.add_patch(FancyBboxPatch((x, y - 0.018), 0.030, 0.036,
                 boxstyle="round,pad=0.002,rounding_size=0.006",
                 linewidth=1.0, facecolor=fill, edgecolor=edge, zorder=5))
    ax.text(x + 0.040, y, text, ha="left", va="center", fontsize=8.0,
            color=INK, zorder=5)


# ---------------------------------------------------------------- 4.2 -----

# Figure 4.2: RQ1 and RQ2 architectures overlaid, since they share every stage
# except the convolution, the pooling and the classifier head.
def combined(path):
    fig, ax = plt.subplots(figsize=(9.8, 4.05))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    asp = 9.8 / 4.05

    yg, yc = 0.660, 0.170
    xs = [0.080, 0.295, 0.530]

    legend_chip(ax, 0.088, 0.955, SHARED_FILL, SHARED_EDGE, "shared by both")
    legend_chip(ax, 0.330, 0.955, IMG_FILL, IMG_EDGE, "RQ1 diagnosis only")
    legend_chip(ax, 0.610, 0.955, NEW_FILL, NEW_EDGE, "RQ2 conversion only")

    rbox(ax, xs[0], yg, 0.150, 0.272, SHARED_FILL, SHARED_EDGE)
    # the same real subject graph that closes fig4_1, so the two figures join up
    img = plt.imread(FIGURES / "fig4_1_subject_graph.png")
    ih, iw = img.shape[:2]
    hh = 0.072
    hw = hh * (iw / ih) / asp
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.imshow(img, extent=(xs[0] - hw, xs[0] + hw, yg + 0.032 - hh, yg + 0.032 + hh),
              zorder=4, interpolation="antialiased", aspect="auto")
    ax.set_xlim(xl); ax.set_ylim(yl)
    label(ax, xs[0], yg - 0.084, "Subject graph", "114 nodes $\\times$ 1",
          fs=9.2, sub_fs=7.8)
    rbox(ax, xs[0], yc, 0.150, 0.170, SHARED_FILL, SHARED_EDGE)
    label(ax, xs[0], yc, "Cognitive vector", "6 scores + 6 flags", fs=9.2, sub_fs=7.8)
    rbox(ax, xs[1], yc, 0.205, 0.170, SHARED_FILL, SHARED_EDGE)
    label(ax, xs[1], yc, "MLP  12 $\\to$ 32 $\\to$ 64", "ReLU, dropout 0.5", fs=9.2, sub_fs=7.8)

    split_box(ax, xs[1], yg, 0.205, 0.310,
              ("GCNConv $\\times$ 2", "1 $\\to$ 64 $\\to$ 64,  ReLU"),
              ("GATv2 $\\times$ 2", "heads 4 then 1,  ELU"), asp)
    split_box(ax, xs[2], yg, 0.175, 0.310,
              ("global mean pool", "$\\to$ 64-d"),
              ("mean $\\Vert$ max pool", "$\\to$ 128-d"), asp)
    split_box(ax, 0.800, 0.415, 0.155, 0.310,
              ("Classifier", "128 $\\to$ 64 $\\to$ 3"),
              ("Classifier", "192 $\\to$ 64 $\\to$ 2"), asp)

    rbox(ax, 0.943, 0.545, 0.084, 0.130, IMG_FILL, IMG_EDGE)
    ax.text(0.943, 0.545, "CN / MCI\n/ AD", ha="center", va="center",
            fontsize=8.0, color=INK, zorder=4, linespacing=1.4)
    rbox(ax, 0.943, 0.285, 0.084, 0.130, NEW_FILL, NEW_EDGE)
    ax.text(0.943, 0.285, "sMCI\n/ pMCI", ha="center", va="center",
            fontsize=8.0, color=INK, zorder=4, linespacing=1.4)

    arrow(ax, (xs[0] + 0.075, yg), (xs[1] - 0.1025, yg))
    arrow(ax, (xs[0] + 0.075, yc), (xs[1] - 0.1025, yc))
    arrow(ax, (xs[1] + 0.1025, yg), (xs[2] - 0.0875, yg))

    # The concat node where the imaging and cognitive branches meet.
    mx, my, mr = 0.665, 0.415, 0.018
    ax.add_patch(Ellipse((mx, my), 2 * mr, 2 * mr * asp, facecolor="white",
                         edgecolor=SHARED_EDGE, linewidth=1.2, zorder=5))
    ax.text(mx, my, "+", ha="center", va="center", fontsize=11,
            color=SHARED_EDGE, zorder=6)
    ax.text(mx - 0.028, my, "concat", ha="right", va="center", fontsize=7.4,
            color=MUTED, style="italic", zorder=5)

    elbow(ax, (xs[2] + 0.0875, yg), (mx, my + mr * asp))
    elbow(ax, (xs[1] + 0.1025, yc), (mx, my - mr * asp))
    arrow(ax, (mx + mr, my), (0.7225, my))
    arrow(ax, (0.8775, 0.4925), (0.904, 0.545), color=IMG_EDGE)
    arrow(ax, (0.8775, 0.3375), (0.904, 0.285), color=NEW_EDGE)

    ax.text(0.624, 0.697, "64-d / 128-d", ha="left", va="bottom",
            fontsize=7.6, color=MUTED, style="italic", zorder=5)
    ax.text(0.560, 0.196, "64-d", ha="left", va="bottom",
            fontsize=7.6, color=MUTED, style="italic", zorder=5)

    fig.savefig(path, bbox_inches="tight"); print("wrote", path)


# ---------------------------------------------------------------- 4.3 -----

# Figure 4.4: the three linear baselines, all fed by the same flattened imaging vector.
def baselines(path):
    fig, ax = plt.subplots(figsize=(9.8, 3.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ys = [0.845, 0.585, 0.325]
    xin, xred, xclf, xout = 0.085, 0.375, 0.685, 0.935

    rbox(ax, xin, 0.585, 0.150, 0.215, IMG_FILL, IMG_EDGE)
    ax.text(xin, 0.650, "Imaging vector", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=INK, zorder=4)
    ax.text(xin, 0.600, "upper-triangle FC", ha="center", va="center",
            fontsize=7.6, color=MUTED, style="italic", zorder=4)
    ax.text(xin, 0.562, "+ 114 node features", ha="center", va="center",
            fontsize=7.6, color=MUTED, style="italic", zorder=4)
    ax.text(xin, 0.516, "6,555-d", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=IMG_EDGE, zorder=4)

    # Only the CCA row is coloured differently, because only it uses cognition.
    rows = [("PCA 20", "multinomial softmax LR", IMG_FILL, IMG_EDGE),
            ("PCA 20", "one-vs-rest LR, 3 binary", IMG_FILL, IMG_EDGE),
            ("PCA 50 $\\to$ CCA 6", "cognition-guided LR", NEW_FILL, NEW_EDGE)]

    for y, (red, clf, fill, edge) in zip(ys, rows):
        rbox(ax, xred, y, 0.250, 0.155, fill, edge)
        ax.text(xred, y + 0.025, "standardise", ha="center", va="center",
                fontsize=8.8, fontweight="bold", color=INK, zorder=4)
        ax.text(xred, y - 0.028, red, ha="center", va="center", fontsize=8.2,
                color=MUTED, style="italic", zorder=4)
        rbox(ax, xclf, y, 0.250, 0.155, fill, edge)
        ax.text(xclf, y, clf, ha="center", va="center", fontsize=8.8,
                fontweight="bold", color=INK, zorder=4)
        arrow(ax, (xred + 0.125, y), (xclf - 0.125, y), color=edge)
        arrow(ax, (xin + 0.075, 0.585), (xred - 0.125, y))
        arrow(ax, (xclf + 0.125, y), (xout - 0.052, 0.585), color=edge)

    rbox(ax, xout, 0.585, 0.104, 0.175, IMG_FILL, IMG_EDGE)
    ax.text(xout, 0.585, "CN / MCI\n/ AD", ha="center", va="center",
            fontsize=8.6, color=INK, zorder=4, linespacing=1.5)

    # Cognition enters the CCA reduction step, and only from the training fold.
    rbox(ax, xred, 0.085, 0.250, 0.115, COG_FILL, COG_EDGE)
    ax.text(xred, 0.085, "training-fold cognitive scores", ha="center",
            va="center", fontsize=8.2, color=INK, zorder=4)
    arrow(ax, (xred, 0.143), (xred, 0.252), color=COG_EDGE)

    fig.savefig(path, bbox_inches="tight"); print("wrote", path)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    combined(FIGURES / "fig4_2_architectures.png")
    baselines(FIGURES / "fig4_4_baselines.png")
