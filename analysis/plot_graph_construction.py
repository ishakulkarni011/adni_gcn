# Figure 4.1: how one subject's imaging becomes one graph -- the combined atlas,
# the T1 node feature, and the thresholded BOLD correlations, in one schematic.
# Region and edge counts are derived below, never typed in.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parent.parent
FIGURES = REPO / "figures"

INK, MUTED = "#1a1a1a", "#6b6b6b"
FILL, EDGE = "#c9dcee", "#1f4e79"
WARM_FILL, WARM_EDGE = "#f7e7cf", "#c8791f"
DROP_INK = "#4a4a4a"

# 114 regions give 6,441 possible edges, of which the 20% density rule keeps 1,288.
N_CORTICAL, N_SUBCORTICAL = 100, 14
N_REGIONS = N_CORTICAL + N_SUBCORTICAL
DENSITY = 0.20
N_POSSIBLE = N_REGIONS * (N_REGIONS - 1) // 2
N_EDGES = int(N_POSSIBLE * DENSITY)

plt.rcParams.update({
    "font.size": 11, "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "text.color": INK,
    "figure.dpi": 200, "savefig.facecolor": "white",
})


# Rounded stage box.
def rbox(ax, x, y, w, h, fill=FILL, edge=EDGE, lw=1.1):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=lw, facecolor=fill, edgecolor=edge, zorder=3))


# Straight connector between two stages.
def arrow(ax, p0, p1, color=MUTED, lw=1.1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=2))


# Drops in the real subject graph rendered by graph/visualize_graph.py. Display is
# thresholded to the top 1% for legibility; the models keep the top 20%.
def graph_glyph(ax, cx, cy, rx, ry):
    img = plt.imread(FIGURES / "fig4_1_subject_graph.png")
    h, w = img.shape[:2]
    half_h = ry * 1.72
    half_w = half_h * (w / h) * (4.2 / 9.6)   # correct for the axes aspect
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.imshow(img, extent=(cx - half_w, cx + half_w, cy - half_h, cy + half_h),
              zorder=4, interpolation="antialiased", aspect="auto")
    ax.set_xlim(xlim); ax.set_ylim(ylim)   # imshow resets both otherwise


def main():
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y_top, y_bot = 0.78, 0.28
    xin, xatlas, xmid, xout = 0.105, 0.325, 0.60, 0.875

    # ---- inputs ----------------------------------------------------------
    rbox(ax, xin, y_top, 0.17, 0.22)
    ax.text(xin, y_top + 0.042, "T1w", ha="center", va="center", fontsize=10.5)
    ax.text(xin, y_top - 0.042, "tissue segmentation", ha="center", va="center",
            fontsize=8.2, color=MUTED, style="italic")

    rbox(ax, xin, y_bot, 0.17, 0.22)
    ax.text(xin, y_bot + 0.042, "rs-fMRI", ha="center", va="center", fontsize=10.5)
    ax.text(xin, y_bot - 0.042, "denoised BOLD", ha="center", va="center",
            fontsize=8.2, color=MUTED, style="italic")

    # ---- shared atlas ----------------------------------------------------
    rbox(ax, xatlas, 0.53, 0.20, 0.72, WARM_FILL, WARM_EDGE, lw=1.3)
    ax.text(xatlas, 0.755, "Combined atlas", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=INK)
    ax.text(xatlas, 0.665, f"{N_CORTICAL} cortical", ha="center", va="center",
            fontsize=9.2, color=INK)
    ax.text(xatlas, 0.615, "Schaefer-2018", ha="center", va="center",
            fontsize=8.2, color=MUTED, style="italic")
    ax.text(xatlas, 0.525, f"{N_SUBCORTICAL} subcortical", ha="center",
            va="center", fontsize=9.2, color=INK)
    ax.text(xatlas, 0.475, "Harvard\u2013Oxford", ha="center", va="center",
            fontsize=8.2, color=MUTED, style="italic")
    ax.plot([xatlas - 0.075, xatlas + 0.075], [0.575, 0.575],
            lw=0.8, color=WARM_EDGE, zorder=4)
    ax.text(xatlas, 0.375, f"{N_REGIONS} regions", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=WARM_EDGE)
    ax.text(xatlas, 0.305, "2 mm, MNI", ha="center", va="center",
            fontsize=8.2, color=MUTED, style="italic")

    arrow(ax, (xin + 0.085, y_top), (xatlas - 0.10, 0.70))
    arrow(ax, (xin + 0.085, y_bot), (xatlas - 0.10, 0.36))

    # ---- node features / edges ------------------------------------------
    rbox(ax, xmid, y_top, 0.28, 0.26)
    ax.text(xmid, y_top + 0.072, "Node features", ha="center", va="center",
            fontsize=10.5, fontweight="bold")
    ax.text(xmid, y_top + 0.012, "mean grey-matter probability", ha="center",
            va="center", fontsize=8.6, color=INK)
    ax.text(xmid, y_top - 0.052, f"{N_REGIONS} $\\times$ 1", ha="center",
            va="center", fontsize=10, color=EDGE, fontweight="bold")

    rbox(ax, xmid, y_bot, 0.28, 0.30)
    ax.text(xmid, y_bot + 0.098, "Edges", ha="center", va="center",
            fontsize=10.5, fontweight="bold")
    ax.text(xmid, y_bot + 0.040, "Pearson $r$ between region", ha="center",
            va="center", fontsize=8.6, color=INK)
    ax.text(xmid, y_bot - 0.002, "time series; weight $= |r|$", ha="center",
            va="center", fontsize=8.6, color=INK)
    ax.text(xmid, y_bot - 0.070, f"top 20% of {N_POSSIBLE:,} $\\rightarrow$ {N_EDGES:,}",
            ha="center", va="center", fontsize=9.4, color=EDGE, fontweight="bold")

    arrow(ax, (xatlas + 0.10, 0.70), (xmid - 0.14, y_top))
    arrow(ax, (xatlas + 0.10, 0.36), (xmid - 0.14, y_bot))

    # ---- resulting graph -------------------------------------------------
    graph_glyph(ax, xout, 0.665, 0.058, 0.135)
    ax.text(xout, 0.395, "Subject graph", ha="center", va="center",
            fontsize=10.5, fontweight="bold")
    ax.text(xout, 0.335, f"{N_REGIONS} nodes", ha="center", va="center",
            fontsize=8.4, color=MUTED, style="italic")
    ax.text(xout, 0.283, f"{N_EDGES:,} weighted edges", ha="center", va="center",
            fontsize=8.4, color=MUTED, style="italic")
    ax.text(xout, 0.231, "one per participant", ha="center", va="center",
            fontsize=8.4, color=MUTED, style="italic")

    arrow(ax, (xmid + 0.14, y_top), (xout - 0.085, 0.72))
    arrow(ax, (xmid + 0.14, y_bot), (xout - 0.085, 0.59))

    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "fig4_1_graph_construction.png"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out, f"({N_REGIONS} regions, {N_POSSIBLE:,} possible, {N_EDGES:,} kept)")


if __name__ == "__main__":
    main()
