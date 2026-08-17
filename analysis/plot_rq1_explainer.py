import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

IMAGING, COGNITION, FUSION = "#0072B2", "#E69F00", "#009E73"
IMG_BG, COG_BG, MOD_BG, OUT_BG = "#d7ebf8", "#fbe8c6", "#ececec", "#d2efe4"
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"


def box(ax, x, y, w, h, fc, ec, title, body):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=ec, lw=1.8, zorder=2))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontweight="bold",
            fontsize=11, color=INK, zorder=3)
    ax.text(x + w / 2, y + h - 0.85, body, ha="center", va="top", fontsize=8.8, color=INK, zorder=3)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                                 lw=1.8, color=MUTED, zorder=1))


def main():
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "figure.dpi": 200,
                         "text.color": INK})
    fig = plt.figure(figsize=(13.5, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.15)

    # ---------- left: process schematic ----------
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("RQ1 — process: how each subject is classified", fontweight="bold", loc="left", fontsize=12)

    box(ax, 0.2, 5.7, 3.5, 3.0, IMG_BG, IMAGING, "IMAGING  (brain graph)",
        "114 region nodes — grey matter (T1)\n~1,300 connections — fMRI\n\n≈ 1,400 features / subject")
    box(ax, 0.2, 1.5, 3.5, 2.7, COG_BG, COGNITION, "COGNITION",
        "6 scores:\nADAS13, memory, function,\nage, education, APOE4")
    box(ax, 4.6, 3.7, 2.7, 2.7, MOD_BG, MUTED, "GNN  (late fusion)",
        "574 subjects\n349 CN / 164 MCI / 61 AD\n60/40 × 5 splits")
    box(ax, 8.0, 4.1, 1.8, 1.9, OUT_BG, FUSION, "OUTPUT", "CN\nMCI\nAD")

    arrow(ax, 3.7, 6.7, 4.6, 5.6)
    arrow(ax, 3.7, 2.9, 4.6, 4.6)
    arrow(ax, 7.3, 5.05, 8.0, 5.05)
    ax.text(5.0, 0.5, "Imaging carries ~230× more features than cognition — but more features ≠ better.",
            fontsize=9.5, style="italic", color=MUTED, ha="center")

    # ---------- right: outcome ----------
    ax2 = fig.add_subplot(gs[1])
    models, vals, colors = ["Imaging", "Cognition", "Fusion"], [0.531, 0.700, 0.717], [IMAGING, COGNITION, FUSION]
    bars = ax2.bar(models, vals, color=colors, width=0.62, zorder=3)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                 fontweight="bold")
    ax2.axhline(0.333, ls="--", lw=1.2, color=MUTED, zorder=2)
    ax2.text(2.48, 0.343, "chance (0.33)", ha="right", va="bottom", fontsize=9, color=MUTED)
    ax2.set_ylim(0, 0.82); ax2.set_ylabel("Balanced accuracy")
    ax2.set_title("RQ1 — outcome", fontweight="bold", loc="left", fontsize=12)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.yaxis.grid(True, color=GRID, lw=0.8); ax2.set_axisbelow(True)

    fig.suptitle("RQ1 · Diagnosis (CN / MCI / AD) — fewer, sharper cognitive features beat far more imaging features",
                 fontweight="bold", y=1.0, fontsize=13)
    out = os.path.join(os.path.dirname(__file__), "..", "figures", "rq1_explainer.png")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
