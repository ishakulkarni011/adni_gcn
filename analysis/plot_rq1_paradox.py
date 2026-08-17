import os

import matplotlib.pyplot as plt

IMAGING, COGNITION, FUSION = "#0072B2", "#E69F00", "#009E73"
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"

# (features per subject, balanced accuracy)
pts = {
    "Imaging":   (1400, 0.531, IMAGING),
    "Cognition": (6,    0.700, COGNITION),
    "Fusion":    (1406, 0.717, FUSION),
}


def main():
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "figure.dpi": 200,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.set_xscale("log")

    # chance line
    ax.axhline(0.333, ls="--", lw=1.2, color=MUTED, zorder=1)
    ax.text(2000, 0.343, "chance (0.33)", ha="right", va="bottom", fontsize=9, color=MUTED)

    # vertical "value of cognition" connector between imaging and fusion (same feature count)
    ax.annotate("", xy=(1400, 0.705), xytext=(1400, 0.545),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6))
    ax.text(1560, 0.625, "+ the 6 cognitive\nscores  →  +0.19", fontsize=9, color=MUTED, va="center")

    # points
    for name, (feat, acc, col) in pts.items():
        ax.scatter(feat, acc, s=340, color=col, edgecolor="white", linewidth=1.5, zorder=4)

    # labels with the score folded in (no separate value tags)
    ax.annotate("Imaging · 0.53\n~1,400 features", (1400, 0.531), color=IMAGING, fontweight="bold",
                fontsize=10, ha="right", va="center", xytext=(-22, 0), textcoords="offset points")
    ax.annotate("Cognition · 0.70\n6 features", (6, 0.700), color=COGNITION, fontweight="bold",
                fontsize=10, ha="left", va="bottom", xytext=(14, 8), textcoords="offset points")
    ax.annotate("Fusion · 0.72\nimaging + cognition", (1406, 0.717), color=FUSION, fontweight="bold",
                fontsize=10, ha="right", va="bottom", xytext=(-22, 8), textcoords="offset points")

    ax.set_xlim(3, 3000)
    ax.set_ylim(0.30, 0.80)
    ax.set_xticks([6, 10, 100, 1000])
    ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Number of features per subject  (log scale)")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("RQ1 · more features ≠ better accuracy", fontweight="bold", fontsize=13, loc="left", pad=14)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)

    fig.text(0.5, -0.01, "The CN / MCI / AD label is defined by the cognitive tests — so 6 cognitive "
             "scores beat ~1,400 imaging features; adding them to imaging (fusion) is best.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "..", "figures", "rq1_paradox.png")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
