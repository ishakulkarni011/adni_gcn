import os

import numpy as np
import matplotlib.pyplot as plt

INK, MUTED = "#222222", "#666666"
CLASSES = ["CN", "MCI", "AD"]

# pooled confusion matrices over 5 x 60/40 splits (rows = true CN/MCI/AD, cols = pred)
CM = {
    "Imaging":   np.array([[512, 106, 82], [153, 70, 107], [18, 24, 78]]),
    "Cognition": np.array([[645, 53, 2], [136, 122, 72], [1, 22, 97]]),
    "Fusion":    np.array([[649, 49, 2], [135, 115, 80], [1, 14, 105]]),
}
BALACC = {"Imaging": 0.53, "Cognition": 0.70, "Fusion": 0.72}


def main():
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "figure.dpi": 200,
                         "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    im = None
    for ax, (name, cm) in zip(axes, CM.items()):
        pct = cm / cm.sum(axis=1, keepdims=True) * 100        # row-normalised = recall
        im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{pct[i, j]:.0f}%", ha="center", va="center", fontsize=12,
                        fontweight="bold" if i == j else "normal",
                        color="white" if pct[i, j] > 55 else INK)
        ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES)
        ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
        ax.set_xlabel("predicted")
        if name == "Imaging":
            ax.set_ylabel("true")
        ax.set_title(f"{name}   (bal. acc {BALACC[name]:.2f})", fontweight="bold", pad=8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("% of true class (row)", color=MUTED)
    fig.suptitle("RQ1 · how each model classifies CN / MCI / AD   "
                 "(diagonal = correctly detected; class sizes CN 700 · MCI 330 · AD 120, pooled)",
                 fontweight="bold", y=1.02, fontsize=12)
    out = os.path.join(os.path.dirname(__file__), "..", "figures", "rq1_confusion.png")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
