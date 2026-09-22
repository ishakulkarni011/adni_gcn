# Figure 5.2: per-class recall by modality for the RQ1 multimodal GNN.
# All three configurations come from ONE train_gnn.py --mode all run, so each
# modality's balanced accuracy is exactly the mean of its three per-class recalls.
# Recalls are pooled over the test folds, not averaged per fold.
import os
import re

import numpy as np
import matplotlib.pyplot as plt

CN, MCI, AD = "#0072B2", "#E69F00", "#D55E00"      # Okabe-Ito (CVD-safe)
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
CLASSES = [("CN", CN), ("MCI", MCI), ("AD", AD)]
MODES = ["IMAGING", "COGNITION", "FUSION"]
LOG = os.path.join(os.path.dirname(__file__), "..", "results", "rq1_gnn_main.log")

# Matches one modality block in the log: its balanced accuracy and 3x3 confusion matrix.
BLOCK = re.compile(
    r"=== (?P<mode>\w+) ===.*?balanced acc (?P<bal>[\d.]+).*?"
    r"\[\[\s*(\d+)\s+(\d+)\s+(\d+)\]\s*\n\s*\[\s*(\d+)\s+(\d+)\s+(\d+)\]"
    r"\s*\n\s*\[\s*(\d+)\s+(\d+)\s+(\d+)\]\]",
    re.S)


# Parse each modality's summed confusion matrix -> per-class recall (%).
def read_recalls(path):
    out = {}
    for m in BLOCK.finditer(open(path).read()):
        cm = np.array([int(x) for x in m.groups()[2:]]).reshape(3, 3)
        recall = cm.diagonal() / cm.sum(axis=1) * 100
        out[m.group("mode")] = (recall, float(m.group("bal")))
    missing = [k for k in MODES if k not in out]
    if missing:
        raise SystemExit(f"ERROR: {path} has no confusion matrix for {missing}")
    return out


def main():
    data = read_recalls(LOG)
    for mode in MODES:                       # the reconciliation this figure exists to keep
        recall, bal = data[mode]
        assert abs(recall.mean() / 100 - bal) < 0.005, f"{mode}: recalls do not average to {bal}"

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "figure.dpi": 200,
                         "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    x = np.arange(3)

    # One line per class, annotated at both ends so no legend is needed.
    for i, (name, colour) in enumerate(CLASSES):
        ys = [data[m][0][i] for m in MODES]
        ax.plot(x, ys, "-o", color=colour, lw=2.4, ms=8, mec="white", mew=1.4, zorder=3)
        ax.annotate(f"{ys[0]:.0f}%", (x[0], ys[0]), xytext=(-10, 0), textcoords="offset points",
                    ha="right", va="center", color=colour, fontsize=10, fontweight="bold")
        ax.annotate(f"{name}  {ys[-1]:.0f}%", (x[-1], ys[-1]), xytext=(12, 0),
                    textcoords="offset points", ha="left", va="center", color=colour,
                    fontsize=11, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(["Imaging", "Cognition", "Fusion"])
    ax.set_xlim(-0.45, 2.55); ax.set_ylim(0, 100)
    ax.set_ylabel("per-class recall (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    out = os.path.join(os.path.dirname(__file__), "..", "figures", "fig5_2b_slope.png")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)
    for mode in MODES:
        recall, bal = data[mode]
        print(f"  {mode:10s} CN {recall[0]:5.1f}  MCI {recall[1]:5.1f}  AD {recall[2]:5.1f}"
              f"   -> bal acc {recall.mean()/100:.3f} (log: {bal:.3f})")


if __name__ == "__main__":
    main()
