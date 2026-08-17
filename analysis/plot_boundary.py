import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STABLE, CONVERT = "#0072B2", "#D55E00"          # Okabe-Ito, CVD-safe
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="*_predictions.csv from train.py --save-preds")
    ap.add_argument("--title", default="MCI → AD conversion")
    ap.add_argument("--out", default="distance_to_boundary.png")
    args = ap.parse_args()

    df = pd.read_csv(args.preds)
    rng = np.random.default_rng(0)
    df["yj"] = df["true"] + rng.uniform(-0.28, 0.28, len(df))    # jitter within each class row
    correct = ((df["distance_to_boundary"] > 0) == (df["true"] == 1))
    acc = correct.mean()

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "figure.dpi": 200,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.axvspan(-0.5, 0, color=STABLE, alpha=0.05)
    ax.axvspan(0, 0.5, color=CONVERT, alpha=0.05)
    ax.axvline(0, color=MUTED, lw=1.4, ls="--", zorder=2)
    for cls, col, lab in [(0, STABLE, "Stable (sMCI)"), (1, CONVERT, "Converter (pMCI)")]:
        sub = df[df["true"] == cls]
        ax.scatter(sub["distance_to_boundary"], sub["yj"], s=42, color=col, alpha=0.8,
                   edgecolor="white", linewidth=0.6, label=lab, zorder=3)

    ax.set_yticks([0, 1]); ax.set_yticklabels(["true\nStable", "true\nConverter"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(-0.52, 0.52)
    ax.set_xlabel("Distance to decision boundary  (← predicted stable   |   predicted converter →)")
    ax.text(-0.25, 1.52, "predicted STABLE", ha="center", fontsize=9, color=STABLE, fontweight="bold")
    ax.text(0.25, 1.52, "predicted CONVERTER", ha="center", fontsize=9, color=CONVERT, fontweight="bold")
    ax.set_title(f"{args.title}  ·  per-subject decision margin  (accuracy {acc:.0%})",
                 fontweight="bold", pad=12)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)
    ax.legend(frameon=False, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}  |  {len(df)} subjects, {acc:.0%} on correct side of boundary")


if __name__ == "__main__":
    main()
