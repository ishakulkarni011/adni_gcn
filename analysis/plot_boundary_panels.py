import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STABLE, CONVERT = "#0072B2", "#D55E00"
INK, MUTED = "#222222", "#666666"


def panel(ax, df, title):
    rng = np.random.default_rng(0)
    df = df.copy()
    df["yj"] = df["true"] + rng.uniform(-0.26, 0.26, len(df))
    acc = (((df["distance_to_boundary"] > 0) == (df["true"] == 1)).mean())
    ax.axvspan(-0.5, 0, color=STABLE, alpha=0.05)
    ax.axvspan(0, 0.5, color=CONVERT, alpha=0.05)
    ax.axvline(0, color=MUTED, lw=1.3, ls="--", zorder=2)
    for cls, col, lab in [(0, STABLE, "Stable (sMCI)"), (1, CONVERT, "Converter (pMCI)")]:
        s = df[df["true"] == cls]
        ax.scatter(s["distance_to_boundary"], s["yj"], s=38, color=col, alpha=0.8,
                   edgecolor="white", linewidth=0.6, label=lab, zorder=3)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true\nStable", "true\nConverter"])
    ax.set_ylim(-0.6, 1.5); ax.set_xlim(-0.52, 0.52)
    ax.set_title(f"{title}   (acc {acc:.0%})", fontweight="bold", fontsize=12)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="preds")
    ap.add_argument("--out", default="adni_gcn/figures/distance_to_boundary_24mo.png")
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "figure.dpi": 200,
                         "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True)
    for ax, mode in zip(axes, ["imaging", "cognition", "fusion"]):
        panel(ax, pd.read_csv(f"{args.dir}/{mode}_predictions.csv"), mode.capitalize())
    axes[0].legend(frameon=False, loc="lower right", ncol=2, fontsize=9)
    axes[-1].set_xlabel("Distance to decision boundary  "
                        "(← predicted stable   |   predicted converter →)")
    fig.suptitle("RQ2 · MCI→AD conversion (24-month cohort) — per-subject decision margin",
                 fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
