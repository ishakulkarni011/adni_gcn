# RQ1 figures 5.1, 5.3 and 5.4 as boxes plus jittered points, read from the
# per-split dump (results/rq1_splits.csv). Every observation is drawn, not just the
# summary, so the reader sees the spread each box is built from.
import argparse
import collections
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FILL = "#c6d9ec"
EDGE = "#1f3b57"
POINT = "#4a7fb5"
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d8d8d8"
CHANCE = "#9a9a9a"

CHANCE_3CLASS = 1.0 / 3.0

# Display names. PCA(20)->LR is the same estimator train_logreg already reports,
# so only one of the two duplicate rows is carried into the ablation figure.
MODALITY = [("GNN imaging", "Imaging"),
            ("GNN cognition", "Cognition"),
            ("GNN fusion", "Fusion")]

ABLATION = [("CCA (one-vs-rest)", "CCA\n(cognition-guided)"),
            ("Softmax LR imaging", "PCA\n(20 components)"),
            ("GNN imaging", "Baseline GNN\n(114 regions)"),
            ("sparse imaging", "Sparser edges\n(10%)"),
            ("metrics imaging", "Graph-metric\nnode features"),
            ("Network-summary (softmax)", "Network-summary\nfeatures"),
            ("subcortical imaging", "Subcortical\nregions only")]

MODELS = {
    "Imaging": [("GNN imaging", "GNN"),
                ("Softmax LR imaging", "Softmax\nLR"),
                ("One-vs-rest LR imaging", "OvR\nLR"),
                ("CCA (softmax)", "CCA\nsoftmax"),
                ("CCA (one-vs-rest)", "CCA\nOvR")],
    "Cognition": [("GNN cognition", "GNN"),
                  ("Softmax LR cognition", "Softmax\nLR"),
                  ("One-vs-rest LR cognition", "OvR\nLR")],
    "Fusion": [("GNN fusion", "GNN"),
               ("Softmax LR fusion", "Softmax\nLR"),
               ("One-vs-rest LR fusion", "OvR\nLR")],
}


# House style shared by all figures in this script.
def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 10,
    })


# model -> array of per-split balanced accuracies.
def load(path):
    out = collections.defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            out[r["model"]].append(float(r["value"]))
    return {k: np.array(v) for k, v in out.items()}


# One box per model, with the raw split values jittered on top and the
# mean +/- sd printed under each tick label.
def boxes(ax, labels, series, ylabel=None, ylim=None, chance=None, seed=0):
    bp = ax.boxplot(series, widths=0.55, patch_artist=True, showfliers=True,
                    medianprops=dict(color=EDGE, linewidth=2.0),
                    boxprops=dict(facecolor=FILL, edgecolor=EDGE, linewidth=1.0),
                    whiskerprops=dict(color=EDGE, linewidth=1.0),
                    capprops=dict(color=EDGE, linewidth=1.0),
                    flierprops=dict(marker="o", markersize=4, markerfacecolor="none",
                                    markeredgecolor=EDGE))
    rng = np.random.default_rng(seed)   # fixed jitter, so the figure is reproducible
    for i, v in enumerate(series, start=1):
        ax.plot(rng.normal(i, 0.055, len(v)), v, "o", markersize=4.2,
                color=POINT, alpha=0.75, markeredgewidth=0, zorder=3)

    if chance is not None:
        ax.axhline(chance, linestyle="--", linewidth=1.0, color=CHANCE, zorder=1)
        ax.annotate("chance", xy=(len(series) + 0.45, chance), xytext=(0, 4),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=8.5, color=CHANCE)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels([f"{l}\n{v.mean():.3f} $\\pm$ {v.std():.3f}"
                        for l, v in zip(labels, series)], fontsize=9.3, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=INK)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0.4, len(series) + 0.6)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=MUTED)


# Left-aligned title + subtitle above the axes.
def head(fig, title, subtitle, y=1.13, ys=1.045, x=0.012):
    fig.suptitle(title, fontsize=12.5, fontweight="bold", color=INK,
                 x=x, ha="left", y=y)
    fig.text(x, ys, subtitle, fontsize=9.5, color=MUTED, ha="left", va="bottom")


# Write both a PNG (for drafts) and a PDF (for the thesis).
def save(fig, outdir, name):
    p = os.path.join(outdir, name + ".png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    fig.savefig(p.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    return p


# Select the requested models from the dump, reporting any the run did not produce.
def pick(data, spec):
    missing = [k for k, _ in spec if k not in data]
    if missing:
        print(f"  ! not in dump, omitted: {', '.join(missing)}")
    return ([lab for k, lab in spec if k in data],
            [data[k] for k, _ in spec if k in data])


# Single-panel form of fig 5.4: the imaging facet on its own.
def fig_models_imaging(data, outdir, nlab):
    labels, series = pick(data, MODELS["Imaging"])
    allv = np.concatenate(series)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    boxes(ax, labels, series, "Balanced accuracy",
          ylim=(allv.min() - 0.02, allv.max() + 0.02))
    fig.tight_layout()
    head(fig, "Is the graph architecture justified?",
         f"Imaging only, {nlab} stratified 60/40 splits. The GNN matches the "
         "plain linear models; only the cognition-guided CCA pulls ahead.",
         y=1.11, ys=1.025, x=0.02)
    return save(fig, outdir, "fig5_4_models_imaging")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/rq1_splits.csv")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    style()
    data = load(args.csv)
    # Split counts should agree across models; if they do not, say "resampled".
    n = {len(v) for v in data.values()}
    nlab = str(next(iter(n))) if len(n) == 1 else "resampled"

    # fig 5.1 — modality
    labels, series = pick(data, MODALITY)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    boxes(ax, labels, series, "Balanced accuracy on the held-out split",
          chance=CHANCE_3CLASS)
    fig.tight_layout()
    head(fig, "Diagnosis by modality",
         f"Multimodal GNN, {nlab} stratified 60/40 splits", y=1.10, ys=1.02, x=0.02)
    print("wrote", save(fig, args.outdir, "fig5_1_modality"))

    # fig 5.3 — imaging-only ablation, sorted best first
    labels, series = pick(data, ABLATION)
    order = np.argsort([-s.mean() for s in series])   # best variant first
    labels = [labels[i] for i in order]; series = [series[i] for i in order]
    fig, ax = plt.subplots(figsize=(12.0, 4.6))
    boxes(ax, labels, series, "Balanced accuracy on the held-out split")
    fig.tight_layout()
    head(fig, "Imaging-only variants",
         f"{nlab} splits each; only CCA clears the baseline, and it uses cognition to do so",
         y=1.11, ys=1.025)
    print("wrote", save(fig, args.outdir, "fig5_3_ablation"))

    # fig 5.4 — model comparison, shared y so panels are comparable
    allv = np.concatenate([v for mod in MODELS for k, _ in MODELS[mod]
                           if k in data for v in [data[k]]])
    ylim = (allv.min() - 0.02, allv.max() + 0.02)
    mods = ["Imaging", "Cognition", "Fusion"]
    # Panel width tracks model count, so boxes stay the same size and the wider
    # imaging panel has room for its five labels.
    widths = [sum(1 for k, _ in MODELS[m] if k in data) for m in mods]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": widths})
    for ax, mod in zip(axes, mods):
        labels, series = pick(data, MODELS[mod])
        boxes(ax, labels, series,
              "Balanced accuracy" if mod == "Imaging" else None, ylim=ylim)
        ax.set_title(mod, fontsize=11, color=INK, pad=8, loc="left", x=0.0)
    fig.tight_layout()
    head(fig, "Is the graph architecture justified?",
         "Shared axis across panels. The GNN matches the linear models on imaging, "
         "trails on cognition, and leads on fusion.", y=1.12, ys=1.03)
    print("wrote", save(fig, args.outdir, "fig5_4_models"))

    # fig 5.4 (imaging only) — same panel, standalone
    print("wrote", fig_models_imaging(data, args.outdir, nlab))


if __name__ == "__main__":
    main()
