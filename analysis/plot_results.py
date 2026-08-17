import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

IMAGING, COGNITION, FUSION = "#0072B2", "#E69F00", "#009E73"   # Okabe-Ito (CVD-safe)
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"

plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans",
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.dpi": 200,
})


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def rq1(path):
    models = ["Imaging", "Cognition", "Fusion"]
    vals = [0.531, 0.700, 0.717]
    colors = [IMAGING, COGNITION, FUSION]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    bars = ax.bar(models, vals, color=colors, width=0.6, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                ha="center", va="bottom", fontweight="bold", color=INK)
    ax.axhline(0.333, ls="--", lw=1.2, color=MUTED, zorder=2)
    ax.text(2.48, 0.343, "chance (0.33)", ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.set_ylim(0, 0.82)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("RQ1 — Diagnosis (CN / MCI / AD), n = 574", fontweight="bold", pad=12)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


def rq2(path):
    fu = [12, 24, 36, 48]
    n = [65, 36, 25, 18]
    imaging = [0.464, 0.495, 0.493, 0.467]
    cognition = [0.696, 0.834, 0.890, 0.672]
    fusion = [0.709, 0.811, 0.914, 0.709]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    for y, c, lab in [(imaging, IMAGING, "Imaging"),
                      (cognition, COGNITION, "Cognition"),
                      (fusion, FUSION, "Fusion")]:
        ax.plot(fu, y, "-o", color=c, lw=2, ms=7, label=lab, zorder=3)
    for y, c in [(cognition, COGNITION), (fusion, FUSION)]:   # label the informative series
        for x, v in zip(fu, y):
            ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8.5, color=c, fontweight="bold")
    ax.axhline(0.5, ls="--", lw=1.2, color=MUTED, zorder=2)
    ax.text(48, 0.508, "chance (AUC 0.5)", ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.set_xticks(fu)
    ax.set_xticklabels([f"{m}\n(n={k})" for m, k in zip(fu, n)])
    ax.set_ylim(0.42, 0.96)
    ax.set_xlabel("Minimum follow-up required (months)")
    ax.set_ylabel("AUC")
    ax.set_title("RQ2 — MCI → AD conversion", fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.0))
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


def combined(path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    # left: RQ1
    models, vals, colors = ["Imaging", "Cognition", "Fusion"], [0.531, 0.700, 0.717], [IMAGING, COGNITION, FUSION]
    bars = a1.bar(models, vals, color=colors, width=0.6, zorder=3)
    for b, v in zip(bars, vals):
        a1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontweight="bold")
    a1.axhline(0.333, ls="--", lw=1.2, color=MUTED); a1.set_ylim(0, 0.82)
    a1.yaxis.set_major_locator(MultipleLocator(0.2))
    a1.set_ylabel("Balanced accuracy"); a1.set_title("RQ1 — Diagnosis (n=574)", fontweight="bold")
    _clean(a1)
    # right: RQ2
    fu, imaging = [12, 24, 36, 48], [0.464, 0.495, 0.493, 0.467]
    cognition, fusion = [0.696, 0.834, 0.890, 0.672], [0.709, 0.811, 0.914, 0.709]
    for y, c, lab in [(imaging, IMAGING, "Imaging"), (cognition, COGNITION, "Cognition"), (fusion, FUSION, "Fusion")]:
        a2.plot(fu, y, "-o", color=c, lw=2, ms=7, label=lab, zorder=3)
    a2.axhline(0.5, ls="--", lw=1.2, color=MUTED)
    a2.set_xticks(fu); a2.set_ylim(0.42, 0.96)
    a2.set_xlabel("Minimum follow-up (months)"); a2.set_ylabel("AUC")
    a2.set_title("RQ2 — MCI → AD conversion", fontweight="bold")
    a2.legend(frameon=False, ncol=3, loc="upper left")
    _clean(a2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(__file__), "..", "figures")
    os.makedirs(out, exist_ok=True)
    rq1(os.path.join(out, "rq1_diagnosis.png"))
    rq2(os.path.join(out, "rq2_conversion.png"))
    combined(os.path.join(out, "results_combined.png"))
