# Chapter 6 figures for MCI-to-AD conversion (RQ2): cohort composition, the AUC
# forest plot, and the twelve imaging-only estimates as one distribution.
# Every number is parsed from the run logs, never hard-coded. Confidence intervals
# are Hanley-McNeil on the count of UNIQUE subjects, not on pooled predictions --
# subjects recur across splits, so pooled counts would understate the interval.
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

REPO = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = REPO / "results", REPO / "figures"

WINDOWS = (12, 24, 36, 48)
ARMS = ("imaging", "cognition", "fusion")

INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#dcdcdc"
FILL, EDGE = "#c9dcee", "#1f4e79"
ARM_COLOR = {"imaging": "#5b7fa6", "cognition": "#c8791f", "fusion": "#1f4e79"}
BAND = "#eceff3"   # AUCs this design could not separate from chance
MODEL_COLOR = {"GNN": "#1f4e79", "LR": "#5b7fa6", "CCA": "#c8791f"}

plt.rcParams.update({
    "font.size": 11, "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.dpi": 200, "savefig.facecolor": "white",
})


# ---------------------------------------------------------------- parsing ---

# Read a results log, failing with a usable message if the run has not happened.
def _read(name):
    p = RESULTS / name
    if not p.is_file():
        raise SystemExit(f"missing {p} - run the RQ2 experiments first")
    return p.read_text()


# -> (n, n_stable, n_conv, folds, {arm: (auc, bal, sens, spec)}) for one window.
def parse_gnn(window):
    txt = _read(f"rq2_gnn_{window}mo.log")
    head = re.search(r"(\d+) subjects \| stable/converter = \[(\d+), (\d+)\]"
                     r" \| (\d+) x", txt)
    if not head:
        raise SystemExit(f"cannot parse header of rq2_gnn_{window}mo.log")
    n, ns, nc, folds = (int(g) for g in head.groups())
    rows = {}
    for arm in ARMS:
        m = re.search(rf"^{arm}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
                      txt, re.M)
        if m:
            rows[arm] = tuple(float(x) for x in m.groups())
    return n, ns, nc, folds, rows


# Pooled AUC for one linear model; `kind` is "lr" or "cca".
def parse_linear(window, kind):
    txt = _read(f"rq2_{kind}_{window}mo.log")
    m = re.search(r"pooled AUC ([\d.]+)", txt)
    if not m:
        raise SystemExit(f"cannot parse AUC from rq2_{kind}_{window}mo.log")
    return float(m.group(1))


# Every window's numbers, keyed by follow-up length in months.
def load():
    data = {}
    for w in WINDOWS:
        n, ns, nc, folds, rows = parse_gnn(w)
        data[w] = dict(n=n, stable=ns, conv=nc, folds=folds, arms=rows,
                       LR=parse_linear(w, "lr"), CCA=parse_linear(w, "cca"))
    return data


# ------------------------------------------------------------- statistics ---

# Hanley-McNeil standard error of an AUC.
def hanley_se(auc, npos, nneg):
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    return math.sqrt((auc * (1 - auc)
                      + (npos - 1) * (q1 - auc ** 2)
                      + (nneg - 1) * (q2 - auc ** 2)) / (npos * nneg))


# 95% confidence interval, clipped to [0, 1].
def ci95(auc, npos, nneg):
    se = hanley_se(auc, npos, nneg)
    return max(0.0, auc - 1.96 * se), min(1.0, auc + 1.96 * se)


# Smallest AUC whose 95% interval would exclude 0.5 -- anything below it is
# unresolvable at this sample size.
def detection_floor(npos, nneg):
    a = 0.500
    while a < 0.999:
        if (a - 0.5) / hanley_se(a, npos, nneg) >= 1.96:
            return a
        a += 0.001
    return float("nan")


# ----------------------------------------------------------------- shared ---

# Deliberately a no-op: titles live in the LaTeX caption, not inside the image.
# The call sites are kept so each figure still documents what it shows.
def titled(fig, title, subtitle):
    return


# The AUC = 0.5 reference line.
def chance_line(ax, y0, y1):
    ax.axvline(0.5, ls="--", lw=1.3, color=MUTED, zorder=1)
    ax.text(0.5, y1, "  chance", fontsize=9.5, color=MUTED,
            va="top", ha="left")


# Drop the boxed frame and keep a light vertical grid.
def strip(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figures ---

# Imaging-only conversion AUC with 95% CIs, every model family x every window.
# Rows are grouped by window because the detection band is a property of that
# window's sample size.
def fig_forest(data, path):
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    models = ("GNN", "LR", "CCA")
    ticks, labels, y = [], [], 0.0
    for w in reversed(WINDOWS):
        d = data[w]
        # AUCs indistinguishable from chance at this window's sample size.
        # Symmetric about 0.5: an estimate inside it is unresolvable either way.
        floor = detection_floor(d["conv"], d["stable"])
        ax.add_patch(Rectangle((1 - floor, y - 0.55), 2 * floor - 1, 3.1,
                               facecolor=BAND, edgecolor="none", zorder=0))
        for name in reversed(models):
            auc = d["arms"]["imaging"][0] if name == "GNN" else d[name]
            lo, hi = ci95(auc, d["conv"], d["stable"])
            c = MODEL_COLOR[name]
            ax.plot([lo, hi], [y, y], color=c, lw=2.0, solid_capstyle="butt", zorder=3)
            for x in (lo, hi):
                ax.plot([x, x], [y - 0.14, y + 0.14], color=c, lw=1.6, zorder=3)
            ax.plot([auc], [y], "o", color=c, ms=8.0, zorder=4,
                    markeredgecolor="white", markeredgewidth=1.0)
            ax.text(hi + 0.012, y, f"{auc:.3f}", va="center", fontsize=9.2, color=INK)
            # CCA picks its imaging directions using training-fold cognition, so it
            # is imaging-only at test but not imaging-only end to end. Table 6.1
            # carried that split in its column headers; keep it on the row label.
            ticks.append(y)
            labels.append("CCA (cog-guided)" if name == "CCA" else name)
            y += 1.0
        ax.text(-0.20, y - 2.0, f"{w} mo\nn = {d['n']}", fontsize=10, color=INK,
                ha="center", va="center", fontweight="bold",
                transform=ax.get_yaxis_transform())
        y += 0.7
    top_floor = detection_floor(data[12]["conv"], data[12]["stable"])  # 12 mo is topmost
    ax.annotate("not separable from chance\nat this sample size",
                xy=(top_floor, y - 1.45), xytext=(top_floor + 0.06, y - 0.45),
                fontsize=9, color=MUTED, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9,
                                connectionstyle="arc3,rad=0.25"))
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=10, color=INK)
    ax.set_ylim(-0.8, y - 0.4)
    ax.set_xlim(0.12, 1.02)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("ROC-AUC (95% confidence interval)")
    chance_line(ax, -0.8, y - 0.4)
    strip(ax)
    titled(fig, "Can conversion be predicted from the baseline scan?",
           "Conversion AUC for three model families, all imaging-only at test. "
           "Every estimate falls inside the band this design could not resolve.")
    fig.subplots_adjust(left=0.20, right=0.975, top=0.94, bottom=0.13)
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


# The twelve imaging-only estimates, ordered, as one distribution.
def fig_imaging(data, path):
    est = []
    for w in WINDOWS:
        d = data[w]
        est.append(("GNN", w, d["arms"]["imaging"][0], d["conv"], d["stable"]))
        est.append(("LR", w, d["LR"], d["conv"], d["stable"]))
        est.append(("CCA", w, d["CCA"], d["conv"], d["stable"]))
    est.sort(key=lambda r: r[2])
    mean = sum(r[2] for r in est) / len(est)

    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    for y, (model, w, auc, npos, nneg) in enumerate(est):
        lo, hi = ci95(auc, npos, nneg)
        c = MODEL_COLOR[model]
        ax.plot([lo, hi], [y, y], color=c, lw=1.8, alpha=0.85, zorder=3)
        for x in (lo, hi):
            ax.plot([x, x], [y - 0.15, y + 0.15], color=c, lw=1.4, zorder=3)
        ax.plot([auc], [y], "o", color=c, ms=7.5, zorder=4,
                markeredgecolor="white", markeredgewidth=0.9)
        ax.text(0.115, y, f"{model}, {w} mo", ha="right", va="center",
                fontsize=9.5, color=INK)
    # the mean sits almost on top of the chance line, so label it below the rows
    # rather than beside it, where it would collide with the "chance" annotation
    ax.axvline(mean, color=EDGE, lw=1.4, ls=":", zorder=2)
    ax.text(mean - 0.012, -0.75, f"mean {mean:.3f}", fontsize=10,
            color=EDGE, va="center", ha="right", fontweight="bold")
    ax.set_yticks([]); ax.set_ylim(-1.0, len(est) + 0.3)
    ax.set_xlim(0.12, 1.02)
    ax.set_xlabel("Imaging-only ROC-AUC (95% confidence interval)")
    chance_line(ax, -1.0, len(est) + 0.3)
    strip(ax)
    ax.legend(handles=[Patch(facecolor=MODEL_COLOR[m], label=m)
                       for m in ("GNN", "LR", "CCA")],
              loc="lower right", frameon=False, fontsize=10)
    titled(fig, "Twelve estimates of one quantity",
           "Imaging-only conversion prediction across three model families and "
           "four follow-up windows. Every\ninterval contains 0.5; the spread is "
           "what sampling variation looks like at these cohort sizes.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


# Why the sweep is not a controlled comparison: a longer follow-up requirement
# discards stable subjects but never converters, so the class balance shifts.
def fig_cohort(data, path):
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    x = range(len(WINDOWS))
    stable = [data[w]["stable"] for w in WINDOWS]
    conv = [data[w]["conv"] for w in WINDOWS]
    ax.bar(x, stable, 0.58, color=FILL, edgecolor=EDGE, lw=1.1,
           label="stable (sMCI)", zorder=3)
    ax.bar(x, conv, 0.58, bottom=stable, color=EDGE, edgecolor=EDGE, lw=1.1,
           label="converter (pMCI)", zorder=3)
    for i, w in enumerate(WINDOWS):
        n, s, c = data[w]["n"], stable[i], conv[i]
        if s:
            ax.text(i, s / 2, str(s), ha="center", va="center",
                    fontsize=11, color=INK)
        ax.text(i, s + c / 2, str(c), ha="center", va="center",
                fontsize=11, color="white", fontweight="bold")
        ax.text(i, n + 1.6, f"n = {n}\n{100 * c / n:.0f}% converter",
                ha="center", va="bottom", fontsize=9.5, color=MUTED)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{w} months" for w in WINDOWS], fontsize=10.5, color=INK)
    ax.set_ylabel("Subjects")
    ax.set_ylim(0, max(data[w]["n"] for w in WINDOWS) + 12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    titled(fig, "The follow-up sweep is not a controlled comparison",
           "Requiring longer follow-up discards stable subjects but never "
           "converters, so the cohort shrinks and its\nclass balance inverts. "
           "Performance across windows cannot be read as an effect of horizon.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


# The same numbers as the figures, printed for the write-up.
def summary(data):
    print("\nwindow   n  sMCI  pMCI  %conv   floor   imaging  cognition  fusion")
    for w in WINDOWS:
        d = data[w]
        a = d["arms"]
        print(f"{w:>4}mo {d['n']:>4} {d['stable']:>5} {d['conv']:>5}"
              f" {100*d['conv']/d['n']:>6.0f}%"
              f"  {detection_floor(d['conv'], d['stable']):.3f}"
              f"   {a['imaging'][0]:.3f}     {a['cognition'][0]:.3f}"
              f"    {a['fusion'][0]:.3f}")
    folds = {data[w]["folds"] for w in WINDOWS}
    print(f"\nsplits per window: {sorted(folds)}")


def main():
    FIGURES.mkdir(exist_ok=True)
    data = load()
    fig_cohort(data, FIGURES / "fig6_1_cohort.png")
    fig_forest(data, FIGURES / "fig6_2_forest.png")
    fig_imaging(data, FIGURES / "fig6_3_imaging.png")
    summary(data)


if __name__ == "__main__":
    main()
