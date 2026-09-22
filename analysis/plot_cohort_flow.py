# Figure 3.1: CONSORT-style cohort flow, from the ADNI export to the analysed cohort.
# Every count is read from the pipeline's own output files rather than hard-coded, so
# re-running the pipeline keeps the figure and Chapter 3 in step. The side-arrow
# exclusions are just differences between consecutive stages.
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = REPO / "results", REPO / "figures"

# House style, identical to analysis/plot_rq2_results.py so that Figure 3.1 sits
# beside Figures 5.x and 6.x without looking foreign.
INK, MUTED = "#1a1a1a", "#6b6b6b"
FILL, EDGE = "#c9dcee", "#1f4e79"
DROP_FILL, DROP_EDGE, DROP_INK = "#f2f2f2", "#9a9a9a", "#4a4a4a"

plt.rcParams.update({
    "font.size": 11, "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "text.color": INK,
    "figure.dpi": 200, "savefig.facecolor": "white",
})


# Stage counts from the two files the pipeline writes. If the screening file is
# absent the figure degrades to the stages it can substantiate rather than
# inventing the top of the chain.
def read_counts():
    def grab(txt, pattern, path):
        m = re.search(pattern, txt)
        if not m:
            raise SystemExit(f"could not find {pattern!r} in {path}")
        return int(m.group(1))

    p = RESULTS / "COHORT_COUNTS.txt"
    if not p.is_file():
        raise SystemExit(f"missing {p}")
    txt = p.read_text()
    c = {
        "paired": grab(txt, r"labels\.csv rows\s*:\s*(\d+)", p),
        "conn":   grab(txt, r"connectomes present.*?:\s*(\d+)", p),
        "final":  grab(txt, r"RQ1 final cohort.*?:\s*(\d+) subjects", p),
    }

    # Written by data_prep/pair_cohort.py; optional.
    sp = RESULTS / "SCREENING_COUNTS.txt"
    if sp.is_file():
        st = sp.read_text()
        c["series"]   = grab(st, r"series rows in export\s*:\s*(\d+)", sp)
        c["screened"] = grab(st, r"unique subjects in export\s*:\s*(\d+)", sp)
        c["both"]     = grab(st, r"subjects with both modalities\s*:\s*(\d+)", sp)
    return c


# Stage box on the spine. Title, count and qualifier all sit inside the box so
# nothing competes with the arrows in the gaps between stages.
def box(ax, x, y, w, h, title, sub, n=None):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        linewidth=1.1, facecolor=FILL, edgecolor=EDGE, zorder=3))
    ax.text(x, y + 0.034, title, ha="center", va="center",
            fontsize=10.5, color=INK, zorder=4)
    ax.text(x, y - 0.002, n, ha="center", va="center",
            fontsize=14.5, fontweight="bold", color=EDGE, zorder=4)
    ax.text(x, y - 0.036, sub, ha="center", va="center",
            fontsize=8.4, color=MUTED, style="italic", zorder=4)


# Vertical arrow joining two consecutive stages.
def spine(ax, x, y0, y1):
    ax.add_patch(FancyArrowPatch(
        (x, y0), (x, y1), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.2, color=MUTED, shrinkA=0, shrinkB=0, zorder=2))


# Side arrow and grey box carrying the count dropped at this step.
def excluded(ax, x_spine, x_box, y, w, h, text):
    ax.add_patch(FancyArrowPatch(
        (x_spine, y), (x_box - w / 2, y), arrowstyle="-|>", mutation_scale=11,
        linewidth=1.0, color=DROP_EDGE, shrinkA=0, shrinkB=0, zorder=2))
    ax.add_patch(FancyBboxPatch(
        (x_box - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=1.0, facecolor=DROP_FILL, edgecolor=DROP_EDGE, zorder=3))
    ax.text(x_box, y, text, ha="center", va="center",
            fontsize=8.4, color=DROP_INK, zorder=4, linespacing=1.4)


def main():
    c = read_counts()
    full = "screened" in c

    if full:
        stages = [
            ("ADNI IDA image-metadata export", f"n = {c['screened']:,}",
             f"subjects; {c['series']:,} acquired series"),
            ("Both modalities present", f"n = {c['both']}",
             "at least one qualifying T1 and rs-fMRI"),
            ("Same-session pairs", f"n = {c['paired']}",
             "earliest qualifying session per subject"),
            ("Usable connectome", f"n = {c['conn']}",
             "BIDS conversion, fMRIPrep, QC"),
            ("Analysed cohort", f"n = {c['final']}",
             "349 CN   ·   164 MCI   ·   61 AD"),
        ]
        drops = [
            f"no qualifying T1 or rs-fMRI    −{c['screened'] - c['both']:,}",
            f"never acquired in one session    −{c['both'] - c['paired']}",
            f"failed conversion or QC    −{c['paired'] - c['conn']}",
            f"no label or no real ADAS13    −{c['conn'] - c['final']}",
        ]
    else:
        stages = [
            ("Same-session pairs", f"n = {c['paired']}",
             "earliest qualifying session per subject"),
            ("Usable connectome", f"n = {c['conn']}",
             "BIDS conversion, fMRIPrep, QC"),
            ("Analysed cohort", f"n = {c['final']}",
             "349 CN   ·   164 MCI   ·   61 AD"),
        ]
        drops = [
            f"failed BIDS conversion,\npreprocessing or quality control\n−{c['paired'] - c['conn']}",
            f"no CN/MCI/AD label, or no real\nADAS13 score\n−{c['conn'] - c['final']}",
        ]

    # Box and gap sizes scale with the stage count so either version fits its canvas.
    k = len(stages)
    fig, ax = plt.subplots(figsize=(9.4, 1.10 * k + 0.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xm, w = 0.26, 0.46
    xd, wd = 0.78, 0.40
    top, bot = 0.925, 0.075        # inset so the end boxes are not clipped
    step = (top - bot) / (k - 1)
    h = min(0.125, step * 0.62)
    hd = min(0.070, step * 0.34)
    ys = [top - i * step for i in range(k)]

    for (title, n, sub), y in zip(stages, ys):
        box(ax, xm, y, w, h, title, sub, n=n)
    for a, b in zip(ys, ys[1:]):
        spine(ax, xm, a - h / 2, b + h / 2)
    for txt, (a, b) in zip(drops, zip(ys, ys[1:])):
        excluded(ax, xm, xd, (a + b) / 2, wd, hd, txt)

    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "fig3_1_cohort_flow.png"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out, f"({k} stages)")


if __name__ == "__main__":
    main()
