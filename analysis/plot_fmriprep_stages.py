# Figure 3.2: fMRIPrep preprocessing as a five-panel filmstrip -- raw scan, motion
# correction, brain extraction, MNI normalisation, denoised output. The motion trace
# and brain masks are computed from real data; no ADNI ID appears in the figure.
import argparse
import os

import numpy as np
import nibabel as nib
import scipy.ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = "#1b2735"
MUTED = "#6b7280"
BLUE = "#3f6fa3"
SLATE = "#54657a"
GREEN = "#2f8f6b"
AMBER = "#d98a2b"
CARD = "#ffffff"
CARDEDGE = "#dbe1e8"
BGTINT = "#ffffff"   # was #e9eef4; white so the figure sits on the page, not on a tinted panel
MONO = "monospace"


# Load a volume in canonical (RAS) orientation.
def load3d(path):
    img = nib.as_closest_canonical(nib.load(path))
    d = img.get_fdata()
    return d


def axial(d, frac=0.60):
    # a superior axial slice (skull forms a clean ring around brain, so a
    # skull-strip is visually obvious) rather than the mid orbital plane
    if d.ndim == 4:
        d = d[..., 0]
    nz = np.where(d.sum(axis=(0, 1)) > 0)[0]
    z = int(nz.min() + frac * (nz.max() - nz.min()))
    sl = np.rot90(d[:, :, z])
    lo, hi = np.percentile(sl[sl > 0], (1, 99))
    return np.clip((sl - lo) / (hi - lo + 1e-6), 0, 1)


# Keep only the largest connected component of a binary mask.
def _largest(m):
    lab, n = ndi.label(m)
    if n:
        m = lab == (1 + int(np.argmax(ndi.sum(np.ones_like(lab), lab, range(1, n + 1)))))
    return m


# Rough brain mask for the display panels only -- not the analysis mask.
def brain_mask(sl):
    # in T1 the bone is dark, so a threshold disconnects the central brain from
    # the outer scalp ring; keep the component that fills the image centre.
    m = ndi.binary_opening(sl > 0.16, iterations=1)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    H, W = sl.shape
    box = np.zeros_like(m, bool)
    box[int(H * 0.30):int(H * 0.70), int(W * 0.30):int(W * 0.70)] = True
    scores = [np.sum((lab == l) & box) for l in range(1, n + 1)]
    m = lab == (1 + int(np.argmax(scores)))
    m = ndi.binary_closing(m, iterations=2)
    return ndi.binary_fill_holes(m)


# Stand-in for framewise displacement: mean absolute change between volumes.
def fd_trace(path):
    d = nib.load(path).get_fdata()
    return np.abs(np.diff(d, axis=3)).mean(axis=(0, 1, 2))


# ---------- drawing helpers ----------
# Stacked translucent rectangles, to fake a drop shadow under a card.
def soft_shadow(bg, x, y, w, h):
    for i, a in enumerate([0.05, 0.05, 0.06]):
        o = 0.004 + i * 0.003
        bg.add_patch(FancyBboxPatch((x + o, y - o), w, h,
                     boxstyle="round,pad=0,rounding_size=0.02",
                     fc="#334155", ec="none", alpha=a, zorder=0))


# One numbered stage card with its coloured header bar.
def panel(bg, x, y, w, h, num, name, colour):
    soft_shadow(bg, x, y, w, h)
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02",
                 fc=CARD, ec=CARDEDGE, lw=1.2, zorder=1))
    ch = 0.086
    bg.add_patch(FancyBboxPatch((x, y + h - ch), w, ch,
                 boxstyle="round,pad=0,rounding_size=0.02", fc=colour, ec=colour, lw=0, zorder=2))
    bg.add_patch(plt.Rectangle((x, y + h - ch), w, ch * 0.5, fc=colour, ec="none", zorder=2))
    bg.text(x + 0.014, y + h - ch / 2, str(num), color="white", fontsize=11,
            fontweight="bold", va="center", ha="left", zorder=3, family=MONO)
    bg.text(x + 0.036, y + h - ch / 2, name, color="white", fontsize=8.9,
            fontweight="bold", va="center", ha="left", zorder=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", default="bids/sub-XXXXXXXXX/anat/sub-XXXXXXXXX_T1w.nii.gz")
    ap.add_argument("--bold", default="bids/sub-XXXXXXXXX/func/sub-XXXXXXXXX_task-rest_bold.nii.gz")
    ap.add_argument("--out", default="figures/fig3_2_fmriprep_stages.pdf")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["DejaVu Serif", "Times New Roman", "Times"]})

    # Everything shown is derived from one subject's real T1 and BOLD.
    t1 = axial(load3d(args.t1))
    mask = brain_mask(t1)
    stripped = t1 * mask
    bold = axial(load3d(args.bold))
    boldm = bold * brain_mask(bold)
    fd = fd_trace(args.bold)
    fd = (fd - fd.min()) / (fd.max() - fd.min() + 1e-9)

    fig = plt.figure(figsize=(13.6, 3.05))
    fig.patch.set_facecolor(BGTINT)
    bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off")
    bg.set_facecolor(BGTINT); bg.set_xlim(0, 1); bg.set_ylim(0, 1)

    # five panels
    n = 5
    x0, cw = 0.020, 0.172
    gap = (0.978 - x0 - n * cw) / (n - 1)
    step = cw + gap
    py, ph = 0.055, 0.775          # 0.775*3.05 = 2.36in ~= card width
    xs = [x0 + i * step for i in range(n)]
    heads = [(1, "Raw scan", SLATE), (2, "Motion correction", BLUE),
             (3, "Brain extraction", BLUE), (4, "MNI normalisation", BLUE),
             (5, "Denoised output", GREEN)]
    caps = ["T1w + rs-fMRI\nnative space",
            "realign volumes\n(MCFLIRT)",
            "remove skull\n+ bias field",
            "warp to MNI152\n(2 mm) template",
            "confound-regressed\nBOLD in MNI"]
    for x, (num, name, col) in zip(xs, heads):
        panel(bg, x, py, cw, ph, num, name, col)

    # image / plot area inside each panel
    iy, ih = 0.295, 0.44
    iw = 0.118
    def irect(x):
        return [x + (cw - iw) / 2, iy, iw, ih]

    # Draw a slice inside a panel; the crosshair and grid stand for MNI alignment.
    def show(x, sl, cross=False, grid=False):
        ax = fig.add_axes(irect(x)); ax.imshow(sl, cmap="gray", aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#c3ccd6"); s.set_linewidth(1)
        if grid:
            for g in np.linspace(0, sl.shape[1], 6)[1:-1]:
                ax.axvline(g, color=GREEN, lw=0.5, alpha=0.5)
            for g in np.linspace(0, sl.shape[0], 6)[1:-1]:
                ax.axhline(g, color=GREEN, lw=0.5, alpha=0.5)
        if cross:
            ax.axhline(sl.shape[0] / 2, color=GREEN, lw=1)
            ax.axvline(sl.shape[1] / 2, color=GREEN, lw=1)
        return ax

    # 1 raw
    show(xs[0], t1)
    # 2 motion trace
    # Panel 2 shows the motion trace instead of a slice; high-motion volumes flagged.
    axm = fig.add_axes(irect(xs[1]))
    xt = np.arange(len(fd))
    axm.plot(xt, fd, color=BLUE, lw=1.1)
    hi = fd > 0.62
    axm.scatter(xt[hi], fd[hi], s=10, color=AMBER, zorder=3)
    axm.set_ylim(-0.05, 1.1); axm.set_xlim(0, len(fd))
    axm.set_xticks([]); axm.set_yticks([])
    axm.set_ylabel("motion", fontsize=7.5, color=MUTED)
    axm.set_xlabel("time (140 vols)", fontsize=7.5, color=MUTED)
    for s in ("top", "right"):
        axm.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        axm.spines[s].set_color("#c3ccd6")
    # 3 stripped
    show(xs[2], stripped)
    # 4 MNI
    show(xs[3], stripped, cross=True, grid=True)
    # 5 output (functional, in MNI)
    show(xs[4], boldm, cross=True)

    # captions
    for x, cap in zip(xs, caps):
        bg.text(x + cw / 2, py + 0.115, cap, ha="center", va="center",
                fontsize=8.2, color=INK, family=MONO)

    # arrows between panels
    ay = py + ph / 2
    for i in range(n - 1):
        xa = xs[i] + cw + 0.004
        xb = xs[i + 1] - 0.004
        col = GREEN if i == n - 2 else SLATE
        bg.add_patch(FancyArrowPatch((xa, ay), (xb, ay), arrowstyle="-|>",
                     mutation_scale=15, lw=2, color=col, zorder=5))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(args.out.replace(".png", ".pdf"), bbox_inches="tight", facecolor=fig.get_facecolor())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
