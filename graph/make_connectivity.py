import argparse
import glob
import os

import numpy as np


def find_bold(deriv: str, sub: str):
    pat = (f"{deriv}/sub-{sub}/func/"
           f"*task-rest*space-MNI152NLin2009cAsym*desc-preproc_bold.nii.gz")
    hits = sorted(glob.glob(pat))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deriv", required=True, help="fMRIPrep derivatives dir")
    ap.add_argument("--subject", required=True, help="label without sub-, e.g. 002S0413")
    ap.add_argument("--n-rois", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()

    from nilearn.datasets import fetch_atlas_schaefer_2018
    from nilearn.maskers import NiftiLabelsMasker
    from nilearn.connectome import ConnectivityMeasure
    from nilearn.interfaces.fmriprep import load_confounds_strategy

    os.makedirs(args.out, exist_ok=True)
    bold = find_bold(args.deriv, args.subject)
    if not bold:
        raise SystemExit(f"no preproc BOLD found for sub-{args.subject} under {args.deriv}")

    # Schaefer atlas (deterministic labels image), Yeo-7 networks, 2mm to match the BOLD.
    atlas = fetch_atlas_schaefer_2018(n_rois=args.n_rois, yeo_networks=7, resolution_mm=2)

    # Average voxels within each parcel, z-scoring each region's timeseries.
    masker = NiftiLabelsMasker(labels_img=atlas.maps, standardize="zscore_sample")

    # fMRIPrep confounds: motion + high-pass + WM/CSF (a sensible default for FC).
    confounds, sample_mask = load_confounds_strategy(bold, denoise_strategy="simple")

    ts = masker.fit_transform(bold, confounds=confounds, sample_mask=sample_mask)  # T x N
    fc = ConnectivityMeasure(kind="correlation").fit_transform([ts])[0]            # N x N
    np.fill_diagonal(fc, 0.0)

    out_npy = os.path.join(args.out, f"sub-{args.subject}_fc.npy")
    np.save(out_npy, fc)
    off = fc[~np.eye(fc.shape[0], dtype=bool)]
    print(f"sub-{args.subject}: timeseries {ts.shape} -> FC {fc.shape}")
    print(f"  saved {out_npy}")
    print(f"  edges: mean={off.mean():.3f}, range [{off.min():.2f}, {off.max():.2f}]")

    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 5))
        plt.imshow(fc, cmap="RdBu_r", vmin=-1, vmax=1)
        plt.colorbar(label="correlation")
        plt.title(f"sub-{args.subject}  functional connectivity ({args.n_rois} ROI)")
        p = os.path.join(args.out, f"sub-{args.subject}_fc.png")
        plt.savefig(p, dpi=110, bbox_inches="tight")
        print(f"  heatmap -> {p}")


if __name__ == "__main__":
    main()
