import argparse
import glob
import os

import numpy as np


def find_gm(deriv: str, sub: str):
    pats = [
        f"{deriv}/sub-{sub}/anat/*space-MNI152NLin2009cAsym*label-GM_probseg.nii.gz",
        f"{deriv}/sub-{sub}/anat/*space-MNI152NLin2009cAsym*GM*probseg.nii.gz",
    ]
    for p in pats:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deriv", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--n-rois", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from nilearn.datasets import fetch_atlas_schaefer_2018
    from nilearn.maskers import NiftiLabelsMasker

    os.makedirs(args.out, exist_ok=True)
    gm = find_gm(args.deriv, args.subject)
    if not gm:
        raise SystemExit(f"no GM probseg (MNI) for sub-{args.subject}; check anat/ outputs")

    atlas = fetch_atlas_schaefer_2018(n_rois=args.n_rois, yeo_networks=7, resolution_mm=2)
    # No standardize -- keep the raw GM-density scale so atrophy stays interpretable.
    masker = NiftiLabelsMasker(labels_img=atlas.maps)
    nodes = masker.fit_transform(gm).ravel()  # 3D image -> (N,)

    out_npy = os.path.join(args.out, f"sub-{args.subject}_nodes.npy")
    np.save(out_npy, nodes)
    print(f"sub-{args.subject}: GM node features {nodes.shape} -> {out_npy}")
    print(f"  GM density: mean={nodes.mean():.3f}, range [{nodes.min():.3f}, {nodes.max():.3f}]")
    print(f"  used {os.path.basename(gm)}")


if __name__ == "__main__":
    main()
