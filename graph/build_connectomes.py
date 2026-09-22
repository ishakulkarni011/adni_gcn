import argparse
import glob
import os

import numpy as np


# The preprocessed rs-fMRI run, in MNI space, as fMRIPrep names it.
def find_bold(deriv, sub):
    h = sorted(glob.glob(f"{deriv}/sub-{sub}/func/"
                         f"*task-rest*space-MNI152NLin2009cAsym*desc-preproc_bold.nii.gz"))
    return h[0] if h else None


# The grey-matter probability map; fMRIPrep versions differ in how they name it.
def find_gm(deriv, sub):
    for pat in (f"{deriv}/sub-{sub}/anat/*space-MNI152NLin2009cAsym*label-GM_probseg.nii.gz",
                f"{deriv}/sub-{sub}/anat/*space-MNI152NLin2009cAsym*GM*probseg.nii.gz"):
        h = sorted(glob.glob(pat))
        if h:
            return h[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deriv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-rois", type=int, default=100)
    ap.add_argument("--atlas", default=None,
                    help="labels image to use instead of Schaefer (e.g. combined_atlas.nii.gz)")
    args = ap.parse_args()

    from nilearn.datasets import fetch_atlas_schaefer_2018
    from nilearn.maskers import NiftiLabelsMasker
    from nilearn.connectome import ConnectivityMeasure
    from nilearn.interfaces.fmriprep import load_confounds_strategy

    os.makedirs(args.out, exist_ok=True)
    if args.atlas:
        labels_img = args.atlas  # combined cortex+subcortical (Phase 2)
    else:
        labels_img = fetch_atlas_schaefer_2018(n_rois=args.n_rois, yeo_networks=7,
                                               resolution_mm=2).maps
    # One masker z-scores the BOLD time series, the other reads raw GM probabilities.
    masker_ts = NiftiLabelsMasker(labels_img=labels_img, standardize="zscore_sample")
    masker_gm = NiftiLabelsMasker(labels_img=labels_img, standardize=False)
    conn = ConnectivityMeasure(kind="correlation")

    # Derive the subject list from whatever fMRIPrep actually produced.
    subs = sorted({os.path.basename(os.path.dirname(os.path.dirname(p)))[4:]
                   for p in glob.glob(f"{args.deriv}/sub-*/func/*desc-preproc_bold.nii.gz")})
    print(f"{len(subs)} subjects with fMRIPrep output\n")

    done, failed, skipped = [], [], []
    for i, sub in enumerate(subs, 1):
        fc_out = f"{args.out}/sub-{sub}_fc.npy"
        nd_out = f"{args.out}/sub-{sub}_nodes.npy"
        # Already built: leave it, so the job is restartable.
        if os.path.exists(fc_out) and os.path.exists(nd_out):
            skipped.append(sub)
            continue
        bold, gm = find_bold(args.deriv, sub), find_gm(args.deriv, sub)
        if not (bold and gm):
            failed.append((sub, "missing bold/gm"))
            continue
        try:
            # Regress out motion/tissue confounds, then correlate region time series.
            confounds, mask = load_confounds_strategy(bold, denoise_strategy="simple")
            ts = masker_ts.fit_transform(bold, confounds=confounds, sample_mask=mask)
            fc = conn.fit_transform([ts])[0]
            np.fill_diagonal(fc, 0.0)
            nodes = masker_gm.fit_transform(gm).ravel()   # mean GM per region = node feature
            np.save(fc_out, fc)
            np.save(nd_out, nodes)
            done.append(sub)
            if i % 25 == 0 or i == len(subs):
                print(f"  [{i}/{len(subs)}] done={len(done)} skip={len(skipped)} fail={len(failed)}")
        except Exception as e:
            failed.append((sub, str(e)[:120]))

    print(f"\nconnectomes: built {len(done)} | skipped {len(skipped)} | failed {len(failed)}")
    for sub, why in failed:
        print(f"  FAIL {sub}: {why}")


if __name__ == "__main__":
    main()
