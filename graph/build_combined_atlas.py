import argparse
import os
import re

import numpy as np
import pandas as pd
import nibabel as nib

# subcortical GM structures to keep from Harvard-Oxford (drop WM / cortex / ventricle)
KEEP = ["Thalamus", "Caudate", "Putamen", "Pallidum", "Hippocampus", "Amygdala", "Accumbens"]


# Schaefer parcel names embed their Yeo-7 network; pull it out for the labels file.
def network_of(label):
    m = re.search(r"(Vis|SomMot|DorsAttn|SalVentAttn|Limbic|Cont|Default)", str(label))
    return m.group(1) if m else "Other"


# Hemisphere is spelled differently by the two atlases.
def hemi_of(label):
    if "LH" in label or "Left" in label:
        return "LH"
    if "RH" in label or "Right" in label:
        return "RH"
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rois", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from nilearn.datasets import fetch_atlas_schaefer_2018, fetch_atlas_harvard_oxford
    from nilearn.image import resample_to_img

    os.makedirs(args.out, exist_ok=True)

    # 1. cortex (Schaefer): values 1..n_rois
    sch = fetch_atlas_schaefer_2018(n_rois=args.n_rois, yeo_networks=7, resolution_mm=2)
    sch_img = nib.load(sch.maps)
    combined = np.asarray(sch_img.dataobj).astype(np.int16)
    sch_labels = [l.decode() if isinstance(l, bytes) else l for l in sch.labels][-args.n_rois:]
    rows = [{"index": i + 1, "name": sch_labels[i], "network": network_of(sch_labels[i]),
             "hemi": hemi_of(sch_labels[i])} for i in range(args.n_rois)]

    # 2. subcortical (Harvard-Oxford), resampled onto the Schaefer grid
    ho = fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    ho_img = resample_to_img(ho.maps, sch_img, interpolation="nearest", force_resample=True)
    ho_data = np.asarray(ho_img.dataobj).astype(int)

    # Append the kept subcortical structures after the cortical indices.
    next_idx = args.n_rois + 1
    for val, name in enumerate(ho.labels):
        if val == 0 or not any(k in name for k in KEEP):
            continue
        mask = (ho_data == val) & (combined == 0)  # never overwrite cortex
        if mask.sum() == 0:
            continue
        combined[mask] = next_idx
        rows.append({"index": next_idx, "name": name.replace(" ", ""),
                     "network": "Subcortical", "hemi": hemi_of(name)})
        next_idx += 1

    # The label CSV is what every downstream figure uses to name a region.
    nib.save(nib.Nifti1Image(combined, sch_img.affine, sch_img.header),
             f"{args.out}/combined_atlas.nii.gz")
    df = pd.DataFrame(rows)
    df.to_csv(f"{args.out}/combined_labels.csv", index=False)

    n_sub = int((df.network == "Subcortical").sum())
    print(f"combined atlas: {len(df)} regions ({args.n_rois} cortical + {n_sub} subcortical)")
    print("subcortical added:", list(df[df.network == "Subcortical"]["name"]))
    print(f"saved {args.out}/combined_atlas.nii.gz + combined_labels.csv")


if __name__ == "__main__":
    main()
