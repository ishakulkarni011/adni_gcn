import argparse
import csv


def participant_label(subject_id: str) -> str:
    return subject_id.replace("_", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/ida_exports/selected_cohort_v2.csv")
    ap.add_argument("--deriv-root", default="derivatives",
                    help="path to fMRIPrep derivatives/ (local or Iridis)")
    ap.add_argument("--space", default="MNI152NLin2009cAsym")
    ap.add_argument("--out", default="data/manifest.csv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.cohort)))
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject_id", "bold_path", "confounds_path", "label"])
        for r in rows:
            part = participant_label(r["Subject"])
            base = f"{args.deriv_root}/sub-{part}/func/sub-{part}_task-rest"
            bold = f"{base}_space-{args.space}_desc-preproc_bold.nii.gz"
            conf = f"{base}_desc-confounds_timeseries.tsv"
            w.writerow([r["Subject"], bold, conf, r["Group"]])

    print(f"Wrote {len(rows)} rows -> {args.out}")
    print("NOTE: bold_path/confounds_path are PREDICTED fMRIPrep outputs.")
    print("      Confirm they exist after fMRIPrep runs, then run build_fmri_dataset_real.py.")


if __name__ == "__main__":
    main()
