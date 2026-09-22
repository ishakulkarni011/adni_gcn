import argparse
import csv
import glob
import os
import re
import subprocess
from datetime import datetime

# Accepted T1 folder types, in priority order (case-insensitive substring).
T1_PREFERENCE = ("accelerated_sagittal_mprage", "mprage", "fspgr")
# Reject these reconstruction/duplicate variants.
T1_REJECT = ("sense", "repeat", "_repe", "_sens", "_nd", "grappa")

DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


# ADNI subject ID -> BIDS participant label.
def participant_label(subject_id: str) -> str:
    return subject_id.replace("_", "")


# Locate an image folder anywhere under the subject's ADNI tree.
def find_image_dir(root: str, subject_id: str, image_id: str):
    hits = [d for d in glob.glob(f"{root}/{subject_id}/**/{image_id}", recursive=True)
            if os.path.isdir(d)]
    return hits[0] if hits else None


# The IDA export uses two different date formats depending on the download.
def parse_fmri_date(s: str):
    for fmt in ("%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return None


# Rank a T1 folder by its acquisition type; None means unusable.
def t1_folder_priority(path: str):
    low = path.lower()
    if any(bad in low for bad in T1_REJECT):
        return None
    for rank, pref in enumerate(T1_PREFERENCE):
        if pref in low:
            return rank
    return None


# Choose the usable T1 acquired closest in time to the subject's fMRI session.
def pick_matched_t1(t1_root: str, subject_id: str, fmri_date):
    candidates = []
    for img_dir in glob.glob(f"{t1_root}/{subject_id}/**/I*", recursive=True):
        if not os.path.isdir(img_dir):
            continue
        rank = t1_folder_priority(img_dir)
        if rank is None:
            continue
        m = DATE_RE.search(img_dir)
        if not m:
            continue
        date = datetime.strptime(m.group(1), "%Y-%m-%d")
        candidates.append((img_dir, date, rank))
    if not candidates:
        return None
    # Sort by |date - fmri_date|, then by folder-type preference.
    best = min(candidates, key=lambda c: (abs((c[1] - fmri_date).days), c[2]))
    desc = os.path.basename(os.path.dirname(os.path.dirname(best[0])))
    return best[0], best[1], desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/ida_exports/selected_cohort_v2.csv")
    ap.add_argument("--adni-root", default="ADNI")
    ap.add_argument("--t1-root", default="ADNI2")
    ap.add_argument("--bids-out", default="bids")
    ap.add_argument("--config", default="hpc/adni2bids/dcm2bids_config.json")
    args = ap.parse_args()

    rows = {r["Subject"]: r for r in csv.DictReader(open(args.cohort))}
    # Only process subjects that actually have a T1 folder downloaded.
    present = [s for s in rows if os.path.isdir(os.path.join(args.t1_root, s))]
    print(f"Subjects with T1 in {args.t1_root}: {len(present)} -> {present}\n")

    done, failed = [], []
    for sid in present:
        r = rows[sid]
        part = participant_label(sid)
        fmri_date = parse_fmri_date(r["Acq Date"])
        func_dir = find_image_dir(args.adni_root, sid, r["Image Data ID"])
        t1 = pick_matched_t1(args.t1_root, sid, fmri_date)

        if func_dir is None:
            print(f"{sid}: !! func image dir not found"); failed.append(sid); continue
        if t1 is None:
            print(f"{sid}: !! no usable T1 found"); failed.append(sid); continue
        t1_dir, t1_date, t1_desc = t1
        gap = abs((t1_date - fmri_date).days)
        print(f"{sid} -> sub-{part}")
        print(f"   fMRI {fmri_date.date()} | T1 {t1_date.date()} ({t1_desc}, {gap}d gap)")

        # Convert the matched pair, then verify both modalities actually landed.
        cmd = ["dcm2bids", "-d", func_dir, t1_dir, "-p", part,
               "-c", args.config, "-o", args.bids_out,
               "--auto_extract_entities", "--clobber"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        anat = glob.glob(f"{args.bids_out}/sub-{part}/anat/*T1w.nii.gz")
        func = glob.glob(f"{args.bids_out}/sub-{part}/func/*task-rest*bold.nii.gz")
        if anat and func:
            print("   ok: anat + func present")
            done.append(sid)
        else:
            print(f"   !! missing anat={bool(anat)} func={bool(func)}")
            for ln in (proc.stderr or proc.stdout).strip().splitlines()[-3:]:
                print(f"      {ln}")
            failed.append(sid)

    print(f"\nDone: {len(done)}/{len(present)} | failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
