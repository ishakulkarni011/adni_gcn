import argparse
import csv
import glob
import os
import subprocess
import sys

from adni_paths import DEFAULT_COHORT, DEFAULT_CONFIG, find_image_dir, participant_label


# Run dcm2bids on one subject's T1 + rs-fMRI DICOM folders; True if both landed.
def convert(sid: str, t1_dir: str, func_dir: str, args) -> bool:
    part = participant_label(sid)
    cmd = [
        "dcm2bids", "-d", func_dir, t1_dir, "-p", part,
        "-c", args.config, "-o", args.bids_out,
        "--auto_extract_entities", "--clobber",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # dcm2bids can exit 0 having written nothing usable, so check the outputs.
    anat = glob.glob(f"{args.bids_out}/sub-{part}/anat/*T1w.nii.gz")
    func = glob.glob(f"{args.bids_out}/sub-{part}/func/*task-rest*bold.nii.gz")
    if anat and func:
        print("    ok: anat + func")
        return True
    print(f"    !! missing anat={bool(anat)} func={bool(func)} (rc={proc.returncode})")
    for ln in (proc.stderr or proc.stdout).strip().splitlines()[-3:]:
        print(f"       {ln}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=DEFAULT_COHORT)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--adni-root", required=True, help="the unpacked ADNI/ tree")
    ap.add_argument("--bids-out", required=True, help="BIDS dataset to write")
    ap.add_argument("--subject", default=None, help="convert only this ADNI ID, e.g. 002_S_0413")
    ap.add_argument("--chunk", type=int, default=None, help="1-based array task index")
    ap.add_argument("--of", type=int, default=None, help="total number of array tasks")
    args = ap.parse_args()

    # Optionally narrow the cohort to one subject or to one array-task slice.
    rows = list(csv.DictReader(open(args.cohort)))
    if args.subject:
        rows = [r for r in rows if r["Subject ID"] == args.subject]
        if not rows:
            sys.exit(f"{args.subject} is not in {args.cohort}")
    if args.chunk is not None:
        if not args.of:
            sys.exit("--chunk requires --of")
        # Stride slicing spreads big and small subjects evenly across tasks.
        rows = rows[args.chunk - 1 :: args.of]
        print(f"Array task {args.chunk}/{args.of}: {len(rows)} subjects\n")

    os.makedirs(args.bids_out, exist_ok=True)
    ok, failed, skipped = [], [], []

    # Subjects whose DICOMs were never downloaded are skipped, not failed.
    for i, r in enumerate(rows, 1):
        sid = r["Subject ID"]
        t1_dir = find_image_dir(args.adni_root, sid, r["T1_Image_ID"])
        func_dir = find_image_dir(args.adni_root, sid, r["fMRI_Image_ID"])
        if not (t1_dir and func_dir):
            skipped.append(sid)
            continue
        print(f"[{i}/{len(rows)}] {sid} ({r['Research Group']}) -> sub-{participant_label(sid)}")
        (ok if convert(sid, t1_dir, func_dir, args) else failed).append(sid)

    print(f"\nConverted {len(ok)} | failed {len(failed)} | skipped (not on disk) {len(skipped)}")
    for sid in failed:
        print(f"  FAILED {sid}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
