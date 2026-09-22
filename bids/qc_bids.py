import argparse
import collections
import csv
import glob
import gzip
import json
import os
import struct


# Read the NIfTI-1 header directly, so QC does not need nibabel installed.
def nifti_dims(path):
    try:
        with gzip.open(path, "rb") as fh:
            hdr = fh.read(348)
        if len(hdr) < 348:
            return None
        dim = struct.unpack("<8h", hdr[40:56])
        return dim[1], dim[2], dim[3], dim[4]
    except Exception:
        return None


# The BIDS JSON sitting beside a .nii.gz; missing or broken is treated as empty.
def sidecar(path):
    j = path.replace(".nii.gz", ".json")
    try:
        return json.load(open(j))
    except Exception:
        return {}


# Summarise one subject: BOLD/T1 matrix sizes, volume count, TR, task, file size.
def one(sub_dir):
    sub = os.path.basename(sub_dir)
    bold = glob.glob(f"{sub_dir}/func/*task-rest_bold.nii.gz")
    t1 = glob.glob(f"{sub_dir}/anat/*_T1w.nii.gz")
    r = {"subject": sub, "bold": None, "vols": None, "tr": None, "task": None,
         "t1": None, "bold_mb": None}
    if bold:
        d = nifti_dims(bold[0])
        s = sidecar(bold[0])
        if d:
            r["bold"] = f"{d[0]}x{d[1]}x{d[2]}"
            r["vols"] = d[3]
        r["tr"] = s.get("RepetitionTime")
        r["task"] = s.get("TaskName")
        r["bold_mb"] = round(os.path.getsize(bold[0]) / 1e6, 1)
    if t1:
        d = nifti_dims(t1[0])
        if d:
            r["t1"] = f"{d[0]}x{d[1]}x{d[2]}"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", required=True)
    ap.add_argument("--csv", default=None, help="write the per-subject table here")
    args = ap.parse_args()

    # One row per subject directory in the BIDS tree.
    subs = sorted(glob.glob(f"{args.bids}/sub-*"))
    subs = [s for s in subs if os.path.isdir(s)]
    rows = [one(s) for s in subs]
    print(f"{len(rows)} subjects in {args.bids}\n")

    # Anything missing a modality is unusable to fMRIPrep -- lead with it.
    broken = [r for r in rows if not r["bold"] or not r["t1"]]
    if broken:
        print(f"!! {len(broken)} subject(s) missing a modality:")
        for r in broken:
            print(f"   {r['subject']}  bold={bool(r['bold'])} t1={bool(r['t1'])}")
        print()

    # Value distributions make an odd-one-out protocol obvious at a glance.
    def dist(key, label):
        c = collections.Counter(r[key] for r in rows if r[key] is not None)
        print(f"{label}:")
        for v, n in c.most_common():
            print(f"  {n:4d}  {v}")
        return c

    dist("bold", "BOLD matrix")
    print()
    dist("t1", "T1w matrix")
    print()
    dist("tr", "RepetitionTime (s)")
    print()

    # Compare each run against its OWN protocol family (matrix + TR), not the
    # cohort as a whole. A 511-volume multiband run is 5x the cohort median and
    # still half its protocol's length -- against the cohort it looks fine, which
    # is exactly how truncated mosaic subjects hide.
    fam = collections.defaultdict(list)
    for r in rows:
        if r["vols"]:
            fam[(r["bold"], r["tr"])].append(r)

    print("BOLD by protocol family (matrix, TR) -> volume counts:")
    short_all = []
    for (matrix, tr), rs in sorted(fam.items(), key=lambda kv: -len(kv[1])):
        counts = collections.Counter(r["vols"] for r in rs)
        mode = counts.most_common(1)[0][0]
        print(f"  {matrix:12s} TR={tr!s:8s} n={len(rs):3d}  {dict(sorted(counts.items()))}")
        short_all += [(r, mode) for r in rs if r["vols"] < mode]

    if short_all:
        print(f"\n!! {len(short_all)} run(s) short of their protocol's modal length:")
        for r, mode in sorted(short_all, key=lambda x: x[0]["vols"]):
            pct = 100.0 * r["vols"] / mode
            print(f"   {r['subject']:16s} {r['vols']:5d} / {mode:<5d} vols ({pct:4.0f}%)  "
                  f"TR={r['tr']}  {r['bold']}")
        print("   (1 vol = time axis never assembled; anything else = truncated run)")

    # Everything here should be resting state; anything else is a conversion bug.
    tasks = {r["task"] for r in rows if r["task"]}
    if tasks != {"rest"}:
        print(f"\n!! unexpected TaskName values: {tasks}")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote per-subject table -> {args.csv}")


if __name__ == "__main__":
    main()
