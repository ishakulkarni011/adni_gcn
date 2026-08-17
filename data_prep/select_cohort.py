import argparse
import csv
from collections import defaultdict
from datetime import datetime

# Descriptions that ARE resting-state BOLD (case-insensitive substring match).
RS_INCLUDE = ("resting state fmri", "rsfmri", "fcmri")
# Descriptions to always drop (ASL perfusion / derived series).
RS_EXCLUDE = ("perfusion", "relcbf", "moco")


def is_resting_state(desc: str) -> bool:
    d = desc.lower()
    if any(bad in d for bad in RS_EXCLUDE):
        return False
    return any(good in d for good in RS_INCLUDE)


def parse_date(s: str):
    for fmt in ("%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return datetime.max  # unknown dates sort last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="IDA search CSV")
    ap.add_argument("--out", default="data/ida_exports/selected_cohort.csv")
    ap.add_argument("--visit", choices=["earliest", "latest"], default="earliest")
    args = ap.parse_args()

    with open(args.inp, newline="") as fh:
        rows = list(csv.DictReader(fh))

    kept = [r for r in rows if is_resting_state(r["Description"])]
    dropped = len(rows) - len(kept)

    # One scan per subject: earliest (baseline) or latest acquisition.
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for r in kept:
        by_subject[r["Subject"]].append(r)

    selection = []
    for subj, srows in by_subject.items():
        srows.sort(key=lambda r: parse_date(r["Acq Date"]),
                   reverse=(args.visit == "latest"))
        selection.append(srows[0])

    selection.sort(key=lambda r: (r["Group"], r["Subject"]))

    # ---- report -----------------------------------------------------------
    groups = defaultdict(list)
    for r in selection:
        groups[r["Group"]].append(r)

    print("=" * 78)
    print("COHORT SELECTION")
    print("=" * 78)
    print(f"Input rows: {len(rows)} | resting-state BOLD kept: {len(kept)} | "
          f"non-rs dropped: {dropped}")
    print(f"Subjects selected (1 {args.visit} scan each): {len(selection)}\n")

    for grp in sorted(groups):
        subs = groups[grp]
        print(f"{grp}  (n={len(subs)})")
        for r in subs:
            dl = "downloaded" if r["Downloaded"].strip() else "NOT downloaded"
            print(f"    {r['Subject']:12s} {r['Image Data ID']:9s} {r['Visit']:5s} "
                  f"{r['Acq Date']:10s} | {r['Description'][:34]:34s} | {dl}")
        print()

    counts = {g: len(v) for g, v in groups.items()}
    balanced = len(set(counts.values())) == 1
    print(f"Class balance: {counts}  ->  {'BALANCED' if balanced else 'IMBALANCED'}")

    not_dl = [r for r in selection if not r["Downloaded"].strip()]
    if not_dl:
        print(f"\n!! {len(not_dl)} selected scans are NOT yet downloaded — "
              "download these Image IDs from IDA:")
        print("   " + ", ".join(r["Image Data ID"] for r in not_dl))

    # ---- write ------------------------------------------------------------
    fields = list(selection[0].keys())
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(selection)
    print(f"\nWrote selection -> {args.out}")


if __name__ == "__main__":
    main()
