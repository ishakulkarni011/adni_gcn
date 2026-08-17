import argparse
import csv

T1_KEYS = ("mprage", "mp-rage", "fspgr")     # T1-weighted structural
T1_EXCLUDE = ("_nd",)                          # skip non-denoised duplicates if a plain one exists


def is_t1(desc: str) -> bool:
    d = desc.lower()
    return any(k in d for k in T1_KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmri", default="data/ida_exports/selected_cohort_v2.csv")
    ap.add_argument("--t1", required=True, help="idaSearch T1 study-data CSV")
    args = ap.parse_args()

    fmri = {r["Subject"]: r for r in csv.DictReader(open(args.fmri))}

    # collect T1 rows per subject
    t1_by_subj: dict[str, list[dict]] = {}
    for r in csv.DictReader(open(args.t1)):
        sid = r["Subject ID"]
        if is_t1(r["Description"]):
            t1_by_subj.setdefault(sid, []).append(r)

    print(f"{'Group':5s} {'Subject':12s} {'fMRI age':>8s}  ->  {'pick T1 @ age':>13s}  description")
    print("-" * 78)
    for sid, fr in fmri.items():
        target_age = float(fr["Age"])
        cands = t1_by_subj.get(sid, [])
        if not cands:
            print(f"{fr['Group']:5s} {sid:12s} {target_age:8.1f}  ->  NONE FOUND")
            continue
        # prefer a plain MPRAGE over *_ND duplicates when ages tie
        best = min(cands, key=lambda r: (abs(float(r["Age"]) - target_age),
                                         any(x in r["Description"].lower() for x in T1_EXCLUDE)))
        print(f"{fr['Group']:5s} {sid:12s} {target_age:8.1f}  ->  {float(best['Age']):13.1f}  "
              f"{best['Description']}")


if __name__ == "__main__":
    main()
