import argparse
import pandas as pd

# ADNI spells the dementia class "Dementia"; the rest of the pipeline says AD.
DX_MAP = {"CN": "CN", "MCI": "MCI", "Dementia": "AD"}


# ADNI subject ID -> BIDS participant label.
def participant_label(sid: str) -> str:
    return "sub-" + str(sid).replace("_", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="cohort_pairs.csv")
    ap.add_argument("--dxsum", default="../../DXSUM.csv")
    ap.add_argument("--out", default="labels.csv")
    ap.add_argument("--max-gap-days", type=int, default=365,
                    help="flag subjects whose nearest diagnosis visit is farther than this")
    args = ap.parse_args()

    # The cohort gives one scan per subject; DXSUM gives every diagnosis visit.
    cohort = pd.read_csv(args.cohort)
    cohort["scan_date"] = pd.to_datetime(cohort["Study Date"], errors="coerce")

    dx = pd.read_csv(args.dxsum, low_memory=False)
    dx = dx.dropna(subset=["DIAGNOSIS"]).copy()
    dx["EXAMDATE"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
    dx = dx.dropna(subset=["EXAMDATE"])

    # For each scan, take the diagnosis from the visit closest in time to it.
    rows = []
    for _, c in cohort.iterrows():
        sid = c["Subject ID"]
        scan = c["scan_date"]
        sub_dx = dx[dx["PTID"] == sid]
        if sub_dx.empty or pd.isna(scan):
            rows.append({"participant_id": participant_label(sid), "subject_id": sid,
                         "scan_date": scan, "dx_date": pd.NaT, "gap_days": None,
                         "diagnosis": "UNKNOWN",
                         "flag": "no_dxsum_record" if sub_dx.empty else "no_scan_date"})
            continue
        # Nearest visit either side of the scan wins.
        gaps = (sub_dx["EXAMDATE"] - scan).abs()
        best = sub_dx.loc[gaps.idxmin()]
        gap = int(gaps.min().days)
        rows.append({"participant_id": participant_label(sid), "subject_id": sid,
                     "scan_date": scan.date(), "dx_date": best["EXAMDATE"].date(),
                     "gap_days": gap,
                     "diagnosis": DX_MAP.get(best["DIAGNOSIS"], best["DIAGNOSIS"]),
                     "flag": "" if gap <= args.max_gap_days else f"gap>{args.max_gap_days}d"})

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)

    print(f"Wrote {len(out)} labels -> {args.out}\n")
    print("Diagnosis at scan (nearest visit):")
    print(out["diagnosis"].value_counts(dropna=False).to_string())

    # Report how stale the labels are, so a bad export is visible immediately.
    labeled = out[out["gap_days"].notna()]
    if len(labeled):
        g = labeled["gap_days"]
        print(f"\ngap (days) between scan and diagnosis visit: "
              f"median={int(g.median())}, max={int(g.max())}")
    flagged = out[out["flag"] != ""]
    if len(flagged):
        print(f"\n{len(flagged)} subjects flagged:")
        print(flagged["flag"].value_counts().to_string())


if __name__ == "__main__":
    main()
