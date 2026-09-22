import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="hpc/adni2bids/labels.csv")
    ap.add_argument("--dxsum", default="DXSUM.csv")
    ap.add_argument("--cog", default="data/cognitive_features.csv")
    ap.add_argument("--min-followup", type=float, default=0.0,
                    help="months of follow-up required to label a subject STABLE "
                         "(converters are kept regardless). 0 = any follow-up.")
    ap.add_argument("--keep-imputed-adas", action="store_true",
                    help="also keep MCI subjects without a real ADAS13 (default: require real ADAS)")
    ap.add_argument("--out", default="rq2_mci_conversion/rq2_labels.csv")
    args = ap.parse_args()

    # RQ2 starts from the RQ1 label table, keeping only the MCI subjects.
    L = pd.read_csv(args.labels)
    L["scan"] = pd.to_datetime(L["scan_date"], errors="coerce")
    mci = L[L["diagnosis"] == "MCI"].dropna(subset=["scan"]).copy()
    if not args.keep_imputed_adas:
        adas = pd.read_csv(args.cog).set_index("participant_id")["ADAS13"]
        mci = mci[mci["participant_id"].map(adas).notna()].copy()
        print(f"kept {len(mci)} MCI subjects with a real ADAS13 (RQ1 rule)")

    # Index every subject's diagnosis visits by date so follow-up is a lookup.
    dx = pd.read_csv(args.dxsum, low_memory=False)
    dx["EXAMDATE"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
    dx = dx.dropna(subset=["EXAMDATE", "DIAGNOSIS"])
    dxby = {s: g.sort_values("EXAMDATE") for s, g in dx.groupby("PTID")}

    # A subject converts (pMCI) if any post-scan visit says Dementia.
    rows, no_followup, short_stable = [], 0, 0
    for _, r in mci.iterrows():
        g = dxby.get(r["subject_id"])
        scan = r["scan"]
        if g is None:
            no_followup += 1; continue
        later = g[g["EXAMDATE"] > scan]
        if later.empty:
            no_followup += 1; continue                       # no follow-up -> can't observe
        fu = (later["EXAMDATE"].max() - scan).days / 30.44   # months of follow-up
        conv = later[later["DIAGNOSIS"] == "Dementia"]
        if not conv.empty:
            label = "pMCI"                                    # converter: kept regardless of fu
            cm = (conv["EXAMDATE"].min() - scan).days / 30.44
        elif fu >= args.min_followup:
            label = "sMCI"                                    # stable: only if followed long enough
            cm = np.nan
        else:
            short_stable += 1; continue                      # stable but not followed >= min
        rows.append({"participant_id": r["participant_id"], "subject_id": r["subject_id"],
                     "baseline_dx": "MCI", "scan_date": scan.date(), "label": label,
                     "followup_months": round(fu, 1),
                     "conversion_months": round(cm, 1) if np.isfinite(cm) else ""})

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    p = int((out.label == "pMCI").sum()); s = int((out.label == "sMCI").sum())
    print(f"\nRQ2 conversion labels (min follow-up for stable = {args.min_followup:.0f} mo): "
          f"{len(out)} subjects  ->  pMCI {p}, sMCI {s}")
    print(f"excluded: no follow-up visit {no_followup} | stable-but-too-short {short_stable}")
    print(f"follow-up months: median {out.followup_months.median():.0f}, "
          f"range {out.followup_months.min():.0f}-{out.followup_months.max():.0f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
