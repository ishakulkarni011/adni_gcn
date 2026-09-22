import argparse

import numpy as np
import pandas as pd


# Value from the visit closest in time to the scan, plus that gap in days.
def nearest(df, ptid, scan, valcol, datecol="VISDATE"):
    if pd.isna(scan):
        return np.nan, np.nan
    s = df[(df["PTID"] == ptid) & df[valcol].notna() & df[datecol].notna()]
    if s.empty:
        return np.nan, np.nan
    gaps = (s[datecol] - scan).abs()
    i = gaps.idxmin()
    return s.loc[i, valcol], int(gaps.loc[i].days)


# APOE genotype is a string like "3/4"; the risk feature is the count of e4 alleles.
def apoe4_count(g):
    return np.nan if pd.isna(g) else str(g).count("4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="hpc/adni2bids/cohort_pairs.csv")
    ap.add_argument("--cog-dir", default="cognitive")
    ap.add_argument("--out", default="cognitive_features.csv")
    args = ap.parse_args()

    cohort = pd.read_csv(args.cohort)
    cohort["scan"] = pd.to_datetime(cohort["Study Date"], errors="coerce")

    def load(name):
        df = pd.read_csv(f"{args.cog_dir}/{name}.csv", low_memory=False)
        if "VISDATE" in df.columns:
            df["VISDATE"] = pd.to_datetime(df["VISDATE"], errors="coerce")
        return df

    # Each battery lives in its own ADNI export.
    adas, neuro, faq = load("ADAS"), load("NEUROBAT"), load("FAQ")
    mmse, cdr = load("MMSE"), load("CDR")
    ptd = pd.read_csv(f"{args.cog_dir}/PTDEMOG.csv", low_memory=False)
    apo = pd.read_csv(f"{args.cog_dir}/APOERES.csv", low_memory=False)

    # Demographics are time-invariant, so take the first non-null per subject.
    educ = ptd.dropna(subset=["PTEDUCAT"]).groupby("PTID")["PTEDUCAT"].first()
    dobyy = ptd.dropna(subset=["PTDOBYY"]).groupby("PTID")["PTDOBYY"].first()
    apoe_g = apo.dropna(subset=["GENOTYPE"]).groupby("PTID")["GENOTYPE"].first()

    # One feature row per subject, all scores pulled to the scan date.
    rows = []
    for _, c in cohort.iterrows():
        sid, scan = c["Subject ID"], c["scan"]
        adas13, ga = nearest(adas, sid, scan, "TOTAL13")
        ravlt, gr = nearest(neuro, sid, scan, "AVDELTOT")
        faqv, gf = nearest(faq, sid, scan, "FAQTOTAL")
        rows.append({
            "participant_id": "sub-" + sid.replace("_", ""), "subject_id": sid,
            "scan_date": scan.date() if pd.notna(scan) else None,
            "ADAS13": adas13, "RAVLT_delayed": ravlt, "FAQ": faqv,
            "age": (scan.year - dobyy[sid]) if (sid in dobyy and pd.notna(scan)) else np.nan,
            "education": educ.get(sid, np.nan),
            "apoe4": apoe4_count(apoe_g.get(sid)),
            "MMSE": nearest(mmse, sid, scan, "MMSCORE")[0],
            "CDRSB": nearest(cdr, sid, scan, "CDRSB")[0],
            "LM_delayed": nearest(neuro, sid, scan, "LDELTOTAL")[0],
            "gap_adas": ga, "gap_ravlt": gr, "gap_faq": gf,
        })

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)

    print(f"Wrote {len(out)} subjects -> {args.out}\n")
    # Coverage matters: build_dataset.py drops subjects with no real ADAS13.
    print("coverage (non-missing):")
    for col in ["ADAS13", "RAVLT_delayed", "FAQ", "age", "education", "apoe4",
                "MMSE", "CDRSB", "LM_delayed"]:
        print(f"  {col:14s} {out[col].notna().sum():>4d}/{len(out)}")
    g = out[["gap_adas", "gap_ravlt", "gap_faq"]].stack()
    print(f"\nvisit-to-scan gap (days): median={int(g.median())}, max={int(g.max())}")


if __name__ == "__main__":
    main()
