import argparse
import os

import pandas as pd

DX2Y = {"CN": 0, "MCI": 1, "AD": 2}
COG = ["ADAS13", "RAVLT_delayed", "FAQ", "MMSE", "CDRSB", "LM_delayed",
       "age", "education", "apoe4"]


def meansd(s):
    s = s.dropna()
    return f"{s.mean():.1f} ± {s.std():.1f} (n={len(s)})" if len(s) else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="hpc/adni2bids/labels.csv")
    ap.add_argument("--cog", default="data/cognitive_features.csv")
    ap.add_argument("--out", default="data/cognitive_data.xlsx")
    args = ap.parse_args()

    L = pd.read_csv(args.labels)[["participant_id", "subject_id", "scan_date", "diagnosis"]]
    cog = pd.read_csv(args.cog)
    cogc = [c for c in COG if c in cog.columns]

    df = L[L["diagnosis"].isin(DX2Y)].merge(
        cog[["participant_id"] + cogc], on="participant_id", how="left")
    df["y"] = df["diagnosis"].map(DX2Y)
    front = ["participant_id", "subject_id", "diagnosis", "y", "scan_date"]
    df = df[front + cogc]

    summary = [{"feature": "N", **{g: int((df.diagnosis == g).sum()) for g in DX2Y}}]
    for c in cogc:
        summary.append({"feature": c, **{g: meansd(df.loc[df.diagnosis == g, c]) for g in DX2Y}})
    summary = pd.DataFrame(summary)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xl:
        summary.to_excel(xl, sheet_name="summary_by_group", index=False)
        df.to_excel(xl, sheet_name="cognitive_data", index=False)

    print(f"wrote {args.out}")
    print(f"  {len(df)} subjects | by group: {df.diagnosis.value_counts().to_dict()}")
    print(f"  cognitive columns: {cogc}")


if __name__ == "__main__":
    main()
