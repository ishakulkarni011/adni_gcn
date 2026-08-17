import argparse
import os

import numpy as np
import pandas as pd

DX2Y = {"CN": 0, "MCI": 1, "AD": 2}
COG = ["ADAS13", "MMSE", "CDRSB", "RAVLT_delayed", "FAQ", "LM_delayed",
       "age", "education", "apoe4"]


def meansd(s):
    s = s.dropna()
    if s.empty:
        return ""
    return f"{s.mean():.1f} ± {s.std():.1f} (n={len(s)})"


def group_table(df, groups, gcol):
    rows = [{"feature": "N", **{g: int((df[gcol] == g).sum()) for g in groups}}]
    for c in COG:
        if c in df.columns:
            rows.append({"feature": c, **{g: meansd(df.loc[df[gcol] == g, c]) for g in groups}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="hpc/adni2bids/labels.csv")
    ap.add_argument("--cog", default="data/cognitive_features.csv")
    ap.add_argument("--manifest", default="graphs_114/manifest.csv",
                    help="Iridis imaging manifest (merged if present)")
    ap.add_argument("--out", default="data/model_baseline.xlsx")
    args = ap.parse_args()

    L = pd.read_csv(args.labels)[["participant_id", "subject_id", "scan_date", "diagnosis"]]
    cog = pd.read_csv(args.cog)
    cogc = [c for c in COG if c in cog.columns]

    # ---- RQ1 per-subject: imaging cohort + cognition ----
    rq1 = L[L["diagnosis"].isin(DX2Y)].merge(
        cog[["participant_id"] + cogc], on="participant_id", how="left")
    rq1["y"] = rq1["diagnosis"].map(DX2Y)
    rq1["adas_real"] = rq1["ADAS13"].notna()
    rq1["imaging"] = "T1 GM nodes + fMRI FC edges"
    rq1["n_nodes"] = 114
    if os.path.exists(args.manifest):
        man = pd.read_csv(args.manifest)
        keep = [c for c in ["participant_id", "n_edges", "cog_present"] if c in man.columns]
        rq1 = rq1.merge(man[keep], on="participant_id", how="inner")  # only subjects truly in the model
        note = f"(merged with {args.manifest}: model subjects only)"
    else:
        note = "(imaging manifest not local; rows = full CN/MCI/AD cohort — real model set is the Iridis manifest)"
    front = ["participant_id", "subject_id", "diagnosis", "y", "imaging", "n_nodes"]
    rq1 = rq1[front + [c for c in rq1.columns if c not in front]]

    # ---- write workbook (RQ1 only) ----
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xl:
        overview = pd.DataFrame({
            "item": ["Imaging input", "Cognition input", "Task",
                     "Subjects (RQ1_subjects sheet)", "Note on imaging"],
            "value": ["114-region brain graph: T1 grey-matter node features + resting-fMRI "
                      "connectivity edges (top 20% |FC|)",
                      "ADAS13 (+ RAVLT, FAQ, age, education, APOE4); median-imputed where "
                      "missing, with a missing flag",
                      "Classify CN / MCI / AD at the earliest scan",
                      len(rq1), note]})
        overview.to_excel(xl, sheet_name="Overview", index=False)
        group_table(rq1, ["CN", "MCI", "AD"], "diagnosis").to_excel(
            xl, sheet_name="RQ1_Table1_by_group", index=False)
        rq1.to_excel(xl, sheet_name="RQ1_subjects", index=False)

    print(f"wrote {args.out}")
    print(f"  RQ1 subjects: {len(rq1)}  | by group: {rq1.diagnosis.value_counts().to_dict()}")
    print(f"  imaging manifest merged: {os.path.exists(args.manifest)}")


if __name__ == "__main__":
    main()
