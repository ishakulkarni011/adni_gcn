import argparse
import os

import pandas as pd

# Cognitive/demographic columns reported in the RQ2 baseline table.
COG = ["ADAS13", "MMSE", "RAVLT_delayed", "FAQ", "age", "education", "apoe4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cog", required=True)
    ap.add_argument("--graphs", default=None, help="graphs dir (Iridis) to flag has_imaging")
    ap.add_argument("--out", default="rq2_mci_conversion/rq2_baseline.xlsx")
    args = ap.parse_args()

    # Join the conversion labels onto the cognitive scores, one row per patient.
    lab = pd.read_csv(args.labels)
    cog = pd.read_csv(args.cog)
    cog = cog[["participant_id"] + [c for c in COG if c in cog.columns]]
    b = lab.merge(cog, on="participant_id", how="left")
    b["y"] = b["label"].map({"sMCI": 0, "pMCI": 1})
    # Flag who actually has a built graph, so the table shows imaging coverage.
    if args.graphs and os.path.isdir(args.graphs):
        built = {f[:-3] for f in os.listdir(args.graphs) if f.endswith(".pt")}
        b["has_imaging"] = b["participant_id"].isin(built)

    # Two-row group summary that goes at the top of the workbook.
    summ = pd.DataFrame([{
        "group": lab_, "n": int((b.label == lab_).sum()),
        "ADAS13_mean": round(b.loc[b.label == lab_, "ADAS13"].mean(), 1),
        "followup_mo_median": round(b.loc[b.label == lab_, "followup_months"].median(), 1),
    } for lab_ in ["pMCI", "sMCI"]])

    # Excel is preferred but openpyxl is optional, so fall back to CSV.
    out = args.out
    if out.endswith(".xlsx"):
        try:
            with pd.ExcelWriter(out, engine="openpyxl") as xl:
                summ.to_excel(xl, "summary", index=False)
                b.to_excel(xl, "baseline_data", index=False)
        except ModuleNotFoundError:
            out = out.replace(".xlsx", ".csv")
            b.to_csv(out, index=False)
            print("openpyxl not installed -> wrote CSV instead (pip install openpyxl for xlsx)")
    else:
        b.to_csv(out, index=False)

    print(f"wrote {out} | {len(b)} patients | {dict(b.label.value_counts())}")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
