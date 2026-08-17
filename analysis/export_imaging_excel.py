import argparse
import glob
import os

import numpy as np
import pandas as pd

DX = {"CN", "MCI", "AD"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", default="connectomes_114")
    ap.add_argument("--labels", default="hpc/adni2bids/labels.csv")
    ap.add_argument("--atlas-labels", default="atlas/combined_labels.csv")
    ap.add_argument("--out", default="data/imaging_data.xlsx")
    args = ap.parse_args()

    dxmap = pd.read_csv(args.labels).set_index("participant_id")["diagnosis"].to_dict()

    if os.path.exists(args.atlas_labels):
        names = pd.read_csv(args.atlas_labels)["name"].astype(str).tolist()
    else:
        names = None

    gm_rows, conn_rows = [], []
    for ndf in sorted(glob.glob(f"{args.conn}/*_nodes.npy")):
        pid = os.path.basename(ndf).replace("_nodes.npy", "")
        dx = dxmap.get(pid)
        if dx not in DX:
            continue
        gm = np.nan_to_num(np.load(ndf)).ravel()
        cols = names if (names and len(names) == len(gm)) else [f"region_{i}" for i in range(len(gm))]
        gm_rows.append({"participant_id": pid, "diagnosis": dx, **dict(zip(cols, gm))})

        fcf = f"{args.conn}/{pid}_fc.npy"
        if os.path.exists(fcf):
            fc = np.nan_to_num(np.load(fcf))
            iu = np.triu_indices(fc.shape[0], k=1)
            w = fc[iu]
            conn_rows.append({"participant_id": pid, "diagnosis": dx,
                              "mean_abs_FC": float(np.abs(w).mean()),
                              "mean_FC": float(w.mean()),
                              "pos_edge_fraction": float((w > 0).mean()),
                              "n_regions": fc.shape[0]})

    gm_df = pd.DataFrame(gm_rows)
    conn_df = pd.DataFrame(conn_rows)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xl:
        gm_df.to_excel(xl, sheet_name="node_features_GM", index=False)
        conn_df.to_excel(xl, sheet_name="connectivity_summary", index=False)
        if names:
            pd.DataFrame({"region_index": range(len(names)), "name": names}).to_excel(
                xl, sheet_name="region_index", index=False)

    print(f"wrote {args.out}")
    print(f"  subjects with imaging: {len(gm_df)} | by group: {gm_df.diagnosis.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
