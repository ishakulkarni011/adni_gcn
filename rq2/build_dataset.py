import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

LABEL2Y = {"sMCI": 0, "pMCI": 1}
COG_COLS = ["ADAS13", "RAVLT_delayed", "FAQ", "age", "education", "apoe4"]   # same as RQ1


# Keep only the strongest |correlation| edges, at the requested density.
def sparsify(fc, density):
    n = fc.shape[0]
    iu = np.triu_indices(n, k=1)
    w = np.abs(fc[iu])
    thr = np.sort(w)[-max(1, int(density * len(w)))]
    keep = (np.abs(fc) >= thr)
    np.fill_diagonal(keep, False)
    src, dst = np.where(keep)
    return np.vstack([src, dst]), fc[src, dst]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--conn", required=True)
    ap.add_argument("--cog", required=True)
    ap.add_argument("--edge-density", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Same graph recipe as RQ1, but labelled sMCI/pMCI instead of CN/MCI/AD.
    os.makedirs(args.out, exist_ok=True)
    lab = pd.read_csv(args.labels)
    lab = lab[lab["label"].isin(LABEL2Y)].copy()
    cog = pd.read_csv(args.cog).set_index("participant_id")
    medians = cog[COG_COLS].median()

    built, missing, rows = 0, 0, []
    for _, r in lab.iterrows():
        sid = r["participant_id"]
        fcf, ndf = f"{args.conn}/{sid}_fc.npy", f"{args.conn}/{sid}_nodes.npy"
        if not (os.path.exists(fcf) and os.path.exists(ndf)):
            missing += 1; continue
        fc = np.nan_to_num(np.load(fcf))
        gm = np.nan_to_num(np.load(ndf))
        ei, ea = sparsify(fc, args.edge_density)
        # Median-impute any missing cognitive score and record that it was imputed.
        if sid in cog.index:
            raw = cog.loc[sid, COG_COLS]
            miss = raw.isna().astype(float).to_numpy()
            vec = raw.fillna(medians).to_numpy(dtype=float)
        else:
            miss = np.ones(len(COG_COLS)); vec = medians.to_numpy(dtype=float)

        data = Data(
            x=torch.tensor(gm[:, None], dtype=torch.float),        # GM-only nodes (as RQ1)
            edge_index=torch.tensor(ei, dtype=torch.long),
            edge_attr=torch.tensor(ea, dtype=torch.float).view(-1, 1),
            cog=torch.tensor(vec, dtype=torch.float).view(1, -1),
            cog_missing=torch.tensor(miss, dtype=torch.float).view(1, -1),
            y=torch.tensor([LABEL2Y[r["label"]]], dtype=torch.long),
        )
        data.subject = sid
        torch.save(data, f"{args.out}/{sid}.pt")
        built += 1
        rows.append({"participant_id": sid, "label": r["label"], "y": LABEL2Y[r["label"]]})

    pd.DataFrame(rows).to_csv(f"{args.out}/manifest.csv", index=False)
    npos = sum(r["y"] for r in rows)
    print(f"built {built} conversion graphs | missing connectome: {missing} -> {args.out}")
    print(f"  pMCI (convert) = {npos}   sMCI (stable) = {built - npos}")
    if built < 60:
        print("  ** small n — results are indicative only (converters are the ADNI ceiling) **")


if __name__ == "__main__":
    main()
