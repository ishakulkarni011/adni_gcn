import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

DX2Y = {"CN": 0, "MCI": 1, "AD": 2}
COG_COLS = ["ADAS13", "RAVLT_delayed", "FAQ", "age", "education", "apoe4"]


# Keep only the strongest |correlation| edges, at the requested density.
def sparsify(fc, density):
    n = fc.shape[0]
    iu = np.triu_indices(n, k=1)
    w = np.abs(fc[iu])
    thr = np.sort(w)[-max(1, int(density * len(w)))]   # cut-off from the upper triangle
    keep = (np.abs(fc) >= thr)
    np.fill_diagonal(keep, False)
    src, dst = np.where(keep)
    return np.vstack([src, dst]), fc[src, dst]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cog", required=True)
    ap.add_argument("--edge-density", type=float, default=0.2)
    ap.add_argument("--require-real", default="ADAS13",
                    help="comma-separated cognitive columns that MUST be real (not imputed); "
                         "subjects missing any of them are excluded. Empty string = impute all.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    required = [c for c in args.require_real.split(",") if c]
    os.makedirs(args.out, exist_ok=True)
    label_map = pd.read_csv(args.labels).set_index("participant_id")["diagnosis"].to_dict()
    cog = pd.read_csv(args.cog).set_index("participant_id")
    medians = cog[COG_COLS].median()  # cohort-wide impute for non-required columns

    # One .pt graph per subject who has a connectome, a label, and real cognition.
    built, skipped, rows = 0, [], []
    for f in sorted(glob.glob(f"{args.conn}/sub-*_fc.npy")):
        sid = os.path.basename(f).replace("_fc.npy", "")
        dx = label_map.get(sid)
        if dx not in DX2Y:
            skipped.append((sid, "no label")); continue
        nd_path = f"{args.conn}/{sid}_nodes.npy"
        if not os.path.exists(nd_path):
            skipped.append((sid, "no nodes")); continue

        fc = np.nan_to_num(np.load(f))
        nodes = np.nan_to_num(np.load(nd_path))
        ei, ea = sparsify(fc, args.edge_density)

        # require REAL (non-imputed) values for the columns in --require-real
        if sid not in cog.index:
            skipped.append((sid, "no cognition")); continue
        raw = cog.loc[sid, COG_COLS]
        if any(pd.isna(raw[c]) for c in required):
            skipped.append((sid, "missing real " + "/".join(required))); continue
        miss = raw.isna().astype(float).to_numpy()
        vec = raw.fillna(medians).to_numpy(dtype=float)

        # cog_missing tells the model which cognitive entries were imputed.
        data = Data(
            x=torch.tensor(nodes, dtype=torch.float).view(-1, 1),
            edge_index=torch.tensor(ei, dtype=torch.long),
            edge_attr=torch.tensor(ea, dtype=torch.float).view(-1, 1),
            cog=torch.tensor(vec, dtype=torch.float).view(1, -1),
            cog_missing=torch.tensor(miss, dtype=torch.float).view(1, -1),
            y=torch.tensor([DX2Y[dx]], dtype=torch.long),
        )
        data.subject = sid
        torch.save(data, f"{args.out}/{sid}.pt")
        built += 1
        rows.append({"participant_id": sid, "diagnosis": dx, "y": DX2Y[dx],
                     "n_nodes": data.num_nodes, "n_edges": data.num_edges,
                     "cog_present": int(miss.sum() == 0)})

    pd.DataFrame(rows).to_csv(f"{args.out}/manifest.csv", index=False)
    import collections
    print(f"built {built} graphs | skipped {len(skipped)} -> {args.out}")
    print(f"required REAL cognition: {required or 'none (all imputed)'}")
    print("by group:", dict(collections.Counter(r["diagnosis"] for r in rows)))
    print(f"with complete cognition (all {len(COG_COLS)} features real): "
          f"{sum(r['cog_present'] for r in rows)}/{built}")
    print("skip reasons:", dict(collections.Counter(why for _, why in skipped)))
    for sid, why in skipped[:10]:
        print(f"  skip {sid}: {why}")


if __name__ == "__main__":
    main()
