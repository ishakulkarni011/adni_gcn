import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

DX2Y = {"CN": 0, "MCI": 1, "AD": 2}


def sparsify(fc: np.ndarray, density: float):
    n = fc.shape[0]
    iu = np.triu_indices(n, k=1)
    weights = np.abs(fc[iu])
    k = max(1, int(density * len(weights)))
    thr = np.sort(weights)[-k]
    keep = np.abs(fc) >= thr
    np.fill_diagonal(keep, False)
    src, dst = np.where(keep)                 # symmetric -> both directions
    edge_index = np.vstack([src, dst])
    edge_attr = fc[src, dst]
    return edge_index, edge_attr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--edge-density", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    fc = np.load(f"{args.conn}/sub-{args.subject}_fc.npy")
    nodes = np.load(f"{args.conn}/sub-{args.subject}_nodes.npy")

    lab = pd.read_csv(args.labels)
    row = lab[lab["participant_id"] == f"sub-{args.subject}"]
    if row.empty:
        raise SystemExit(f"no label for sub-{args.subject} in {args.labels}")
    dx = row.iloc[0]["diagnosis"]
    if dx not in DX2Y:
        raise SystemExit(f"sub-{args.subject} diagnosis={dx!r} not in CN/MCI/AD (skip)")

    edge_index, edge_attr = sparsify(fc, args.edge_density)

    data = Data(
        x=torch.tensor(nodes, dtype=torch.float).view(-1, 1),               # N x 1
        edge_index=torch.tensor(edge_index, dtype=torch.long),              # 2 x E
        edge_attr=torch.tensor(edge_attr, dtype=torch.float).view(-1, 1),   # E x 1
        y=torch.tensor([DX2Y[dx]], dtype=torch.long),
    )
    data.subject = f"sub-{args.subject}"

    out_pt = f"{args.out}/sub-{args.subject}.pt"
    torch.save(data, out_pt)
    print(f"sub-{args.subject} ({dx} -> y={DX2Y[dx]}): {data}")
    print(f"  nodes={data.num_nodes}, edges={data.num_edges}, saved {out_pt}")


if __name__ == "__main__":
    main()
