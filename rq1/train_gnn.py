"""RQ1 diagnosis: multimodal GCN classifying each subject as CN / MCI / AD.

Each subject is one 114-region brain graph -- nodes carry grey-matter features from T1,
edges carry functional connectivity from resting-state fMRI -- late-fused with a small
MLP over the cognitive scores. Run with --mode all to get the three-way comparison
(imaging / cognition / fusion) that the write-up reports; the classical imaging-only
baselines live in train_baselines.py and share this script's cohort and folds.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

from common import CLASSES, SEED, add_cv_args, add_gnn_args, load_graphs

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultimodalGNN(nn.Module):
    def __init__(self, node_dim=1, cog_dim=12, hidden=64, n_classes=len(CLASSES), mode="fusion", dropout=0.5):
        super().__init__()
        self.mode, self.dropout = mode, dropout
        self.conv1 = GCNConv(node_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.cog_mlp = nn.Sequential(nn.Linear(cog_dim, 32), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(32, hidden))
        in_dim = 2 * hidden if mode == "fusion" else hidden
        self.cls = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, data):
        parts = []
        if self.mode in ("imaging", "fusion"):
            ew = data.edge_attr.abs().view(-1)  # |correlation| as edge weight
            h = F.relu(self.conv1(data.x, data.edge_index, ew))
            h = F.dropout(h, self.dropout, self.training)
            h = F.relu(self.conv2(h, data.edge_index, ew))
            parts.append(global_mean_pool(h, data.batch))
        if self.mode in ("cognition", "fusion"):
            parts.append(self.cog_mlp(torch.cat([data.cog, data.cog_missing], dim=1)))
        z = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return self.cls(z)


def normalize(graphs, train_idx):
    xs = torch.cat([graphs[i].x for i in train_idx], dim=0)
    x_mu, x_sd = xs.mean(0), xs.std(0) + 1e-6
    cs = torch.cat([graphs[i].cog for i in train_idx], dim=0)
    c_mu, c_sd = cs.mean(0), cs.std(0) + 1e-6
    out = []
    for g in graphs:
        g2 = g.clone()
        g2.x = (g2.x - x_mu) / x_sd
        g2.cog = (g2.cog - c_mu) / c_sd
        out.append(g2)
    return out


def train_fold(graphs, y, tr, te, mode, args):
    """Train on the ``tr`` subjects and predict the ``te`` subjects for one fold.

    Returns ``(true, pred)`` for the held-out fold. Standardization happens inside the
    fold (see ``normalize``), so no test subject influences the scaling. Shared with
    train_baselines.py, which scores the imaging-only GNN against the classical models.
    """
    g = normalize(graphs, tr)
    tr_loader = DataLoader([g[i] for i in tr], batch_size=args.batch, shuffle=True)
    te_loader = DataLoader([g[i] for i in te], batch_size=args.batch)

    model = MultimodalGNN(node_dim=graphs[0].x.shape[1], mode=mode,
                          hidden=args.hidden, dropout=args.dropout).to(DEVICE)
    # inverse-frequency class weights (handles CN>>AD imbalance)
    cnt = np.bincount(y[tr], minlength=len(CLASSES))
    w = torch.tensor(len(tr) / (len(CLASSES) * np.maximum(cnt, 1)), dtype=torch.float, device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    for _ in range(args.epochs):
        model.train()
        for batch in tr_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(batch), batch.y)
            loss.backward()
            opt.step()

    model.eval()
    fold_true, fold_pred = [], []
    with torch.no_grad():
        for batch in te_loader:
            batch = batch.to(DEVICE)
            fold_pred += model(batch).argmax(1).cpu().tolist()
            fold_true += batch.y.cpu().tolist()
    return fold_true, fold_pred


def run_mode(graphs, y, mode, args):
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 f1_score, confusion_matrix)

    # k-fold over repeated stratified 60/40 splits; metrics averaged across folds
    splitter = StratifiedShuffleSplit(n_splits=args.folds, test_size=args.test_size, random_state=SEED)
    accs, baccs, f1s = [], [], []
    cm_sum = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for tr, te in splitter.split(np.zeros(len(y)), y):
        fold_true, fold_pred = train_fold(graphs, y, tr, te, mode, args)
        accs.append(accuracy_score(fold_true, fold_pred))
        baccs.append(balanced_accuracy_score(fold_true, fold_pred))
        f1s.append(f1_score(fold_true, fold_pred, average="macro"))
        cm_sum += confusion_matrix(fold_true, fold_pred, labels=list(range(len(CLASSES))))

    accs, baccs, f1s = np.array(accs), np.array(baccs), np.array(f1s)
    print(f"\n=== {mode.upper()} ===  ({args.folds} x {100*(1-args.test_size):.0f}/{100*args.test_size:.0f} splits)")
    print(f"  accuracy {accs.mean():.3f} ± {accs.std():.3f} | "
          f"balanced acc {baccs.mean():.3f} ± {baccs.std():.3f} | "
          f"macro-F1 {f1s.mean():.3f} ± {f1s.std():.3f}")
    print(f"  summed confusion over folds (rows=true CN/MCI/AD, cols=pred):\n{cm_sum}")
    return {"mode": mode, "accuracy": accs.mean(), "balanced_accuracy": baccs.mean(),
            "macro_f1": f1s.mean(), "bacc_std": baccs.std()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graphs", required=True,
                    help="graph dataset directory from graph/build_dataset.py")
    ap.add_argument("--mode", default="all", choices=["imaging", "cognition", "fusion", "all"])
    add_cv_args(ap)
    add_gnn_args(ap)
    args = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    graphs, y, _ = load_graphs(args.graphs)
    print(f"{len(graphs)} graphs | CN/MCI/AD = {np.bincount(y).tolist()} | "
          f"split {100*(1-args.test_size):.0f}/{100*args.test_size:.0f} train/test | device={DEVICE}")

    modes = ["imaging", "cognition", "fusion"] if args.mode == "all" else [args.mode]
    results = [run_mode(graphs, y, m, args) for m in modes]

    if len(results) > 1:
        print(f"\n{'model':10s}{'acc':>8s}{'bal-acc':>9s}{'macro-F1':>10s}")
        for r in results:
            print(f"{r['mode']:10s}{r['accuracy']:>8.3f}{r['balanced_accuracy']:>9.3f}{r['macro_f1']:>10.3f}")


if __name__ == "__main__":
    main()
