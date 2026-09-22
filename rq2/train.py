import argparse
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# GATv2 graph branch + cognitive MLP; `mode` picks which branches are used.
class ConvGNN(nn.Module):
    def __init__(self, node_dim, cog_dim=12, hidden=64, heads=4, mode="fusion", dropout=0.5):
        super().__init__()
        self.mode, self.dropout = mode, dropout
        self.conv1 = GATv2Conv(node_dim, hidden, heads=heads, dropout=dropout)
        self.conv2 = GATv2Conv(hidden * heads, hidden, heads=1, dropout=dropout)
        self.cog_mlp = nn.Sequential(nn.Linear(cog_dim, 32), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(32, hidden))
        # Imaging contributes 2x hidden because mean and max pooling are concatenated.
        in_dim = {"imaging": 2 * hidden, "cognition": hidden, "fusion": 3 * hidden}[mode]
        self.cls = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, d):
        parts = []   # one embedding per active branch, concatenated before the classifier
        if self.mode in ("imaging", "fusion"):
            h = F.elu(self.conv1(d.x, d.edge_index))
            h = F.elu(self.conv2(h, d.edge_index))
            parts.append(torch.cat([global_mean_pool(h, d.batch),
                                    global_max_pool(h, d.batch)], dim=1))
        if self.mode in ("cognition", "fusion"):
            parts.append(self.cog_mlp(torch.cat([d.cog, d.cog_missing], dim=1)))
        z = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return self.cls(z)


# Standardise node features and cognition using TRAIN-fold statistics only.
def normalize(graphs, tr):
    xs = torch.cat([graphs[i].x for i in tr], 0); xm, xsd = xs.mean(0), xs.std(0) + 1e-6
    cs = torch.cat([graphs[i].cog for i in tr], 0); cm, csd = cs.mean(0), cs.std(0) + 1e-6
    out = []
    for g in graphs:
        g2 = g.clone(); g2.x = (g2.x - xm) / xsd; g2.cog = (g2.cog - cm) / csd; out.append(g2)
    return out


def run_mode(graphs, y, mode, args):
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix
    node_dim = graphs[0].x.shape[1]
    # 60/40 + k-fold: repeated stratified 60/40 splits (same scheme as RQ1). Metrics are
    # POOLED across the splits because with ~5 converters per test fold a per-fold AUC is
    # too noisy; pooling the held-out predictions gives a stable estimate.
    skf = StratifiedShuffleSplit(n_splits=args.folds, test_size=args.test_size, random_state=0)
    true_all, pred_all, prob_all, rec = [], [], [], []
    for tr, te in skf.split(np.zeros(len(y)), y):
        g = normalize(graphs, tr)
        trl = DataLoader([g[i] for i in tr], batch_size=args.batch, shuffle=True)
        tel = DataLoader([g[i] for i in te], batch_size=args.batch)
        model = ConvGNN(node_dim, hidden=args.hidden, mode=mode, dropout=args.dropout).to(DEVICE)
        # Inverse-frequency class weights: converters are the minority class.
        cnt = np.bincount(y[tr], minlength=2)
        w = torch.tensor(len(tr) / (2 * np.maximum(cnt, 1)), dtype=torch.float, device=DEVICE)
        crit = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
        for _ in range(args.epochs):
            model.train()
            for b in trl:
                b = b.to(DEVICE); opt.zero_grad(); crit(model(b), b.y).backward(); opt.step()
        # Collect held-out probabilities; they are pooled across splits below.
        model.eval()
        with torch.no_grad():
            for b in tel:
                b = b.to(DEVICE); logits = model(b)
                probs = F.softmax(logits, 1)[:, 1].cpu().tolist()
                preds = logits.argmax(1).cpu().tolist()
                trues = b.y.cpu().tolist()
                subs = b.subject if isinstance(b.subject, list) else [b.subject]
                prob_all += probs; pred_all += preds; true_all += trues
                rec += list(zip(subs, trues, probs))

    # Average each subject's held-out probability over the splits they appear in.
    if args.save_preds:
        import pandas as pd
        dfp = (pd.DataFrame(rec, columns=["subject", "true", "prob"])
               .groupby("subject").agg(true=("true", "first"), prob=("prob", "mean")).reset_index())
        dfp["label"] = dfp["true"].map({0: "sMCI", 1: "pMCI"})
        dfp["distance_to_boundary"] = dfp["prob"] - 0.5     # signed; >0 -> predicted converter
        path = f"{args.graphs}/{mode}_predictions.csv"
        dfp.to_csv(path, index=False)
        print(f"  saved per-subject scores -> {path}")

    # Sensitivity/specificity read off the pooled 2x2, with AUC over the probabilities.
    cm = confusion_matrix(true_all, pred_all)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    sens = tp / (tp + fn) if (tp + fn) else 0
    spec = tn / (tn + fp) if (tn + fp) else 0
    try:
        auc = roc_auc_score(true_all, prob_all)
    except ValueError:
        auc = float("nan")
    print(f"\n=== {mode.upper()} ===")
    print(f"  AUC {auc:.3f} | balanced acc {balanced_accuracy_score(true_all,pred_all):.3f} | "
          f"sensitivity {sens:.3f} | specificity {spec:.3f}")
    print(f"  confusion (rows=true sMCI/pMCI, cols=pred):\n{cm}")
    return {"mode": mode, "auc": auc,
            "bal_acc": balanced_accuracy_score(true_all, pred_all),
            "sens": sens, "spec": spec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--mode", default="all", choices=["imaging", "cognition", "fusion", "all"])
    ap.add_argument("--test-size", type=float, default=0.4, help="test fraction per split (0.4 = 60/40)")
    ap.add_argument("--folds", type=int, default=5, help="number of repeated stratified 60/40 splits")
    ap.add_argument("--save-preds", action="store_true",
                    help="save per-subject held-out probabilities + distance-to-boundary as CSV")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.5)
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)   # fixed seed: same folds every run
    graphs = [torch.load(f, weights_only=False) for f in sorted(glob.glob(f"{args.graphs}/sub-*.pt"))]
    y = np.array([int(g.y.item()) for g in graphs])
    print(f"{len(graphs)} subjects | stable/converter = {np.bincount(y).tolist()} | "
          f"{args.folds} x {100*(1-args.test_size):.0f}/{100*args.test_size:.0f} splits | device={DEVICE}")
    if len(graphs) < 60:
        print("** small n — AUC/accuracy are indicative only; needs the earlier-scan cohort for a real result **")

    modes = ["imaging", "cognition", "fusion"] if args.mode == "all" else [args.mode]
    res = [run_mode(graphs, y, m, args) for m in modes]
    if len(res) > 1:
        print(f"\n{'model':10s}{'AUC':>8s}{'bal-acc':>9s}{'sens':>7s}{'spec':>7s}")
        for r in res:
            print(f"{r['mode']:10s}{r['auc']:>8.3f}{r['bal_acc']:>9.3f}{r['sens']:>7.3f}{r['spec']:>7.3f}")


if __name__ == "__main__":
    main()
