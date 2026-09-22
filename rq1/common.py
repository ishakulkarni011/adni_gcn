# Shared loading, cross-validation and CLI plumbing for the RQ1 diagnosis models.
# One cohort filter, one split scheme and one seed, so the models are comparable.
import glob
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

DX2Y = {"CN": 0, "MCI": 1, "AD": 2}
CLASSES = ["CN", "MCI", "AD"]
COG_COLS = ["ADAS13", "RAVLT_delayed", "FAQ", "age", "education", "apoe4"]

SEED = 0  # every RQ1 model uses this, so all models see the same folds


# Flat (non-graph) features for the classical baselines -> (X, C, y, sids).
# Same cohort filter as graph/build_dataset.py, so both model families see one cohort.
def load_features(conn, labels, cog, require_real="ADAS13"):
    lab = pd.read_csv(labels).set_index("participant_id")["diagnosis"].to_dict()
    cogdf = pd.read_csv(cog).set_index("participant_id")
    medians = cogdf[COG_COLS].median()  # cohort-wide impute for non-required columns
    required = [c for c in require_real.split(",") if c]

    X, C, y, sids = [], [], [], []
    for f in sorted(glob.glob(f"{conn}/sub-*_fc.npy")):
        sid = os.path.basename(f).replace("_fc.npy", "")
        node_path = f"{conn}/{sid}_nodes.npy"
        dx = lab.get(sid)
        if dx not in DX2Y or not os.path.exists(node_path) or sid not in cogdf.index:
            continue
        row = cogdf.loc[sid]
        if any(pd.isna(row[c]) for c in required):
            continue   # a required score was imputed, so drop the subject
        fc = np.nan_to_num(np.load(f))
        gm = np.nan_to_num(np.load(node_path))
        # One vector per subject: grey matter, then the upper triangle of the FC matrix.
        iu = np.triu_indices(fc.shape[0], k=1)
        X.append(np.concatenate([gm, fc[iu]]))
        C.append(row[COG_COLS].fillna(medians).to_numpy(dtype=float))
        y.append(DX2Y[dx])
        sids.append(sid)
    return np.array(X), np.array(C), np.array(y), sids


# Load the graph dataset from graph/build_dataset.py, in the same sorted-ID
# order load_features() returns, so indices are interchangeable between the two.
def load_graphs(graphs_dir):
    import torch  # local import: the classical baselines must not pay for the torch import

    files = sorted(glob.glob(f"{graphs_dir}/sub-*.pt"))
    graphs = [torch.load(f, weights_only=False) for f in files]
    y = np.array([int(g.y.item()) for g in graphs])
    sids = [os.path.basename(f)[:-3] for f in files]
    return graphs, y, sids


# Fail loudly unless two sources list the same subjects in the same order --
# fold k must hold out the same people for every model or the table is meaningless.
def check_same_cohort(sids_a, sids_b, name_a, name_b):
    if sids_a == sids_b:
        return
    missing = sorted(set(sids_a) - set(sids_b))
    extra = sorted(set(sids_b) - set(sids_a))
    detail = []
    if missing:
        detail.append(f"{len(missing)} in {name_a} but not {name_b} (e.g. {missing[:3]})")
    if extra:
        detail.append(f"{len(extra)} in {name_b} but not {name_a} (e.g. {extra[:3]})")
    if not detail:
        detail.append("same subjects but in a different order")
    raise SystemExit(
        f"ERROR: {name_a} and {name_b} describe different cohorts -- "
        + "; ".join(detail)
        + "\n       Rebuild the graph dataset from the same connectomes, labels, and "
          "--require-real setting:\n"
          "       python graph/build_dataset.py --conn ... --labels ... --cog ... --out ...")


# CLI arguments naming the RQ1 inputs, shared by every baseline.
def add_data_args(ap):
    ap.add_argument("--conn", required=True,
                    help="connectomes directory from graph/build_connectomes.py")
    ap.add_argument("--labels", required=True, help="labels.csv from data_prep/make_labels.py")
    ap.add_argument("--cog", required=True,
                    help="cognitive_features.csv from data_prep/make_cognitive.py")
    ap.add_argument("--require-real", default="ADAS13",
                    help="comma-separated cognitive columns that MUST be real (not imputed); "
                         "subjects missing any of them are excluded. Empty string = impute all.")
    return ap


# GNN training hyperparameters, shared by both entry points.
def add_gnn_args(ap):
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.5)
    return ap


# Repeated stratified split scheme, shared by every model.
def add_cv_args(ap, test_size=0.4, folds=5):
    ap.add_argument("--test-size", type=float, default=test_size,
                    help="test fraction per split (0.4 = 60/40)")
    ap.add_argument("--folds", type=int, default=folds,
                    help="number of repeated stratified splits to average over")
    return ap


# Balanced accuracy over repeated stratified splits. predict_fold(tr, te) fits on
# the train indices only, so no held-out subject influences scaling or PCA.
def cv_balanced_accuracy(y, predict_fold, folds, test_size):
    splitter = StratifiedShuffleSplit(n_splits=folds, test_size=test_size, random_state=SEED)
    accs = [balanced_accuracy_score(y[te], predict_fold(tr, te))
            for tr, te in splitter.split(np.zeros(len(y)), y)]
    return np.array(accs)


# Fit scaler + PCA on the training fold only, then project both folds.
def standardize_pca(X, tr, te, n_components):
    sc = StandardScaler().fit(X[tr])
    xtr, xte = sc.transform(X[tr]), sc.transform(X[te])
    n = min(n_components, xtr.shape[0] - 1, xtr.shape[1])   # PCA cannot exceed the fold size
    pca = PCA(n_components=n, random_state=SEED).fit(xtr)
    return pca.transform(xtr), pca.transform(xte)
