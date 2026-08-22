"""Shared loading, cross-validation, and CLI plumbing for the RQ1 diagnosis models.

Every RQ1 model answers the same question on the same cohort -- classify a subject as
CN / MCI / AD -- so they all share one loader, one split scheme, and one seed. The GNN
(``train_gnn.py``) consumes the PyTorch-Geometric graphs from ``graph/build_dataset.py``;
the classical baselines (``train_baselines.py``) consume the same connectomes flattened
into a feature vector. Keeping both on the identical cohort filter and identical
stratified splits is what makes the comparison in the write-up fair.
"""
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


def load_features(conn, labels, cog, require_real="ADAS13"):
    """Load the flat (non-graph) imaging features for the RQ1 cohort.

    Each subject becomes one vector: the per-region grey-matter features concatenated
    with the upper triangle of the functional-connectivity matrix. Subjects are kept
    only if they have a connectome, node features, a CN/MCI/AD label, and *real*
    (non-imputed) values for every column named in ``require_real`` -- the same filter
    ``graph/build_dataset.py`` applies, so the baselines and the GNN see one cohort.

    Returns ``(X, C, y, sids)``: imaging features, cognitive scores (median-imputed for
    the columns not required to be real), integer labels, and the subject IDs. The IDs
    let a caller check that a graph dataset covers exactly this cohort in this order.
    """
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
            continue
        fc = np.nan_to_num(np.load(f))
        gm = np.nan_to_num(np.load(node_path))
        iu = np.triu_indices(fc.shape[0], k=1)
        X.append(np.concatenate([gm, fc[iu]]))
        C.append(row[COG_COLS].fillna(medians).to_numpy(dtype=float))
        y.append(DX2Y[dx])
        sids.append(sid)
    return np.array(X), np.array(C), np.array(y), sids


def load_graphs(graphs_dir):
    """Load the PyTorch-Geometric graph dataset written by ``graph/build_dataset.py``.

    Returns ``(graphs, y, sids)``. Subjects come back in sorted-ID order, which is the
    same order ``load_features()`` produces, so indices from one are valid for the other
    once ``check_same_cohort()`` passes.
    """
    import torch  # local import: the classical baselines must not pay for the torch import

    files = sorted(glob.glob(f"{graphs_dir}/sub-*.pt"))
    graphs = [torch.load(f, weights_only=False) for f in files]
    y = np.array([int(g.y.item()) for g in graphs])
    sids = [os.path.basename(f)[:-3] for f in files]
    return graphs, y, sids


def check_same_cohort(sids_a, sids_b, name_a, name_b):
    """Fail loudly unless two sources describe the same subjects in the same order.

    Models are only comparable if fold *k* holds out the same people for each of them.
    That holds when the graph dataset was built from the same connectomes, labels, and
    ``--require-real`` rule as the flat features -- this checks it rather than assuming.
    """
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


def add_data_args(ap):
    """CLI arguments naming the RQ1 inputs (shared by every baseline)."""
    ap.add_argument("--conn", required=True,
                    help="connectomes directory from graph/build_connectomes.py")
    ap.add_argument("--labels", required=True, help="labels.csv from data_prep/make_labels.py")
    ap.add_argument("--cog", required=True,
                    help="cognitive_features.csv from data_prep/make_cognitive.py")
    ap.add_argument("--require-real", default="ADAS13",
                    help="comma-separated cognitive columns that MUST be real (not imputed); "
                         "subjects missing any of them are excluded. Empty string = impute all.")
    return ap


def add_gnn_args(ap):
    """CLI arguments for the GNN's training hyperparameters (shared by both entry points)."""
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.5)
    return ap


def add_cv_args(ap, test_size=0.4, folds=5):
    """CLI arguments for the repeated stratified split scheme (shared by every model)."""
    ap.add_argument("--test-size", type=float, default=test_size,
                    help="test fraction per split (0.4 = 60/40)")
    ap.add_argument("--folds", type=int, default=folds,
                    help="number of repeated stratified splits to average over")
    return ap


def cv_balanced_accuracy(y, predict_fold, folds, test_size):
    """Average balanced accuracy over repeated stratified splits.

    ``predict_fold(train_idx, test_idx)`` fits on the train indices and returns
    predictions for the test indices. Fitting happens inside the fold so that scaling,
    PCA, and any cognition-guided step never see held-out subjects.
    """
    splitter = StratifiedShuffleSplit(n_splits=folds, test_size=test_size, random_state=SEED)
    accs = [balanced_accuracy_score(y[te], predict_fold(tr, te))
            for tr, te in splitter.split(np.zeros(len(y)), y)]
    return np.array(accs)


def standardize_pca(X, tr, te, n_components):
    """Fit scaler + PCA on the training fold only, then project both folds."""
    sc = StandardScaler().fit(X[tr])
    xtr, xte = sc.transform(X[tr]), sc.transform(X[te])
    n = min(n_components, xtr.shape[0] - 1, xtr.shape[1])
    pca = PCA(n_components=n, random_state=SEED).fit(xtr)
    return pca.transform(xtr), pca.transform(xte)
