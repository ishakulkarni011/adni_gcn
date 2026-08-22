"""RQ1 imaging-only models: what is the brain graph actually worth?

Four models, all imaging-only, all scored on the same cohort and the same folds, so the
difference between them is the model and nothing else:

  softmax  multinomial logistic regression on PCA-reduced imaging features
  ovr      one-vs-rest logistic regression (three binary classifiers)
  cca      CCA extracts imaging features that co-vary with cognition, then logistic
           regression. Cognition guides feature extraction on the TRAIN fold only --
           at test time the model sees imaging alone, so this stays an imaging-only score.
  gnn      the multimodal GCN restricted to its imaging branch (train_gnn.py --mode
           imaging). This is the row that says whether the graph structure beats the
           classical models, or whether the imaging signal itself is the ceiling.

The classical three read the flattened connectomes (--conn); the GNN reads the graph
dataset (--graphs). Both cohorts are checked to be identical before anything is scored.
The cognition and fusion numbers are not here -- those come from train_gnn.py --mode all.
"""
import argparse

import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from common import (SEED, add_cv_args, add_data_args, add_gnn_args, check_same_cohort,
                    cv_balanced_accuracy, load_features, load_graphs, standardize_pca)

# per-model PCA width; --ncomp overrides. The GNN has no PCA step.
DEFAULT_NCOMP = {"softmax": 20, "ovr": 20, "cca": 6}
LABELS = {
    "softmax": "multiclass softmax",
    "ovr": "one-vs-rest logistic regression",
    "cca": "CCA cognition-guided",
    "gnn": "graph convolutional network",
}
CLASSICAL = ["softmax", "ovr", "cca"]


def _logreg():
    # class_weight balances the CN >> AD imbalance, matching the GNN's class weighting
    return LogisticRegression(max_iter=3000, class_weight="balanced")


def predict_softmax(ctx, tr, te, ncomp):
    ztr, zte = standardize_pca(ctx["X"], tr, te, ncomp)
    return _logreg().fit(ztr, ctx["y"][tr]).predict(zte)


def predict_ovr(ctx, tr, te, ncomp):
    ztr, zte = standardize_pca(ctx["X"], tr, te, ncomp)
    return OneVsRestClassifier(_logreg()).fit(ztr, ctx["y"][tr]).predict(zte)


def predict_cca(ctx, tr, te, ncomp):
    C, y = ctx["C"], ctx["y"]
    # wider PCA first (50 components), then CCA narrows to the cognition-aligned axes
    ztr, zte = standardize_pca(ctx["X"], tr, te, 50)
    cs = StandardScaler().fit(C[tr])
    cca = CCA(n_components=min(ncomp, C.shape[1]), max_iter=1000).fit(ztr, cs.transform(C[tr]))
    ztr, zte = cca.transform(ztr), cca.transform(zte)
    return _logreg().fit(ztr, y[tr]).predict(zte)


def predict_gnn(ctx, tr, te, ncomp):
    from train_gnn import train_fold  # local import so the classical models skip torch

    fold_true, fold_pred = train_fold(ctx["graphs"], ctx["y"], tr, te, "imaging", ctx["args"])
    # the test loader preserves `te` order, so predictions line up with y[te]
    assert list(fold_true) == list(ctx["y"][te]), "GNN fold order does not match y[te]"
    return np.array(fold_pred)


MODELS = {"softmax": predict_softmax, "ovr": predict_ovr,
          "cca": predict_cca, "gnn": predict_gnn}


def run_model(name, ctx, args):
    if name == "gnn":
        import torch
        # reseed here so the GNN's result does not depend on which models ran before it;
        # this makes `--model gnn` reproduce `train_gnn.py --mode imaging` exactly
        torch.manual_seed(SEED)
    ncomp = args.ncomp if args.ncomp is not None else DEFAULT_NCOMP.get(name, 0)
    accs = cv_balanced_accuracy(ctx["y"], lambda tr, te: MODELS[name](ctx, tr, te, ncomp),
                                args.folds, args.test_size)
    print(f"{len(ctx['y'])} subjects | {LABELS[name]} (imaging only): "
          f"balanced acc {accs.mean():.3f} ± {accs.std():.3f}")
    return {"model": name, "balanced_accuracy": accs.mean(), "std": accs.std()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    add_cv_args(ap)
    add_gnn_args(ap)
    ap.add_argument("--model", default="all",
                    choices=["softmax", "ovr", "cca", "gnn", "classical", "all"],
                    help="'classical' = the three non-graph models; 'all' adds the GNN "
                         "(which needs --graphs)")
    ap.add_argument("--graphs", default=None,
                    help="graph dataset from graph/build_dataset.py; required for the GNN")
    ap.add_argument("--ncomp", type=int, default=None,
                    help=f"PCA components; per-model defaults {DEFAULT_NCOMP}")
    args = ap.parse_args()

    names = {"all": list(MODELS), "classical": CLASSICAL}.get(args.model, [args.model])
    if "gnn" in names and not args.graphs:
        raise SystemExit(
            "ERROR: --model {} needs --graphs (the GNN reads the graph dataset, not the\n"
            "       flat connectomes). Build it with graph/build_dataset.py, or use\n"
            "       --model classical to score only the three non-graph models."
            .format(args.model))

    np.random.seed(SEED)
    X, C, y, sids = load_features(args.conn, args.labels, args.cog, args.require_real)
    ctx = {"X": X, "C": C, "y": y, "args": args, "graphs": None}

    if "gnn" in names:
        graphs, y_graphs, sids_graphs = load_graphs(args.graphs)
        # fold k must hold out the same people for every model, or the table is meaningless
        check_same_cohort(sids, sids_graphs, "connectomes", "graph dataset")
        assert np.array_equal(y, y_graphs), "labels disagree between connectomes and graphs"
        ctx["graphs"] = graphs

    results = [run_model(n, ctx, args) for n in names]

    if len(results) > 1:
        print(f"\n=== RQ1 imaging-only models "
              f"({args.folds} x {100*(1-args.test_size):.0f}/{100*args.test_size:.0f} splits, "
              f"{len(y)} subjects) ===")
        print(f"{'model':10s}{'bal-acc':>9s}{'std':>8s}")
        for r in sorted(results, key=lambda r: -r["balanced_accuracy"]):
            tag = "  <- graph model" if r["model"] == "gnn" else ""
            print(f"{r['model']:10s}{r['balanced_accuracy']:>9.3f}{r['std']:>8.3f}{tag}")


if __name__ == "__main__":
    main()
