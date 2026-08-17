import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def network_of(label):
    m = re.search(r"(Vis|SomMot|DorsAttn|SalVentAttn|Limbic|Cont|Default)", str(label))
    return m.group(1) if m else "Other"


def net_matrix(fc, nets, order):
    n = len(order)
    M = np.full((n, n), np.nan)
    for a, na in enumerate(order):
        ia = np.where(nets == na)[0]
        for b, nb in enumerate(order):
            ib = np.where(nets == nb)[0]
            if len(ia) and len(ib):
                M[a, b] = fc[np.ix_(ia, ib)].mean()
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--n-rois", type=int, default=100)
    ap.add_argument("--labels-csv", default=None,
                    help="combined_labels.csv (Phase 2) — gives each region its network, "
                         "including 'Subcortical'. If omitted, Schaefer names are parsed.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from nilearn.datasets import fetch_atlas_schaefer_2018

    os.makedirs(args.out, exist_ok=True)
    label_map = pd.read_csv(args.labels).set_index("participant_id")["diagnosis"].to_dict()

    subs, X, y, fcs = [], [], [], []
    for f in sorted(glob.glob(f"{args.conn}/sub-*_fc.npy")):
        sid = os.path.basename(f).replace("_fc.npy", "")
        dx = label_map.get(sid)
        if dx not in ("CN", "MCI", "AD"):
            continue
        fc = np.nan_to_num(np.load(f))
        iu = np.triu_indices(fc.shape[0], k=1)
        subs.append(sid); X.append(fc[iu]); y.append(dx); fcs.append(fc)
    X = np.array(X); y = np.array(y)
    counts = {d: int((y == d).sum()) for d in ["CN", "MCI", "AD"]}
    print(f"{len(subs)} subjects | {counts}")

    # --- 1. 2D embedding coloured by diagnosis ---
    Xs = np.nan_to_num(StandardScaler().fit_transform(X))
    Xp = PCA(n_components=min(50, len(subs) - 1)).fit_transform(Xs)
    emb = TSNE(n_components=2, perplexity=min(30, len(subs) // 3), init="pca",
               random_state=0).fit_transform(Xp)
    colors = {"CN": "tab:green", "MCI": "tab:orange", "AD": "tab:red"}
    plt.figure(figsize=(6, 5))
    for d in ["CN", "MCI", "AD"]:
        m = y == d
        plt.scatter(emb[m, 0], emb[m, 1], s=14, c=colors[d], alpha=0.7, label=f"{d} ({m.sum()})")
    plt.legend(); plt.title("Cohort connectivity (t-SNE)"); plt.xticks([]); plt.yticks([])
    plt.savefig(f"{args.out}/embedding.png", dpi=130, bbox_inches="tight"); plt.close()

    # --- 2. clustering agreement with diagnosis ---
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Xp)
    ari = adjusted_rand_score(y, km)
    print(f"k-means(3) vs diagnosis: adjusted Rand index = {ari:.3f}  (0=chance, 1=perfect)")

    # --- 3. network-level AD vs CN difference ---
    if args.labels_csv:
        ldf = pd.read_csv(args.labels_csv).sort_values("index")
        nets = ldf["network"].to_numpy()
    else:
        atlas = fetch_atlas_schaefer_2018(n_rois=args.n_rois, yeo_networks=7, resolution_mm=2)
        labs = [l.decode() if isinstance(l, bytes) else l for l in atlas.labels]
        nets = np.array([network_of(l) for l in labs[-args.n_rois:]])
    order = [n for n in NETS + ["Subcortical", "Other"] if n in set(nets)]

    cn = np.nanmean([net_matrix(fc, nets, order) for fc, d in zip(fcs, y) if d == "CN"], axis=0)
    ad = np.nanmean([net_matrix(fc, nets, order) for fc, d in zip(fcs, y) if d == "AD"], axis=0)
    diff = ad - cn
    plt.figure(figsize=(6, 5))
    plt.imshow(diff, cmap="RdBu_r", vmin=-0.1, vmax=0.1)
    plt.xticks(range(len(order)), order, rotation=45, ha="right"); plt.yticks(range(len(order)), order)
    plt.colorbar(label="AD - CN mean connectivity")
    plt.title("Network connectivity: AD minus CN"); plt.tight_layout()
    plt.savefig(f"{args.out}/network_diff.png", dpi=130, bbox_inches="tight"); plt.close()

    iu = np.triu_indices(len(order))
    pairs = sorted((diff[a, b], f"{order[a]}-{order[b]}") for a, b in zip(*iu))
    print("\nBiggest AD<CN connectivity drops (network pairs):")
    for v, name in pairs[:5]:
        print(f"  {name}: {v:+.3f}")
    print(f"\nfigures -> {args.out}/embedding.png, network_diff.png")


if __name__ == "__main__":
    main()
