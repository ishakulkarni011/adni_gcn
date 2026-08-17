import argparse
import glob
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--labels-csv", required=True, help="combined_labels.csv (region names)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    label_map = pd.read_csv(args.labels).set_index("participant_id")["diagnosis"].to_dict()
    names = pd.read_csv(args.labels_csv).sort_values("index")["name"].to_numpy()

    subs, X, y = [], [], []
    for f in sorted(glob.glob(f"{args.conn}/sub-*_nodes.npy")):
        sid = os.path.basename(f).replace("_nodes.npy", "")
        dx = label_map.get(sid)
        if dx not in ("CN", "MCI", "AD"):
            continue
        subs.append(sid); X.append(np.load(f)); y.append(dx)
    X = np.array(X); y = np.array(y)
    print(f"{len(subs)} subjects | {dict(zip(*np.unique(y, return_counts=True)))}\n")

    cn = X[y == "CN"].mean(0)
    ad = X[y == "AD"].mean(0)
    diff = cn - ad  # positive = lower GM in AD = atrophy

    # top atrophied regions
    order = np.argsort(diff)[::-1]
    print("Top 8 regions with most AD atrophy (CN - AD gray matter):")
    for i in order[:8]:
        print(f"  {names[i]:22s} CN={cn[i]:.3f} AD={ad[i]:.3f}  diff={diff[i]:+.3f}")

    # highlight the AD-critical subcortical structures
    key = ["Hippocampus", "Amygdala"]
    idx = [i for i, n in enumerate(names) if any(k in n for k in key)]
    print("\nMedial-temporal structures (GM by group):")
    print(f"  {'region':20s}{'CN':>8s}{'MCI':>8s}{'AD':>8s}")
    mci = X[y == "MCI"].mean(0)
    for i in idx:
        print(f"  {names[i]:20s}{cn[i]:>8.3f}{mci[i]:>8.3f}{ad[i]:>8.3f}")

    # bar figure for the subcortical structures
    fig, ax = plt.subplots(figsize=(8, 4))
    labs = [names[i] for i in idx]
    w = 0.25
    for j, (g, gm) in enumerate([("CN", cn), ("MCI", mci), ("AD", ad)]):
        ax.bar(np.arange(len(idx)) + j * w, [gm[i] for i in idx], w, label=g)
    ax.set_xticks(np.arange(len(idx)) + w)
    ax.set_xticklabels(labs, rotation=45, ha="right")
    ax.set_ylabel("mean gray-matter density"); ax.legend(); ax.set_title("Subcortical atrophy by group")
    fig.tight_layout()
    fig.savefig(f"{args.out}/node_atrophy.png", dpi=130, bbox_inches="tight")
    print(f"\nfigure -> {args.out}/node_atrophy.png")


if __name__ == "__main__":
    main()
