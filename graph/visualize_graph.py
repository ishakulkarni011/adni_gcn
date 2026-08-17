import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--n-rois", type=int, default=100)
    ap.add_argument("--edge-threshold", default="99%",
                    help="show only the strongest edges, e.g. '99%%' keeps the top 1%%")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nilearn.datasets import fetch_atlas_schaefer_2018
    from nilearn.plotting import plot_connectome, find_parcellation_cut_coords

    fc = np.load(f"{args.conn}/sub-{args.subject}_fc.npy")
    nodes = np.load(f"{args.conn}/sub-{args.subject}_nodes.npy")

    atlas = fetch_atlas_schaefer_2018(n_rois=args.n_rois, yeo_networks=7, resolution_mm=2)
    coords = find_parcellation_cut_coords(atlas.maps)  # (N, 3) region centroids

    norm = (nodes - nodes.min()) / (np.ptp(nodes) + 1e-9)
    node_colors = plt.cm.viridis(norm)  # dark = low GM (atrophy), bright = high

    display = plot_connectome(
        fc, coords,
        edge_threshold=args.edge_threshold,
        node_color=node_colors,
        node_size=40,
        edge_cmap="RdBu_r", edge_vmin=-1, edge_vmax=1,
        title=f"sub-{args.subject} brain graph",
    )
    out = f"{args.out}/sub-{args.subject}_connectome.png"
    display.savefig(out, dpi=150)
    display.close()
    print(f"saved {out}")
    print(f"  {args.n_rois} region-nodes (color = gray matter), "
          f"edges = strongest connections above {args.edge_threshold}")


if __name__ == "__main__":
    main()
