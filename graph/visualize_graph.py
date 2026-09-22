# Render one subject's brain graph on a glass brain: nodes at region centroids
# coloured by grey matter, edges the correlations the graph keeps.
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser(
        description="Plot one subject's brain graph on a glass brain.")
    ap.add_argument("--conn", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--atlas", default=None,
                    help="labels image (e.g. atlas/combined_atlas.nii.gz). Without "
                         "it, Schaefer-100 is fetched, which is cortex only.")
    ap.add_argument("--n-rois", type=int, default=100,
                    help="Schaefer parcel count, used only when --atlas is absent")
    ap.add_argument("--edge-threshold", default="80%",
                    help="keep the strongest edges; '80%%' keeps the top 20%%, "
                         "matching the pipeline's edge density")
    ap.add_argument("--title", default=None,
                    help="optional figure title. Left off by default so no "
                         "participant identifier is burned into the image.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nilearn.plotting import plot_connectome, find_parcellation_cut_coords

    fc = np.load(f"{args.conn}/sub-{args.subject}_fc.npy")
    nodes = np.load(f"{args.conn}/sub-{args.subject}_nodes.npy")

    # Without --atlas this falls back to Schaefer-100, which is cortex only.
    if args.atlas:
        labels_img = args.atlas
    else:
        from nilearn.datasets import fetch_atlas_schaefer_2018
        labels_img = fetch_atlas_schaefer_2018(
            n_rois=args.n_rois, yeo_networks=7, resolution_mm=2).maps
    coords = find_parcellation_cut_coords(labels_img)  # (N, 3) region centroids

    # A size mismatch means the connectome was built from a different atlas.
    if len(coords) != fc.shape[0]:
        raise SystemExit(
            f"ERROR: atlas has {len(coords)} regions but the connectome is "
            f"{fc.shape[0]}x{fc.shape[0]}.\n"
            "       Pass the same --atlas that graph/build_connectomes.py used "
            "(atlas/combined_atlas.nii.gz for the 114-region graph).")

    norm = (nodes - nodes.min()) / (np.ptp(nodes) + 1e-9)
    node_colors = plt.cm.viridis(norm)  # dark = low grey matter (atrophy)

    display = plot_connectome(
        fc, coords,
        edge_threshold=args.edge_threshold,
        node_color=node_colors,
        node_size=40,
        edge_cmap="RdBu_r", edge_vmin=-1, edge_vmax=1,
        title=args.title,
    )
    out = f"{args.out}/sub-{args.subject}_connectome.png"
    display.savefig(out, dpi=200)
    display.close()
    print(f"saved {out}")
    print(f"  {len(coords)} region-nodes (colour = grey matter), "
          f"edges above {args.edge_threshold}")


if __name__ == "__main__":
    main()
