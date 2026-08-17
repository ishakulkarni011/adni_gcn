# Multimodal GCN for Alzheimer's Detection & Prediction (ADNI)

A multimodal **Graph Convolutional Network** that fuses structural T1-MRI and
resting-state fMRI (as a brain connectivity graph) with cognitive test scores, on
[ADNI](https://adni.loni.usc.edu) data, for two tasks:

- **RQ1 — Diagnosis:** classify each subject as CN / MCI / AD.
- **RQ2 — Prognosis:** predict which MCI subjects convert to AD (no fixed time window).

Each subject becomes a 114-region brain graph: **nodes = grey-matter features (T1)**,
**edges = functional connectivity (fMRI)**. A late-fusion GNN combines the graph with a
small cognitive-score branch. Headline finding: *imaging helps diagnose present disease
(RQ1) but does not forecast conversion (RQ2) — cognition forecasts the future.*

## Data access
ADNI data is restricted by a Data Use Agreement and is **not** included. Apply at
https://adni.loni.usc.edu and supply your own DICOM images and clinical tables
(`DXSUM.csv`, `ADAS.csv`, `NEUROBAT.csv`, `FAQ.csv`, `MMSE.csv`, `CDR.csv`,
`PTDEMOG.csv`, `APOERES.csv`, plus the image-metadata export). All data paths are
command-line arguments — nothing is hard-coded. The `.gitignore` blocks every data type.

## Repository layout
```
adni_gcn/
├── data_prep/     cohort selection, diagnosis labels, cognitive features
├── bids/          DICOM → BIDS conversion (+ dcm2bids configs, adni_paths.py)
├── graph/         parcellation atlas, connectomes, graph dataset
├── rq1/           diagnosis GNN (CN/MCI/AD)
├── rq2/           conversion GNN (MCI → AD, follow-up sweep)
├── analysis/      cohort stats, Excel exports, and all result figures (plot_*.py)
├── hpc/           SLURM scripts (fMRIPrep, BIDS conversion)
└── requirements.txt
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

**1. Cohort + labels + cognition** (`data_prep/`)
```bash
python data_prep/pair_cohort.py     --meta adni_meta.csv --out cohort_pairs.csv
python data_prep/make_labels.py     --cohort cohort_pairs.csv --dxsum DXSUM.csv --out labels.csv
python data_prep/make_cognitive.py  --cohort cohort_pairs.csv --cog-dir cognitive --out cognitive_features.csv
```

**2. DICOM → BIDS** (`bids/`) — `adni_paths.py` is imported by `convert_pairs_to_bids.py`; keep them together.
```bash
python bids/convert_pairs_to_bids.py --cohort cohort_pairs.csv --adni-root ADNI --bids-out bids --config bids/dcm2bids_config.json
```

**3. Preprocessing (fMRIPrep)** — HPC, see `hpc/run_fmriprep.slurm`. Produces `derivatives/`.

**4. Graph dataset** (`graph/`)
```bash
python graph/build_combined_atlas.py --out atlas
python graph/build_connectomes.py    --deriv derivatives --out connectomes --atlas atlas/combined_atlas.nii.gz
python graph/build_dataset.py        --conn connectomes --labels labels.csv --cog cognitive_features.csv --require-real ADAS13 --out graphs
```

**5. RQ1 — diagnosis GNN** (`rq1/`) — repeated 60/40 stratified splits.
```bash
python rq1/train_gnn.py --graphs graphs --mode all --test-size 0.4 --folds 5 --epochs 100
```

**6. RQ2 — conversion GNN** (`rq2/`) — reuses the RQ1 connectomes; sweep the follow-up rule.
```bash
python rq2/make_labels.py    --labels labels.csv --dxsum DXSUM.csv --cog cognitive_features.csv --min-followup 24 --out rq2_labels_24mo.csv
python rq2/build_dataset.py  --labels rq2_labels_24mo.csv --conn connectomes --cog cognitive_features.csv --out rq2_graphs_24mo
python rq2/train.py          --graphs rq2_graphs_24mo --mode all --test-size 0.4 --folds 5 --epochs 100 --save-preds
```
Repeat `make_labels.py` with `--min-followup 12/36/48` for the full sweep.

## Analysis & figures (`analysis/`)
```bash
python analysis/plot_results.py                                   # RQ1 bars + RQ2 line
python analysis/plot_rq1_confusion.py                             # RQ1 confusion heatmaps
python analysis/plot_rq1_paradox.py                              # features-vs-accuracy
python analysis/plot_boundary_panels.py --dir preds              # RQ2 distance-to-boundary (needs --save-preds CSVs)
python analysis/export_cognitive_excel.py --labels labels.csv --cog cognitive_features.csv --out cognitive_data.xlsx
python analysis/make_baseline_excel.py --out model_baseline.xlsx
```
Figures are written to `figures/` (git-ignored). All use a colorblind-safe palette.

## Results (indicative)

**RQ1 — diagnosis** (n = 574: 349 CN / 164 MCI / 61 AD; balanced accuracy over 5×60/40 splits):

| Model | Balanced accuracy |
|---|---|
| Imaging | 0.53 |
| Cognition | 0.70 |
| Fusion | **0.72** |

Per-class recall: fusion detects AD best (88% vs cognition 81%).

**RQ2 — MCI→AD conversion** (13 converters; cohort size depends on required follow-up; AUC):

| Follow-up | People | Cognition | Imaging | Fusion |
|---|---|---|---|---|
| 12 mo | 65 | 0.70 | 0.46 | 0.71 |
| 24 mo | 36 | **0.83** | 0.50 | 0.81 |
| 36 mo | 25 | 0.89 | 0.49 | 0.91 |
| 48 mo | 18 | 0.67 | 0.47 | 0.71 |

**Takeaway:** imaging helps *diagnosis* (fusion > cognition on AD detection) but not
*prognosis* (imaging stays at chance across all follow-up windows); baseline cognition
forecasts conversion best. RQ2 is an indicative pilot — the ADNI resting-fMRI conversion
cohort is capped at ~13 converters — so RQ1 (574) carries the main quantitative weight.

## Notes
- Reproducible: fixed seed, stratified splits, per-fold standardization (no leakage),
  inverse-frequency class weighting for imbalance.
- `build_dataset.py --require-real ADAS13` keeps only subjects with a real (non-imputed)
  ADAS, so RQ1 and RQ2 use the same clean cohort.
- All scripts are CLI-driven; run any with `-h` for options.
