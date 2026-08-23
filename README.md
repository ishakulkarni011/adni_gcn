# Multimodal GCN for Alzheimer's Detection & Prediction (ADNI)

An end-to-end, reproducible pipeline that turns raw [ADNI](https://adni.loni.usc.edu)
DICOM archives into subject-level brain graphs, and a **multimodal Graph Convolutional
Network** that fuses structural T1-MRI, resting-state fMRI connectivity, and cognitive
test scores to answer two clinically distinct questions:

- **RQ1 — Diagnosis:** classify each subject as CN / MCI / AD.
- **RQ2 — Prognosis:** predict which MCI subjects convert to AD.

Each subject becomes a **114-region brain graph**: nodes are grey-matter features (T1),
edges are functional connectivity (fMRI). A late-fusion GNN combines the graph with a
small cognitive-score branch.

> **Headline finding.** Imaging helps *diagnose* present disease but does not *forecast*
> conversion — cognition forecasts the future.

---

## Table of contents

- [Data access](#data-access) · [Setup](#setup) · [Quickstart](#quickstart)
- [Repository layout](#repository-layout)
- [The pipeline](#the-pipeline) — [1. Cohort](#stage-1--cohort-labels-and-cognition) ·
  [2. BIDS](#stage-2--dicom--bids) · [3. fMRIPrep](#stage-3--preprocessing-fmriprep) ·
  [4. Connectomes](#stage-4--atlas-and-connectomes) ·
  [5. Graphs](#stage-5--graph-dataset) · [6. Training](#stage-6--training)
- [RQ1 — diagnosis](#rq1--diagnosis) · [RQ2 — conversion](#rq2--conversion)
- [Analysis & figures](#analysis--figures) · [Results](#results)
- [Methodology notes](#methodology-notes) · [Limitations](#limitations)
- [Troubleshooting](#troubleshooting) · [Citation](#citation-and-acknowledgement)

---

## Data access

ADNI data are restricted by a Data Use Agreement and are **not** included in this
repository. Apply at <https://adni.loni.usc.edu> and supply your own:

| What | Where it comes from | Used by |
|---|---|---|
| DICOM image archives | IDA download | `bids/` |
| Image metadata export (`adni_new.csv`) | IDA "Advanced Search" → CSV | `data_prep/pair_cohort.py` |
| `DXSUM.csv` | ADNI study data | diagnosis + conversion labels |
| `ADAS.csv`, `NEUROBAT.csv`, `FAQ.csv`, `MMSE.csv`, `CDR.csv` | ADNI study data | cognitive features |
| `PTDEMOG.csv`, `APOERES.csv` | ADNI study data | age, education, APOE4 |

Every data path is a command-line argument — nothing is hard-coded. The `.gitignore`
blocks every data type (`*.csv`, `*.nii*`, `*.npy`, `*.pt`, `*.xlsx`, `derivatives*/`,
`connectomes*/`, `graphs*/`, `ADNI*/`, …) so data cannot be committed by accident.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python ≥ 3.10. `torch` and `torch_geometric` should be installed for your
platform/CUDA combination — see the [PyG install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
if the plain `pip install` does not match your hardware. fMRIPrep (stage 3) runs from a
container on HPC and is not a Python dependency of this repo.

## Quickstart

Stages 1–4 prepare the data and run **once** (fMRIPrep is HPC-bound and takes hours per
subject). Once you have `connectomes/`, `labels.csv` and `cognitive_features.csv`, the
whole RQ1 modelling loop is one command:

```bash
./rq1/run_pipeline.sh                     # graph dataset → GNN → imaging-only comparison
./rq1/run_pipeline.sh gnn baselines       # re-train on an existing graphs/ dir
```

Full stage-by-stage detail for RQ1: **[rq1/README.md](rq1/README.md)**.

---

## Repository layout

```
adni_gcn/
├── data_prep/     cohort selection, diagnosis labels, cognitive features
├── bids/          DICOM → BIDS conversion (+ dcm2bids configs)
├── graph/         parcellation atlas, connectomes, graph dataset
├── rq1/           diagnosis: GNN + imaging-only baselines  ← see rq1/README.md
├── rq2/           conversion: GNN + follow-up sweep
├── analysis/      cohort stats, Excel exports, result figures
├── hpc/           SLURM scripts (BIDS conversion, fMRIPrep)
└── requirements.txt
```

<details>
<summary><b>Every script, and what it does</b> (click to expand)</summary>

### `data_prep/` — from metadata export to labels

| Script | Purpose | Key arguments |
|---|---|---|
| `pair_cohort.py` | Classifies each series as T1/fMRI by description regex, picks one series per session (deprioritising `repeat`/`rescan`), joins T1↔fMRI **on the same study date**, keeps the earliest session per subject. Writes `cohort_pairs.csv` + a download ID list. | paths are module constants |
| `select_cohort.py` | Filters an export down to resting-state BOLD series by description match. | `--in --out --visit` |
| `match_t1.py` | Matches T1 series to fMRI series for subjects handled separately. | `--fmri --t1` |
| `make_labels.py` | Maps DXSUM `DIAGNOSIS` → CN/MCI/AD, assigning the visit **nearest in absolute time** to the scan. Records the gap; flags (does not exclude) gaps beyond the tolerance. | `--cohort --dxsum --out --max-gap-days` |
| `make_cognitive.py` | Extracts ADAS13, RAVLT-delayed, FAQ, MMSE, CDR-SB, LM-delayed at the nearest visit, plus age, education and APOE4 count. | `--cohort --cog-dir --out` |
| `make_manifest.py` | Inventories fMRIPrep derivatives per subject. | `--cohort --deriv-root --space --out` |

### `bids/` — DICOM → BIDS

| Script | Purpose | Key arguments |
|---|---|---|
| `convert_pairs_to_bids.py` | Runs dcm2bids over the paired cohort; supports chunking for SLURM arrays. | `--cohort --config --adni-root --bids-out --subject --chunk --of` |
| `add_t1_to_bids.py` | Adds T1 scans to an existing BIDS tree. | `--cohort --adni-root --t1-root --bids-out --config` |
| `adni_paths.py` | Resolves ADNI's nested DICOM directory layout. Imported by the converters — keep it alongside them. | — |
| `qc_bids.py` | Post-conversion QC: acquisition matrices, TRs, volume counts. Compares each run against **its own protocol family**, not the cohort median, so a truncated multiband run cannot hide. | `--bids --csv` |
| `dcm2bids_config*.json` | Series-description → BIDS entity mapping (`*fMRI*`/`*fcMRI*` → `task-rest_bold`; `*MPRAGE*`/`*MP-RAGE*`/`*FSPGR*` → `T1w`). | — |

### `graph/` — atlas, connectomes, graphs

| Script | Purpose | Key arguments |
|---|---|---|
| `build_combined_atlas.py` | Builds the 114-region atlas: Schaefer-2018 100 cortical parcels (7 Yeo networks, 2 mm) + 14 Harvard-Oxford subcortical structures (thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens × 2 hemispheres), resampled onto the Schaefer grid. Emits a label table with network assignment. | `--n-rois --out` |
| `build_connectomes.py` | Per subject: extracts regional BOLD time series (confound-cleaned), computes the Pearson correlation matrix, and the mean grey-matter probability per region. Writes `sub-*_fc.npy` and `sub-*_nodes.npy`. | `--deriv --out --n-rois --atlas` |
| `build_dataset.py` | Turns connectomes + labels + cognition into PyTorch-Geometric graphs. Sparsifies edges to a target density, applies the `--require-real` cohort filter, median-imputes remaining cognitive gaps and records a missingness vector. | `--conn --labels --cog --edge-density --require-real --out` |
| `build_graph.py`, `make_connectivity.py`, `make_node_features.py` | Single-subject equivalents, useful for inspection and debugging. | `--subject …` |
| `visualize_graph.py` | Renders one subject's thresholded graph. | `--conn --subject --edge-threshold --out` |

### `rq1/` — diagnosis · see **[rq1/README.md](rq1/README.md)**

| Script | Purpose |
|---|---|
| `run_pipeline.sh` | Staged runner: `dataset → gnn → baselines`, every path an env var, per-stage logs. |
| `common.py` | Shared cohort loader, split scheme, seed and CLI args — the guarantee that every model is scored on identical folds. |
| `train_gnn.py` | The multimodal GCN. `--mode imaging|cognition|fusion|all`. |
| `train_baselines.py` | Imaging-only comparison: `--model softmax|ovr|cca|gnn|classical|all`. |

### `rq2/` — conversion

| Script | Purpose | Key arguments |
|---|---|---|
| `make_labels.py` | Builds pMCI/sMCI labels. Converters kept regardless of follow-up; stable subjects require a minimum follow-up; insufficiently-followed subjects are **discarded, not counted as negatives**. | `--labels --dxsum --cog --min-followup --keep-imputed-adas --out` |
| `build_dataset.py` | RQ2 graph dataset, reusing the RQ1 connectomes. | `--labels --conn --cog --edge-density --out` |
| `train.py` | GATv2-based conversion GNN; pools predictions across folds before computing AUC. | `--graphs --mode --test-size --folds --epochs --save-preds …` |
| `make_baseline.py` | Cognition-only reference model. | `--labels --cog --graphs --out` |

### `analysis/` — statistics, exports, figures

| Script | Produces |
|---|---|
| `cohort_analysis.py` | Network-level connectivity summaries by diagnostic group |
| `node_atrophy.py` | Per-region grey-matter differences, AD vs CN |
| `plot_results.py` | RQ1 bars and the RQ2 line plot |
| `plot_rq1_confusion.py` | Row-normalised confusion heatmaps (recall) |
| `plot_rq1_paradox.py` | Feature-count vs accuracy |
| `plot_rq1_explainer.py` | Pipeline/architecture schematic |
| `plot_boundary.py`, `plot_boundary_panels.py` | RQ2 distance-to-boundary margins (needs `--save-preds`) |
| `export_*_excel.py`, `make_baseline_excel.py` | Spreadsheet exports of the cohort and features |

### `hpc/` — cluster jobs

| Script | Purpose |
|---|---|
| `convert_bids.slurm` | DICOM→BIDS as a chunked SLURM array (stride-sliced so one task does not stall on all the large series). |
| `run_fmriprep.slurm` | fMRIPrep via Apptainer, one subject per array task, 4 cores / 16 GB / 23 h. |

</details>

---

## The pipeline

```
ADNI DICOMs + clinical CSVs
        │
  1. data_prep/  ──►  cohort_pairs.csv · labels.csv · cognitive_features.csv
        │
  2. bids/       ──►  bids/                      (BIDS dataset)
        │
  3. hpc/        ──►  derivatives/               (fMRIPrep)   [HPC, hours/subject]
        │
  4. graph/      ──►  atlas/ · connectomes/      (*_fc.npy, *_nodes.npy)
        │
        ├──────────────────────────────┐
  5. graph/build_dataset.py            │  baselines read connectomes directly
        ──►  graphs/ (one .pt/subject) │
        │                              │
  6. rq1/train_gnn.py ◄────────────────┴──►  rq1/train_baselines.py
     rq2/train.py
```

### Stage 1 — cohort, labels and cognition

```bash
python data_prep/pair_cohort.py                                             # → cohort_pairs.csv
python data_prep/make_labels.py    --cohort cohort_pairs.csv --dxsum DXSUM.csv \
                                   --out labels.csv
python data_prep/make_cognitive.py --cohort cohort_pairs.csv --cog-dir cognitive \
                                   --out cognitive_features.csv
```

`pair_cohort.py` requires T1 and rs-fMRI to share a **study date**, so the interval
between modalities is zero by construction. Only the earliest qualifying session per
subject is kept, so no subject appears twice in any split.

### Stage 2 — DICOM → BIDS

```bash
python bids/convert_pairs_to_bids.py --cohort cohort_pairs.csv --adni-root ADNI \
       --bids-out bids --config bids/dcm2bids_config.json
python bids/qc_bids.py --bids bids --csv bids_qc.csv
```

On a cluster, use `sbatch hpc/convert_bids.slurm` (chunked array).

### Stage 3 — preprocessing (fMRIPrep)

```bash
sbatch hpc/run_fmriprep.slurm            # → derivatives/
```

Key choices, all visible in the SLURM script:

- **Output space** `MNI152NLin2009cAsym:res-2` — one common space, required because the
  atlas is defined there and node features must be comparable across subjects.
- **`--fs-no-reconall`** — FreeSurfer's surface stream is disabled to fit the compute
  allocation. Consequence: **no cortical thickness**, which is why each node carries a
  single volumetric grey-matter scalar rather than a richer feature vector.
- **`--stop-on-first-crash`** — attrition is explicit and countable rather than silent.

### Stage 4 — atlas and connectomes

```bash
python graph/build_combined_atlas.py --out atlas
python graph/build_connectomes.py    --deriv derivatives --out connectomes \
       --atlas atlas/combined_atlas.nii.gz
```

Confounds are regressed here (not in fMRIPrep) using nilearn's `simple` denoising
strategy. Time series are z-scored per region; the correlation matrix has its diagonal
zeroed. Node features are mean grey-matter probability per region, left **unstandardised**
— standardisation happens per training fold, so it cannot leak.

### Stage 5 — graph dataset

```bash
python graph/build_dataset.py --conn connectomes --labels labels.csv \
       --cog cognitive_features.csv --edge-density 0.2 --require-real ADAS13 --out graphs
```

- **Edges**: top 20 % of \|correlation\| retained; \|r\| becomes the message-passing weight
  (magnitude contributes, sign does not).
- **`--require-real ADAS13`**: subjects without a genuine ADAS13 are excluded rather than
  imputed, since ADAS13 carries most of the cognition arm's signal. Remaining gaps are
  median-imputed **and** flagged in a parallel missingness vector given to the model, so
  absence is information rather than a silent substitution.

### Stage 6 — training

See [RQ1](#rq1--diagnosis) and [RQ2](#rq2--conversion) below.

---

## RQ1 — diagnosis

```bash
./rq1/run_pipeline.sh                                    # everything

python rq1/train_gnn.py --graphs graphs --mode all --test-size 0.4 --folds 5 --epochs 100
python rq1/train_baselines.py --conn connectomes --labels labels.csv \
       --cog cognitive_features.csv --graphs graphs --model all
```

**Architecture.** Two `GCNConv` layers (1 → 64 → 64) with ReLU, dropout and
edge-weighted message passing, then global mean pooling to a 64-d graph embedding. The
cognitive branch is an MLP over 12 inputs (6 scores + 6 missingness indicators) → 64-d.
Late fusion concatenates both (128-d) into `Linear(128→64) → ReLU → Dropout →
Linear(64→3)`. The `--mode` switch selects which branches contribute, so all three
modality arms share one implementation, one schedule and one seed.

**Baselines.** All imaging-only, on the flattened connectome upper triangle plus node
features (~6,600-d), standardised and PCA-reduced **inside each training fold**:
`softmax` (PCA 20), `ovr` (PCA 20), `cca` (PCA 50 → CCA 6 against cognition).
`--model gnn` calls the *same* `train_fold()` the main GNN uses, so it reproduces
`train_gnn.py --mode imaging` exactly.

Full detail: **[rq1/README.md](rq1/README.md)**.

## RQ2 — conversion

```bash
python rq2/make_labels.py   --labels labels.csv --dxsum DXSUM.csv \
       --cog cognitive_features.csv --min-followup 24 --out rq2_labels_24mo.csv
python rq2/build_dataset.py --labels rq2_labels_24mo.csv --conn connectomes \
       --cog cognitive_features.csv --out rq2_graphs_24mo
python rq2/train.py         --graphs rq2_graphs_24mo --mode all --test-size 0.4 \
       --folds 5 --epochs 100 --save-preds
```

Repeat with `--min-followup 12/36/48` for the full sweep.

**Label definition is deliberately asymmetric.** A converter (pMCI) is any subject with a
later dementia diagnosis, kept regardless of follow-up length — an observed conversion is
not made less certain by a short record. A stable subject (sMCI) requires a *minimum*
follow-up, because absence of observed conversion is only evidence of stability if the
subject was watched long enough. Subjects failing that test are **discarded, not counted
as negatives**, which is why cohort size falls as the window lengthens.

**Architecture.** GATv2 (4 heads) with mean+max pooling and a binary head. Predictions are
**pooled across folds** before computing AUC: with ~5 converters per test fold, a per-fold
AUC is dominated by which converters happened to land where.

---

## Analysis & figures

```bash
python analysis/plot_results.py                       # RQ1 bars + RQ2 line
python analysis/plot_rq1_confusion.py                 # RQ1 confusion heatmaps
python analysis/plot_rq1_paradox.py                   # features-vs-accuracy
python analysis/plot_boundary_panels.py --dir preds   # RQ2 margins (needs --save-preds)
python analysis/node_atrophy.py --conn connectomes --labels labels.csv --out atrophy.csv
```

Figures are written to `figures/` (git-ignored) using a colourblind-safe palette.

> ⚠️ **Known issue.** `plot_rq1_confusion.py` and `plot_rq1_paradox.py` currently carry
> their numbers as hard-coded literals rather than reading them from a training run. If
> you re-train, these figures will silently keep the old values. Re-check them against
> fresh output before using them anywhere that matters.

---

## Results

### RQ1 — diagnosis (n = 574: 349 CN / 164 MCI / 61 AD; balanced accuracy, 5 × 60/40 splits)

**Modality ablation** — one architecture, three input configurations:

| Arm | Balanced accuracy |
|---|---|
| Imaging | 0.53 |
| Cognition | 0.70 |
| **Fusion** | **0.72** |

Per-class recall: fusion detects AD best (**88 %** vs 81 % for cognition alone). The
overall fusion-over-cognition margin is +0.02 and should be read against fold-to-fold
variation before being called an improvement; the AD-recall result is the more defensible
claim.

### RQ2 — MCI→AD conversion (13 converters; AUC)

| Follow-up | n | Cognition | Imaging | Fusion |
|---|---|---|---|---|
| 12 mo | 64 ‡ | 0.70 | 0.46 | 0.71 |
| 24 mo | 36 | **0.83** | 0.50 | 0.81 |
| 36 mo | 25 | 0.89 | 0.49 | 0.91 |
| 48 mo | 18 | 0.67 | 0.47 | 0.71 |

‡ The 12-month cohort appears as both 64 and 65 across earlier runs — regenerate and
reconcile before citing.

**Takeaway.** Imaging helps *diagnosis* but not *prognosis*: the imaging arm sits at
chance at every follow-up window, and that null is stable across all four cohort
definitions. Baseline cognition forecasts conversion best. RQ2 is an indicative pilot —
ADNI's resting-fMRI conversion cohort caps at ~13 converters — so RQ1 (n = 574) carries
the main quantitative weight.

---

## Methodology notes

- **No leakage.** Scaling, PCA and the CCA projection are fitted inside the training fold
  only; the GNN standardises node and cognitive features per fold. This is why some
  numbers here are lower than published results that fit these steps on the full dataset.
- **Identical folds everywhere.** `rq1/common.py` holds the cohort filter, the seed and
  the splitter, so fold *k* holds out the same subjects for every model. Subject IDs are
  cross-checked between the connectomes and the graph dataset before scoring, so a
  dataset built with different settings fails loudly instead of being silently compared.
- **Class imbalance.** CN outnumbers AD ~6:1. The GNN uses inverse-frequency class
  weights, the linear baselines use `class_weight="balanced"`, and **balanced accuracy**
  is the primary metric — plain accuracy is misleading here.
- **One subject, one row.** Only the earliest qualifying session per subject is used, so
  repeated-measures leakage cannot occur.
- **Fixed seed** (`0`) throughout; every script is CLI-driven with no hard-coded paths.

## Limitations

- **Sample size**, especially RQ2's 13 converters — the cohort ceiling is ADNI's
  resting-fMRI-with-follow-up availability, not the analysis.
- **One scalar per node.** `--fs-no-reconall` rules out cortical thickness and
  surface-based morphometry; richer node features are the cheapest likely improvement.
- **Edge sign discarded.** \|r\| is used as the edge weight, so anticorrelation
  contributes magnitude but not direction.
- **Cognition is partly circular for RQ1** — ADAS13, CDR-SB and MMSE inform the clinical
  diagnosis that defines the labels. This does *not* apply to RQ2, where the outcome is a
  future diagnosis.
- **Single session per subject**, no external validation cohort, no early-stopping split.
- **ADNI is a research volunteer cohort** and is not representative of a general clinic
  population.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ERROR: … describe different cohorts` | The graph dataset was built with different settings from the connectomes. Rebuild with `graph/build_dataset.py` using the same `--require-real`. |
| `--model all needs --graphs` | The `gnn` row reads the graph dataset. Pass `--graphs graphs`, or use `--model classical` for the three non-graph models. |
| `torch_geometric` import errors | Install the build matching your torch/CUDA — see the PyG install guide. |
| fMRIPrep tasks time out | Raise `--time` in `hpc/run_fmriprep.slurm`; `--fs-no-reconall` is already set. |
| Few subjects survive `build_dataset.py` | Check the printed skip reasons — usually missing derivatives or a missing real ADAS13. |
| Figures disagree with fresh results | See the known issue under [Analysis & figures](#analysis--figures). |

## Citation and acknowledgement

If you use this code, please cite ADNI as required by the Data Use Agreement — the exact
wording is specified in the DUA and must be reproduced verbatim. Data collection and
sharing for the ADNI project is funded by the National Institute on Aging, the National
Institute of Biomedical Imaging and Bioengineering, and generous contributions from
listed private-sector partners.

Software this pipeline depends on and which should be cited alongside it: fMRIPrep,
dcm2bids/dcm2niix, nilearn, PyTorch Geometric, scikit-learn, and the Schaefer-2018 and
Harvard-Oxford atlases.
