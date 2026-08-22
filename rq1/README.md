# RQ1 — Diagnosis (CN / MCI / AD)

Classify each subject's **current** diagnosis from a multimodal brain graph: nodes are
grey-matter features (T1), edges are functional connectivity (resting-state fMRI), late-fused
with a small branch over six cognitive scores.

## Files

| File | What it is |
|---|---|
| `run_pipeline.sh` | **Start here.** Runs the modelling stages end to end; every path is configurable. |
| `common.py` | Shared loader, split scheme, seed, and CLI args. Both models import this so they score the *same* cohort on the *same* folds. |
| `train_gnn.py` | The multimodal GCN. `--mode all` reports imaging / cognition / fusion side by side. |
| `train_baselines.py` | Imaging-only model comparison: `softmax`, `ovr`, `cca`, and `gnn` (the GCN's imaging branch), all on one table. Answers "what does the graph buy us?" |

## The pipeline

Stages 1–3 are run **once** per cohort and are HPC-bound (fMRIPrep takes hours per subject),
so `run_pipeline.sh` deliberately does not repeat them. Stages 4–6 are the loop you iterate on.

```
                     ADNI DICOMs + clinical CSVs
                                 │
  1. cohort ───────────► data_prep/pair_cohort.py        → cohort_pairs.csv
     labels + cognition   data_prep/make_labels.py       → labels.csv
                          data_prep/make_cognitive.py    → cognitive_features.csv
                                 │
  2. BIDS ─────────────► bids/convert_pairs_to_bids.py   → bids/
                                 │
  3. preprocessing ────► hpc/run_fmriprep.slurm          → derivatives/     [HPC]
                                 │
  4. connectomes ──────► graph/build_combined_atlas.py   → atlas/
                          graph/build_connectomes.py     → connectomes/     (*_fc.npy, *_nodes.npy)
                                 │
     ┌───────────────────────────┴───────────────────────────┐
     │                                                       │
  5. graph dataset ────► graph/build_dataset.py         6. baselines read the
     → graphs/ (one .pt per subject)                       connectomes directly
     │                                                       │
  6. train ────────────► rq1/train_gnn.py                rq1/train_baselines.py
                          imaging / cognition / fusion      softmax / ovr / cca / gnn
                                                            (the gnn row also reads graphs/)
```

`run_pipeline.sh` covers the boxed part: stages 5 and 6.

### Stages 1–3 (run once, by hand)

```bash
python data_prep/pair_cohort.py    --meta adni_meta.csv --out cohort_pairs.csv
python data_prep/make_labels.py    --cohort cohort_pairs.csv --dxsum DXSUM.csv --out labels.csv
python data_prep/make_cognitive.py --cohort cohort_pairs.csv --cog-dir cognitive --out cognitive_features.csv

python bids/convert_pairs_to_bids.py --cohort cohort_pairs.csv --adni-root ADNI \
       --bids-out bids --config bids/dcm2bids_config.json

sbatch hpc/run_fmriprep.slurm            # → derivatives/

python graph/build_combined_atlas.py --out atlas
python graph/build_connectomes.py    --deriv derivatives --out connectomes \
       --atlas atlas/combined_atlas.nii.gz
```

### Stages 5–6 (the loop)

```bash
./rq1/run_pipeline.sh                       # dataset → gnn → baselines
./rq1/run_pipeline.sh gnn baselines         # re-train on an existing graphs/ dir
```

Configure by environment variable — nothing is hard-coded:

| Variable | Default | Meaning |
|---|---|---|
| `CONN` | `connectomes` | connectome directory from stage 4 |
| `LABELS` | `labels.csv` | diagnosis labels |
| `COG` | `cognitive_features.csv` | cognitive scores |
| `GRAPHS` | `graphs` | graph dataset (written by the `dataset` stage) |
| `RESULTS` | `results/rq1` | per-stage stdout logs |
| `EDGE_DENSITY` | `0.2` | keep the top 20% of \|correlation\| edges |
| `REQUIRE_REAL` | `ADAS13` | drop subjects whose ADAS13 is imputed |
| `TEST_SIZE` / `FOLDS` | `0.4` / `5` | repeated stratified 60/40 splits |
| `EPOCHS` | `100` | GNN training epochs |
| `BASELINE_MODEL` | `all` | `classical` drops the GNN row (then no graph dataset is needed) |

```bash
CONN=/data/connectomes EPOCHS=200 FOLDS=10 ./rq1/run_pipeline.sh
```

## Running a single model

```bash
python rq1/train_gnn.py --graphs graphs --mode all --test-size 0.4 --folds 5 --epochs 100
python rq1/train_gnn.py --graphs graphs --mode fusion          # one modality only

# all four imaging-only models on one table (the gnn row needs --graphs)
python rq1/train_baselines.py --conn connectomes --labels labels.csv \
       --cog cognitive_features.csv --graphs graphs --model all

python rq1/train_baselines.py --conn connectomes --labels labels.csv \
       --cog cognitive_features.csv --model classical      # skip the GNN row
python rq1/train_baselines.py --conn connectomes --labels labels.csv \
       --cog cognitive_features.csv --model cca --ncomp 8
```

Both take `-h`. Every model in `train_baselines.py` is imaging-only by construction, so the
cognition and fusion numbers come from `train_gnn.py --mode all`.

### The `gnn` row

`--model gnn` is not a reimplementation — it calls `train_gnn.train_fold()` with
`mode="imaging"`, the same function `train_gnn.py` itself uses, and reseeds immediately
beforehand so the result does not depend on which models ran first. It therefore reproduces
`train_gnn.py --mode imaging` exactly, while sitting in the same table as the classical
models. That is the comparison RQ1 rests on: if the GNN does not clear `softmax`/`ovr`/`cca`,
the graph structure is not adding anything over the raw connectome features.

## Why the numbers are comparable

- One cohort filter. `common.load_features()` applies the same `--require-real ADAS13` rule as
  `graph/build_dataset.py`, so the baselines and the GNN see the same subjects. This is
  *checked*, not assumed: `common.check_same_cohort()` compares subject IDs between the
  connectomes and the graph dataset and aborts on any mismatch, so a graph dataset built with
  different settings can never be silently compared against the classical models.
- One split scheme. `common.SEED` and `common.cv_balanced_accuracy()` drive every model, so
  fold *k* holds out the same people for the GNN and for each baseline.
- No leakage. Scaling, PCA, and the CCA projection are fit inside the training fold only;
  the GNN standardizes node and cognitive features per fold in `train_gnn.normalize()`.
- Imbalance handled. CN outnumbers AD ~6:1, so the GNN uses inverse-frequency class weights
  and the baselines use `class_weight="balanced"`. Report **balanced accuracy**, not accuracy.

## Results (n = 574: 349 CN / 164 MCI / 61 AD; 5 × 60/40 splits)

| Model | Balanced accuracy |
|---|---|
| GNN — imaging | 0.53 |
| GNN — cognition | 0.70 |
| **GNN — fusion** | **0.72** |

Per-class recall: fusion detects AD best (88%, vs 81% for cognition alone).

To place that 0.53 in context, run the imaging-only table — it puts the GNN next to the
classical models on identical folds:

```bash
python rq1/train_baselines.py --conn connectomes --labels labels.csv \
       --cog cognitive_features.csv --graphs graphs --model all
```

If the classical models land near the GNN's 0.53, the graph structure is not the bottleneck
and the imaging signal itself is the limit on staging.
