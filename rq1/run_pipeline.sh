#!/usr/bin/env bash
# RQ1 (diagnosis: CN / MCI / AD) -- runs the modelling half of the pipeline end to end.
#
# Stages 1-3 (cohort -> BIDS -> fMRIPrep) are run once, are HPC-bound, and are NOT
# repeated here; see rq1/README.md for their commands. This script picks up from the
# fMRIPrep-derived connectomes and runs:
#
#   dataset    graph/build_dataset.py   connectomes + labels + cognition -> PyG graphs
#   gnn        rq1/train_gnn.py         multimodal GCN, imaging / cognition / fusion
#   baselines  rq1/train_baselines.py   imaging-only softmax / one-vs-rest / CCA / GNN
#
# Usage:
#   ./rq1/run_pipeline.sh                    # all three stages
#   ./rq1/run_pipeline.sh gnn baselines      # re-run modelling on an existing dataset
#   CONN=/data/connectomes EPOCHS=200 ./rq1/run_pipeline.sh
#
# Every setting below is overridable from the environment; paths are never hard-coded.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ---- configuration -----------------------------------------------------------------
CONN="${CONN:-connectomes}"                       # from graph/build_connectomes.py
LABELS="${LABELS:-labels.csv}"                    # from data_prep/make_labels.py
COG="${COG:-cognitive_features.csv}"              # from data_prep/make_cognitive.py
GRAPHS="${GRAPHS:-graphs}"                        # graph dataset (built by stage 1)
RESULTS="${RESULTS:-results/rq1}"                 # stdout of each stage is logged here

EDGE_DENSITY="${EDGE_DENSITY:-0.2}"               # keep the top 20% of |correlation| edges
REQUIRE_REAL="${REQUIRE_REAL:-ADAS13}"            # exclude subjects with an imputed ADAS13
TEST_SIZE="${TEST_SIZE:-0.4}"                     # 60/40 train/test
FOLDS="${FOLDS:-5}"                               # repeated stratified splits
EPOCHS="${EPOCHS:-100}"
BASELINE_MODEL="${BASELINE_MODEL:-all}"           # 'classical' drops the GNN (no graphs needed)
PYTHON="${PYTHON:-python}"
# ------------------------------------------------------------------------------------

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(dataset gnn baselines)

step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }
run()  { printf '  $ %s\n\n' "$*"; "$@" 2>&1 | tee "$RESULTS/$STAGE.log"; }

need_file() {
  [ -e "$1" ] || { echo "ERROR: missing $2: $1" >&2
                   echo "       set it via the environment, e.g. $3=/path/to/it" >&2; exit 1; }
}

mkdir -p "$RESULTS"

for STAGE in "${STAGES[@]}"; do
  case "$STAGE" in
    dataset)
      step "1/3  build graph dataset -> $GRAPHS"
      need_file "$CONN"   "connectomes directory" CONN
      need_file "$LABELS" "labels table"          LABELS
      need_file "$COG"    "cognitive features"    COG
      run "$PYTHON" graph/build_dataset.py \
            --conn "$CONN" --labels "$LABELS" --cog "$COG" \
            --edge-density "$EDGE_DENSITY" --require-real "$REQUIRE_REAL" --out "$GRAPHS"
      ;;
    gnn)
      step "2/3  multimodal GCN (imaging / cognition / fusion)"
      need_file "$GRAPHS" "graph dataset (run the 'dataset' stage first)" GRAPHS
      run "$PYTHON" rq1/train_gnn.py \
            --graphs "$GRAPHS" --mode all \
            --test-size "$TEST_SIZE" --folds "$FOLDS" --epochs "$EPOCHS"
      ;;
    baselines)
      step "3/3  imaging-only model comparison ($BASELINE_MODEL)"
      need_file "$CONN"   "connectomes directory" CONN
      need_file "$LABELS" "labels table"          LABELS
      need_file "$COG"    "cognitive features"    COG
      # the GNN row reads the graph dataset; 'classical' scores only the non-graph models
      # note the ${a[@]+"${a[@]}"} form: bash 3.2 (macOS) errors on an empty array under `set -u`
      GNN_ARG=(--graphs "$GRAPHS")
      if [ "$BASELINE_MODEL" = "classical" ]; then
        GNN_ARG=()
      else
        need_file "$GRAPHS" "graph dataset (run the 'dataset' stage, or set BASELINE_MODEL=classical)" GRAPHS
      fi
      run "$PYTHON" rq1/train_baselines.py \
            --conn "$CONN" --labels "$LABELS" --cog "$COG" --model "$BASELINE_MODEL" \
            ${GNN_ARG[@]+"${GNN_ARG[@]}"} \
            --test-size "$TEST_SIZE" --folds "$FOLDS" --epochs "$EPOCHS" \
            --require-real "$REQUIRE_REAL"
      ;;
    *)
      echo "ERROR: unknown stage '$STAGE' (expected: dataset, gnn, baselines)" >&2; exit 1 ;;
  esac
done

printf '\n\033[1mdone.\033[0m logs in %s/\n' "$RESULTS"
