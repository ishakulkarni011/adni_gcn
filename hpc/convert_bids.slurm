#!/bin/bash
#SBATCH --job-name=adni2bids
#SBATCH --partition=ecsstudents_l4 # same partition the fMRIPrep jobs use.
                                   # `sinfo` lists alternatives; a plain CPU/serial
                                   # partition is a better fit if you have one --
                                   # conversion never touches a GPU.
#SBATCH --account=ecsstudents      # required: your compute account
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2        # dcm2niix is essentially single-threaded
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=1-68               # 68 tasks x ~10 subjects each = 676
#SBATCH --output=logs/adni2bids_%A_%a.out
#SBATCH --error=logs/adni2bids_%A_%a.err

# ---------------------------------------------------------------------------
# DICOM -> BIDS for the 676-subject paired cohort, chunked across array tasks.
# Each task converts a stride-slice of cohort_pairs.csv, so a task that draws
# several big rs-fMRI series isn't stuck behind one that drew all small ones.
#
# Subjects not yet unpacked are skipped, so this is safe to run on zip 1 alone
# and re-run after zip 2 lands -- --clobber makes re-conversion idempotent.
#
# Submit with:  sbatch convert_bids.slurm
# ---------------------------------------------------------------------------

set -euo pipefail

# ===== CONFIG (check these) ================================================
PROJECT=/scratch/$USER/research  # base folder on /scratch
ADNI_ROOT=$PROJECT/ADNI          # the unpacked DICOM tree
BIDS_OUT=$PROJECT/bids           # BIDS dataset to write
CODE=$PROJECT/adni2bids          # this folder, uploaded
VENV=$PROJECT/venv               # from setup_dcm2bids.sh
# ===========================================================================

mkdir -p logs "$BIDS_OUT"

module load python/3.11 2>/dev/null || module load python 2>/dev/null || true
source "$VENV/bin/activate"

echo "Array task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} on $(hostname)"

# -u: unbuffered, so progress streams into the log instead of appearing only
# when the task ends -- the difference between watching a run and guessing.
python -u "$CODE/convert_pairs_to_bids.py" \
  --adni-root "$ADNI_ROOT" \
  --bids-out "$BIDS_OUT" \
  --chunk "${SLURM_ARRAY_TASK_ID}" \
  --of "${SLURM_ARRAY_TASK_COUNT}"

echo "Task ${SLURM_ARRAY_TASK_ID} done"
