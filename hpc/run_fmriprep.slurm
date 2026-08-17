#!/bin/bash
#SBATCH --job-name=fmriprep
#SBATCH --partition=ecsstudents_l4
#SBATCH --account=ecsstudents
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --mem=16G
#SBATCH --time=23:00:00
#SBATCH --array=1-655
#SBATCH --output=logs/fmriprep_%A_%a.out
#SBATCH --error=logs/fmriprep_%A_%a.err

# ---------------------------------------------------------------------------
# fMRIPrep on Iridis, one subject per SLURM array task.
# For a single-subject test, submit with:  sbatch --array=1 run_fmriprep.slurm
# ---------------------------------------------------------------------------
set -euo pipefail

# ===== CONFIG =============================================================
PROJECT=/scratch/$USER/research
BIDS_DIR=$PROJECT/bids
OUT_DIR=$PROJECT/derivatives
WORK_DIR=$PROJECT/work/task_${SLURM_ARRAY_TASK_ID}
FS_LICENSE=$PROJECT/freesurfer_license.txt
SIF=$PROJECT/fmriprep.sif
TEMPLATEFLOW_HOME=$PROJECT/templateflow
SUBJECTS=$PROJECT/adni2bids/subjects_keep.txt
# ==========================================================================

mkdir -p "$OUT_DIR" "$WORK_DIR" logs

SUBJ=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$SUBJECTS")
echo "Array task ${SLURM_ARRAY_TASK_ID}: sub-${SUBJ} on $(hostname)"

module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true

export APPTAINER_TMPDIR="$PROJECT/.apptainer_tmp_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$APPTAINER_TMPDIR"

export APPTAINERENV_TEMPLATEFLOW_HOME=/templateflow

apptainer run --unsquash --cleanenv \
  -B "${BIDS_DIR}":/data:ro \
  -B "${OUT_DIR}":/out \
  -B "${WORK_DIR}":/work \
  -B "${FS_LICENSE}":/opt/freesurfer/license.txt:ro \
  -B "${TEMPLATEFLOW_HOME}":/templateflow \
  "${SIF}" \
  /data /out participant \
  --participant-label "${SUBJ}" \
  --output-spaces MNI152NLin2009cAsym:res-2 \
  --fs-license-file /opt/freesurfer/license.txt \
  --fs-no-reconall \
  --nthreads ${SLURM_NTASKS_PER_NODE} --omp-nthreads ${SLURM_NTASKS_PER_NODE} \
  --mem-mb 12000 \
  --notrack \
  --stop-on-first-crash \
  -w /work

echo "Done sub-${SUBJ}"

rm -rf "$WORK_DIR" "$APPTAINER_TMPDIR"
