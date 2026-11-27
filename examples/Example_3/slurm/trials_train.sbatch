#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=6
#SBATCH --mem=32GB
#SBATCH --time=48:00:00
#SBATCH --output=trial_logs/%x-%j.out
#SBATCH --error=trial_logs/%x-%j.err

# One trial: sbatch --job-name=<name> slurm/trials_train.sbatch <train.yaml> <trial> [previous job id]
# H100 only: 300 epochs of GAIN took ~18h there (200 epochs in 12.2h), so one 48h job is enough.
# Resumes from the trial's latest-epoch=*.ckpt if there is one, so if a run is ever cut short, continue it with
# the same command plus the old job id (only resumes if that job ended in TIMEOUT).

set -euo pipefail

CONFIG=$1
TRIAL=$2
PREV_JOB=${3:-}

# A follow-up segment only continues a time-limited run, never a crashed one
if [[ -n $PREV_JOB ]]; then
    PREV_STATE=$(sacct -j "$PREV_JOB" -X -n -o State | head -n1 | awk '{print $1}')
    if [[ $PREV_STATE != TIMEOUT ]]; then
        echo "Previous segment $PREV_JOB ended as $PREV_STATE, not TIMEOUT: nothing to resume"
        exit 0
    fi
fi

source /home/groups/laurenat/majd/my_conda/anaconda3/etc/profile.d/conda.sh
conda activate acorn
unset PYTHONPATH
ml load devel cuda/12.1.1

cd /home/groups/laurenat/majd/GNN/acorn/examples/Example_3

STAGE_DIR=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['stage_dir'])" "$CONFIG")
ARTIFACTS="${STAGE_DIR%/}/trial_${TRIAL}/artifacts"
LATEST=$(ls -t "$ARTIFACTS"/latest-epoch=*.ckpt 2>/dev/null | head -n1 || true)

if [[ -n $LATEST ]]; then
    echo "Resuming trial $TRIAL from $LATEST"
    acorn train "$CONFIG" --trial "$TRIAL" --checkpoint "$LATEST"
else
    acorn train "$CONFIG" --trial "$TRIAL"
fi
