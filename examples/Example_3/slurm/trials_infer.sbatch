#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_MEM:32GB|GPU_MEM:48GB|GPU_MEM:80GB
#SBATCH --cpus-per-task=6
#SBATCH --mem=32GB
#SBATCH --time=12:00:00
#SBATCH --output=trial_logs/%x-%j.out
#SBATCH --error=trial_logs/%x-%j.err

# Testset inference for each trial of one model (metrics are a separate job: trials_metrics.sbatch):
#   sbatch --job-name=gnn_trials_test slurm/trials_infer.sbatch gnn_trials_infer.yaml [trials...]
#   sbatch --job-name=gain_trials_test slurm/trials_infer.sbatch gain_trials_infer.yaml [trials...]
# Trials default to 0-4. Uses each trial's best*.ckpt (exactly one required). Outputs per trial:
# <stage_dir>/trial_N/testset/*.pyg.

set -euo pipefail

INFER_CONFIG=$1
shift 1
if [[ $# -gt 0 ]]; then TRIALS=("$@"); else TRIALS=(0 1 2 3 4); fi

source /home/groups/laurenat/majd/my_conda/anaconda3/etc/profile.d/conda.sh
conda activate acorn
unset PYTHONPATH
ml load devel cuda/12.1.1

cd /home/groups/laurenat/majd/GNN/acorn/examples/Example_3

STAGE_DIR=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['stage_dir'])" "$INFER_CONFIG")

for TRIAL in "${TRIALS[@]}"; do
    BEST=( "${STAGE_DIR%/}/trial_${TRIAL}"/artifacts/best*.ckpt )
    if [[ ${#BEST[@]} -ne 1 || ! -f ${BEST[0]} ]]; then
        echo "Trial $TRIAL: expected exactly one best*.ckpt, found: ${BEST[*]}"
        exit 1
    fi
    echo "=== Trial $TRIAL: ${BEST[0]} ($(date)) ==="
    acorn infer "$INFER_CONFIG" --trial "$TRIAL" --checkpoint "${BEST[0]}"
done

echo "=== Done ($(date)) ==="
