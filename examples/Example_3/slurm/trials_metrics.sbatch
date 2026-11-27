#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gpus=1
# cudf (imported by acorn) needs compute capability >= 7.0; Pascal (TITAN Xp, P100) fails at import
#SBATCH --constraint=GPU_CC:7.0|GPU_CC:7.5|GPU_CC:8.0|GPU_CC:8.6|GPU_CC:8.9|GPU_CC:9.0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --output=trial_logs/%x-%j.out
#SBATCH --error=trial_logs/%x-%j.err

# Testset metrics for each trial of one model, from the outputs of trials_infer.sbatch:
#   sbatch --job-name=gnn_trials_metrics slurm/trials_metrics.sbatch gnn_trials_infer.yaml [trials...] [-- extra measure args]
#   sbatch --job-name=gain_trials_metrics slurm/trials_metrics.sbatch gain_trials_infer.yaml
# Trials default to 0-4; anything after "--" goes to `trials_test_metrics.py measure` (e.g. --score-cut 0.3).
# Writes <stage_dir>/test_metrics.csv. Any Volta-or-newer GPU works (no model forward pass); a GPU
# node is still required because importing acorn fails without CUDA (cudf).

set -euo pipefail

INFER_CONFIG=$1
shift 1
TRIALS=()
while [[ $# -gt 0 && $1 != "--" ]]; do TRIALS+=("$1"); shift; done
[[ $# -gt 0 ]] && shift
if [[ ${#TRIALS[@]} -eq 0 ]]; then TRIALS=(0 1 2 3 4); fi

source /home/groups/laurenat/majd/my_conda/anaconda3/etc/profile.d/conda.sh
conda activate acorn
unset PYTHONPATH
ml load devel cuda/12.1.1

cd /home/groups/laurenat/majd/GNN/acorn/examples/Example_3

echo "=== Metrics, trials ${TRIALS[*]} ($(date)) ==="
python trials_test_metrics.py measure "$INFER_CONFIG" --trials "${TRIALS[@]}" "$@"
