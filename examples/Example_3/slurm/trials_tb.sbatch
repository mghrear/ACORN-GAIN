#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gpus=1
# cudf (imported by acorn) needs compute capability >= 7.0; Pascal (TITAN Xp, P100) fails at import
#SBATCH --constraint=GPU_CC:7.0|GPU_CC:7.5|GPU_CC:8.0|GPU_CC:8.6|GPU_CC:8.9|GPU_CC:9.0
#SBATCH --cpus-per-task=6
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=trial_logs/%x-%j.out
#SBATCH --error=trial_logs/%x-%j.err

# Track building (FastWalkthrough) infer or eval on the testset of each GNN trial of one model.
# Infer and eval are separate jobs; chain eval with --dependency=afterok:<infer jobid>:
#   sbatch --job-name=gnn_trials_tb_infer slurm/trials_tb.sbatch infer gnn_trials_tb_infer.yaml [trials...]
#   sbatch --job-name=gnn_trials_tb_eval --time=01:00:00 slurm/trials_tb.sbatch eval gnn_trials_tb_eval.yaml [trials...]
# (same with gain_trials_tb_{infer,eval}.yaml). Trials default to 0-4.
# The yamls set trial_input_dir: true, so --trial N reads <input_dir>/trial_N and writes <stage_dir>/trial_N.
# Eval writes <stage_dir>/trial_N/results_summary_DM.txt + efficiency plots.

set -euo pipefail

MODE=$1
CONFIG=$2
shift 2
if [[ $# -gt 0 ]]; then TRIALS=("$@"); else TRIALS=(0 1 2 3 4); fi

source /home/groups/laurenat/majd/my_conda/anaconda3/etc/profile.d/conda.sh
conda activate acorn
unset PYTHONPATH
ml load devel cuda/12.1.1

cd /home/groups/laurenat/majd/GNN/acorn/examples/Example_3

for TRIAL in "${TRIALS[@]}"; do
    echo "=== $MODE trial $TRIAL ($(date)) ==="
    case $MODE in
        infer) acorn infer "$CONFIG" --trial "$TRIAL" ;;
        eval) acorn eval "$CONFIG" --trial "$TRIAL" -d testset ;;
        *) echo "Unknown mode: $MODE (expected infer or eval)"; exit 1 ;;
    esac
done

echo "=== Done ($(date)) ==="
