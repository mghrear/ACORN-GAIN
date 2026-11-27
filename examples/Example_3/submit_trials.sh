#!/bin/bash
# Train N independent trials of the baseline InteractionGNN and GAIN (300 epochs each, H100).
# Usage (from examples/Example_3): bash submit_trials.sh [N_TRIALS=5]
# One 48h job per trial. Trial n writes to <stage_dir>/trial_n with seed n, so baseline and GAIN trial n
# share a seed. Logs go to trial_logs/.

set -euo pipefail

N_TRIALS=${1:-5}

cd /home/groups/laurenat/majd/GNN/acorn/examples/Example_3
mkdir -p trial_logs

for CONFIG in gnn_trials_train.yaml gain_trials_train.yaml; do
    NAME=${CONFIG%_train.yaml}
    for ((TRIAL = 0; TRIAL < N_TRIALS; TRIAL++)); do
        JOB=$(sbatch --parsable --job-name="${NAME}_t${TRIAL}" slurm/trials_train.sbatch "$CONFIG" "$TRIAL")
        echo "$NAME trial $TRIAL: job $JOB"
    done
done
