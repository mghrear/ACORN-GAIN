#!/bin/bash
#SBATCH --job-name=trackbuild_eval
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_CC:7.0|GPU_CC:7.5|GPU_CC:8.0|GPU_CC:8.6|GPU_CC:8.9|GPU_CC:9.0
#SBATCH --cpus-per-task=6
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

source /home/groups/laurenat/majd/my_conda/anaconda3/etc/profile.d/conda.sh
conda activate acorn
unset PYTHONPATH
ml load devel cuda/12.1.1

cd /home/groups/laurenat/majd/GNN/acorn/examples/Example_3

acorn eval track_building_eval.yaml -d testset
