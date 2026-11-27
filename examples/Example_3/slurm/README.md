# Slurm scripts for Example_3 (Sherlock)

Submit every script from `examples/Example_3`, e.g. `sbatch slurm/gnn_train.sbatch`: the log paths
(`%x-%j.out`, `trial_logs/...`) are relative to the directory the job is submitted from.

Baseline pipeline, in order:

| Script | Runs |
|---|---|
| `train_metric_learning.sbatch` | `acorn train metric_learning_train.yaml` |
| `infer_metric_learning.sbatch` | `acorn infer metric_learning_infer.yaml` |
| `eval_metric_learning.sbatch` | `acorn eval metric_learning_eval.yaml` (validation set, the acorn default) |
| `gnn_train.sbatch` | `acorn train gnn_train.yaml` |
| `gnn_infer.sbatch` | `acorn infer gnn_infer.yaml` |
| `tb_infer.sbatch` | `acorn infer track_building_infer.yaml` |
| `tb_eval.sbatch` | `acorn eval track_building_eval.yaml -d testset` |

Multi-trial study (`acorn ... --trial N`): `trials_train.sbatch` (one trial, launched for all trials by
`submit_trials.sh`), `trials_infer.sbatch`, `trials_metrics.sbatch` and `trials_tb.sbatch`; usage is in
each script's header.
