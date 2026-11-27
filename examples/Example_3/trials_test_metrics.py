"""Per-trial testset metrics for the multi-trial GNN comparison, plus paired model comparison.

Measure (after `acorn infer <infer.yaml> --trial N` has written <stage_dir>/trial_N/testset/):
    python trials_test_metrics.py measure gnn_trials_infer.yaml --trials 0 1 2 3 4
  -> <stage_dir>/test_metrics.csv, one row per trial (rows for re-measured trials are replaced)
  Cuts default to the Example_3 eval values: --score-cut 0.5 --target-pt 900 --target-nhits 3

Compare two models (trial n of each shares seed n, so differences are paired):
    python trials_test_metrics.py compare gnn_trials/test_metrics.csv gain_trials/test_metrics.csv

Data loading, score cut and target-track selection go through acorn's own stage methods, so
signal_eff / signal_pur are the "Signal Efficiency" and target purity that acorn eval would write on
the edgewise efficiency plot, and auc_full / auc_masked are the two AUCs on its ROC plot.
brier_full / brier_masked are the Brier scores (lower is better) over the same edges and labels as the AUCs.
"""

import argparse
import csv
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score

# acorn is imported inside the measure functions: importing it needs a GPU (cudf), and compare doesn't use it

METRICS = [
    "test_loss",
    "auc_full",
    "auc_masked",
    "brier_full",
    "brier_masked",
    "edge_eff",
    "edge_pur",
    "signal_eff",
    "signal_pur",
    "cumulative_signal_eff",
    "graph_construction_eff",
    "mean_passing_edges",
]
# Direction of "better", for the comparison printout
HIGHER_IS_BETTER = {m: True for m in METRICS}
HIGHER_IS_BETTER["mean_passing_edges"] = False
HIGHER_IS_BETTER["test_loss"] = False
HIGHER_IS_BETTER["brier_full"] = False
HIGHER_IS_BETTER["brier_masked"] = False

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_trial_module(infer_yaml, trial, cuts):
    """Same config assembly as acorn eval: yaml + cuts + --trial, merged onto the best checkpoint's hparams."""
    from acorn.core.core_utils import apply_trial, str_to_class
    from acorn.utils.loading_utils import add_variable_name_prefix_in_config

    with open(infer_yaml) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    # Set before the variable-prefix step below, which renames target_tracks keys (pt -> track_particle_pt)
    config["score_cut"] = cuts.score_cut
    config["target_tracks"] = {"pt": [cuts.target_pt, float("inf")], "nhits": [cuts.target_nhits, float("inf")]}
    config = apply_trial(config, trial)
    config["dataset"] = "testset"

    ckpts = glob.glob(os.path.join(config["stage_dir"], "artifacts", "best*.ckpt"))
    if len(ckpts) != 1:
        raise RuntimeError(f"Expected exactly one best*.ckpt for trial {trial}, found {ckpts}")
    hparams = torch.load(ckpts[0], map_location="cpu", weights_only=False)["hyper_parameters"]
    config = {**hparams, **config}
    if (not config.get("variable_with_prefix")) or config.get("add_variable_name_prefix_in_ckpt"):
        config = add_variable_name_prefix_in_config(config)

    module = str_to_class(config["stage"], config["model"])(config).to(device)
    module.setup(stage="test")  # reads <stage_dir>/testset without preprocessing
    return module, config, ckpts[0]


def measure_trial(infer_yaml, trial, cuts):
    from acorn.utils.version_utils import get_pyg_data_keys

    module, config, ckpt = load_trial_module(infer_yaml, trial, cuts)
    score_cut = config["score_cut"]
    dataset = module.testset
    if dataset is None or len(dataset) == 0:
        raise RuntimeError(f"No testset events in {config['stage_dir']}/testset; run acorn infer first")

    scores, y, mask, event_losses = [], [], [], []
    n_true, n_pass, n_true_pass = 0, 0, 0
    sig_tp, sig_in_graph, sig_all = 0, 0, 0

    for event in dataset:
        event = event.to(device)

        # ROC inputs, as in eval_utils.graph_roc_curve
        if "edge_weights" in get_pyg_data_keys(event):
            target_y = event.edge_weights.bool() & event.edge_y.bool()
            m = event.edge_weights > 0
        else:
            target_y = event.edge_y.bool()
            m = torch.ones_like(target_y)
        scores.append(event.edge_scores.float().cpu().numpy())
        y.append(target_y.cpu().numpy())
        mask.append(m.cpu().numpy())

        # Test loss: EdgeClassifierStage.loss_function ("proportional" balance) on the saved sigmoid scores,
        # i.e. weighted BCE over weight != 0 edges / sum of weights; one value per event, averaged over events
        # like Lightning's val_loss. F.binary_cross_entropy clamps log at -100 for scores saturated at 0 or 1.
        w = event.edge_weights.float() if "edge_weights" in get_pyg_data_keys(event) else torch.ones_like(event.edge_scores, dtype=torch.float)
        neg = ((event.edge_y == 0) & (w != 0)) | (w < 0)
        pos = (event.edge_y == 1) & (w > 0)
        s = event.edge_scores.float()
        loss_sum = F.binary_cross_entropy(s[neg], torch.zeros_like(s[neg]), weight=w[neg].abs(), reduction="sum")
        loss_sum += F.binary_cross_entropy(s[pos], torch.ones_like(s[pos]), weight=w[pos].abs(), reduction="sum")
        event_losses.append(float(loss_sum / w.abs().sum()))

        # Edge-level efficiency/purity over all true edges at the score cut
        passing = event.edge_scores >= score_cut
        truth = event.edge_y.bool()
        n_true += int(truth.sum())
        n_pass += int(passing.sum())
        n_true_pass += int((truth & passing).sum())

        # Signal (target-track) efficiency, as in eval_utils.graph_scoring_efficiency
        module.apply_score_cut(event, score_cut)
        module.apply_target_conditions(event, config["target_tracks"])
        target = event.track_target_mask
        sig_tp += int((event.track_to_passing_edge_map[target] > -1).sum())
        sig_in_graph += int((event.track_to_edge_map[target] > -1).sum())
        sig_all += int(target.sum())

    scores, y, mask = np.concatenate(scores), np.concatenate(y), np.concatenate(mask)
    return {
        "trial": trial,
        "checkpoint": os.path.basename(ckpt),
        "n_events": len(dataset),
        "score_cut": score_cut,
        "target_pt": cuts.target_pt,
        "target_nhits": cuts.target_nhits,
        "test_loss": float(np.mean(event_losses)),
        "auc_full": roc_auc_score(y, scores),
        "auc_masked": roc_auc_score(y[mask], scores[mask]),
        # Brier score = mean (score − label)², same labels/masks as the AUCs; edge_scores are sigmoid outputs
        "brier_full": float(np.mean((scores - y) ** 2)),
        "brier_masked": float(np.mean((scores[mask] - y[mask]) ** 2)),
        "edge_eff": n_true_pass / n_true,
        "edge_pur": n_true_pass / n_pass,
        "signal_eff": sig_tp / sig_in_graph,
        "signal_pur": sig_tp / n_pass,
        "cumulative_signal_eff": sig_tp / sig_all,
        "graph_construction_eff": sig_in_graph / sig_all,
        "mean_passing_edges": n_pass / len(dataset),
    }


def read_rows(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {int(r["trial"]): r for r in csv.DictReader(f)}


def measure(args):
    with open(args.infer_yaml) as f:
        stage_dir = yaml.safe_load(f)["stage_dir"]
    out = os.path.join(stage_dir, "test_metrics.csv")
    rows = read_rows(out)
    for trial in args.trials:
        row = measure_trial(args.infer_yaml, trial, args)
        print(", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        rows[trial] = row
        # Rewrite after every trial so a crash keeps the finished ones
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            for t in sorted(rows):
                writer.writerow(rows[t])
    print(f"Wrote {out}")


def compare(args):
    a, b = read_rows(args.csv_a), read_rows(args.csv_b)
    trials = sorted(set(a) & set(b))
    name_a = os.path.basename(os.path.dirname(os.path.abspath(args.csv_a)))
    name_b = os.path.basename(os.path.dirname(os.path.abspath(args.csv_b)))
    n = len(trials)
    print(f"A = {name_a}, B = {name_b}, paired trials {trials} (n={n})")
    print("mean ± SEM (std); paired difference B − A ± SEM, paired t-test, # seeds where B is better")
    for m in METRICS:
        xa = np.array([float(a[t][m]) for t in trials])
        xb = np.array([float(b[t][m]) for t in trials])
        d = xb - xa
        sem = lambda x: x.std(ddof=1) / np.sqrt(n)
        p = stats.ttest_rel(xb, xa).pvalue
        wins = int(((d > 0) if HIGHER_IS_BETTER[m] else (d < 0)).sum())
        print(
            f"{m:24s} A {xa.mean():.6g} ± {sem(xa):.2g} ({xa.std(ddof=1):.2g})  "
            f"B {xb.mean():.6g} ± {sem(xb):.2g} ({xb.std(ddof=1):.2g})  "
            f"B−A {d.mean():+.3g} ± {sem(d):.2g}  p={p:.3g}  B better {wins}/{n}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("measure")
    p.add_argument("infer_yaml")
    p.add_argument("--trials", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--score-cut", type=float, default=0.5)
    p.add_argument("--target-pt", type=float, default=900.0, help="min particle pT (MeV) for target tracks")
    p.add_argument("--target-nhits", type=float, default=3.0, help="min hits for target tracks")
    p.set_defaults(func=measure)
    p = sub.add_parser("compare")
    p.add_argument("csv_a")
    p.add_argument("csv_b")
    p.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)
