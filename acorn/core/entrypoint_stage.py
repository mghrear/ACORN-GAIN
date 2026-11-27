import click
from . import train_stage, infer_stage, eval_stage


@click.group()
def cli():
    pass


@cli.command()
@click.argument("config_file")
@click.option("--checkpoint", "-c", default=None, help="Checkpoint to use for training")
@click.option("--sweep", "-s", default=None, help="Sweep parameter for training")
@click.option(
    "--checkpoint_resume_dir",
    "-r",
    default=None,
    help="Directory to resume checkpoint from",
)
@click.option(
    "--load_only_model_parameters",
    default=False,
    type=bool,
    help="Load only model parameters from checkpoint instead of the full training states",
)
@click.option(
    "--trial",
    "-t",
    default=None,
    type=int,
    help="Trial index for independent repeated runs: uses <stage_dir>/trial_<n> and seed + n",
)
def train(
    config_file,
    checkpoint,
    sweep,
    checkpoint_resume_dir,
    load_only_model_parameters,
    trial,
):
    train_stage.train(
        config_file,
        checkpoint,
        sweep,
        checkpoint_resume_dir,
        load_only_model_parameters,
        trial,
    )


@cli.command()
@click.argument("config_file")
@click.option("--verbose", "-v", is_flag=True, help="Verbose mode")
@click.option(
    "--checkpoint", "-c", default=None, help="Checkpoint to use for inference"
)
@click.option(
    "--trial", "-t", default=None, type=int, help="Trial index (<stage_dir>/trial_<n>)"
)
def infer(config_file, verbose, checkpoint, trial):
    infer_stage.infer(config_file, verbose, checkpoint, trial)


@cli.command()
@click.argument("config_file")
@click.option("--verbose", "-v", is_flag=True, help="Verbose mode")
@click.option(
    "--checkpoint", "-c", default=None, help="Checkpoint to use for evaluation"
)
@click.option("--dataset", "-d", default="valset", help="Dataset to use for evaluation")
@click.option(
    "--trial", "-t", default=None, type=int, help="Trial index (<stage_dir>/trial_<n>)"
)
def eval(config_file, verbose, checkpoint, dataset, trial):
    eval_stage.evaluate(config_file, verbose, checkpoint, dataset, trial)


if __name__ == "__main__":
    cli()
