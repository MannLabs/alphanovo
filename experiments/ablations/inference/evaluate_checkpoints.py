"""Prepare paired inference configurations or execute one saved configuration."""

from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.inference.executors import execute_inference
from experiments.ablations.inference.planning import PROFILES, build_plan, write_plan
from experiments.ablations.inference.validation import load_inputs

app = typer.Typer(no_args_is_help=True)


@app.command()
def plan(
    inputs: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/inference/plan"),
    study: Annotated[list[str] | None, typer.Option(help="Repeat for multiple studies; defaults to all.")] = None,
) -> None:
    """Save one Hydra config per evaluation and an index for analysis."""
    studies = study or list(PROFILES)
    record = build_plan(load_inputs(inputs, studies), output_root, studies)
    index = write_plan(record)
    configure_logging(index.parent / "plan.log")
    logger.info("Prepared {} evaluations under {}", len(record["jobs"]), index.parent)


@app.command()
def run(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Execute a saved config with uv inside a SLURM allocation."""
    execute_inference(config)


if __name__ == "__main__":
    app()
