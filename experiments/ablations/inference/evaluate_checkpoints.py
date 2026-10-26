"""Execute a saved inference configuration."""

from pathlib import Path
from typing import Annotated

import typer

from experiments.ablations.inference.executors import execute_inference

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Run ablation inference from saved Hydra configurations."""


@app.command()
def run(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Execute a saved config with uv inside a SLURM allocation."""
    execute_inference(config)


if __name__ == "__main__":
    app()
