"""Verify native training artifacts shared by the ablation workflows."""

import csv
import json
import math
from pathlib import Path
from typing import Annotated

import torch
import typer
from loguru import logger

from alphanovo.runtime.controller import find_latest_checkpoint
from alphanovo.utils.logging import configure_logging

DIRECTORY = Path(__file__).resolve().parent
REPOSITORY = DIRECTORY.parents[1]
TARGET_STEPS = 58144  # Optimizer-update budget derived from 10 epochs on MetaPTCM.
app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Verify completed jobs launched through Hydra and Submitit."""


def variant_names() -> list[str]:
    """Return the named scientific training configurations."""
    return sorted(path.stem for path in (DIRECTORY / "training").glob("*.yaml") if path.stem != "base")


def validate_output_root(path: Path) -> Path:
    """Require an output path outside the shared source-data tree.

    Parameters
    ----------
    path : pathlib.Path
        Proposed experiment output directory.

    Returns
    -------
    pathlib.Path
        Absolute output directory.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(Path("/dais/fs/scratch/mleb")):
        raise ValueError(f"Shared source data is read-only: {resolved}")
    return resolved


def checkpoint_progress(output_root: Path) -> int:
    """Read the optimizer step from the native Lightning checkpoint.

    Parameters
    ----------
    output_root : pathlib.Path
        Training output directory containing ``checkpoints``.

    Returns
    -------
    int
        Completed optimizer updates.
    """
    path = find_latest_checkpoint(output_root / "checkpoints")
    if path is None:
        raise FileNotFoundError(f"Training did not produce a checkpoint: {output_root}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return checkpoint["global_step"]


def validation_proof(destination: Path) -> list[dict]:
    """Require finite training loss and decoded validation metrics.

    Parameters
    ----------
    destination : pathlib.Path
        Fresh native training output directory.

    Returns
    -------
    list of dict
        Decoded validation metrics and their source CSV.
    """
    metrics = sorted(destination.glob("csv/csv_logs/version_*/metrics.csv"))
    if len(metrics) != 1:
        raise RuntimeError("Smoke requires CSV validation evidence from one fresh training run.")
    with metrics[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    losses = [float(row["train/train_teacher_forcing_loss"]) for row in rows if row["train/train_teacher_forcing_loss"]]
    validation = [row for row in rows if row["val/valid_greedy_loss"] and row["val/pep_recall"]]
    if not losses or not all(math.isfinite(loss) for loss in losses) or not validation:
        raise RuntimeError("Smoke training or decoded validation did not produce finite metrics.")
    evidence = []
    for row in validation:
        values = {name: float(row[name]) for name in ("val/valid_greedy_loss", "val/pep_recall")}
        if not all(math.isfinite(value) for value in values.values()):
            raise RuntimeError("Smoke decoded validation contains nonfinite metrics.")
        evidence.append({"file": str(metrics[0]), "step": int(row["step"]), **values})
    return evidence


@app.command()
def verify_smoke(output_root: Annotated[Path, typer.Option(exists=True, file_okay=False)]) -> None:
    """Verify a completed smoke before submitting its full training study.

    Parameters
    ----------
    output_root : pathlib.Path
        Exact Hydra output directory of one smoke job.
    """
    output_root = validate_output_root(output_root)
    report = output_root / "smoke-report.json"
    if report.exists():
        raise FileExistsError(f"Smoke was already verified: {report}")
    configure_logging(output_root / "smoke-verification.log")
    step = checkpoint_progress(output_root)
    if step != 4:
        raise RuntimeError(f"Smoke did not complete its four-update budget: {step}")
    evidence = {"final_step": step, "validation": validation_proof(output_root)}
    with report.open("x") as handle:
        handle.write(json.dumps(evidence, indent=2) + "\n")
    logger.info("Smoke passed: completed {} optimizer updates", step)


if __name__ == "__main__":
    app()
