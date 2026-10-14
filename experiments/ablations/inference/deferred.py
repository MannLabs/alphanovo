"""Freeze a completed training checkpoint and smoke its inference profiles."""

import csv
import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Annotated

import torch
import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.runtime.controller import find_latest_checkpoint
from alphanovo.utils.logging import configure_logging
from experiments.ablations.inference import run as inference_runner

app = typer.Typer(no_args_is_help=True)


def freeze_checkpoint(checkpoint_root: Path, destination: Path, target_steps: int) -> dict:
    """Copy a completed optimizer-boundary checkpoint into owned inference artifacts."""
    selected = find_latest_checkpoint(checkpoint_root)
    if selected is None:
        raise FileNotFoundError(f"No completed checkpoint found in {checkpoint_root}.")
    source = Path(selected)
    identity = inference_runner.file_provenance(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    if checkpoint["global_step"] != target_steps:
        raise ValueError(f"Expected final step {target_steps}, found {checkpoint['global_step']}: {source}")
    if not checkpoint["alphanovo_training_session"]["optimizer_boundary"]:
        raise ValueError(f"Checkpoint is not at an optimizer boundary: {source}")
    del checkpoint
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copyfile(source, destination)
    if inference_runner.file_provenance(source) != identity:
        raise ValueError(f"Training checkpoint changed while copying: {source}")
    return {"source": identity, "frozen": inference_runner.file_provenance(destination), "global_step": target_steps}


def write_plan(record: dict) -> Path:
    """Persist the existing runner's resolved configuration and manifest format."""
    root = Path(record["output_root"])
    root.mkdir(parents=True, exist_ok=False)
    for job in record["jobs"]:
        directory = Path(job["destination"])
        directory.mkdir(parents=True)
        (directory / "config.yaml").write_text(job["config_yaml"])
    path = root / "manifest.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def smoke_plan(inputs: dict, output_root: Path, studies: list[str]) -> dict:
    """Retain every scientific profile while evaluating one small batch per profile."""
    record = inference_runner.build_plan(
        {"checkpoints": inputs["checkpoints"], "datasets": inputs["datasets"][:1]}, output_root, studies
    )
    for job in record["jobs"]:
        config = OmegaConf.create(job["config_yaml"])
        config.loaders.val_batch_size = 8
        config.debug.enable = True
        config.debug.limit_predict_batches = 1
        config_yaml = OmegaConf.to_yaml(config, resolve=True)
        job["config_yaml"] = config_yaml
        job["config_sha256"] = hashlib.sha256(config_yaml.encode()).hexdigest()
    return record


def validate_smoke_results(job: dict) -> dict:
    """Require nonempty predictions and finite numeric metrics from a smoke run."""
    root = Path(job["destination"]) / "results"
    predictions = list(root.glob("*_predictions.csv"))
    metrics = list(root.glob("*_metrics.csv"))
    if len(predictions) != 1 or len(metrics) != 1:
        raise RuntimeError(f"Expected one predictions and metrics file: {root}")
    with predictions[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Smoke produced no predictions: {predictions[0]}")
    values = {}
    with metrics[0].open(newline="") as handle:
        for row in csv.DictReader(handle):
            representation = row["value"]
            wrapped = re.fullmatch(r"(?:tensor|np\.float\d+)\(([^,)]+)(?:,.*)?\)", representation)
            value = float(wrapped.group(1) if wrapped else representation)
            if not math.isfinite(value):
                raise RuntimeError(f"Nonfinite smoke metric {row['']}: {representation}")
            values[row[""]] = value
    if not values:
        raise RuntimeError(f"Smoke produced no metrics: {metrics[0]}")
    return {"profile": job["profile"], "prediction_rows": len(rows), "metrics": values}


@app.command()
def pilot(spec: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Prepare final-checkpoint evaluations and smoke each distinct inference profile."""
    if "SLURM_JOB_ID" not in os.environ or int(os.environ.get("SLURM_NTASKS", "1")) != 1:
        raise RuntimeError("Run the pilot with sbatch using one SLURM task and one GPU.")
    settings = json.loads(spec.read_text())
    for key in ("checkpoint_root", "output_root", "inputs"):
        if not Path(settings[key]).is_absolute():
            raise ValueError(f"Specification {key} must be an absolute path.")
    variant, studies = settings["variant"], settings["studies"]
    inputs = inference_runner.load_inputs(Path(settings["inputs"]), studies)
    if variant not in inputs["checkpoints"]:
        raise ValueError(f"Inputs must explicitly declare the {variant} checkpoint architecture.")
    output_root = inference_runner.validate_output_root(Path(settings["output_root"]), inputs["datasets"])
    if output_root.is_relative_to(Path(settings["checkpoint_root"]).resolve().parent):
        raise ValueError("Inference output must be outside the source training output directory.")
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "pilot.log")
    provenance = freeze_checkpoint(
        Path(settings["checkpoint_root"]), output_root / "checkpoint/final.ckpt", settings["target_steps"]
    )
    inputs["checkpoints"] = {variant: provenance["frozen"]["path"]}
    full = inference_runner.build_plan(inputs, output_root / "full", studies)
    full_manifest = write_plan(full)
    smoke = smoke_plan(inputs, output_root / "smoke", studies)
    smoke_manifest = write_plan(smoke)
    results = []
    for job in smoke["jobs"]:
        inference_runner.run(manifest=smoke_manifest, index=job["index"], execute=True)
        results.append(validate_smoke_results(job))
    (output_root / "pilot.json").write_text(
        json.dumps({"checkpoint": provenance, "manifest": str(full_manifest), "smoke": results}, indent=2) + "\n"
    )
    logger.info("Inference smoke passed for {} profiles; full plan: {}", len(results), full_manifest)


if __name__ == "__main__":
    app()
