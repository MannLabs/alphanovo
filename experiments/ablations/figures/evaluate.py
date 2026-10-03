"""Smoke sparse figure evaluations while reusing completed checkpoints read-only."""

import json
import os
from pathlib import Path
from typing import Annotated

import torch
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.baseline import TARGET_STEPS
from experiments.ablations.inference import deferred
from experiments.ablations.inference import run as inference_runner

app = typer.Typer(no_args_is_help=True)


def validate_checkpoint(path: Path) -> dict:
    """Require a final optimizer-boundary checkpoint without copying it.

    Parameters
    ----------
    path : pathlib.Path
        Exact checkpoint file to reuse read-only.

    Returns
    -------
    dict
        File identity and verified training completion metadata.
    """
    if path.suffix != ".ckpt" or not path.is_file():
        raise FileNotFoundError(f"Provide an exact existing .ckpt file: {path}")
    identity = inference_runner.file_provenance(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if checkpoint["global_step"] != TARGET_STEPS:
        raise ValueError(f"Expected final step {TARGET_STEPS}, found {checkpoint['global_step']}: {path}")
    if checkpoint["alphanovo_ablation_session"]["optimizer_boundary"] is not True:
        raise ValueError(f"Checkpoint is not at an optimizer boundary: {path}")
    del checkpoint
    verify_checkpoint_identity(path, identity)
    return {"source": identity, "global_step": TARGET_STEPS, "optimizer_boundary": True, "reused": True}


def verify_checkpoint_identity(path: Path, identity: dict) -> None:
    """Reject replacement or mutation of the reused checkpoint.

    Parameters
    ----------
    path : pathlib.Path
        Original checkpoint file.
    identity : dict
        Previously recorded file identity.
    """
    if inference_runner.file_provenance(path) != identity:
        raise ValueError(f"Checkpoint changed during figure preparation or smoke: {path}")


def select_jobs(record: dict, selectors: list[dict] | None) -> dict:
    """Keep exact requested profile/dataset pairs and assign contiguous array indices.

    Parameters
    ----------
    record : dict
        Inference runner plan containing all candidate jobs.
    selectors : list of dict | None
        Unique ``profile`` and ``dataset`` pairs, or None to retain every job.

    Returns
    -------
    dict
        The plan with only explicitly selected jobs and contiguous indices.
    """
    if selectors is not None:
        pairs = [(selector["profile"], selector["dataset"]) for selector in selectors]
        if not pairs or len(set(pairs)) != len(pairs):
            raise ValueError("Selectors must be nonempty and contain unique profile/dataset pairs.")
        selected = [job for job in record["jobs"] if (job["profile"], job["dataset"]) in set(pairs)]
        for pair in pairs:
            if sum((job["profile"], job["dataset"]) == pair for job in selected) != 1:
                raise ValueError(f"Selector must match exactly one planned evaluation: {pair}")
        record["jobs"] = selected
    for index, job in enumerate(record["jobs"]):
        job["index"] = index
    record["selectors"] = selectors
    return record


def load_specification(spec: Path) -> tuple[dict, dict, Path, Path]:
    """Validate paths, explicit architecture, and a fresh owned output root.

    Parameters
    ----------
    spec : pathlib.Path
        JSON pilot specification.

    Returns
    -------
    tuple
        Settings, validated inputs, checkpoint path, and output root.
    """
    settings = json.loads(spec.read_text())
    for key in ("checkpoint", "output_root", "inputs"):
        if not Path(settings[key]).is_absolute():
            raise ValueError(f"Specification {key} must be an absolute path.")
    checkpoint = Path(settings["checkpoint"]).resolve()
    inputs = inference_runner.load_inputs(Path(settings["inputs"]), settings["studies"])
    if len(inputs["checkpoints"]) != 1 or set(inputs["checkpoints"].values()) != {str(checkpoint)}:
        raise ValueError("Inputs must declare exactly one checkpoint architecture and the exact specification file.")
    output_root = inference_runner.validate_output_root(Path(settings["output_root"]), inputs["datasets"])
    if output_root.is_relative_to(checkpoint.parent):
        raise ValueError("Inference output must be outside the reused checkpoint directory.")
    if output_root.exists():
        raise FileExistsError(output_root)
    return settings, inputs, checkpoint, output_root


@app.command()
def pilot(spec: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Prepare sparse full evaluations and smoke each profile on one batch.

    Parameters
    ----------
    spec : pathlib.Path
        Specification with exact inputs, studies, and optional task selectors.
    """
    if "SLURM_JOB_ID" not in os.environ or int(os.environ.get("SLURM_NTASKS", "1")) != 1:
        raise RuntimeError("Run the figure pilot with sbatch using one SLURM task and one GPU.")
    settings, inputs, checkpoint, output_root = load_specification(spec)
    provenance = validate_checkpoint(checkpoint)
    full = select_jobs(
        inference_runner.build_plan(inputs, output_root / "full", settings["studies"]), settings.get("selectors")
    )
    profiles = {job["profile"] for job in full["jobs"]}
    smoke = deferred.smoke_plan(inputs, output_root / "smoke", settings["studies"])
    smoke = select_jobs(
        smoke, [{"profile": profile, "dataset": inputs["datasets"][0]["name"]} for profile in sorted(profiles)]
    )
    verify_checkpoint_identity(checkpoint, provenance["source"])
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "pilot.log")
    full_manifest = deferred.write_plan(full)
    smoke_manifest = deferred.write_plan(smoke)
    results = []
    for job in smoke["jobs"]:
        inference_runner.run(manifest=smoke_manifest, index=job["index"], execute=True)
        results.append(deferred.validate_smoke_results(job))
    verify_checkpoint_identity(checkpoint, provenance["source"])
    (output_root / "pilot.json").write_text(
        json.dumps(
            {
                "checkpoint": provenance,
                "manifest": str(full_manifest),
                "smoke": results,
                "slurm_job_id": os.environ["SLURM_JOB_ID"],
            },
            indent=2,
        )
        + "\n"
    )
    logger.info(
        "Figure inference smoke passed for {} profiles; full plan has {} tasks.", len(results), len(full["jobs"])
    )


if __name__ == "__main__":
    app()
