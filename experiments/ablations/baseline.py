"""Run only the reference baseline, retaining its full schedule across allocations."""

import csv
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import torch
import typer
import wandb
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.runtime.controller import find_latest_checkpoint
from alphanovo.utils.logging import configure_logging
from experiments.ablations.run import REPOSITORY, source_digest, train_session, validate_output_root

app = typer.Typer(no_args_is_help=True)
REFERENCE_RUN = "BorgwardtLab/alphapeptseq/410748"
TARGET_STEPS = 58144
HISTORY_KEYS = (
    "trainer/global_step",
    "train/ce_loss",
    "train/ce_loss_n_to_c",
    "train/ce_loss_c_to_n",
    "train/train_teacher_forcing_loss",
    "val/valid_greedy_loss",
    "val/pep_recall",
)


def preparation_overrides(manifest: dict) -> list[str]:
    """Resolve the reference presets before freezing a launch configuration.

    Parameters
    ----------
    manifest : dict
        Frozen launch metadata containing artifact path and W&B identity.

    Returns
    -------
    list[str]
        Reference presets and persistent launch identities.
    """
    return [
        "+ablations/training=baseline",
        "+ablations/training/production=reference",
        f"logs.path={manifest['output_root']}",
        f"logs.wandb.id={manifest['wandb_id']}",
        "training.resume_from_checkpoint=none",
        "training.session.require_resume=false",
    ]


def session_overrides(output_root: Path, *, resumed: bool) -> list[str]:
    """Execute the archived configuration with the requested resume controls."""
    return [
        f"--config-path={output_root}",
        "--config-name=resolved-config",
        f"training.resume_from_checkpoint={'auto' if resumed else 'none'}",
        f"training.session.require_resume={str(resumed).lower()}",
    ]


def checkpoint_progress(output_root: Path) -> int:
    """Read the optimizer step from the furthest completed safe checkpoint."""
    path = find_latest_checkpoint(output_root / "checkpoints")
    if path is None:
        raise FileNotFoundError("Baseline did not produce a completed optimizer-boundary checkpoint.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not checkpoint["alphanovo_training_session"]["optimizer_boundary"]:
        raise RuntimeError("Baseline continuation requires an optimizer-boundary checkpoint.")
    return checkpoint["global_step"]


def continue_job(step: int, target: int, job_id: str) -> None:
    """Requeue only this allocation's own job while the full schedule is incomplete.

    Parameters
    ----------
    step : int
        Last saved optimizer step.
    target : int
        Uncompressed reference training budget.
    job_id : str
        Job identity recorded by this launch, never an unrelated job.
    """
    if job_id != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Can only requeue the current baseline job.")
    if not 0 <= step <= target:
        raise ValueError("Saved optimizer step is outside the reference schedule.")
    if step < target:
        logger.info("Requeueing baseline job {} from optimizer step {} / {}", job_id, step, target)
        subprocess.run(["scontrol", "requeue", job_id], check=True)  # noqa: S603, S607
    else:
        logger.info("Reference schedule completed at optimizer step {}", step)


def run_session(output_root: Path, *, requeue: bool) -> None:
    """Run a bounded allocation, then continue only after a successful safe save.

    Parameters
    ----------
    output_root : Path
        Existing frozen baseline launch directory.
    requeue : bool
        Requeue this submitted job until its full optimizer budget is reached.
    """
    output_root = validate_output_root(output_root)
    manifest = json.loads((output_root / "manifest.json").read_text())
    if Path(manifest["output_root"]).resolve() != output_root or manifest["target_steps"] != TARGET_STEPS:
        raise ValueError("Baseline manifest does not match this output directory and reference schedule.")
    configuration = output_root / "resolved-config.yaml"
    if hashlib.sha256(configuration.read_bytes()).hexdigest() != manifest["configuration_digest"]:
        raise ValueError("Prepared baseline configuration changed; create a fresh run.")
    configure_logging(output_root / "control.log")
    checkpoint = find_latest_checkpoint(output_root / "checkpoints")
    previous_step = checkpoint_progress(output_root) if checkpoint is not None else 0
    if previous_step == TARGET_STEPS:
        logger.info("Reference schedule is already complete.")
        return
    train_session(session_overrides(output_root, resumed=checkpoint is not None), resumed=checkpoint is not None)
    saved_step = checkpoint_progress(output_root)
    if saved_step <= previous_step:
        raise RuntimeError("Baseline session did not advance a completed optimizer step.")
    if requeue:
        manifest = json.loads((output_root / "manifest.json").read_text())
        continue_job(saved_step, manifest["target_steps"], manifest["job_id"])


def export_reference(output_root: Path) -> None:
    """Save read-only hero configuration and unsmoothed loss history locally."""
    reference = wandb.Api().run(REFERENCE_RUN)
    directory = output_root / "hero"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(reference.config, indent=2) + "\n")
    with (directory / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_KEYS, extrasaction="ignore")
        writer.writeheader()
        for row in reference.scan_history():
            if "trainer/global_step" in row and any(key in row for key in HISTORY_KEYS[1:]):
                writer.writerow(row)


def submission_command(output_root: Path, environment: Path, *, afterok: str | None = None) -> list[str]:
    """Build a single-node eight-B200 production request with explicit limits."""
    command = [
        "sbatch",
        "--parsable",
        "--partition=gpu",
        "--qos=g0008",
        "--gres=gpu:b200:8",
        "--nodes=1",
        "--ntasks-per-node=8",
        "--cpus-per-task=12",
        "--mem=512G",
        "--time=24:00:00",
        "--signal=USR1@600",
        "--requeue",
        "--job-name=baseline-hero-410748",
        f"--chdir={REPOSITORY}",
        f"--output={output_root}/slurm-%j.out",
        f"--export=ALL,PYTHONDONTWRITEBYTECODE=1,ABLATION_ENVIRONMENT={environment.resolve()}",
        str(REPOSITORY / "experiments/ablations/baseline.sh"),
        "--output-root",
        str(output_root),
    ]
    if afterok is not None:
        if not afterok.isdecimal():
            raise ValueError("Preflight dependency must be a numeric SLURM job ID.")
        command.insert(1, f"--dependency=afterok:{afterok}")
    return command


def archive_configuration(output_root: Path, environment: Path, manifest: dict) -> None:
    """Resolve and archive the exact production settings before submission."""
    result = subprocess.run(  # noqa: S603
        [
            str(environment.resolve() / "bin/python"),
            str(REPOSITORY / "scripts/train.py"),
            *preparation_overrides(manifest),
            "--cfg",
            "job",
            "--resolve",
        ],
        cwd=REPOSITORY,
        check=True,
        text=True,
        capture_output=True,
    )
    config = OmegaConf.create(result.stdout)
    expected = {
        "training.max_steps": TARGET_STEPS,
        "training.max_epochs": 9,
        "training.warmup_iters": 1000,
        "training.accumulate_grad_batches": 2,
        "training.val_check_interval": 0.25,
        "loaders.train_batch_size": 512,
        "compute.devices": 8,
        "compute.num_nodes": 1,
        "compute.n_workers": 2,
        "data.hf_streaming.shuffle_buffer_size": 1000000,
    }
    for key, value in expected.items():
        if OmegaConf.select(config, key) != value:
            raise ValueError(f"Reference configuration mismatch for {key}.")
    configuration = output_root / "resolved-config.yaml"
    configuration.write_text(result.stdout)
    manifest["configuration_digest"] = hashlib.sha256(configuration.read_bytes()).hexdigest()


@app.command()
def submit(
    output_root: Annotated[Path | None, typer.Option()] = None,
    environment: Annotated[Path, typer.Option()] = REPOSITORY / ".venv",
    afterok: Annotated[str | None, typer.Option(help="Require this preflight job to succeed before training.")] = None,
) -> None:
    """Submit the approved reference baseline, not the ablation sweep."""
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    output_root = validate_output_root(output_root or REPOSITORY / f"logs/ablations/training/reference/{timestamp}")
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "control.log")
    export_reference(output_root)
    manifest = {
        "reference_run": REFERENCE_RUN,
        "output_root": str(output_root),
        "source_digest": source_digest(),
        "wandb_id": f"baseline-reference-{timestamp}",
        "target_steps": TARGET_STEPS,
        "gpus": 8,
        "gpu_type": "b200",
        "preflight_job_id": afterok,
    }
    manifest_path = output_root / "manifest.json"
    archive_configuration(output_root, environment, manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    result = subprocess.run(  # noqa: S603
        submission_command(output_root, environment, afterok=afterok),
        cwd=REPOSITORY,
        check=True,
        text=True,
        capture_output=True,
    )
    manifest["job_id"] = result.stdout.strip().split(";")[0]
    temporary = output_root / "manifest.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)
    logger.info("Submitted eight-B200 reference baseline job {}: {}", manifest["job_id"], output_root)


@app.command()
def session(*, output_root: Annotated[Path, typer.Option()], requeue: Annotated[bool, typer.Option()] = True) -> None:
    """Execute one allocation; the wrapper safely requeues after its saved session."""
    run_session(output_root, requeue=requeue)


if __name__ == "__main__":
    app()
