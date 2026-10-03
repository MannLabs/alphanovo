"""Prepare and submit the remaining matched training ablations."""

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.runtime.controller import find_latest_checkpoint
from alphanovo.utils.logging import configure_logging
from experiments.ablations.baseline import TARGET_STEPS, checkpoint_progress, continue_job
from experiments.ablations.run import REPOSITORY, source_digest, train_session, validate_output_root, variant_names

app = typer.Typer(no_args_is_help=True)
SESSION_SECONDS = 79200


def remaining_variants() -> list[str]:
    """Return training variants without submitting another baseline."""
    return [name for name in variant_names() if name != "baseline"]


def configuration_digest(path: Path) -> str:
    """Fingerprint the resolved run configuration rather than repository sources."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preparation_overrides(manifest: dict) -> list[str]:
    """Resolve one variant with the baseline allocation and bounded session policy."""
    return [
        f"+ablations/training={manifest['variant']}",
        "+ablations/training/production=reference",
        f"logs.path={manifest['output_root']}",
        f"logs.wandb.id={manifest['wandb_id']}",
        f"logs.wandb.name={manifest['wandb_id']}",
        "logs.wandb.notes=Matched ablation with full optimizer schedule and safe allocation continuation.",
        "logs.wandb.tags=[alphanovo,ablations,hero-410748,v083_ptmsplit]",
        "training.resume_from_checkpoint=none",
        "ablation.runtime.require_resume=false",
    ]


def validate_configuration(config: DictConfig, manifest: dict) -> None:
    """Reject altered schedules, allocation sizes, or persistent run identities."""
    expected = {
        "ablation.name": manifest["variant"],
        "ablation.runtime.session_seconds": SESSION_SECONDS,
        "ablation.runtime.verify_restoration": True,
        "training.max_steps": TARGET_STEPS,
        "training.max_epochs": 10 if manifest["variant"] == "bootstrap_none" else 9,
        "training.warmup_iters": 1000,
        "training.schedule_type": "cosine",
        "training.accumulate_grad_batches": 2,
        "training.val_check_interval": 0.25,
        "training.seed.random_seed": 3407,
        "loaders.train_batch_size": 512,
        "compute.devices": 8,
        "compute.num_nodes": 1,
        "compute.n_workers": 2,
        "data.hf_streaming.shuffle_buffer_size": 1000000,
        "logs.path": manifest["output_root"],
        "logs.wandb.id": manifest["wandb_id"],
        "logs.stonks.id": manifest["wandb_id"],
        "logs.stonks.enable": True,
    }
    for key, value in expected.items():
        if OmegaConf.select(config, key) != value:
            raise ValueError(f"Training configuration mismatch for {key}.")


def archive_configuration(output_root: Path, environment: Path, manifest: dict) -> None:
    """Archive the exact resolved configuration executed by subsequent sessions."""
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
    validate_configuration(OmegaConf.create(result.stdout), manifest)
    path = output_root / "resolved-config.yaml"
    path.write_text(result.stdout)
    manifest["configuration_digest"] = configuration_digest(path)


def write_json(path: Path, value: dict) -> None:
    """Replace control metadata atomically before a submitted job can read it."""
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_matrix(path: Path) -> dict:
    """Validate the prepared array before scheduling or selecting a task."""
    matrix = json.loads(path.read_text())
    if Path(matrix["output_root"]).resolve() != path.resolve().parent:
        raise ValueError("Training matrix manifest does not match its output directory.")
    names = [task["variant"] for task in matrix["tasks"]]
    if not names or len(set(names)) != len(names) or any(name not in remaining_variants() for name in names):
        raise ValueError("Training matrix must contain unique non-baseline variants.")
    if not (Path(matrix["environment"]) / "bin/python").is_file():
        raise FileNotFoundError("Prepared uv environment is no longer available.")
    return matrix


def session_overrides(output_root: Path, *, resumed: bool) -> list[str]:
    """Run the archived variant, changing only checkpoint resumption controls."""
    return [
        f"--config-path={output_root}",
        "--config-name=resolved-config",
        f"training.resume_from_checkpoint={'auto' if resumed else 'none'}",
        f"ablation.runtime.require_resume={str(resumed).lower()}",
    ]


def run_session(manifest_path: Path, index: int, *, requeue: bool) -> None:
    """Advance one array task and requeue only its own safely checkpointed job."""
    matrix = load_matrix(manifest_path)
    if not 0 <= index < len(matrix["tasks"]):
        raise ValueError("Invalid training array index.")
    if requeue and (
        os.environ.get("SLURM_ARRAY_JOB_ID") != matrix["job_id"] or os.environ.get("SLURM_ARRAY_TASK_ID") != str(index)
    ):
        raise ValueError("Only the submitted training array task may requeue itself.")
    task = matrix["tasks"][index]
    output_root = validate_output_root(Path(task["output_root"]))
    manifest = json.loads((output_root / "manifest.json").read_text())
    if (
        manifest["variant"] != task["variant"]
        or manifest["target_steps"] != TARGET_STEPS
        or Path(manifest["output_root"]).resolve() != output_root
        or output_root != Path(matrix["output_root"]) / task["variant"]
    ):
        raise ValueError("Training task manifest differs from the prepared study.")
    config_path = output_root / "resolved-config.yaml"
    if configuration_digest(config_path) != manifest["configuration_digest"]:
        raise ValueError("Prepared training configuration changed; create a fresh study.")
    validate_configuration(OmegaConf.load(config_path), manifest)
    configure_logging(output_root / "control.log")
    checkpoint = find_latest_checkpoint(output_root / "checkpoints")
    previous_step = checkpoint_progress(output_root) if checkpoint is not None else 0
    if not 0 <= previous_step <= TARGET_STEPS:
        raise ValueError("Saved optimizer step is outside the training schedule.")
    if previous_step == TARGET_STEPS:
        logger.info("{} is already complete.", task["variant"])
        return
    train_session(session_overrides(output_root, resumed=checkpoint is not None), resumed=checkpoint is not None)
    saved_step = checkpoint_progress(output_root)
    if saved_step <= previous_step:
        raise RuntimeError("Training session did not advance a completed optimizer step.")
    if saved_step > TARGET_STEPS:
        raise ValueError("Saved optimizer step exceeded the training schedule.")
    if requeue:
        continue_job(saved_step, TARGET_STEPS, os.environ["SLURM_JOB_ID"])


def submission_command(manifest_path: Path, matrix: dict, concurrency: int, afterok: str | None) -> list[str]:
    """Build a capped eight-B200 array held until its identity is recorded."""
    if not 1 <= concurrency <= len(matrix["tasks"]):
        raise ValueError("Array concurrency must be between one and the number of variants.")
    if afterok is not None and not afterok.isdecimal():
        raise ValueError("Preflight dependency must be a numeric SLURM job ID.")
    command = [
        "sbatch",
        "--parsable",
        "--hold",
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
        f"--array=0-{len(matrix['tasks']) - 1}%{concurrency}",
        "--job-name=alphanovo-training-ablations",
        f"--chdir={REPOSITORY}",
        f"--output={matrix['output_root']}/slurm-%A_%a.out",
        f"--export=ALL,PYTHONDONTWRITEBYTECODE=1,ABLATION_ENVIRONMENT={matrix['environment']}",
        str(REPOSITORY / "experiments/ablations/training/run.sh"),
        "--manifest",
        str(manifest_path.resolve()),
    ]
    if afterok is not None:
        command.insert(1, f"--dependency=afterok:{afterok}")
    return command


@app.command()
def prepare(
    output_root: Annotated[Path | None, typer.Option()] = None,
    environment: Annotated[Path, typer.Option()] = REPOSITORY / ".venv",
    variant: Annotated[
        list[str] | None, typer.Option(help="Repeat to select a subset; defaults to all ablations.")
    ] = None,
) -> None:
    """Prepare reviewable production configurations without submitting jobs."""
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    output_root = validate_output_root(output_root or REPOSITORY / f"logs/ablations/training/study/{timestamp}")
    names = variant if variant is not None else remaining_variants()
    if not names or len(set(names)) != len(names) or any(name not in remaining_variants() for name in names):
        raise ValueError("Choose unique training variants; the existing baseline is excluded.")
    environment = environment.resolve()
    if not (environment / "bin/python").is_file():
        raise FileNotFoundError(f"No uv environment at {environment}.")
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "submission.log")
    fingerprint = source_digest()
    tasks = []
    for name in names:
        destination = output_root / name
        destination.mkdir()
        manifest = {
            "variant": name,
            "output_root": str(destination),
            "source_digest": fingerprint,
            "wandb_id": f"ablation-{name}-{timestamp}",
            "target_steps": TARGET_STEPS,
            "gpus": 8,
            "gpu_type": "b200",
        }
        archive_configuration(destination, environment, manifest)
        write_json(destination / "manifest.json", manifest)
        tasks.append({"variant": name, "output_root": str(destination)})
    write_json(
        output_root / "manifest.json",
        {
            "output_root": str(output_root),
            "environment": str(environment),
            "tasks": tasks,
            "source_digest": fingerprint,
        },
    )
    logger.info("Prepared {} training variants: {}", len(tasks), output_root / "manifest.json")


@app.command()
def submit(
    manifest: Annotated[Path, typer.Option()],
    concurrency: Annotated[int, typer.Option()] = 1,
    afterok: Annotated[str | None, typer.Option(help="Require this preflight job to succeed first.")] = None,
) -> None:
    """Submit and release a prepared array after recording its exact job ID."""
    manifest = manifest.resolve()
    matrix = load_matrix(manifest)
    if "job_id" in matrix:
        raise ValueError("This training study has already been submitted.")
    command = submission_command(manifest, matrix, concurrency, afterok)
    configure_logging(manifest.parent / "submission.log")
    result = subprocess.run(command, cwd=REPOSITORY, check=True, text=True, capture_output=True)  # noqa: S603
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdecimal():
        raise RuntimeError("sbatch did not return a numeric array job ID.")
    matrix.update(job_id=job_id, concurrency=concurrency, preflight_job_id=afterok, submission_command=command)
    write_json(manifest, matrix)
    subprocess.run(["scontrol", "release", job_id], check=True)  # noqa: S603, S607
    logger.info("Submitted training array {} with concurrency {}: {}", job_id, concurrency, manifest)


@app.command()
def session(
    manifest: Annotated[Path, typer.Option()],
    index: Annotated[int | None, typer.Option()] = None,
    *,
    requeue: Annotated[bool, typer.Option()] = True,
) -> None:
    """Execute the selected prepared task inside its own SLURM allocation."""
    if index is None:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    run_session(manifest, index, requeue=requeue)


if __name__ == "__main__":
    app()
