"""Launch one MASSIVE baseline with frozen settings and safe continuation."""

import json
import math
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.dataset.arrow_dataset import read_hf_split_num_examples
from alphanovo.runtime.controller import find_latest_checkpoint, resolve_hf_training_schedule
from alphanovo.utils.logging import configure_logging
from experiments.ablations.baseline import TARGET_STEPS, checkpoint_progress, continue_job
from experiments.ablations.run import REPOSITORY, source_digest, train_session, validate_output_root
from experiments.ablations.training.run import configuration_digest, session_overrides, write_json

app = typer.Typer(no_args_is_help=True)


def preparation_overrides(manifest: dict) -> list[str]:
    """Return production overrides for the selected corpus and run identity."""
    return [
        "+ablations/training=baseline",
        "+ablations/training/production=reference",
        "data=massive_metaptcm_deleaked_hf",
        "data.version=massive_metaptcm_deleaked",
        f"data.training_data_path={manifest['data_root']}/train",
        f"data.validation_data_path={manifest['evaluation_root']}/Monodelphis_domestica",
        "data.context_path=null",
        "model.precursor_encoding.include_rt=false",
        "ablation.name=massive_baseline",
        f"training.max_epochs={manifest['max_epochs']}",
        f"logs.path={manifest['output_root']}",
        f"logs.wandb.id={manifest['wandb_id']}",
        f"logs.wandb.name={manifest['wandb_id']}",
        "logs.wandb.notes=MASSIVE deleaked baseline with the original optimizer update budget.",
        "logs.wandb.tags=[alphanovo,baseline,massive,metaptcm_deleaked]",
        "training.resume_from_checkpoint=none",
        "ablation.runtime.require_resume=false",
    ]


def validate_configuration(config: DictConfig, manifest: dict) -> None:
    """Reject changed corpus, training budget, allocation or logger identity."""
    expected = {
        "ablation.name": "massive_baseline",
        "ablation.runtime.session_seconds": 22 * 3600,
        "ablation.runtime.verify_restoration": True,
        "data.training_data_path": f"{manifest['data_root']}/train",
        "data.validation_data_path": f"{manifest['evaluation_root']}/Monodelphis_domestica",
        "data.context_path": None,
        "data.dataset_type": "streaming",
        "data.hf_streaming.shuffle_buffer_size": 1000000,
        "model.precursor_encoding.include_rt": False,
        "model.context_conditioning.enabled": False,
        "training.max_steps": TARGET_STEPS,
        "training.max_epochs": manifest["max_epochs"],
        "training.warmup_iters": 1000,
        "training.accumulate_grad_batches": 2,
        "training.val_check_interval": 0.25,
        "training.seed.random_seed": 3407,
        "loaders.train_batch_size": 512,
        "compute.devices": 8,
        "compute.num_nodes": 1,
        "compute.n_workers": 2,
        "logs.path": manifest["output_root"],
        "logs.wandb.id": manifest["wandb_id"],
        "logs.stonks.id": manifest["wandb_id"],
        "logs.wandb.enable": True,
        "logs.stonks.enable": True,
    }
    for key, value in expected.items():
        if OmegaConf.select(config, key) != value:
            raise ValueError(f"MASSIVE configuration mismatch for {key}.")
    steps_per_epoch, _ = resolve_hf_training_schedule(
        train_examples=manifest["train_examples"],
        max_epochs=config.training.max_epochs,
        val_check_interval=config.training.val_check_interval,
        train_batch_size=config.loaders.train_batch_size,
        accumulate_grad_batches=config.training.accumulate_grad_batches,
        world_size=config.compute.devices,
        limit_train_batches=None,
    )
    if min(config.training.max_steps, steps_per_epoch * config.training.max_epochs) != TARGET_STEPS:
        raise ValueError("The epoch ceiling would truncate the required optimizer update budget.")


def run_session(output_root: Path, *, requeue: bool) -> None:
    """Advance the prepared run and requeue only its own safe checkpoint."""
    output_root = validate_output_root(output_root)
    manifest = json.loads((output_root / "manifest.json").read_text())
    if Path(manifest["output_root"]).resolve() != output_root or manifest["target_steps"] != TARGET_STEPS:
        raise ValueError("MASSIVE manifest differs from its output directory or training budget.")
    if requeue and os.environ.get("SLURM_JOB_ID") != manifest["job_id"]:
        raise ValueError("Only the submitted MASSIVE job may train and requeue itself.")
    configuration = output_root / "resolved-config.yaml"
    if configuration_digest(configuration) != manifest["configuration_digest"]:
        raise ValueError("Prepared configuration changed; create a fresh run.")
    validate_configuration(OmegaConf.load(configuration), manifest)
    configure_logging(output_root / "control.log")
    checkpoint = find_latest_checkpoint(output_root / "checkpoints")
    previous_step = checkpoint_progress(output_root) if checkpoint is not None else 0
    if not 0 <= previous_step <= TARGET_STEPS:
        raise ValueError("Saved optimizer step is outside the training schedule.")
    if previous_step == TARGET_STEPS:
        logger.info("MASSIVE baseline is already complete.")
        return
    train_session(session_overrides(output_root, resumed=checkpoint is not None), resumed=checkpoint is not None)
    saved_step = checkpoint_progress(output_root)
    if saved_step <= previous_step:
        raise RuntimeError("Training session did not advance a completed optimizer step.")
    if saved_step > TARGET_STEPS:
        raise ValueError("Saved optimizer step exceeded the training schedule.")
    records = [json.loads(line) for line in (output_root / "resume.jsonl").read_text().splitlines() if line.strip()]
    ends = [record for record in records if record["event"] == "train_end"]
    if not ends or (saved_step < TARGET_STEPS and ends[-1]["stop_reason"] == "training_complete"):
        raise RuntimeError("Training completed before the required optimizer update budget.")
    if requeue:
        continue_job(saved_step, TARGET_STEPS, manifest["job_id"])


def submission_command(output_root: Path, environment: Path, afterok: str) -> list[str]:
    """Build a held production job dependent on successful smoke completion."""
    if not afterok.isdecimal():
        raise ValueError("Smoke dependency must be a numeric SLURM job ID.")
    return [
        "sbatch",
        "--parsable",
        "--hold",
        f"--dependency=afterok:{afterok}",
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
        "--job-name=massive-deleaked-baseline",
        f"--chdir={REPOSITORY}",
        f"--output={output_root}/slurm-%j.out",
        f"--export=ALL,PYTHONDONTWRITEBYTECODE=1,ABLATION_ENVIRONMENT={environment.resolve()}",
        str(REPOSITORY / "experiments/ablations/training/massive.sh"),
        "--output-root",
        str(output_root),
    ]


@app.command()
def prepare(
    data_root: Annotated[Path, typer.Option()],
    evaluation_root: Annotated[Path, typer.Option()],
    output_root: Annotated[Path, typer.Option()],
    environment: Annotated[Path, typer.Option()] = REPOSITORY / ".venv",
) -> None:
    """Freeze a full baseline configuration without submitting it."""
    data_root, evaluation_root = data_root.resolve(), evaluation_root.resolve()
    output_root, environment = validate_output_root(output_root), environment.resolve()
    if output_root.is_relative_to(data_root) or output_root.is_relative_to(evaluation_root):
        raise ValueError("Source datasets are read-only; choose a separate output directory.")
    if not (environment / "bin/python").is_file():
        raise FileNotFoundError(f"No uv environment at {environment}.")
    train_examples = read_hf_split_num_examples(data_root / "train")
    read_hf_split_num_examples(evaluation_root / "Monodelphis_domestica")
    steps_per_epoch = train_examples // (512 * 8 * 2)
    if steps_per_epoch <= 0:
        raise ValueError("The training split is too small for the production effective batch.")
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "control.log")
    manifest = {
        "output_root": str(output_root),
        "environment": str(environment),
        "data_root": str(data_root),
        "evaluation_root": str(evaluation_root),
        "train_examples": train_examples,
        "target_steps": TARGET_STEPS,
        "max_epochs": math.ceil(TARGET_STEPS / steps_per_epoch),
        "wandb_id": f"massive-baseline-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "source_digest": source_digest(),
        "gpus": 8,
        "gpu_type": "b200",
    }
    result = subprocess.run(  # noqa: S603
        [
            str(environment / "bin/python"),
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
    configuration = output_root / "resolved-config.yaml"
    configuration.write_text(result.stdout)
    manifest["configuration_digest"] = configuration_digest(configuration)
    write_json(output_root / "manifest.json", manifest)
    logger.info("Prepared MASSIVE baseline: {}", output_root / "manifest.json")


@app.command()
def submit(manifest: Annotated[Path, typer.Option()], afterok: Annotated[str, typer.Option()]) -> None:
    """Record the submitted job identity before releasing it to the scheduler."""
    manifest = manifest.resolve()
    metadata = json.loads(manifest.read_text())
    output_root = validate_output_root(manifest.parent)
    if Path(metadata["output_root"]).resolve() != output_root or "job_id" in metadata:
        raise ValueError("The prepared run is mismatched or has already been submitted.")
    configuration = output_root / "resolved-config.yaml"
    if configuration_digest(configuration) != metadata["configuration_digest"]:
        raise ValueError("Prepared configuration changed; create a fresh run.")
    validate_configuration(OmegaConf.load(configuration), metadata)
    command = submission_command(output_root, Path(metadata["environment"]), afterok)
    configure_logging(output_root / "control.log")
    result = subprocess.run(command, cwd=REPOSITORY, check=True, text=True, capture_output=True)  # noqa: S603
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdecimal():
        raise RuntimeError("sbatch did not return a numeric job ID.")
    metadata.update(job_id=job_id, preflight_job_id=afterok, submission_command=command)
    write_json(manifest, metadata)
    subprocess.run(["scontrol", "release", job_id], check=True)  # noqa: S603, S607
    logger.info("Submitted MASSIVE baseline job {}: {}", job_id, manifest)


@app.command()
def session(output_root: Annotated[Path, typer.Option()], *, requeue: Annotated[bool, typer.Option()] = True) -> None:
    """Execute the frozen configuration inside its recorded allocation."""
    run_session(output_root, requeue=requeue)


if __name__ == "__main__":
    app()
