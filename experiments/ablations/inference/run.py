"""Plan paired checkpoint evaluations and run one planned allocation task."""

import csv
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import h5py
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf
from pyarrow import ipc

import alphanovo.utils.resolvers  # noqa: F401
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import validate_isolation_window_completeness

DIRECTORY = Path(__file__).resolve().parent
REPOSITORY = DIRECTORY.parents[2]
PROFILES = {
    "metadata": ("metadata_window", "metadata_ppm"),
    "directions": ("direction_n_to_c", "direction_c_to_n", "direction_pooled"),
    "directions_20": ("direction_n_to_c_20", "direction_c_to_n_20"),
    "beam_count": ("joint_beams_2", "joint_beams_20"),
    "holdouts": ("holdouts",),
    "beam_search": ("holdouts", "no_beam_search"),
}
REGIMES = {"tryptic", "nontryptic", "phospho", "hla", "ptm"}
app = typer.Typer(no_args_is_help=True)


def training_variants() -> set[str]:
    """Return scientific checkpoint names from the training configuration directory."""
    return {path.stem for path in (DIRECTORY.parent / "training").glob("*.yaml") if path.stem != "base"}


def validate_output_root(path: Path, datasets: list[dict]) -> Path:
    """Reject writes into shared or explicitly declared source data."""
    resolved = path.resolve()
    if resolved.is_relative_to(Path("/dais/fs/scratch/mleb")):
        raise ValueError(f"Shared source data is read-only: {resolved}")
    for dataset in datasets:
        source = Path(dataset["path"])
        source_root = source if source.is_dir() else source.parent
        if resolved.is_relative_to(source_root):
            raise ValueError(f"Input source data is read-only: {source_root}")
    return resolved


def resolve_path(value: str, relative_to: Path) -> str:
    """Resolve an explicit input path relative to its YAML manifest."""
    path = Path(value).expanduser()
    return str((relative_to / path).resolve())


def load_inputs(path: Path, studies: list[str]) -> dict:
    """Load explicit checkpoint identities and annotated holdout inputs.

    Parameters
    ----------
    path : pathlib.Path
        YAML containing ``checkpoints`` and ``datasets``.
    studies : list of str
        Named comparisons to include in the plan.

    Returns
    -------
    dict
        Validated inputs with absolute source paths.
    """
    inputs = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    checkpoints, datasets = inputs["checkpoints"], inputs["datasets"]
    names = training_variants()
    if not checkpoints or set(checkpoints) - names:
        raise ValueError(f"Checkpoint names must be drawn from {sorted(names)}.")
    if {"metadata", "directions", "directions_20", "beam_search", "beam_count"} & set(
        studies
    ) and "baseline" not in checkpoints:
        raise ValueError("Paired metadata, direction, and beam-search studies require the baseline checkpoint.")
    for name, checkpoint in checkpoints.items():
        checkpoints[name] = resolve_path(checkpoint, path.resolve().parent)
        if Path(checkpoints[name]).suffix != ".ckpt":
            raise ValueError(f"Provide an exact .ckpt file for {name}.")
    if not datasets or len({dataset["name"] for dataset in datasets}) != len(datasets):
        raise ValueError("Datasets must be nonempty and have unique names.")
    for dataset in datasets:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dataset["name"]):
            raise ValueError(f"Dataset name is not safe for output paths: {dataset['name']!r}")
        if dataset["regime"] not in REGIMES or dataset["dataset_type"] not in {"streaming", "in_memory"}:
            raise ValueError(f"Invalid dataset regime or dataset_type: {dataset['name']}")
        if type(dataset["is_preprocessed"]) is not bool:
            raise TypeError("Dataset is_preprocessed must be explicitly true or false.")
        dataset["path"] = resolve_path(dataset["path"], path.resolve().parent)
    return {"checkpoints": checkpoints, "datasets": datasets}


def file_provenance(path: Path) -> dict:
    """Record source file identity without reading model or dataset tensor payloads."""
    if not path.is_file():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {"path": str(path), "exists": True, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def dataset_provenance(dataset: dict, *, require_windows: bool = False) -> dict:
    """Record the files the existing inference entry point will actually resolve."""
    path = Path(dataset["path"])
    if path.is_file():
        files = [path]
        dataset_type = "in_memory"
    else:
        files = sorted(path.glob("*.hdf"))
        dataset_type = "in_memory"
        if not files:
            dataset_type = "streaming"
            for candidate in [path, *(path / split for split in ("validation", "test", "train"))]:
                files = sorted(candidate.glob("data-*-of-*.arrow"))
                if files:
                    files.append(candidate.parent / "dataset_info.json")
                    break
    if not files or any(not file.is_file() for file in files):
        raise FileNotFoundError(f"No complete HDF or Arrow input found for {dataset['name']}: {path}")
    if dataset["dataset_type"] != dataset_type:
        raise ValueError(f"Dataset {dataset['name']} resolves to {dataset_type}, not {dataset['dataset_type']}.")
    if require_windows:
        validate_window_sources(files)
    return {**dataset, "files": [file_provenance(file) for file in files]}


def validate_window_sources(files: list[Path]) -> None:
    """Require recorded isolation-window columns in each evaluation data file."""
    for file in files:
        if file.suffix == ".arrow":
            with file.open("rb") as handle:
                columns = set(ipc.open_stream(handle).schema.names)
        elif file.suffix == ".hdf":
            with h5py.File(file, "r") as handle:
                columns = set(handle["library"]["precursor_df"])
        else:
            continue
        if not validate_isolation_window_completeness(columns, where=str(file), strict=True):
            raise ValueError(f"Metadata ablation requires recorded isolation windows in {file}.")


def compose_job(variant: str, profile: str, dataset: dict, checkpoint: str, destination: Path) -> tuple[list[str], str]:
    """Pair a checkpoint with its own training architecture and inference-only overrides."""
    run_id = "inference-" + hashlib.sha256(str(destination).encode()).hexdigest()[:20]
    overrides = [
        f"+ablations/training={variant}",
        f"+ablations/inference={profile}",
        f"inference.model.checkpoint={json.dumps(checkpoint)}",
        f"inference.peak_path={json.dumps(dataset['path'])}",
        f"inference.output_path={json.dumps(str(destination / 'results'))}",
        f"data.dataset_type={dataset['dataset_type']}",
        f"loaders.is_preprocessed={str(dataset['is_preprocessed']).lower()}",
        f"logs.path={json.dumps(str(destination))}",
        f"inference_ablation.run_id={run_id}",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY / "config")):
        config = compose(config_name="inference", overrides=overrides)
    return overrides, OmegaConf.to_yaml(config, resolve=True)


def build_plan(inputs: dict, output_root: Path, studies: list[str]) -> dict:
    """Construct matched comparisons without starting a model or submitting jobs.

    Parameters
    ----------
    inputs : dict
        Explicit checkpoint mapping and dataset panel from ``load_inputs``.
    output_root : pathlib.Path
        Fresh artifact directory, outside source data.
    studies : list of str
        One or more of ``metadata``, ``directions``, ``directions_20``,
        ``holdouts``, ``beam_count``, and ``beam_search``.

    Returns
    -------
    dict
        Planned commands, resolved settings, and source provenance.
    """
    if not studies or set(studies) - set(PROFILES) or len(studies) != len(set(studies)):
        raise ValueError(f"Choose unique studies from {sorted(PROFILES)}.")
    output_root = validate_output_root(output_root, inputs["datasets"])
    datasets = [dataset_provenance(dataset, require_windows="metadata" in studies) for dataset in inputs["datasets"]]
    jobs = []
    for study in studies:
        variants = sorted(inputs["checkpoints"]) if study == "holdouts" else ["baseline"]
        for variant in variants:
            for profile in PROFILES[study]:
                for dataset in datasets:
                    destination = output_root / study / variant / profile / dataset["name"]
                    overrides, config_yaml = compose_job(
                        variant, profile, dataset, inputs["checkpoints"][variant], destination
                    )
                    jobs.append(
                        {
                            "index": len(jobs),
                            "study": study,
                            "variant": variant,
                            "profile": profile,
                            "dataset": dataset["name"],
                            "regime": dataset["regime"],
                            "destination": str(destination),
                            "composition_overrides": overrides,
                            "command": [
                                sys.executable,
                                str(REPOSITORY / "scripts/inference.py"),
                                "--config-path",
                                str(destination),
                                "--config-name",
                                "config",
                                f"hydra.run.dir={json.dumps(str(destination))}",
                            ],
                            "config_yaml": config_yaml,
                            "config_sha256": hashlib.sha256(config_yaml.encode()).hexdigest(),
                        }
                    )
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "repository": str(REPOSITORY),
        "output_root": str(output_root),
        "checkpoints": {name: file_provenance(Path(path)) for name, path in inputs["checkpoints"].items()},
        "datasets": datasets,
        "coverage": {
            "checkpoint_variants": sorted(inputs["checkpoints"]),
            "missing_training_variants": sorted(training_variants() - set(inputs["checkpoints"])),
            "dataset_regimes": sorted({dataset["regime"] for dataset in datasets}),
            "missing_regimes": sorted(REGIMES - {dataset["regime"] for dataset in datasets}),
        },
        "jobs": jobs,
    }


def write_plan(record: dict) -> Path:
    """Save each resolved configuration and the inference manifest.

    Parameters
    ----------
    record : dict
        Plan from ``build_plan`` or ``smoke_plan`` with a fresh output directory.

    Returns
    -------
    pathlib.Path
        Saved manifest path.
    """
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
    """Plan one small batch for each profile on the first supplied dataset.

    Parameters
    ----------
    inputs : dict
        Explicit checkpoint mapping and ordered dataset panel.
    output_root : pathlib.Path
        Fresh directory for the smoke artifacts.
    studies : list of str
        Named comparisons to smoke.

    Returns
    -------
    dict
        Inference plan with debug batch limits.
    """
    record = build_plan(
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
    """Require nonempty predictions and finite metrics from a completed smoke.

    Parameters
    ----------
    job : dict
        Planned smoke task whose inference command completed.

    Returns
    -------
    dict
        Profile, prediction count and decoded metrics.
    """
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


def verify_input_identity(record: dict, job: dict) -> dict:
    """Require paired comparisons to load the same planned checkpoint and source files."""
    checkpoint = record["checkpoints"][job["variant"]]
    if not checkpoint["exists"]:
        raise FileNotFoundError(f"Checkpoint was not ready at planning time; create a new plan: {job['variant']}")
    dataset = next(dataset for dataset in record["datasets"] if dataset["name"] == job["dataset"])
    for identity in [checkpoint, *dataset["files"]]:
        if file_provenance(Path(identity["path"])) != identity:
            raise ValueError(f"Paired input changed since planning; create a new plan: {identity['path']}")
    if dataset_provenance(dataset)["files"] != dataset["files"]:
        raise ValueError(f"Paired input files changed since planning; create a new plan: {dataset['path']}")
    return dataset


@app.command()
def plan(
    inputs: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/inference/plan"),
    study: Annotated[list[str] | None, typer.Option(help="Repeat for multiple studies; defaults to all.")] = None,
) -> None:
    """Save resolved configurations and an inference manifest."""
    studies = study or list(PROFILES)
    manifest = build_plan(load_inputs(inputs, studies), output_root, studies)
    path = write_plan(manifest)
    configure_logging(path.parent / "plan.log")
    logger.info("Planned {} evaluations: {}", len(manifest["jobs"]), path)


@app.command()
def run(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    index: Annotated[int, typer.Option(min=0)],
    *,
    execute: Annotated[
        bool, typer.Option("--execute", help="Run this task inside an existing SLURM allocation.")
    ] = False,
) -> None:
    """Print one planned command, or execute it when explicitly requested."""
    manifest = Path(manifest)
    record = json.loads(manifest.read_text())
    if not 0 <= index < len(record["jobs"]):
        raise ValueError(f"Invalid task index {index}; plan contains {len(record['jobs'])} tasks.")
    job = record["jobs"][index]
    destination = validate_output_root(Path(job["destination"]), record["datasets"])
    configure_logging()
    logger.info("Task {}: {}", index, shlex.join(job["command"]))
    if not execute:
        return
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Submit the task with sbatch before using --execute.")
    if int(os.environ.get("SLURM_NTASKS", "1")) != 1:
        raise RuntimeError("Each planned evaluation requires one SLURM task and one GPU.")
    dataset = verify_input_identity(record, job)
    config_yaml = (destination / "config.yaml").read_text()
    if hashlib.sha256(config_yaml.encode()).hexdigest() != job["config_sha256"]:
        raise ValueError(f"Planned inference settings changed; create a new plan: {destination / 'config.yaml'}")
    if (destination / "results").exists():
        raise FileExistsError(f"Results already exist: {destination / 'results'}")
    configure_logging(destination / "runner.log")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([str(REPOSITORY), environment.get("PYTHONPATH", "")])
    started = datetime.now(UTC).isoformat()
    result = subprocess.run(job["command"], cwd=REPOSITORY, env=environment, check=False)  # noqa: S603
    (destination / "execution.json").write_text(
        json.dumps(
            {
                "started_at": started,
                "finished_at": datetime.now(UTC).isoformat(),
                "slurm_job_id": os.environ["SLURM_JOB_ID"],
                "returncode": result.returncode,
                "checkpoint": record["checkpoints"][job["variant"]],
                "dataset": dataset,
                "config_sha256": job["config_sha256"],
            },
            indent=2,
        )
        + "\n"
    )
    result.check_returncode()
    verify_input_identity(record, job)


if __name__ == "__main__":
    app()
