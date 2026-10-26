"""Validate the source data and scientific settings used for ablation inference."""

from pathlib import Path

from omegaconf import DictConfig
from pyprojroot import find_root

REPOSITORY = find_root("pyproject.toml", start=Path(__file__).resolve())


def training_variants() -> set[str]:
    """Return scientific checkpoint names from the training configurations.

    Returns
    -------
    set of str
        Training variant names, excluding the shared base configuration.
    """
    directory = REPOSITORY / "experiments" / "ablations" / "training"
    return {path.stem for path in directory.glob("*.yaml") if path.stem != "base"}


def validate_output_root(path: Path, datasets: list[dict]) -> Path:
    """Reject writes into shared or explicitly declared source data.

    Parameters
    ----------
    path : pathlib.Path
        Proposed output directory.
    datasets : list of dict
        Source datasets, each containing its input ``path``.

    Returns
    -------
    pathlib.Path
        Resolved output directory outside the source directories.
    """
    resolved = path.expanduser().resolve()
    if resolved.is_relative_to(Path("/dais/fs/scratch/mleb")):
        raise ValueError(f"Shared source data is read-only: {resolved}")
    for dataset in datasets:
        source = Path(dataset["path"]).expanduser().resolve()
        source_root = source if source.is_dir() else source.parent
        if resolved.is_relative_to(source_root):
            raise ValueError(f"Input source data is read-only: {source_root}")
    return resolved


def dataset_inputs(dataset: dict) -> dict:
    """Describe the source files resolved by the inference entry point.

    Parameters
    ----------
    dataset : dict
        Source dataset with ``name``, ``path`` and ``dataset_type``.

    Returns
    -------
    dict
        Dataset fields with resolved source file paths.
    """
    path = Path(dataset["path"])
    if path.is_file():
        if path.suffix != ".hdf":
            raise ValueError(f"Expected an HDF file or an HDF/Arrow dataset directory: {path}")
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
    return {**dataset, "files": [str(file) for file in files]}


def validate_evaluation(config: DictConfig) -> Path:
    """Protect source data and existing outputs before inference.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Resolved inference configuration containing absolute source and output paths.

    Returns
    -------
    pathlib.Path
        Resolved directory for the runner log.
    """
    paths = {
        "inference.model.checkpoint": Path(config.inference.model.checkpoint).expanduser(),
        "inference.peak_path": Path(config.inference.peak_path).expanduser(),
        "inference.output_path": Path(config.inference.output_path).expanduser(),
        "logs.path": Path(config.logs.path).expanduser(),
    }
    for field, path in paths.items():
        if not path.is_absolute():
            raise ValueError(f"{field} must be an absolute path: {path}")
    checkpoint = paths["inference.model.checkpoint"].resolve()
    if checkpoint.suffix != ".ckpt":
        raise ValueError(f"Provide an exact .ckpt file: {checkpoint}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    source = paths["inference.peak_path"].resolve()
    dataset = {"path": str(source)}
    destination = validate_output_root(paths["logs.path"], [dataset])
    output = validate_output_root(paths["inference.output_path"], [dataset])
    if output.exists():
        raise FileExistsError(f"Results already exist: {output}")
    return destination
