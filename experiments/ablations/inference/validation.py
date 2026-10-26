"""Validate the source data and scientific settings used for ablation inference."""

from pathlib import Path

import h5py
from omegaconf import DictConfig
from pyarrow import ipc
from pyprojroot import find_root

from alphanovo.utils.window_metadata import validate_isolation_window_completeness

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


def dataset_inputs(dataset: dict, *, require_windows: bool = False) -> dict:
    """Describe the source files resolved by the inference entry point.

    Parameters
    ----------
    dataset : dict
        Source dataset with ``name``, ``path`` and ``dataset_type``.
    require_windows : bool, optional
        Require all isolation-window metadata columns in every spectrum file.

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
    if require_windows:
        validate_window_sources(files)
    return {**dataset, "files": [str(file) for file in files]}


def validate_window_sources(files: list[Path]) -> None:
    """Require recorded isolation-window columns in every spectrum data file.

    Parameters
    ----------
    files : list of pathlib.Path
        HDF or Arrow sources, optionally including non-spectrum metadata files.
    """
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


def validate_evaluation(config: DictConfig) -> Path:
    """Validate source and output paths before executing a saved Hydra config.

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
    dataset = {"name": source.stem, "path": str(source), "dataset_type": config.data.dataset_type}
    dataset_inputs(dataset, require_windows=config.inference.precursor_match_mode == "window")
    destination = validate_output_root(paths["logs.path"], [dataset])
    output = validate_output_root(paths["inference.output_path"], [dataset])
    if output.exists():
        raise FileExistsError(f"Results already exist: {output}")
    return destination
