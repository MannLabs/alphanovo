"""Validate the source data and scientific settings used for ablation inference."""

import re
from pathlib import Path

import h5py
from omegaconf import DictConfig, OmegaConf
from pyarrow import ipc
from pyprojroot import find_root

from alphanovo.utils.window_metadata import validate_isolation_window_completeness

REPOSITORY = find_root("pyproject.toml", start=Path(__file__).resolve())
REGIMES = {"tryptic", "nontryptic", "phospho", "hla", "ptm"}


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


def resolve_path(value: str, relative_to: Path) -> str:
    """Resolve an explicit input path relative to its input YAML.

    Parameters
    ----------
    value : str
        Absolute or relative input path.
    relative_to : pathlib.Path
        Directory containing the input YAML.

    Returns
    -------
    str
        Absolute input path with user expansion applied.
    """
    path = Path(value).expanduser()
    return str((relative_to / path).resolve())


def load_inputs(path: Path, studies: list[str]) -> dict:
    """Load explicit checkpoint paths and annotated holdout inputs.

    Parameters
    ----------
    path : pathlib.Path
        YAML containing ``checkpoints`` and ``datasets``.
    studies : list of str
        Named comparisons to include in the plan.

    Returns
    -------
    dict
        Validated inputs with absolute source paths. Checkpoints may be absent
        while planning, but each path must identify an exact checkpoint file.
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
        Resolved log directory for the runner log and completion status.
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
