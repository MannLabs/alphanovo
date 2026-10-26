"""Validate the source data and scientific settings used for ablation inference."""

from pathlib import Path

from omegaconf import DictConfig
from pyprojroot import find_root

REPOSITORY = find_root("pyproject.toml", start=Path(__file__).resolve())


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
        files = [path]
    else:
        files = sorted(path.glob("*.hdf"))
        if not files:
            for candidate in [path, *(path / split for split in ("validation", "test", "train"))]:
                files = sorted(candidate.glob("data-*-of-*.arrow"))
                if files:
                    files.append(candidate.parent / "dataset_info.json")
                    break
    if not files:
        raise FileNotFoundError(f"No HDF or Arrow input found for {dataset['name']}: {path}")
    return {**dataset, "files": [str(file) for file in files]}


def validate_evaluation(config: DictConfig) -> Path:
    """Protect source data and existing outputs before inference.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Saved inference configuration. Relative paths use the repository root,
        matching the inference subprocess's working directory.

    Returns
    -------
    pathlib.Path
        Resolved directory for the runner log.
    """
    source = (REPOSITORY / Path(config.inference.peak_path).expanduser()).resolve()
    dataset = {"path": str(source)}
    destination = validate_output_root(REPOSITORY / Path(config.logs.path).expanduser(), [dataset])
    output = validate_output_root(REPOSITORY / Path(config.inference.output_path).expanduser(), [dataset])
    if output.exists():
        raise FileExistsError(f"Results already exist: {output}")
    return destination
