"""Discover source files for configured ablation datasets."""

from pathlib import Path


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
