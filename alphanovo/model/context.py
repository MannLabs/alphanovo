"""Experiment context key matching and lookup utilities.

This module provides helpers to map arbitrary experiment keys present in a
JSON file to the stem names of the spectral library HDF files, and expose a
simple API for retrieving per-file context vectors.

Typical usage integrates these vectors into the model as an additional
conditioning signal.

Example
-------
>>> from pathlib import Path
>>> from alphanovo.model.context import ExperimentContext
>>> ctx = ExperimentContext(
...     path=Path('tests/data/contexts.json'),  # doctest: +SKIP
...     data_paths=[Path('data/train'), Path('data/val')],  # doctest: +SKIP
... )
>>> isinstance(ctx.vectors_by_experiment_id, dict)  # doctest: +SKIP
True
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from loguru import logger


def _normalize_context_key(key: str) -> str:
    """Normalize a raw context key to match HDF filenames.

    Parameters
    ----------
    key : str
        Original key from the JSON context. Often looks like
        ``"dataset/evidence_txt/run_id"`` or
        ``"dataset/.../pep_xml/..."``.

    Returns
    -------
    str
        Normalized key where ``/`` are replaced by ``_`` and the string is
        truncated just after ``pep_xml`` or ``_txt`` if either token is present.
        If neither token is found, returns the slash-replaced string.

    Notes
    -----
    - The ``_txt`` rule is designed for keys containing ``evidence_txt``. It
      truncates at the first occurrence of ``_txt``.
    - The ``pep_xml`` rule truncates at the end of the token ``pep_xml``.
    """

    # Replace path separators with underscores
    s = key.replace("/", "_")

    # Prefer truncation at pep_xml if present
    pep_idx = s.find("pep_xml")
    if pep_idx != -1:
        return s[: pep_idx + len("pep_xml")]

    # Otherwise, truncate at the first occurrence of _txt if present
    txt_idx = s.find("_txt")
    if txt_idx != -1:
        return s[: txt_idx + len("_txt")]

    return s


def _collect_hdf_files(data_paths: list[Path]) -> list[Path]:
    """Collect all HDF files from the given paths.

    Parameters
    ----------
    data_paths : list[Path]
        List of paths (directories or files) to search for HDF files.

    Returns
    -------
    list[Path]
        List of HDF file paths found.
    """
    data_files = []
    for data_path in data_paths:
        if data_path.is_dir():
            data_files.extend(sorted(p for p in data_path.glob("*.hdf") if p.is_file()))
        elif data_path.is_file() and data_path.suffix.lower() in {".hdf", ".h5"}:
            data_files.append(data_path)
    return data_files


def _match_context_keys_to_files(
    data: dict[str, list[float]],
    stems: dict[Path, str],
) -> tuple[list[dict[str, str | list[float]]], set[Path], list[str]]:
    """Match context keys to file stems and build result entries.

    Parameters
    ----------
    data : dict[str, list[float]]
        Context data mapping keys to vectors.
    stems : dict[Path, str]
        Mapping from file paths to their stems.

    Returns
    -------
    tuple[list[dict], set[Path], list[str]]
        Result entries, matched file paths, and unmatched context keys.
    """
    result: list[dict[str, str | list[float]]] = []
    matched_files = set()
    unmatched_context_keys = []

    for context_key, vector in data.items():
        normalized_key = _normalize_context_key(context_key)
        hits = [
            p for p, stem in stems.items()
            if stem == normalized_key or stem.startswith(normalized_key + "_")
        ]

        if hits:
            matched_files.update(hits)
            result.extend([
                {
                    "context_key": context_key,
                    "experiment_id": normalized_key,
                    "vector": torch.tensor(vector),
                }
                for _ in sorted(hits)
            ])
        else:
            unmatched_context_keys.append(context_key)

    return result, matched_files, unmatched_context_keys


def _log_matching_results(
    data: dict[str, list[float]],
    data_files: list[Path],
    matched_files: set[Path],
    unmatched_context_keys: list[str],
    result: list[dict[str, str | list[float]]],
) -> None:
    """Log matching results and statistics.

    Parameters
    ----------
    data : dict[str, list[float]]
        Original context data.
    data_files : list[Path]
        All HDF files found.
    matched_files : set[Path]
        Files that matched context keys.
    unmatched_context_keys : list[str]
        Context keys without matching files.
    result : list[dict]
        Final result entries.
    """
    unmatched_files = [p for p in data_files if p not in matched_files]

    if unmatched_context_keys:
        logger.warning(
            "Found {} context keys without matching files.",
            len(unmatched_context_keys),
        )
    else:
        logger.success("All context keys matched files.")

    if unmatched_files:
        logger.warning(
            "Found {} files without matching context keys.",
            len(unmatched_files),
        )
    else:
        logger.success("All files matched context keys.")

    logger.info(
        "Built entries: context_keys={}, files={}, matched_context_keys={}, matched_files={}, entries={}",
        len(data),
        len(data_files),
        len(data) - len(unmatched_context_keys),
        len(matched_files),
        len(result),
    )


def build_context_entries(
    json_path: str | Path,
    data_paths: str | Path | list[str | Path],
) -> list[dict[str, str | list[float]]]:
    """Build list of context entries with keys and vectors.

    Parameters
    ----------
    json_path : str | pathlib.Path
        Path to a single JSON file containing the contexts dictionary.
    data_paths : str | pathlib.Path | list[str | pathlib.Path]
        Directory or list of directories containing the ``.hdf`` files.

    Returns
    -------
    list[dict[str, str | torch.Tensor]]
        List of dictionaries, each containing:
        - ``context_key``: Original key from the JSON file
        - ``experiment_id``: Normalized key matching the file stem
        - ``vector``: Vector as a torch.Tensor
        Only includes entries where at least one matching file was found.
    """
    json_path = Path(json_path)

    # Normalize data_paths to a list
    if isinstance(data_paths, (str, Path)):
        data_paths = [Path(data_paths)]
    else:
        data_paths = [Path(p) for p in data_paths]

    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    for data_path in data_paths:
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory not found: {data_path}")

    with json_path.open("r") as f:
        data = json.load(f)
        if not isinstance(data, dict):
            raise TypeError(f"JSON file must contain an object mapping: {json_path}")

    data_files = _collect_hdf_files(data_paths)
    stems = {p: p.stem for p in data_files}
    result, matched_files, unmatched_context_keys = _match_context_keys_to_files(data, stems)
    _log_matching_results(data, data_files, matched_files, unmatched_context_keys, result)

    return result


class ExperimentContext:
    """Minimal wrapper around key-to-file matching with fast lookup.

    Parameters
    ----------
    path : str | pathlib.Path
        Path to a single JSON file containing the contexts dictionary.
    data_paths : str | pathlib.Path | list[str | pathlib.Path]
        Directory or list of directories containing the ``.hdf`` files to match.

    Attributes
    ----------
    contexts : dict[str, object]
        Raw JSON mapping loaded from ``path``.
    entries : list[dict[str, str | torch.Tensor]]
        List of dictionaries, each containing:
        - ``context_key``: Original key from the JSON file
        - ``experiment_id``: Normalized key matching the file stem
        - ``vector``: Vector as a torch.Tensor
        Only includes entries where at least one matching file was found.
    vectors_by_experiment_id : dict[str, torch.Tensor]
        Direct mapping from file stem (``experiment_id``) to its vector. If multiple
        HDF files match the same context key (e.g. stem prefixes), the first
        occurrence wins.
    """

    def __init__(self, path: str | Path, data_paths: str | Path | list[str | Path]) -> None:
        path = Path(path)

        with path.open("r") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                raise TypeError(f"JSON file must contain an object mapping: {path}")
        self.contexts: dict[str, object] = data
        self.entries = build_context_entries(path, data_paths)

        # Pre-compute a fast lookup mapping from experiment id to vector
        vectors_by_experiment_id: dict[str, torch.Tensor] = {}
        for e in self.entries:
            fk = str(e["experiment_id"])  # type: ignore[index]
            vec = e["vector"]
            if isinstance(vec, list):  # pragma: no cover - defensive, current builder returns tensors
                vec = torch.tensor(vec)
            if fk not in vectors_by_experiment_id:
                vectors_by_experiment_id[fk] = vec  # keep first match
        self.vectors_by_experiment_id = vectors_by_experiment_id

        # Infer vector dimensionality lazily for convenience
        if self.vectors_by_experiment_id:
            any_vec = next(iter(self.vectors_by_experiment_id.values()))
            self.vector_dim = int(any_vec.numel())
        else:
            self.vector_dim = 0

    def __getitem__(self, key: str) -> object:
        """Return vector for a given experiment id.

        Parameters
        ----------
        key : str
            Normalized file stem key as produced by ``_normalize_context_key``
            or derived from the HDF filename stem.

        Returns
        -------
        object
            The associated vector as a torch.Tensor, if present.
        """
        return self.vectors_by_experiment_id[key]

    def get(self, key: str, default: torch.Tensor | None = None) -> torch.Tensor | None:
        """Lookup helper with a default.

        This mirrors ``dict.get`` semantics and is handy during data loading
        where some files may not have a matching context.
        """
        return self.vectors_by_experiment_id.get(key, default)


def main() -> None:
    """Simple smoke-check for local data layout.

    This does not run any assertions; it constructs the context and prints a
    short summary to logs.
    """

    ctx = ExperimentContext(
        path=Path("./data/metaptcm/v0.7/contexts_PTCM598.json"),
        data_paths=[
            Path("./data/metaptcm/v0.7/training"),
            Path("./data/metaptcm/v0.7/validation"),
        ],
    )
    logger.info(
        "Loaded contexts={}, entries={}",
        len(ctx.contexts),
        len(ctx.entries),
    )


if __name__ == "__main__":
    main()
