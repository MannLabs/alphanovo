"""Helpers for loading and matching dataset-level context vectors."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from loguru import logger

METADATA_CONTEXT_COLUMNS = (
    "metadata_project_name",
    "metadata_partition_name",
    "metadata_raw_name",
)


def _decode_string(value: Any) -> str:
    """Decode bytes-like values into strings.

    Parameters
    ----------
    value : Any
        Value to decode, typically read from an HDF5 dataset.

    Returns
    -------
    str
        The decoded string value.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        return _decode_string(value.item())
    return str(value)


@dataclass
class ContextStore:
    """In-memory storage for context vectors and their IDs.

    Parameters
    ----------
    path : pathlib.Path
        Path to the context JSON file.
    contexts : np.ndarray
        Array of context vectors with shape (num_contexts, context_dim).
    key_to_id : dict[str, int]
        Mapping from context key to its integer ID.
    """

    path: Path
    contexts: np.ndarray
    key_to_id: dict[str, int]

    @classmethod
    def from_json(cls, path: str | Path) -> ContextStore:
        """Load a context store from a JSON file.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the JSON file containing context vectors.

        Returns
        -------
        ContextStore
            Loaded context store with key-to-id mapping.
        """
        resolved_path = Path(path)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Context file not found: {resolved_path}")

        with resolved_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        if not isinstance(data, dict) or not data:
            raise ValueError(f"Context file {resolved_path} must contain a non-empty JSON object.")

        keys = list(data.keys())
        vectors = list(data.values())
        dims = {len(vector) for vector in vectors}
        if len(dims) != 1:
            raise ValueError(f"Context vectors in {resolved_path} have inconsistent lengths: {sorted(dims)}")

        contexts = np.asarray(vectors, dtype=np.float32)
        if contexts.ndim != 2:
            raise ValueError(f"Context vectors in {resolved_path} must be 2D, got shape {contexts.shape}")

        logger.info(f"Loaded {len(keys)} context vectors from {resolved_path}")
        return cls(
            path=resolved_path,
            contexts=contexts,
            key_to_id={key: idx for idx, key in enumerate(keys)},
        )

    def context_id_for_key(self, key: str) -> int:
        """Return the context ID for a given key.

        Parameters
        ----------
        key : str
            Context key to resolve.

        Returns
        -------
        int
            Integer context ID.
        """
        try:
            return self.key_to_id[key]
        except KeyError as exc:
            raise KeyError(f"Context key '{key}' not found in {self.path}") from exc


def context_key_from_hdf(file_handler: h5py.File) -> str:
    """Build the context key for an HDF5 file.

    Parameters
    ----------
    file_handler : h5py.File
        Open HDF5 file handler.

    Returns
    -------
    str
        Context key in the format ``project/partition/raw``.
    """
    precursor_df = file_handler["library"]["precursor_df"]
    missing = [col for col in METADATA_CONTEXT_COLUMNS if col not in precursor_df]
    if missing:
        raise KeyError(f"Missing metadata columns in HDF file: {missing}")

    project = _decode_string(precursor_df["metadata_project_name"][0])
    partition = _decode_string(precursor_df["metadata_partition_name"][0])
    raw_name = _decode_string(precursor_df["metadata_raw_name"][0])
    return f"{project}/{partition}/{raw_name}"


def count_precursors(file_handler: h5py.File, *, min_sequence_coverage: float = 0.0) -> int:
    """Count the number of precursors in a file, honoring sequence coverage filters.

    Parameters
    ----------
    file_handler : h5py.File
        Open HDF5 file handler.
    min_sequence_coverage : float, optional
        Minimum sequence coverage threshold to include precursors.

    Returns
    -------
    int
        Number of precursors in the file after filtering.
    """
    precursor_df = file_handler["library"]["precursor_df"]
    if min_sequence_coverage > 0 and "sequence_coverage" in precursor_df:
        seq_cov = precursor_df["sequence_coverage"][:]
        return int(np.sum(seq_cov >= min_sequence_coverage))
    return int(precursor_df["charge"].shape[0])


def build_file_context_index(
    paths: Sequence[str | Path],
    context_store: ContextStore,
    *,
    min_sequence_coverage: float = 0.0,
) -> tuple[dict[str, int], dict[str, int]]:
    """Build per-file context IDs and precursor counts.

    Parameters
    ----------
    paths : Sequence[str or pathlib.Path]
        HDF5 file paths to inspect.
    context_store : ContextStore
        Loaded context store.
    min_sequence_coverage : float, optional
        Sequence coverage threshold applied when counting precursors.

    Returns
    -------
    tuple[dict[str, int], dict[str, int]]
        Mapping of resolved file path to context ID and precursor count.
    """
    file_context_ids: dict[str, int] = {}
    file_precursor_counts: dict[str, int] = {}

    for path in paths:
        resolved = str(Path(path).resolve())
        with h5py.File(resolved, "r") as handle:
            context_key = context_key_from_hdf(handle)
            context_id = context_store.context_id_for_key(context_key)
            precursor_count = count_precursors(handle, min_sequence_coverage=min_sequence_coverage)
        file_context_ids[resolved] = context_id
        file_precursor_counts[resolved] = precursor_count

    return file_context_ids, file_precursor_counts


def build_context_id_vector(
    paths: Sequence[str | Path],
    file_context_ids: dict[str, int],
    file_precursor_counts: dict[str, int],
) -> np.ndarray:
    """Expand per-file context IDs into a per-precursor vector.

    Parameters
    ----------
    paths : Sequence[str or pathlib.Path]
        HDF5 file paths in the order used to build the precursor table.
    file_context_ids : dict[str, int]
        Mapping of resolved file path to context ID.
    file_precursor_counts : dict[str, int]
        Mapping of resolved file path to precursor count.

    Returns
    -------
    np.ndarray
        Context ID vector aligned with the precursor rows.
    """
    blocks: list[np.ndarray] = []
    for path in paths:
        resolved = str(Path(path).resolve())
        if resolved not in file_context_ids or resolved not in file_precursor_counts:
            raise KeyError(f"Missing context metadata for file {resolved}")
        count = file_precursor_counts[resolved]
        if count > 0:
            blocks.append(np.full(count, file_context_ids[resolved], dtype=np.int64))

    if not blocks:
        return np.zeros((0,), dtype=np.int64)

    return np.concatenate(blocks, axis=0)
