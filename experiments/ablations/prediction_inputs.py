"""Read saved ablation inputs and align predictions with source spectra."""

import csv
import re
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import h5py
import pyarrow as pa
from omegaconf import OmegaConf
from pyarrow import ipc

from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.tokenizers import Alphabet

REFERENCE_FIELDS = ("spec_idx", "sequence", "mods", "mod_sites")


def load_inference_config(job: dict) -> dict:
    """Load the selected evaluation's resolved inference settings.

    Parameters
    ----------
    job : dict
        Analysis index entry containing the evaluation's ``destination``.

    Returns
    -------
    dict
        Settings from the evaluation directory's ``config.yaml``.
    """
    return cast("dict", OmegaConf.to_container(OmegaConf.load(Path(job["destination"]) / "config.yaml"), resolve=True))


def _reference_rows(path: Path) -> Iterator[dict]:
    if path.suffix == ".hdf":
        with h5py.File(path, "r") as handle:
            columns = {name: handle[f"library/precursor_df/{name}"][:] for name in REFERENCE_FIELDS}
        for values in zip(*columns.values(), strict=True):
            yield dict(zip(columns, values, strict=True))
    if path.suffix == ".arrow":
        with pa.memory_map(str(path), "r") as handle:
            for batch in ipc.open_stream(handle):
                yield from batch.select(REFERENCE_FIELDS).to_pylist()


def source_references(dataset: dict, alphabet: Alphabet) -> tuple[dict, dict]:
    """Encode source labels while retaining their unmodified backbone.

    Parameters
    ----------
    dataset : dict
        Manifested HDF/Arrow dataset with its source file paths.
    alphabet : Alphabet
        Alphabet instantiated by this checkout's inference controller.

    Returns
    -------
    tuple of dict
        Spectrum IDs mapped to backbones and full CLS/sequence/EOS tokens.
    """
    backbones, references = {}, {}
    for path in dataset["files"]:
        for row in _reference_rows(Path(path)):
            identifier = int(row["spec_idx"])
            sequence, mods, sites = (BaseSpectraDataset._normalize_value(row[key]) for key in REFERENCE_FIELDS[1:])
            if identifier in backbones or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", sequence):
                raise ValueError(f"Invalid or duplicate source reference: {dataset['name']}/{identifier}")
            if len(mods.split(";")) != len(sites.split(";")):
                raise ValueError(f"Unpaired source modifications: {dataset['name']}/{identifier}")
            tokens = alphabet.encode(sequence, mods, sites)
            if alphabet.unk_idx in tokens:
                raise ValueError(f"Source label is outside inference alphabet: {dataset['name']}/{identifier}")
            # Deamidated N/Q encode as D/E, so recover backbones from source
            # sequences rather than decoding their chemically equivalent tokens.
            backbones[identifier] = sequence.replace("I", "L")
            references[identifier] = (alphabet.cls_idx, *tokens, alphabet.eos_idx)
    if not backbones:
        raise ValueError(f"No source references: {dataset['name']}")
    return backbones, references


def prediction_rows(output: Path) -> tuple[list[dict], str]:
    """Read nonempty, unique best-beam predictions and their source path.

    Parameters
    ----------
    output : pathlib.Path
        Prediction directory selected by the saved inference configuration.

    Returns
    -------
    tuple of list and str
        CSV rows and the selected prediction filename.
    """
    files = list(output.glob("*_predictions.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one prediction file: {output}")
    with files[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(int(row["beam_rank"]) != 0 for row in rows):
        raise ValueError("Require nonempty best-beam prediction rows.")
    identifiers = [int(row["spec_idx"]) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Prediction spectrum IDs must be unique.")
    return rows, str(files[0])


def align_prediction_rows(rows: list[dict], order: list[int], name: str) -> list[dict]:
    """Order prediction rows by source identity with exact spectrum coverage.

    Parameters
    ----------
    rows : list of dict
        Unique rows from ``prediction_rows``.
    order : list of int
        Sorted spectrum identities from the source references.
    name : str
        Dataset and comparison identifier for diagnostics.

    Returns
    -------
    list of dict
        The same prediction records in source order.
    """
    positions = {int(row["spec_idx"]): row for row in rows}
    if set(positions) != set(order):
        raise ValueError(f"Prediction/reference spectrum coverage differs: {name}")
    return [positions[identifier] for identifier in order]
