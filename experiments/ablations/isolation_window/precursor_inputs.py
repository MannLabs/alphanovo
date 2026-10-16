"""Export declared precursor metadata without reading spectral arrays."""

import csv
import json
import math
from collections.abc import Iterator
from numbers import Integral, Real
from pathlib import Path
from typing import Annotated

import h5py
import pyarrow as pa
import typer
from pyarrow import ipc

app = typer.Typer(no_args_is_help=True)

PRECURSOR_FIELDS = (
    "spec_idx",
    "metadata_project_name",
    "raw_name",
    "source_spec_idx",
    "charge",
    "precursor_mz",
    "precursor_mz_observed",
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)
OUTPUT_FIELDS = ("dataset", "regime", *PRECURSOR_FIELDS)


def _arrow_rows(path: Path) -> Iterator[dict]:
    with pa.memory_map(str(path), "r") as handle:
        schema = ipc.open_stream(handle).schema
        indices = [schema.get_field_index(name) for name in PRECURSOR_FIELDS]
        missing = [name for name, index in zip(PRECURSOR_FIELDS, indices, strict=True) if index < 0]
        if missing:
            raise ValueError(f"Missing precursor metadata in {path}: {missing}")
        handle.seek(0)
        options = ipc.IpcReadOptions(included_fields=indices)
        for batch in ipc.open_stream(handle, options=options):
            yield from batch.select(PRECURSOR_FIELDS).to_pylist()


def _hdf_rows(path: Path) -> Iterator[dict]:
    with h5py.File(path, "r") as handle:
        group = handle["library/precursor_df"]
        columns = {name: group[name][:] for name in PRECURSOR_FIELDS}
        if any(values.ndim != 1 for values in columns.values()):
            raise ValueError(f"Precursor metadata columns must be one-dimensional: {path}")
        for values in zip(*columns.values(), strict=True):
            yield {
                name: value.decode("utf-8") if isinstance(value, bytes) else value
                for name, value in zip(PRECURSOR_FIELDS, values, strict=True)
            }


def _validate_row(row: dict, path: Path) -> None:
    for name in ("spec_idx", "source_spec_idx", "charge"):
        value = row[name]
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a defined integer: {path}")
    if row["charge"] <= 0:
        raise ValueError(f"charge must be positive: {path}")
    for name in PRECURSOR_FIELDS[5:]:
        value = row[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a defined finite number: {path}")
        if name.endswith("_offset"):
            if value < 0:
                raise ValueError(f"{name} must be nonnegative: {path}")
        elif value <= 0:
            raise ValueError(f"{name} must be positive: {path}")
    if row["isolation_window_target_mz"] - row["isolation_window_lower_offset"] <= 0:
        raise ValueError(f"isolation-window lower edge must be positive: {path}")


def precursor_rows(manifest: Path) -> Iterator[dict]:
    """Yield original metadata rows in manifest dataset, file and source order.

    Parameters
    ----------
    manifest : pathlib.Path
        Native inference manifest declaring dataset identities and source files.

    Yields
    ------
    dict
        Dataset, regime and unchanged precursor metadata, including label-derived
        theoretical ``precursor_mz`` and model-input ``precursor_mz_observed``.
        JSON sidecars are ignored; isolation windows must already be present.
    """
    record = json.loads(manifest.read_text())
    names = [dataset["name"] for dataset in record["datasets"]]
    if not names or len(set(names)) != len(names):
        raise ValueError("Manifest datasets must be nonempty and have unique names.")
    for dataset in record["datasets"]:
        identifiers = set()
        for identity in dataset["files"]:
            path = Path(identity["path"])
            if path.suffix == ".json":
                continue
            if path.suffix == ".arrow":
                rows = _arrow_rows(path)
            elif path.suffix == ".hdf":
                rows = _hdf_rows(path)
            else:
                raise ValueError(f"Unsupported precursor metadata source: {path}")
            for row in rows:
                _validate_row(row, path)
                identifier = row["spec_idx"]
                if identifier in identifiers:
                    raise ValueError(f"Duplicate spec_idx {identifier} in dataset {dataset['name']}")
                identifiers.add(identifier)
                yield {"dataset": dataset["name"], "regime": dataset["regime"], **row}
        if not identifiers:
            raise ValueError(f"Dataset has no precursor rows: {dataset['name']}")


def export_inputs(manifest: Path, output: Path) -> int:
    """Write unchanged precursor metadata to a fresh CSV.

    Parameters
    ----------
    manifest : pathlib.Path
        Native inference manifest; declared source files are opened read-only.
    output : pathlib.Path
        Explicit CSV destination. Existing files are never overwritten, and a
        partially written CSV is removed if metadata extraction fails.

    Returns
    -------
    int
        Number of original source rows exported, retaining repeated acquisitions.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        try:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            count = 0
            for row in precursor_rows(manifest):
                writer.writerow(row)
                count += 1
        except Exception:
            output.unlink()
            raise
    return count


@app.command()
def run(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Export declared label, model-input and recorded-window metadata to CSV."""
    count = export_inputs(manifest, output)
    typer.echo(f"Exported {count} precursor metadata rows to {output}")


if __name__ == "__main__":
    app()
