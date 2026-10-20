"""Exact raw-spectrum storage for independently owned queries."""

import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import reinjection_spectra as spectra
from experiments.metaproteomics_explorations.validation import require as _require

CACHE_SCHEMA = "native_raw_spectrum_files/v1"
INDEX_SCHEMA = pa.schema(
    [
        ("scan", pa.int64()),
        ("native_id", pa.string()),
        ("ordinal", pa.int64()),
        ("precursor_mz", pa.float64()),
        ("charge", pa.int64()),
        ("mz_dtype", pa.string()),
        ("intensity_dtype", pa.string()),
        ("mz_offset", pa.int64()),
        ("mz_bytes", pa.int64()),
        ("intensity_offset", pa.int64()),
        ("intensity_bytes", pa.int64()),
    ]
)


def _validate_scans(scans: set[int]) -> None:
    _require(
        not any(type(scan) is not int or scan < 1 for scan in scans),
        "Requested native scan numbers must be positive integers",
    )


def build_cache(mzml: Path, scans: set[int], destination: Path) -> dict:
    """Persist exact native arrays in append-only byte files and a typed scan index.

    Parameters
    ----------
    mzml : pathlib.Path
        Source acquisition, fully traversed before completion is published.
    scans : set of int
        Requested native scans, without changing acquisition or peak order.
    destination : pathlib.Path
        Fresh JSON completion anchor, with private companion files beside it.

    Returns
    -------
    dict
        Completed acquisition coverage and paths for every companion file.
    """
    if destination.exists():
        raise FileExistsError(destination)
    _validate_scans(scans)
    paths = {
        name: destination.with_name(destination.stem + suffix)
        for name, suffix in (("index", ".parquet"), ("mz", ".mz.bin"), ("intensity", ".intensity.bin"))
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Raw cache companion files already exist")
    scratch = TemporaryDirectory(prefix="native-raw-cache-")
    partials = {name: Path(scratch.name) / path.name for name, path in paths.items()}
    published = []
    count = peaks = 0
    pending = []
    seen = set()
    try:
        with (
            partials["mz"].open("xb") as mz_handle,
            partials["intensity"].open("xb") as intensity_handle,
            pq.ParquetWriter(partials["index"], INDEX_SCHEMA, compression="zstd") as index,
        ):
            for row in spectra.read_observations(mzml, scans):
                _require(
                    row["scan"] in scans and row["scan"] not in seen,
                    "Raw cache repeats or changes native scan ownership",
                )
                seen.add(row["scan"])
                mz = np.ascontiguousarray(row["peak_mz"])
                intensity = np.ascontiguousarray(row["peak_intensity"])
                pending.append(
                    {
                        **{name: row[name] for name in ("scan", "native_id", "ordinal", "precursor_mz", "charge")},
                        "mz_dtype": mz.dtype.str,
                        "intensity_dtype": intensity.dtype.str,
                        "mz_offset": mz_handle.tell(),
                        "mz_bytes": mz.nbytes,
                        "intensity_offset": intensity_handle.tell(),
                        "intensity_bytes": intensity.nbytes,
                    }
                )
                mz_handle.write(memoryview(mz))
                intensity_handle.write(memoryview(intensity))
                count += 1
                peaks += len(mz)
                if len(pending) == 512:
                    index.write_table(pa.Table.from_pylist(pending, schema=INDEX_SCHEMA))
                    pending.clear()
            if pending:
                index.write_table(pa.Table.from_pylist(pending, schema=INDEX_SCHEMA))
        _require(seen == scans, "Raw cache did not cover every requested native scan")
        for name, path in paths.items():
            files._publish(partials[name], path, exclusive=True)
            published.append(path)
        metadata = {
            "schema": CACHE_SCHEMA,
            "status": "complete",
            "source": str(mzml),
            "scans": sorted(scans),
            "observations": count,
            "peaks": peaks,
            "representation": "Original native dtype and byte order, unfiltered peak order; no mass correction",
            "outputs": {name: str(path) for name, path in paths.items()},
        }
        files.atomic_complete(destination, metadata, exclusive=True)
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        scratch.cleanup()
    return metadata


def cache_metadata(cache: Path) -> dict:
    """Load completed paths and validate the declared native scan population."""
    metadata = json.loads(cache.read_text())
    _require(
        metadata["schema"] == CACHE_SCHEMA and metadata["status"] == "complete",
        "Raw cache acquisition traversal did not complete in the current file format",
    )
    scans = metadata["scans"]
    _validate_scans(set(scans))
    _require(len(scans) == len(set(scans)) == metadata["observations"], "Raw cache declared scan coverage differs")
    seen = set()
    with pq.ParquetFile(metadata["outputs"]["index"]) as index:
        _require(index.schema_arrow.equals(INDEX_SCHEMA), "Raw cache scan-index schema changed")
        _require(index.metadata.num_rows == metadata["observations"], "Raw cache scan-index coverage changed")
        for batch in index.iter_batches(columns=["scan"], batch_size=65536, use_threads=False):
            for scan in batch.column(0).to_pylist():
                _require(scan not in seen, "Raw cache repeats a native scan")
                seen.add(scan)
    _require(seen == set(scans), "Raw cache scan index differs from declared acquisition coverage")
    return metadata


def read_cached(cache: Path, scans: set[int]) -> Iterator[dict]:
    """Yield only requested owners, in acquisition order, using indexed point reads.

    Query membership never comes from the cache population.
    Returned peak arrays are read-only views of the original byte representation.
    """
    _validate_scans(scans)
    metadata = cache_metadata(cache)
    selected = []
    seen = set()
    with pq.ParquetFile(metadata["outputs"]["index"]) as index:
        for batch in index.iter_batches(batch_size=65536, use_threads=False):
            for row in batch.to_pylist():
                if row["scan"] not in scans:
                    continue
                _require(row["scan"] not in seen, "Raw cache repeats a requested native scan")
                seen.add(row["scan"])
                selected.append(row)
    missing = scans - seen
    if missing:
        raise ValueError(f"Requested native scan {min(missing)} is absent from the completed raw cache")
    arrays = {}
    for name in ("mz", "intensity"):
        path = Path(metadata["outputs"][name])
        arrays[name] = np.memmap(path, dtype=np.uint8, mode="r") if path.stat().st_size else b""
    for row in sorted(selected, key=lambda item: item["ordinal"]):
        peaks = {}
        for name, output in (("mz", "peak_mz"), ("intensity", "peak_intensity")):
            dtype = np.dtype(row[f"{name}_dtype"])
            _require(dtype.kind == "f" and dtype.itemsize in (4, 8), "Invalid raw cache native peak dtype")
            size = row[f"{name}_bytes"]
            offset = row[f"{name}_offset"]
            _require(size >= 0 and size % dtype.itemsize == 0, "Invalid raw cache array byte length")
            _require(
                offset >= 0 and offset + size <= len(arrays[name]),
                "Raw cache array exceeds its exact byte sidecar",
            )
            peaks[output] = np.frombuffer(arrays[name], dtype=dtype, count=size // dtype.itemsize, offset=offset)
        _require(len(peaks["peak_mz"]) == len(peaks["peak_intensity"]), "Raw cache peak arrays have different lengths")
        yield {
            **{name: row[name] for name in ("scan", "native_id", "ordinal", "precursor_mz", "charge")},
            **peaks,
        }
