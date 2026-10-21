"""Save measured spectra for repeated peptide comparisons without rereading mzML.

The mzML reader checks the requested scan numbers and measured arrays once.
Binary files preserve the original peak values, numeric types and ordering. A
Parquet table records the location, charge and precursor mass of each spectrum;
a JSON file records the output paths. Later comparisons read only selected scans.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alphanovo.utils import relations
from experiments.metaproteomics_explorations import reinjection_spectra as spectra
from experiments.metaproteomics_explorations.validation import require as _require

CACHE_SCHEMA = "native_raw_spectrum_files"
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
    """Save the requested measured spectra and their array locations.

    Parameters
    ----------
    mzml : pathlib.Path
        Source mzML acquisition file.
    scans : set of int
        Scan numbers to save, without filtering or reordering their peaks.
    destination : pathlib.Path
        New JSON file; peak arrays and the scan table are written beside it.

    Returns
    -------
    dict
        Saved spectrum and peak counts, source path and output file paths.
    """
    if destination.exists():
        raise FileExistsError(destination)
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
    try:
        with (
            partials["mz"].open("xb") as mz_handle,
            partials["intensity"].open("xb") as intensity_handle,
            pq.ParquetWriter(partials["index"], INDEX_SCHEMA, compression="zstd") as index,
        ):
            for row in spectra.read_observations(mzml, scans):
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

        for name, path in paths.items():
            relations._publish(partials[name], path, exclusive=True)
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

        relations.atomic_complete(destination, metadata, exclusive=True)
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        scratch.cleanup()

    return metadata


def read_cached(cache: Path, scans: set[int]) -> Iterator[dict]:
    """Read selected saved spectra in their original acquisition order.

    Parameters
    ----------
    cache : Path
        JSON file recording the saved peak arrays and scan table.
    scans : set of int
        Scan numbers needed for the current peptide comparisons.

    Yields
    ------
    dict
        Spectrum identity, precursor information and read-only peak arrays
        preserving the measured values and numeric types.
    """
    _validate_scans(scans)
    metadata = json.loads(cache.read_text())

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
