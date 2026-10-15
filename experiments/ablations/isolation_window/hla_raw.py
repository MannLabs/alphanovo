"""Extract the original Thermo metadata for the frozen HLA-II spectra."""

import json
from pathlib import Path

import h5py
import numpy as np
from alpharaw.raw_access.pythermorawfilereader import RawFileReader

from experiments.ablations.isolation_window.audit_raw import _identity, _scan


def _compare_raw(frame: dict[str, np.ndarray], rows: list[dict]) -> tuple[dict, np.ndarray]:
    comparisons = {}
    for stored, recorded in (("rt", "raw_rt"), ("charge", "raw_charge")):
        values = np.asarray([row[recorded] for row in rows])
        comparisons[stored] = {
            "mismatching_rows": int(np.count_nonzero(frame[stored] != values)),
            "maximum_absolute_difference": float(np.abs(frame[stored] - values).max()),
        }
    mono = np.asarray([row["raw_monoisotopic_mz"] for row in rows])
    centre = np.asarray([row["raw_recorded_centre"] for row in rows])
    mono_match, centre_match = frame["precursor_mz"] == mono, frame["precursor_mz"] == centre
    sources = mono_match.astype(np.uint8) + 2 * centre_match.astype(np.uint8)
    comparisons["precursor_mz"] = {
        "mismatching_rows": int(np.count_nonzero(sources == 0)),
        "maximum_absolute_difference": float(
            np.minimum(np.abs(frame["precursor_mz"] - mono), np.abs(frame["precursor_mz"] - centre)).max()
        ),
        "exact_mono_rows": int(mono_match.sum()),
        "exact_centre_rows": int(centre_match.sum()),
        "exact_both_rows": int((mono_match & centre_match).sum()),
    }
    return comparisons, sources


def extract(manifest: Path, task_index: int) -> None:
    """Require exact raw metadata agreement and retain the recorded window arrays.

    Parameters
    ----------
    manifest : pathlib.Path
        Fresh HLA-II manifest inside this worktree's ignored experiment directory.
    task_index : int
        Explicit index selecting one frozen input and its original Thermo file.
    """
    allowed = Path(__file__).resolve().parents[3] / "logs/ablations/isolation_window"
    if not manifest.resolve().is_relative_to(allowed):
        raise ValueError("The raw preparation manifest must stay inside this experiment.")
    task = json.loads(manifest.read_text())["tasks"][task_index]
    receipt_path = Path(task["receipt"]).with_suffix(".raw.json")
    arrays_path = receipt_path.with_suffix(".npz")
    if not receipt_path.resolve().is_relative_to(allowed) or receipt_path.exists() or arrays_path.exists():
        raise FileExistsError("Raw receipts require fresh paths inside the experiment.")
    source, raw = Path(task["source_hdf"]), Path(task["source_raw"])
    source_identity, raw_identity = _identity(source), _identity(raw)
    with h5py.File(source, "r") as handle:
        group = handle["library/precursor_df"]
        frame = {column: group[column][:] for column in ("scan_id", "spec_idx", "rt", "charge", "precursor_mz")}
    scans = frame["scan_id"]
    if not np.array_equal(scans, frame["spec_idx"]) or len(np.unique(scans)) != len(scans) or not (scans > 0).all():
        raise ValueError("Frozen HLA-II scan IDs must be unique, positive and equal to spec_idx.")
    reader = RawFileReader(str(raw))
    try:
        rows = [_scan(reader, int(scan) - 1) for scan in scans]
    finally:
        reader.Close()
    comparisons, mz_sources = _compare_raw(frame, rows)
    receipt = {
        "dataset": task["dataset"],
        "rawbase": task["rawbase"],
        "n_spectra": len(rows),
        "source_hdf": source_identity,
        "source_raw": raw_identity,
        "metadata_comparisons": comparisons,
        "producer": _identity(Path(__file__)),
        "raw_reader": _identity(Path(_scan.__code__.co_filename)),
        "extraction": "Thermo scan events: reaction precursor mass and isolation width; native scan_id without shift",
        "observed_mz": "Exact equality to recorded trailer monoisotopic m/z or recorded reaction centre; input unchanged",
        "observed_mz_source_codes": {"1": "monoisotopic only", "2": "recorded centre only", "3": "both"},
    }
    if source.stat().st_mtime_ns != source_identity["mtime_ns"] or raw.stat().st_mtime_ns != raw_identity["mtime_ns"]:
        raise ValueError("Source files changed during raw metadata extraction.")
    if any(value["mismatching_rows"] for value in comparisons.values()):
        receipt["status"] = "metadata_mismatch"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        raise ValueError(f"Raw metadata disagrees with the frozen inference input: {comparisons}.")
    fields = [f"raw_isolation_window_{suffix}" for suffix in ("target_mz", "lower_offset", "upper_offset")]
    arrays = {field.removeprefix("raw_"): np.asarray([row[field] for row in rows]) for field in fields}
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("Recorded windows must be finite for every spectrum.")
    if (arrays["isolation_window_target_mz"] <= 0).any() or any(
        (arrays[name] < 0).any() for name in ("isolation_window_lower_offset", "isolation_window_upper_offset")
    ):
        raise ValueError("Recorded window centres must be positive and offsets nonnegative.")
    arrays["scan_id"] = scans
    arrays["observed_mz_source"] = mz_sources
    with arrays_path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    receipt.update(status="verified", arrays=_identity(arrays_path))
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
