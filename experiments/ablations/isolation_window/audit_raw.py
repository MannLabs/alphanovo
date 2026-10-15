"""Read selected Thermo scan metadata in the existing pixi rawiso environment."""

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

from alpharaw.raw_access.pythermorawfilereader import RawFileReader


def _identity(path: Path) -> dict:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed: {path}")
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def _scan(reader: RawFileReader, scan_index: int) -> dict:
    scan_number = scan_index + 1
    event = reader.GetScanEventForScanNum(scan_number)
    centre = float(event.GetReaction(0).PrecursorMass)
    width = float(event.GetIsolationWidth(0))
    lower, upper = centre - width / 2, centre + width / 2
    target = (lower + upper) / 2
    mono, charge = reader.GetMS2MonoMzAndChargeFromScanNum(scan_number)
    order = reader.GetMSOrderForScanNum(scan_number)
    if order != 2:
        raise ValueError(f"Expected MS2 scan: {scan_number}, got {order}")
    return {
        "source_spec_idx": scan_index,
        "raw_scan_number": scan_number,
        "raw_recorded_centre": centre,
        "raw_recorded_width": width,
        "raw_isolation_window_target_mz": target,
        "raw_isolation_window_lower_offset": target - lower,
        "raw_isolation_window_upper_offset": upper - target,
        "raw_rt": reader.RTFromScanNum(scan_number),
        "raw_charge": charge,
        "raw_monoisotopic_mz": mono,
        "raw_ms_order": order,
    }


def extract_task(output: Path, task_index: int) -> None:
    """Hash an acquisition and extract every requested scan's recorded metadata.

    Parameters
    ----------
    output : Path
        Audit output directory containing the acquisition manifest.
    task_index : int
        Acquisition task index in the prepared manifest.
    """
    task = json.loads((output / "acquisition_tasks.json").read_text())[task_index]
    source, staged = Path(task["source"]), Path(task["staged"])
    source_identity, staged_identity = _identity(source), _identity(staged)
    if source_identity["sha256"] != staged_identity["sha256"]:
        raise ValueError(f"Staged acquisition differs from original: {source}")
    reader = RawFileReader(str(source))
    try:
        rows = [
            {
                "dataset": task["dataset"],
                "metadata_project_name": task["project"],
                "normalized_raw_name": task["normalized_raw_name"],
                **_scan(reader, scan_index),
            }
            for scan_index in task["source_spec_idx"]
        ]
    finally:
        reader.Close()
    if source.stat().st_mtime_ns != source_identity["mtime_ns"]:
        raise ValueError(f"Source modified during extraction: {source}")
    prefix = output / "raw" / f"{task_index:03d}"
    with prefix.with_suffix(".csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = {
        "task": task_index,
        "dataset": task["dataset"],
        "source": source_identity,
        "staged": staged_identity,
        "rows": len(rows),
        "producer": _identity(Path(__file__)),
        "alpharaw_version": importlib.metadata.version("alpharaw"),
        "extraction": "RawFileReader scan event: GetReaction(0).PrecursorMass and GetIsolationWidth(0)",
        "scan_key": "source_spec_idx + 1 = Thermo scan number",
        "window_conversion": "centre +/- width/2, then midpoint and offsets; same arithmetic as historical backfill",
    }
    prefix.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
