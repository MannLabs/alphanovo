"""Private Thermo worker for direct, unsubstituted trailer-field extraction."""

import csv
import hashlib
import inspect
import json
from pathlib import Path

from alpharaw.raw_access.pythermorawfilereader import RawFileReader


def identity(path: Path) -> dict:
    """Hash a read-only file and reject concurrent changes."""
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed during hashing: {path}")
    return {"path": str(path), "sha256": digest, "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def extract(task_path: str, prefix_path: str) -> None:
    """Extract direct trailer text for the exact scans in one prior raw receipt."""
    task = json.loads(Path(task_path).read_text())
    prefix = Path(prefix_path)
    if prefix.with_suffix(".csv").exists() or prefix.with_suffix(".json").exists():
        raise FileExistsError("Raw extraction outputs must be fresh.")
    source = Path(task["prior_source_identity"]["path"])
    current = identity(source)
    if current != task["prior_source_identity"]:
        raise ValueError(f"Original raw changed since the completed acquisition audit: {source}")
    rows = []
    reader = RawFileReader(str(source))
    try:
        for index in task["source_spec_idx"]:
            scan = index + 1
            if reader.GetMSOrderForScanNum(scan) != 2:
                raise ValueError(f"Expected MS2 acquisition scan: {scan}")
            trailer = reader.GetTrailerExtraForScanNum(scan)
            rows.append(
                {
                    "source_spec_idx": index,
                    "raw_scan_number": scan,
                    "raw_trailer_monoisotopic_present": "Monoisotopic M/Z:" in trailer,
                    "raw_trailer_monoisotopic_value": trailer.get("Monoisotopic M/Z:", ""),
                    "raw_trailer_charge_value": trailer.get("Charge State:", ""),
                    "direct_raw_rt": reader.RTFromScanNum(scan),
                    "direct_raw_centre": float(reader.GetScanEventForScanNum(scan).GetReaction(0).PrecursorMass),
                }
            )
    finally:
        reader.Close()
    if (source.stat().st_size, source.stat().st_mtime_ns) != (current["bytes"], current["mtime_ns"]):
        raise ValueError(f"Original raw changed during extraction: {source}")
    with prefix.with_suffix(".csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = {
        "task": task["task"],
        "dataset": task["dataset"],
        "source": current,
        "rows": len(rows),
        "producer": identity(Path(__file__)),
        "thermo_reader": identity(Path(inspect.getfile(RawFileReader))),
        "extraction": "GetTrailerExtraForScanNum(scan)['Monoisotopic M/Z:']; direct text, no fallback",
        "scan_key": "source_spec_idx + 1 = Thermo scan number",
    }
    with prefix.with_suffix(".json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
