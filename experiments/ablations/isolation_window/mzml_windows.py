"""Read recorded mzML precursor metadata without decoding peak arrays."""

import hashlib
import math
import re
from pathlib import Path
from typing import BinaryIO

from lxml import etree

NAMESPACE = "{http://psi.hupo.org/ms/mzml}"
WINDOW_FIELDS = {
    "target_mz": "MS:1000827",
    "lower_offset": "MS:1000828",
    "upper_offset": "MS:1000829",
}


class DigestReader:
    """Hash bytes as the XML parser consumes an already opened source stream."""

    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        """Read bytes and update the source digest."""
        block = self.stream.read(size)
        self.digest.update(block)
        return block


def _cv(element: etree._Element, accession: str) -> etree._Element:
    value = element.find(f"{NAMESPACE}cvParam[@accession='{accession}']")
    if value is None:
        raise ValueError(f"Missing required mzML CV field: {accession}")
    return value


def _scan_id(spectrum: etree._Element) -> int:
    identifier = spectrum.attrib["id"]
    if identifier.isdigit():
        return int(identifier)
    match = re.search(r"(?:^|\s)scan=(\d+)(?:$|\s)", identifier)
    if match is None:
        raise ValueError(f"mzML spectrum lacks an acquisition scan number: {identifier}")
    return int(match.group(1))


def _metadata(spectrum: etree._Element, scan_id: int) -> dict:
    if int(_cv(spectrum, "MS:1000511").attrib["value"]) != 2:
        raise ValueError(f"Requested scan is not MS2: {scan_id}")
    precursor = spectrum.find(f"{NAMESPACE}precursorList/{NAMESPACE}precursor")
    selected = precursor.find(f"{NAMESPACE}selectedIonList/{NAMESPACE}selectedIon")
    isolation = precursor.find(f"{NAMESPACE}isolationWindow")
    scan = spectrum.find(f"{NAMESPACE}scanList/{NAMESPACE}scan")
    time = _cv(scan, "MS:1000016")
    values = {
        "scan_id": scan_id,
        "rt": float(time.attrib["value"]),
        "rt_unit": time.attrib["unitName"],
        "observed_mz": float(_cv(selected, "MS:1000744").attrib["value"]),
        "charge": int(_cv(selected, "MS:1000041").attrib["value"]),
        **{name: float(_cv(isolation, accession).attrib["value"]) for name, accession in WINDOW_FIELDS.items()},
    }
    if not all(math.isfinite(values[name]) for name in ("rt", "observed_mz", *WINDOW_FIELDS)):
        raise ValueError(f"Nonfinite acquisition metadata: {scan_id}")
    if values["observed_mz"] <= 0 or values["target_mz"] <= 0 or values["charge"] <= 0:
        raise ValueError(f"Nonpositive precursor metadata: {scan_id}")
    if values["lower_offset"] < 0 or values["upper_offset"] < 0:
        raise ValueError(f"Negative isolation offset: {scan_id}")
    return values


def read_mzml_metadata(path: Path, scan_ids: set[int]) -> tuple[dict[int, dict], dict]:
    """Extract exact recorded fields and hash the source in one bounded pass.

    Parameters
    ----------
    path : Path
        Read-only mzML source acquisition.
    scan_ids : set[int]
        Native acquisition scan numbers, without shifting their origin.

    Returns
    -------
    tuple[dict[int, dict], dict]
        Metadata by scan number and the source receipt. Retention times keep
        their stored units, recorded separately in ``rt_unit``. Peak arrays
        are neither decoded nor interpreted.

    Raises
    ------
    ValueError
        A requested scan is missing, duplicated or has incomplete metadata,
        or the source changes during the read.
    """
    before = path.stat()
    rows, source_files = {}, []
    with path.open("rb") as stream:
        reader = DigestReader(stream)
        context = etree.iterparse(
            reader,
            events=("end",),
            tag=(f"{NAMESPACE}spectrum", f"{NAMESPACE}sourceFile"),
            huge_tree=True,
            no_network=True,
            resolve_entities=False,
        )
        for _, element in context:
            if element.tag == f"{NAMESPACE}sourceFile":
                source_files.append({**dict(element.attrib), "parameters": [dict(item.attrib) for item in element]})
            else:
                scan_id = _scan_id(element)
                if scan_id in scan_ids:
                    if scan_id in rows:
                        raise ValueError(f"Duplicate acquisition scan number: {scan_id}")
                    rows[scan_id] = _metadata(element, scan_id)
            element.clear()
            while element.getprevious() is not None:
                del element.getparent()[0]
        if stream.read(1):
            raise ValueError("XML parser did not consume the complete acquisition")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed during audit: {path}")
    if rows.keys() != scan_ids:
        raise ValueError(f"Missing requested acquisition scans: {len(scan_ids - rows.keys())}")
    receipt = {
        "path": str(path.resolve()),
        "sha256": reader.digest.hexdigest(),
        "bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
        "rows": len(rows),
        "source_files": source_files,
        "extraction": "mzML scan/selectedIon/isolationWindow cvParam values; binary arrays not decoded",
    }
    return rows, receipt
