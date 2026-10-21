"""Read the measured spectra assigned to selected peptide matches.

The mzML scan number identifies the spectrum independently of file position.
The reader returns its precursor, charge and original peak arrays, checking that
each requested scan is present once and contains valid MS2 measurements.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from pyteomics import mzml

from alphanovo.utils.converters.mzml_to_speclib import MzMLParser


def read_observations(mzml_path: Path, scans: set[int]) -> Iterator[dict]:
    """Read requested MS2 spectra by scan number without changing their peak arrays.

    Parameters
    ----------
    mzml_path : Path
        Path to the measured mzML acquisition file.
    scans : set of int
        Scan numbers recorded in mzML spectrum identifiers, not file positions.

    Yields
    ------
    dict
        ``scan``, ``native_id``, ``ordinal``, ``precursor_mz``, ``charge``,
        ``peak_mz`` and ``peak_intensity``. Arrays retain the measured values,
        including zero intensities; no peak filtering or mass correction occurs.

    Raises
    ------
    ValueError
        A selected scan is absent, repeated, not MS2, or has invalid evidence.
    """
    if any(type(scan) is not int or scan < 1 for scan in scans):
        raise ValueError("Requested native scan numbers must be positive integers")
    if not scans:
        return

    seen: set[int] = set()
    with mzml.MzML(str(mzml_path), use_index=False, iterative=True, decode_binary=False) as spectra:
        for ordinal, spectrum in enumerate(spectra):
            native_id = spectrum["id"]
            scan = MzMLParser._parse_scan_number(native_id, -1)
            if scan < 1:
                raise ValueError(f"Missing native scan number in {mzml_path}: {native_id}")
            if scan not in scans:
                continue
            if scan in seen:
                raise ValueError(f"Repeated native scan {scan} in {mzml_path}")
            if spectrum["ms level"] != 2:
                raise ValueError(f"Requested scan {scan} is not MS2 in {mzml_path}")

            precursor = MzMLParser._extract_precursor_info(spectrum, ordinal)
            peak_mz = spectrum["m/z array"].decode()
            intensity = spectrum["intensity array"].decode()
            if (
                peak_mz.ndim != 1
                or intensity.shape != peak_mz.shape
                or not np.isfinite(peak_mz).all()
                or not np.isfinite(intensity).all()
                or (peak_mz <= 0).any()
                or (intensity < 0).any()
                or not np.isfinite(precursor["precursor_mz"])
                or precursor["precursor_mz"] <= 0
                or precursor["charge"] <= 0
            ):
                raise ValueError(f"Invalid raw spectrum evidence for scan {scan} in {mzml_path}")

            seen.add(scan)
            yield {
                "scan": scan,
                "native_id": native_id,
                "ordinal": ordinal,
                "precursor_mz": precursor["precursor_mz"],
                "charge": precursor["charge"],
                "peak_mz": peak_mz,
                "peak_intensity": intensity,
            }

    if missing := scans - seen:
        raise ValueError(f"Missing {len(missing)} requested scans in {mzml_path}: {sorted(missing)[:20]}")
