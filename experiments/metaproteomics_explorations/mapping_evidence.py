"""Translate accepted FragPipe PSM modifications and annotate their measured spectra.

Accepted PSMs carry FragPipe's assigned modifications; AlphaBase translates them
into modification names and sites, and fixed carbamidomethylation is added to
every cysteine. Each PSM's spectrum is read from its mzML file by native scan
number through the file's embedded index. AlphaBase annotates the observed
fragment ions, and the fragments that are observed mark which residue order of
the peptide is resolved; unresolved stretches become residue groups (anchor
bags) in the ``pattern`` column.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from alphabase.psm_reader.msfragger_reader import MSFraggerModificationTranslator
from alphabase.spectral_library.annotate import add_dense_lib
from alphabase.spectral_library.flat import SpecLibFlat
from pyteomics.auxiliary import HierarchicalOffsetIndex
from pyteomics.mzml import PreIndexedMzML

from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from experiments.metaproteomics_explorations import mapping_contract

CARBAMIDOMETHYL_MODIFICATION = "Carbamidomethyl@C"


OXIDATION_MODIFICATION = "Oxidation@M"


ACETYLATION_MODIFICATION = "Acetyl@Any_N-term"


MODIFICATIONS = (CARBAMIDOMETHYL_MODIFICATION, OXIDATION_MODIFICATION, ACETYLATION_MODIFICATION)


PSM_COLUMNS = {
    "Probability",
    "Spectrum",
    "Spectrum File",
    "Peptide",
    "Peptide Length",
    "Charge",
    "Protein",
    "Assigned Modifications",
    "Calibrated Observed Mass",
    "Calculated Peptide Mass",
    "Observed M/Z",
    "Retention",
    "Protein Start",
}


SPECTRUM_EVIDENCE_SCHEMA = pa.schema(mapping_contract.EVIDENCE_FIELDS)


class StrictIndexedMzML(PreIndexedMzML):
    """Refuse pyteomics' otherwise silent whole-file index construction."""

    def build_byte_index(self) -> HierarchicalOffsetIndex:
        index = self._find_index_list()
        if not index or "spectrum" not in index or not index["spectrum"]:
            raise ValueError("Missing/invalid embedded mzML spectrum index; sequential fallback forbidden")
        return index


def read_settings(path: Path | str) -> dict[str, str]:
    """Read a ``fragger.params`` file.

    Parameters
    ----------
    path : Path or str
        MSFragger parameter file.

    Returns
    -------
    dict of str to str
        Setting names and whitespace-normalized values, without comments.
    """
    settings = {}
    for raw_line in Path(path).read_text().splitlines():
        line = raw_line.partition("#")[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in settings:
            raise ValueError(f"Duplicate setting in {path}: {key}")
        settings[key.strip()] = " ".join(value.split())
    return settings


def _add_fixed_cam(sequence: str, assigned: dict[int, str]) -> None:
    for site, aa in enumerate(sequence, 1):
        if aa == "C":
            if site in assigned and assigned[site] != CARBAMIDOMETHYL_MODIFICATION:
                raise ValueError(f"Conflicting fixed CAM at {site}")
            assigned[site] = CARBAMIDOMETHYL_MODIFICATION


def _assigned_modifications(row: dict, sequence: str) -> dict[int, str]:
    mods = row["mods"].split(";") if row["mods"] else []
    sites = [int(site) for site in row["mod_sites"].split(";")] if row["mod_sites"] else []
    if len(mods) != len(sites):
        raise ValueError("Modification/site count mismatch")
    assigned = {}
    variable_count = 0
    for mod, site in zip(mods, sites, strict=True):
        if site in assigned:
            raise ValueError(f"Duplicate modification at site {site}: {row['spectrum']}")
        if mod == CARBAMIDOMETHYL_MODIFICATION:
            valid = 1 <= site <= len(sequence) and sequence[site - 1] == "C"
        elif mod == OXIDATION_MODIFICATION:
            valid = 1 <= site <= len(sequence) and sequence[site - 1] == "M"
            variable_count += 1
        elif mod == ACETYLATION_MODIFICATION:
            # Query chemistry comes from the accepted peptidoform. Protein-terminal
            # eligibility is checked at each reference hit, not its exported primary assignment.
            valid = site == 0
            variable_count += 1
        else:
            valid = False
        if not valid:
            raise ValueError(f"Unsupported modification/localization {mod}@{site}: {row['spectrum']}")
        assigned[site] = mod
    if variable_count > 3:
        raise ValueError(f"Too many variable modifications: {row['spectrum']}")
    _add_fixed_cam(sequence, assigned)
    return assigned


def translate_batch(rows: list[dict], translator: MSFraggerModificationTranslator) -> Iterator[dict]:
    """Translate FragPipe modifications into AlphaBase names and sites.

    Parameters
    ----------
    rows : list of dict
        PSMs with ``sequence``, ``spectrum`` and FragPipe ``_tmp_mods``.
    translator : MSFraggerModificationTranslator
        AlphaBase translator for the searched modifications.

    Yields
    ------
    dict
        Each row with ``mods`` and ``mod_sites``, including fixed
        carbamidomethylation on every cysteine.
    """
    frame = translator.translate(pd.DataFrame(rows))
    for row in frame.to_dict("records"):
        ordered = sorted(_assigned_modifications(row, row["sequence"]).items())
        row["mods"] = ";".join(mod for _, mod in ordered)
        row["mod_sites"] = ";".join(str(site) for site, _ in ordered)
        yield row


def native_index(reader: PreIndexedMzML) -> dict[int, str]:
    """Map native scan numbers to mzML spectrum IDs.

    Parameters
    ----------
    reader : PreIndexedMzML
        mzML reader with an embedded spectrum index.

    Returns
    -------
    dict of int to str
        Native scan number for each spectrum ID.
    """
    scans = {}
    for native_id in reader.default_index:
        scan = MzMLParser._parse_scan_number(native_id, -1)
        if scan < 1:
            raise ValueError(f"Unparseable native mzML spectrum ID: {native_id}")
        if scan in scans:
            raise ValueError(f"Ambiguous native scan {scan} in mzML index")
        scans[scan] = native_id
    return scans


def _native_spectrum(
    reader: PreIndexedMzML, scans: dict[int, str], row: dict
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    scan = row["native_scan"]
    native_id = scans.get(scan)
    if native_id is None or native_id not in reader.default_index:
        raise ValueError(f"Missing native scan {scan}: {row['sample']} (no sequential fallback)")
    spectrum = reader.get_by_id(native_id)
    if spectrum.get("id") != native_id or spectrum.get("ms level") != 2:
        raise ValueError(f"Indexed spectrum identity/MS level mismatch: {native_id}")
    mzs = np.asarray(spectrum["m/z array"])
    intensities = np.asarray(spectrum["intensity array"])
    if mzs.ndim != 1 or mzs.shape != intensities.shape or not len(mzs):
        raise ValueError(f"Missing or malformed peak arrays: {native_id}")
    if not np.isfinite(mzs).all() or not np.isfinite(intensities).all() or (mzs <= 0).any() or (intensities < 0).any():
        raise ValueError(f"Nonphysical peak values: {native_id}")
    precursors = spectrum.get("precursorList", {}).get("precursor", [])
    ions = [ion for precursor in precursors for ion in precursor.get("selectedIonList", {}).get("selectedIon", [])]
    charges = {int(ion["charge state"]) for ion in ions if "charge state" in ion}
    if not charges:
        raise ValueError(f"Missing native precursor charge: {native_id}")
    return mzs, intensities, charges


def annotate_batch(
    rows: list[dict], reader: PreIndexedMzML, scans: dict[int, str], charged_types: list[str] | tuple[str, ...]
) -> tuple[list[dict], int, int]:
    """Annotate PSM spectra and record the residue order their fragments resolve.

    Parameters
    ----------
    rows : list of dict
        Translated PSMs with ``native_scan``, ``charge``, ``sequence``, ``norm``,
        ``mods``, ``mod_sites``, ``precursor_mz`` and ``rt``.
    reader : PreIndexedMzML
        Indexed mzML reader of the PSMs' acquisition.
    scans : dict of int to str
        Native scan numbers mapped to spectrum IDs, from :func:`native_index`.
    charged_types : list or tuple of str
        AlphaBase fragment types annotated.

    Returns
    -------
    tuple[list[dict], int, int]
        Evidence records with an anchor-bag ``pattern``, the number of
        spectra read and the number of peaks read.
    """
    ranges, spectra, blocks = {}, {}, []
    cursor = 0
    for row in rows:
        scan = row["native_scan"]
        if scan in ranges:
            continue
        mzs, intensities, charges = _native_spectrum(reader, scans, row)
        spectra[scan] = charges
        ranges[scan] = (cursor, cursor + len(mzs))
        cursor += len(mzs)
        blocks.append(pd.DataFrame({"mz": mzs, "intensity": intensities}))
    precursors = []
    for row_id, row in enumerate(rows):
        if row["charge"] not in spectra[row["native_scan"]]:
            raise ValueError(f"PSM/native precursor charge mismatch: {row['spectrum']}")
        start, stop = ranges[row["native_scan"]]
        precursors.append(
            {
                "sequence": row["sequence"],
                "mods": row["mods"],
                "mod_sites": row["mod_sites"],
                "charge": row["charge"],
                "spec_idx": row_id,
                "precursor_mz": row["precursor_mz"],
                "nAA": len(row["sequence"]),
                "rt": row["rt"],
                "flat_frag_start_idx": start,
                "flat_frag_stop_idx": stop,
            }
        )
    flat = SpecLibFlat()
    flat._precursor_df = pd.DataFrame(precursors)
    flat._fragment_df = pd.concat(blocks, ignore_index=True)
    enriched = add_dense_lib(flat, charged_types)
    annotated = enriched.precursor_df
    # spec_idx is a unique batch row ID, not native scan or sorted row position.
    # add_dense_lib restores it through its own sort/merge, even for identical
    # peptidoforms or two search hypotheses on the same native spectrum.
    ids = annotated["spec_idx"].to_numpy(dtype=int)
    if len(ids) != len(rows) or set(ids) != set(range(len(rows))):
        raise ValueError("AlphaBase changed/lost accepted PSM row identities")
    coverage = (enriched._fragment_intensity_df.to_numpy() > 0).any(axis=1)
    output = []
    for item in annotated.itertuples(index=False):
        row = rows[int(item.spec_idx)]
        if (item.sequence, item.mods, item.mod_sites, int(item.charge)) != (
            row["sequence"],
            row["mods"],
            row["mod_sites"],
            row["charge"],
        ):
            raise ValueError("AlphaBase peptidoform/row identity mismatch")
        bag = compute_anchor_bag(row["norm"], coverage[int(item.frag_start_idx) : int(item.frag_stop_idx)])
        record = {name: row[name] for name in SPECTRUM_EVIDENCE_SCHEMA.names if name in row}
        record["pattern"] = bag.to_string()
        output.append(record)
    return output, len(ranges), cursor
