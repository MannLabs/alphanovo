"""Translate accepted native PSM chemistry and annotate indexed measured spectra."""

import math
import re
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from alphabase.constants.atom import MASS_H2O
from alphabase.psm_reader.msfragger_reader import MSFraggerModificationTranslator
from alphabase.spectral_library.annotate import add_dense_lib
from alphabase.spectral_library.flat import SpecLibFlat
from pyteomics.auxiliary import HierarchicalOffsetIndex
from pyteomics.mzml import PreIndexedMzML

from alphanovo.constants.search import MASS_UNITS_PER_DA
from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.mass_equivalent import AA_MASS
from experiments.metaproteomics_explorations import mapping_contract

CARBAMIDOMETHYL_MODIFICATION = "Carbamidomethyl@C"


OXIDATION_MODIFICATION = "Oxidation@M"


ACETYLATION_MODIFICATION = "Acetyl@Any_N-term"


MODIFICATION_MASS_UNITS = {
    CARBAMIDOMETHYL_MODIFICATION: 57_021_460_000,
    OXIDATION_MODIFICATION: 15_994_900_000,
    ACETYLATION_MODIFICATION: 42_010_600_000,
}


RESIDUE_MASS_UNITS = {aa: round(mass * MASS_UNITS_PER_DA) for aa, mass in AA_MASS.items()}


WATER_MASS_UNITS = round(MASS_H2O * MASS_UNITS_PER_DA)


CALCULATED_MASS_TOLERANCE_DA = 0.001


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


NATIVE_SCAN_PATTERN = re.compile(r"(?:^|\s)scan=(\d+)(?:\s|$)")


POSITIONAL_MODIFICATION_PATTERN = re.compile(r"(\d+)([A-Z])\(([+-]?\d+(?:\.\d+)?)\)")


TERMINAL_MODIFICATION_PATTERN = re.compile(r"N-term\(([+-]?\d+(?:\.\d+)?)\)")


SPECTRUM_EVIDENCE_SCHEMA = pa.schema(mapping_contract.EVIDENCE_FIELDS)


EXPECTED_SEARCH_PARAMETERS = {
    "precursor_mass_lower": "-20",
    "precursor_mass_upper": "20",
    "precursor_mass_units": "1",
    "precursor_true_tolerance": "20",
    "precursor_true_units": "1",
    "fragment_mass_tolerance": "20",
    "fragment_mass_units": "1",
    "isotope_error": "0/1/2/3",
    "calibrate_mass": "0",
    "max_variable_mods_per_peptide": "3",
    "allow_multiple_variable_mods_on_residue": "0",
    "variable_mod_01": "15.9949 M 3",
    "variable_mod_02": "42.0106 [^ 1",
    "add_C_cysteine": "57.02146",
    "clip_nTerm_M": "1",
    "override_charge": "0",
    "fragment_ion_series": "b,y",
    "max_fragment_charge": "2",
    "digest_min_length": "7",
    "digest_max_length": "50",
    "data_type": "0",
    "mass_offsets": "0.0",
    "use_detailed_offsets": "0",
    "localize_delta_mass": "0",
    "mass_diff_to_variable_mod": "0",
    "decoy_prefix": "rev_",
}


class StrictIndexedMzML(PreIndexedMzML):
    """Refuse pyteomics' otherwise silent whole-file index construction."""

    def build_byte_index(self) -> HierarchicalOffsetIndex:
        index = self._find_index_list()
        if not index or "spectrum" not in index or not index["spectrum"]:
            raise ValueError("Missing/invalid embedded mzML spectrum index; sequential fallback forbidden")
        return index


def read_settings(path: Path | str) -> dict[str, str]:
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


def _validate_effective_settings(params: dict[str, str], params_path: Path) -> None:
    for key, expected in EXPECTED_SEARCH_PARAMETERS.items():
        if params.get(key) != expected:
            raise ValueError(f"Unsupported frozen search profile: {params_path}: {key}={params.get(key)!r}")
    for key, value in params.items():
        if key.startswith("add_") and key != "add_C_cysteine" and float(value) != 0:
            raise ValueError(f"Unexpected fixed modification: {key}={value}")
        if key.startswith("variable_mod_") and key not in ("variable_mod_01", "variable_mod_02"):
            raise ValueError(f"Unexpected variable modification: {key}={value}")


def make_profile(settings: dict, fragment_types: list[str] | tuple[str, ...]) -> dict:
    return {
        "mass_scale": MASS_UNITS_PER_DA,
        "aa_mass_units": RESIDUE_MASS_UNITS,
        "water_mass_units": WATER_MASS_UNITS,
        "cam_mass_units": MODIFICATION_MASS_UNITS[CARBAMIDOMETHYL_MODIFICATION],
        "oxidation_mass_units": MODIFICATION_MASS_UNITS[OXIDATION_MODIFICATION],
        "acetylation_mass_units": MODIFICATION_MASS_UNITS[ACETYLATION_MODIFICATION],
        "max_variable_mods": 3,
        "interval_tolerance_da": 0.02,
        "precursor_ppm": 20.0,
        "isotope_errors": [0, 1, 2, 3],
        "fragment_types": list(fragment_types),
        "fragment_ppm": 20.0,
        "fragment_intensity_threshold": 0.0,
        "search_settings": settings,
        "calculated_mass_tolerance_da": CALCULATED_MASS_TOLERANCE_DA,
        "calculated_mass_tolerance_reason": "1 mDa numerical allowance for rounded Fragger residue constants and printed PSM masses over 7-50 residues; not a matching tolerance",
        "annotation_mass_convention": "AlphaBase standard modification elemental masses; interval sums use exact frozen Fragger modification masses",
        "annotation_preprocessing": "original mzML observed peaks; not a replay of Fragger deisotoping/neutral-loss/top-N preprocessing",
    }


def _validate_raw_modifications(row: dict, sequence: str) -> None:
    # The library translator resolves the chemistry; independently validate
    # raw localization letters, since the translator does not inspect sequence.
    for raw_modification in row["_tmp_mods"].split(","):
        raw = raw_modification.strip()
        if not raw:
            continue
        match = POSITIONAL_MODIFICATION_PATTERN.fullmatch(raw)
        if match:
            site, aa, mass = int(match[1]), match[2], float(match[3])
            if not 1 <= site <= len(sequence) or sequence[site - 1] != aa:
                raise ValueError(f"Modification localization mismatch: {row['spectrum']}: {raw}")
            expected = {"C": 57.02146, "M": 15.9949}.get(aa)
            if expected is None or abs(mass - expected) > 0.0001:
                raise ValueError(f"Unsupported assigned chemistry: {row['spectrum']}: {raw}")
        else:
            terminal = TERMINAL_MODIFICATION_PATTERN.fullmatch(raw)
            if not terminal or abs(float(terminal[1]) - 42.0106) > 0.0001:
                raise ValueError(f"Unsupported terminal chemistry: {row['spectrum']}: {raw}")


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


def _validate_mass_measurements(row: dict, residue_masses: list[int]) -> float:
    reconstructed = (sum(residue_masses) + WATER_MASS_UNITS) / MASS_UNITS_PER_DA
    for name in ("observed_neutral_mass", "calculated_neutral_mass", "precursor_mz"):
        if not math.isfinite(row[name]) or row[name] <= 0:
            raise ValueError(f"Invalid {name}: {row['spectrum']}")
    if not math.isfinite(row["rt"]) or row["rt"] < 0:
        raise ValueError(f"Invalid retention time: {row['spectrum']}")
    delta = abs(reconstructed - row["calculated_neutral_mass"])
    if delta > CALCULATED_MASS_TOLERANCE_DA:
        raise ValueError(f"Calculated mass reconstruction mismatch {delta:.9f} Da: {row['spectrum']}")
    return delta


def translate_batch(rows: list[dict], translator: MSFraggerModificationTranslator) -> Iterator[dict]:
    frame = translator.translate(pd.DataFrame(rows))
    for row in frame.to_dict("records"):
        sequence = row["sequence"]
        _validate_raw_modifications(row, sequence)
        assigned = _assigned_modifications(row, sequence)
        ordered = sorted(assigned.items())
        row["mods"] = ";".join(mod for _, mod in ordered)
        row["mod_sites"] = ";".join(str(site) for site, _ in ordered)
        residue_masses = [RESIDUE_MASS_UNITS[aa] for aa in sequence]
        for site, mod in ordered:
            residue_masses[max(0, site - 1)] += MODIFICATION_MASS_UNITS[mod]
        delta = _validate_mass_measurements(row, residue_masses)
        row["residue_mass_units"] = residue_masses
        row["mass_reconstruction_error_da"] = delta
        yield row


def native_index(reader: PreIndexedMzML) -> dict[int, str]:
    scans = {}
    for native_id in reader.default_index:
        match = NATIVE_SCAN_PATTERN.search(native_id)
        if not match:
            raise ValueError(f"Unparseable native mzML spectrum ID: {native_id}")
        scan = int(match[1])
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
        bonds = bag.bond_coverage.tolist()
        if len(bonds) != len(row["sequence"]) - 1:
            raise ValueError("Cleavage mask length mismatch")
        boundaries = [0] + [i + 1 for i, covered in enumerate(bonds) if covered] + [len(row["sequence"])]
        intervals = [row["norm"][a:b] for a, b in pairwise(boundaries)]
        masses = [sum(row["residue_mass_units"][a:b]) for a, b in pairwise(boundaries)]
        record = {name: row[name] for name in SPECTRUM_EVIDENCE_SCHEMA.names if name in row}
        record.update(
            pattern=bag.to_string(), bond_mask=bonds, interval_sequences=intervals, interval_mass_units=masses
        )
        output.append(record)
    return output, len(ranges), cursor
