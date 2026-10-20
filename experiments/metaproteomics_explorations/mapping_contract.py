"""Scientific identification, evidence and taxonomy contracts for Figure 5 mapping."""

import json
import math
from itertools import pairwise
from pathlib import Path

import pyarrow as pa
from alphabase.constants.atom import MASS_H2O

from alphanovo.utils import entrapment
from alphanovo.utils.mass_equivalent import AA_MASS
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations.isobaric_taxonomy import _load_taxonomy, _Taxonomy

ACCEPTANCE = entrapment.REPORTED_PSM_ACCEPTANCE

MODEL = "spectrum_constrained_mass_intervals/v1"


SEARCH_ARM = "uhgp90"


SOURCES = {"catalogue": "background", "appended": "prediction"}


SCALE = 1_000_000_000


EVIDENCE_FIELDS = {
    "sample": pa.string(),
    "source": pa.string(),
    "spectrum": pa.string(),
    "search_arm": pa.string(),
    "native_scan": pa.int64(),
    "charge": pa.int64(),
    "norm": pa.string(),
    "sequence": pa.string(),
    "mods": pa.string(),
    "mod_sites": pa.string(),
    "pattern": pa.string(),
    "bond_mask": pa.list_(pa.bool_()),
    "interval_sequences": pa.list_(pa.string()),
    "interval_mass_units": pa.list_(pa.int64()),
    "observed_neutral_mass": pa.float64(),
    "calculated_neutral_mass": pa.float64(),
}


def read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path | str, value: object) -> None:
    relations.atomic_complete(Path(path), value)


def compact(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def mass_profile() -> dict[str, int]:
    profile = {f"AA_{aa}": round(mass * SCALE) for aa, mass in AA_MASS.items() if aa != "L"}
    profile["AA_C"] += round(57.02146 * SCALE)
    profile.update(
        SCALE=SCALE,
        INTERVAL_TOL=round(0.02 * SCALE),
        WATER=round(MASS_H2O * SCALE),
        OXIDATION=round(15.9949 * SCALE),
        ACETYLATION=round(42.0106 * SCALE),
        MAX_VARIABLE_MODS=3,
    )
    return profile


def validate_profile(profile: dict, expected: dict[str, int]) -> None:
    required = {
        "mass_scale": SCALE,
        "water_mass_units": expected["WATER"],
        "cam_mass_units": round(57.02146 * SCALE),
        "oxidation_mass_units": expected["OXIDATION"],
        "acetylation_mass_units": expected["ACETYLATION"],
        "max_variable_mods": 3,
        "interval_tolerance_da": 0.02,
        "precursor_ppm": 20,
        "isotope_errors": [0, 1, 2, 3],
    }
    for key, value in required.items():
        if profile.get(key) != value:
            raise ValueError(f"Evidence profile mismatch for {key}: {profile.get(key)!r} != {value!r}")
    for aa, mass in AA_MASS.items():
        if profile["aa_mass_units"].get(aa) != round(mass * SCALE):
            raise ValueError(f"Evidence residue mass mismatch: {aa}")
    tolerance = profile.get("calculated_mass_tolerance_da")
    if not isinstance(tolerance, (int, float)) or not 0 < tolerance <= 0.01:
        raise ValueError("Evidence must declare a positive numerical calculated-mass tolerance <=0.01 Da")


def _validate_evidence_mass(row: dict, profile: dict) -> None:
    for field in ("observed_neutral_mass", "calculated_neutral_mass"):
        if not math.isfinite(row[field]) or row[field] <= 0:
            raise ValueError(f"Invalid {field}")
    reconstructed = (sum(row["interval_mass_units"]) + profile["water_mass_units"]) / SCALE
    if abs(reconstructed - row["calculated_neutral_mass"]) > profile["calculated_mass_tolerance_da"]:
        raise ValueError("Interval masses do not reconstruct accepted calculated neutral mass")


def validate_evidence_row(row: dict, run: str, profile: dict, *, search_arm: str = SEARCH_ARM) -> None:
    if any(row[field] is None for field in EVIDENCE_FIELDS):
        raise ValueError(f"Null evidence field: {run} {row.get('spectrum')}")
    if row["sample"] != run or row["source"] not in SOURCES or row["search_arm"] != search_arm:
        raise ValueError("Evidence run/source identity mismatch")
    parts = row["spectrum"].rsplit(".", 3)
    if (
        len(parts) != 4
        or parts[0] != run
        or int(parts[1]) != int(parts[2])
        or int(parts[1]) != row["native_scan"]
        or int(parts[3]) != row["charge"]
    ):
        raise ValueError(f"Evidence scan/charge mismatch: {row['spectrum']}")
    norm = normalize_peptide_sequence(row["sequence"])
    if not norm or norm != row["norm"] or set(norm) - (set(AA_MASS) - {"L"}):
        raise ValueError("Invalid normalized evidence sequence")
    mask = row["bond_mask"]
    if len(mask) != len(norm) - 1 or any(type(value) is not bool for value in mask):
        raise ValueError("Invalid observed bond mask")
    cuts = [0] + [index + 1 for index, covered in enumerate(mask) if covered] + [len(norm)]
    intervals = [norm[start:end] for start, end in pairwise(cuts)]
    if intervals != row["interval_sequences"] or len(intervals) != len(row["interval_mass_units"]):
        raise ValueError("Intervals do not preserve this spectrum's observed boundaries")
    if any(type(mass) is not int or mass <= 0 for mass in row["interval_mass_units"]):
        raise ValueError("Invalid interval mass")
    _validate_evidence_mass(row, profile)


def _taxonomy_sources(preparation: dict) -> tuple[_Taxonomy, dict[int, int], set[int]]:
    taxonomy = _load_taxonomy(Path(preparation["references"]["nodes"]), Path(preparation["references"]["names"]))
    auxiliary = preparation["auxiliary_taxonomy"]
    aliases = {}
    with Path(auxiliary["merged.dmp"]).open() as stream:
        for line in stream:
            fields = line.split("|")
            aliases[int(fields[0])] = int(fields[1])
    with Path(auxiliary["delnodes.dmp"]).open() as stream:
        deleted = {int(line.split("|", 1)[0]) for line in stream}
    return taxonomy, aliases, deleted


def result_status(*, search_complete: bool, taxonomy_complete: bool, has_hits: bool) -> str:
    if not search_complete:
        return "incomplete_search_known_hits" if has_hits else "incomplete_search_no_known_hits"
    if not taxonomy_complete:
        return "incomplete_taxonomy"
    return "complete_hit" if has_hits else "complete_no_hit"
