"""Peptide-level, observation-owned reduction of matched reinjection searches."""

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, TextIO

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer

from alphanovo.utils.entrapment import ACCEPT_PROBABILITY
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations import reinjection_raw_cache as raw_cache
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations import reinjection_screen_workflow as screen_workflow
from experiments.metaproteomics_explorations.reference_files import NumericFile
from experiments.metaproteomics_explorations.reinjection_index import (
    finalize_reference,
    reference_metadata,
    screen_complete_cohort,
)
from experiments.metaproteomics_explorations.reinjection_provenance import start_workspace, validate_screen_proof
from experiments.metaproteomics_explorations.reinjection_search_space import (
    BOUNDARY,
    searchable_product_forms,
)
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(no_args_is_help=True, add_completion=False)
STATES = frozenset({"complete_hit", "complete_no_hit", "incomplete", "invalid"})
FOLD_NUMBERS = {"A": {1, 4, 7, 10}, "B": {2, 5, 8, 11}, "C": {3, 6, 9, 12}}
ASSESSMENT_COLUMNS = (
    "reference_state",
    "comparison_state",
    "recovery_state",
    "same_spectrum_alternative",
    "elsewhere_alternative",
)
SUPPORT_COLUMNS = ("fold", "candidate_id", "observation_id", "state", "full_length", "witness")
SUPPORT_SCHEMA = pa.schema([(name, pa.bool_() if name == "full_length" else pa.string()) for name in SUPPORT_COLUMNS])
JOIN_POLICY = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "probability_aggregation": "inclusive reported PSM Probability >= 0.99 in every target search condition before counting or peptide deduplication",
    "psm": "target membership in independently Philosopher-filtered psm.tsv with reported Probability >= 0.99",
    "peptide": "literal Peptide membership in independently Philosopher-filtered peptide.tsv",
    "ion": "literal sequence, modified form and charge membership in independently Philosopher-filtered ion.tsv",
    "thresholds": {"psm": 0.01, "ion": 0.01, "peptide": 0.01},
    "target_only": True,
    "target_owners": "nonempty union of Protein and Mapped Proteins with at least one non-decoy accession, independent of primary ordering",
    "spectrum_unit": "acquisition run plus integer native scan; charge excluded",
}
SOURCE_POLICY = {
    "fields": ["Protein", "Mapped Proteins", "Assigned Modifications"],
    "assignment_report": "accepted PSM rows; peptide and ion reports establish independent acceptance, not assignments borrowed across observations",
    "accessions": "exact identifiers in bound target FASTA components; AN support additionally requires the intact I/L-normalized parent and an actually offered localized chemical form",
    "rejected_an_assignments": "reported AN accessions with no intact offered form are retained in the audit and excluded from AN support; valid reference alternatives retain reference support",
    "completeness": "Mapped Proteins column required; empty means no alternatives reported, missing cell remains unresolved; no claim of unreported biological provenance",
    "aggregation": "target observations passing the inclusive reported PSM Probability >= 0.99 threshold and the frozen report intersection, within fold/condition and declared literal or I/L-normalized sequence unit",
    "categories": "reference_shared if any reference; otherwise an_only if explicit AN and no unresolved assignment; otherwise unresolved",
    "shared_audit": "any accepted reference assignment AND any accepted AN assignment, including separate observations",
}


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _record(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    files.atomic_complete(path, value, exclusive=True)


def _rows(path: Path, required: set[str]) -> Iterator[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if required - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: missing fields {sorted(required - set(reader.fieldnames or ()))}")
        yield from reader


def _proteins(row: dict) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            part.strip().split()[0]
            for value in (row["Protein"], row["Mapped Proteins"])
            for part in (value or "").split(",")
            if part.strip()
        )
    )


def _target(row: dict) -> bool:
    return any(not owner.startswith("rev_") for owner in _proteins(row))


def _ion_key(row: dict, *, psm: bool) -> tuple[str, str, int]:
    sequence = row["Peptide" if psm else "Peptide Sequence"]
    modified = row["Modified Peptide" if psm else "Modified Sequence"] or sequence
    charge = int(row["Charge"])
    _require(not charge < 1, "Nonpositive ion charge")
    return sequence, modified, charge


def _spectrum_owner(row: dict, runs: set[str]) -> tuple[str, int, int]:
    parts = row["Spectrum"].rsplit(".", 3)
    if len(parts) != 4:
        raise ValueError(f"Malformed Spectrum {row['Spectrum']}")
    run, first, last, charge = parts
    if run not in runs or not all(part.isdigit() for part in (first, last, charge)):
        raise ValueError(f"Unexpected run/scan/charge {row['Spectrum']}")
    scan, final_scan, charge = int(first), int(last), int(charge)
    if scan < 1 or scan != final_scan or charge != int(row["Charge"]):
        raise ValueError(f"Unexpected run/scan/charge {row['Spectrum']}")
    return run, scan, charge


def _appended_form_inventory(
    products: pd.DataFrame, appended_accessions: set[str], settings: screen.ScreenSettings
) -> dict[str, set[tuple[str, str, str]]]:
    owners = products[["candidate_id", "protein_id", "parent_sequence"]].rename(columns={"parent_sequence": "sequence"})
    validate_candidate_products(products, owners)
    _require(
        bool(set(products.protein_id) <= appended_accessions),
        "Offered AN forms have accessions outside the bound additions",
    )
    inventory = {protein: set() for protein in appended_accessions}
    for product in products.to_dict("records"):
        for form in searchable_product_forms(product, settings):
            mods, sites, _ = screen._chemistry(form.sequence, form.mods, form.mod_sites, settings, protein_nterm=False)
            inventory[product["protein_id"]].add((normalize_peptide_sequence(form.sequence), mods, sites))
    return inventory


@lru_cache(maxsize=65536)
def _reported_form(sequence: str, assigned_modifications: str, settings: screen.ScreenSettings) -> tuple[str, str, str]:
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
    translated = translator.translate(pd.DataFrame([{"_tmp_mods": assigned_modifications}])).iloc[0]
    mods, sites, _ = screen._chemistry(sequence, translated.mods, translated.mod_sites, settings, protein_nterm=True)
    return normalize_peptide_sequence(sequence), mods, sites


def _source_assignments(
    row: dict, reference_accessions: set[str], offered_forms: dict, settings: screen.ScreenSettings
) -> dict:
    proteins = _proteins(row)
    reference = any(protein in reference_accessions for protein in proteins)
    reported = [protein for protein in proteins if protein in offered_forms]
    supported = []
    if reported:
        form = _reported_form(row["Peptide"], row["Assigned Modifications"], settings)
        supported = [protein for protein in reported if form in offered_forms[protein]]
    rejected = [protein for protein in reported if protein not in supported]
    unknown = [protein for protein in proteins if protein not in reference_accessions and protein not in offered_forms]
    unresolved = not row["Protein"] or row["Mapped Proteins"] is None or bool(unknown) or not (reference or supported)
    return {
        "appended_assignment": bool(supported),
        "protein_ids": json.dumps(proteins),
        "appended_protein_ids": json.dumps(supported),
        "rejected_appended_protein_ids": json.dumps(rejected),
        "reference_assignment": reference,
        "unresolved_assignment": unresolved,
        "unresolved_protein_ids": json.dumps(unknown),
        "mapped_proteins_complete": row["Mapped Proteins"] is not None,
    }


def source_summary(observations: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Partition accepted peptide identities while retaining overlapping source flags."""
    _require(
        unit in {"sequence", "normalized_sequence"},
        "Source counting unit must be literal or I/L-normalized sequence",
    )
    flags = ["reference_assignment", "appended_assignment", "unresolved_assignment"]
    accepted = observations.loc[observations.accepted]
    grouped = accepted.groupby(["fold", "arm", unit], as_index=False)[flags].any()
    grouped["shared_source"] = grouped.reference_assignment & grouped.appended_assignment
    grouped["source_category"] = "unresolved"
    grouped.loc[grouped.appended_assignment & ~grouped.unresolved_assignment, "source_category"] = "an_only"
    grouped.loc[grouped.reference_assignment, "source_category"] = "reference_shared"
    return grouped


def source_counts(observations: pd.DataFrame, fold: str, run: str | None = None) -> dict:
    frame = observations.loc[observations.fold.eq(fold)]
    if run is not None:
        frame = frame.loc[frame.run.eq(run)]
    counts = {}
    for unit, label in (("sequence", "literal"), ("normalized_sequence", "normalized")):
        sources = source_summary(frame, unit)
        for arm, name in (("standard", "an_minus"), ("augmented", "an_plus")):
            part = sources.loc[sources.arm.eq(arm)]
            for category in ("reference_shared", "an_only", "unresolved"):
                counts[f"{name}_{label}_{category}"] = int(part.source_category.eq(category).sum())
            counts[f"{name}_{label}_shared_source_audit"] = int(part.shared_source.sum())
            counts[f"{name}_{label}_unresolved_assignment_audit"] = int(part.unresolved_assignment.sum())
    return counts


def combine_states(states: Iterable[str]) -> str:
    """Require complete coverage before publishing a negative explanation."""
    values = list(states)
    _require(not any(value not in STATES for value in values), "Unknown matching completion state")
    if "invalid" in values:
        return "invalid"
    if "incomplete" in values or not values:
        return "incomplete"
    return "complete_hit" if "complete_hit" in values else "complete_no_hit"


def conventional_summary(observations: pd.DataFrame, fold: str, run: str | None = None) -> dict:
    frame = observations.loc[observations["accepted"] & observations["fold"].eq(fold)]
    if run is not None:
        frame = frame.loc[frame["run"].eq(run)]
    minus = frame.loc[frame["arm"].eq("standard")]
    plus = frame.loc[frame["arm"].eq("augmented")]
    a, b = set(minus.normalized_sequence), set(plus.normalized_sequence)
    result = {
        "fold": fold,
        "run": run,
        "shared_sequences": len(a & b),
        "gains": len(b - a),
        "losses": len(a - b),
        "net_change": len(b) - len(a),
    }
    literal_minus, literal_plus = set(minus.sequence), set(plus.sequence)
    result.update(
        literal_shared_sequences=len(literal_minus & literal_plus),
        literal_gains=len(literal_plus - literal_minus),
        literal_losses=len(literal_minus - literal_plus),
        literal_net_change=len(literal_plus) - len(literal_minus),
    )
    for label, part in (("an_minus", minus), ("an_plus", plus)):
        result.update(
            {
                f"{label}_accepted_psms": len(part),
                f"{label}_distinct_spectra": len(part[["run", "scan"]].drop_duplicates()),
                f"{label}_sequences": part.normalized_sequence.nunique(),
                f"{label}_literal_sequences": part.sequence.nunique(),
                f"{label}_appended_sequences": part.loc[part.appended_assignment, "normalized_sequence"].nunique(),
            }
        )
        appended = part.loc[part.appended_assignment]
        result[f"{label}_appended_psms"] = len(appended)
        result[f"{label}_appended_distinct_spectra"] = len(appended[["run", "scan"]].drop_duplicates())
    return result


def candidate_recovery(candidates: pd.DataFrame, observations: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    """Count intact candidate recovery using I/L-equivalent sequence identity.

    Parameters
    ----------
    candidates : pd.DataFrame
        Frozen candidates with I/L-normalized full-length ``sequence`` values.
    observations : pd.DataFrame
        Search observations with acceptance, sequence, fold and run identifiers.
    support : pd.DataFrame
        Intact candidate/observation pairs with screening states.

    Returns
    -------
    pd.DataFrame
        Each candidate with exact (I/L-equivalent), other compatible and total
        full-length recovery flags and supporting runs.
    """
    _require(not candidates[["fold", "candidate_id"]].duplicated().any(), "Duplicate frozen candidate ID")
    accepted = observations.loc[observations.accepted & observations.arm.eq("augmented")].set_index("observation_id")
    candidate_owners = set(zip(candidates.fold, candidates.candidate_id, strict=True))
    support_owners = set(zip(support.fold, support.candidate_id, strict=True))
    _require(
        set(support.observation_id) <= set(accepted.index) and support_owners <= candidate_owners,
        "Recovery support has unknown candidate/fold or unaccepted observation",
    )
    _require(bool(support.full_length.eq(other=True).all()), "Candidate recovery supports only intact offered AN forms")
    groups = dict(iter(support.groupby(["fold", "candidate_id"])))
    rows = []
    for candidate in candidates.to_dict("records"):
        matches = groups.get((candidate["fold"], candidate["candidate_id"]), support.iloc[:0])
        exact, ambiguous, absent = set(), set(), set()
        states = []
        for pair in matches.to_dict("records"):
            observation = accepted.loc[pair["observation_id"]]
            _require(observation["fold"] == candidate["fold"], "Recovery support crosses folds")
            states.append(pair["state"])
            if pair["state"] != "complete_hit":
                continue
            run = observation["run"]
            if normalize_peptide_sequence(observation["sequence"]) == candidate["sequence"]:
                exact.add(run)
            else:
                ambiguous.add(run)
            if observation.get("reference_state") == "complete_no_hit":
                absent.add(run)
        coverage = recovery_coverage_state([candidate.get("recovery_coverage_state", "incomplete")])
        state = combine_states([coverage, *states])
        rows.append(
            {
                **candidate,
                "support_state": state,
                "exact_full_length_recovered": bool(exact),
                "ambiguous_full_length_support": bool(ambiguous),
                "full_length_recovered_at_least_once": bool(exact | ambiguous),
                "fully_screened_reference_absent_recovery": bool(absent),
                "exact_runs": json.dumps(sorted(exact)),
                "ambiguous_runs": json.dumps(sorted(ambiguous)),
                "reference_absent_runs": json.dumps(sorted(absent)),
            }
        )
    columns = [
        *candidates.columns,
        "support_state",
        "exact_full_length_recovered",
        "ambiguous_full_length_support",
        "full_length_recovered_at_least_once",
        "fully_screened_reference_absent_recovery",
        "exact_runs",
        "ambiguous_runs",
        "reference_absent_runs",
    ]
    return pd.DataFrame(rows, columns=columns)


def recovery_coverage_state(states: Iterable[str]) -> str:
    """Propagate exhausted coverage without borrowing another candidate's hit."""
    state = combine_states(states)
    return "complete_no_hit" if state == "complete_hit" else state


def searchable_candidate_forms(
    products: pd.DataFrame, settings: screen.ScreenSettings
) -> Iterator[screen.ReferenceForm]:
    """Use the intact candidate forms actually offered by the native index."""
    _require(
        bool(products.full_length.eq(other=True).all()), "Candidate form inventory contains non-intact AN products"
    )
    for product in products.loc[products.searchable].to_dict("records"):
        yield from searchable_product_forms(product, settings)


def _validate_intact_product(product: dict, parent: dict) -> None:
    _require(
        parent["protein_id"] == product["protein_id"] and parent["sequence"] == product["parent_sequence"],
        "Intact AN product changed its frozen parent candidate",
    )
    start, end = product["parent_start0"], product["parent_end0"]
    _require(
        start == 0 and end == len(parent["sequence"]) and (product["sequence"] == parent["sequence"]),
        "Intact AN product changed its complete parent sequence or interval",
    )
    _require(
        product["search_start0"] == len(BOUNDARY) and product["search_end0"] == len(BOUNDARY) + end,
        "Intact AN product has incompatible encoded search coordinates",
    )


def validate_candidate_products(products: pd.DataFrame, candidates: pd.DataFrame) -> None:
    """Validate intact native products against frozen candidate ownership.

    Parameters
    ----------
    products : pandas.DataFrame
        Native product inventory with complete parent and encoded intervals.
    candidates : pandas.DataFrame
        Frozen candidate identifiers, accessions and complete parent sequences.

    Raises
    ------
    ValueError
        A product is partial, has artificial terminal chemistry or changes its
        frozen parent identity or encoded search interval.
    """
    required = {
        "candidate_id",
        "protein_id",
        "parent_sequence",
        "sequence",
        "parent_start0",
        "parent_end0",
        "search_start0",
        "search_end0",
        "protein_nterm",
        "full_length",
        "searchable",
    }
    _require(
        not required - set(products.columns), "Intact AN products lack candidate, interval or searchability provenance"
    )
    _require(
        not candidates.candidate_id.duplicated().any() and (not candidates.protein_id.duplicated().any()),
        "Frozen candidates have ambiguous candidate/accession owners",
    )
    _require(
        bool(products[["protein_nterm", "full_length", "searchable"]].isin([True, False]).all().all()),
        "Intact AN product flags are missing or invalid",
    )
    _require(not products.protein_nterm.any(), "Artificial AN entries cannot establish biological protein N-termini")
    owners = candidates.set_index("candidate_id").to_dict("index")
    _require(bool(products.full_length.all()), "AN products must be intact full-length parent candidates")
    _require(
        not products.duplicated(["candidate_id", "protein_id"]).any(), "Intact AN product repeats a parent candidate"
    )
    for product in products.to_dict("records"):
        parent = owners.get(product["candidate_id"])
        _require(parent is not None, "Intact AN product changed its frozen parent candidate")
        _validate_intact_product(product, parent)


def peptide_table(observations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    accepted = observations.loc[observations.accepted]
    rows.extend(
        {
            "fold": fold,
            "arm": arm,
            "normalized_sequence": norm,
            "literal_sequences": json.dumps(sorted(set(group.sequence))),
            "modified_forms": json.dumps(sorted(set(group.modified_form))),
            "runs": json.dumps(sorted(set(group.run))),
            "accepted_psms": len(group),
            "distinct_spectra": len(group[["run", "scan"]].drop_duplicates()),
            "appended_assignment": bool(group.appended_assignment.any()),
            "reference_state": combine_states(group.reference_state),
            "comparison_state": combine_states(group.comparison_state),
            "same_spectrum_alternative": bool(group.same_spectrum_alternative.any()),
            "elsewhere_alternative": bool(group.elsewhere_alternative.any()),
        }
        for ((fold, arm, norm), group) in accepted.groupby(["fold", "arm", "normalized_sequence"])
    )
    return pd.DataFrame(rows)


def validate_psm_precursor(
    raw_fields: dict, raw_spectrum: dict, observation: screen.ScreenObservation, settings: screen.ScreenSettings
) -> None:
    """Validate native ownership and both source masses in frozen raw/isotope windows."""
    _require(
        raw_spectrum["charge"] == int(raw_fields["Charge"]) and observation.charge == raw_spectrum["charge"],
        "Accepted PSM/native precursor charge mismatch",
    )
    _require(observation.scan == int(raw_spectrum["scan"]), "Accepted PSM/native scan mismatch")
    _require(
        observation.precursor_mz == float(raw_spectrum["precursor_mz"]),
        "Observation does not use its native precursor",
    )
    reported = float(raw_fields["Observed M/Z"])
    _require(math.isfinite(reported) and math.isfinite(observation.precursor_mz), "Nonfinite accepted precursor")
    bounds = screen._precursor_bounds(observation, settings)
    source = screen.ReferenceForm(
        "source", observation.sequence, observation.mods, observation.mod_sites, protein_nterm=observation.protein_nterm
    )
    source_mz = screen.form_neutral_mass(source, settings) / observation.charge + screen.MASS_PROTON
    _require(
        bool(any(low <= reported <= high for low, high in bounds)),
        "Reported precursor outside frozen raw precursor/isotope windows",
    )
    _require(
        bool(any(low <= source_mz <= high for low, high in bounds)),
        "Accepted source form outside frozen raw precursor/isotope windows",
    )


def _translated(frame: pd.DataFrame) -> dict:
    rows = []
    for item in frame.to_dict("records"):
        raw = json.loads(item["psm_raw"])
        rows.append(
            {
                "observation_id": item["observation_id"],
                "sample": item["run"],
                "native_scan": item["scan"],
                "spectrum": item["spectrum"],
                "charge": item["charge"],
                "sequence": item["sequence"],
                "norm": item["normalized_sequence"],
                "_tmp_mods": raw["Assigned Modifications"],
                "observed_neutral_mass": float(raw["Calibrated Observed Mass"]),
                "calculated_neutral_mass": float(raw["Calculated Peptide Mass"]),
                "precursor_mz": float(raw["Calibrated Observed M/Z"]),
                "rt": float(raw["Retention"]) / 60,
                "protein_nterm": True,
            }
        )
    if not rows:
        return {}
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
    return {row["observation_id"]: row for row in evidence.translate_batch(rows, translator)}


FORM_SCHEMA = pa.schema(
    [
        ("neutral_mass", pa.float64()),
        ("reference_id", pa.string()),
        ("sequence", pa.string()),
        ("mods", pa.string()),
        ("mod_sites", pa.string()),
        ("start0", pa.int64()),
        ("end0", pa.int64()),
        ("protein_nterm", pa.bool_()),
    ]
)
MINUS_OWNER_SCHEMA = pa.schema(
    [
        ("owner_key", pa.uint64()),
        ("reference_id", pa.string()),
        ("run", pa.string()),
        ("scan", pa.int64()),
        ("observation_id", pa.string()),
    ]
)


def _owner_key(reference_id: str) -> int:
    # Full identifiers are checked after numeric lookup, so hash collisions
    # only enlarge the lookup span and cannot change scientific ownership.
    return int.from_bytes(hashlib.sha256(reference_id.encode()).digest()[:8], "big")


def _open_pool_file(descriptor: dict, memory_bytes: int) -> NumericFile:
    _require(memory_bytes > 0, "Assessment pool memory must be positive")
    if descriptor["cache_reservation"] > memory_bytes:
        raise MemoryError("Assessment pool row group exceeds the worker memory allocation")
    return NumericFile(descriptor, cache_groups=1)


class FormIndex:
    """Stream exhaustive precursor windows from an immutable mass-sorted file."""

    def __init__(self, descriptor: dict, settings: screen.ScreenSettings, *, memory_bytes: int) -> None:
        self.settings = settings
        self.memory_bytes = memory_bytes
        self.file = _open_pool_file(descriptor, memory_bytes)

    def close(self) -> None:
        self.file.close()

    def compare(self, observation: screen.ScreenObservation) -> dict:
        spans = []
        for low, high in screen.precursor_neutral_windows(observation, self.settings):
            lower, upper = math.nextafter(low, -math.inf), math.nextafter(high, math.inf)
            start = int(np.searchsorted(self.file.keys, lower, side="left"))
            stop = int(np.searchsorted(self.file.keys, upper, side="right"))
            if start < stop:
                spans.append((start, stop))
        merged = []
        for start, stop in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
            else:
                merged.append((start, stop))
        selected = sum(stop - start for start, stop in merged)
        # The engine retains compatible forms and witnesses. Reserve their
        # Python/native expansion before streaming, even for a dense window.
        required = self.file.descriptor["cache_reservation"] + selected * self.file.descriptor["row_reservation"]
        if required > self.memory_bytes:
            raise MemoryError("Assessment precursor window exceeds the worker memory allocation")

        def forms() -> Iterator[screen.ReferenceForm]:
            for start, stop in merged:
                for batch in self.file.span(start, stop):
                    for row in batch.to_pylist():
                        del row["neutral_mass"]
                        yield screen.ReferenceForm(**row)

        result = screen.screen_complete_pairwise(observation, forms(), self.settings)
        declared = len(self.file.keys)
        result["coverage"].update(
            declared_forms=declared,
            precursor_index_selected=selected,
            precursor_index_rejected=declared - selected,
        )
        return result


def _minus_form_owners(file: NumericFile, reference_id: str, memory_bytes: int) -> list[tuple]:
    key = np.uint64(_owner_key(reference_id))
    start = int(np.searchsorted(file.keys, key, side="left"))
    stop = int(np.searchsorted(file.keys, key, side="right"))
    required = file.descriptor["cache_reservation"] + (stop - start) * file.descriptor["row_reservation"]
    if required > memory_bytes:
        raise MemoryError("Assessment alternative owners exceed the worker memory allocation")
    return [
        (row["run"], row["scan"], row["observation_id"])
        for row in file.rows_between(key, key)
        if row["reference_id"] == reference_id
    ]


def _validate_science(validation: Path) -> str:
    root = validation.resolve().parents[1]
    _require(
        validation.resolve() == root / "provenance/SCREEN_VALIDATION.json",
        "Use the experiment's canonical scientific validation record",
    )
    return validate_screen_proof(root)


QUERY_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("neutral_mass", pa.float64()),
        ("owner_block", pa.int64()),
        ("original", pa.string()),
        ("observation", pa.string()),
        ("invalid", pa.string()),
    ]
)


def publish_mass_blocks(source: Path, destination: Path, block_size: int, *, memory_bytes: int = 256 * 1024**2) -> int:
    """Sort staged physical owners with bounded RAM and publish one row group per block."""
    _require(block_size > 0 and memory_bytes > 0, "Assessment block size and memory must be positive")
    table = files.read_table(source, schema=QUERY_SCHEMA, memory_bytes=memory_bytes)
    keys = ["neutral_mass", "observation_id"]
    _require(not pc.any(pc.is_nan(table["neutral_mass"])).as_py(), "NaN is not a sortable relation key")
    _require(table.group_by(keys).aggregate([]).num_rows == len(table), "Prepared query owners repeat")
    table = table.sort_by([(key, "ascending") for key in keys])
    table = table.set_column(
        QUERY_SCHEMA.get_field_index("owner_block"),
        QUERY_SCHEMA.field("owner_block"),
        pa.array(np.arange(len(table), dtype=np.int64) // block_size),
    )
    with pq.ParquetWriter(destination, QUERY_SCHEMA, compression="zstd") as writer:
        if len(table):
            writer.write_table(table, row_group_size=block_size)
    return (len(table) + block_size - 1) // block_size


def prepared_query_rows(path: Path, shard: int, block_size: int) -> list[tuple]:
    """Read one whole-owner block directly from its sorted Parquet row group."""
    _require(shard >= 0 and block_size > 0, "Invalid prepared owner block")
    with pq.ParquetFile(path) as parquet:
        _require(parquet.schema_arrow.equals(QUERY_SCHEMA), "Prepared owner file schema changed")
        _require(
            parquet.num_row_groups == (parquet.metadata.num_rows + block_size - 1) // block_size,
            "Prepared owner row-group boundaries changed",
        )
        _require(shard < parquet.num_row_groups, "Prepared owner block is outside its file")
        batch = parquet.read_row_group(shard, use_threads=False)
        _require(batch.num_rows <= block_size, "Prepared owner block exceeds its resource bound")
        rows = batch.to_pylist()
    _require(all(row["owner_block"] == shard for row in rows), "Prepared owner block ordering changed")
    return [(row["original"], row["observation"], row["invalid"]) for row in rows]


def _accepted_inputs(root: Path) -> tuple[dict, dict, str]:
    root = root.resolve()
    accepted_path = root / "results/accepted/COMPLETE.json"
    accepted = _json(accepted_path)
    expected_searches = {
        root / f"searches/{fold}/{arm}/COMPLETE.json" for fold in FOLD_NUMBERS for arm in ("standard", "augmented")
    }
    _require(
        len(accepted["searches"]) == 6
        and {Path(value).resolve() for value in accepted["searches"]} == expected_searches,
        "Accepted population does not bind exactly six held-out searches",
    )
    preflight = _json(Path(accepted["preflight"]))
    return preflight, accepted, str(accepted_path)


def _cache_scans(path: Path, run: str) -> set[int]:
    """Project only this acquisition's accepted AN+ scan owners."""
    frame = pd.read_parquet(
        path,
        columns=["scan"],
        filters=[("run", "==", run), ("accepted", "==", True), ("arm", "==", "augmented")],
    )
    return {int(scan) for scan in frame.scan}


def _cache_binding(preflight: dict, accepted_path: str, observations: pd.DataFrame, run: str) -> dict:
    scans = {
        int(scan)
        for scan in observations.loc[
            observations.accepted & observations.arm.eq("augmented") & observations.run.eq(run), "scan"
        ]
    }
    return _cache_scan_binding(preflight, accepted_path, scans, run)


def _cache_scan_binding(preflight: dict, accepted_path: str, scans: set[int], run: str) -> dict:
    sources = {row["run"]: row["mzml"] for row in preflight["runs"]}
    _require(run in sources, "Raw cache acquisition is outside the frozen cohort")
    return {
        "accepted": accepted_path,
        "run": run,
        "source": sources[run],
        "scans": sorted(scans),
        "observations": len(scans),
    }


@app.command("cache-assessment")
def cache_assessment(*, root: Path, run: Annotated[str, typer.Option()], resume: bool = False) -> None:
    """Cache every accepted AN+ spectrum in one acquisition, without de novo eligibility cuts."""
    root = root.resolve()
    preflight, accepted, accepted_path = _accepted_inputs(root)
    scans = _cache_scans(Path(accepted["outputs"]["observations"]), run)
    binding = _cache_scan_binding(preflight, accepted_path, scans, run)
    output = root / "results/raw" / run
    if _completed_assessment_stage(output, binding):
        _assessment_cache(root, binding)
        return
    start_workspace(output, root, binding, resume=resume)
    metadata = raw_cache.build_cache(Path(binding["source"]), scans, output / "spectra.json")
    _require(
        not any(metadata[key] != binding[key] for key in ("source", "scans", "observations")),
        "Raw cache changed acquisition or accepted scan population",
    )
    _record(
        output / "COMPLETE.json",
        {
            "binding": binding,
            "coverage": metadata,
            "command": sys.argv,
            "outputs": {"cache": str(output / "spectra.json")},
        },
    )


def _assessment_cache(root: Path, binding: dict) -> dict:
    run = binding["run"]
    marker = root / "results/raw" / run / "COMPLETE.json"
    completed = _json(marker)
    _require(completed["binding"] == binding, "Raw cache uses another accepted population or acquisition")
    path = Path(completed["outputs"]["cache"])
    metadata = raw_cache.cache_metadata(path)
    _require(
        metadata == completed["coverage"]
        and (not any(metadata[key] != binding[key] for key in ("source", "scans", "observations"))),
        "Raw cache acquisition coverage differs",
    )
    return {"completion": str(marker), "cache": str(path)}


def _assessment_caches(
    root: Path, preflight: dict, accepted_path: str, observations: pd.DataFrame, runs: set[str]
) -> dict:
    return {
        run: _assessment_cache(root, _cache_binding(preflight, accepted_path, observations, run))
        for run in sorted(runs)
    }


def _assessment_inputs(
    root: Path, index: Path, validation: Path, block_size: int
) -> tuple[dict, dict, screen.ScreenSettings, dict]:
    _require(not block_size < 1, "Assessment block size must be positive")
    root = root.resolve()
    _require(
        index.resolve().is_relative_to(root) and validation.resolve() == root / "provenance/SCREEN_VALIDATION.json",
        "Assessment inputs must belong to this experiment",
    )
    proof = _validate_science(validation)
    preflight, accepted, accepted_path = _accepted_inputs(root)
    settings = screen_workflow.settings(preflight)
    metadata = reference_metadata(index)
    _require(
        metadata["status"] == "complete" and metadata["settings"] == asdict(settings),
        "Incomplete or incompatible baseline index",
    )
    _require(
        metadata["partitions"]
        and (not any(not part.get("catalog") or not part.get("catalog_completion") for part in metadata["partitions"])),
        "Production assessment requires completed covering catalogs for every reference partition",
    )
    _require(
        metadata["inputs"] == [preflight["basis"]],
        "Baseline index uses another baseline",
    )
    binding = {
        "accepted": accepted_path,
        "validation": proof,
        "index": str(index),
        "settings": asdict(settings),
        "block_size": block_size,
    }
    return preflight, accepted, settings, binding


def _assessment_defaults(observations: pd.DataFrame) -> pd.DataFrame:
    frame = observations.copy()
    for name in ("reference_state", "comparison_state", "recovery_state"):
        frame[name] = "incomplete"
    for name in ("same_spectrum_alternative", "elsewhere_alternative"):
        frame[name] = False
    return frame


def _completed_assessment_stage(output: Path, binding: dict) -> bool:
    marker = output / "COMPLETE.json"
    if not marker.exists():
        return False
    completed = _json(marker)
    _require(completed["binding"] == binding, "Completed assessment has incompatible settings or partitioning")
    return True


def _prepared_assessment(root: Path, common_binding: dict) -> tuple[dict, str]:
    marker = root / "results/assessment_inputs/COMPLETE.json"
    prepared = _json(marker)
    _require(
        prepared["binding"] == common_binding,
        "Prepared assessment uses another accepted population or scientific contract",
    )
    return prepared, str(marker)


def _write_pool_relation(  # noqa: PLR0913 -- explicit typed relation and sort budget
    rows: Iterable[dict], schema: pa.Schema, key: str, path: Path, *, memory_bytes: int, unique: bool = False
) -> dict:
    """Publish small row groups and mmap keys under the native sort budget."""
    maximum = 0

    def measured_rows() -> Iterator[dict]:
        nonlocal maximum
        for row in rows:
            maximum = max(maximum, len(json.dumps(row)))
            yield row

    with TemporaryDirectory(prefix="assessment-pool-") as scratch:
        staged, sorted_path = Path(scratch) / "staged.parquet", Path(scratch) / "sorted.parquet"
        files.write_rows(staged, schema, measured_rows(), batch_size=256)
        keys = (key, *(name for name in schema.names if name != key)) if unique else (key,)
        files.sort_files(staged, sorted_path, keys, schema=schema, memory_bytes=memory_bytes, unique=unique)
        with pq.ParquetFile(sorted_path) as source, pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for batch in source.iter_batches(batch_size=256):
                writer.write_batch(batch, row_group_size=256)
    descriptor = files.build_lookup(path, key, path.with_suffix(".lookup"))
    with pq.ParquetFile(path) as reader:
        descriptor["cache_reservation"] = max(
            (
                8 * reader.metadata.row_group(group).total_byte_size + 1024 * reader.metadata.row_group(group).num_rows
                for group in range(reader.num_row_groups)
            ),
            default=0,
        )
    # Reserve native fragment/matching arrays and Python witnesses as well as
    # decoded strings; owners do not invoke the scientific matching engine.
    descriptor["row_reservation"] = 16 * maximum + (65536 if key == "neutral_mass" else 1024)
    descriptor["cache_reservation"] += 8 * len(json.dumps(descriptor)) + 128 * len(descriptor["row_group_offsets"])
    return descriptor


def _form_rows(forms: Iterable[screen.ReferenceForm], settings: screen.ScreenSettings) -> Iterator[dict]:
    for form in forms:
        yield {"neutral_mass": screen.form_neutral_mass(form, settings), **asdict(form)}


def _minus_pool_rows(minus: pd.DataFrame, settings: screen.ScreenSettings, *, owners: bool) -> Iterator[dict]:
    for start in range(0, len(minus), 256):
        batch = minus.iloc[start : start + 256]
        translated = _translated(batch)
        for row in batch.to_dict("records"):
            value = translated[row["observation_id"]]
            key = (value["sequence"], value["mods"], value["mod_sites"])
            form_id = "AN-:" + hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("utf-8")).hexdigest()
            if owners:
                yield {
                    "owner_key": _owner_key(form_id),
                    "reference_id": form_id,
                    "run": row["run"],
                    "scan": int(row["scan"]),
                    "observation_id": row["observation_id"],
                }
            else:
                yield from _form_rows([screen.ReferenceForm(form_id, *key, protein_nterm=True)], settings)


def _write_assessment_pools(  # noqa: PLR0913 -- explicit accepted population and frozen outputs
    *,
    observations: pd.DataFrame,
    output: Path,
    outputs: dict,
    products: pd.DataFrame,
    settings: screen.ScreenSettings,
    memory_bytes: int,
) -> None:
    for fold in FOLD_NUMBERS:
        minus = observations.loc[observations.accepted & observations.arm.eq("standard") & observations.fold.eq(fold)]
        fold_products = products.loc[products.fold.eq(fold)]
        pool = {"fold": fold}
        for name, rows, schema, key, unique in (
            ("minus", _minus_pool_rows(minus, settings, owners=False), FORM_SCHEMA, "neutral_mass", True),
            (
                "candidate",
                _form_rows(searchable_candidate_forms(fold_products, settings), settings),
                FORM_SCHEMA,
                "neutral_mass",
                False,
            ),
            ("owners", _minus_pool_rows(minus, settings, owners=True), MINUS_OWNER_SCHEMA, "owner_key", True),
        ):
            path = output / f"pool_{fold}_{name}.parquet"
            pool[name] = _write_pool_relation(rows, schema, key, path, memory_bytes=memory_bytes, unique=unique)
            for suffix, artifact in (
                ("", path),
                ("_keys", Path(pool[name]["keys"])),
                ("_lookup", path.with_suffix(".lookup") / "lookup.json"),
            ):
                outputs[f"pool_{fold}_{name}{suffix}"] = str(artifact)
        _record(output / f"pool_{fold}.json", pool)
        outputs[f"pool_{fold}"] = str(output / f"pool_{fold}.json")


def _stage_assessment_queries(
    queries: pd.DataFrame, caches: dict, settings: screen.ScreenSettings, staged: Path
) -> None:
    records = []
    writer = pq.ParquetWriter(staged, QUERY_SCHEMA, compression="zstd")
    try:
        for run, group in queries.groupby("run"):
            translated = _translated(group)
            by_scan = {int(scan): rows for scan, rows in group.groupby("scan")}
            cache = caches[run]
            seen = set()
            for raw_spectrum in raw_cache.read_cached(Path(cache["cache"]), set(by_scan)):
                scan = raw_spectrum["scan"]
                _require(scan not in seen and scan in by_scan, "Raw cache repeated or changed accepted scan ownership")
                seen.add(scan)
                for row in by_scan[scan].to_dict("records"):
                    value = translated[row["observation_id"]]
                    value["precursor_mz"] = raw_spectrum["precursor_mz"]
                    observation = screen.observation_from_evidence(value, row["fold"], raw_spectrum)
                    invalid = None
                    try:
                        validate_psm_precursor(json.loads(row["psm_raw"]), raw_spectrum, observation, settings)
                    except (ValueError, KeyError) as error:
                        invalid = {
                            "observation_id": row["observation_id"],
                            "fold": row["fold"],
                            "run": run,
                            "scan": int(scan),
                            "status": "invalid",
                            "witnesses": [],
                            "coverage": {"domain_exhausted": False},
                            "reason": f"accepted_source_raw_validation: {error}",
                        }
                    mass = (observation.precursor_mz - screen.MASS_PROTON) * observation.charge
                    if not math.isfinite(mass):
                        # Invalid owners remain explicit and sort after every finite-mass owner.
                        mass = sys.float_info.max
                    serialized = asdict(observation)
                    serialized["peak_mz"] = list(map(float, observation.peak_mz))
                    serialized["peak_intensity"] = list(map(float, observation.peak_intensity))
                    records.append(
                        {
                            "observation_id": observation.observation_id,
                            "neutral_mass": mass,
                            "owner_block": None,
                            "original": json.dumps(row),
                            "observation": json.dumps(serialized),
                            "invalid": json.dumps(invalid) if invalid is not None else None,
                        }
                    )
                    if len(records) >= 512:
                        writer.write_table(pa.Table.from_pylist(records, schema=QUERY_SCHEMA))
                        records.clear()
            _require(seen == set(by_scan), "Raw cache omitted accepted scan owners")
        if records:
            writer.write_table(pa.Table.from_pylist(records, schema=QUERY_SCHEMA))
    finally:
        writer.close()


@app.command("prepare-assessment")
def prepare_assessment(  # noqa: PLR0913 -- explicit frozen inputs, owner blocks and memory allocation
    *,
    root: Path,
    index: Path,
    validation: Path,
    block_size: int = 2048,
    memory_bytes: Annotated[int, typer.Option(min=1)] = 256 * 1024**2,
    resume: bool = False,
) -> None:
    """Read acquisitions once and freeze global mass blocks plus fold-specific pools."""
    root = root.resolve()
    preflight, accepted, settings, binding = _assessment_inputs(root, index, validation, block_size)
    output = root / "results/assessment_inputs"
    if _completed_assessment_stage(output, binding):
        _prepared_assessment(root, binding)
        return
    start_workspace(output, root, binding, resume=resume)
    observations = pd.read_parquet(accepted["outputs"]["observations"])
    _require(
        not observations.observation_id.duplicated().any(), "Accepted population has duplicate observation identities"
    )
    queries = observations.loc[observations.accepted & observations.arm.eq("augmented")]
    products = pd.read_parquet(accepted["outputs"]["searchable_products"])
    caches = _assessment_caches(root, preflight, binding["accepted"], observations, set(queries.run))
    outputs = {}
    _write_assessment_pools(
        observations=observations,
        output=output,
        outputs=outputs,
        products=products,
        settings=settings,
        memory_bytes=memory_bytes,
    )
    with TemporaryDirectory(prefix="assessment-owner-stage-") as scratch:
        path = output / "queries.parquet"
        staged = Path(scratch) / "unsorted.parquet"
        _stage_assessment_queries(queries, caches, settings, staged)
        blocks = publish_mass_blocks(staged, path, block_size, memory_bytes=memory_bytes)
        _require(
            pq.ParquetFile(path).metadata.num_rows == len(queries),
            "Prepared query population differs from accepted AN+ owners",
        )
    outputs["queries"] = str(path)
    finalize_reference(index)
    _record(
        output / "COMPLETE.json",
        {
            "binding": binding,
            "raw_caches": caches,
            "blocks": blocks,
            "observations": len(queries),
            "columns": list(observations.columns),
            "outputs": outputs,
            "resources": {"pool_sort_memory_bytes": memory_bytes},
            "ownership": "global raw neutral mass then observation_id; whole owners; fold projected after reference screening",
            "command": sys.argv,
        },
    )


@contextmanager
def _assessment_pools(
    prepared: dict, folds: np.ndarray, settings: screen.ScreenSettings, memory_bytes: int
) -> Iterator[tuple[dict, int]]:
    pool_memory = memory_bytes // (3 * len(folds))
    with ExitStack() as readers:
        pools = {}
        for fold in folds:
            pool = _json(Path(prepared["outputs"][f"pool_{fold}"]))
            _require(pool["fold"] == fold, "Prepared alternative pool crosses folds")
            minus_index = FormIndex(pool["minus"], settings, memory_bytes=pool_memory)
            readers.callback(minus_index.close)
            candidate_index = FormIndex(pool["candidate"], settings, memory_bytes=pool_memory)
            readers.callback(candidate_index.close)
            minus_owners = _open_pool_file(pool["owners"], pool_memory)
            readers.callback(minus_owners.close)
            pools[fold] = minus_index, candidate_index, minus_owners
        yield pools, pool_memory


def _bind_reference_owners(
    valid: list[tuple[int, screen.ScreenObservation]], references: list[dict]
) -> dict[int, tuple[screen.ScreenObservation, dict]]:
    _require(len(references) == len(valid), "Reference cohort changed query ownership")
    bound = {}
    for (number, observation), reference in zip(valid, references, strict=True):
        _require(
            reference["observation_id"] == observation.observation_id, "Reference cohort reordered physical owners"
        )
        bound[number] = observation, reference
    return bound


def _comparison_ownership(
    row: pd.Series, comparison: dict, minus_owners: NumericFile, memory_bytes: int, output: TextIO
) -> tuple[bool, bool]:
    same_spectrum = elsewhere = False
    for witness in comparison["witnesses"]:
        owners = _minus_form_owners(minus_owners, witness["reference_id"], memory_bytes)
        _require(bool(owners), "Compatible AN- form has no accepted observation owner")
        same_spectrum |= any(tuple(owner[:2]) == (row.run, row.scan) for owner in owners)
        elsewhere |= any(tuple(owner[:2]) != (row.run, row.scan) for owner in owners)
        output.write(
            json.dumps(
                {
                    "purpose": "comparison_ownership",
                    "observation_id": row.observation_id,
                    "reference_id": witness["reference_id"],
                    "accepted_an_minus_owners": owners,
                }
            )
            + "\n"
        )
    return same_spectrum, elsewhere


@app.command()
def assess(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    *,
    root: Path,
    index: Path,
    validation: Path,
    memory_bytes: Annotated[int, typer.Option(min=1)],
    shard: int = 0,
    block_size: int = 2048,
    resume: bool = False,
) -> None:
    """Screen one whole owner block with bounded file-backed fold pools.

    ``memory_bytes`` is this worker's fold-pool and support-writer allowance,
    not the stage allocation. The caller reserves runtime/owner working memory
    separately and divides the remaining stage memory across concurrent workers.
    Dense precursor windows or ownership spans that do not fit fail before
    publication; they are never reported as complete negative explanations.
    """
    root = root.resolve()
    _require(memory_bytes > 0, "Assessment pool memory must be positive")
    support_memory = 16 * 1024**2
    if memory_bytes <= support_memory:
        raise MemoryError("Assessment pool allocation cannot fit the bounded support writer")
    _, _, settings, common_binding = _assessment_inputs(root, index, validation, block_size)
    prepared, prepared_path = _prepared_assessment(root, common_binding)
    _require(bool(0 <= shard < prepared["blocks"]), "Assessment shard is outside the prepared global blocks")
    binding = common_binding | {"shard": shard, "prepared": prepared_path}
    output = root / f"results/assessment_parts/{shard}"
    if _completed_assessment_stage(output, binding):
        return
    start_workspace(output, root, binding, resume=resume)
    query_path = Path(prepared["outputs"]["queries"])
    records = prepared_query_rows(query_path, shard, block_size)
    observations = _assessment_defaults(
        pd.DataFrame([json.loads(row[0]) for row in records], columns=prepared["columns"])
    )
    valid = [
        (number, screen.ScreenObservation(**json.loads(row[1]))) for number, row in enumerate(records) if row[2] is None
    ]
    references, resources = screen_complete_cohort([observation for _, observation in valid], index)
    reference_by_row = _bind_reference_owners(valid, references)
    support = []
    with (
        _assessment_pools(prepared, observations.fold.unique(), settings, memory_bytes - support_memory) as (
            pools,
            pool_memory,
        ),
        (output / "witnesses.jsonl").open("x") as witness_file,
        pq.ParquetWriter(output / "recovery_support.parquet", SUPPORT_SCHEMA, compression="zstd") as support_writer,
    ):
        for number, row in observations.iterrows():
            if records[number][2] is not None:
                invalid = json.loads(records[number][2])
                for name in ("reference", "comparison", "recovery"):
                    observations.loc[number, f"{name}_state"] = "invalid"
                    witness_file.write(json.dumps({"purpose": name, **invalid}, sort_keys=True) + "\n")
                continue
            observation, reference = reference_by_row[number]
            minus_index, candidate_index, minus_owners = pools[row.fold]
            comparison = minus_index.compare(observation)
            recovery = candidate_index.compare(observation)
            for name, result in (("reference", reference), ("comparison", comparison), ("recovery", recovery)):
                observations.loc[number, f"{name}_state"] = result["status"]
                witness_file.write(json.dumps({"purpose": name, **result}, sort_keys=True) + "\n")
            same, elsewhere = _comparison_ownership(row, comparison, minus_owners, pool_memory, witness_file)
            observations.loc[number, "same_spectrum_alternative"] |= same
            observations.loc[number, "elsewhere_alternative"] |= elsewhere
            for witness in recovery["witnesses"]:
                support.append(
                    {
                        "fold": row.fold,
                        "candidate_id": witness["reference_id"],
                        "observation_id": row.observation_id,
                        "state": recovery["status"],
                        "full_length": True,
                        "witness": json.dumps(witness, sort_keys=True),
                    }
                )
                if len(support) >= 256:
                    support_writer.write_table(pa.Table.from_pylist(support, schema=SUPPORT_SCHEMA))
                    support.clear()
            del comparison, recovery, result
        if support:
            support_writer.write_table(pa.Table.from_pylist(support, schema=SUPPORT_SCHEMA))
    finalize_reference(index)
    observations.to_parquet(output / "observations.parquet", index=False)
    _record(
        output / "COMPLETE.json",
        {
            "binding": binding,
            **common_binding,
            "shard": shard,
            "prepared": prepared_path,
            "observations": len(observations),
            "resources": resources | {"pool_memory_bytes": memory_bytes, "pool_file_memory_bytes": pool_memory},
            "command": sys.argv,
            "outputs": {name: str(output / f"{name}.parquet") for name in ("observations", "recovery_support")}
            | {"witnesses": str(output / "witnesses.jsonl")},
        },
    )


def merge_assessment_rows(
    original: pd.DataFrame, parts: Iterable[pd.DataFrame], ownership: dict[str, int], shards: int
) -> pd.DataFrame:
    """Require exact disjoint query ownership while preserving every original report row."""
    _require(
        not shards < 0 and (not original.observation_id.duplicated().any()),
        "Invalid block count or duplicate accepted-population owner",
    )
    result = _assessment_defaults(original).set_index("observation_id", drop=False)
    eligible = original.loc[original.accepted & original.arm.eq("augmented")]
    _require(
        set(ownership) == set(eligible.observation_id) and set(ownership.values()) == set(range(shards)),
        "Prepared blocks do not cover exactly the accepted query population",
    )
    expected = defaultdict(set)
    for owner, block in ownership.items():
        expected[block].add(owner)
    seen = set()
    for shard, table in parts:
        _require(shard not in seen and 0 <= shard < shards, "Duplicate or out-of-range assessment partition")
        seen.add(shard)
        _require(
            not table.observation_id.duplicated().any() and set(table.observation_id) == expected[shard],
            "Assessment partition has missing, extra or duplicate query owners",
        )
        _require(
            set(table.columns) == set(original.columns) | set(ASSESSMENT_COLUMNS),
            "Assessment partition has incompatible observation columns",
        )
        source = (
            original.loc[original.observation_id.isin(expected[shard])]
            .sort_values("observation_id")
            .reset_index(drop=True)
        )
        emitted = table[list(original.columns)].sort_values("observation_id").reset_index(drop=True)
        _require(bool(source.equals(emitted)), "Assessment partition changed immutable accepted observations")
        _require(
            bool(table[list(ASSESSMENT_COLUMNS[:3])].isin(STATES).all().all()),
            "Assessment partition has missing or unknown completion states",
        )
        _require(
            bool(table[list(ASSESSMENT_COLUMNS[3:])].isin([True, False]).all().all()),
            "Assessment partition has invalid alternative flags",
        )
        if not table.empty:
            indexed = table.set_index("observation_id", drop=False)
            for column in ASSESSMENT_COLUMNS:
                result.loc[indexed.index, column] = indexed[column]
    _require(seen == set(range(shards)), "Missing assessment partition")
    return result.reset_index(drop=True)


def _merge_witnesses(path: Path, table: pd.DataFrame, minus_owners: dict, destination: Path | None) -> None:
    owners = table.set_index("observation_id").to_dict("index")
    coverage = dict.fromkeys(owners, 0)
    purposes = {"reference": 1, "comparison": 2, "recovery": 4}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            owner = row["observation_id"]
            _require(owner in owners, "Witness belongs to another query partition")
            observation = owners[owner]
            purpose = row["purpose"]
            if purpose in purposes:
                bit = purposes[purpose]
                _require(not coverage[owner] & bit, "Duplicate observation/purpose witness result")
                coverage[owner] |= bit
                _require(
                    not any(row[key] != observation[key] for key in ("fold", "run", "scan")),
                    "Witness physical observation identity changed",
                )
                _require(
                    row["status"] == observation[f"{purpose}_state"],
                    "Witness and observation completion states differ",
                )
                if row["status"] in {"complete_hit", "complete_no_hit"}:
                    _require(
                        row["coverage"]["domain_exhausted"] is True,
                        "Complete witness result lacks exhausted domain coverage",
                    )
                    _require(
                        bool(row["witnesses"]) == (row["status"] == "complete_hit"),
                        "Complete hit/no-hit result contradicts its witnesses",
                    )
            elif purpose == "comparison_ownership":
                _require(bool(row["accepted_an_minus_owners"]), "Compatible AN- form has no accepted observation owner")
                for run, scan, minus_id in row["accepted_an_minus_owners"]:
                    _require(
                        minus_owners.get(minus_id) == (observation["fold"], run, scan),
                        "AN- alternative owner is unaccepted or crosses folds",
                    )
            else:
                raise ValueError("Unknown assessment witness purpose")
            destination.write(line if line.endswith("\n") else line + "\n")
    _require(not any(mask != 7 for mask in coverage.values()), "Missing reference/comparison/recovery witness result")


def _validate_assessment_parts(*, common_binding: dict, prepared_path: str, root: Path, shards: int) -> list[tuple]:
    partitions = []
    for shard in range(shards):
        directory = root / f"results/assessment_parts/{shard}"
        marker = directory / "COMPLETE.json"
        completed = _json(marker)
        expected = common_binding | {"shard": shard, "prepared": prepared_path}
        _require(
            completed["binding"] == expected and completed["shard"] == shard,
            "Assessment partition scientific settings or ownership differ",
        )
        for name, suffix in (("observations", "parquet"), ("recovery_support", "parquet"), ("witnesses", "jsonl")):
            path = completed["outputs"][name]
            _require(
                Path(path).resolve() == directory / f"{name}.{suffix}",
                "Assessment output belongs to another partition",
            )
        partitions.append((str(marker), completed))
    return partitions


@app.command("merge-assessment")
def merge_assessment(
    *, root: Path, index: Path, validation: Path, block_size: int = 2048, resume: bool = False
) -> None:
    """Publish assessment only after every global owner block and its witnesses validate."""
    root = root.resolve()
    preflight, accepted, _, common_binding = _assessment_inputs(root, index, validation, block_size)
    prepared, prepared_path = _prepared_assessment(root, common_binding)
    shards = prepared["blocks"]
    original = pd.read_parquet(accepted["outputs"]["observations"])
    queries = original.loc[original.accepted & original.arm.eq("augmented")]
    caches = _assessment_caches(root, preflight, common_binding["accepted"], original, set(queries.run))
    query_path = Path(prepared["outputs"]["queries"])
    owners = pq.read_table(query_path, columns=["observation_id", "owner_block"])
    ownership = dict(zip(owners.column(0).to_pylist(), owners.column(1).to_pylist(), strict=True))
    partitions = _validate_assessment_parts(
        common_binding=common_binding, prepared_path=prepared_path, root=root, shards=shards
    )
    binding = common_binding | {
        "partitions": [path for path, _ in partitions],
        "raw_caches": caches,
        "prepared": prepared_path,
    }
    output = root / "results/assessment"
    if _completed_assessment_stage(output, binding):
        return
    start_workspace(output, root, binding, resume=resume)
    candidates = pd.read_parquet(accepted["outputs"]["candidates"])
    candidate_owners = set(zip(candidates.fold, candidates.candidate_id, strict=True))
    minus = original.loc[original.accepted & original.arm.eq("standard")]
    minus_owners = {row["observation_id"]: (row["fold"], row["run"], row["scan"]) for row in minus.to_dict("records")}
    with (
        (output / "witnesses.jsonl").open("x") as witness_file,
        pq.ParquetWriter(output / "recovery_support.parquet", SUPPORT_SCHEMA, compression="zstd") as support_writer,
    ):

        def tables() -> Iterator[pd.DataFrame]:
            for shard, (_, completed) in enumerate(partitions):
                table = pd.read_parquet(completed["outputs"]["observations"])
                _require(len(table) == completed["observations"], "Assessment partition observation count differs")
                _merge_witnesses(Path(completed["outputs"]["witnesses"]), table, minus_owners, witness_file)
                support = pq.read_table(completed["outputs"]["recovery_support"], schema=SUPPORT_SCHEMA)
                observation_owners = table.set_index("observation_id").to_dict("index")
                for row in support.to_pylist():
                    observation = observation_owners.get(row["observation_id"])
                    _require(
                        observation is not None
                        and observation["fold"] == row["fold"]
                        and ((row["fold"], row["candidate_id"]) in candidate_owners),
                        "Recovery support has unknown or cross-fold owners",
                    )
                    _require(
                        row["state"] in STATES and row["full_length"] is True,
                        "Recovery support has invalid completion or extent",
                    )
                    _require(
                        row["state"] == observation["recovery_state"],
                        "Full-length recovery state differs from exhaustive query result",
                    )
                    json.loads(row["witness"])
                support_writer.write_table(support)
                yield shard, table

        observations = merge_assessment_rows(original, tables(), ownership, shards)
    finalize_reference(index)
    observations.to_parquet(output / "observations.parquet", index=False)
    _record(
        output / "COMPLETE.json",
        {
            "binding": binding,
            **common_binding,
            "partitions": binding["partitions"],
            "raw_caches": caches,
            "prepared": prepared_path,
            "command": sys.argv,
            "outputs": {name: str(output / f"{name}.parquet") for name in ("observations", "recovery_support")}
            | {"witnesses": str(output / "witnesses.jsonl")},
        },
    )


def comparison_counts(observations: pd.DataFrame, fold: str, run: str | None = None) -> dict:
    """Count direct pairwise explanation of conventional gains, without clustering."""
    selected = observations.loc[observations.accepted & observations.fold.eq(fold)]
    if run is not None:
        selected = selected.loc[selected.run.eq(run)]
    minus = set(selected.loc[selected.arm.eq("standard"), "normalized_sequence"])
    plus = selected.loc[selected.arm.eq("augmented")]
    gains = plus.loc[~plus.normalized_sequence.isin(minus)]
    compatible, same, elsewhere, unexplained, incomplete = set(), set(), set(), set(), set()
    for norm, group in gains.groupby("normalized_sequence"):
        state = combine_states(group.comparison_state)
        if state in {"incomplete", "invalid"}:
            incomplete.add(norm)
        elif state == "complete_no_hit":
            unexplained.add(norm)
        else:
            compatible.add(norm)
        if group.same_spectrum_alternative.any():
            same.add(norm)
        if group.elsewhere_alternative.any():
            elsewhere.add(norm)
    absent = {
        norm
        for norm, group in plus.groupby("normalized_sequence")
        if combine_states(group.reference_state) == "complete_no_hit"
    }
    return {
        "gains_with_compatible_an_minus": len(compatible),
        "gains_with_same_spectrum_alternative": len(same),
        "gains_with_elsewhere_alternative": len(elsewhere),
        "gains_unexplained_after_full_comparison": len(unexplained),
        "gains_incomplete_or_invalid": len(incomplete),
        "accepted_reference_absent_sequences": len(absent),
        **{
            f"an_plus_{stage}_{state}_psms": int(plus[f"{stage}_state"].eq(state).sum())
            for stage in ("reference", "comparison", "recovery")
            for state in ("incomplete", "invalid")
        },
        **{
            f"an_plus_{stage}_{state}_sequences": int(
                plus.loc[plus[f"{stage}_state"].eq(state), "normalized_sequence"].nunique()
            )
            for stage in ("reference", "comparison", "recovery")
            for state in ("incomplete", "invalid")
        },
    }


if __name__ == "__main__":
    app()
