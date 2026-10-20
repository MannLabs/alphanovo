"""Reduce native intact searches into probability-filtered Figure 5 tables."""

import json
import math
import multiprocessing
import os
import re
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, BinaryIO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.cli import dda_search
from alphanovo.utils import mass_equivalent, peptides
from alphanovo.utils.entrapment import ACCEPT_PROBABILITY, passes_percolator_probability
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import reinjection_discovery_comparison as comparison
from experiments.metaproteomics_explorations import reinjection_results as reports
from experiments.metaproteomics_explorations import reinjection_screen as screening
from experiments.metaproteomics_explorations import reinjection_search_space as search_space
from scripts.dda_search import peptide_inputs

app = typer.Typer(add_completion=False, no_args_is_help=True)
REPORT_SCHEMA = "figure5_intact_report/v1"
RESULTS_SCHEMA = "figure5_intact_results/v1"
BATCH_ROWS = 10_000
GROUP_BATCH = 1_000
SOURCE_FLAGS = ("reference_assignment", "appended_assignment", "unresolved_assignment")
PRIMARY_FLAGS = ("primary_reference_assignment", "primary_appended_assignment", "primary_unresolved_assignment")
EXPECTED_SEARCHES = (
    "pooled_standard",
    "pooled_augmented",
    *(f"crossfit_{fold}_{arm}" for fold in "ABC" for arm in ("standard", "augmented")),
    *(f"all12_{fold}" for fold in "ABC"),
)
POLICY = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "probability_aggregation": "inclusive reported PSM Probability >= 0.99 before counting or peptide deduplication",
    "probability_population": "every target search arm before peptide deduplication",
    "reinjection_acceptance": reports.JOIN_POLICY,
    "reinjection_sources": reports.SOURCE_POLICY,
    "pooled_acceptance": "target PSM membership with reported Probability >= 0.99; the independently filtered peptide-report endpoint requires qualifying target PSM support, while pooled PSM acceptance retains its existing report rules",
    "pooled_main_b": "qualifying target PSM counts and independently filtered peptide-report mass groups with qualifying PSM support; primary source flags",
    "pooled_main_c_f": "PSM-derived I/L-normalized sequences; any valid appended primary assignment across runs takes precedence",
    "intact_audit": "reported AN accession requires a whole I/L-normalized parent and an offered localized form; rejected assignments stay audited and do not remove accepted observations",
    "peptide_form_audit": "peptide/ion Assigned Modifications can aggregate distinct forms; peptide identities require qualifying target PSM support, while source localizations use qualifying PSM forms or the accepted ion's representative Modified Sequence within independently filtered peptide membership",
    "mass_groups": "connected components over observed normalized sequences only; symmetric unmodified single/di-residue swaps; exclude directional D->N and E->Q",
    "mass_group_an_only": "any reference or unresolved member excludes that population's entire group from AN-only",
    "qualification": "candidates retain only sequences with complete negative evidence in every eligible discovery owner; incomplete and invalid evidence cannot certify absence",
}
OBS_SCHEMA = pa.schema(
    [
        *[(name, pa.string()) for name in ("observation_id", "search_name", "fold", "condition", "arm", "run")],
        ("scan", pa.int64()),
        ("charge", pa.int64()),
        *[
            (name, pa.string())
            for name in ("spectrum", "sequence", "normalized_sequence", "modified_form", "assigned_modifications")
        ],
        *[(name, pa.float64()) for name in ("calculated_mass", "observed_mass", "precursor_mz", "retention")],
        ("protein_start", pa.string()),
        ("primary_protein", pa.string()),
        ("psm_report_row", pa.int64()),
        *[
            (name, pa.bool_())
            for name in (
                "target",
                "accepted",
                "peptide_report_member",
                "ion_report_member",
                *SOURCE_FLAGS,
                *PRIMARY_FLAGS,
            )
        ],
        *[
            (name, pa.string())
            for name in (
                "protein_ids",
                "appended_protein_ids",
                "rejected_appended_protein_ids",
                "unresolved_protein_ids",
            )
        ],
        ("mapped_proteins_complete", pa.bool_()),
        ("psm_raw", pa.string()),
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        *[
            (name, pa.string())
            for name in (
                "search_name",
                "condition",
                "arm",
                "sequence",
                "normalized_sequence",
                "assigned_modifications",
                "primary_protein",
            )
        ],
        ("report_row", pa.int64()),
        *[(name, pa.bool_()) for name in (*SOURCE_FLAGS, *PRIMARY_FLAGS)],
        *[
            (name, pa.string())
            for name in (
                "protein_ids",
                "appended_protein_ids",
                "rejected_appended_protein_ids",
                "unresolved_protein_ids",
                "source_audit_basis",
                "supported_constituent_forms",
            )
        ],
        ("report_raw", pa.string()),
    ]
)
ASSIGN_SCHEMA = pa.schema(
    [
        *[(name, pa.string()) for name in ("observation_id", "normalized_sequence", "arm", "primary_protein")],
        *[
            (name, pa.list_(pa.string()))
            for name in ("protein_ids", "appended_proteins", "rejected_appended_proteins", "unresolved_proteins")
        ],
    ]
)
WORKER_INDEX: dict[str, int] = {}
WORKER_RULES: dict[str, tuple[str, ...]] = {}


@dataclass(frozen=True)
class SearchInputs:
    """Validated search ownership and artifacts consumed by a report stage."""

    row: dict
    stage: Path
    preparation: str
    completed: dict
    matched: dict
    bindings: dict
    reports: dict[str, str]
    settings: screening.ScreenSettings


def _load(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON mapping: {path}")
    return value


def _record(path: Path, value: dict) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _ownership(name: str) -> tuple[str, str, str]:
    if name not in EXPECTED_SEARCHES:
        raise ValueError(f"Unknown Figure 5 search: {name}")
    if name.startswith("pooled_"):
        arm = name.removeprefix("pooled_")
        return "pooled", name, arm
    if name.startswith("all12_"):
        return name[-1], "all_injection_discovery", "augmented"
    _, fold, arm = name.split("_")
    return fold, "baseline" if arm == "standard" else "heldout_augmented", arm


def _native_settings(original: Path, executed: Path) -> dict:
    first, second = (peptide_inputs._parameters(path) for path in (original, executed))
    for values in (first, second):
        values.pop("database_name")
        values.pop("num_threads")
    if first != second:
        raise ValueError("Completed search changed frozen native scientific settings")
    expected = {"variable_mod_01": "15.9949 M 3", "variable_mod_02": "42.0106 [^ 1", "add_C_cysteine": "57.02146"}
    if any(second[key] != value for key, value in expected.items()):
        raise ValueError("Report source translator requires the frozen Figure 5 chemistry")
    return second


def _screen_settings(native: dict) -> screening.ScreenSettings:
    lower, upper = map(float, native["digest_mass_range"].split())
    charges = list(map(int, native["precursor_charge"].split()))
    isotopes = list(map(int, native["isotope_error"].split("/")))
    return screening.ScreenSettings(
        precursor_ppm=float(native["precursor_true_tolerance"]),
        fragment_ppm=float(native["fragment_mass_tolerance"]),
        isotope_min=min(isotopes),
        isotope_max=max(isotopes),
        min_length=int(native["digest_min_length"]),
        max_length=int(native["digest_max_length"]),
        min_mass=lower,
        max_mass=upper,
        missed_cleavages=int(native["allowed_missed_cleavage_1"]),
        max_variable_mods=int(native["max_variable_mods_per_peptide"]),
        enzyme_rule="Trypsin/P",
        min_charge=charges[0],
        max_charge=charges[1],
    )


def _report_paths(stage: Path) -> dict[str, str]:
    result = {}
    for label in ("psm", "ion", "peptide"):
        paths = sorted(stage.rglob(f"{label}.tsv"))
        if len(paths) != 1:
            raise ValueError(f"Completed Figure 5 batch requires exactly one {label}.tsv: {stage}")
        result[label] = str(paths[0])
    return result


def _validate_search_records(run_root: Path, name: str) -> SearchInputs:
    prepared_path = run_root / "PREPARED.json"
    prepared = _load(prepared_path)
    if prepared["status"] != "complete" or prepared["schema"] != "fig5_intact_search_preparation/v1":
        raise ValueError("Intact search preparation is incomplete or has another schema")
    rows = [row for row in prepared["searches"] if row["name"] == name]
    if len(rows) != 1:
        raise ValueError("Search ownership is absent or repeated in PREPARED.json")
    row = rows[0]
    config = OmegaConf.load(Path(row["config"]))
    stage = Path(config.paths.output_dir).resolve()
    if stage != run_root / "searches" / name:
        raise ValueError("Prepared search points outside its owned generation workspace")
    complete_path, matched_path = stage / "COMPLETE.json", stage / "MATCHED_COMPLETE.json"
    completed, matched = _load(complete_path), _load(matched_path)
    if completed["status"] != "complete" or matched["status"] != "complete":
        raise ValueError("Actual native search or matched-settings certification is incomplete")
    if matched["name"] != name or matched["runs"] != row["runs"]:
        raise ValueError("Matched search certificate belongs to another population")
    preparation = str(prepared_path)
    if matched["preparation"] != preparation or matched["search"] != str(complete_path):
        raise ValueError("Matched search certificate binds different preparation or execution")
    if completed["inputs"] != row["inputs"]:
        raise ValueError("Actual search inputs differ from prepared inputs")
    native = _validate_native_certificate(stage, row, completed, matched)
    bindings = {
        "prepared": preparation,
        "search_complete": matched["search"],
        "matched_complete": str(matched_path),
        "config": row["config"],
        "native_parameters": completed["outputs"]["parameters"],
        "original_parameters": row["native_parameters"],
        "source_database": row["database"],
        "searched_adapter": completed["outputs"]["adapter"],
        "inventory_java": completed["inputs"]["java"],
    }
    bindings.update(_launch_bindings(stage, completed, matched, prepared))
    report_files = _report_paths(stage)
    return SearchInputs(row, stage, preparation, completed, matched, bindings, report_files, _screen_settings(native))


def _launch_bindings(stage: Path, completed: dict, matched: dict, prepared: dict) -> dict:
    launch = _load(stage / "LAUNCH.json")
    if launch["inputs"] != completed["inputs"] or launch["command"] != completed["command"]:
        raise ValueError("Completed search differs from its actual launch record")
    if launch["search_manifest"] != completed["outputs"]["search_manifest"]:
        raise ValueError("Launch and completion bind different acquisition manifests")
    if matched["qualification"] != prepared["qualification"]:
        raise ValueError("Matched search changed the frozen screening qualification")
    return {"launch": str(stage / "LAUNCH.json")}


def _validate_native_certificate(stage: Path, row: dict, completed: dict, matched: dict) -> dict:
    settings = matched["matched_native_settings"]
    if settings["original"] != row["native_parameters"] or settings["executed"] != completed["outputs"]["parameters"]:
        raise ValueError("Matched certificate names another native parameter definition")
    if settings["equal_except"] != ["database_name", "num_threads"]:
        raise ValueError("Matched certificate allows other scientific changes")
    original = Path(settings["original"])
    executed = Path(settings["executed"])
    native = _native_settings(original, executed)
    if completed["inputs"]["target_decoy_fasta"] != row["database"]:
        raise ValueError("Actual search used another frozen target/decoy database")
    _validate_searched_index(stage, row, completed, executed)
    return native


def _validate_searched_index(stage: Path, row: dict, completed: dict, executed: Path) -> None:
    workflow = dda_search._workflow_fields(Path(completed["outputs"]["workflow"]))[1]
    expected = dict(row["settings"])
    expected["database.db-path"] = completed["outputs"]["search_database"]
    if workflow != expected:
        raise ValueError("Executed workflow changed frozen chemistry, rescoring or acceptance")
    peptide_inputs.validate_index_proof_manifest(
        stage,
        completed["command"],
        executed,
        completed["outputs"]["search_database"],
        int(workflow["msfragger.misc.slice-db"]),
    )


def _requested_accessions(report_files: dict[str, str]) -> tuple[set[str], dict, set[str]]:
    requested, constituent_forms, supported = set(), defaultdict(set), set()
    for label in ("psm", "peptide"):
        for row in reports._rows(Path(report_files[label]), {"Protein", "Mapped Proteins", "Probability"}):
            proteins = reports._proteins(row)
            requested.update(proteins)
            if label == "psm" and reports._target(row) and passes_percolator_probability(row["Probability"]):
                supported.add(row["Peptide"])
                for protein in proteins:
                    if protein.startswith("a|alphanovo"):
                        constituent_forms[protein].add((row["Peptide"], row["Assigned Modifications"]))
    return requested, dict(constituent_forms), supported


def _extract_additions(source: Path, output: Path, requested: set[str]) -> tuple[dict[str, str], set[str]]:
    parents, reference = {}, set()
    protein, sequence = "", []
    with source.open("rb") as stream, output.open("xb") as target:
        for line in stream:
            if line.startswith(b">"):
                if sequence:
                    _addition_record(protein, sequence, parents, target)
                    sequence = []
                protein = line[1:].split()[0].decode("ascii")
                if protein.removeprefix("rev_").startswith("a|alphanovo"):
                    sequence = [line]
                elif not protein.startswith("rev_") and protein in requested:
                    reference.add(protein)
            elif sequence:
                sequence.append(line)
        if sequence:
            _addition_record(protein, sequence, parents, target)
    return parents, reference


def _addition_record(protein: str, lines: list[bytes], parents: dict, output: BinaryIO) -> None:
    sequence = b"".join(line.strip() for line in lines[1:]).decode("ascii")
    if not sequence or not set(sequence.encode()).issubset(peptide_inputs.AMINO_ACIDS):
        raise ValueError(f"Frozen AN parent is not a canonical unencoded peptide: {protein}")
    if protein in parents:
        raise ValueError(f"Duplicate frozen AN accession: {protein}")
    parents[protein] = sequence
    output.write(lines[0].rstrip(b"\r\n") + b"\n" + sequence.encode() + b"\n")


def _audit_parameters(original: Path, database: Path, output: Path) -> None:
    contents = original.read_text()
    changes = {"database_name": str(database), "num_threads": str(len(os.sched_getaffinity(0)))}
    for key, value in changes.items():
        contents, count = re.subn(rf"^\s*{key}\s*=.*$", f"{key} = {value}", contents, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Native inventory parameters lack a unique {key}")
    output.write_text(contents)
    first, second = (peptide_inputs._parameters(path) for path in (original, output))
    for key in changes:
        first.pop(key)
        second.pop(key)
    if first != second:
        raise ValueError("Native offered-form inventory changed search chemistry")


def _native_inventory(inputs: SearchInputs, output: Path, requested: set[str]) -> tuple[dict, set[str], dict, dict]:
    source = Path(inputs.row["database"])
    plain = output / "native_additions.faa"
    parents, reference = _extract_additions(source, plain, requested)
    targets = {protein: sequence for protein, sequence in parents.items() if not protein.startswith("rev_")}
    if len(targets) * 2 != len(parents):
        raise ValueError("Frozen AN targets and decoys are not paired in count")
    if set(parents) != set(targets) | {f"rev_{protein}" for protein in targets}:
        raise ValueError("Frozen AN decoys have different accession ownership")
    if any(len(sequence) != len(parents[f"rev_{protein}"]) for protein, sequence in targets.items()):
        raise ValueError("Frozen AN target and decoy parent lengths differ")
    counts = {"retained_targets": len(targets), "retained_decoys": len(parents) - len(targets)}
    outputs = {"plain_additions": str(plain)}
    if targets:
        database = peptide_inputs.prepare_database(plain, output / "inventory_database/additions.faa")
        parameters, forms = output / "inventory.params", output / "native_forms.jsonl"
        _audit_parameters(Path(inputs.completed["outputs"]["parameters"]), Path(database), parameters)
        java = Path(inputs.completed["inputs"]["java"])
        peptide_inputs.native_forms(java, Path(inputs.completed["outputs"]["adapter"]), parameters, forms)
        candidates = pd.DataFrame(
            [
                {
                    "candidate_id": protein,
                    "protein_id": protein,
                    "sequence": peptides.normalize_peptide_sequence(sequence),
                }
                for protein, sequence in targets.items()
            ]
        )
        products, native_counts = search_space._native_products(forms, candidates)
        counts.update(native_counts)
        outputs.update(
            encoded_additions=database,
            native_parameters=str(parameters),
            native_forms=str(forms),
        )
    else:
        products = []
    product_path = output / "searchable_products.parquet"
    pq.write_table(pa.Table.from_pylist(products, schema=search_space.PRODUCT_SCHEMA), product_path, compression="zstd")
    frame = pd.read_parquet(product_path)
    inventory = reports._appended_form_inventory(frame, set(targets), inputs.settings)
    outputs["searchable_products"] = str(product_path)
    return inventory, reference, outputs, counts


def _primary_source(row: dict, reference: set[str], inventory: dict, settings: screening.ScreenSettings) -> dict:
    primary = (row["Protein"] or "").split()[0] if row["Protein"] else ""
    appended = (
        primary in inventory
        and reports._reported_form(row["Peptide"], row["Assigned Modifications"], settings) in inventory[primary]
    )
    known_reference = primary in reference
    return {
        "primary_appended_assignment": appended,
        "primary_reference_assignment": known_reference,
        "primary_unresolved_assignment": not (appended or known_reference),
    }


def _sources(row: dict, reference: set[str], inventory: dict, settings: screening.ScreenSettings) -> dict:
    return reports._source_assignments(row, reference, inventory, settings) | _primary_source(
        row, reference, inventory, settings
    )


def _flush(writer: pq.ParquetWriter, rows: list[dict], schema: pa.Schema) -> None:
    if rows:
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        rows.clear()


def _psm_form_support(reported: dict, inventory: dict, settings: screening.ScreenSettings) -> dict:
    supported = defaultdict(set)
    for protein, forms in reported.items():
        offered = inventory.get(protein, set())
        sequences = {form[0] for form in offered}
        for sequence, assigned in forms:
            if peptides.normalize_peptide_sequence(sequence) not in sequences:
                continue
            form = reports._reported_form(sequence, assigned, settings)
            if form in offered:
                supported[protein].add(form)
    return dict(supported)


def _mass_token_matches(token: str, expected: float) -> bool:
    precision = len(token.partition(".")[2])
    return abs(float(token) - expected) <= 0.5 * 10 ** (-precision) + 0.0001


def _ion_form(row: dict, settings: screening.ScreenSettings) -> tuple[str, str, str] | None:
    sequence, modified, _charge = reports._ion_key(row, psm=False)
    tokens = list(re.finditer(r"([A-Z])(?:\[([+-]?\d+(?:\.\d+)?)\])?", modified))
    if "".join(token.group() for token in tokens) != modified or "".join(token[1] for token in tokens) != sequence:
        return None
    if set(sequence) - screening.PHYSICAL_AA_MASS.keys():
        return None
    oxidation = []
    for site, token in enumerate(tokens, 1):
        aa, mass = token.groups()
        expected = screening.PHYSICAL_AA_MASS[aa]
        if aa == "C":
            expected += screening.MOD_MASS[screening.CAM_MODIFICATION]
        if mass is None:
            continue
        if aa == "M" and _mass_token_matches(mass, expected + screening.MOD_MASS[screening.OXIDATION]):
            oxidation.append(site)
        elif not _mass_token_matches(mass, expected):
            return None
    if len(oxidation) > settings.max_variable_mods:
        return None
    mods, sites, _mass = screening._chemistry(
        sequence,
        ";".join(screening.OXIDATION for _ in oxidation),
        ";".join(map(str, oxidation)),
        settings,
        protein_nterm=False,
    )
    return peptides.normalize_peptide_sequence(sequence), mods, sites


def _peptide_sources(row: dict, reference: set[str], inventory: dict, constituents: dict) -> dict:
    proteins = reports._proteins(row)
    norm = peptides.normalize_peptide_sequence(row["Peptide"])
    reported = [protein for protein in proteins if protein in inventory]
    forms = {
        protein: sorted(form for form in constituents.get(protein, set()) if form[0] == norm) for protein in reported
    }
    supported = [protein for protein in reported if forms[protein]]
    known_reference = any(protein in reference for protein in proteins)
    unknown = [protein for protein in proteins if protein not in reference and protein not in inventory]
    primary = row["Protein"].split()[0] if row["Protein"] else ""
    return {
        "reference_assignment": known_reference,
        "appended_assignment": bool(supported),
        "unresolved_assignment": not primary
        or row["Mapped Proteins"] is None
        or bool(unknown)
        or not (known_reference or supported),
        "primary_reference_assignment": primary in reference,
        "primary_appended_assignment": primary in supported,
        "primary_unresolved_assignment": primary not in reference and primary not in supported,
        "protein_ids": json.dumps(proteins),
        "appended_protein_ids": json.dumps(supported),
        "rejected_appended_protein_ids": json.dumps([protein for protein in reported if protein not in supported]),
        "unresolved_protein_ids": json.dumps(unknown),
        "source_audit_basis": "accepted_target_PSM_or_ion_forms",
        "supported_constituent_forms": json.dumps({protein: forms[protein] for protein in supported}, sort_keys=True),
    }


def _write_peptide_report(
    inputs: SearchInputs, output: Path, reference: set[str], inventory: dict, support: tuple[dict, set[str]]
) -> tuple[set, dict]:
    constituents, supporting = support
    peptide_members, counts, rows = set(), Counter(), []
    _, condition, arm = _ownership(inputs.row["name"])
    required = {"Peptide", "Protein", "Mapped Proteins", "Assigned Modifications", "Probability"}
    with pq.ParquetWriter(output / "peptide_report.parquet", PEPTIDE_SCHEMA, compression="zstd") as writer:
        for ordinal, row in enumerate(reports._rows(Path(inputs.reports["peptide"]), required), 2):
            counts["peptide_report_rows"] += 1
            if not reports._target(row):
                continue
            if row["Peptide"] not in supporting:
                counts["peptide_rows_without_qualifying_psm"] += 1
                continue
            peptide_members.add(row["Peptide"])
            sources = _peptide_sources(row, reference, inventory, constituents)
            rows.append(
                {
                    "search_name": inputs.row["name"],
                    "condition": condition,
                    "arm": arm,
                    "sequence": row["Peptide"],
                    "normalized_sequence": peptides.normalize_peptide_sequence(row["Peptide"]),
                    "assigned_modifications": row["Assigned Modifications"],
                    "primary_protein": row["Protein"],
                    "report_row": ordinal,
                    **sources,
                    "report_raw": json.dumps(row, sort_keys=True),
                }
            )
            counts["accepted_peptide_report_rows"] += 1
            counts["peptide_primary_unresolved_assignments"] += int(sources["primary_unresolved_assignment"])
            counts["peptide_rejected_an_assignments"] += bool(json.loads(sources["rejected_appended_protein_ids"]))
            if len(rows) == BATCH_ROWS:
                _flush(writer, rows, PEPTIDE_SCHEMA)
        _flush(writer, rows, PEPTIDE_SCHEMA)
    return peptide_members, dict(counts)


def _membership(
    inputs: SearchInputs, output: Path, reference: set[str], inventory: dict, support: tuple[dict, set[str]]
) -> tuple[set, set, dict]:
    psm_forms, supporting = support
    ion_members, counts = set(), Counter()
    constituents = _psm_form_support(psm_forms, inventory, inputs.settings)
    required_ions = {"Peptide Sequence", "Modified Sequence", "Charge", "Protein", "Mapped Proteins", "Probability"}
    for row in reports._rows(Path(inputs.reports["ion"]), required_ions):
        counts["ion_report_rows"] += 1
        if reports._target(row):
            ion_members.add(reports._ion_key(row, psm=False))
            owners = [protein for protein in reports._proteins(row) if protein in inventory]
            if not owners:
                continue
            form = _ion_form(row, inputs.settings)
            for protein in owners:
                if form in inventory[protein]:
                    constituents.setdefault(protein, set()).add(form)
    peptide_members, peptide_counts = _write_peptide_report(
        inputs, output, reference, inventory, (constituents, supporting)
    )
    counts.update(peptide_counts)
    counts["peptide_supported_constituent_forms"] = sum(map(len, constituents.values()))
    return peptide_members, ion_members, dict(counts)


def _mass_fields(row: dict) -> dict:
    columns = {
        "calculated_mass": "Calculated Peptide Mass",
        "observed_mass": "Calibrated Observed Mass",
        "precursor_mz": "Observed M/Z",
        "retention": "Retention",
    }
    values = {label: float(row[column]) for label, column in columns.items()}
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("Accepted observation has nonfinite native mass or retention")
    if any(values[key] <= 0 for key in ("calculated_mass", "observed_mass", "precursor_mz")) or values["retention"] < 0:
        raise ValueError("Accepted observation has nonphysical native mass or retention")
    return values


def _observation(inputs: SearchInputs, ordinal: int, row: dict, sources: dict, member: tuple) -> dict:
    fold, condition, arm = _ownership(inputs.row["name"])
    run, scan, charge = reports._spectrum_owner(row, set(inputs.row["run_stems"]))
    sequence, modified, _ = reports._ion_key(row, psm=True)
    return {
        "observation_id": f"{inputs.row['name']}:{run}:{scan}:{charge}",
        "search_name": inputs.row["name"],
        "fold": fold,
        "condition": condition,
        "arm": arm,
        "run": run,
        "scan": scan,
        "charge": charge,
        "spectrum": row["Spectrum"],
        "sequence": sequence,
        "normalized_sequence": peptides.normalize_peptide_sequence(sequence),
        "modified_form": modified,
        "assigned_modifications": row["Assigned Modifications"],
        **_mass_fields(row),
        "protein_start": row["Protein Start"],
        "primary_protein": row["Protein"],
        "psm_report_row": ordinal,
        "target": True,
        "accepted": True,
        "peptide_report_member": member[0],
        "ion_report_member": member[1],
        **sources,
        "psm_raw": json.dumps(row, sort_keys=True),
    }


def _assignment(observation: dict) -> dict:
    return {
        "observation_id": observation["observation_id"],
        "normalized_sequence": observation["normalized_sequence"],
        "arm": observation["arm"],
        "primary_protein": observation["primary_protein"],
        "protein_ids": json.loads(observation["protein_ids"]),
        "appended_proteins": json.loads(observation["appended_protein_ids"]),
        "rejected_appended_proteins": json.loads(observation["rejected_appended_protein_ids"]),
        "unresolved_proteins": json.loads(observation["unresolved_protein_ids"]),
    }


def _stream_observations(
    inputs: SearchInputs, output: Path, reference: set[str], inventory: dict, members: tuple[set, set]
) -> dict:
    peptide_members, ion_members = members
    counts, seen, observed_runs, observations, assignments = Counter(), set(), set(), [], []
    runs = set(inputs.row["run_stems"])
    required = {
        "Spectrum",
        "Peptide",
        "Modified Peptide",
        "Charge",
        "Protein",
        "Mapped Proteins",
        "Probability",
        "Assigned Modifications",
        "Calculated Peptide Mass",
        "Calibrated Observed Mass",
        "Observed M/Z",
        "Retention",
        "Protein Start",
    }
    with (
        pq.ParquetWriter(output / "accepted.parquet", OBS_SCHEMA, compression="zstd") as writer,
        pq.ParquetWriter(output / "assignments.parquet", ASSIGN_SCHEMA, compression="zstd") as source_writer,
    ):
        for ordinal, row in enumerate(reports._rows(Path(inputs.reports["psm"]), required), 2):
            counts["psm_report_rows"] += 1
            owner = reports._spectrum_owner(row, runs)
            if owner in seen:
                raise ValueError(f"Duplicate report-owned spectrum/charge: {owner}")
            seen.add(owner)
            observed_runs.add(owner[0])
            key = reports._ion_key(row, psm=True)
            membership = key[0] in peptide_members, key in ion_members
            accepted = (
                reports._target(row)
                and passes_percolator_probability(row["Probability"])
                and (inputs.row["name"].startswith("pooled_") or all(membership))
            )
            if not accepted:
                counts["excluded_decoy_or_literal_intersection"] += 1
                continue
            sources = _sources(row, reference, inventory, inputs.settings)
            observation = _observation(inputs, ordinal, row, sources, membership)
            observations.append(observation)
            assignments.append(_assignment(observation))
            counts["accepted_psms"] += 1
            counts["rejected_an_assignments"] += bool(json.loads(sources["rejected_appended_protein_ids"]))
            for key in (*SOURCE_FLAGS, *PRIMARY_FLAGS):
                counts[key] += int(sources[key])
            if len(observations) == BATCH_ROWS:
                _flush(writer, observations, OBS_SCHEMA)
                _flush(source_writer, assignments, ASSIGN_SCHEMA)
        _flush(writer, observations, OBS_SCHEMA)
        _flush(source_writer, assignments, ASSIGN_SCHEMA)
    counts["runs_with_report_psms"] = len(observed_runs)
    counts["runs_without_report_psms"] = len(runs - observed_runs)
    return dict(counts)


def _new_output(run_root: Path, output: Path | None, relative: str) -> Path:
    path = (run_root / relative if output is None else output).resolve()
    if output is None and not path.is_relative_to(run_root / "reporting"):
        raise ValueError("Default report outputs must stay in this generation's reporting workspace")
    if any(path.is_relative_to(run_root / name) for name in ("searches", "inputs", "pilot")):
        raise ValueError("Reporting outputs cannot overwrite source searches or immutable inputs")
    if "pool-mann-projects" in path.parts:
        raise ValueError("Reporting outputs cannot enter read-only shared input storage")
    path.mkdir(parents=True, exist_ok=False)
    return path


def prepare_search(run_root: Path, search_name: str, output: Path | None = None) -> Path:
    """Audit and reduce one completed native search in a new report workspace.

    Parameters
    ----------
    run_root : pathlib.Path
        Intact generation containing PREPARED.json and searches/.
    search_name : str
        Exact owned search name from PREPARED.json.
    output : pathlib.Path or None, optional
        New stage directory; defaults to reporting/searches/<search_name>.

    Returns
    -------
    pathlib.Path
        Completion record for the report and offered-form inventory.
    """
    started = time.monotonic()
    run_root = run_root.resolve()
    _ownership(search_name)
    inputs = _validate_search_records(run_root, search_name)
    output = _new_output(run_root, output, f"reporting/searches/{search_name}")
    sink = logger.add(output / "reporting.log", mode="x")
    try:
        logger.info("Preparing native intact inventory and accepted reports: {}", search_name)
        requested, psm_forms, supporting = _requested_accessions(inputs.reports)
        inventory, reference, inventory_outputs, inventory_counts = _native_inventory(inputs, output, requested)
        peptide_members, ion_members, counts = _membership(
            inputs, output, reference, inventory, (psm_forms, supporting)
        )
        counts.update(_stream_observations(inputs, output, reference, inventory, (peptide_members, ion_members)))
        outputs = {
            label: str(output / filename)
            for label, filename in (
                ("accepted", "accepted.parquet"),
                ("assignments", "assignments.parquet"),
                ("peptide_report", "peptide_report.parquet"),
            )
        }
        outputs.update(inventory_outputs)
        completed = {
            "schema": REPORT_SCHEMA,
            "status": "complete",
            "search_name": search_name,
            "inputs": inputs.bindings,
            "originals": inputs.row["originals"],
            "reports": inputs.reports,
            "search_inputs": inputs.completed["inputs"],
            "policy": POLICY,
            "outputs": outputs,
            "counts": counts,
            "native_inventory_counts": inventory_counts,
            "settings": inputs.row["settings"],
            "qualification": inputs.matched["qualification"],
            "run_stems": inputs.row["run_stems"],
            "wall_seconds": time.monotonic() - started,
        }
        _record(output / "COMPLETE.json", completed)
        logger.info("Completed {} report: {} accepted PSMs", search_name, counts.get("accepted_psms", 0))
        return output / "COMPLETE.json"
    finally:
        logger.remove(sink)


def _rules() -> dict[str, tuple[str, ...]]:
    rules = {key: set(values) for key, values in mass_equivalent.build_swap_table().items()}
    for first, second in (("D", "N"), ("E", "Q")):
        rules[first].remove(second)
    result = {key: tuple(sorted(values)) for key, values in rules.items() if values}
    for first, seconds in result.items():
        for second in seconds:
            if first not in result[second]:
                raise ValueError("Sequence grouping contains a directional rule")
            difference = sum(mass_equivalent.AA_MASS[aa] for aa in first) - sum(
                mass_equivalent.AA_MASS[aa] for aa in second
            )
            if abs(difference) >= mass_equivalent.MASS_TOL:
                raise ValueError("Sequence grouping contains a non-equivalent mass rule")
    return result


def _group_worker(index: dict, rules: dict) -> None:
    global WORKER_INDEX, WORKER_RULES
    WORKER_INDEX, WORKER_RULES = index, rules


def _edges(task: tuple[int, list[str]]) -> tuple[int, int, list[tuple[int, int]]]:
    begin, sequences = task
    edges = []
    for offset, sequence in enumerate(sequences):
        left = begin + offset
        for variant in mass_equivalent.generate_variants(sequence, WORKER_RULES, max_substitutions=1):
            right = WORKER_INDEX.get(variant)
            if right is not None and right > left:
                edges.append((left, right))
    return begin, len(sequences), sorted(edges)


def _find(parent: array, index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def _join(parent: array, sizes: array, left: int, right: int) -> None:
    left, right = _find(parent, left), _find(parent, right)
    if left == right:
        return
    if sizes[left] < sizes[right]:
        left, right = right, left
    parent[right] = left
    sizes[left] += sizes[right]


def _edge_batches(
    sequences: list[str], index: dict, rules: dict, workers: int
) -> Iterator[tuple[int, int, list[tuple[int, int]]]]:
    tasks = iter((begin, sequences[begin : begin + GROUP_BATCH]) for begin in range(0, len(sequences), GROUP_BATCH))
    if workers == 1:
        _group_worker(index, rules)
        for task in tasks:
            yield _edges(task)
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        # Workers use pure sequence operations and share the imported annotation
        # libraries and observed index instead of copying them into every process.
        mp_context=multiprocessing.get_context("fork"),
        initializer=_group_worker,
        initargs=(index, rules),
    ) as pool:
        pending = set()
        for _ in range(workers * 2):
            task = next(tasks, None)
            if task is not None:
                pending.add(pool.submit(_edges, task))
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                yield future.result()
                task = next(tasks, None)
                if task is not None:
                    pending.add(pool.submit(_edges, task))


def mass_groups(sequences: set[str], workers: int = 1) -> pd.DataFrame:
    """Group observed normalized sequences using symmetric one-step mass edges.

    Parameters
    ----------
    sequences : set of str
        Observed I/L-normalized sequence population; unseen intermediates are absent.
    workers : int, optional
        Positive CPU worker count; queued work is bounded by twice this number.

    Returns
    -------
    pandas.DataFrame
        One normalized_sequence/group_id association per observed sequence.
    """
    if workers < 1 or len(sequences) >= 2**32:
        raise ValueError("Invalid CPU count or sequence population exceeds the uint32 representation")
    ordered = sorted(sequences)
    if not ordered:
        return pd.DataFrame({column: pd.Series(dtype="string") for column in ("normalized_sequence", "group_id")})
    if any(peptides.normalize_peptide_sequence(value) != value for value in ordered):
        raise ValueError("Sequence grouping requires normalized observed inputs")
    index = {sequence: offset for offset, sequence in enumerate(ordered)}
    parent, sizes = array("I", range(len(ordered))), array("I", [1]) * len(ordered)
    completed, processed = set(), 0
    for begin, count, edges in _edge_batches(ordered, index, _rules(), workers):
        if begin in completed:
            raise ValueError("Duplicate mass-group work unit")
        completed.add(begin)
        processed += count
        for left, right in edges:
            _join(parent, sizes, left, right)
    if processed != len(ordered) or completed != set(range(0, len(ordered), GROUP_BATCH)):
        raise ValueError("Sequence mass-group coverage is incomplete")
    representatives, groups = {}, []
    for offset, sequence in enumerate(ordered):
        groups.append(representatives.setdefault(_find(parent, offset), sequence))
    return pd.DataFrame({"normalized_sequence": ordered, "group_id": groups})


def _validated_reports(run_root: Path, names: tuple[str, ...]) -> dict[str, dict]:
    prepared = str(run_root / "PREPARED.json")
    stages = {}
    for name in names:
        path = run_root / "reporting/searches" / name / "COMPLETE.json"
        record = _load(path)
        if record["schema"] != REPORT_SCHEMA or record["status"] != "complete" or record["search_name"] != name:
            raise ValueError(f"Report incomplete or has incorrect ownership: {name}")
        if record["inputs"]["prepared"] != prepared or record["policy"] != POLICY:
            raise ValueError("Report stages use different preparation or endpoint definitions")
        stages[name] = record
    return stages


def _concatenate(stages: list[dict], label: str, output: Path, schema: pa.Schema) -> None:
    with pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for stage in stages:
            path = stage["outputs"][label]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS):
                writer.write_batch(batch)


def _reinjection_membership(stages: dict[str, dict], *, literal: bool = False) -> pd.DataFrame:
    columns = ["fold", "condition", "sequence", "normalized_sequence", *SOURCE_FLAGS]
    frames = [
        pd.read_parquet(stage["outputs"]["accepted"], columns=columns)
        for name, stage in stages.items()
        if not name.startswith("pooled_")
    ]
    frame = pd.concat(frames, ignore_index=True)
    sequence = "sequence" if literal else "normalized_sequence"
    return pd.DataFrame(frame.groupby(["fold", "condition", sequence], as_index=False)[list(SOURCE_FLAGS)].any())


def _yield_rows(grouped: pd.DataFrame) -> list[dict]:
    rows = []
    for fold in "ABC":
        part = grouped.loc[grouped.fold.eq(fold)]
        heldout = set(part.loc[part.condition.eq("heldout_augmented") & part.an_only, "group_id"])
        all12 = set(part.loc[part.condition.eq("all_injection_discovery") & part.an_only, "group_id"])
        ratio = comparison._ratio(len(heldout), len(all12))
        rows.append(
            {
                "fold": fold,
                "heldout_an_only_groups": len(heldout),
                "all12_an_only_groups": len(all12),
                "yield_percent": None if ratio["value"] is None else 100 * ratio["value"],
                "ratio_status": ratio["status"],
                "shared_an_only_groups": len(heldout & all12),
                "heldout_only_groups": len(heldout - all12),
                "all12_only_groups": len(all12 - heldout),
            }
        )
    return rows


def _reinjection_outputs(stages: dict, output: Path, workers: int) -> dict:
    membership = _reinjection_membership(stages)
    groups = mass_groups(set(membership.normalized_sequence), workers)
    member = membership.merge(groups, on="normalized_sequence", validate="many_to_one")
    grouped = member.groupby(["fold", "condition", "group_id"], as_index=False)[list(SOURCE_FLAGS)].any()
    grouped["an_only"] = grouped.appended_assignment & ~grouped.reference_assignment & ~grouped.unresolved_assignment
    membership.to_parquet(output / "reinjection_membership.parquet", index=False)
    groups.to_parquet(output / "sequence_groups.parquet", index=False)
    grouped.to_parquet(output / "reinjection_source_groups.parquet", index=False)
    yields = {"status": "complete", "policy": POLICY, "per_fold": _yield_rows(grouped)}
    _record(output / "reinjection_yields.json", yields)
    pd.DataFrame(yields["per_fold"]).to_csv(output / "reinjection_yields.tsv", sep="\t", index=False)
    comparison_rows = _identification_yields(stages, membership)
    _record(output / "identification_yields.json", {"status": "complete", "policy": POLICY, "rows": comparison_rows})
    frames = [stage for name, stage in stages.items() if not name.startswith("pooled_")]
    _concatenate(frames, "accepted", output / "reinjection_observations.parquet", OBS_SCHEMA)
    return {
        name: str(output / filename)
        for name, filename in (
            ("reinjection_membership", "reinjection_membership.parquet"),
            ("sequence_groups", "sequence_groups.parquet"),
            ("reinjection_source_groups", "reinjection_source_groups.parquet"),
            ("reinjection_yields", "reinjection_yields.json"),
            ("reinjection_yields_table", "reinjection_yields.tsv"),
            ("identification_yields", "identification_yields.json"),
            ("reinjection_observations", "reinjection_observations.parquet"),
        )
    }


def _identification_yields(stages: dict, normalized: pd.DataFrame) -> list[dict]:
    rows = []
    for unit, membership in (
        ("literal_sequence", _reinjection_membership(stages, literal=True)),
        ("IL_normalized_sequence", normalized),
    ):
        sequence = "sequence" if unit == "literal_sequence" else "normalized_sequence"
        for fold in "ABC":
            part = membership.loc[membership.fold.eq(fold)]
            populations = {
                condition: set(part.loc[part.condition.eq(condition), sequence])
                for condition in comparison.CONDITIONS.values()
            }
            rows.append(comparison._metrics(populations, fold, unit))
    return rows


def _pooled_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for norm, group in frame.groupby("normalized_sequence", sort=True):
        appended = bool(group.primary_appended_assignment.any())
        reference = bool(group.primary_reference_assignment.any())
        unknown = bool(group.primary_unresolved_assignment.any())
        rows.append(
            {
                "normalized_sequence": norm,
                "any_appended_primary": appended,
                "any_reference_primary": reference,
                "reference_only_primary": reference and not appended,
                "unknown_primary": unknown,
                "appended": appended,
                "reference": reference and not appended,
                "runs": json.dumps(sorted(set(group.run))),
                "literal_sequences": json.dumps(sorted(set(group.sequence))),
                "accepted_psms": len(group),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "normalized_sequence",
            "any_appended_primary",
            "any_reference_primary",
            "reference_only_primary",
            "unknown_primary",
            "appended",
            "reference",
            "runs",
            "literal_sequences",
            "accepted_psms",
        ],
    )


def _pooled_endpoints(stages: dict, output: Path, workers: int) -> dict:
    names = {"AN\N{MINUS SIGN}": "pooled_standard", "AN+": "pooled_augmented"}
    columns = ["normalized_sequence", *PRIMARY_FLAGS]
    peptide_frames = {
        arm: pd.read_parquet(stages[name]["outputs"]["peptide_report"], columns=columns) for arm, name in names.items()
    }
    groups = mass_groups(set().union(*(set(frame.normalized_sequence) for frame in peptide_frames.values())), workers)
    result = {"policy": POLICY, "psm": {}, "ambiguity_groups": {}}
    for arm, name in names.items():
        counts = stages[name]["counts"]
        result["psm"][arm] = {
            "reference": counts.get("primary_reference_assignment", 0),
            "appended": counts.get("primary_appended_assignment", 0),
            "unresolved": counts.get("primary_unresolved_assignment", 0),
            "total": counts.get("accepted_psms", 0),
        }
        frame = peptide_frames[arm].merge(groups, on="normalized_sequence", validate="many_to_one")
        flags = frame.groupby("group_id")[list(PRIMARY_FLAGS)].any()
        reference, appended, unknown = (flags[column] for column in PRIMARY_FLAGS)
        result["ambiguity_groups"][arm] = {
            "reference_only": int((reference & ~appended).sum()),
            "appended_only": int((appended & ~reference).sum()),
            "shared_source": int((reference & appended).sum()),
            "any_appended": int(appended.sum()),
            "unresolved": int(unknown.sum()),
            "total": len(flags),
        }
    _record(output / "pooled_endpoints.json", result)
    groups.to_parquet(output / "pooled_sequence_groups.parquet", index=False)
    return {
        "pooled_endpoints": str(output / "pooled_endpoints.json"),
        "pooled_sequence_groups": str(output / "pooled_sequence_groups.parquet"),
    }


def _pooled_outputs(stages: dict, output: Path, workers: int) -> dict:
    pooled = [stages[name] for name in ("pooled_standard", "pooled_augmented")]
    _concatenate(pooled, "accepted", output / "pooled_observations.parquet", OBS_SCHEMA)
    _concatenate(pooled, "assignments", output / "pooled_assignments.parquet", ASSIGN_SCHEMA)
    _concatenate(pooled, "peptide_report", output / "pooled_peptide_reports.parquet", PEPTIDE_SCHEMA)
    columns = ["normalized_sequence", "sequence", "run", "arm", *SOURCE_FLAGS, *PRIMARY_FLAGS]
    observations = pd.read_parquet(output / "pooled_observations.parquet", columns=columns)
    cohort = _pooled_cohort(observations.loc[observations.arm.eq("augmented")])
    cohort.to_parquet(output / "pooled_cohort.parquet", index=False)
    membership = observations.groupby(["normalized_sequence", "arm"], as_index=False)[list(SOURCE_FLAGS)].any()
    membership.to_parquet(output / "pooled_membership.parquet", index=False)
    result = _pooled_endpoints(stages, output, workers)
    result.update(
        {
            name: str(output / filename)
            for name, filename in (
                ("pooled_observations", "pooled_observations.parquet"),
                ("pooled_assignments", "pooled_assignments.parquet"),
                ("pooled_peptide_reports", "pooled_peptide_reports.parquet"),
                ("pooled_cohort", "pooled_cohort.parquet"),
                ("pooled_membership", "pooled_membership.parquet"),
            )
        }
    )
    return result


def aggregate_results(run_root: Path, output: Path | None = None, workers: int = 1, scope: str = "all") -> Path:
    """Combine every certified report into matched yields and fresh pooled inputs.

    Parameters
    ----------
    run_root : pathlib.Path
        Complete intact generation and eleven completed per-search report stages.
    output : pathlib.Path or None, optional
        New summary directory; defaults to reporting/summary.
    workers : int, optional
        Positive CPU count for exhaustive observed-sequence grouping.
    scope : str, optional
        Independent population: all, reinjection, or pooled.

    Returns
    -------
    pathlib.Path
        Completion record binding fresh results and all consumed report certificates.
    """
    if workers < 1:
        raise ValueError("Aggregate CPU worker count must be positive")
    if scope not in {"all", "reinjection", "pooled"}:
        raise ValueError("Aggregate scope must be all, reinjection, or pooled")
    started = time.monotonic()
    run_root = run_root.resolve()
    names = tuple(
        name for name in EXPECTED_SEARCHES if scope == "all" or name.startswith("pooled_") == (scope == "pooled")
    )
    stages = _validated_reports(run_root, names)
    output = _new_output(run_root, output, "reporting/summary" if scope == "all" else f"reporting/{scope}")
    bindings = {
        "prepared": str(run_root / "PREPARED.json"),
        "search_reports": {name: str(run_root / "reporting/searches" / name / "COMPLETE.json") for name in names},
    }
    outputs = {}
    if scope in {"all", "reinjection"}:
        outputs.update(_reinjection_outputs(stages, output, workers))
    if scope in {"all", "pooled"}:
        outputs.update(_pooled_outputs(stages, output, workers))
    completed = {
        "schema": RESULTS_SCHEMA,
        "status": "complete",
        "inputs": bindings,
        "outputs": outputs,
        "policy": POLICY,
        "scope": scope,
        "qualification": _load(run_root / "PREPARED.json")["qualification"],
        "wall_seconds": time.monotonic() - started,
        "workers": workers,
    }
    relations.atomic_complete(output / "COMPLETE.json", completed, exclusive=True)
    logger.info("Completed Figure 5 native report aggregation: {}", output)
    return output / "COMPLETE.json"


@app.command("prepare")
def prepare_cli(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    search: Annotated[str, typer.Option()],
    output: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Prepare one report from a completed intact native search."""
    typer.echo(prepare_search(run_root, search, output))


@app.command("aggregate")
def aggregate_cli(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path | None, typer.Option()] = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
    scope: Annotated[str, typer.Option(help="all, reinjection, or pooled")] = "all",
) -> None:
    """Aggregate all completed reports and their explicit endpoint populations."""
    typer.echo(aggregate_results(run_root, output, workers, scope))


if __name__ == "__main__":
    app()
