"""Run pooled catalogue, cluster-link and owner-local spectral validation."""

import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE, passes_percolator_probability
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import figure5_search_results as reporting
from experiments.metaproteomics_explorations import uhgp_clustering_align as alignment
from experiments.metaproteomics_explorations import uhgp_clustering_links as linkage
from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping
from experiments.metaproteomics_explorations import uhgp_clustering_population as population
from experiments.metaproteomics_explorations import uhgp_clustering_report as report
from experiments.metaproteomics_explorations import uhgp_clustering_spectra as spectra
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json


def _copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as original, destination.open("xb") as target:
        shutil.copyfileobj(original, target, length=8 * 1024 * 1024)
    return str(destination)


def _membership(path: Path, fasta: Path, catalogue: str, output: Path) -> Path:
    """Bind a complete supplied membership TSV to its declared catalogue FASTA."""
    rows = 0
    with path.open() as stream:
        for line in stream:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2 or not all(fields):
                raise ValueError(f"Membership requires two nonempty, unheaded columns: {path}")
            rows += 1
    if not rows:
        raise ValueError("A catalogue membership input cannot be empty")

    write_json(
        output,
        {
            "complete": True,
            "catalogue": catalogue,
            "source_url": str(path),
            "membership_path": str(path),
            "inputs": {"fasta": str(fasta)},
            "membership": str(path),
            "rows": rows,
            "source_kind": "explicit complete membership TSV and matching catalogue FASTA",
        },
    )
    return output


def _population_sources(run_root: Path, inputs: dict) -> tuple[dict, dict, dict]:
    prepared_identity = str(run_root / "PREPARED.json")
    raw_identity = str(run_root / "inputs/COMPLETE.json")
    prepared = read_json(Path(prepared_identity))
    summary_identity = str(run_root / "reporting/summary/COMPLETE.json")
    summary = read_json(Path(summary_identity))
    if (
        inputs["schema"] != "figure5_raw_inputs/v1"
        or inputs["status"] != "complete"
        or inputs["execution"] != "fresh_raw_inputs"
        or inputs["acceptance"] != REPORTED_PSM_ACCEPTANCE
        or prepared["schema"] != "fig5_intact_search_preparation/v1"
        or prepared["status"] != "complete"
        or prepared["execution"] != "fresh_raw_inputs"
        or prepared["raw_inputs"] != raw_identity
        or read_json(Path(raw_identity)) != inputs
        or prepared["acceptance"] != REPORTED_PSM_ACCEPTANCE
        or summary["schema"] != reporting.RESULTS_SCHEMA
        or summary["status"] != "complete"
        or summary["policy"] != reporting.POLICY
        or summary["inputs"]["prepared"] != prepared_identity
    ):
        raise ValueError("Pooled validation requires the current complete raw preparation and native reports")
    stages = {}
    for name in ("pooled_augmented", "pooled_standard"):
        identity = str(run_root / "reporting/searches" / name / "COMPLETE.json")
        stage = read_json(Path(identity))
        if (
            stage["schema"] != reporting.REPORT_SCHEMA
            or stage["status"] != "complete"
            or stage["search_name"] != name
            or stage["inputs"]["prepared"] != prepared_identity
            or stage["policy"] != reporting.POLICY
            or summary["inputs"]["search_reports"][name] != identity
        ):
            raise ValueError("Pooled native report belongs to another search population or acceptance policy")
        stages[name] = stage
    offered = stages["pooled_augmented"]
    return prepared, summary, offered


def prepare_population(config: dict, inputs: dict, root: Path) -> None:
    """Project completed native pooled reports without importing old observation states."""
    run_root = Path(config["output_root"])
    prepared, summary, offered_report = _population_sources(run_root, inputs)
    reference_identity = prepared["candidate_populations"]["pooled"]["reference"]

    searches = {row["name"]: row for row in prepared["searches"]}
    offered = pd.read_parquet(offered_report["outputs"]["searchable_products"])
    population_root = root / "population"
    population_root.mkdir(parents=True, exist_ok=False)
    counts, totals = _pooled_population(Path(summary["outputs"]["pooled_observations"]), offered, population_root)
    raw = {row["run"]: row["mzml"] for row in inputs["runs"]}
    plus, minus = searches["pooled_augmented"], searches["pooled_standard"]
    value = {
        "runs": sorted(raw),
        "mzml": raw,
        "acceptance": population.ACCEPTANCE,
        "references": {"baseline": prepared["common_reference"], "augmented_target_decoy": plus["database"]},
        "search_settings": {
            "anplus_workflow": plus["prepared"]["workflow"],
            "baseline_workflow": minus["prepared"]["workflow"],
            "anplus_fragger_params": str(run_root / "searches/pooled_augmented/fragger.params"),
            "baseline_fragger_params": str(run_root / "searches/pooled_standard/fragger.params"),
        },
        "provenance": {
            "raw_inputs": str(run_root / "inputs/COMPLETE.json"),
            "reports": str(run_root / "reporting/summary/COMPLETE.json"),
        },
    }
    write_json(population_root / "INPUTS.json", value)
    write_json(
        population_root / "COMPLETE.json",
        {
            "complete": True,
            "status": "complete",
            "counts": counts,
            "summary": totals,
            "inputs": str(population_root / "INPUTS.json"),
            "outputs": {path.name: str(path) for path in population_root.glob("*.parquet")},
        },
    )
    reference = Path(reference_identity)
    descriptor = read_json(reference)
    _copy(reference, root / "spectra/catalog_reference.json")
    write_json(root / "spectra/native_digest.json", descriptor["native_digest"])


def run(config: dict, inputs: dict, output: Path | None = None) -> Path:
    """Compute the pooled validation supplement from the fresh complete search cohort.

    Parameters
    ----------
    config : dict
        Resolved raw configuration, including complete UHGP membership TSVs.
    inputs : dict
        Completed raw cohort identities.

    Returns
    -------
    Path
        Validation root containing population flow, peptide evidence and the selected example.
    """
    root = Path(config["output_root"]) / "validation/pooled" if output is None else output
    prepare_population(config, inputs, root)
    baseline = Path(read_json(root / "population/INPUTS.json")["references"]["baseline"])
    workers = config["resources"]["workers"]
    mapping.validate(output=root / "mapping_validation", reference=baseline)
    mapping.run(root=root, baseline=baseline, uhgp100=Path(config["references"]["uhgp100"]), workers=workers)
    audits = [
        _membership(
            Path(config["linkage"][name]),
            Path(config["references"][reference]),
            catalogue,
            root / "linkage" / (catalogue + ".json"),
        )
        for name, reference, catalogue in (("uhgp90", "microbial", "uhgp-90"), ("uhgp100", "uhgp100", "uhgp-100"))
    ]
    linkage.extract_links(
        hits=root / "mapping/uhgp100_hits.parquet",
        eligible=root / "mapping/eligible.parquet",
        mapping_completion=root / "mapping/COMPLETE.json",
        audit90=audits[0],
        audit100=audits[1],
        output=root / "linkage/extracted",
        threads=workers,
        memory_gb=max(1, config["resources"]["memory_gb"] // 4),
    )
    alignment.run(output_root=root, workers=workers, batch_size=8, max_alignment_cells=25_000_000)
    spectra.prepare_local(root=root, native_digest=root / "spectra/native_digest.json")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(partial(spectra.raw, root), range(len(inputs["runs"])), chunksize=1))
    reconcile_owners(root)
    spectra.owners(root=root, block_size=config["resources"]["owner_block_size"])
    owners = read_json(root / "spectra/MASS_OWNER_INPUTS.json")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(partial(spectra.assess, root), range(owners["shards"]), chunksize=1))
    spectra.merge(root)
    report.run(root)
    stages = {}
    for name in ("population", "mapping", "linkage/extracted", "alignments", "spectra", "summary"):
        path = root / name / "COMPLETE.json"
        completed = read_json(path)
        if completed.get("status") != "complete" and completed.get("complete") is not True:
            raise ValueError(f"Pooled validation stage has not completed: {name}")
        stages[name] = str(path)
    write_json(
        root / "COMPLETE.json",
        {
            "schema": "figure5_raw_clustering/v1",
            "status": "complete",
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "raw_inputs": str(Path(config["output_root"]) / "inputs/COMPLETE.json"),
            "stages": stages,
        },
    )
    return root


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False, default=lambda value: value.item())
        handle.write("\n")


def _pooled_row(row: dict, parent: dict) -> tuple[dict, dict]:
    if (
        row["arm"] not in {"augmented", "standard"}
        or row["search_name"] != f"pooled_{row['arm']}"
        or row["target"] is not True
        or row["accepted"] is not True
        or not passes_percolator_probability(json.loads(row["psm_raw"])["Probability"])
        or row["normalized_sequence"] != normalize_peptide_sequence(row["sequence"])
    ):
        raise ValueError("Pooled projection requires qualifying native target observations with exact search ownership")
    ids, supported = (json.loads(row["protein_ids"]), json.loads(row["appended_protein_ids"]))
    if not set(supported) <= set(ids) or any(
        normalize_peptide_sequence(parent[protein]) != row["normalized_sequence"] for protein in supported
    ):
        raise ValueError("Appended ownership does not reproduce the full native parent")
    literal = bool(supported) and any(parent[protein] == row["sequence"] for protein in supported)
    normalized = bool(supported)
    mode = "AN+" if row["arm"] == "augmented" else "AN-"
    flags = {
        "appended_assignment": bool(row["appended_assignment"]),
        "primary_appended_assignment": bool(row["primary_appended_assignment"]),
        "full_length_appended_literal": literal,
        "full_length_appended_normalized": normalized,
        "appended_subsequence": False,
    }
    obs = {
        key: row[key]
        for key in (
            "observation_id",
            "run",
            "scan",
            "charge",
            "spectrum",
            "sequence",
            "modified_form",
            "target",
            "peptide_report_member",
            "accepted",
            "primary_protein",
            "psm_report_row",
            "psm_raw",
        )
    }
    obs.update(arm=mode, norm=row["normalized_sequence"], protein_ids=ids, **flags)
    recoveries = [
        "full_length_literal" if parent[protein] == row["sequence"] else "full_length_normalized_only"
        for protein in supported
    ]
    assignment = {
        "observation_id": row["observation_id"],
        "norm": row["normalized_sequence"],
        "arm": mode,
        "accepted": row["accepted"],
        "primary_protein": row["primary_protein"],
        "mapped_proteins": [value for value in ids if value != row["primary_protein"]],
        "appended_proteins": supported,
        "appended_recovery": recoveries,
    }
    return (obs, assignment)


def _pooled_population(source: Path, offered: pd.DataFrame, output: Path) -> tuple[dict, dict]:
    parents = offered[["protein_id", "parent_sequence"]].drop_duplicates()
    if parents.isna().any().any() or parents["protein_id"].duplicated().any():
        raise ValueError("Native offered forms have conflicting parent ownership")
    parent = parents.set_index("protein_id").parent_sequence.to_dict()
    census, counts = ({}, Counter({"AN-": 0, "AN+": 0}))
    with (
        pq.ParquetWriter(output / "observations.parquet", population.OBS_SCHEMA, compression="zstd") as ow,
        pq.ParquetWriter(output / "assignments.parquet", population.ASSIGN_SCHEMA, compression="zstd") as aw,
    ):
        for batch in pq.ParquetFile(source).iter_batches(batch_size=8192):
            observations, assignments = ([], [])
            for row in batch.to_pylist():
                obs, assignment = _pooled_row(row, parent)
                observations.append(obs)
                assignments.append(assignment)
                counts[obs["arm"]] += 1
                item = census.setdefault(
                    obs["norm"], {"minus": 0, "plus": 0, "literals": set(), **dict.fromkeys(population.FLAGS, False)}
                )
                item["minus" if obs["arm"] == "AN-" else "plus"] += 1
                item["literals"].add(obs["sequence"])
                for key in population.FLAGS:
                    item[key] |= obs[key]
            ow.write_table(pa.Table.from_pylist(observations, schema=population.OBS_SCHEMA))
            aw.write_table(pa.Table.from_pylist(assignments, schema=population.ASSIGN_SCHEMA))
    peptides = [
        {
            "norm": norm,
            "accepted_an_minus": row["minus"] > 0,
            "accepted_an_plus": row["plus"] > 0,
            "an_plus_exclusive": row["plus"] > 0 and row["minus"] == 0,
            **{key: row[key] for key in population.FLAGS},
            "accepted_psms_an_minus": row["minus"],
            "accepted_psms_an_plus": row["plus"],
            "literal_sequences": sorted(row["literals"]),
            "baseline_exact_status": "not_screened",
            "baseline_spectrum_status": "not_screened",
            "incomplete_screening": True,
        }
        for norm, row in sorted(census.items())
    ]
    pq.write_table(
        pa.Table.from_pylist(peptides, schema=population.PEPTIDE_SCHEMA),
        output / "peptides.parquet",
        compression="zstd",
    )
    return (
        dict(counts),
        {"union_norms": len(peptides), "appended_norms": sum(row["appended_assignment"] for row in peptides)},
    )


def reconcile_owners(root: Annotated[Path, typer.Option()]) -> None:
    """Certify exhaustive raw-owner coverage without changing invalid observations."""
    inputs = _json(root / "population/INPUTS.json")
    eligible = set(pd.read_parquet(root / "mapping/eligible.parquet", columns=["norm"]).norm)
    expected = pd.read_parquet(
        root / "population/observations.parquet", columns=["observation_id", "norm", "arm", "accepted"]
    )
    expected = expected.loc[expected.norm.isin(eligible) & expected.arm.eq("AN+") & expected.accepted]
    identities, seen, states = ([], set(), Counter())
    for index in range(len(inputs["runs"])):
        path = root / f"spectra/raw/{index:03d}.parquet"
        frame = pd.read_parquet(path, columns=["observation_id", "status"])
        if frame.observation_id.duplicated().any() or seen.intersection(frame.observation_id):
            raise ValueError("Raw acquisition owners repeat")
        seen.update(frame.observation_id)
        states.update(frame.status)
        identities.append(str(path))
    if seen != set(expected.observation_id):
        raise ValueError("Fresh raw acquisitions do not cover every eligible accepted owner")
    _write(
        root / "spectra/RAW_RECONCILIATION.json",
        {
            "complete": True,
            "status": "complete",
            "observations": len(seen),
            "states": dict(states),
            "raw_inputs": identities,
            "coverage_complete": not (states["invalid"] or states["incomplete"]),
            "criterion": "Every eligible owner preserved exactly once; invalid/incomplete owners remain explicit",
        },
    )
