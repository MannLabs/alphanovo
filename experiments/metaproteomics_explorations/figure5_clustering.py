"""Explain additional peptides through protein sequences and measured spectra.

Accepted peptide-spectrum matches are searched against the baseline and UHGP100
protein FASTAs. Membership TSVs link matching UHGP100 proteins to their UHGP90
representatives. Sequence alignments locate their differences, and each matched
spectrum supplies the fragment evidence used to assess those differences.

The output contains peptide matches, membership links, alignments, spectrum
assessments and the selected example for the figure supplement.
"""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE, passes_percolator_probability
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import uhgp_clustering_align as alignment
from experiments.metaproteomics_explorations import uhgp_clustering_links as linkage
from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping
from experiments.metaproteomics_explorations import uhgp_clustering_population as population
from experiments.metaproteomics_explorations import uhgp_clustering_report as report
from experiments.metaproteomics_explorations import uhgp_clustering_spectra as spectra
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json
from experiments.metaproteomics_explorations.figure5_validation import ValidationStep


def prepare_population(config: dict, inputs: dict, root: Path) -> None:
    """Write accepted peptide-spectrum matches and protein-search inputs."""
    run_root = Path(config["output_root"])
    prepared = read_json(run_root / "PREPARED.json")
    summary = read_json(run_root / "reporting/summary/COMPLETE.json")
    offered_report = read_json(run_root / "reporting/searches/pooled_augmented/COMPLETE.json")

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
        "reference_index": str(run_root / "validation/reference/screen_reference.json"),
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


def run(
    config: dict, inputs: dict, output: Path | None = None, *, start_at: ValidationStep = ValidationStep.INPUTS
) -> Path:
    """Locate and assess peptide sequences absent from the searched UHGP90 proteins.

    Parameters
    ----------
    config : dict
        Input paths, UHGP membership TSVs and worker/memory settings.
    inputs : dict
        Acquisition records linking each sample to its mzML file.
    start_at : ValidationStep
        Start with inputs, group saved spectra, or assess already grouped spectra.

    Returns
    -------
    Path
        Directory containing peptide matches, clustering evidence and the selected example.
    """
    root = Path(config["output_root"]) / "validation/pooled" if output is None else output
    workers = config["resources"]["workers"]
    if start_at == ValidationStep.INPUTS:
        prepare_population(config, inputs, root)
        baseline = Path(read_json(root / "population/INPUTS.json")["references"]["baseline"])
        mapping.run(root=root, baseline=baseline, uhgp100=Path(config["references"]["uhgp100"]), workers=workers)
        linkage.extract_links(
            hits=root / "mapping/uhgp100_hits.parquet",
            eligible=root / "mapping/eligible.parquet",
            membership90=Path(config["linkage"]["uhgp90"]),
            membership100=Path(config["linkage"]["uhgp100"]),
            fasta90=Path(config["references"]["microbial"]),
            mapped_members=root / "mapping/members.fasta",
            baseline=baseline,
            output=root / "linkage/extracted",
            threads=workers,
            memory_gb=max(1, config["resources"]["memory_gb"] // 4),
        )
        alignment.run(output_root=root, workers=workers, batch_size=8, max_alignment_cells=25_000_000)
        spectra.prepare_local(root=root)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            list(pool.map(partial(spectra.raw, root), range(len(inputs["runs"])), chunksize=1))
    if start_at != ValidationStep.ASSESSMENT:
        spectra.owners(root=root, block_size=config["resources"]["owner_block_size"])
    owners = read_json(root / "spectra/MASS_OWNER_INPUTS.json")
    pending = [
        shard for shard in range(owners["shards"]) if not (root / f"spectra/catalog_assess/{shard:03d}.json").is_file()
    ]
    # Spectrum preparation initializes OpenMP; fork would inherit its runtime state.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(partial(spectra.assess, root), pending, chunksize=1))
    spectra.merge(root)
    report.run(root)
    stages = {
        name: str(root / name / "COMPLETE.json")
        for name in ("population", "mapping", "linkage/extracted", "alignments", "spectra", "summary")
    }
    write_json(
        root / "COMPLETE.json",
        {
            "schema": "figure5_raw_clustering",
            "status": "complete",
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "raw_inputs": str(Path(config["output_root"]) / "inputs/COMPLETE.json"),
            "stages": stages,
        },
    )
    return root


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
        pq.ParquetWriter(output / "observations.parquet", population.OBSERVATION_SCHEMA, compression="zstd") as ow,
        pq.ParquetWriter(output / "assignments.parquet", population.ASSIGNMENT_SCHEMA, compression="zstd") as aw,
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
            ow.write_table(pa.Table.from_pylist(observations, schema=population.OBSERVATION_SCHEMA))
            aw.write_table(pa.Table.from_pylist(assignments, schema=population.ASSIGNMENT_SCHEMA))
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
