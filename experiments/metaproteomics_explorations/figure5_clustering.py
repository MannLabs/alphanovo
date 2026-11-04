"""Explain additional peptides through protein sequences.

Accepted peptide-spectrum matches are searched against the baseline and UHGP100
protein FASTAs. Membership TSVs link matching UHGP100 proteins to their UHGP90
representatives, and sequence alignments locate their differences.

A peptide counts as an AlphaNovo addition only when no accepted match of the
expanded search credits it to a reference protein.

The output contains peptide matches, membership links, alignments, the nested
evidence tiers and the configured example for the figure supplement.
"""

import json
from collections import Counter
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
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json


def prepare_population(config: dict, inputs: dict, root: Path) -> None:
    """Write accepted peptide-spectrum matches and protein-search inputs.

    Parameters
    ----------
    config : dict
        Analysis configuration with ``output_root``.
    inputs : dict
        Acquisition records linking each sample to its mzML file.
    root : Path
        Clustering output directory; ``population/`` is created inside it.
    """
    run_root = Path(config["output_root"])
    prepared = read_json(run_root / "PREPARED.json")
    summary = read_json(run_root / "reporting/summary/COMPLETE.json")
    searches = {row["name"]: row for row in prepared["searches"]}
    candidates = pd.read_parquet(prepared["candidate_populations"]["pooled"]["retention"])
    population_root = root / "population"
    population_root.mkdir(parents=True, exist_ok=False)
    counts, totals = _pooled_population(Path(summary["outputs"]["pooled_observations"]), candidates, population_root)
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


def run(config: dict, inputs: dict, output: Path | None = None) -> Path:
    """Locate peptide sequences absent from the searched UHGP90 proteins.

    Parameters
    ----------
    config : dict
        Input paths, UHGP membership TSVs, worker/memory settings and the supplement's example.
    inputs : dict
        Acquisition records linking each sample to its mzML file.
    output : Path, optional
        Destination; ``validation/pooled`` under the analysis directory by default.

    Returns
    -------
    Path
        Directory containing peptide matches, clustering evidence and the example.
    """
    root = Path(config["output_root"]) / "validation/pooled" if output is None else output
    workers = config["resources"]["workers"]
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
    )
    alignment.run(output_root=root, workers=workers, batch_size=8, max_alignment_cells=25_000_000)
    report.run(root, config["validation"]["example"])
    stages = {
        name: str(root / name / "COMPLETE.json")
        for name in ("population", "mapping", "linkage/extracted", "alignments", "summary")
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
        row["search"] not in {"augmented", "standard"}
        or row["search_name"] != f"pooled_{row['search']}"
        or row["target"] is not True
        or row["accepted"] is not True
        or not passes_percolator_probability(json.loads(row["psm_raw"])["Probability"])
        or row["normalized_sequence"] != normalize_peptide_sequence(row["sequence"])
    ):
        raise ValueError("Pooled projection requires qualifying target observations with exact search ownership")
    ids = json.loads(row["protein_ids"])
    supported = ids if row["appended_assignment"] else []
    literal = any(parent[protein] == row["sequence"] for protein in supported)
    normalized = any(parent[protein] == row["normalized_sequence"] for protein in supported)
    mode = "AN+" if row["search"] == "augmented" else "AN-"
    flags = {
        "appended_assignment": bool(row["appended_assignment"]),
        "full_length_appended_literal": literal,
        "full_length_appended_normalized": normalized,
        "appended_subsequence": bool(supported) and not normalized,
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
    obs.update(search=mode, norm=row["normalized_sequence"], protein_ids=ids, **flags)
    recoveries = [
        "full_length_literal"
        if parent[protein] == row["sequence"]
        else "full_length_normalized_only"
        if parent[protein] == row["normalized_sequence"]
        else "subsequence"
        for protein in supported
    ]
    assignment = {
        "observation_id": row["observation_id"],
        "norm": row["normalized_sequence"],
        "search": mode,
        "accepted": row["accepted"],
        "primary_protein": row["primary_protein"],
        "mapped_proteins": [value for value in ids if value != row["primary_protein"]],
        "appended_proteins": supported,
        "appended_recovery": recoveries,
    }
    return (obs, assignment)


def _pooled_population(source: Path, candidates: pd.DataFrame, output: Path) -> tuple[dict, dict]:
    parent = candidates.set_index("protein_id").sequence.to_dict()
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
                counts[obs["search"]] += 1
                item = census.setdefault(
                    obs["norm"],
                    {
                        "minus": 0,
                        "plus": 0,
                        "plus_reference": False,
                        "literals": set(),
                        **dict.fromkeys(population.FLAGS, False),
                    },
                )
                item["minus" if obs["search"] == "AN-" else "plus"] += 1
                item["plus_reference"] |= obs["search"] == "AN+" and not obs["appended_assignment"]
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
            "appended_assignment": row["appended_assignment"] and not row["plus_reference"],
            "accepted_psms_an_minus": row["minus"],
            "accepted_psms_an_plus": row["plus"],
            "literal_sequences": sorted(row["literals"]),
            "baseline_exact_status": "not_screened",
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
