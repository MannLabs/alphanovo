"""Select predicted peptides missing from the supplied protein references.

Prediction CSVs supply peptide sequences, modifications and ambiguity bags: an
unresolved interval with known residue counts but unknown order. The shared
``extend_fasta`` filters check exact I/L-equivalent sequences, bags and configured
mass-equivalent replacements. A match from any discovery prediction excludes the
peptide. Held-out predictions do not affect discovery selection.

Outputs are the retained peptide FASTAs, retention tables and filter counts.
A separate helper builds the Python reference mass index after identification;
that index supports the later comparison with measured spectra."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from loguru import logger

from alphanovo.cli import dda_search, extend_fasta
from experiments.metaproteomics_explorations import reinjection_index as indexes
from experiments.metaproteomics_explorations.figure5_inputs import PREDICTION_COLUMNS, read_json, write_json
from experiments.metaproteomics_explorations.reinjection_screen_workflow import settings as workflow_settings
from experiments.metaproteomics_explorations.validation import require


def _reference_part(task: tuple) -> int:
    partitioning, shard, root, settings, memory_bytes = task
    stage = root / "partitions" / str(shard)
    stage.mkdir(parents=True)
    indexes.build_partition(partitioning, shard, stage / "reference.json", settings, memory_bytes=memory_bytes)
    return shard


def prepare_reference(config: dict) -> Path:
    """Digest the search reference and index its peptide masses for spectrum checks.

    Parameters
    ----------
    config : dict
        Analysis directory, configured digestion settings and available CPUs/memory.

    Returns
    -------
    Path
        JSON file listing the reference peptide indexes and search settings."""
    root = Path(config["output_root"]) / "validation" / "reference"
    root.mkdir(parents=True, exist_ok=False)
    workflow = dda_search._workflow_fields(Path(config["search"]["workflow"]))[1]
    settings = workflow_settings({"settings": {"workflow": workflow}})
    prepared = read_json(Path(config["output_root"]) / "PREPARED.json")
    common = Path(prepared["common_reference"])

    indexes.prepare_partitions(common, root, config["resources"]["reference_partitions"])
    partitioning = root / "PARTITIONS.json"
    workers = min(config["resources"]["workers"], config["resources"]["reference_partitions"])
    # Reserve the remaining stage memory for Python digestion and worker runtimes.
    memory_bytes = config["resources"]["memory_gb"] * 1024**3 // (2 * workers)
    tasks = [
        (partitioning, shard, root, settings, memory_bytes)
        for shard in range(config["resources"]["reference_partitions"])
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for shard in pool.map(_reference_part, tasks, chunksize=1):
            logger.info("Completed reference partition {}", shard)
    return indexes.merge_partitions(partitioning, root, settings)


def population_candidates(
    runs: list[dict],
    predictions: dict[str, Path],
    selected: set[str],
    fasta: dict[str, str],
    options: extend_fasta.FilterOptions,
) -> tuple[pd.DataFrame, extend_fasta.FilterStats]:
    """Filter one discovery set and retain peptide spellings and prediction counts.

    Parameters
    ----------
    runs : list of dict
        Acquisition records pointing to prediction tables.
    predictions : dict of str to Path
        Prediction CSV for each acquisition, including every observed ambiguity bag.
    selected : set of str
        Acquisitions used to build this discovery set.
    fasta : dict of str to str
        Reference protein sequences indexed by accession.
    options : FilterOptions
        Exact, ambiguity-bag and mass-equivalent filtering settings.

    Returns
    -------
    tuple of pandas.DataFrame and FilterStats
        One record per distinct I/L-normalized candidate peptide, its retention,
        observed spellings and prediction count, plus filter-stage counts."""
    known = {run["run"] for run in runs}
    require(len(known) == len(runs) and selected <= known, "Discovery contains unknown or repeated acquisitions")
    discovery = [run for run in runs if run["run"] in selected]
    result = extend_fasta.filter_novel_peptides([predictions[run["run"]] for run in discovery], fasta, options)
    columns = ["candidate_id", "normalized_sequence", "sequence"]
    frames = [pd.read_parquet(run["observations"], columns=columns) for run in discovery]
    if not frames:
        return pd.DataFrame(columns=[*columns, "literal_sequences", "retained", "observation_count"]), result.stats

    observations = pd.concat(frames, ignore_index=True)
    require(
        observations.groupby("candidate_id").normalized_sequence.nunique().le(1).all(),
        "Candidate ID combines distinct sequences",
    )
    candidates = observations.groupby(["candidate_id", "normalized_sequence"], as_index=False).agg(
        literal_sequences=("sequence", lambda values: json.dumps(sorted(set(values)))),
        observation_count=("sequence", "size"),
    )
    candidates["sequence"] = candidates.normalized_sequence
    candidates["retained"] = candidates.normalized_sequence.isin(result.novel_peptides)
    logger.info(
        "Shared FASTA screening: {} candidates from {} discovery predictions; {} retained",
        len(candidates),
        len(observations),
        int(candidates.retained.sum()),
    )

    return candidates, result.stats


def prepare_candidates(config: dict, inputs: dict) -> dict:
    """Write candidate FASTAs for pooled and technical-injection discovery sets.

    Parameters
    ----------
    config : dict
        Output paths, shared discovery filters and execution resources.
    inputs : dict
        Prediction table paths and discovery/held-out injection splits.

    Returns
    -------
    dict
        Target FASTA and retention-table paths for each discovery set."""
    root = Path(config["output_root"])
    options = extend_fasta.FilterOptions(**config["discovery"])
    fasta = extend_fasta.load_reference_fasta(
        [Path(config["references"][name]) for name in ("microbial", "human", "contaminant")]
    )
    technical = {run["run"] for run in inputs["runs"] if run["group"] == "Technical"}
    scopes = {
        "pooled": {run["run"] for run in inputs["runs"]},
        "all12": technical,
        **{fold: set(split["discovery"]) for fold, split in inputs["folds"].items()},
    }
    populations = {}
    counts = {}
    with TemporaryDirectory(prefix="discovery-", dir=config["scratch_root"]) as temporary:
        predictions = {}
        for run in inputs["runs"]:
            path = Path(temporary) / f"{run['run']}.csv"
            pd.read_parquet(run["observations"], columns=sorted(PREDICTION_COLUMNS)).to_csv(path, index=False)
            predictions[run["run"]] = path

        for scope, selected in scopes.items():
            stage = root / "candidates" / scope
            stage.mkdir(parents=True, exist_ok=False)
            retention, stats = population_candidates(inputs["runs"], predictions, selected, fasta, options)
            counts[scope] = asdict(stats)
            retention["protein_id"] = retention["candidate_id"].map(lambda value: f"a|alphanovo_{scope}_{value}")
            retention.to_parquet(stage / "retention.parquet", index=False)
            with (stage / "targets.faa").open("x") as handle:
                for row in retention.loc[retention["retained"]].itertuples():
                    handle.write(f">{row.protein_id}\n{row.sequence}\n")
            populations[scope] = {
                name: str(stage / filename)
                for name, filename in (
                    ("targets", "targets.faa"),
                    ("retention", "retention.parquet"),
                )
            }
    del fasta

    for scope, selected in scopes.items():
        write_json(
            root / "candidates" / scope / "COMPLETE.json",
            {
                "status": "complete",
                "scope": scope,
                "runs": sorted(selected),
                "outputs": populations[scope],
                "discovery": asdict(options),
                "filter_counts": counts[scope],
            },
        )
    write_json(
        root / "candidates" / "COMPLETE.json",
        {
            "status": "complete",
            "populations": populations,
            "discovery": asdict(options),
        },
    )

    return populations
