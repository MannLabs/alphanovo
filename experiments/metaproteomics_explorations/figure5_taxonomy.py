"""Rebuild Figure 5 taxonomy from the accepted intact-peptide search population."""

import csv
import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from alphabase.peptide.fragment import get_charged_frag_types
from loguru import logger

from alphanovo.utils import peptides
from alphanovo.utils.entrapment import passes_percolator_probability
from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import mapping_contract as runner
from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations import package_mapping_figures as figure_data
from experiments.metaproteomics_explorations import package_mapping_pooled as pooled
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as reducer
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from experiments.metaproteomics_explorations.mapping_contract import ACCEPTANCE

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
OBSERVATION_COLUMNS = (
    "search_name",
    "spectrum",
    "run",
    "scan",
    "charge",
    "sequence",
    "normalized_sequence",
    "assigned_modifications",
    "calculated_mass",
    "observed_mass",
    "precursor_mz",
    "retention",
    "protein_start",
    "primary_protein",
    "accepted",
    "target",
    "primary_appended_assignment",
    "primary_reference_assignment",
    "primary_unresolved_assignment",
    "psm_raw",
)
FOOD_COLUMNS = (
    "food_group",
    "food_name",
    "species_taxid",
    "species",
    "catalogue_peptides",
    "appended_peptides",
    "total_peptides",
)
OUTPUTS = {
    "peptide_lca": "fig5_peptide_lca.parquet",
    "identifications_by_run": "fig5_identifications_by_run.parquet",
    "peptides_by_run": "peptides_by_run.parquet",
    "species_contributions": "fig5_species_contributions.csv",
    "species_contributions_by_run": "fig5_species_contributions_by_run.csv",
    "mapping_by_assignment": "mapping_by_assignment.csv",
    "food_counts": "food_counts.csv",
    "food_catalogue": "food_catalogue.csv",
}


def _root(run_root: Path, output: Path | None) -> Path:
    return (run_root / "taxonomy" if output is None else output).resolve()


def _reporting(run_root: Path) -> tuple[dict, dict, dict]:
    prepared_path = run_root / "PREPARED.json"
    prepared = runner.read_json(prepared_path)
    if prepared["status"] != "complete":
        raise ValueError("Figure 5 taxonomy requires completed frozen search preparation")
    completion_path = run_root / "reporting/summary/COMPLETE.json"
    completion = runner.read_json(completion_path)
    if completion["schema"] != "figure5_intact_results/v1" or completion["status"] != "complete":
        raise ValueError("Figure 5 taxonomy requires completed native search reporting")
    if completion["inputs"]["prepared"] != str(prepared_path):
        raise ValueError("Native reporting belongs to another search preparation")
    searches = [search for search in prepared["searches"] if search["name"] == "pooled_augmented"]
    if len(searches) != 1:
        raise ValueError("Figure 5 taxonomy requires exactly one pooled augmented search")
    return prepared, completion, searches[0]


def _raw_references(inputs: Path, prepared: dict, search: dict) -> tuple[dict, str]:
    identity = str(inputs)
    raw = runner.read_json(Path(identity))
    if (
        raw["schema"] != "figure5_raw_inputs/v1"
        or raw["status"] != "complete"
        or raw["execution"] != "fresh_raw_inputs"
        or raw["acceptance"] != ACCEPTANCE
        or prepared["raw_inputs"] != identity
        or prepared["execution"] != "fresh_raw_inputs"
    ):
        raise ValueError("Taxonomy requires the current complete raw-input and search preparation receipts")
    samples = [row["sample"] for row in raw["runs"]]
    if len(samples) != len(set(samples)) or set(search["run_stems"]) != set(samples):
        raise ValueError("Pooled taxonomy does not cover the complete raw acquisition cohort")
    acquisitions = {
        Path(record).stem: record for name, record in search["inputs"].items() if name.startswith("acquisition_")
    }
    if acquisitions != {row["sample"]: row["mzml"] for row in raw["runs"]}:
        raise ValueError("Prepared native acquisitions differ from the complete raw-input cohort")
    sources = raw["sources"]
    if search["native_parameters"] != sources["search.parameters"]:
        raise ValueError("Native taxonomy chemistry differs from its raw parameter input")
    references = {
        name: sources[key]
        for name, key in {
            "uniref100": "references.uniref100",
            "uhgp90": "references.microbial",
            "human": "references.human",
            "crap": "references.contaminant",
            "nodes": "taxonomy.nodes",
            "names": "taxonomy.names",
        }.items()
    }
    auxiliary = {"merged.dmp": sources["taxonomy.merged"], "delnodes.dmp": sources["taxonomy.deleted"]}
    components = [references[name] for name in ("uhgp90", "human", "crap")]
    return {
        "references": references,
        "auxiliary_taxonomy": auxiliary,
        "catalogue_binding": {
            "raw_inputs": identity,
            "catalogue": prepared["common_reference"],
            "components": components,
            "canonical_runs": sorted(samples),
            "semantics": "Complete raw target components bound to the fresh native reference preparation.",
        },
    }, identity


def _annotation_profile(settings: dict, output: Path) -> tuple[dict, dict]:
    fragment_types = get_charged_frag_types(
        ["a", "x", "b", "y", "c", "z", "b_NH3", "y_NH3", "b_H2O", "y_H2O", "c_lossH", "z_addH"], 2
    )
    configuration = output / "ANNOTATION.json"
    runner.write_json(
        configuration,
        {
            "schema": "anchor_annotation_configuration/v1",
            "fragment_types": fragment_types,
            "derivation": "Existing prediction-export annotation policy: full a/x/b/y/c/z and neutral-loss series, charges one and two.",
        },
    )
    effective = {key: value for key, value in settings.items() if key not in {"database_name", "num_threads"}}
    profile = evidence.make_profile(effective, fragment_types)
    runner.validate_profile(profile, runner.mass_profile())
    return profile, {"fragment_configuration": str(configuration)}


def _taxonomy_observation(row: dict, runs: set[str], mzml: dict) -> tuple[str, str, dict]:
    run, sequence = row["run"], row["sequence"]
    if run not in runs or row["accepted"] is not True or row["target"] is not True:
        raise ValueError("Pooled taxonomy contains an unaccepted, decoy or out-of-cohort observation")
    appended = row["primary_appended_assignment"]
    reference = row["primary_reference_assignment"]
    if row["primary_unresolved_assignment"] or not (appended or reference):
        raise ValueError(f"Unresolved primary ownership for {row['spectrum']} / {row['primary_protein']}")
    source = "appended" if appended else "catalogue"
    if pooled._source_from_protein(row["primary_protein"]) != source:
        raise ValueError("Primary protein and verified native source assignment disagree")
    norm = peptides.normalize_peptide_sequence(sequence)
    if norm != row["normalized_sequence"]:
        raise ValueError("Pooled observation normalization changed")
    spectrum = row["spectrum"]
    parts = spectrum.rsplit(".", 3)
    if (
        len(parts) != 4
        or parts[0] != run
        or int(parts[1]) != row["scan"]
        or int(parts[2]) != row["scan"]
        or int(parts[3]) != row["charge"]
    ):
        raise ValueError("Pooled spectrum/run/scan/charge identity changed")
    raw = json.loads(row["psm_raw"])
    if not passes_percolator_probability(raw["Probability"]):
        raise ValueError("Pooled taxonomy observation fails the accepted PSM probability threshold")
    values = {
        "Spectrum": spectrum,
        "Spectrum File": mzml[run],
        "Peptide": sequence,
        "Peptide Length": len(sequence),
        "Charge": row["charge"],
        "Protein": row["primary_protein"],
        "Assigned Modifications": row["assigned_modifications"],
        "Calibrated Observed Mass": row["observed_mass"],
        "Calculated Peptide Mass": row["calculated_mass"],
        "Observed M/Z": row["precursor_mz"],
        "Retention": row["retention"],
        "Protein Start": row["protein_start"],
        "Probability": raw["Probability"],
    }
    return source, norm, values


def _stream_observations(  # noqa: PLR0913 -- explicit cohort, source ownership and memory allocation
    record: str, runs: list[str], mzml: dict[str, str], output: Path, search_name: str, *, memory_bytes: int
) -> tuple[dict, dict]:
    output.mkdir()
    run_set = set(runs)
    per_run = {run: pooled._new_counts() for run in runs}
    cohort = pooled._new_counts()
    columns = sorted(evidence.PSM_COLUMNS | {"Probability"})
    census_schema = pa.schema([("run", pa.string()), ("spectrum", pa.string())])
    with TemporaryDirectory(prefix="taxonomy-spectrum-census-") as scratch:
        with ExitStack() as stack:
            census = stack.enter_context(pq.ParquetWriter(Path(scratch) / "spectrum_census.parquet", census_schema))
            writers = {}
            for run in runs:
                stream = stack.enter_context((Path(scratch) / f"{run}.tsv").open("x", newline=""))
                writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writers[run] = writer
            parquet = pq.ParquetFile(record)
            for batch in parquet.iter_batches(batch_size=8192, columns=list(OBSERVATION_COLUMNS)):
                census_rows = []
                for row in batch.to_pylist():
                    if row["search_name"] != search_name:
                        continue
                    source, norm, values = _taxonomy_observation(row, run_set, mzml)
                    run = row["run"]
                    census_rows.append({"run": run, "spectrum": row["spectrum"]})
                    writers[run].writerow(values)
                    for counts in (per_run[run], cohort):
                        counts[source]["accepted"] += 1
                        counts[source]["members"].add(norm)
                census.write_table(pa.Table.from_pylist(census_rows, schema=census_schema))
        census = files.read_table(
            Path(scratch) / "spectrum_census.parquet",
            memory_bytes=memory_bytes,
        )
        if len(census.group_by(census_schema.names).aggregate([])) != len(census):
            raise ValueError("Pooled taxonomy has duplicate accepted spectrum owners")
        for run in runs:
            files._publish(Path(scratch) / f"{run}.tsv", output / f"{run}.tsv", exclusive=True)
    return per_run, cohort


def _validate_cohort(record: str, cohort: dict, per_run: dict) -> None:
    expected = {}
    parquet = pq.ParquetFile(record)
    for batch in parquet.iter_batches(
        batch_size=8192,
        columns=[
            "normalized_sequence",
            "any_appended_primary",
            "any_reference_primary",
            "reference_only_primary",
            "unknown_primary",
            "runs",
        ],
    ):
        for row in batch.to_pylist():
            norm = row["normalized_sequence"]
            if norm in expected or row["unknown_primary"]:
                raise ValueError("Pooled cohort has duplicated or unresolved peptide ownership")
            if not row["reference_only_primary"] == (row["any_reference_primary"] and not row["any_appended_primary"]):
                raise ValueError("Pooled cohort reference-only assignment contradicts any-AN precedence")
            expected_runs = sorted(
                run
                for run, counts in per_run.items()
                if norm in counts["catalogue"]["members"] or norm in counts["appended"]["members"]
            )
            if sorted(json.loads(row["runs"])) != expected_runs:
                raise ValueError("Pooled cohort run memberships differ from the accepted observation census")
            expected[norm] = row["any_reference_primary"], row["any_appended_primary"]
    observed = {
        norm: (norm in cohort["catalogue"]["members"], norm in cohort["appended"]["members"])
        for norm in cohort["catalogue"]["members"] | cohort["appended"]["members"]
    }
    if expected != observed or not per_run:
        raise ValueError("Pooled peptide cohort differs from the complete accepted observation census")


def prepare(  # noqa: PLR0913 -- explicit bound inputs and allocation controls
    run_root: Path,
    output: Path | None = None,
    *,
    inputs: Path,
    memory_gb: int,
    workers: int = 48,
    batch_size: int = 256,
    progress_seconds: float = 60,
) -> dict:
    """Prepare complete package queries from fresh accepted PSMs and original peaks.

    Parameters
    ----------
    run_root, output : pathlib.Path
        Frozen relaunch root and optional taxonomy destination.
    inputs : pathlib.Path
        Current raw-input receipt binding the full reference and taxonomy files.
    workers, batch_size : int
        Allocated physical CPUs and maximum observations per annotation batch.
    memory_gb : int
        Memory budget for native query-graph sorting and joins.
    progress_seconds : float
        Logging heartbeat interval.

    Returns
    -------
    dict
        Complete package-query preparation binding the new reporting population.
    """
    if batch_size < 1:
        raise ValueError("Annotation batch_size must be positive")
    if memory_gb < 1:
        raise ValueError("memory_gb must be positive")
    started = time.perf_counter()
    cpus = pooled._physical_cpus(workers)
    output = _root(run_root, output)
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "prepare.log")
    preparation_directory = output / "preparation"
    preparation_directory.mkdir()
    search_preparation, reporting, search = _reporting(run_root)
    template, input_identity = _raw_references(inputs, search_preparation, search)
    runs = search["run_stems"]
    if len(runs) != len(set(runs)) or len(runs) != search["runs"]:
        raise ValueError("Pooled search run census is invalid")
    mzml = {Path(record).stem: record for name, record in search["inputs"].items() if name.startswith("acquisition_")}
    if set(mzml) != set(runs):
        raise ValueError("Frozen raw acquisitions do not cover the pooled cohort exactly")

    parameters = Path(search["native_parameters"])
    settings = evidence.read_settings(parameters)
    evidence._validate_effective_settings(settings, parameters)
    profile, annotation_binding = _annotation_profile(settings, output)
    per_run, cohort = _stream_observations(
        reporting["outputs"]["pooled_observations"],
        runs,
        mzml,
        output / "accepted_by_run",
        search["name"],
        memory_bytes=memory_gb * 1024**3,
    )
    _validate_cohort(reporting["outputs"]["pooled_cohort"], cohort, per_run)
    assignment = pooled._assignment("AN+", "uhgp90", cohort)
    population = {
        "kind": "anplus_identifications",
        "search_arm": "uhgp90",
        "peptide_count": assignment["distinct_normalized_sequences"],
        "accepted_psms": assignment["accepted_spectra"],
        "catalogue_psms": assignment["basis_spectra"],
        "appended_psms": assignment["appended_spectra"],
    }
    membership_identity, query_identity = pooled._write_memberships(output, runs, per_run, cohort)
    reporting_identity = str(run_root / "reporting/summary/COMPLETE.json")
    search_bindings = {
        "anplus_workflow": search["inputs"]["fragpipe_workflow"],
        "anplus_fragger_params": search["native_parameters"],
        "anplus_completion": reporting["inputs"]["search_reports"]["pooled_augmented"],
        "anplus_configuration": search["config"],
        "effective_settings": profile["search_settings"],
        "annotation": annotation_binding,
    }
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    results = pooled._annotate_all(
        output,
        runs,
        per_run,
        population,
        output / "accepted_by_run",
        mzml,
        profile,
        search_bindings,
        workers,
        cpus,
        batch_size,
        progress_seconds,
        fragment_configuration=Path(annotation_binding["fragment_configuration"]),
    )
    graph_files, prepared_population, forms, query_counts = pooled._build_graph(
        preparation_directory,
        results,
        profile,
        population,
        progress_seconds,
        memory_gb=memory_gb,
    )

    inputs_path = output / "INPUTS.json"
    runner.write_json(
        inputs_path,
        {
            "schema": "figure5_intact_taxonomy_inputs/v1",
            "scientific_model": queries.MODEL,
            "acceptance": ACCEPTANCE,
            "population": population,
            "queries": query_identity,
            "evidence": membership_identity,
            "native_results": reporting_identity,
            "prepared_searches": str(run_root / "PREPARED.json"),
            "raw_inputs": input_identity,
            "pooled_cohort": reporting["outputs"]["pooled_cohort"],
            "pooled_observations": reporting["outputs"]["pooled_observations"],
            "run_memberships": pooled._run_memberships(per_run),
            "run_evidence": {
                item["sample"]: {"evidence": item["evidence"], "sidecar": item["sidecar"]} for item in results
            },
            "raw_acquisitions": mzml,
            "search_settings": search_bindings,
            "membership_semantics": "Verified intact native primary ownership; any appended-primary observation takes normalized-peptide precedence within AN+.",
        },
    )
    manifest = {
        "schema": "package_mapping_preparation/v1",
        "complete": True,
        "scientific_model": queries.MODEL,
        "acceptance": ACCEPTANCE,
        "policy": queries.POLICY,
        "files": graph_files,
        "input_preparation": str(inputs_path),
        "cohort_input_manifest": str(inputs_path),
        "references": template["references"],
        "auxiliary_taxonomy": template["auxiliary_taxonomy"],
        "catalogue_binding": template["catalogue_binding"],
        "population": prepared_population,
        "query_counts": query_counts,
        "forms": forms,
        "elapsed_seconds": time.perf_counter() - started,
    }
    runner.write_json(preparation_directory / "PREPARATION.json", manifest)
    logger.info(
        "Prepared {} accepted observations and {} normalized peptides",
        population["accepted_psms"],
        population["peptide_count"],
    )
    return manifest


def _prepared(output: Path) -> None:
    preparation = runner.read_json(output / "preparation/PREPARATION.json")
    if (
        preparation["complete"] is not True
        or preparation["scientific_model"] != queries.MODEL
        or preparation["policy"] != queries.POLICY
        or preparation["acceptance"] != ACCEPTANCE
    ):
        raise ValueError("Taxonomy query preparation is incomplete or uses different scientific definitions")


def map_queries(  # noqa: PLR0913 -- explicit stage destination and exhaustive scan resource controls
    run_root: Path,
    output: Path | None = None,
    *,
    workers: int = 32,
    memory_gb: int,
    partitions: int = 2560,
    chunk_residues: int = 67108864,
    progress_seconds: float = 60,
) -> dict:
    """Map every prepared query across all declared reference records.

    Parameters
    ----------
    run_root : Path
        Completed native search generation.
    output : Path or None, optional
        Taxonomy directory; defaults to the generation's taxonomy directory.
    workers : int, default 32
        Requested CPU-pinned workers, rejected if the memory plan cannot fit.
    memory_gb : int
        Required total scan allocation in GiB, including shared index ownership
        and worker reference/matcher/output buffers.
    partitions : int, default 2560
        Maximum whole-record byte partitions per reference.
    chunk_residues : int, default 67108864
        Requested residue target, reduced by the resolved memory allowance.
    progress_seconds : float, default 60
        Minimum progress-report interval.

    Returns
    -------
    dict
        Complete all-reference scan receipt, including its resolved memory plan.
    """
    output = _root(run_root, output)
    _prepared(output)

    result = shared.scan(
        output / "preparation",
        output / "scan",
        workers,
        memory_gb,
        partitions=partitions,
        chunk_residues=chunk_residues,
        progress_seconds=progress_seconds,
    )
    if result["complete"] is not True:
        raise ValueError("Fresh taxonomy scan did not cover every declared query/reference partition")
    return result


def _food_counts(data: Path, food_catalogue: Path) -> dict:
    catalogue = runner.read_json(food_catalogue)
    if catalogue["schema"] != "figure5_food_catalogue/v1":
        raise ValueError("Food association requires the frozen reviewed Figure 5 catalogue")
    selection_identity = catalogue["inputs"]["reviewed_selection"]
    ontology_paths = [source["path"] for source in catalogue["sources"]]
    selection = pd.read_csv(selection_identity)
    frozen_identity = catalogue["outputs"]["food_catalogue.csv"]
    frozen = pd.read_csv(frozen_identity)
    keys = ["species_taxid", "food_name", "food_group", "evidence_term"]
    if (
        selection[keys]
        .sort_values("species_taxid")
        .reset_index(drop=True)
        .equals(frozen[keys].sort_values("species_taxid").reset_index(drop=True))
        is False
    ):
        raise ValueError("Frozen food catalogue differs from its reviewed selection")
    species = pd.read_csv(data / "fig5_species_contributions.csv")
    if species["species_taxid"].duplicated().any() or frozen["species_taxid"].duplicated().any():
        raise ValueError("Food counts require one species row per exact reviewed taxid")
    counts = frozen[["food_group", "food_name", "species_taxid", "species"]].merge(
        species[["species_taxid", "species", "catalogue_peptides", "appended_peptides", "total_peptides"]],
        on="species_taxid",
        how="left",
        validate="1:1",
        suffixes=("", "_current"),
    )
    observed = counts["species_current"].notna()
    if not counts.loc[observed, "species"].equals(counts.loc[observed, "species_current"]):
        raise ValueError("Current taxonomy name differs from the frozen food catalogue")
    for name in ("catalogue_peptides", "appended_peptides", "total_peptides"):
        counts[name] = counts[name].fillna(0).astype("int64")
    if not counts["total_peptides"].eq(counts["catalogue_peptides"] + counts["appended_peptides"]).all():
        raise ValueError("Food peptide counts violate disjoint any-AN precedence")
    counts[list(FOOD_COLUMNS)].to_csv(data / "food_counts.csv", index=False)
    shutil.copyfile(frozen_identity, data / "food_catalogue.csv")
    return {
        "catalogue": str(food_catalogue),
        "reviewed_selection": selection_identity,
        "food_catalogue": frozen_identity,
        "ontology": ontology_paths,
        "semantics": "Exact frozen reviewed species selection; fresh species-resolved normalized peptide counts with any appended-primary precedence.",
    }


def reduce(  # noqa: PLR0913 -- explicit analysis and spill resource controls
    run_root: Path,
    output: Path | None = None,
    *,
    scratch_root: Path,
    threads: int = 32,
    memory_gb: int = 192,
    progress_seconds: float = 60,
    food_catalogue: Path,
) -> dict:
    """Reduce all hits to fresh LCA and publish renderer-compatible taxonomy data.

    Parameters
    ----------
    run_root, output : pathlib.Path
        Frozen relaunch root and optional taxonomy destination.
    scratch_root : pathlib.Path
        Allocated temporary storage for bounded reduction scratch data.
    threads, memory_gb : int
        Reduction CPU count and bounded external-sort memory; taxonomy needs extra RAM.
    progress_seconds : float
        Logging heartbeat interval.
    food_catalogue : pathlib.Path
        Frozen finite reviewed FoodOn catalogue provenance manifest.

    Returns
    -------
    dict
        Completed scientific outputs binding fresh reporting, full scan and taxonomy.
    """
    output = _root(run_root, output)
    _prepared(output)

    configure_logging(output / "reduce.log")
    reducer.reduce(
        output / "preparation",
        output / "scan",
        output / "reduction",
        scratch_root=scratch_root,
        threads=threads,
        memory_gb=memory_gb,
        progress_seconds=progress_seconds,
    )
    data = output / "data"
    figure_data.build_figure_data(output / "preparation", output / "reduction", data)
    local = pd.read_parquet(data / "peptides_by_run.parquet", columns=["sample", "norm", "catalogue", "appended"])
    local.to_parquet(data / "fig5_identifications_by_run.parquet", index=False)
    food = _food_counts(data, food_catalogue)
    record = {
        "schema": "figure5_intact_taxonomy/v1",
        "status": "complete",
        "scientific_model": queries.MODEL,
        "acceptance": ACCEPTANCE,
        "policy": queries.POLICY,
        "complete": True,
        "execution_complete": True,
        "inputs": {
            "prepared": str(run_root / "PREPARED.json"),
            "native_results": str(run_root / "reporting/summary/COMPLETE.json"),
            "preparation": str(output / "preparation/PREPARATION.json"),
            "scan": str(output / "scan/SCAN.json"),
            "reduction": str(output / "reduction/REDUCTION.json"),
            "data": str(data / "DATA.json"),
            "food": food,
        },
        "outputs": {label: str(data / name) for label, name in OUTPUTS.items()},
    }
    runner.write_json(output / "COMPLETE.json", record)
    return record


@app.command("prepare")
def prepare_command(  # noqa: PLR0913 -- explicit CLI inputs and allocation controls
    run_root: Path = typer.Option(..., exists=True),
    output: Path | None = None,
    inputs: Path = typer.Option(..., exists=True, dir_okay=False),
    memory_gb: int = typer.Option(..., min=1),
    workers: int = 48,
    batch_size: int = 256,
    progress_seconds: float = 60,
) -> None:
    """Prepare fresh accepted-spectrum queries inside a Slurm allocation."""
    prepare(
        run_root,
        output,
        inputs=inputs,
        memory_gb=memory_gb,
        workers=workers,
        batch_size=batch_size,
        progress_seconds=progress_seconds,
    )


@app.command("map")
def map_command(  # noqa: PLR0913 -- explicit CLI destination and exhaustive scan resource controls
    run_root: Path = typer.Option(..., exists=True),
    output: Path | None = None,
    workers: int = 32,
    memory_gb: int = typer.Option(..., min=1),
    partitions: int = 2560,
    chunk_residues: int = 67108864,
    progress_seconds: float = 60,
) -> None:
    """Scan every prepared query across every full reference record without a hit cap."""
    map_queries(
        run_root,
        output,
        workers=workers,
        memory_gb=memory_gb,
        partitions=partitions,
        chunk_residues=chunk_residues,
        progress_seconds=progress_seconds,
    )


@app.command("reduce")
def reduce_command(  # noqa: PLR0913 -- explicit CLI inputs and allocation controls
    run_root: Path = typer.Option(..., exists=True),
    output: Path | None = None,
    scratch_root: Path = typer.Option(...),
    threads: int = 32,
    memory_gb: int = 192,
    progress_seconds: float = 60,
    food_catalogue: Path = typer.Option(..., exists=True, dir_okay=False),
) -> None:
    """Publish fresh complete LCA, source contributions and frozen-catalogue food counts."""
    reduce(
        run_root,
        output,
        scratch_root=scratch_root,
        threads=threads,
        memory_gb=memory_gb,
        progress_seconds=progress_seconds,
        food_catalogue=food_catalogue,
    )


if __name__ == "__main__":
    app()
