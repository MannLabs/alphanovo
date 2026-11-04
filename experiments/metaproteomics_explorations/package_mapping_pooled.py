"""Prepare reference searches from all accepted peptide-spectrum matches.

Inputs are accepted search reports and their original mzML acquisitions.
Identified peptides are matched back to their measured fragments to mark
resolved and unresolved residue order. The output keeps every accepted spectrum,
its peptide/modifications and the reference searches derived from it. Shared
searches are stored once while preserving links to all contributing spectra.
"""

import csv
import importlib.metadata
import json
import multiprocessing
import sys
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import batched
from pathlib import Path

import numba
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils import peptides
from experiments.metaproteomics_explorations import figure5_search_results as search_results
from experiments.metaproteomics_explorations import mapping_contract, relations
from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations.mapping_contract import ACCEPTANCE, SEARCH_REFERENCE

MEMBERSHIP_SCHEMA = pa.schema(
    [("sample", pa.string()), ("norm", pa.string()), ("catalogue", pa.bool_()), ("appended", pa.bool_())]
)


QUERY_SCHEMA = pa.schema(list(MEMBERSHIP_SCHEMA)[1:])


def source(row: dict) -> str | None:
    """Credit a PSM to the reference or to appended entries, as the report does.

    Parameters
    ----------
    row : dict
        FragPipe ``psm.tsv`` row with ``Protein`` and ``Mapped Proteins``.

    Returns
    -------
    str or None
        ``"appended"`` when every target protein is an appended entry,
        ``"catalogue"`` otherwise, or None for a decoy-only row.
    """
    if not row["Protein"]:
        raise ValueError("Accepted search row has no primary Protein")
    credit = search_results.sources(row)
    if credit["protein_ids"] == "[]":
        return None
    return "appended" if credit["appended_assignment"] else "catalogue"


def new_counts() -> dict[str, dict]:
    """Return empty accepted-spectrum counts and peptide sets per source.

    Returns
    -------
    dict
        ``catalogue`` and ``appended`` entries with ``accepted`` and ``members``.
    """
    return {name: {"accepted": 0, "members": set()} for name in ("catalogue", "appended")}


def assignment(search: str, search_reference: str, counts: dict[str, dict]) -> dict:
    """Summarize accepted spectra and distinct peptides per source.

    Parameters
    ----------
    search : str
        Search label, for example ``AN+``.
    search_reference : str
        Reference database of the search.
    counts : dict
        Counts from :func:`new_counts`.

    Returns
    -------
    dict
        Spectrum and distinct normalized-peptide counts per source.
    """
    catalogue = counts["catalogue"]
    appended = counts["appended"]
    catalogue_members = catalogue["members"]
    appended_members = appended["members"]
    return {
        "search": search,
        "search_reference": search_reference,
        "basis_spectra": catalogue["accepted"],
        "appended_spectra": appended["accepted"],
        "accepted_spectra": catalogue["accepted"] + appended["accepted"],
        "basis_sequences": len(catalogue_members - appended_members),
        "appended_sequences": len(appended_members),
        "distinct_normalized_sequences": len(catalogue_members | appended_members),
    }


def write_memberships(output: Path, runs: list[str], per_run: dict, cohort: dict) -> tuple[str, str]:
    """Write per-run and cohort peptide memberships.

    Parameters
    ----------
    output : Path
        Directory receiving ``evidence_by_run.parquet`` and ``queries.parquet``.
    runs : list of str
        Acquisitions in output order.
    per_run, cohort : dict
        Counts from :func:`new_counts` per run and for the cohort.

    Returns
    -------
    tuple[str, str]
        Paths of the per-run and cohort membership files.
    """
    evidence_path = output / "evidence_by_run.parquet"
    query_path = output / "queries.parquet"

    def evidence_rows() -> Iterator[dict]:
        for run in runs:
            members = per_run[run]
            for norm in sorted(members["catalogue"]["members"] | members["appended"]["members"]):
                yield {
                    "sample": run,
                    "norm": norm,
                    "catalogue": norm in members["catalogue"]["members"],
                    "appended": norm in members["appended"]["members"],
                }

    relations.write_rows(evidence_path, MEMBERSHIP_SCHEMA, evidence_rows())
    relations.write_rows(
        query_path,
        QUERY_SCHEMA,
        (
            {
                "norm": norm,
                "catalogue": norm in cohort["catalogue"]["members"],
                "appended": norm in cohort["appended"]["members"],
            }
            for norm in sorted(cohort["catalogue"]["members"] | cohort["appended"]["members"])
        ),
    )
    return str(Path(evidence_path).resolve()), str(Path(query_path).resolve())


def _worker_init() -> None:
    numba.set_num_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _accepted_rows(path: Path, run: str, counts: dict, members: dict) -> Iterator[dict]:
    """Read accepted identifications for one acquisition from its search report."""
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            row_source = source(row)
            sequence = row["Peptide"]
            norm = peptides.normalize_peptide_sequence(sequence)
            _, scan, _, charge = row["Spectrum"].rsplit(".", 3)
            counts[row_source]["accepted"] += 1
            members[row_source].add(norm)
            yield {
                "sample": run,
                "source": row_source,
                "search_reference": SEARCH_REFERENCE,
                "spectrum": row["Spectrum"],
                "native_scan": int(scan),
                "charge": int(charge),
                "sequence": sequence,
                "norm": norm,
                "_tmp_mods": row["Assigned Modifications"],
                "observed_neutral_mass": float(row["Calibrated Observed Mass"]),
                "calculated_neutral_mass": float(row["Calculated Peptide Mass"]),
                "precursor_mz": float(row["Observed M/Z"]),
                "rt": float(row["Retention"]) / 60,
                "protein_start": row["Protein Start"],
            }


def _annotate_psms(partial: Path, job: dict, counts: dict, members: dict) -> tuple[int, Counter]:
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MODIFICATIONS), 0.0001, {})
    emitted = 0
    last_progress = time.monotonic()
    coverage = Counter()
    with (
        evidence.StrictIndexedMzML(job["mzml"], use_index=True, read_schema=False, iterative=True) as reader,
        pq.ParquetWriter(partial, evidence.SPECTRUM_EVIDENCE_SCHEMA, compression="zstd") as writer,
    ):
        scans = evidence.native_index(reader)
        accepted = _accepted_rows(Path(job["psm"]), job["sample"], counts, members)
        for batch in batched(accepted, job["batch_size"], strict=False):
            translated = list(evidence.translate_batch(list(batch), translator))
            records, reads, peaks = evidence.annotate_batch(translated, reader, scans, job["fragment_types"])
            writer.write_table(pa.Table.from_pylist(records, schema=evidence.SPECTRUM_EVIDENCE_SCHEMA))
            emitted += len(records)
            coverage["spectrum_reads"] += reads
            coverage["peak_reads"] += peaks
            for record in records:
                counts[record["source"]]["emitted"] += 1
            now = time.monotonic()
            if now - last_progress >= job["progress_seconds"]:
                logger.info("{}: annotated {:,} accepted PSMs", job["sample"], emitted)
                last_progress = now
    return emitted, coverage


def _check_annotation_membership(job: dict, counts: dict, members: dict) -> None:
    for name, source_counts in counts.items():
        expected = job["memberships"][name]
        if source_counts["accepted"] != expected["accepted"] or members[name] != set(expected["members"]):
            raise ValueError(f"Annotated pooled membership differs from the streamed census: {job['sample']}/{name}")
        if source_counts["emitted"] != source_counts["accepted"]:
            raise ValueError(f"Annotation lost accepted observations: {job['sample']}/{name}")
        source_counts["unique_normalized_peptides"] = len(members[name])


def _annotate_run(job: dict) -> dict:
    run = job["sample"]
    started = time.perf_counter()
    output_path = Path(job["evidence_dir"]) / f"{run}.parquet"
    sidecar_path = Path(job["evidence_dir"]) / f"{run}.json"
    partial = output_path.with_name(f".{output_path.name}.partial")
    if output_path.exists() or sidecar_path.exists():
        raise FileExistsError(f"Refusing to replace pooled evidence for {run}")
    counts = {name: {"accepted": 0, "emitted": 0} for name in ("catalogue", "appended")}
    members = {name: set() for name in counts}
    emitted, coverage = _annotate_psms(partial, job, counts, members)
    _check_annotation_membership(job, counts, members)
    relations.publish(partial, output_path, exclusive=True)
    payload = {
        "schema": "anchor_mapping_evidence",
        "population": job["population"],
        "acceptance": ACCEPTANCE,
        "sample": run,
        "complete": True,
        "fragment_types": job["fragment_types"],
        "counts": counts,
        "coverage": dict(coverage),
        "inputs": job["inputs"],
        "dependencies": job["dependencies"],
        "timing": {"elapsed_seconds": time.perf_counter() - started},
        "output": str(Path(output_path).resolve()),
    }
    try:
        relations.write_json(sidecar_path, payload)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    logger.info("Completed pooled evidence {}: {:,} PSMs", run, emitted)
    return {"sample": run, "sidecar": str(Path(sidecar_path).resolve()), "evidence": payload["output"]}


def annotate_all(  # noqa: PLR0913 -- explicit evidence, fragment and worker settings
    output: Path,
    runs: list[str],
    per_run: dict,
    population: dict,
    psm_directory: Path,
    mzml: dict[str, str],
    fragment_types: list[str],
    search_bindings: dict,
    workers: int,
    batch_size: int,
    progress_seconds: float,
) -> list[dict]:
    """Annotate the accepted PSMs of every acquisition in parallel workers.

    Parameters
    ----------
    output : Path
        Directory receiving ``evidence/<run>.parquet`` and ``.json`` records.
    runs : list of str
        Acquisitions.
    per_run : dict
        Per-run counts from :func:`new_counts`, checked against the annotations.
    population : dict
        Population summary recorded with each run.
    psm_directory : Path
        Directory of per-run accepted ``<run>.tsv`` PSM tables.
    mzml : dict of str to str
        mzML path per acquisition.
    fragment_types : list of str
        AlphaBase fragment types annotated.
    search_bindings : dict
        Search workflow, parameter, completion and configuration paths.
    workers : int
        Worker processes, one acquisition each.
    batch_size : int
        PSMs annotated together.
    progress_seconds : float
        Interval between progress messages.

    Returns
    -------
    list of dict
        Evidence and record paths per acquisition, sorted by acquisition.
    """
    evidence_dir = output / "evidence"
    evidence_dir.mkdir()
    dependencies: dict[str, object] = {
        name: importlib.metadata.version(name)
        for name in ("alphabase", "pyteomics", "numpy", "pandas", "pyarrow", "numba")
    }
    direct_url = importlib.metadata.distribution("alphabase").read_text("direct_url.json")
    dependencies["alphabase_direct_url"] = json.loads(direct_url) if direct_url else None
    jobs = []
    for run in runs:
        psm = str(Path(psm_directory / f"{run}.tsv").resolve())
        inputs = {
            "search_reference": SEARCH_REFERENCE,
            "psm": psm,
            "mzml": mzml[run],
            "workflow": search_bindings["anplus_workflow"],
            "fragger_params": search_bindings["anplus_fragger_params"],
            "completion": search_bindings["anplus_completion"],
            "configuration": search_bindings["anplus_configuration"],
        }
        jobs.append(
            {
                "sample": run,
                "evidence_dir": str(evidence_dir),
                "psm": psm,
                "mzml": mzml[run],
                "memberships": {
                    name: {
                        "accepted": per_run[run][name]["accepted"],
                        "members": sorted(per_run[run][name]["members"]),
                    }
                    for name in ("catalogue", "appended")
                },
                "population": population,
                "fragment_types": fragment_types,
                "inputs": inputs,
                "dependencies": dependencies,
                "batch_size": batch_size,
                "progress_seconds": progress_seconds,
            }
        )
    results = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init
    ) as pool:
        futures = [pool.submit(_annotate_run, job) for job in jobs]
        try:
            for future in as_completed(futures):
                results.append(future.result())
                logger.info("Completed {}/{} per-run annotation workers", len(results), len(jobs))
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return sorted(results, key=lambda item: item["sample"])


def build_graph(
    preparation: Path, results: list[dict], population: dict, progress_seconds: float
) -> tuple[dict, dict, int, dict]:
    """Build the peptide query tables from the annotated evidence of every run.

    Parameters
    ----------
    preparation : Path
        Directory receiving the query tables.
    results : list of dict
        Evidence paths per acquisition from :func:`annotate_all`.
    population : dict
        Accepted-spectrum and peptide counts of the pooled census.
    progress_seconds : float
        Interval between progress messages.

    Returns
    -------
    tuple[dict, dict, int, dict]
        Table paths, measured spectrum population, distinct peptidoforms and
        query counts.
    """
    alphabet = Alphabet()
    with queries.PeptideQueryBuilder(preparation) as graph:
        for result in results:
            path = Path(result["evidence"])
            file_id = graph.add_file(result["evidence"])
            offset = 0
            for batch in relations.scan_batches(
                path, columns=list(mapping_contract.EVIDENCE_FIELDS), batch_size=queries.EVIDENCE_BATCH_SIZE_ROWS
            ):
                rows = batch.to_pylist()
                graph.ingest(file_id, [(offset + index, row) for index, row in enumerate(rows)], alphabet)
                offset += len(rows)
        result = graph.finish(queries.QueryPreparationProgress(progress_seconds))
    measured = result["population"]
    if measured["owners"] != population["accepted_psms"] or measured["norms"] != population["peptide_count"]:
        raise ValueError("Prepared owner population differs from the dynamically measured pooled census")
    expected_sources = {"catalogue": population["catalogue_psms"], "appended": population["appended_psms"]}
    if {name: values["owners"] for name, values in measured["sources"].items()} != expected_sources:
        raise ValueError("Prepared source owner counts differ from the pooled census")
    return result["files"], measured, result["forms"], result["query_counts"]


def run_memberships(per_run: dict) -> dict:
    """Summarize accepted spectra and distinct peptides per run and source.

    Parameters
    ----------
    per_run : dict
        Per-run counts from :func:`new_counts`.

    Returns
    -------
    dict
        Accepted spectra and distinct normalized peptides per run and source.
    """
    return {
        run: {
            name: {
                "accepted": values["accepted"],
                "unique_normalized_peptides": len(values["members"]),
            }
            for name, values in sources.items()
        }
        for run, sources in per_run.items()
    }
