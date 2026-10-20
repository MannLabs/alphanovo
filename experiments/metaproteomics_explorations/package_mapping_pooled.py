"""Annotate every accepted PSM and build its complete package-mapping graph."""

import csv
import importlib.metadata
import json
import math
import multiprocessing
import os
import sys
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils import peptides
from alphanovo.utils.entrapment import passes_percolator_probability
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import mapping_contract as runner
from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations.mapping_contract import ACCEPTANCE

MEMBERSHIP_SCHEMA = pa.schema(
    [("sample", pa.string()), ("norm", pa.string()), ("catalogue", pa.bool_()), ("appended", pa.bool_())]
)


QUERY_SCHEMA = pa.schema(list(MEMBERSHIP_SCHEMA)[1:])


def _physical_cpus(workers: int) -> list[int]:
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Pooled preparation performs large input reads and must run inside a Slurm allocation")
    allocated = sorted(os.sched_getaffinity(0))
    physical = {}
    for cpu in allocated:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = ((topology / "physical_package_id").read_text(), (topology / "core_id").read_text())
        physical.setdefault(key, cpu)
    if len(physical) < workers:
        raise ValueError(f"Requested {workers} per-run workers but only {len(physical)} physical CPUs are allocated")
    return sorted(physical.values())[:workers]


def _source_from_protein(protein: str) -> str | None:
    if not protein:
        raise ValueError("Accepted search row has no primary Protein")
    if protein.startswith("rev_"):
        return None
    return "appended" if protein.startswith("a|alphanovo") else "catalogue"


def _new_counts() -> dict[str, dict]:
    return {source: {"accepted": 0, "members": set()} for source in ("catalogue", "appended")}


def _assignment(arm: str, search_arm: str, counts: dict[str, dict]) -> dict:
    catalogue = counts["catalogue"]
    appended = counts["appended"]
    catalogue_members = catalogue["members"]
    appended_members = appended["members"]
    return {
        "arm": arm,
        "search_arm": search_arm,
        "basis_spectra": catalogue["accepted"],
        "appended_spectra": appended["accepted"],
        "accepted_spectra": catalogue["accepted"] + appended["accepted"],
        "basis_sequences": len(catalogue_members - appended_members),
        "appended_sequences": len(appended_members),
        "distinct_normalized_sequences": len(catalogue_members | appended_members),
    }


def _write_memberships(output: Path, runs: list[str], per_run: dict, cohort: dict) -> tuple[str, str]:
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

    files.write_rows(evidence_path, MEMBERSHIP_SCHEMA, evidence_rows())
    files.write_rows(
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


def _worker_init(counter: Synchronized, cpus: list[int]) -> None:
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    if index >= len(cpus):
        raise ValueError("More annotation workers started than pinned physical CPUs")
    os.sched_setaffinity(0, {cpus[index]})
    numba.set_num_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _accepted_rows(  # noqa: C901 -- validate independent accepted-spectrum fields
    path: Path, run: str, counts: dict, members: dict
) -> Iterator[dict]:
    """Translate a split pooled PSM stream into annotation rows."""
    csv.field_size_limit(sys.maxsize)
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        missing = (evidence.PSM_COLUMNS | {"Probability"}) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing annotation columns {sorted(missing)}")
        for line_number, row in enumerate(reader, 2):
            source = _source_from_protein(row["Protein"])
            if source is None:
                raise ValueError(f"{path}:{line_number}: split accepted PSM contains a decoy")
            if not passes_percolator_probability(row["Probability"]):
                raise ValueError(f"{path}:{line_number}: split PSM fails the probability threshold")
            spectrum = row["Spectrum"]
            parts = spectrum.rsplit(".", 3)
            if len(parts) != 4 or parts[0] != run:
                raise ValueError(f"{path}:{line_number}: Spectrum does not identify run {run}")
            scan, scan_again, charge = map(int, parts[1:])
            if scan <= 0 or scan != scan_again or charge != int(row["Charge"]) or charge <= 0:
                raise ValueError(f"{path}:{line_number}: scan/charge identity mismatch")
            if spectrum in seen:
                raise ValueError(f"{path}:{line_number}: duplicate accepted Spectrum")
            seen.add(spectrum)
            sequence = row["Peptide"]
            if not 7 <= len(sequence) <= 50 or len(sequence) != int(row["Peptide Length"]):
                raise ValueError(f"{path}:{line_number}: invalid peptide length")
            if set(sequence) - evidence.AA_UNITS.keys():
                raise ValueError(f"{path}:{line_number}: unsupported peptide residue")
            norm = peptides.normalize_peptide_sequence(sequence)
            counts[source]["accepted"] += 1
            members[source].add(norm)
            observed_mass = float(row["Calibrated Observed Mass"])
            calculated_mass = float(row["Calculated Peptide Mass"])
            precursor_mz = float(row["Observed M/Z"])
            retention = float(row["Retention"]) / 60
            values = {
                "observed_neutral_mass": observed_mass,
                "calculated_neutral_mass": calculated_mass,
                "precursor_mz": precursor_mz,
                "rt": retention,
            }
            if (
                any(not math.isfinite(value) or value <= 0 for value in (observed_mass, calculated_mass, precursor_mz))
                or not math.isfinite(retention)
                or retention < 0
            ):
                raise ValueError(f"{path}:{line_number}: nonphysical mass, m/z, or retention value")
            yield {
                "sample": run,
                "source": source,
                "search_arm": "uhgp90",
                "spectrum": spectrum,
                "native_scan": scan,
                "charge": charge,
                "sequence": sequence,
                "norm": norm,
                "_tmp_mods": row["Assigned Modifications"],
                **values,
                "protein_start": row["Protein Start"],
            }


def _annotate_run(job: dict) -> dict:  # noqa: C901, PLR0915 -- bounded annotation and complete population validation
    run = job["sample"]
    started = time.perf_counter()
    output_path = Path(job["evidence_dir"]) / f"{run}.parquet"
    sidecar_path = Path(job["evidence_dir"]) / f"{run}.json"
    with TemporaryDirectory(prefix="pooled-evidence-stage-") as temporary:
        partial = Path(temporary) / f"{run}.parquet"
        if output_path.exists() or sidecar_path.exists():
            raise FileExistsError(f"Refusing to replace pooled evidence for {run}")
        psm = job["psm"]
        mzml = job["mzml"]
        counts = {source: {"accepted": 0, "emitted": 0} for source in ("catalogue", "appended")}
        members = {source: set() for source in counts}
        translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
        batch = []
        emitted = 0
        last_progress = time.monotonic()
        coverage = Counter()
        with evidence.StrictIndexedMzML(mzml, use_index=True, read_schema=False, iterative=True) as reader:
            scans = evidence.native_index(reader)
            with pq.ParquetWriter(partial, evidence.SCHEMA, compression="zstd") as writer:

                def flush() -> None:
                    nonlocal emitted, last_progress
                    if not batch:
                        return
                    translated = list(evidence.translate_batch(batch, translator))
                    records, reads, peaks = evidence.annotate_batch(
                        translated, reader, scans, job["profile"]["fragment_types"]
                    )
                    writer.write_table(pa.Table.from_pylist(records, schema=evidence.SCHEMA))
                    emitted += len(records)
                    coverage["spectrum_reads"] += reads
                    coverage["peak_reads"] += peaks
                    for record in records:
                        counts[record["source"]]["emitted"] += 1
                    batch.clear()
                    now = time.monotonic()
                    if now - last_progress >= job["progress_seconds"]:
                        logger.info(
                            "{}: annotated {:,} accepted PSMs on CPU {}", run, emitted, sorted(os.sched_getaffinity(0))
                        )
                        last_progress = now

                for row in _accepted_rows(Path(psm), run, counts, members):
                    batch.append(row)
                    if len(batch) >= job["batch_size"]:
                        flush()
                flush()
        for source, source_counts in counts.items():
            expected = job["memberships"][source]
            if source_counts["accepted"] != expected["accepted"] or members[source] != set(expected["members"]):
                raise ValueError(f"Annotated pooled membership differs from the streamed census: {run}/{source}")
            if source_counts["emitted"] != source_counts["accepted"]:
                raise ValueError(f"Annotation lost accepted observations: {run}/{source}")
            source_counts.update(
                unique_normalized_peptides=len(members[source]),
            )
        files._publish(partial, output_path, exclusive=True)
        payload = {
            "schema": "anchor_mapping_evidence/v2",
            "scientific_model": "spectrum_constrained_mass_intervals/v1",
            "population": job["population"],
            "acceptance": ACCEPTANCE,
            "sample": run,
            "complete": True,
            "sampled": False,
            "profile": job["profile"],
            "counts": counts,
            "coverage": dict(coverage),
            "inputs": job["inputs"],
            "dependencies": job["dependencies"],
            "worker_cpus": sorted(os.sched_getaffinity(0)),
            "timing": {"elapsed_seconds": time.perf_counter() - started},
            "output": str(Path(output_path).resolve()),
        }
        try:
            runner.write_json(sidecar_path, payload)
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise
        logger.info("Completed pooled evidence {}: {:,} PSMs", run, emitted)
        return {
            "sample": run,
            "sidecar": str(Path(sidecar_path).resolve()),
            "evidence": payload["output"],
            "worker_cpus": payload["worker_cpus"],
        }


def _annotate_all(  # noqa: PLR0913 -- explicit evidence, chemistry and CPU allocation
    output: Path,
    runs: list[str],
    per_run: dict,
    population: dict,
    psm_directory: Path,
    mzml: dict[str, str],
    profile: dict,
    search_bindings: dict,
    workers: int,
    cpus: list[int],
    batch_size: int,
    progress_seconds: float,
    *,
    fragment_configuration: Path,
) -> list[dict]:
    evidence_dir = output / "evidence"
    evidence_dir.mkdir()
    dependencies: dict[str, object] = {
        name: importlib.metadata.version(name)
        for name in ("alphabase", "pyteomics", "numpy", "pandas", "pyarrow", "numba")
    }
    direct_url = importlib.metadata.distribution("alphabase").read_text("direct_url.json")
    dependencies["alphabase_direct_url"] = json.loads(direct_url) if direct_url else None
    dependencies["fragment_configuration"] = str(Path(fragment_configuration).resolve())
    jobs = []
    for run in runs:
        psm = str(Path(psm_directory / f"{run}.tsv").resolve())
        inputs = {
            "arm": "uhgp90",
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
                    source: {
                        "accepted": per_run[run][source]["accepted"],
                        "members": sorted(per_run[run][source]["members"]),
                    }
                    for source in ("catalogue", "appended")
                },
                "population": population,
                "profile": profile,
                "inputs": inputs,
                "dependencies": dependencies,
                "batch_size": batch_size,
                "progress_seconds": progress_seconds,
            }
        )
    context = multiprocessing.get_context("spawn")
    counter = context.Value("i", 0)
    results = []
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_init,
        initargs=(counter, cpus),
    ) as pool:
        futures = {pool.submit(_annotate_run, job): job["sample"] for job in jobs}
        try:
            for future in as_completed(futures):
                results.append(future.result())
                logger.info("Completed {}/{} per-run annotation workers", len(results), len(jobs))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    if {item["sample"] for item in results} != set(runs):
        raise ValueError("Annotation workers did not cover the complete cohort")
    worker_cpus = [tuple(item["worker_cpus"]) for item in results]
    if any(len(cpu) != 1 or cpu[0] not in cpus for cpu in worker_cpus):
        raise ValueError("Annotation workers were not pinned to allocated physical CPUs")
    return sorted(results, key=lambda item: item["sample"])


def _build_graph(  # noqa: PLR0913 -- explicit population and graph memory budget
    preparation: Path,
    results: list[dict],
    profile: dict,
    population: dict,
    progress_seconds: float,
    *,
    memory_gb: int,
) -> tuple[dict, dict, int, dict]:
    alphabet = Alphabet()
    with queries.GraphBuilder(preparation, memory_gb=memory_gb) as graph:
        for result in results:
            run = result["sample"]
            path = Path(result["evidence"])
            file_id = graph.add_file(result["evidence"])
            with pq.ParquetFile(path) as parquet:
                offset = 0
                for batch in parquet.iter_batches(batch_size=queries.BATCH_SIZE, columns=list(runner.EVIDENCE_FIELDS)):
                    rows = batch.to_pylist()
                    for row in rows:
                        runner.validate_evidence_row(row, run, profile)
                    graph.ingest(file_id, [(offset + index, row) for index, row in enumerate(rows)], alphabet)
                    offset += len(rows)
                if offset != parquet.metadata.num_rows:
                    raise ValueError(f"Evidence parquet was not completely consumed: {run}")
        result = graph.finish(queries._Progress(progress_seconds))
    measured = result["population"]
    if measured["owners"] != population["accepted_psms"] or measured["norms"] != population["peptide_count"]:
        raise ValueError("Prepared owner population differs from the dynamically measured pooled census")
    expected_sources = {"catalogue": population["catalogue_psms"], "appended": population["appended_psms"]}
    if {source: values["owners"] for source, values in measured["sources"].items()} != expected_sources:
        raise ValueError("Prepared source owner counts differ from the pooled census")
    return result["files"], measured, result["forms"], result["query_counts"]


def _run_memberships(per_run: dict) -> dict:
    return {
        run: {
            source: {
                "accepted": values["accepted"],
                "unique_normalized_peptides": len(values["members"]),
            }
            for source, values in sources.items()
        }
        for run, sources in per_run.items()
    }
