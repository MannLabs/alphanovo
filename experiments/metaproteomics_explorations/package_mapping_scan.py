"""Search prepared peptide sequences and unresolved residue groups in FASTAs.

Inputs are peptide searches and the configured reference FASTAs. Large FASTAs
are split into ranges of whole protein records, then read in bounded chunks.
Each protein chunk is checked against every searchable peptide. Output records
retain matching protein IDs and taxonomic IDs, together with the numbers of
protein chunks and peptide searches processed.
"""

import os
import queue
import time
from collections.abc import Iterator
from multiprocessing.queues import Queue
from pathlib import Path
from typing import BinaryIO

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from experiments.metaproteomics_explorations import mapping_contract
from experiments.metaproteomics_explorations.package_mapping_queries import (
    POLICY,
    QUERY_SCHEMA,
    SEQUENCE_MATCHING_RELATION,
)

REFERENCES = ("uniref100", "uhgp90", "human", "crap")
HIT_SCHEMA = pa.schema(
    [
        pa.field("query_id", pa.int64(), nullable=False),
        pa.field("protein_id", pa.string(), nullable=False),
        pa.field("record_id", pa.string(), nullable=False),
        pa.field("header", pa.string(), nullable=False),
        pa.field("taxid", pa.int64()),
    ]
)
QUERY_BATCH_SIZE_QUERIES = 65_536


def _check_query_budget(parquet: pq.ParquetFile, memory_bytes: int | None) -> None:
    if memory_bytes is None:
        return
    for group in range(parquet.num_row_groups):
        metadata = parquet.metadata.row_group(group)
        decoded = sum(metadata.column(column).total_uncompressed_size for column in range(metadata.num_columns))
        if 8 * decoded > memory_bytes:
            raise ValueError("Prepared query row group exceeds the scan index-construction memory budget")


def _query_batches(
    path: Path, *, kind: str | None = None, searchable_only: bool = False, memory_bytes: int | None = None
) -> Iterator[pa.RecordBatch]:
    previous = 0
    with pq.ParquetFile(path) as parquet:
        if not parquet.schema_arrow.equals(QUERY_SCHEMA):
            raise ValueError("Prepared queries must use the typed query schema")
        _check_query_budget(parquet, memory_bytes)
        for batch in parquet.iter_batches(batch_size=QUERY_BATCH_SIZE_QUERIES, use_threads=False):
            ids, kinds, values, searchable = (batch.column(name) for name in QUERY_SCHEMA.names)
            if not len(batch):
                continue
            if (
                ids.null_count
                or ids[0].as_py() <= previous
                or pc.any(pc.less_equal(ids.slice(1), ids.slice(0, len(ids) - 1))).as_py()
            ):
                raise ValueError("Prepared query IDs must be positive, unique and increasing")
            previous = ids[-1].as_py()
            invalid = pc.invert(pc.is_in(kinds, value_set=pa.array(["sequence", "bag"])))
            invalid = pc.or_(invalid, pc.equal(values, ""))
            invalid = pc.or_(invalid, pc.and_(pc.equal(kinds, "sequence"), pc.invert(searchable)))
            invalid = pc.or_(invalid, pc.or_(pc.is_null(values), pc.is_null(searchable)))
            invalid = pc.fill_null(invalid, fill_value=True)
            if pc.any(invalid).as_py():
                invalid_id = ids[pc.indices_nonzero(invalid)[0].as_py()].as_py()
                raise ValueError(f"Invalid prepared query {invalid_id}")
            selected = batch
            if kind is not None:
                selected = selected.filter(pc.equal(kinds, kind))
            if searchable_only:
                selected = selected.filter(selected.column("searchable"))
            yield selected


def query_rows(
    path: Path, *, kind: str | None = None, searchable_only: bool = False, memory_bytes: int | None = None
) -> Iterator[tuple]:
    """Read peptide searches in increasing query-ID order.

    Parameters
    ----------
    path : Path
        Prepared query Parquet file.
    kind : str or None
        Select literal sequences or unresolved residue groups; None reads both.
    searchable_only : bool
        Skip groups without enough resolved residues to search reliably.
    memory_bytes : int or None
        Memory limit for reading each file block.

    Yields
    ------
    tuple
        Query ID, search kind, sequence/pattern and whether it can be searched.
    """
    for batch in _query_batches(path, kind=kind, searchable_only=searchable_only, memory_bytes=memory_bytes):
        yield from zip(*(batch.column(name).to_pylist() for name in QUERY_SCHEMA.names), strict=True)


def _query_rows(
    path: Path, *, progress_seconds: float = 60.0, memory_bytes: int | None = None, bounds: dict | None = None
) -> dict:
    counts = dict.fromkeys(("total", "searchable", "unsearchable", "sequence", "bag"), 0)
    started = last_progress = time.monotonic()
    for batch in _query_batches(path, memory_bytes=memory_bytes):
        kinds, values, searchable = (batch.column(name) for name in QUERY_SCHEMA.names[1:])
        counts["total"] += len(batch)
        searchable_count = pc.sum(pc.cast(searchable, pa.int64())).as_py()
        counts["searchable"] += searchable_count
        counts["unsearchable"] += len(batch) - searchable_count
        for kind in ("sequence", "bag"):
            counts[kind] += pc.sum(pc.cast(pc.equal(kinds, kind), pa.int64())).as_py()
        if bounds is not None:
            lengths = pc.utf8_length(values)
            for kind in ("sequence", "bag"):
                selected_lengths = pc.filter(lengths, pc.and_(pc.equal(kinds, kind), searchable))
                bounds[f"{kind}_characters"] += pc.sum(selected_lengths).as_py() or 0
                bounds[f"{kind}_max_length"] = max(bounds[f"{kind}_max_length"], pc.max(selected_lengths).as_py() or 0)
        now = time.monotonic()
        if now - last_progress >= progress_seconds:
            logger.info(
                "package scan stage=checking_queries queries={} elapsed={:.1f}s rate={:.0f}queries/s",
                counts["total"],
                now - started,
                counts["total"] / max(now - started, 1e-9),
            )
            last_progress = now
    return {"counts": counts}


def query_coverage(path: Path) -> dict:
    """Count prepared sequence and residue-group searches.

    Parameters
    ----------
    path : Path
        Prepared query Parquet file.

    Returns
    -------
    dict
        Counts of sequence/group queries and searchable/unsearchable queries.
    """
    return _query_rows(path)


def _seek_partition_line(handle: BinaryIO, start: int, line_limit: int) -> None:
    if not start:
        return
    handle.seek(start - 1)
    while line := handle.readline(line_limit):
        if line.endswith(b"\n"):
            return


def _bounded_fasta_partition(
    path: Path, partition: int, partitions: int, *, residue_limit: int, header_limit: int
) -> Iterator[tuple[str, str]]:
    """Read a protein-file range, rejecting records that exceed the memory limit."""
    size = path.stat().st_size
    start, end = size * partition // partitions, size * (partition + 1) // partitions
    if start == end:
        return
    line_limit = max(residue_limit + 2, header_limit + 3)
    with path.open("rb") as handle:
        _seek_partition_line(handle, start, line_limit)
        header = None
        sequence = bytearray()
        while header is not None or handle.tell() < end:
            offset = handle.tell()
            line = handle.readline(line_limit + 1)
            if len(line) > line_limit:
                raise ValueError(f"Oversized FASTA record or header exceeds scan memory plan: {path}:{offset}")
            if not line or line.startswith(b">"):
                if header is not None:
                    record = header, sequence.decode("utf-8")
                    sequence = bytearray()
                    yield record
                    del record
                if not line or offset >= end:
                    return
                if len(line) - 1 > header_limit:
                    raise ValueError(f"Oversized FASTA header exceeds scan memory plan: {path}:{offset}")
                header = line[1:].decode("utf-8").rstrip("\r\n")
            elif header is not None:
                value = line.strip()
                if len(sequence) + len(value) > residue_limit:
                    raise ValueError(f"Oversized protein exceeds scan memory plan: {path} / {header}")
                sequence.extend(value)


def _chunks(  # noqa: PLR0913 -- explicit reference, partition and working-memory bounds
    path: Path, reference: str, partition: int, partitions: int, limit: int, *, memory_plan: dict
) -> Iterator:
    fasta, headers = {}, {}
    residues = charged = 0
    records = _bounded_fasta_partition(
        path,
        partition,
        partitions,
        residue_limit=memory_plan["max_record_residues"],
        header_limit=memory_plan["max_header_bytes"],
    )
    for ordinal, (header, sequence) in enumerate(records):
        if not header.split():
            raise ValueError(f"Empty FASTA identifier in {path}, partition {partition}, record {ordinal}")
        charge = (len(sequence) + 1) * memory_plan["bytes_per_residue"] + 16 * len(header.encode("utf-8")) + 1024
        if charge > memory_plan["chunk_bytes"]:
            raise ValueError(f"Oversized protein/header exceeds scan memory plan: {path} / {header}")
        if fasta and (residues + len(sequence) > limit or charged + charge > memory_plan["chunk_bytes"]):
            yield fasta, headers, residues
            fasta, headers, residues, charged = {}, {}, 0, 0
        record_id = f"{reference}/{partition}/{ordinal}"
        fasta[record_id], headers[record_id] = sequence, header
        residues += len(sequence)
        charged += charge
        if residues >= limit:
            yield fasta, headers, residues
            fasta, headers, residues, charged = {}, {}, 0, 0
    if fasta:
        yield fasta, headers, residues


def _topology(workers: int) -> dict:
    allowed = sorted(os.sched_getaffinity(0))
    if workers > len(allowed):
        raise ValueError(f"Requested {workers} workers but affinity allows only {len(allowed)} logical CPUs")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and workers > int(allocation):
        raise ValueError(f"Requested {workers} workers exceeds SLURM_CPUS_PER_TASK={allocation}")
    topology = []
    for cpu in allowed:
        entry: dict[str, int | str | None] = {"cpu": cpu}
        for label, filename in (
            ("package", "physical_package_id"),
            ("core", "core_id"),
            ("thread_siblings", "thread_siblings_list"),
        ):
            path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/{filename}")
            entry[label] = path.read_text().strip() if path.exists() else None
        topology.append(entry)
    cores = {}
    for entry in topology:
        key = (entry["package"], entry["core"]) if entry["core"] is not None else (None, entry["cpu"])
        entry["smt_rank_in_allocation"] = cores.get(key, 0)
        cores[key] = entry["smt_rank_in_allocation"] + 1
    placement = sorted(topology, key=lambda entry: (entry["smt_rank_in_allocation"], entry["cpu"]))[:workers]
    return {
        "allowed_logical_cpus": allowed,
        "topology": topology,
        "worker_cpus": [entry["cpu"] for entry in placement],
        "workers": workers,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": allocation,
    }


def _paths(output: Path, reference: str, partition: int) -> tuple[Path, Path]:
    directory = output / "parts" / reference
    return directory / f"{partition:06d}.parquet", directory / f"{partition:06d}.complete.json"


def _completed(output: Path, partition_counts: dict[str, int], searchable: int) -> dict:
    completed = {}
    for path in sorted((output / "parts").glob("**/*.complete.json")):
        record = mapping_contract.read_json(path)
        if (
            record.get("schema") != "package_mapping_partition"
            or record.get("complete") is not True
            or record.get("queries_consumed") is not True
        ):
            raise ValueError(f"Incompatible or incomplete partition completion: {path}")
        shard = record["shard"]
        key = (shard["reference"], shard["partition"])
        if key[0] not in REFERENCES or not isinstance(key[1], int) or not 0 <= key[1] < partition_counts[key[0]]:
            raise ValueError(f"Completion outside the reference partition grid: {path}")
        expected, expected_marker = _paths(output, *key)
        if path != expected_marker or key in completed or shard.get("queries_consumed") is not True:
            raise ValueError(f"Invalid duplicate or misplaced partition completion: {path}")
        if shard["query_visits"] != shard["chunks"] * searchable:
            raise ValueError(f"Partition completion did not consume every searchable query: {path}")
        if Path(shard["output"]) != expected.resolve():
            raise ValueError(f"Partition output path changed: {path}")
        with pq.ParquetFile(expected) as parquet:
            if not parquet.schema_arrow.equals(HIT_SCHEMA) or parquet.metadata.num_rows != shard["hit_count"]:
                raise ValueError(f"Partition Parquet schema or row count changed: {expected}")
        completed[key] = shard
    return completed


def _log_progress(started: float, completed: dict, active: dict, expected: int, initial_residues: int) -> None:
    elapsed = time.monotonic() - started
    snapshots = [*completed.values(), *(value for key, value in active.items() if key not in completed)]
    residues = sum(value["residues"] for value in snapshots)
    hits = sum(value["hit_count"] for value in snapshots)
    references = ",".join(sorted({value["reference"] for value in active.values()})) or "none"
    idle_stage = "complete" if len(completed) == expected else "initializing"
    stages = ",".join(sorted({value["stage"] for value in active.values()})) or idle_stage
    logger.info(
        "package scan stage={} references={} partitions={}/{} records={} residues={} hits={} "
        "elapsed={:.1f}s rate={:.0f}residues/s",
        stages,
        references,
        len(completed),
        expected,
        sum(value["records"] for value in snapshots),
        residues,
        hits,
        elapsed,
        max(0, residues - initial_residues) / max(elapsed, 1e-9),
    )


def _read_progress(progress: Queue, completed: dict, active: dict) -> None:
    while True:
        try:
            event = progress.get_nowait()
        except queue.Empty:
            return
        key = (event["reference"], event["partition"])
        if key not in completed:
            active[key] = event


def _bound_work(
    prepared: Path, partitions: int, chunk_residues: int, progress_seconds: float, *, memory_bytes: int
) -> tuple[dict, float]:
    prepared = Path(prepared).resolve()
    prepared = prepared / "PREPARATION.json" if prepared.is_dir() else prepared
    preparation = mapping_contract.read_json(prepared)
    if preparation["complete"] is not True:
        raise ValueError("Scan requires completed query preparation")
    query_path = Path(preparation["files"]["queries.parquet"])
    references = preparation["references"]
    for reference in REFERENCES:
        path = Path(references[reference])
        if path.suffix.lower() in {".gz", ".bz2", ".xz", ".zst"}:
            raise ValueError(f"Byte partition scanning requires an uncompressed FASTA: {path}")
    query_load_started = time.monotonic()
    bounds = dict.fromkeys(("sequence_characters", "sequence_max_length", "bag_characters", "bag_max_length"), 0)
    coverage = _query_rows(query_path, progress_seconds=progress_seconds, memory_bytes=memory_bytes, bounds=bounds)
    query_load_seconds = time.monotonic() - query_load_started
    if coverage["counts"] != preparation["query_counts"]:
        raise ValueError("Prepared query population counts changed")
    partition_counts = {
        reference: min(
            partitions, max(1, (Path(references[reference]).stat().st_size + chunk_residues - 1) // chunk_residues)
        )
        for reference in REFERENCES
    }
    return {
        "schema": "package_mapping_work",
        "scientific_model": SEQUENCE_MATCHING_RELATION,
        "policy": POLICY,
        "preparation": str(Path(prepared).resolve()),
        "queries": preparation["files"]["queries.parquet"],
        "references": references,
        "partitions": partitions,
        "chunk_residues": chunk_residues,
        "query_coverage": coverage,
        "query_bounds": bounds,
        "partition_counts": partition_counts,
    }, query_load_seconds


def _bind_plan(output: Path, work: dict) -> None:
    plan = output / "WORK.json"
    if plan.exists():
        if mapping_contract.read_json(plan) != work:
            raise ValueError("Existing scan work has incompatible scientific settings or configured paths")
    else:
        if any(path.name != ".scan.lock" for path in output.iterdir()):
            raise ValueError("Refusing to reuse scan outputs without a bound WORK.json")
        mapping_contract.write_json(plan, work)
