"""Run one isolated forkserver pool without inheriting the caller's native threads."""

import json
import multiprocessing
import os
import queue
import resource
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import suppress
from itertools import islice
from multiprocessing.queues import Queue
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import mapping_contract as runner
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from experiments.metaproteomics_explorations import package_mapping_shared_state as shared
from experiments.metaproteomics_explorations.isobaric_taxonomy import _uniref_taxid

app = typer.Typer(add_completion=False)
_WORK: dict
_PROGRESS: Queue


def _initialize(cpus: tuple[int, ...], counter: Synchronized, progress: Queue, work: dict) -> None:
    global _WORK, _PROGRESS
    with counter.get_lock():
        cpu = cpus[counter.value]
        counter.value += 1
    for task in Path("/proc/self/task").iterdir():
        with suppress(ProcessLookupError):
            os.sched_setaffinity(int(task.name), {cpu})
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _WORK, _PROGRESS = work, progress
    shared.indices()
    _WORK["shared_index"] = str(Path(Path(os.environ[shared.CONFIG_ENV]).parent / "INDEX.json").resolve())
    progress.cancel_join_thread()
    _require_worker_memory()


def _require_worker_memory() -> dict:
    memory = shared.process_memory(os.getpid())
    if 1024 * memory["private_kib"] > _WORK["memory_plan"]["worker_bytes"]:
        raise MemoryError("Shared scan worker exceeds its declared private working memory budget")
    return memory


def _match_chunk(
    reference: str, fasta: dict[str, str], headers: dict[str, str], state: dict, progress: Callable[[str], None]
) -> Iterator[dict]:
    indices = shared.indices()
    for record_id, sequence in fasta.items():
        fasta[record_id] = normalize_peptide_sequence(sequence)
    metadata = {}
    for kind, index in (("sequence", indices.sequence), ("bag", indices.bag)):
        if not index.query_count:
            continue
        progress(kind)
        for query_id, record_id in index.iter_hits(fasta, normalizer=str):
            if record_id not in metadata:
                header = headers[record_id]
                metadata[record_id] = (
                    header.split(maxsplit=1)[0],
                    _uniref_taxid(header) if reference == "uniref100" else None,
                )
            protein_id, taxid = metadata[record_id]
            state["hit_count"] += 1
            yield {
                "query_id": query_id,
                "protein_id": protein_id,
                "record_id": record_id,
                "header": headers[record_id],
                "taxid": taxid,
            }
        state["query_calls"] += 1
        state["query_visits"] += index.query_count
        progress(kind)


def _scan_partition(task: tuple[str, int]) -> dict:
    reference, partition = task
    started, cpu_started = time.monotonic(), time.process_time()
    source = _WORK["references"][reference]
    path = Path(source)
    partition_count = _WORK["partition_counts"][reference]
    destination, marker = scan_io._paths(Path(_WORK["output"]), reference, partition)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "reference": reference,
        "partition": partition,
        "stage": "reading",
        "records": 0,
        "residues": 0,
        "chunks": 0,
        "hit_count": 0,
        "query_calls": 0,
        "query_visits": 0,
        "pid": os.getpid(),
        "cpu": next(iter(os.sched_getaffinity(0))),
        "index_owner_pid": shared.indices().owner_pid,
    }
    last_progress = -float("inf")

    def progress(stage: str) -> None:
        nonlocal last_progress
        state["stage"] = stage
        _require_worker_memory()
        now = time.monotonic()
        if now - last_progress >= _WORK["progress_seconds"]:
            with suppress(queue.Full):
                _PROGRESS.put_nowait(dict(state))
            last_progress = now

    progress("reading")
    with TemporaryDirectory(prefix="package-shared-hit-partition-") as directory:
        temporary = Path(directory) / destination.name
        with pq.ParquetWriter(temporary, scan_io.HIT_SCHEMA, compression="zstd") as writer:
            rows, row_bytes = [], 0
            for fasta, headers, residues in scan_io._chunks(
                path,
                reference,
                partition,
                partition_count,
                _WORK["chunk_residues"],
                memory_plan=_WORK["memory_plan"],
            ):
                for row in _match_chunk(reference, fasta, headers, state, progress):
                    charge = 512 + 8 * sum(
                        len(row[name].encode("utf-8")) for name in ("protein_id", "record_id", "header")
                    )
                    if charge > _WORK["memory_plan"]["output_batch_bytes"]:
                        raise MemoryError("One mapping hit exceeds the declared output-batch memory budget")
                    if rows and (
                        row_bytes + charge > _WORK["memory_plan"]["output_batch_bytes"]
                        or len(rows) >= scan_io._ROW_BATCH
                    ):
                        writer.write_table(pa.Table.from_pylist(rows, schema=scan_io.HIT_SCHEMA))
                        rows.clear()
                        row_bytes = 0
                        _require_worker_memory()
                    rows.append(row)
                    row_bytes += charge
                state["records"] += len(fasta)
                state["residues"] += residues
                state["chunks"] += 1
                del fasta, headers
                progress("reading")
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=scan_io.HIT_SCHEMA))
        if state["query_visits"] != state["chunks"] * _WORK["query_coverage"]["counts"]["searchable"]:
            raise RuntimeError("Shared indices did not cover every query for every reference chunk")
        _require_worker_memory()
        files._publish(temporary, destination)
    shard = {
        **state,
        "stage": "complete",
        "output": str(Path(destination).resolve()),
        "queries_consumed": True,
        "bytes": path.stat().st_size * (partition + 1) // partition_count
        - path.stat().st_size * partition // partition_count,
        "elapsed_seconds": time.monotonic() - started,
        "cpu_seconds": time.process_time() - cpu_started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "memory": _require_worker_memory(),
        "shared_index": _WORK["shared_index"],
        "memory_plan": _WORK["memory_plan"],
    }
    runner.write_json(
        marker,
        {
            "schema": "package_mapping_partition/v1",
            "complete": True,
            "queries_consumed": True,
            "shard": shard,
        },
    )
    return shard


def _execute(config: dict) -> dict:
    work, topology = config["work"], config["topology"]
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["experiments.metaproteomics_explorations.package_mapping_shared_preload"])
    counter = context.Value("i", 0)
    progress = context.Queue(maxsize=max(16, 4 * topology["workers"]))
    active, completed, workers = {}, {}, {}
    started = time.monotonic()
    next_log = started + work["progress_seconds"]
    pending = [tuple(task) for task in config["pending"]]
    iterator = iter(pending)
    try:
        with ProcessPoolExecutor(
            max_workers=topology["workers"],
            mp_context=context,
            initializer=_initialize,
            initargs=(tuple(topology["worker_cpus"]), counter, progress, work),
        ) as executor:
            futures = {}

            def submit() -> None:
                for task in islice(iterator, max(0, 2 * topology["workers"] - len(futures))):
                    futures[executor.submit(_scan_partition, task)] = task

            submit()
            while futures:
                done, _ = wait(
                    futures, timeout=max(0, min(1.0, next_log - time.monotonic())), return_when=FIRST_COMPLETED
                )
                scan_io._read_progress(progress, completed, active)
                for future in done:
                    key = futures.pop(future)
                    shard = future.result()
                    completed[key] = shard
                    workers[shard["pid"]] = {
                        name: shard[name] for name in ("cpu", "index_owner_pid", "memory", "peak_rss_kib")
                    }
                    active.pop(key, None)
                submit()
                if time.monotonic() >= next_log:
                    scan_io._log_progress(started, completed, active, len(pending), 0)
                    next_log = time.monotonic() + work["progress_seconds"]
            scan_io._log_progress(started, completed, active, len(pending), 0)
            index_owner = shared.process_memory(next(iter(workers.values()))["index_owner_pid"])
    finally:
        progress.close()
        progress.join_thread()
    return {
        "complete": True,
        "memory_plan": work["memory_plan"],
        "elapsed_seconds": time.monotonic() - started,
        "workers": workers,
        "index_owner_memory": index_owner,
        "completed_partitions": len(completed),
        "memory_scope": "Last partition-end snapshot per worker and final index-owner snapshot; not an allocation peak.",
    }


@app.command()
def main(config_path: Path) -> None:
    """Execute one bounded mapping allocation using an inherited shared index."""
    configure_logging(config_path.parent / "workers.log")
    config = json.loads(config_path.read_text())
    if Path(os.environ[shared.CONFIG_ENV]).resolve() != config_path.resolve():
        raise ValueError("Forkserver configuration does not match this worker execution")
    logger.info("Starting isolated shared-index pool: {}", config["topology"])
    result = _execute(config)
    runner.write_json(config_path.parent / "RESULT.json", result)


if __name__ == "__main__":
    app()
