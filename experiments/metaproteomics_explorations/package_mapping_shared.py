"""Map complete query populations with one immutable index shared by bounded workers."""

import fcntl
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from loguru import logger

from experiments.metaproteomics_explorations import mapping_contract as runner
from experiments.metaproteomics_explorations import package_mapping_scan as scan_io
from experiments.metaproteomics_explorations import package_mapping_shared_state as shared_state

ENGINE = "shared_package_indices/v1"
_CONFIG_ENV = "ALPHANOVO_SHARED_MAPPING_CONFIG"


def _memory_plan(memory_gb: int, workers: int) -> dict:
    if type(memory_gb) is not int or memory_gb <= 0:
        raise ValueError("Scan memory_gb must be an explicitly declared positive integer")
    total = memory_gb * 1024**3
    control, owner = total // 4, total // 4
    worker = (total - control - owner) // workers
    if control < 256 * 1024**2 or owner < 256 * 1024**2 or worker < 192 * 1024**2:
        raise ValueError("Declared scan memory budget cannot support the requested workers and index owner")
    return {
        "total_bytes": total,
        "control_bytes": control,
        "index_owner_bytes": owner,
        "query_decode_bytes": owner // 4,
        "workers": workers,
        "worker_bytes": worker,
        "worker_base_bytes": 128 * 1024**2,
        "output_batch_bytes": min(8 * 1024**2, worker // 16),
        "accounting": "Conservative construction/working reservations and Linux allocation PSS; no virtual-memory limit.",
    }


def _work(
    prepared: Path, partitions: int, chunk_residues: int, progress_seconds: float, memory_plan: dict
) -> tuple[dict, float]:
    work, query_seconds = scan_io._bound_work(
        prepared, partitions, chunk_residues, progress_seconds, memory_bytes=memory_plan["query_decode_bytes"]
    )
    bounds, counts = work["query_bounds"], work["query_coverage"]["counts"]
    construction = (
        128 * 1024**2
        + memory_plan["query_decode_bytes"]
        + 256 * bounds["sequence_characters"]
        + 512 * bounds["bag_characters"]
        + 2048 * counts["searchable"]
    )
    if construction > memory_plan["index_owner_bytes"]:
        raise ValueError("Complete query index construction exceeds the declared scan memory budget")
    sequence_length, bag_length = bounds["sequence_max_length"], bounds["bag_max_length"]
    # At one residue boundary, at most one seed of each distinct length can
    # occur. Charge every such occurrence, not just one occurrence per protein.
    seed_multiplicity = min(bag_length, counts["bag"])
    per_residue = 64 + 128 * min(sequence_length, counts["sequence"]) + 16 * bag_length + 256 * seed_multiplicity
    fixed = 256 * bag_length * (seed_multiplicity + 1) + 1024
    chunk_bytes = (
        memory_plan["worker_bytes"] - memory_plan["worker_base_bytes"] - memory_plan["output_batch_bytes"] - fixed
    ) // 2
    max_record = (chunk_bytes - 1024) // per_residue
    if max_record < 1:
        raise ValueError("Declared scan memory budget cannot hold one complete protein and bag-verification buffers")
    resolved = min(chunk_residues, max_record)
    memory_plan = {
        **memory_plan,
        "index_construction_bound_bytes": construction,
        "seed_occurrences_per_position": seed_multiplicity,
        "bytes_per_residue": per_residue,
        "chunk_bytes": chunk_bytes,
        "max_record_residues": max_record,
        "max_header_bytes": min(chunk_bytes // 32, memory_plan["output_batch_bytes"] // 32),
        "requested_chunk_residues": chunk_residues,
        "chunk_residues": resolved,
        "oversized_records": "Reject indivisible proteins/headers above the working allowance; never split or discard.",
    }
    work["memory_plan"], work["chunk_residues"] = memory_plan, resolved
    work["partition_counts"] = {
        reference: min(
            partitions, max(1, (Path(work["references"][reference]).stat().st_size + resolved - 1) // resolved)
        )
        for reference in scan_io.REFERENCES
    }
    work["engine"] = ENGINE
    return work, query_seconds


def _allocation_memory(root: int) -> int:
    pending, seen = [root], {os.getpid()}
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        with suppress(FileNotFoundError):
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text()
            pending.extend(map(int, children.split()))
    total = 0
    for pid in seen:
        with suppress(FileNotFoundError, ProcessLookupError):
            total += 1024 * shared_state.process_memory(pid)["pss_kib"]
    return total


def _wait_allocation(process: subprocess.Popen, memory_bytes: int) -> tuple[int, int]:
    peak = 0
    while True:
        peak = max(peak, _allocation_memory(process.pid))
        if peak > memory_bytes:
            raise MemoryError("Shared scan allocation exceeds its declared total memory budget")
        try:
            return process.wait(timeout=0.1), peak
        except subprocess.TimeoutExpired:
            continue


def _execute(output: Path, work: dict, topology: dict, pending: list[tuple[str, int]]) -> dict:
    execution = output / "executions" / str(time.time_ns())
    execution.mkdir(parents=True)
    config = execution / "CONFIG.json"
    runner.write_json(config, {"work": work, "topology": topology, "pending": pending})
    environment = os.environ.copy()
    environment.update(
        {
            _CONFIG_ENV: str(config),
            "PYTHONDONTWRITEBYTECODE": "1",
            "JE_ARROW_MALLOC_CONF": "background_thread:false",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "POLARS_MAX_THREADS": "1",
        }
    )
    command = [
        sys.executable,
        "-m",
        "experiments.metaproteomics_explorations.package_mapping_shared_worker",
        str(config),
    ]
    logger.info("Building shared query indices and starting {} pinned workers", topology["workers"])
    process = subprocess.Popen(command, env=environment, start_new_session=True)  # noqa: S603
    try:
        returncode, peak = _wait_allocation(process, work["memory_plan"]["total_bytes"])
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
    result = runner.read_json(execution / "RESULT.json")
    index = runner.read_json(execution / "INDEX.json")
    if not result["complete"] or result["completed_partitions"] != len(pending):
        raise ValueError("Shared worker execution did not complete its declared partitions")
    owners = {value["index_owner_pid"] for value in result["workers"].values()}
    if owners != {index["owner_pid"]}:
        raise ValueError("Workers did not all use the one declared shared index")
    if index["memory_plan"] != work["memory_plan"] or result["memory_plan"] != work["memory_plan"]:
        raise ValueError("Shared index/worker receipts do not bind this scan's resolved memory plan")
    result["sampled_allocation_peak_pss_bytes"] = peak
    runner.write_json(execution / "RESULT.json", result)
    return {
        "result": str(Path(execution / "RESULT.json").resolve()),
        "index": str(Path(execution / "INDEX.json").resolve()),
    }


def _completed(output: Path, counts: dict[str, int], searchable: int) -> dict:
    completed = scan_io._completed(output, counts, searchable)
    checked = {}
    for shard in completed.values():
        path = shard["shared_index"]
        if path not in checked:
            index = runner.read_json(path)
            if index["complete"] is not True or index["sequence_queries"] + index["bag_queries"] != searchable:
                raise ValueError("Shared index does not certify this scan's complete query population")
            checked[path] = index
        index = checked[path]
        if shard["index_owner_pid"] != index["owner_pid"]:
            raise ValueError("Partition belongs to a different shared index")
    return completed


def scan(  # noqa: PLR0913 -- explicit input and resource controls
    prepared: Path,
    output: Path,
    workers: int,
    memory_gb: int,
    partitions: int = 2560,
    chunk_residues: int = 67108864,
    progress_seconds: float = 60.0,
    selected_partitions: list[int] | None = None,
) -> dict:
    """Scan all reference records with query indices compiled once per allocation.

    Parameters
    ----------
    prepared : Path
        Complete preparation directory or its PREPARATION.json.
    output : Path
        Dedicated scan directory. Compatible completed partitions are reusable.
    workers : int
        CPU-pinned worker processes within the current logical CPU allocation.
    memory_gb : int
        Required total allocation budget in GiB, including the caller, index
        construction/ownership, worker scratch, headers and output batches.
    partitions : int, default 2560
        Maximum byte partitions per reference, preserving whole protein records.
    chunk_residues : int, default 67108864
        Requested per-worker residue target, reduced to the memory-safe plan.
        Indivisible proteins larger than the hard working allowance are rejected.
    progress_seconds : float, default 60
        Minimum interval for aggregate progress reports.
    selected_partitions : list[int] or None, optional
        A subset creates an explicitly incomplete probe, never a complete mapping.

    Returns
    -------
    dict
        Published SCAN.json, using the existing all-hit reduction contract.

    Notes
    -----
    A fresh coordinator owns a clean single-threaded forkserver. Only that server
    builds indices; workers inherit native automata and immutable numeric buffers
    through copy-on-write mappings, not pickle or per-worker reconstruction. The
    caller can already have native threads.
    Construction estimates include native trie nodes, packed tables and their
    temporary owners. Worker charges include sequence deduplication sets, flat
    and decoded bag buffers, every possible repeated seed occurrence, verifier
    matrices, record/header ownership and byte-bounded Arrow output batches.
    Reference assembly is bounded before decoding an indivisible record.
    Owner PSS, worker private memory and sampled allocation PSS are checked
    before completion; file-backed address space is never capped.
    ``query_visits`` records logical query/chunk coverage, not index traversal work.
    """
    started = time.monotonic()
    if min(workers, partitions, chunk_residues, progress_seconds) <= 0:
        raise ValueError("Workers, partitions, chunk size and progress interval must be positive")
    selected = list(range(partitions)) if selected_partitions is None else sorted(selected_partitions)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(type(value) is not int or not 0 <= value < partitions for value in selected)
    ):
        raise ValueError("Selected partitions must be nonempty, unique indices in the full partition grid")
    topology = scan_io._topology(workers)
    memory_plan = _memory_plan(memory_gb, workers)
    topology.update(
        {
            "start_method": "isolated-forkserver",
            "query_sharing": "read-only native indices inherited from one clean forkserver",
            "matcher_indices": "compiled once per allocation; never reconstructed by workers",
        }
    )
    work, query_seconds = _work(prepared, partitions, chunk_residues, progress_seconds, memory_plan)
    coverage, counts = work["query_coverage"], work["partition_counts"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".scan.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another scan owns {output}") from error
        scan_io._bind_plan(output, work)
        completed = _completed(output, counts, coverage["counts"]["searchable"])
        full_grid = {
            (reference, partition) for reference in scan_io.REFERENCES for partition in range(counts[reference])
        }
        requested = {key for key in full_grid if key[1] in selected}
        if not requested:
            raise ValueError("Selected partitions do not intersect any reference partition grid")
        pending = sorted(requested - completed.keys(), key=lambda key: (scan_io.REFERENCES.index(key[0]), key[1]))
        resumed = len(completed)
        execution = None

        def publish(*, finished: bool) -> dict:
            shards = [completed[key] for key in sorted(completed)]
            result = {
                "schema": "package_mapping_scan/v1",
                "engine": ENGINE,
                "scientific_model": work["scientific_model"],
                "policy": work["policy"],
                "preparation": work["preparation"],
                "references": work["references"],
                "scanned_references": list(scan_io.REFERENCES),
                "complete": finished and requested == full_grid and set(completed) == full_grid,
                "execution_complete": finished and requested <= completed.keys(),
                "queries_consumed": finished and requested <= completed.keys(),
                "query_coverage": coverage,
                "queries": coverage["counts"],
                "partitions": partitions,
                "selected_partitions": selected,
                "probe": requested != full_grid,
                "partition_counts": counts,
                "chunk_residues": work["chunk_residues"],
                "workers": workers,
                "memory_gb": memory_gb,
                "memory_plan": work["memory_plan"],
                "cpu": topology,
                "resumed_partitions": resumed,
                "shards": shards,
                "elapsed_seconds": time.monotonic() - started,
                "query_load_seconds": query_seconds,
                "shared_execution": execution,
                "shared_indices": list({shard["shared_index"]: shard["shared_index"] for shard in shards}.values()),
                "query_visits_scope": "Logical query/reference-chunk coverage; not individual query traversals.",
                "peak_rss_kib": max((shard["peak_rss_kib"] for shard in shards), default=0),
                "peak_rss_scope": "Largest worker lifetime RSS, including shared pages; not an allocation peak.",
            }
            runner.write_json(output / "SCAN.json", result)
            return result

        publish(finished=False)
        try:
            if pending:
                execution = _execute(
                    output,
                    {**work, "output": str(output), "progress_seconds": progress_seconds},
                    topology,
                    pending,
                )
                completed = _completed(output, counts, coverage["counts"]["searchable"])
            return publish(finished=True)
        except BaseException:
            publish(finished=False)
            raise
