"""Read-only query indices inherited from a dedicated, single-threaded forkserver."""

import gc
import json
import os
import resource
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.prepared_bag_mapping import PreparedBagIndex
from alphanovo.utils.prepared_sequence_mapping import PreparedSequenceIndex
from experiments.metaproteomics_explorations.package_mapping_scan import query_rows

CONFIG_ENV = "ALPHANOVO_SHARED_MAPPING_CONFIG"


@dataclass(frozen=True, slots=True)
class SharedIndices:
    """Hold immutable query storage and the PID that constructed it."""

    sequence: PreparedSequenceIndex
    bag: PreparedBagIndex
    owner_pid: int


_indices: SharedIndices | None = None


def process_memory(pid: int) -> dict[str, int]:
    """Read Linux proportional and private memory for one process, in KiB."""
    fields = {}
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        parts = line.split()
        if parts[0] in {"Rss:", "Pss:", "Private_Clean:", "Private_Dirty:", "Shared_Clean:", "Shared_Dirty:"}:
            fields[parts[0][:-1]] = int(parts[1])
    return {
        "rss_kib": fields["Rss"],
        "pss_kib": fields["Pss"],
        "private_kib": fields["Private_Clean"] + fields["Private_Dirty"],
        "shared_kib": fields["Shared_Clean"] + fields["Shared_Dirty"],
    }


def _require_owner_memory(plan: dict) -> dict:
    memory = process_memory(os.getpid())
    if 1024 * memory["pss_kib"] > plan["index_owner_bytes"]:
        raise MemoryError("Shared index owner exceeds its declared construction/steady memory budget")
    return memory


def _queries(path: Path, kind: str, interval: float, plan: dict) -> Iterator[tuple[int, str]]:
    started = last = time.monotonic()
    count = 0
    rows = query_rows(path, kind=kind, searchable_only=True, memory_bytes=plan["query_decode_bytes"])
    for count, (query_id, _, value, _) in enumerate(rows, start=1):
        if count % 4096 == 1:
            _require_owner_memory(plan)
        yield query_id, value
        if count % 100_000 == 0 and time.monotonic() - last >= interval:
            last = time.monotonic()
            logger.info("Shared index: {} queries={:,} elapsed={:.1f}s", kind, count, last - started)
    logger.info("Shared index: consumed {:,} {} queries; finalizing native index", count, kind)
    _require_owner_memory(plan)


def preload() -> None:
    """Build indices in the clean forkserver before it forks any workers."""
    global _indices  # noqa: PLW0603 -- one immutable root owned by the forkserver
    config_path = Path(os.environ[CONFIG_ENV])
    configure_logging(config_path.parent / "index.log")
    config = json.loads(config_path.read_text())
    work = config["work"]
    path = Path(work["queries"])
    started = time.monotonic()
    plan = work["memory_plan"]
    _require_owner_memory(plan)
    logger.info("Shared index: building once in clean forkserver")
    sequence = PreparedSequenceIndex.build(_queries(path, "sequence", work["progress_seconds"], plan))
    _require_owner_memory(plan)
    bag = PreparedBagIndex.build(_queries(path, "bag", work["progress_seconds"], plan))
    memory = _require_owner_memory(plan)
    index_bytes = sequence.memory_bytes + bag.memory_bytes
    if index_bytes > plan["index_owner_bytes"] - plan["query_decode_bytes"]:
        raise MemoryError("Shared index storage exceeds its declared steady ownership memory budget")
    if sequence.query_count + bag.query_count != work["query_coverage"]["counts"]["searchable"]:
        raise ValueError("Shared indices do not cover exactly the prepared searchable queries")
    threads = len(list(Path("/proc/self/task").iterdir()))
    if threads != 1:
        raise RuntimeError(f"Refusing to fork an index owner with {threads} native threads")
    _indices = SharedIndices(sequence, bag, os.getpid())
    gc.collect()
    gc.freeze()
    record = {
        "complete": True,
        "owner_pid": _indices.owner_pid,
        "sequence_queries": sequence.query_count,
        "bag_queries": bag.query_count,
        "index_bytes": index_bytes,
        "memory_plan": plan,
        "build_seconds": time.monotonic() - started,
        "native_threads": threads,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "memory_before_workers": memory,
    }
    (config_path.parent / "INDEX.json").write_text(json.dumps(record, indent=2) + "\n")
    logger.info("Shared index ready: {}", record)


def indices() -> SharedIndices:
    """Return inherited storage; never silently build a private worker copy."""
    if _indices is None or _indices.owner_pid == os.getpid():
        raise RuntimeError("Worker did not inherit indices from its dedicated forkserver")
    return _indices
