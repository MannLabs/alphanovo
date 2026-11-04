"""Scan protein FASTA partitions in worker processes that share one peptide index.

A protein FASTA is cut into byte ranges of a fixed size. Each range holds the
complete protein records whose header line starts inside it, so a file always
yields the same partitions, whatever the number of workers.

``run`` takes the name of a function that builds a peptide index and the name of
a function that scans one partition. It writes both, with their settings and the
partition tasks, to ``CONFIG.json`` and starts a fresh Python process. That
process starts a forkserver which imports ``forkserver_scan_preload`` and so
builds the index once; workers forked from it share the index memory instead of
building copies. Because the forkserver is a fresh process, threads started by
libraries in the caller are never forked. Results come back in task order, and a
failing task cancels the tasks still queued.
"""

import gc
import importlib
import math
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from pathlib import Path

import pyarrow as pa
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations.relations import read_json, write_json

PARTITION_BYTES = 64 * 1024**2
CONFIG_ENV = "ALPHANOVO_FORKSERVER_SCAN_CONFIG"
_SINGLE_THREAD_ENVIRONMENT = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "JE_ARROW_MALLOC_CONF": "background_thread:false",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "POLARS_MAX_THREADS": "1",
}

app = typer.Typer(add_completion=False)
_INDEX: object = None
_SETTINGS: dict = {}


def partition_count(path: Path, partition_bytes: int = PARTITION_BYTES) -> int:
    """Return the number of fixed-size byte partitions of a FASTA file.

    Parameters
    ----------
    path : Path
        Uncompressed FASTA file.
    partition_bytes : int
        Bytes per partition.

    Returns
    -------
    int
        At least one partition, so an empty file is still scanned once.
    """
    if partition_bytes < 1:
        raise ValueError("partition_bytes must be positive")
    return max(1, math.ceil(Path(path).stat().st_size / partition_bytes))


def read_fasta_partition(
    path: Path, partition: int, partition_bytes: int = PARTITION_BYTES
) -> Iterator[tuple[str, str]]:
    """Yield the complete FASTA records whose header starts in one byte range.

    Parameters
    ----------
    path : Path
        Uncompressed FASTA file.
    partition : int
        Zero-based partition index; it covers bytes
        ``[partition * partition_bytes, (partition + 1) * partition_bytes)``.
    partition_bytes : int
        Bytes per partition.

    Yields
    ------
    tuple[str, str]
        Header without ``>`` and the concatenated sequence.

    Example
    -------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from experiments.metaproteomics_explorations.forkserver_scan import read_fasta_partition
    >>> with TemporaryDirectory(dir=".") as directory:
    ...     fasta = Path(directory) / "toy.fasta"
    ...     _ = fasta.write_text(">a\\nPEP\\nTIDE\\n>b\\nKK\\n")
    ...     [list(read_fasta_partition(fasta, partition, 8)) for partition in range(3)]
    [[('a', 'PEPTIDE')], [('b', 'KK')], []]
    """
    path = Path(path)
    start, end = partition * partition_bytes, (partition + 1) * partition_bytes
    with path.open("rb") as handle:
        if start:
            handle.seek(start - 1)
            handle.readline()
        header: str | None = None
        chunks: list[str] = []
        while header is not None or handle.tell() < end:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.startswith(b">"):
                if header is not None:
                    yield header, "".join(chunks)
                if offset >= end:
                    return
                header = line[1:].decode("utf-8").rstrip("\r\n")
                chunks = []
            elif header is not None:
                chunks.append(line.decode("utf-8").strip())
        if header is not None:
            yield header, "".join(chunks)


def _function(name: str) -> Callable:
    module, function = name.split(":")
    return getattr(importlib.import_module(module), function)


def load_index() -> None:
    """Build the configured peptide index in the forkserver before workers start."""
    global _INDEX  # noqa: PLW0603 -- one read-only index owned by the forkserver
    config = read_json(os.environ[CONFIG_ENV])
    _INDEX = _function(config["index"])(config["settings"])
    threads = len(list(Path("/proc/self/task").iterdir()))
    if threads != 1:
        raise RuntimeError(f"Refusing to fork an index owner with {threads} threads")
    gc.collect()
    gc.freeze()


def shared_index() -> object:
    """Return the peptide index inherited from the forkserver.

    Returns
    -------
    object
        The value returned by the configured index builder.
    """
    if _INDEX is None:
        raise RuntimeError("Worker did not inherit an index from its forkserver")
    return _INDEX


def _initialize(settings: dict) -> None:
    global _SETTINGS  # noqa: PLW0603 -- per-worker read-only settings
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _SETTINGS = settings


def _scan(task_name: str, task: list) -> dict:
    return _function(task_name)(task, _SETTINGS)


def _execute(config: dict) -> list[dict]:
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["experiments.metaproteomics_explorations.forkserver_scan_preload"])
    tasks = config["tasks"]
    started = last_progress = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=config["workers"], mp_context=context, initializer=_initialize, initargs=(config["settings"],)
    ) as executor:
        futures = [executor.submit(_scan, config["task"], task) for task in tasks]
        pending = set(futures)
        try:
            while pending:
                done, pending = wait(pending, timeout=config["progress_seconds"], return_when=FIRST_EXCEPTION)
                for future in done:
                    future.result()
                if time.monotonic() - last_progress >= config["progress_seconds"] or not pending:
                    last_progress = time.monotonic()
                    logger.info(
                        "Scanned {}/{} partitions in {:.1f}s",
                        len(tasks) - len(pending),
                        len(tasks),
                        last_progress - started,
                    )
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    return [future.result() for future in futures]


def run(  # noqa: PLR0913 -- explicit index, task and resource settings
    directory: Path,
    *,
    index: str,
    task: str,
    settings: dict,
    tasks: list,
    workers: int,
    progress_seconds: float = 60.0,
) -> list[dict]:
    """Scan partitions in a fresh process whose workers share one peptide index.

    Parameters
    ----------
    directory : Path
        New directory for ``CONFIG.json``, ``RESULT.json`` and logs.
    index : str
        ``module:function`` building the index from ``settings``.
    task : str
        ``module:function`` called as ``function(task, settings)`` in a worker;
        it reads the index through :func:`shared_index` and returns a JSON record.
    settings : dict
        JSON settings passed to both functions.
    tasks : list
        JSON task descriptions, for example ``[reference, partition]`` pairs.
    workers : int
        Worker processes.
    progress_seconds : float
        Interval between progress messages.

    Returns
    -------
    list of dict
        One record per task, in task order.
    """
    directory = Path(directory)
    directory.mkdir(parents=True)
    config = directory / "CONFIG.json"
    write_json(
        config,
        {
            "index": index,
            "task": task,
            "settings": settings,
            "tasks": tasks,
            "workers": workers,
            "progress_seconds": progress_seconds,
        },
    )
    environment = {**os.environ, **_SINGLE_THREAD_ENVIRONMENT, CONFIG_ENV: str(config.resolve())}
    command = [sys.executable, "-m", "experiments.metaproteomics_explorations.forkserver_scan", str(config.resolve())]
    logger.info("Building the shared index and starting {} workers", workers)
    process = subprocess.Popen(command, env=environment, start_new_session=True)  # noqa: S603
    try:
        returncode = process.wait()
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
    return read_json(directory / "RESULT.json")["results"]


@app.command()
def main(config_path: Path) -> None:
    """Scan the partitions listed in a ``CONFIG.json`` written by :func:`run`.

    Parameters
    ----------
    config_path : Path
        Settings written by :func:`run`.
    """
    configure_logging(config_path.parent / "workers.log")
    results = _execute(read_json(config_path))
    write_json(config_path.parent / "RESULT.json", {"results": results})


if __name__ == "__main__":
    app()
