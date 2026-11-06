"""Scan protein FASTA partitions in worker processes that share one peptide index.

A protein FASTA is cut into fixed-size byte ranges. Each range holds the
complete protein records whose header line starts inside it, so a file always
yields the same partitions, whatever the number of workers.

``run`` starts a fresh Python process whose forkserver imports
``forkserver_scan_preload`` and so builds the peptide index once. Workers forked
from that server share the index memory, and because the server is a fresh
single-threaded process, library threads of the caller are never forked.
"""

import gc
import importlib
import json
import math
import multiprocessing
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import pyarrow as pa
import typer
from loguru import logger

PARTITION_BYTES = 64 * 1024**2
CONFIG_ENV = "ALPHANOVO_FORKSERVER_SCAN_CONFIG"
SINGLE_THREAD_ENVIRONMENT = {
    "JE_ARROW_MALLOC_CONF": "background_thread:false",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

app = typer.Typer(add_completion=False)
_INDEX: object = None
_SETTINGS: dict = {}


def partition_count(path: Path, partition_bytes: int = PARTITION_BYTES) -> int:
    """Return the number of byte partitions of a FASTA file, at least one.

    Parameters
    ----------
    path : Path
        Uncompressed FASTA file.
    partition_bytes : int
        Bytes per partition.

    Returns
    -------
    int
        Number of partitions.
    """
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
        Zero-based partition index covering bytes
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
    start, end = partition * partition_bytes, (partition + 1) * partition_bytes
    with Path(path).open("rb") as handle:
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
    config = json.loads(Path(os.environ[CONFIG_ENV]).read_text())
    _INDEX = _function(config["index"])(config["settings"])
    threads = len(os.listdir("/proc/self/task"))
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
    return _INDEX


def _initialize(settings: dict) -> None:
    global _SETTINGS  # noqa: PLW0603 -- per-worker read-only settings
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _SETTINGS = settings


def _scan(task_name: str, task: list) -> dict:
    return _function(task_name)(task, _SETTINGS)


def run(  # noqa: PLR0913 -- keyword-only description of one scan
    directory: Path, *, index: str, task: str, settings: dict, tasks: list, workers: int
) -> list[dict]:
    """Scan partitions in a fresh process whose workers share one peptide index.

    Parameters
    ----------
    directory : Path
        New directory receiving ``CONFIG.json`` and ``RESULT.json``.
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

    Returns
    -------
    list of dict
        One record per task, in task order.
    """
    directory = Path(directory)
    directory.mkdir(parents=True)
    config = directory / "CONFIG.json"
    config.write_text(
        json.dumps({"index": index, "task": task, "settings": settings, "tasks": tasks, "workers": workers})
    )
    environment = {**os.environ, **SINGLE_THREAD_ENVIRONMENT, CONFIG_ENV: str(config.resolve())}
    subprocess.run(  # noqa: S603 -- fixed module entry point of this interpreter
        [sys.executable, "-m", "experiments.metaproteomics_explorations.forkserver_scan", str(config.resolve())],
        env=environment,
        check=True,
    )
    return json.loads((directory / "RESULT.json").read_text())


@app.command()
def main(config_path: Path) -> None:
    """Scan the partitions listed in a ``CONFIG.json`` written by :func:`run`.

    Parameters
    ----------
    config_path : Path
        Settings written by :func:`run`.
    """
    config = json.loads(config_path.read_text())
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["experiments.metaproteomics_explorations.forkserver_scan_preload"])
    tasks = config["tasks"]
    results = []
    with context.Pool(config["workers"], initializer=_initialize, initargs=(config["settings"],)) as pool:
        for result in pool.imap(partial(_scan, config["task"]), tasks):
            results.append(result)
            logger.info("Scanned {}/{} partitions", len(results), len(tasks))
    (config_path.parent / "RESULT.json").write_text(json.dumps(results))


if __name__ == "__main__":
    app()
