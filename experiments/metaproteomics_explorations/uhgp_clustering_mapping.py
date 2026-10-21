"""Find every exact peptide occurrence in the baseline and UHGP100 protein FASTAs.

Reads accepted AlphaNovo peptide sequences from ``population/peptides.parquet``.
Worker processes scan both FASTAs with one shared peptide lookup, retaining
repeated protein records, overlapping peptide matches and their sequence
positions. Isoleucine and leucine match each other.

Writes match tables, matched UHGP100 proteins and the peptides found in UHGP100
but absent from the searched baseline. A reference without a peptide match is
counted as negative only after all its protein records have been scanned.
"""

import json
import os
import resource
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from experiments.metaproteomics_explorations.isobaric_taxonomy import _read_fasta_partition
from experiments.metaproteomics_explorations.uhgp_clustering_mapping_state import (
    CONFIG_ENV,
    inherited_index,
)

app = typer.Typer(no_args_is_help=True)
HIT_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("protein_id", pa.string()),
        ("record_index", pa.int64()),
        ("start0", pa.int64()),
        ("end0", pa.int64()),
        ("matched_sequence", pa.string()),
        ("source", pa.string()),
    ]
)


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _scan_part(arguments: tuple[str, str, str, int, int]) -> dict:
    reference, source, directory, partition, partitions = arguments
    started = time.monotonic()
    directory = Path(directory)
    automaton = inherited_index()
    rows = []
    records = hits = residues = 0
    output = directory / f"{source}_{partition}.parquet"
    member_file = directory / f"members_{partition}.fasta" if source == "uhgp100" else None
    member_handle = member_file.open("x") if member_file else None
    try:
        with pq.ParquetWriter(output, HIT_SCHEMA, compression="zstd") as writer:
            for header, sequence in _read_fasta_partition(Path(reference), partition, partitions):
                protein_id = header.split()[0]
                matched = False
                for norm, start, end in automaton.occurrences(sequence):
                    rows.append(
                        {
                            "norm": norm,
                            "protein_id": protein_id,
                            "record_index": records,
                            "start0": start,
                            "end0": end,
                            "matched_sequence": sequence[start:end],
                            "source": source,
                        }
                    )
                    hits += 1
                    matched = True
                    if len(rows) >= 32768:
                        writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
                        rows.clear()
                if matched and member_handle:
                    member_handle.write(f">{header}\n{sequence}\n")
                records += 1
                residues += len(sequence)
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
    finally:
        if member_handle:
            member_handle.close()
    return {
        "partition": partition,
        "records": records,
        "residues": residues,
        "hits": hits,
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "output": str(output),
        "members": str(member_file) if member_file else None,
    }


def _scan(source: str, output: Path, config: dict, pool: ProcessPoolExecutor) -> tuple[set[str], dict]:
    reference = Path(config["references"][source])
    partitions = config["workers"]
    args = [(str(reference), source, str(output / "parts"), index, partitions) for index in range(partitions)]
    parts = list(pool.map(_scan_part, args))
    prefix = 0
    found = set()
    with pq.ParquetWriter(output / f"{source}_hits.parquet", HIT_SCHEMA, compression="zstd") as writer:
        for part in parts:
            for batch in pq.ParquetFile(part["output"]).iter_batches():
                table = pa.Table.from_batches([batch])
                indices = pa.array([value + prefix for value in table["record_index"].to_pylist()], type=pa.int64())
                table = table.set_column(2, "record_index", indices)
                found.update(table["norm"].to_pylist())
                writer.write_table(table)
            prefix += part["records"]
    if source == "uhgp100":
        with (output / "members.fasta").open("xb") as destination:
            for part in parts:
                with Path(part["members"]).open("rb") as source_handle:
                    for block in iter(lambda: source_handle.read(8 * 1024 * 1024), b""):
                        destination.write(block)
    return found, {
        "reference": str(reference),
        "queries": config["query_count"],
        "records": prefix,
        "hits": sum(part["hits"] for part in parts),
        "parts": parts,
        "complete": True,
    }


def _execute(output: Path, references: dict, norms: list[str], workers: int) -> dict:
    """Start workers in a separate process so existing library threads are not forked."""
    queries = output / "queries.jsonl"
    with queries.open("x") as handle:
        for norm in norms:
            handle.write(json.dumps(norm) + "\n")
    config = output / "CONFIG.json"
    _json(
        config,
        {"references": references, "queries": str(queries), "query_count": len(norms), "workers": workers},
    )
    environment = os.environ.copy()
    environment.update(
        {
            CONFIG_ENV: str(config.resolve()),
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
        "experiments.metaproteomics_explorations.uhgp_clustering_mapping_worker",
        str(config.resolve()),
    ]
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
    return json.loads((output / "RESULT.json").read_text())


@app.command()
def run(
    root: Path = typer.Option(...),
    baseline: Path = typer.Option(...),
    uhgp100: Path = typer.Option(...),
    workers: int = typer.Option(8, min=1),
) -> None:
    """Find accepted AlphaNovo peptides in both protein FASTAs.

    Parameters
    ----------
    root : Path
        Analysis directory containing accepted peptides in ``population/peptides.parquet``.
    baseline : Path
        Protein FASTA used by the reference-only database search.
    uhgp100 : Path
        UHGP-100 FASTA.
    workers : int
        Processes scanning separate FASTA portions with one shared peptide lookup.
    """
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Full reference scans require a SLURM allocation")
    if workers > len(os.sched_getaffinity(0)):
        raise ValueError("Workers exceed the CPU allocation")
    input_path = root / "population/INPUTS.json"
    population_record = root / "population/peptides.parquet"
    population = pd.read_parquet(population_record)
    candidates = population.loc[population.accepted_an_plus & population.appended_assignment].copy()
    norms = sorted(candidates.norm.unique())
    output = root / "mapping"
    output.mkdir(exist_ok=False)
    (output / "parts").mkdir()
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "mapping.log")
    logger.info("Scanning {} accepted appended peptides against entire baseline and UHGP100", len(norms))
    started = time.monotonic()
    scans = _execute(output, {"baseline": str(baseline), "uhgp100": str(uhgp100)}, norms, workers)
    baseline_found = set(scans["baseline"]["found"])
    baseline_record = scans["baseline"]["record"]
    logger.info("Baseline scan complete: {} peptides present", len(baseline_found))
    supported = set(scans["uhgp100"]["found"])
    uhgp_record = scans["uhgp100"]["record"]
    candidates["exact_baseline_present"] = candidates.norm.isin(baseline_found)
    candidates["exact_uhgp100_supported"] = candidates.norm.isin(supported)
    candidates["exact_mapping_state"] = "complete"
    candidates["eligible"] = candidates.exact_uhgp100_supported & ~candidates.exact_baseline_present
    candidates.to_parquet(output / "peptides.parquet", index=False)
    candidates.loc[candidates.eligible].to_parquet(output / "eligible.parquet", index=False)
    _json(
        output / "COMPLETE.json",
        {
            "complete": True,
            "population": str(population_record),
            "population_inputs": str(input_path),
            "query_domain": "accepted_an_plus AND appended_assignment; no exact claims outside this population",
            "queries": len(norms),
            "baseline_present": len(baseline_found),
            "uhgp100_supported": len(supported),
            "eligible": int(candidates.eligible.sum()),
            "baseline": baseline_record,
            "uhgp100": uhgp_record,
            "elapsed_seconds": time.monotonic() - started,
            "workers": workers,
            "outputs": [
                str(output / name)
                for name in (
                    "baseline_hits.parquet",
                    "uhgp100_hits.parquet",
                    "members.fasta",
                    "peptides.parquet",
                    "eligible.parquet",
                )
            ],
        },
    )
    logger.info("Complete exact mapping: {} eligible distinct peptides", int(candidates.eligible.sum()))


if __name__ == "__main__":
    app()
