"""Complete streaming exact mapping for the accepted appended-peptide population."""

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

from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.isobaric_taxonomy import _read_fasta_partition
from experiments.metaproteomics_explorations.uhgp_clustering_mapping_state import (
    CONFIG_ENV,
    ExactIndex,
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
    automaton, owner_pid = inherited_index()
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
        "index_owner_pid": owner_pid,
        "worker_pid": os.getpid(),
        "output": str(output),
        "members": str(member_file) if member_file else None,
    }


def _scan(  # noqa: PLR0913 -- explicit reference, partition and shared-pool inputs
    reference: str, source: str, output: Path, partitions: int, query_count: int, pool: ProcessPoolExecutor
) -> tuple[set[str], dict]:
    reference = Path(reference)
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
        "queries": query_count,
        "records": prefix,
        "hits": sum(part["hits"] for part in parts),
        "parts": parts,
        "complete": True,
    }


def _execute(output: Path, references: dict, norms: list[str], workers: int) -> dict:
    """Isolate forkserver startup from any native threads already in this caller."""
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
    result = json.loads((output / "RESULT.json").read_text())
    index = json.loads((output / "INDEX.json").read_text())
    owners = {
        part["index_owner_pid"] for source in ("baseline", "uhgp100") for part in result[source]["record"]["parts"]
    }
    if owners != {index["owner_pid"]} or index["queries"] != len(norms):
        raise ValueError("Both complete reference scans must share the one declared exact query index")
    return result


@app.command()
def validate(output: Path = typer.Option(...), reference: Path = typer.Option(...)) -> None:
    """Compare streaming witnesses with package matching and exhaustive coordinates.

    Parameters
    ----------
    output : Path
        Fresh validation artifact directory.
    reference : Path
        Real reference used for a bounded throughput and memory probe.
    """
    output.mkdir(parents=True, exist_ok=False)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "validation.log")
    proteins = {"first": "MILLILAAAAAAAK", "second": "AAAKAAAK", "third": "PEPTIDE", "fourth": "LIL"}
    norms = sorted(
        {normalize_peptide_sequence(value) for value in ["LIL", "AAA", "AAAK", "PEPTIDE", "NOHIT", "MILLILAAAAAAAK"]}
    )
    automaton = ExactIndex.build(norms)
    actual = {
        (norm, protein, start, end)
        for protein, sequence in proteins.items()
        for norm, start, end in automaton.occurrences(sequence)
    }
    expected = {
        (norm, protein, start, start + len(norm))
        for protein, sequence in proteins.items()
        for norm in norms
        for start in range(len(sequence) - len(norm) + 1)
        if normalize_peptide_sequence(sequence[start : start + len(norm)]) == norm
    }
    absent, package, _ = peptide_search(norms, proteins, normalizer=normalize_peptide_sequence)
    assert actual == expected
    assert {(norm, protein) for norm, protein, _, _ in actual} == {
        (norm, protein) for norm, members in package.items() for protein in members
    }
    assert absent == set(norms) - {row[0] for row in actual}
    fixture = output / "boundary.fasta"
    fixture.write_text(
        "".join(
            f">{protein} descriptive header\n{sequence[:3]}\n{sequence[3:]}\n" for protein, sequence in proteins.items()
        )
    )
    sharding_cases = 0
    reversed_index = ExactIndex.build(reversed(norms))
    for partitions in (1, 2, 3, 7, 32):
        rows = [row for index in range(partitions) for row in _read_fasta_partition(fixture, index, partitions)]
        assert len(rows) == len(proteins)
        observed = {
            (norm, header.split()[0], start, end)
            for header, sequence in rows
            for norm, start, end in reversed_index.occurrences(sequence)
        }
        assert observed == expected
        sharding_cases += 1
    started = time.monotonic()
    sample = {}
    for header, sequence in _read_fasta_partition(reference, 0, 1):
        sample[header.split()[0]] = sequence
        if len(sample) == 10000:
            break
    real_norms = sorted({normalize_peptide_sequence(seq[:10]) for seq in sample.values() if len(seq) >= 10})
    real_automaton = ExactIndex.build(real_norms)
    _, package, _ = peptide_search(real_norms, sample, normalizer=normalize_peptide_sequence)
    observed = {
        (norm, protein) for protein, sequence in sample.items() for norm, _, _ in real_automaton.occurrences(sequence)
    }
    assert observed == {(norm, protein) for norm, members in package.items() for protein in members}
    _json(
        output / "COMPLETE.json",
        {
            "complete": True,
            "package_comparison": "peptide_search + normalize_peptide_sequence",
            "synthetic_coordinate_witnesses": len(expected),
            "sharding_cases": sharding_cases,
            "real_records": len(sample),
            "real_witness_pairs": len(observed),
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "streaming_reason": "Package API materializes the full reference dictionary; streaming retains only query automata and bounded witness batches.",
            "coordinate_convention": "zero-based half-open; overlapping occurrences retained",
            "duplicate_policy": "all physical records retained; global record_index is FASTA order, invariant to partition count",
            "normalization": "current package normalize_peptide_sequence on queries and references",
        },
    )
    logger.info("Exact mapping package and exhaustive-coordinate comparisons passed")


@app.command()
def run(
    root: Path = typer.Option(...),
    baseline: Path = typer.Option(...),
    uhgp100: Path = typer.Option(...),
    workers: int = typer.Option(8, min=1),
) -> None:
    """Map all accepted appended AN+ peptides against both complete references.

    Parameters
    ----------
    root : Path
        Analysis run containing the completed accepted population and validation.
    baseline : Path
        Exact target baseline used in the paired searches, including all sources.
    uhgp100 : Path
        UHGP-100 FASTA.
    workers : int
        Independent byte partitions sharing one immutable exact index across both references.
    """
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Full reference scans require a SLURM allocation")
    if workers > len(os.sched_getaffinity(0)):
        raise ValueError("Workers exceed the CPU allocation")
    proof = json.loads((root / "mapping_validation/COMPLETE.json").read_text())
    if proof["complete"] is not True:
        raise ValueError("Exact matcher validation is incomplete")
    population_complete = json.loads((root / "population/COMPLETE.json").read_text())
    if population_complete["complete"] is not True:
        raise ValueError("Accepted population has not completed")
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
            "shared_index": str(output / "INDEX.json"),
            "prior_mapping_reuse": "Legacy UHGP100 scan is observation-constrained and older-population; neither constrained negatives nor non-exhaustive header attribution certify complete exact occurrence coverage. Fresh uncapped exact pass required.",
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
