"""Find every exact peptide occurrence in the baseline and UHGP100 protein FASTAs.

Reads accepted AlphaNovo peptide sequences from ``population/peptides.parquet``.
Worker processes scan fixed-size partitions of both FASTAs with one shared
peptide index (see ``forkserver_scan``), retaining repeated protein records,
overlapping peptide matches and their sequence positions. Isoleucine and leucine
match each other.

Writes match tables, matched UHGP100 proteins and the peptides found in UHGP100
but absent from the searched baseline. A reference without a peptide match is
counted as negative only after all its protein records have been scanned.
"""

import os
import sys
import time
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer
from loguru import logger

from experiments.metaproteomics_explorations import forkserver_scan
from experiments.metaproteomics_explorations.prepared_sequence_mapping import PreparedSequenceIndex
from experiments.metaproteomics_explorations.relations import write_json

app = typer.Typer(no_args_is_help=True)
SOURCES = ("baseline", "uhgp100")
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
HIT_BATCH_ROWS = 32768


def build_index(settings: dict) -> PreparedSequenceIndex:
    """Index the peptides listed in the scan settings by their list position.

    Parameters
    ----------
    settings : dict
        Scan settings with the I/L-normalized peptides under ``norms``.

    Returns
    -------
    PreparedSequenceIndex
        Index whose query IDs are positions in ``settings["norms"]``.
    """
    return PreparedSequenceIndex.build(enumerate(settings["norms"]))


def scan_partition(task: list, settings: dict) -> dict:
    """Write every peptide occurrence in one FASTA partition.

    Parameters
    ----------
    task : list
        Source name (``baseline`` or ``uhgp100``) and partition index.
    settings : dict
        Scan settings: ``references``, ``norms``, ``parts`` and ``partition_bytes``.

    Returns
    -------
    dict
        Partition match file, matched-member FASTA and record, residue and
        match counts.
    """
    source, partition = task
    started = time.monotonic()
    index = forkserver_scan.shared_index()
    norms = settings["norms"]
    directory = Path(settings["parts"])
    output = directory / f"{source}_{partition}.parquet"
    member_file = directory / f"members_{partition}.fasta" if source == "uhgp100" else None
    rows, members = [], []
    records = hits = residues = 0
    records_path = Path(settings["references"][source])
    with pq.ParquetWriter(output, HIT_SCHEMA, compression="zstd") as writer:
        for header, sequence in forkserver_scan.read_fasta_partition(
            records_path, partition, settings["partition_bytes"]
        ):
            protein_id = header.split()[0]
            matched = False
            for query_id, start, end in index.occurrences(sequence):
                rows.append(
                    {
                        "norm": norms[query_id],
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
                if len(rows) >= HIT_BATCH_ROWS:
                    writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
                    rows.clear()
            if matched:
                members.append(f">{header}\n{sequence}\n")
            records += 1
            residues += len(sequence)
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
    if member_file:
        member_file.write_text("".join(members))
    return {
        "partition": partition,
        "records": records,
        "residues": residues,
        "hits": hits,
        "elapsed_seconds": time.monotonic() - started,
        "output": str(output),
        "members": str(member_file) if member_file else None,
    }


def _merge(source: str, output: Path, reference: Path, parts: list[dict], queries: int) -> tuple[set[str], dict]:
    prefix = 0
    found = set()
    with pq.ParquetWriter(output / f"{source}_hits.parquet", HIT_SCHEMA, compression="zstd") as writer:
        for part in parts:
            table = pq.read_table(part["output"], schema=HIT_SCHEMA)
            table = table.set_column(2, "record_index", pc.add(table["record_index"], prefix))
            found.update(pc.unique(table["norm"]).to_pylist())
            writer.write_table(table)
            prefix += part["records"]
    if source == "uhgp100":
        with (output / "members.fasta").open("xb") as destination:
            for part in parts:
                with Path(part["members"]).open("rb") as handle:
                    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                        destination.write(block)
    return found, {
        "reference": str(reference),
        "queries": queries,
        "records": prefix,
        "hits": sum(part["hits"] for part in parts),
        "parts": parts,
        "complete": True,
    }


@app.command()
def run(
    root: Path = typer.Option(...),
    baseline: Path = typer.Option(...),
    uhgp100: Path = typer.Option(...),
    workers: Annotated[int, typer.Option(min=1)] = 8,
    partition_bytes: Annotated[int, typer.Option(min=1)] = forkserver_scan.PARTITION_BYTES,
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
        Processes scanning FASTA partitions with one shared peptide index.
    partition_bytes : int
        FASTA bytes per partition.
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
    references = {"baseline": baseline, "uhgp100": uhgp100}
    tasks = [
        [source, partition]
        for source in SOURCES
        for partition in range(forkserver_scan.partition_count(references[source], partition_bytes))
    ]
    results = forkserver_scan.run(
        output / "execution",
        index="experiments.metaproteomics_explorations.uhgp_clustering_mapping:build_index",
        task="experiments.metaproteomics_explorations.uhgp_clustering_mapping:scan_partition",
        settings={
            "references": {source: str(path) for source, path in references.items()},
            "norms": norms,
            "parts": str(output / "parts"),
            "partition_bytes": partition_bytes,
        },
        tasks=tasks,
        workers=workers,
    )
    scans = {
        source: _merge(
            source,
            output,
            references[source],
            [result for (name, _), result in zip(tasks, results, strict=True) if name == source],
            len(norms),
        )
        for source in SOURCES
    }
    baseline_found, baseline_record = scans["baseline"]
    logger.info("Baseline scan complete: {} peptides present", len(baseline_found))
    supported, uhgp_record = scans["uhgp100"]
    candidates["exact_baseline_present"] = candidates.norm.isin(baseline_found)
    candidates["exact_uhgp100_supported"] = candidates.norm.isin(supported)
    candidates["exact_mapping_state"] = "complete"
    candidates["eligible"] = candidates.exact_uhgp100_supported & ~candidates.exact_baseline_present
    candidates.to_parquet(output / "peptides.parquet", index=False)
    candidates.loc[candidates.eligible].to_parquet(output / "eligible.parquet", index=False)
    write_json(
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
            "partition_bytes": partition_bytes,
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
