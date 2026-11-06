"""Find every exact peptide occurrence in the baseline and UHGP100 protein FASTAs.

Reads the peptides credited only to appended AlphaNovo entries from
``population/peptides.parquet``. Worker processes scan fixed-size partitions of
both FASTAs with one shared peptide index (see ``forkserver_scan``), keeping
repeated protein records, overlapping matches and their positions. Isoleucine
and leucine match each other.

Writes one match table per FASTA, the matched UHGP100 proteins and the peptides
found in UHGP100 but absent from the searched baseline.
"""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from experiments.metaproteomics_explorations import forkserver_scan
from experiments.metaproteomics_explorations.prepared_sequence_mapping import PreparedSequenceIndex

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
        Match file, matched-protein FASTA and number of protein records of the partition.
    """
    source, partition = task
    index = forkserver_scan.shared_index()
    norms = settings["norms"]
    rows, members = [], []
    records = forkserver_scan.read_fasta_partition(
        Path(settings["references"][source]), partition, settings["partition_bytes"]
    )
    record = -1
    for record, (header, sequence) in enumerate(records):
        occurrences = list(index.occurrences(sequence))
        for query_id, start, end in occurrences:
            rows.append((norms[query_id], header.split()[0], record, start, end, sequence[start:end], source))
        if occurrences and source == "uhgp100":
            members.append(f">{header}\n{sequence}\n")
    parts = Path(settings["parts"])
    output = parts / f"{source}_{partition}.parquet"
    pq.write_table(
        pa.Table.from_pylist([dict(zip(HIT_SCHEMA.names, row, strict=True)) for row in rows], schema=HIT_SCHEMA), output
    )
    member_file = parts / f"{source}_{partition}.fasta"
    member_file.write_text("".join(members))
    return {"output": str(output), "members": str(member_file), "records": record + 1}


def _merge(source: str, output: Path, parts: list[dict]) -> set[str]:
    tables, offset = [], 0
    for part in parts:
        table = pq.read_table(part["output"], schema=HIT_SCHEMA)
        tables.append(table.set_column(2, "record_index", pc.add(table["record_index"], offset)))
        offset += part["records"]
    hits = pa.concat_tables(tables)
    pq.write_table(hits, output / f"{source}_hits.parquet", compression="zstd")
    if source == "uhgp100":
        with (output / "members.fasta").open("x") as destination:
            for part in parts:
                destination.write(Path(part["members"]).read_text())
    return set(pc.unique(hits["norm"]).to_pylist())


def run(
    *, root: Path, baseline: Path, uhgp100: Path, workers: int, partition_bytes: int = forkserver_scan.PARTITION_BYTES
) -> None:
    """Find the accepted appended-entry peptides in both protein FASTAs.

    Parameters
    ----------
    root : Path
        Analysis directory containing ``population/peptides.parquet``.
    baseline : Path
        Protein FASTA of the reference-only database search.
    uhgp100 : Path
        UHGP-100 FASTA.
    workers : int
        Processes scanning FASTA partitions with one shared peptide index.
    partition_bytes : int
        FASTA bytes per partition.
    """
    population = pd.read_parquet(root / "population/peptides.parquet")
    candidates = population.loc[population.accepted_an_plus & population.appended_assignment].copy()
    norms = sorted(candidates.norm.unique())
    output = root / "mapping"
    (output / "parts").mkdir(parents=True)
    logger.info("Scanning {} accepted appended peptides against the baseline and UHGP100", len(norms))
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
    found = {
        source: _merge(
            source, output, [result for (name, _), result in zip(tasks, results, strict=True) if name == source]
        )
        for source in SOURCES
    }
    candidates["exact_baseline_present"] = candidates.norm.isin(found["baseline"])
    candidates["exact_uhgp100_supported"] = candidates.norm.isin(found["uhgp100"])
    candidates["eligible"] = candidates.exact_uhgp100_supported & ~candidates.exact_baseline_present
    candidates.to_parquet(output / "peptides.parquet", index=False)
    candidates.loc[candidates.eligible].to_parquet(output / "eligible.parquet", index=False)
    logger.info("Exact mapping: {} eligible distinct peptides", int(candidates.eligible.sum()))
