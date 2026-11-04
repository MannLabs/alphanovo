"""Search prepared peptide sequences and unresolved residue groups in FASTAs.

Inputs are the prepared peptide searches and the configured reference FASTAs.
Each FASTA is cut into fixed-size byte partitions of whole protein records (see
``forkserver_scan``), and each partition is read in chunks of protein residues.
Worker processes share one sequence index and one residue-group index, built
once, and check every protein chunk against every searchable peptide. Each
partition writes its peptide-to-protein matches with protein IDs, headers and,
for UniRef100, the cluster TaxID, then a completion record. A rerun skips
partitions with a completion record for the same partition size.
"""

import fcntl
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import forkserver_scan
from experiments.metaproteomics_explorations.isobaric_taxonomy import uniref_taxonomy_id
from experiments.metaproteomics_explorations.package_mapping_queries import (
    POLICY,
    QUERY_SCHEMA,
    SEQUENCE_MATCHING_RELATION,
)
from experiments.metaproteomics_explorations.prepared_bag_mapping import PreparedBagIndex
from experiments.metaproteomics_explorations.prepared_sequence_mapping import PreparedSequenceIndex
from experiments.metaproteomics_explorations.relations import publish, read_json, write_json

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


@dataclass(frozen=True, slots=True)
class QueryIndices:
    """Peptide-query indexes shared by scan workers.

    Attributes
    ----------
    sequence : PreparedSequenceIndex
        Index of peptide sequence queries.
    bag : PreparedBagIndex
        Index of peptide queries containing unresolved residue groups.
    """

    sequence: PreparedSequenceIndex
    bag: PreparedBagIndex


def _query_batches(path: Path, *, kind: str | None = None, searchable_only: bool = False) -> Iterator[pa.RecordBatch]:
    previous = 0
    with pq.ParquetFile(path) as parquet:
        if not parquet.schema_arrow.equals(QUERY_SCHEMA):
            raise ValueError("Prepared queries must use the typed query schema")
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


def query_rows(path: Path, *, kind: str | None = None, searchable_only: bool = False) -> Iterator[tuple]:
    """Read peptide searches in increasing query-ID order.

    Parameters
    ----------
    path : Path
        Prepared query Parquet file.
    kind : str or None
        Select literal sequences or unresolved residue groups; None reads both.
    searchable_only : bool
        Skip groups without enough resolved residues to search reliably.

    Yields
    ------
    tuple
        Query ID, search kind, sequence/pattern and whether it can be searched.
    """
    for batch in _query_batches(path, kind=kind, searchable_only=searchable_only):
        yield from zip(*(batch.column(name).to_pylist() for name in QUERY_SCHEMA.names), strict=True)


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
    counts = dict.fromkeys(("total", "searchable", "unsearchable", "sequence", "bag"), 0)
    for batch in _query_batches(path):
        searchable = pc.sum(pc.cast(batch.column("searchable"), pa.int64())).as_py()
        counts["total"] += len(batch)
        counts["searchable"] += searchable
        counts["unsearchable"] += len(batch) - searchable
        for kind in ("sequence", "bag"):
            counts[kind] += pc.sum(pc.cast(pc.equal(batch.column("kind"), kind), pa.int64())).as_py()
    return {"counts": counts}


def build_indices(settings: dict) -> QueryIndices:
    """Build the sequence and residue-group indexes from the prepared queries.

    Parameters
    ----------
    settings : dict
        Scan settings with the prepared ``queries`` Parquet path.

    Returns
    -------
    QueryIndices
        Indexes of all searchable queries.
    """
    path = Path(settings["queries"])
    indices = {
        kind: index.build(
            (query_id, value) for query_id, _, value, _ in query_rows(path, kind=kind, searchable_only=True)
        )
        for kind, index in (("sequence", PreparedSequenceIndex), ("bag", PreparedBagIndex))
    }
    return QueryIndices(**indices)


def _chunks(path: Path, reference: str, partition: int, settings: dict) -> Iterator[tuple[dict, dict, int]]:
    fasta, headers, residues = {}, {}, 0
    records = forkserver_scan.read_fasta_partition(path, partition, settings["partition_bytes"])
    for ordinal, (header, sequence) in enumerate(records):
        record_id = f"{reference}/{partition}/{ordinal}"
        fasta[record_id], headers[record_id] = normalize_peptide_sequence(sequence), header
        residues += len(sequence)
        if residues >= settings["chunk_residues"]:
            yield fasta, headers, residues
            fasta, headers, residues = {}, {}, 0
    if fasta:
        yield fasta, headers, residues


def _match_chunk(reference: str, fasta: dict[str, str], headers: dict[str, str]) -> Iterator[dict]:
    indices = forkserver_scan.shared_index()
    proteins = {}
    for index in (indices.sequence, indices.bag):
        for query_id, record_id in index.iter_hits(fasta, normalizer=str):
            header = headers[record_id]
            if record_id not in proteins:
                proteins[record_id] = (
                    header.split(maxsplit=1)[0],
                    uniref_taxonomy_id(header) if reference == "uniref100" else None,
                )
            protein_id, taxid = proteins[record_id]
            yield {
                "query_id": query_id,
                "protein_id": protein_id,
                "record_id": record_id,
                "header": header,
                "taxid": taxid,
            }


def paths(output: Path, reference: str, partition: int) -> tuple[Path, Path]:
    """Return the match file and completion record of one partition.

    Parameters
    ----------
    output : Path
        Scan directory.
    reference : str
        Reference name.
    partition : int
        Partition index.

    Returns
    -------
    tuple[Path, Path]
        Parquet match file and JSON completion record.
    """
    directory = output / "parts" / reference
    return directory / f"{partition:06d}.parquet", directory / f"{partition:06d}.complete.json"


def scan_partition(task: list, settings: dict) -> dict:
    """Write all peptide matches in one reference partition.

    Parameters
    ----------
    task : list
        Reference name and partition index.
    settings : dict
        Scan settings: ``output``, ``references``, ``partition_bytes`` and
        ``chunk_residues``.

    Returns
    -------
    dict
        Completion record with record, residue, chunk and match counts.
    """
    reference, partition = task
    started = time.monotonic()
    destination, marker = paths(Path(settings["output"]), reference, partition)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_name(f".{destination.name}.partial")
    shard = {"reference": reference, "partition": partition, "partition_bytes": settings["partition_bytes"]}
    shard.update(records=0, residues=0, chunks=0, hit_count=0)
    with pq.ParquetWriter(staged, HIT_SCHEMA, compression="zstd") as writer:
        for fasta, headers, residues in _chunks(
            Path(settings["references"][reference]), reference, partition, settings
        ):
            rows = list(_match_chunk(reference, fasta, headers))
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA))
            shard["records"] += len(fasta)
            shard["residues"] += residues
            shard["chunks"] += 1
            shard["hit_count"] += len(rows)
    publish(staged, destination)
    shard.update(output=str(destination.resolve()), elapsed_seconds=time.monotonic() - started)
    write_json(marker, shard)
    return shard


def completed_partitions(output: Path, partition_counts: dict[str, int], partition_bytes: int) -> dict:
    """Read the completion records of a scan directory.

    Parameters
    ----------
    output : Path
        Scan directory.
    partition_counts : dict of str to int
        Partitions per reference for ``partition_bytes``.
    partition_bytes : int
        Partition size of the current scan.

    Returns
    -------
    dict
        Completion records keyed by ``(reference, partition)``.

    Raises
    ------
    ValueError
        If a record was written for another partition size or lies outside the grid.
    """
    completed = {}
    for path in sorted((output / "parts").glob("*/*.complete.json")):
        shard = read_json(path)
        if shard["partition_bytes"] != partition_bytes:
            raise ValueError(
                f"Completion record {path} uses {shard['partition_bytes']}-byte partitions, not {partition_bytes}"
            )
        key = (shard["reference"], shard["partition"])
        if not 0 <= key[1] < partition_counts[key[0]]:
            raise ValueError(f"Completion outside the reference partition grid: {path}")
        completed[key] = shard
    return completed


def scan(  # noqa: PLR0913 -- explicit input and resource controls
    prepared: Path,
    output: Path,
    workers: int,
    *,
    partition_bytes: int = forkserver_scan.PARTITION_BYTES,
    chunk_residues: int = 4 * 1024**2,
    progress_seconds: float = 60.0,
    selected_partitions: list[int] | None = None,
) -> dict:
    """Match all peptide queries against each configured protein reference.

    Parameters
    ----------
    prepared : Path
        Directory containing prepared peptide queries, or its PREPARATION.json.
    output : Path
        Directory for match files, partition completion records and SCAN.json.
    workers : int
        Number of worker processes.
    partition_bytes : int
        FASTA bytes per partition. A resumed scan must use the same value.
    chunk_residues : int
        Protein residues matched together inside one worker.
    progress_seconds : float
        Interval between progress messages.
    selected_partitions : list[int] or None, optional
        Scan only these partition indices. A subset never reports complete
        coverage of the references.

    Returns
    -------
    dict
        Contents of SCAN.json, including match-file paths and the completion
        record of each scanned partition.
    """
    started = time.monotonic()
    if min(workers, chunk_residues, progress_seconds) <= 0:
        raise ValueError("Workers, chunk size and progress interval must be positive")
    prepared = Path(prepared).resolve()
    preparation_path = prepared / "PREPARATION.json" if prepared.is_dir() else prepared
    preparation = read_json(preparation_path)
    references = {reference: preparation["references"][reference] for reference in REFERENCES}
    for path in references.values():
        if Path(path).suffix.lower() in {".gz", ".bz2", ".xz", ".zst"}:
            raise ValueError(f"Byte partition scanning requires an uncompressed FASTA: {path}")
    counts = {name: forkserver_scan.partition_count(Path(path), partition_bytes) for name, path in references.items()}
    full_grid = {(reference, partition) for reference in REFERENCES for partition in range(counts[reference])}
    requested = (
        full_grid if selected_partitions is None else {key for key in full_grid if key[1] in set(selected_partitions)}
    )
    if not requested:
        raise ValueError("Selected partitions do not intersect any reference partition grid")
    coverage = query_coverage(Path(preparation["files"]["queries.parquet"]))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "queries": preparation["files"]["queries.parquet"],
        "references": references,
        "output": str(output),
        "partition_bytes": partition_bytes,
        "chunk_residues": chunk_residues,
    }
    with (output / ".scan.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another scan owns {output}") from error
        completed = completed_partitions(output, counts, partition_bytes)
        resumed = len(completed)
        pending = sorted(requested - completed.keys(), key=lambda key: (REFERENCES.index(key[0]), key[1]))

        def record(*, finished: bool) -> dict:
            result = {
                "schema": "package_mapping_scan",
                "scientific_model": SEQUENCE_MATCHING_RELATION,
                "policy": POLICY,
                "preparation": str(preparation_path),
                "references": references,
                "complete": finished and requested == full_grid and set(completed) == full_grid,
                "probe": requested != full_grid,
                "query_coverage": coverage,
                "partition_bytes": partition_bytes,
                "partition_counts": counts,
                "chunk_residues": chunk_residues,
                "workers": workers,
                "resumed_partitions": resumed,
                "shards": [completed[key] for key in sorted(completed)],
                "elapsed_seconds": time.monotonic() - started,
            }
            write_json(output / "SCAN.json", result)
            return result

        record(finished=False)
        if pending:
            for shard in forkserver_scan.run(
                output / "executions" / str(time.time_ns()),
                index="experiments.metaproteomics_explorations.package_mapping_scan:build_indices",
                task="experiments.metaproteomics_explorations.package_mapping_scan:scan_partition",
                settings=settings,
                tasks=[list(key) for key in pending],
                workers=workers,
                progress_seconds=progress_seconds,
            ):
                completed[shard["reference"], shard["partition"]] = shard
        return record(finished=True)
