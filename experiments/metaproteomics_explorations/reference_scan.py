"""Find the reference proteins that contain each prepared peptide query.

A query is either an I/L-normalized sequence (a peptide, one of its
mass-equivalent alternatives or a carbamidomethylated-cysteine alternative) or
a residue-bag pattern whose bracketed residues may occur in any order. Each
reference FASTA is cut into byte partitions (see ``forkserver_scan``), and worker
processes that share one sequence index and one bag index write the queries
found in each partition. UniRef100 matches also keep the cluster TaxID and
whether the cluster representative is a human protein.
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import forkserver_scan
from experiments.metaproteomics_explorations.ncbi_taxonomy import uniref_taxonomy_id
from experiments.metaproteomics_explorations.prepared_bag_mapping import PreparedBagIndex
from experiments.metaproteomics_explorations.prepared_sequence_mapping import PreparedSequenceIndex

REFERENCES = ("uniref100", "uhgp90", "human", "crap")
HUMAN_REPRESENTATIVE = r"(?:^| )RepID=[^ ]+_HUMAN(?: |$)"


def build_indices(settings: dict) -> tuple[PreparedSequenceIndex, PreparedBagIndex]:
    """Build the sequence and residue-bag indexes of the searchable queries.

    Parameters
    ----------
    settings : dict
        Scan settings with the prepared ``queries`` Parquet path. The file is
        read without Arrow threads, because the forkserver must stay
        single-threaded to fork safely.

    Returns
    -------
    tuple[PreparedSequenceIndex, PreparedBagIndex]
        Indexes of the searchable sequence and bag queries.
    """
    with pq.ParquetFile(settings["queries"]) as parquet:
        queries = parquet.read(use_threads=False).to_pandas(use_threads=False)
    queries = queries.loc[queries["searchable"]]
    return tuple(
        index.build(zip(selected["query_id"].tolist(), selected["value"].tolist(), strict=True))
        for kind, index in (("sequence", PreparedSequenceIndex), ("bag", PreparedBagIndex))
        for selected in [queries.loc[queries["kind"].eq(kind)]]
    )


def _chunks(path: Path, partition: int, settings: dict) -> tuple[list[str], list[dict[int, str]]]:
    headers, chunks, chunk, residues = [], [], {}, 0
    for header, sequence in forkserver_scan.read_fasta_partition(path, partition, settings["partition_bytes"]):
        chunk[len(headers)] = normalize_peptide_sequence(sequence)
        headers.append(header)
        residues += len(sequence)
        if residues >= settings["chunk_residues"]:
            chunks.append(chunk)
            chunk, residues = {}, 0
    return headers, [*chunks, chunk] if chunk else chunks


def scan_partition(task: list, settings: dict) -> str:
    """Write the queries found in one reference partition.

    Parameters
    ----------
    task : list
        Reference name and partition index.
    settings : dict
        ``output``, ``references``, ``partition_bytes`` and ``chunk_residues``.

    Returns
    -------
    str
        Parquet file with ``query_id``, and for UniRef100 also ``taxid`` and
        ``human_representative``, one row per distinct combination.
    """
    reference, partition = task
    headers, chunks = _chunks(Path(settings["references"][reference]), partition, settings)
    hits = pd.DataFrame(
        [
            hit
            for chunk in chunks
            for index in forkserver_scan.shared_index()
            for hit in index.iter_hits(chunk, normalizer=str)
        ],
        columns=["query_id", "record"],
        dtype="int64",
    )
    if reference == "uniref100":
        records = pd.DataFrame({"header": headers}).iloc[hits["record"].unique()]
        records["taxid"] = records["header"].map(uniref_taxonomy_id).astype("int64")
        records["human_representative"] = records["header"].str.contains(HUMAN_REPRESENTATIVE)
        hits = hits.join(records[["taxid", "human_representative"]], on="record")
    output = Path(settings["output"]) / reference / f"{partition:06d}.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    hits.drop(columns="record").drop_duplicates().to_parquet(output, index=False)
    return str(output)


def scan(queries: Path, references: dict[str, str], output: Path, workers: int, chunk_residues: int) -> dict:
    """Search every searchable query against every partition of each reference.

    Parameters
    ----------
    queries : Path
        Prepared query Parquet file.
    references : dict of str to str
        Uncompressed FASTA path per name in ``REFERENCES``.
    output : Path
        New directory receiving ``<reference>/<partition>.parquet``.
    workers : int
        Worker processes.
    chunk_residues : int
        Protein residues matched together inside one worker.

    Returns
    -------
    dict
        Match-file paths per reference.
    """
    settings = {
        "queries": str(queries),
        "references": {name: str(references[name]) for name in REFERENCES},
        "output": str(output),
        "partition_bytes": forkserver_scan.PARTITION_BYTES,
        "chunk_residues": chunk_residues,
    }
    tasks = [
        [name, partition]
        for name in REFERENCES
        for partition in range(forkserver_scan.partition_count(Path(references[name])))
    ]
    paths = forkserver_scan.run(
        Path(output) / "execution",
        index="experiments.metaproteomics_explorations.reference_scan:build_indices",
        task="experiments.metaproteomics_explorations.reference_scan:scan_partition",
        settings=settings,
        tasks=tasks,
        workers=workers,
    )
    return {
        name: [path for (reference, _), path in zip(tasks, paths, strict=True) if reference == name]
        for name in REFERENCES
    }
