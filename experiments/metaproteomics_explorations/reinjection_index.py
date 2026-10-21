"""Prepare a large protein FASTA for parallel peptide searches.

The FASTA is split into smaller files without splitting any protein. Each worker
cuts its proteins into peptides using the configured enzyme and records their
masses and protein locations. A JSON file lists the resulting peptide files so
later searches can read every part of the reference.
"""

import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from experiments.metaproteomics_explorations import reinjection_screen as screen


def _record(path: Path, payload: dict) -> None:
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def prepare_partitions(fasta_path: Path, destination: Path, shards: int) -> dict:
    """Split a protein FASTA into smaller files for parallel processing.

    Parameters
    ----------
    fasta_path : Path
        Protein FASTA to split.
    destination : Path
        Directory for the smaller FASTA files and their list of paths.
    shards : int
        Number of files. Whole proteins are distributed in input order,
        cycling through the files.

    Returns
    -------
    dict
        Input path, protein counts and output FASTA paths.
    """
    if shards < 1:
        raise ValueError("Reference partition count must be positive")
    paths = [destination / f"reference_{shard:05d}.faa" for shard in range(shards)]
    counts = [0] * shards
    records = 0
    active = None
    with ExitStack() as stack:
        outputs = [stack.enter_context(path.open("xb")) for path in paths]
        with fasta_path.open("rb") as source:
            for line in source:
                if line.startswith(b">"):
                    active = records % shards
                    records += 1
                    counts[active] += 1
                if active is None:
                    if line.strip():
                        raise ValueError("FASTA content before its first protein header")
                else:
                    outputs[active].write(line)
    payload = {
        "input": str(fasta_path.resolve()),
        "shards": shards,
        "records": records,
        "partitions": [
            {"shard": shard, "records": counts[shard], "fasta": str(path.resolve())} for shard, path in enumerate(paths)
        ],
    }
    _record(destination / "PARTITIONS.json", payload)
    return payload


def build_partition(
    partition_manifest: Path,
    shard: int,
    destination: Path,
    settings: screen.ScreenSettings,
    *,
    memory_bytes: int = 256 * 1024**2,
) -> dict:
    """Cut the proteins in one file into peptides and record their masses.

    Parameters
    ----------
    partition_manifest : Path
        JSON file listing the smaller protein FASTAs.
    shard : int
        Position of this worker's FASTA in that list.
    destination : Path
        Output JSON pointing to peptide masses and protein locations.
    settings : ScreenSettings
        Enzyme, peptide lengths, missed cleavages and allowed modifications.
    memory_bytes : int
        Memory budget for sorting the peptide files.

    Returns
    -------
    dict
        Paths to the peptide files and counts of proteins and peptide locations.
    """
    partitioning = json.loads(partition_manifest.read_text())
    part = partitioning["partitions"][shard]
    return screen.build_reference_index([Path(part["fasta"])], destination, settings, memory_bytes=memory_bytes)


def merge_partitions(partition_manifest: Path, index_root: Path, settings: screen.ScreenSettings) -> Path:
    """Write one list of the peptide files produced by all workers.

    Parameters
    ----------
    partition_manifest : Path
        JSON file listing the input protein FASTAs.
    index_root : Path
        Directory containing each worker's peptide files.
    settings : ScreenSettings
        Settings used to cut proteins into peptides and calculate their masses.

    Returns
    -------
    Path
        JSON file listing all peptide files, settings and combined counts.
    """
    partitioning = json.loads(partition_manifest.read_text())
    parts = [
        {"shard": shard, "index": str((index_root / "partitions" / str(shard) / "reference.json").resolve())}
        for shard in range(partitioning["shards"])
    ]
    descriptions = [reference_metadata(Path(part["index"])) for part in parts]
    metadata = {
        "inputs": [partitioning["input"]],
        "settings": asdict(settings),
        **{
            field: sum(part[field] for part in descriptions)
            for field in ("proteins", "occurrences", "nonstandard_proteins", "excluded_nonstandard_intervals")
        },
        "declared_alphabet": descriptions[0]["declared_alphabet"],
        "unsupported_reference_residues": sorted(
            {residue for part in descriptions for residue in part["unsupported_reference_residues"]}
        ),
        "partitions": parts,
    }
    path = index_root / "screen_reference.json"
    _record(path, metadata)
    return path


def reference_metadata(path: Path) -> dict:
    """Read the JSON listing reference peptide files and their settings.

    Parameters
    ----------
    path : Path
        Reference JSON file.

    Returns
    -------
    dict
        Configured file paths, settings and counts.
    """
    return json.loads(path.read_text())
