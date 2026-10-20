"""Deterministic reference partitions around the same complete screening engine."""

import atexit
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.reinjection_cohort import screen_cohort
from experiments.metaproteomics_explorations.validation import require as _require

_OPEN: dict[str, screen.ReferenceIndex] = {}
_CONTEXTS = ExitStack()


def _record(path: Path, payload: dict) -> None:
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def prepare_partitions(fasta_path: Path, destination: Path, shards: int) -> dict:
    """Partition every original FASTA record once, preserving its bytes and ID.

    Parameters
    ----------
    fasta_path : Path
        Configured baseline FASTA.
    destination : Path
        Already reserved stage directory. Scientific outputs must not exist.
    shards : int
        Number of deterministic record-ordinal modulo partitions.

    Returns
    -------
    dict
        Input path, record counts and paths of every emitted partition.
    """
    _require(not shards < 1, "Reference partition count must be positive")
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
                    _require(not line.strip(), "Nonblank FASTA content before its first record")
                else:
                    outputs[active].write(line)
    _require(records > 0, "Empty reference input")
    payload = {
        "status": "complete",
        "input": str(fasta_path.resolve()),
        "shards": shards,
        "records": records,
        "partition_rule": "zero-based original FASTA record ordinal modulo shards",
        "partitions": [
            {"shard": shard, "records": counts[shard], "fasta": str(path.resolve())} for shard, path in enumerate(paths)
        ],
    }
    _record(destination / "PARTITIONS.json", payload)
    return payload


def build_partition(  # noqa: PLR0913 -- explicit frozen partition, chemistry and memory budget
    partition_manifest: Path,
    shard: int,
    destination: Path,
    settings: screen.ScreenSettings,
    *,
    native_digest: Path,
    memory_bytes: int = 256 * 1024**2,
) -> dict:
    """Build one exclusive file index with the unchanged package-derived engine."""
    partitioning = json.loads(partition_manifest.read_text())
    _require(
        partitioning["status"] == "complete" and 0 <= shard < partitioning["shards"],
        "Invalid or incomplete reference partition manifest",
    )
    part = partitioning["partitions"][shard]
    _require(part["shard"] == shard, "Reference partition ordering changed")
    metadata = screen.build_reference_index(
        [Path(part["fasta"])],
        destination,
        settings,
        native_digest=native_digest,
        memory_bytes=memory_bytes,
    )
    _require(metadata["proteins"] == part["records"], "Reference index did not consume every assigned FASTA record")
    return metadata


def merge_partitions(partition_manifest: Path, index_root: Path, settings: screen.ScreenSettings) -> Path:
    """Publish aggregate coverage only after all independently completed indexes agree.

    Each ``partitions/N/COMPLETE.json`` must have ``binding.partitioning``,
    ``binding.settings``, ``binding.shard``, ``coverage`` and ``outputs.index``.
    """
    partitioning = json.loads(partition_manifest.read_text())
    _require(partitioning["status"] == "complete", "Reference partition preparation is incomplete")
    parts: list[dict] = []
    for shard in range(partitioning["shards"]):
        path = index_root / "partitions" / str(shard) / "COMPLETE.json"
        value = json.loads(path.read_text())
        _require(
            value["binding"]["partitioning"] == str(partition_manifest.resolve())
            and value["binding"]["settings"] == asdict(settings)
            and (value["binding"]["shard"] == shard),
            "Reference shard belongs to different inputs, settings or partition",
        )
        index_path = value["outputs"]["index"]
        metadata = screen.reference_index_metadata(Path(index_path))
        _require(
            metadata == value["coverage"]
            and metadata["status"] == "complete"
            and (metadata["settings"] == asdict(settings))
            and metadata["inputs"] == [partitioning["partitions"][shard]["fasta"]]
            and metadata["proteins"] == partitioning["partitions"][shard]["records"],
            "Reference partition coverage or input differs",
        )
        parts.append(
            {
                "shard": shard,
                "index": index_path,
                "metadata": metadata,
                "completion": str(path.resolve()),
            }
        )
    _require(
        not any(part["metadata"]["native_digest"] != parts[0]["metadata"]["native_digest"] for part in parts),
        "Reference partitions use different native digestion definitions",
    )
    metadata = {
        "status": "complete",
        "inputs": [partitioning["input"]],
        "settings": asdict(settings),
        "native_digest": parts[0]["metadata"]["native_digest"],
        "proteins": sum(part["metadata"]["proteins"] for part in parts),
        "occurrences": sum(part["metadata"]["occurrences"] for part in parts),
        "nonstandard_proteins": sum(part["metadata"]["nonstandard_proteins"] for part in parts),
        "excluded_nonstandard_intervals": sum(part["metadata"]["excluded_nonstandard_intervals"] for part in parts),
        "declared_alphabet": parts[0]["metadata"]["declared_alphabet"],
        "unsupported_reference_residues": sorted(
            {residue for part in parts for residue in part["metadata"]["unsupported_reference_residues"]}
        ),
        "partitions": parts,
        "partitioning": str(partition_manifest.resolve()),
    }
    _require(
        metadata["proteins"] == partitioning["records"],
        "Aggregate reference coverage differs from the frozen baseline",
    )
    path = index_root / "reference.json"
    if path.exists():
        _require(
            json.loads(path.read_text()) == metadata,
            "Existing aggregate reference proof differs from current completed partitions",
        )
        return path
    _record(path, metadata)
    return path


def reference_metadata(path: Path) -> dict:
    """Read aggregate scientific coverage and configured partition paths."""
    value = screen.reference_index_metadata(path)
    partitioning = json.loads(Path(value["partitioning"]).read_text())
    _require(
        partitioning["status"] == "complete"
        and len(value["partitions"]) == partitioning["shards"]
        and (value["proteins"] == partitioning["records"])
        and (value["inputs"] == [partitioning["input"]]),
        "Reference partitions do not cover the frozen baseline",
    )
    _require(
        not any(
            part["metadata"]["status"] != "complete" or part["metadata"]["settings"] != value["settings"]
            for part in value["partitions"]
        ),
        "Reference partition scientific coverage differs",
    )
    return value


def _close_indexes() -> None:
    try:
        _CONTEXTS.close()
    finally:
        _OPEN.clear()


atexit.register(_close_indexes)


def _opened(path: Path) -> screen.ReferenceIndex:
    key = str(path.resolve())
    if key not in _OPEN:
        reference_metadata(path)
        with ExitStack() as opening:
            reader = opening.enter_context(screen.ReferenceIndex(path))
            _CONTEXTS.enter_context(opening.pop_all())
            _OPEN[key] = reader
    return _OPEN[key]


def screen_complete_cohort(
    observations: list[screen.ScreenObservation],
    path: Path,
    settings: screen.ScreenSettings | None = None,
) -> tuple[list[dict], dict]:
    """Screen independently owned observations through a complete shared catalog.

    Parameters
    ----------
    observations : list of ScreenObservation
        Owned source spectra, preferably contiguous in native neutral mass.
    path : Path
        Complete reference descriptor binding every occurrence index and catalog.
    settings : ScreenSettings or None
        Frozen settings; omitted settings come directly from the reference.

    Returns
    -------
    tuple of list of dict and dict
        Scientific results in input order and computational resource counters.

    Notes
    -----
    Call ``finalize_reference`` before publishing the consuming stage.
    """
    reference = _opened(path)
    selected = screen.ScreenSettings(**reference.metadata["settings"]) if settings is None else settings
    _require(asdict(selected) == reference.metadata["settings"], "Cohort settings differ from the complete reference")
    return screen_cohort(observations, reference, selected)


def finalize_reference(path: Path) -> None:
    """Close every cached reference reader after consuming the supplied domain."""
    try:
        _opened(path)
    finally:
        _close_indexes()


def screen_complete_reference(
    observation: screen.ScreenObservation, path: Path, settings: screen.ScreenSettings, *, deadline: float | None = None
) -> dict:
    """Screen full frozen chemistry, retaining package rewrites as separate evidence.

    Parameters
    ----------
    observation : ScreenObservation
        Independently owned source form and measured spectrum.
    path : Path
        Composite index with complete reference occurrence partitions.
    settings : ScreenSettings
        Frozen index and screening settings.
    deadline : float | None
        Absolute monotonic deadline; interrupted work is not reference absence.

    Returns
    -------
    dict
        Full-chemistry witnesses, explicit coverage and separate package fields.
    """
    return _opened(path).screen(observation, settings, deadline=deadline, full_chemistry=True)
