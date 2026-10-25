"""Glue the HDF converter, peptide holdout matcher, and annotated Arrow writer."""

import hashlib
import json
import multiprocessing
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import typer
from alphabase.peptide.fragment import UNANNOTATED_TYPE
from loguru import logger
from pyarrow import ipc

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS
from alphanovo.utils.arrow_splits import SplitWriter, balance_paths_by_size, finalize_dataset
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.massive_annotations import annotate_fragments
from scripts.preprocessing.convert_hdf_arrow import hdf_to_arrow
from scripts.preprocessing.filter_annotate_split import HoldoutSpec

app = typer.Typer(add_completion=False)
_LABEL_COLUMNS = ("fragment_types", "fragment_charges", "fragment_numbers")
_SPLITS = ("train", "excluded", "unsupported")


@dataclass(frozen=True)
class ConversionTask:
    """Independent group of sources sharing an output shard writer."""

    worker_id: int
    sources: list[tuple[int, Path]]
    output_root: Path
    scratch_root: Path
    exclusions: frozenset[str]
    rows_per_shard: int
    batch_rows: int
    mass_error_ppm: float
    max_length: int = 100
    max_charge: int = 10


@lru_cache(maxsize=65536)
def training_target_reason(  # noqa: PLR0913
    sequence: str, mods: str, sites: str, charge: int, max_length: int = 100, max_charge: int = 10
) -> str:
    """Return why a target cannot fit the current training vocabulary or model.

    Parameters
    ----------
    sequence, mods, sites : str
        Peptide sequence and normalized AlphaBase modification annotations.
    charge : int
        Precursor charge.
    max_length, max_charge : int
        Decoder length and precursor charge limits from the training model.

    Returns
    -------
    str
        Empty for an eligible target, otherwise its rejection reason.
    """
    assert max_length > 0
    assert max_charge > 0
    unknown = sorted({name for name in mods.split(";") if name and f"[{name}]" not in MODIFICATIONS})
    if unknown:
        return "unsupported_modification:" + ";".join(unknown)
    residues = sorted(set(sequence) - set(AMINO_ACIDS))
    if residues or not sequence:
        return "unsupported_residue:" + "".join(residues)
    encoded_length = len(sequence) + sum(int(site) <= 0 for site in sites.split(";") if site)
    if encoded_length >= max_length:
        return f"encoded_length:{encoded_length}"
    if not 1 <= charge <= max_charge:
        return f"charge:{charge}"
    return ""


def _target_reasons(table: pa.Table, task: ConversionTask) -> pa.Array:
    columns = [table[name].to_pylist() for name in ("sequence", "mods", "mod_sites", "charge")]
    reasons = [training_target_reason(*row, task.max_length, task.max_charge) for row in zip(*columns, strict=True)]
    assert len(reasons) == table.num_rows
    assert all(isinstance(reason, str) for reason in reasons)
    return pa.array(reasons, type=pa.string())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _add_training_columns(table: pa.Table, source_id: int, source: Path, row_offset: int, rt_max: float) -> pa.Table:
    table = normalize_terminal_sites(table)
    indices = np.arange(row_offset, row_offset + table.num_rows, dtype=np.int64)
    if indices.size and indices[-1] >= 1 << 32:
        raise ValueError(f"Source exceeds spectrum ID range: {source}")
    table = table.append_column("spec_idx", pa.array(source_id * (1 << 32) + indices))
    table = table.append_column("source_row_idx", pa.array(indices))
    table = table.append_column("source_file", pa.array([str(source)] * table.num_rows))
    rt = table["rt"].to_numpy(zero_copy_only=False)
    table = table.append_column("rt_norm", pa.array(rt / rt_max if rt_max > 0 else np.zeros(len(rt))))
    assert len(indices) == table.num_rows
    assert table["spec_idx"].null_count == 0
    return table


def normalize_terminal_sites(table: pa.Table) -> pa.Table:
    """Migrate residue-specific terminal sites to the current tokenizer notation.

    Parameters
    ----------
    table : pyarrow.Table
        Source peptide rows with AlphaBase modification names and sites.

    Returns
    -------
    pyarrow.Table
        Rows with residue-specific terminal modifications placed on the terminal
        residue and original annotations retained in ``source_mod_sites``.
    """
    if "source_mod_sites" in table.column_names:
        raise ValueError("Source already contains source_mod_sites; terminal-site migration must run once.")
    original = table["mod_sites"]
    normalized = []
    rows = zip(table["sequence"].to_pylist(), table["mods"].to_pylist(), original.to_pylist(), strict=True)
    for sequence, mods, sites in rows:
        names = mods.split(";") if mods else []
        positions = sites.split(";") if sites else []
        if len(names) != len(positions):
            raise ValueError(f"Modification/site count mismatch: {sequence!r}, {mods!r}, {sites!r}")
        for index, (name, raw_position) in enumerate(zip(names, positions, strict=True)):
            position = int(raw_position)
            location = name.rsplit("@", 1)[1]
            if "^" not in location:
                continue
            residue, terminal = location.split("^", 1)
            replacement = None
            if position == 0 and "N-term" in terminal:
                replacement = 1
            elif position == -1 and "C-term" in terminal:
                replacement = len(sequence)
            if replacement is not None:
                if not sequence or len(residue) != 1 or sequence[replacement - 1] != residue:
                    raise ValueError(f"Terminal modification/residue mismatch: {sequence!r}, {name!r}, {sites!r}")
                positions[index] = str(replacement)
        normalized.append(";".join(positions))
    result = table.set_column(
        table.schema.get_field_index("mod_sites"), "mod_sites", pa.array(normalized, type=original.type)
    )
    result = result.append_column("source_mod_sites", original)
    assert result.num_rows == table.num_rows
    assert result["source_mod_sites"].equals(original)
    return result


def _add_labels(table: pa.Table, *, annotate: bool, mass_error_ppm: float) -> pa.Table:
    if annotate and table.num_rows:
        precursor = table.select(["sequence", "mods", "mod_sites", "charge", "nAA"]).to_pandas()
        mzs = [np.asarray(row, dtype=np.float32) for row in table["mzs"].to_pylist()]
        labels = annotate_fragments(precursor, mzs, mass_error_ppm)
        arrays = {name: [row[name] for row in labels] for name in _LABEL_COLUMNS}
    else:
        lengths = pc.list_value_length(table["mzs"]).to_pylist()
        arrays = {
            name: [np.full(length, UNANNOTATED_TYPE, dtype=np.uint8) for length in lengths] for name in _LABEL_COLUMNS
        }
    for name in _LABEL_COLUMNS:
        table = table.append_column(name, pa.array(arrays[name], type=pa.list_(pa.uint8())))
    assert all(name in table.column_names for name in _LABEL_COLUMNS)
    assert all(table[name].null_count == 0 for name in _LABEL_COLUMNS)
    return table


def _write_splits(
    table: pa.Table, excluded: np.ndarray, task: ConversionTask, writers: dict[str, SplitWriter]
) -> tuple[dict[str, int], Counter[str]]:
    reasons = _target_reasons(table, task)
    table = table.append_column("training_rejection_reason", reasons)
    unsupported = pc.not_equal(reasons, "").to_numpy(zero_copy_only=False) & ~excluded
    rejections = Counter(table.filter(pa.array(unsupported))["training_rejection_reason"].to_pylist())
    counts = {}
    masks = (("train", ~excluded & ~unsupported), ("excluded", excluded), ("unsupported", unsupported))
    for split, mask in masks:
        subset = _add_labels(
            table.filter(pa.array(mask)), annotate=split == "train", mass_error_ppm=task.mass_error_ppm
        )
        if split not in writers:
            writers[split] = SplitWriter(task.output_root / split, subset.schema, task.rows_per_shard, task.worker_id)
        writers[split].add(subset)
        counts[split] = subset.num_rows
    assert sum(counts.values()) == table.num_rows
    assert sum(rejections.values()) == counts["unsupported"]
    return counts, rejections


def _convert_file(source: tuple[int, Path], task: ConversionTask, writers: dict[str, SplitWriter]) -> dict[str, Any]:
    source_id, path = source
    before = path.stat()
    started = time.monotonic()
    counts = dict.fromkeys(_SPLITS, 0)
    unsupported_reasons: Counter[str] = Counter()
    holdout = HoldoutSpec("excluded", "sequences", task.exclusions)
    with TemporaryDirectory(prefix=f"massive-{source_id}-", dir=task.scratch_root) as directory:
        converted = Path(directory)
        local_source = converted / path.name
        shutil.copyfile(path, local_source)
        digest = _sha256(local_source)
        staged_at = time.monotonic()
        hdf_to_arrow(local_source, converted, split_name="source", rows_per_shard=task.batch_rows, overwrite=False)
        shards = sorted((converted / "source").glob("data-*-of-*.arrow"))
        rt_max = 0.0
        for shard in shards:
            with pa.memory_map(str(shard), "r") as handle:
                table = ipc.open_stream(handle).read_all()
                rt_max = max(rt_max, float(pc.max(table["rt"]).as_py()))
        rows = 0
        for shard in shards:
            with pa.memory_map(str(shard), "r") as handle:
                table = ipc.open_stream(handle).read_all()
                table = _add_training_columns(table, source_id, path, rows, rt_max)
                rows += table.num_rows
                excluded = holdout.match(table)
                batch_counts, batch_rejections = _write_splits(table, excluded, task, writers)
                unsupported_reasons.update(batch_rejections)
                for split in _SPLITS:
                    counts[split] += batch_counts[split]
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    assert rows == sum(counts.values())
    return {
        "path": str(path),
        "source_id": source_id,
        "sha256": digest,
        "size_bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "rows": rows,
        "counts": counts,
        "unsupported_reasons": dict(unsupported_reasons),
        "rt_max_available": rt_max,
        "seconds": time.monotonic() - started,
        "stage_and_hash_seconds": staged_at - started,
    }


def _convert_worker(task: ConversionTask) -> dict[str, Any]:
    configure_logging(task.output_root / f"worker-{task.worker_id:04d}.log")
    # The converter logs per chunk; grouped workers report progress per source instead.
    logger.disable("scripts.preprocessing.convert_hdf_arrow")
    writers: dict[str, SplitWriter] = {}
    receipt_path = task.output_root / f"sources-{task.worker_id:04d}.jsonl"
    with receipt_path.open("x") as receipt:
        try:
            for index, source in enumerate(task.sources):
                result = _convert_file(source, task, writers)
                receipt.write(json.dumps(result) + "\n")
                receipt.flush()
                if index % 100 == 0 or index + 1 == len(task.sources):
                    logger.info(
                        "Worker {}: {}/{} source files; {} training rows",
                        task.worker_id,
                        index + 1,
                        len(task.sources),
                        writers["train"].rows_written,
                    )
        finally:
            for writer in writers.values():
                writer.close()
    assert writers
    assert receipt_path.is_file()
    return {
        "paths": {split: writer.paths for split, writer in writers.items()},
        "counts": {split: writer.rows_written for split, writer in writers.items()},
        "schema": writers["train"].schema,
    }


def _finalize(output_root: Path, results: list[dict[str, Any]], tasks: list[ConversionTask], manifest: Path) -> None:
    counts = {split: sum(result["counts"][split] for result in results) for split in _SPLITS}
    shard_paths = {split: [path for result in results for path in result["paths"][split]] for split in _SPLITS}
    finalize_dataset(output_root, results[0]["schema"], shard_paths, counts)
    sources = [path for task in tasks for _, path in task.sources]
    summary = {
        "input_dirs": sorted({str(path.parent) for path in sources}),
        "counts": counts,
        "source_files": len(sources),
        "exclusion_manifest_sha256": _sha256(manifest),
        "mass_error_ppm": tasks[0].mass_error_ppm,
        "workers": len(tasks),
        "rt_normalization": "rt/max(available source HDF RT), before exclusions",
        "excluded_annotations": "unannotated; excluded spectra must never be used for training",
        "unsupported_annotations": "unannotated; unsupported targets retained separately from training",
        "max_length": tasks[0].max_length,
        "max_charge": tasks[0].max_charge,
    }
    assert counts["train"] > 0
    assert len(sources) == len(set(sources))
    (output_root / "preparation_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Completed conversion: {}", counts)


@app.command()
def main(  # noqa: PLR0913
    input_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    exclusion_manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    scratch_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    workers: Annotated[int, typer.Option(min=1)] = 1,
    rows_per_shard: Annotated[int, typer.Option(min=1)] = 100_000,
    batch_rows: Annotated[int, typer.Option(min=1)] = 1_000,
    mass_error_ppm: Annotated[float, typer.Option(min=0)] = 20.0,
    max_source_files: Annotated[int | None, typer.Option(min=1)] = None,
    source_manifest: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    max_length: Annotated[int, typer.Option(min=1)] = 100,
    max_charge: Annotated[int, typer.Option(min=1)] = 10,
) -> None:
    """Convert a fresh corpus, retaining evaluation-overlapping spectra separately."""
    if output_root.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError("Output must be outside the source directory.")
    if scratch_root.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError("Scratch must be outside the source directory.")
    if output_root.exists():
        raise FileExistsError(f"Output already exists: {output_root}")
    manifest = json.loads(exclusion_manifest.read_text())
    if manifest["normalization"] != "bare_uppercase_L_to_I" or not manifest["sources"]:
        raise ValueError("Exclusions need normalized sequences and evaluation provenance.")
    exclusions = frozenset(manifest["sequences"])
    if not exclusions:
        raise ValueError("Evaluation exclusion set is empty.")
    if source_manifest is None:
        paths = sorted(input_dir.glob("*.hdf"))
        paths = paths[:max_source_files] if max_source_files is not None else paths
        source_ids = {path: index for index, path in enumerate(paths)}
    else:
        sources = json.loads(source_manifest.read_text())
        source_ids = {Path(item["path"]): int(item["source_id"]) for item in sources}
        if len(source_ids) != len(sources) or len(set(source_ids.values())) != len(sources):
            raise ValueError("Source manifest contains duplicate paths or source IDs.")
        paths = sorted(source_ids)
        if any(path.parent.resolve() != input_dir.resolve() for path in paths):
            raise ValueError("Source manifest entries must belong to input-dir.")
    if not paths:
        raise FileNotFoundError(f"No MASSIVE HDF inputs in {input_dir}")
    output_root.mkdir(parents=True)
    configure_logging(output_root / "prepare_massive.log")
    (output_root / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2))
    tasks = [
        ConversionTask(
            index,
            [(source_ids[path], path) for path in group],
            output_root,
            scratch_root,
            exclusions,
            rows_per_shard,
            batch_rows,
            mass_error_ppm,
            max_length,
            max_charge,
        )
        for index, group in enumerate(balance_paths_by_size(paths, workers))
    ]
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=multiprocessing.get_context("spawn")) as pool:
        results = [future.result() for future in as_completed([pool.submit(_convert_worker, task) for task in tasks])]
    _finalize(output_root, results, tasks, exclusion_manifest)


if __name__ == "__main__":
    app()
