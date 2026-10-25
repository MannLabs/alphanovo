"""Audit annotated training shards and exercise the current resumable loader."""

import copy
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any

import pyarrow as pa
import pyarrow.compute as pc
import torch
import typer
from alphabase.peptide.fragment import SERIES_MAPPING, UNANNOTATED_TYPE
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyarrow import ipc

import alphanovo.utils.resolvers  # noqa: F401
from alphanovo.dataset.augmentation import AugmentationConfig
from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.fragments import FRAGMENT_FIELD_COLUMNS
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.logging import configure_logging

app = typer.Typer(no_args_is_help=True)
REPOSITORY = Path(__file__).resolve().parents[2]
NORMALIZATION = "bare_uppercase_L_to_I"
REQUIRED_COLUMNS = (*ColumnConfig.default_precursor, "mzs", "intensities", *FRAGMENT_FIELD_COLUMNS)


@dataclass(frozen=True)
class _AuditContext:
    alphabet: Alphabet
    exclusions: pa.Array
    residue_pattern: str
    max_length: int
    max_charge: int
    scratch_root: Path | None


_AUDIT_CONTEXT: _AuditContext | None = None


def _fingerprint(path: Path, *, content_path: Path | None = None) -> dict[str, Any]:
    before = path.stat()
    assert path.is_file()
    content = path if content_path is None else content_path
    content_before = content.stat()
    if content_before.st_size != before.st_size:
        raise ValueError(f"Staged content size differs from source: {path}")
    digest = hashlib.sha256()
    with content.open("rb") as handle:
        for _ in range((before.st_size + 1048575) // 1048576):
            digest.update(handle.read(1048576))
    content_after = content.stat()
    if (content_before.st_size, content_before.st_mtime_ns) != (content_after.st_size, content_after.st_mtime_ns):
        raise ValueError(f"Content changed while fingerprinting: {content}")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed while fingerprinting: {path}")
    assert after.st_size == before.st_size
    return {
        "path": str(path.resolve()),
        "size_bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def _normalized(sequences: pa.Array) -> pa.Array:
    assert pa.types.is_string(sequences.type) or pa.types.is_large_string(sequences.type)
    assert sequences.null_count == 0
    return pc.replace_substring(pc.utf8_upper(pc.utf8_trim_whitespace(sequences)), pattern="L", replacement="I")


def _require(condition: pa.Array, description: str) -> None:
    assert pa.types.is_boolean(condition.type)
    if condition.null_count or not pc.all(condition).as_py():
        raise ValueError(description)
    assert condition.null_count == 0


def _read_evaluation(directory: Path) -> tuple[set[str], dict[str, Any]]:
    paths = sorted(directory.glob("data-*-of-*.arrow"))
    if not paths:
        raise FileNotFoundError(f"No evaluation Arrow shards in {directory}")
    sequences: set[str] = set()
    rows = 0
    files = []
    for path in paths:
        fingerprint = _fingerprint(path)
        with pa.memory_map(str(path), "r") as source:
            reader = ipc.open_stream(source)
            if "sequence" not in reader.schema.names:
                raise ValueError(f"Missing evaluation sequence column in {path}")
            for batch in reader:
                sequence = batch.column(batch.schema.get_field_index("sequence"))
                if sequence.null_count:
                    raise ValueError(f"Null evaluation sequences in {path}")
                sequences.update(pc.unique(_normalized(sequence)).to_pylist())
                rows += batch.num_rows
        if fingerprint != _fingerprint(path):
            raise ValueError(f"Evaluation input changed: {path}")
        files.append(fingerprint)
    assert rows > 0
    assert sequences
    return sequences, {"path": str(directory.resolve()), "rows": rows, "sequence_count": len(sequences), "files": files}


def _load_exclusions(manifest: Path | None, directories: list[Path]) -> tuple[list[str], dict[str, Any]]:
    sequences: set[str] = set()
    provenance: dict[str, Any] = {"normalization": NORMALIZATION, "sources": []}
    if manifest is not None:
        provenance["manifest"] = _fingerprint(manifest)
        data = json.loads(manifest.read_text())
        if data["normalization"] != NORMALIZATION:
            raise ValueError(f"Exclusion manifest must use {NORMALIZATION}")
        raw = pa.array(data["sequences"], type=pa.string())
        if raw.null_count or not raw.equals(_normalized(raw)):
            raise ValueError("Exclusion manifest sequences must be canonical and non-null")
        sequences.update(raw.to_pylist())
        provenance["sources"].extend(data["sources"])
    for directory in directories:
        additional, source = _read_evaluation(directory)
        sequences.update(additional)
        provenance["sources"].append(source)
    provenance["sequence_count"] = len(sequences)
    assert all(sequence == sequence.upper().replace("L", "I") for sequence in sequences)
    assert len(sequences) <= sum(source["sequence_count"] for source in provenance["sources"])
    return sorted(sequences), provenance


def _initialize_auditor(
    exclusions: list[str], max_length: int, max_charge: int, scratch_root: Path | None = None
) -> None:
    global _AUDIT_CONTEXT  # noqa: PLW0603
    assert max_length > 0
    assert max_charge > 0
    if scratch_root is not None and not scratch_root.is_dir():
        raise FileNotFoundError(f"Audit scratch directory does not exist: {scratch_root}")
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    alphabet = Alphabet()
    residues = "".join(token for token in alphabet.tok_to_idx if len(token) == 1)
    _AUDIT_CONTEXT = _AuditContext(
        alphabet,
        pa.array(exclusions, type=pa.string()),
        f"^[{re.escape(residues)}]+$",
        max_length,
        max_charge,
        scratch_root,
    )
    _validate_modifications.cache_clear()


def _initialize_auditor_from_file(
    exclusion_path: Path, max_length: int, max_charge: int, scratch_root: Path | None = None
) -> None:
    assert exclusion_path.is_file()
    exclusions = json.loads(exclusion_path.read_text())
    assert isinstance(exclusions, list)
    _initialize_auditor(exclusions, max_length, max_charge, scratch_root)


def _validate_modification_site(sequence: str, name: str, position: int) -> None:
    location = name.rsplit("@", 1)[1]
    residue = location.split("^", 1)[0]
    if position > 0:
        if residue != sequence[position - 1]:
            raise ValueError(f"Modification residue/site mismatch: {sequence!r}, {name!r}, {position}")
        if "N-term" in location and position != 1:
            raise ValueError(f"Residue N-terminal modification is not terminal: {sequence!r}")
        if "C-term" in location and position != len(sequence):
            raise ValueError(f"Residue C-terminal modification is not terminal: {sequence!r}")
    elif len(residue) == 1:
        raise ValueError(f"Residue-specific modification needs a residue site: {sequence!r}, {name!r}")
    elif (position == 0 and "N-term" not in location) or (position == -1 and "C-term" not in location):
        raise ValueError(f"Terminal modification/site mismatch: {sequence!r}, {name!r}, {position}")
    assert position >= -1
    assert position <= len(sequence)


@lru_cache(maxsize=65536)
def _validate_modifications(sequence: str, mods: str, sites: str) -> None:
    context = _AUDIT_CONTEXT
    assert context is not None
    names = mods.split(";") if mods else []
    positions = sites.split(";") if sites else []
    if len(names) != len(positions):
        raise ValueError(f"Modification/site count mismatch: {sequence!r}, {mods!r}, {sites!r}")
    occupied: set[int] = set()
    for name, raw_position in zip(names, positions, strict=True):
        position = int(raw_position)
        if not -1 <= position <= len(sequence):
            raise ValueError(f"Modification site outside peptide: {sequence!r}, {sites!r}")
        if f"[{name}]" not in context.alphabet.tok_to_idx:
            raise ValueError(f"Unsupported modification: {name!r}")
        if position > 0:
            if position in occupied:
                raise ValueError(f"Multiple modifications replace one residue: {sequence!r}, {mods!r}, {sites!r}")
            occupied.add(position)
        _validate_modification_site(sequence, name, position)
    encoded = context.alphabet.encode(sequence, mods, sites)
    if context.alphabet.unk_idx in encoded:
        raise ValueError(f"Unknown target token: {sequence!r}, {mods!r}")
    if len(encoded) + 3 > context.max_length + 2:
        raise ValueError(f"Over-length training target: {sequence!r}, {mods!r}")
    assert len(encoded) == context.alphabet.encoded_length(sequence, mods, sites)
    assert len(encoded) <= context.max_length - 1


def _validate_spectrum_identity(batch: pa.RecordBatch) -> None:
    indices = batch.column("spec_idx")
    ordered = pc.take(indices, pc.sort_indices(indices))
    if len(ordered) > 1:
        _require(pc.greater(ordered.slice(1), ordered.slice(0, len(ordered) - 1)), "Duplicate spectrum IDs in batch")
    source_columns = {"source_row_idx", "source_file"}
    available = source_columns & set(batch.schema.names)
    if available and available != source_columns:
        raise ValueError("Spectrum source identity columns must be provided together")
    if available:
        _require(
            pc.equal(pc.bit_wise_and(indices, (1 << 32) - 1), batch.column("source_row_idx")),
            "Spectrum identifier differs from its encoded source row",
        )
        identities = pa.Table.from_arrays(
            [batch.column("source_file"), pc.shift_right(indices, 32)], names=["source_file", "source_id"]
        )
        distinct = identities.group_by(["source_file", "source_id"]).aggregate([])
        if pc.count_distinct(distinct["source_file"]).as_py() != distinct.num_rows:
            raise ValueError("One source file has several encoded source IDs")
        if pc.count_distinct(distinct["source_id"]).as_py() != distinct.num_rows:
            raise ValueError("One encoded source ID identifies several source files")
    assert len(indices) == batch.num_rows
    assert indices.null_count == 0


def _validate_precursors(batch: pa.RecordBatch, context: _AuditContext) -> None:
    columns = {name: batch.column(name) for name in ColumnConfig.default_precursor}
    for name in ("spec_idx", "charge", "nAA"):
        if not pa.types.is_integer(columns[name].type):
            raise ValueError(f"Required integer precursor column has wrong dtype: {name}")
    sequence = columns["sequence"]
    _require(pc.match_substring_regex(sequence, pattern=context.residue_pattern), "Invalid peptide residues")
    _require(pc.equal(columns["nAA"], pc.utf8_length(sequence)), "nAA differs from peptide length")
    _require(pc.less_equal(columns["nAA"], context.max_length - 1), "Peptide exceeds decoder length budget")
    mz_column = "precursor_mz_observed" if "precursor_mz_observed" in batch.schema.names else "precursor_mz"
    for name in {"precursor_mz", mz_column}:
        values = batch.column(name)
        _require(pc.and_(pc.is_finite(values), pc.greater(values, 0)), f"Invalid {name}")
    charge = columns["charge"]
    _require(
        pc.and_(pc.greater_equal(charge, 1), pc.less_equal(charge, context.max_charge)), "Charge outside model range"
    )
    rt = columns["rt_norm"]
    _require(pc.and_(pc.is_finite(rt), pc.and_(pc.greater_equal(rt, 0), pc.less_equal(rt, 1))), "Invalid rt_norm")
    _require(pc.is_finite(columns["rt"]), "Non-finite retention time")
    _require(pc.greater_equal(columns["spec_idx"], 0), "Negative spectrum identifier")
    _validate_spectrum_identity(batch)
    triples = zip(sequence.to_pylist(), columns["mods"].to_pylist(), columns["mod_sites"].to_pylist(), strict=True)
    for peptide, mods, sites in set(triples):
        if mods or sites:
            _validate_modifications(peptide, mods, sites)
    assert batch.num_rows > 0
    assert all(columns[name].null_count == 0 for name in columns)


def _validate_peaks(batch: pa.RecordBatch) -> int:
    fields = {name: batch.column(name) for name in ("mzs", "intensities", *FRAGMENT_FIELD_COLUMNS)}
    lengths = pc.list_value_length(fields["mzs"])
    flattened = {name: pc.list_flatten(array) for name, array in fields.items()}
    for name, array in fields.items():
        _require(pc.equal(lengths, pc.list_value_length(array)), f"Misaligned {name} peak arrays")
        if flattened[name].null_count:
            raise ValueError(f"Null peak values in {name}")
    for name in ("mzs", "intensities"):
        values = flattened[name]
        _require(pc.and_(pc.is_finite(values), pc.greater_equal(values, 0)), f"Invalid peak {name}")
    types = flattened["fragment_types"]
    charges = flattened["fragment_charges"]
    numbers = flattened["fragment_numbers"]
    _require(
        pc.is_in(types, value_set=pa.array([*SERIES_MAPPING.values(), UNANNOTATED_TYPE])), "Unknown fragment types"
    )
    _require(pc.is_in(charges, value_set=pa.array([1, 2, UNANNOTATED_TYPE])), "Unknown fragment charges")
    unlabeled = pc.equal(types, UNANNOTATED_TYPE)
    _require(pc.equal(unlabeled, pc.equal(charges, UNANNOTATED_TYPE)), "Fragment annotation type/charge masks differ")
    _require(pc.equal(unlabeled, pc.equal(numbers, UNANNOTATED_TYPE)), "Fragment annotation type/number masks differ")
    n_aa = pc.take(batch.column("nAA"), pc.list_parent_indices(fields["mzs"]))
    valid_number = pc.and_(pc.greater_equal(numbers, 1), pc.less(numbers, n_aa))
    _require(pc.or_(unlabeled, valid_number), "Fragment number is outside the peptide cleavage range")
    assert len(types) == len(charges)
    assert len(types) == len(numbers)
    return int(pc.sum(pc.cast(pc.invert(unlabeled), pa.int64())).as_py() or 0)


def _audit_shard_content(path: Path, context: _AuditContext) -> dict[str, int]:
    rows = 0
    labeled_peaks = 0
    leakage = 0
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_stream(source)
        missing = set(REQUIRED_COLUMNS) - set(reader.schema.names)
        if missing:
            raise ValueError(f"Missing training columns in {path}: {sorted(missing)}")
        for batch in reader:
            if batch.num_rows == 0:
                continue
            for name in REQUIRED_COLUMNS:
                if batch.column(name).null_count:
                    raise ValueError(f"Null required column {name} in {path}")
            _validate_precursors(batch, context)
            labeled_peaks += _validate_peaks(batch)
            if len(context.exclusions):
                leaked = pc.is_in(_normalized(batch.column("sequence")), value_set=context.exclusions)
                leakage += int(pc.sum(pc.cast(leaked, pa.int64())).as_py())
            rows += batch.num_rows
    if leakage:
        raise ValueError(f"Training/evaluation overlap in {path}: {leakage} spectra")
    assert rows >= 0
    assert leakage == 0
    return {"rows": rows, "labeled_peaks": labeled_peaks, "overlapping_spectra": leakage}


def _audit_shard(path: Path) -> dict[str, Any]:
    context = _AUDIT_CONTEXT
    assert context is not None
    before = path.stat()
    staging_seconds = 0.0
    if context.scratch_root is None:
        counts = _audit_shard_content(path, context)
        fingerprint = _fingerprint(path)
    else:
        with TemporaryDirectory(prefix="training-arrow-", dir=context.scratch_root) as directory:
            local = Path(directory) / path.name
            started = time.monotonic()
            with path.open("rb") as original, local.open("xb") as staged:
                shutil.copyfileobj(original, staged, length=4 * 1024 * 1024)
            staging_seconds = time.monotonic() - started
            copied = path.stat()
            if (before.st_size, before.st_mtime_ns) != (copied.st_size, copied.st_mtime_ns):
                raise ValueError(f"Training shard changed while staging: {path}")
            if local.stat().st_size != before.st_size:
                raise ValueError(f"Staged training shard size differs from source: {path}")
            counts = _audit_shard_content(local, context)
            fingerprint = _fingerprint(path, content_path=local)
    if (before.st_size, before.st_mtime_ns) != (fingerprint["size_bytes"], fingerprint["mtime_ns"]):
        raise ValueError(f"Training shard changed during audit: {path}")
    assert counts["overlapping_spectra"] == 0
    if context.scratch_root is not None:
        return {**fingerprint, **counts, "staging_seconds": staging_seconds}
    return {**fingerprint, **counts}


def _audit_shards(
    paths: list[Path], exclusions: list[str], config: DictConfig, workers: int, scratch_root: Path | None = None
) -> dict[str, Any]:
    assert paths
    assert workers > 0
    options = (exclusions, int(config.model.max_length), int(config.model.max_charge), scratch_root)
    receipts = []
    if workers == 1:
        _initialize_auditor(*options)
        for index, path in enumerate(paths, 1):
            receipts.append(_audit_shard(path))
            logger.info("Audited shard {}/{}: {}", index, len(paths), path.name)
    else:
        exclusion_directory = paths[0].parent.parent if scratch_root is None else scratch_root
        with TemporaryDirectory(prefix="verification-exclusions-", dir=exclusion_directory) as directory:
            exclusion_path = Path(directory) / "exclusions.json"
            exclusion_path.write_text(json.dumps(exclusions))
            # A large initializer payload fills the spawn pipe until each child finishes imports.
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_auditor_from_file,
                initargs=(exclusion_path, *options[1:]),
            ) as executor:
                for offset in range(0, len(paths), workers * 2):
                    group = paths[offset : offset + workers * 2]
                    futures = [executor.submit(_audit_shard, path) for path in group]
                    receipts.extend(future.result() for future in futures)
                    logger.info("Audited {}/{} training shards", len(receipts), len(paths))
    assert len(receipts) == len(paths)
    return {
        "files": receipts,
        "rows": sum(item["rows"] for item in receipts),
        "labeled_peaks": sum(item["labeled_peaks"] for item in receipts),
        "overlapping_spectra": 0,
    }


def _baseline_configuration() -> DictConfig:
    assert (REPOSITORY / "config/train.yaml").is_file()
    with initialize_config_dir(config_dir=str(REPOSITORY / "config"), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=["+ablations/training=baseline", f"hydra.searchpath=[file://{REPOSITORY / 'experiments'}]"],
        )
    assert config.data.dataset_type == "streaming"
    assert config.augmentation.peak_mask_mode == "annotation_aware"
    return config


def _smoke_module(path: Path, config: DictConfig, batch_size: int, buffer_size: int) -> DeNovoDataModule:
    assert batch_size > 0
    assert buffer_size > 0
    preprocessing = PreprocessingConfig(
        **{
            name: config.preprocessing[name]
            for name in ("n_peaks", "min_mz", "max_mz", "min_intensity", "remove_precursor_tol")
        }
    )
    module = DeNovoDataModule(
        train_paths=str(path),
        dataset_type="streaming",
        alphabet=Alphabet(),
        n_workers=2,
        train_batch_size=batch_size,
        preprocessing=preprocessing,
        precursor_match_mode="ppm",
        hf_shuffle_buffer_size=buffer_size,
        seed=int(config.training.seed.random_seed),
        max_length=int(config.model.max_length),
        is_preprocessed=bool(config.loaders.is_preprocessed),
        context_path=None,
        include_rt=False,
        shuffle_train=True,
        augmentation_config=AugmentationConfig.from_mapping(config.augmentation),
        train_peak_field_columns=FRAGMENT_FIELD_COLUMNS,
        min_sequence_coverage=float(config.preprocessing.min_sequence_coverage),
        enable_peak_features=bool(config.model.enable_peak_features),
    )
    module.setup("fit")
    assert module.train_dataset is not None
    return module


def _check_smoke_batch(batch: dict[str, torch.Tensor], alphabet: Alphabet, max_length: int) -> None:
    for name, values in batch.items():
        if not torch.isfinite(values).all():
            raise ValueError(f"Non-finite smoke batch tensor: {name}")
    if torch.any(batch["gt_tokens"] == alphabet.unk_idx):
        raise ValueError("Unknown target token encountered by training loader")
    assert batch["gt_tokens"].shape[1] <= max_length + 1
    assert all(batch[name].shape == batch["spectra"].shape[:2] for name in FRAGMENT_FIELD_COLUMNS)


def _loader_smoke(
    path: Path, config: DictConfig, max_batches: int, batch_size: int, buffer_size: int
) -> dict[str, Any]:
    module = _smoke_module(path, config, batch_size, buffer_size)
    loader = module.train_dataloader()
    iterator = iter(loader)
    fingerprints = hashlib.sha256()
    labeled = 0
    try:
        for _ in range(max_batches):
            batch = next(iterator)
            _check_smoke_batch(batch, module.alphabet, int(config.model.max_length))
            fingerprints.update(batch["spec_idx"].numpy().tobytes())
            labeled += int(((batch["fragment_types"] != UNANNOTATED_TYPE) & (batch["fragment_types"] >= 0)).sum())
        state = copy.deepcopy(loader.state_dict())
        expected = [next(iterator) for _ in range(2)]
    finally:
        iterator._shutdown_workers()
    checkpoint = io.BytesIO()
    torch.save(state, checkpoint)
    checkpoint.seek(0)
    resumed_module = _smoke_module(path, config, batch_size, buffer_size)
    resumed_loader = resumed_module.train_dataloader()
    resumed_loader.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
    resumed_iterator = iter(resumed_loader)
    try:
        for reference in expected:
            actual = next(resumed_iterator)
            _check_smoke_batch(actual, resumed_module.alphabet, int(config.model.max_length))
            assert actual.keys() == reference.keys()
            for key in reference:
                torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
    finally:
        resumed_iterator._shutdown_workers()
    assert labeled > 0
    assert len(expected) == 2
    return {
        "batches": max_batches,
        "batch_size": batch_size,
        "workers": 2,
        "shuffle_buffer_size": buffer_size,
        "labeled_peaks": labeled,
        "spectrum_ids_sha256": fingerprints.hexdigest(),
        "restart_batches_equal": len(expected),
        "context_path": None,
        "include_rt": False,
        "gpu_training_step_checked": False,
    }


@app.command()
def main(  # noqa: PLR0913
    *,
    dataset_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    exclusion_manifest: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    evaluation_dir: Annotated[list[Path] | None, typer.Option(exists=True, file_okay=False)] = None,
    audit: Annotated[bool, typer.Option("--audit/--no-audit")] = True,
    workers: Annotated[int, typer.Option(min=1)] = 1,
    max_batches: Annotated[int, typer.Option(min=1, max=256)] = 32,
    batch_size: Annotated[int, typer.Option(min=1, max=512)] = 8,
    shuffle_buffer_size: Annotated[int, typer.Option(min=1, max=1000000)] = 128,
    scratch_root: Annotated[Path | None, typer.Option(exists=True, file_okay=False)] = None,
) -> None:
    """Verify a training dataset and write a receipt without changing its shards.

    Parameters
    ----------
    dataset_root : Path
        Materialized dataset root containing ``train/`` and ``dataset_info.json``.
    exclusion_manifest : Path, optional
        Evaluation sequence union and source fingerprints exported on another cluster.
    evaluation_dir : list[Path], optional
        Evaluation split directories to include in the exclusion union.
    audit : bool
        Scan every training row and fingerprint every training shard.
    workers : int
        Number of parallel CPU audit processes.
    max_batches : int
        Bound on batches consumed before the exact loader restart check.
    batch_size : int
        Smoke batch size, recorded separately from the baseline production setting.
    shuffle_buffer_size : int
        Smoke shuffle buffer size, recorded separately from the production setting.
    scratch_root : Path, optional
        Local scratch directory for private training-shard copies during the full audit.
    """
    receipt_path = dataset_root / "verification.json"
    if receipt_path.exists():
        raise FileExistsError(f"Verification receipt already exists: {receipt_path}")
    configure_logging(dataset_root / "verification.log")
    paths = sorted((dataset_root / "train").glob("data-*-of-*.arrow"))
    if not paths:
        raise FileNotFoundError(f"No training Arrow shards in {dataset_root / 'train'}")
    if workers > (os.cpu_count() or 1):
        raise ValueError("Audit workers exceed available CPUs")
    config = _baseline_configuration()
    exclusions, evaluation = _load_exclusions(exclusion_manifest, evaluation_dir or [])
    metadata = json.loads((dataset_root / "dataset_info.json").read_text())
    expected_rows = int(metadata["splits"]["train"]["num_examples"])
    audit_result = _audit_shards(paths, exclusions, config, workers, scratch_root) if audit else None
    if audit_result is not None and audit_result["rows"] != expected_rows:
        raise ValueError(f"Training metadata count {expected_rows} differs from audited {audit_result['rows']}")
    smoke = _loader_smoke(dataset_root / "train", config, max_batches, batch_size, shuffle_buffer_size)
    receipt = {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset_root": str(dataset_root.resolve()),
        "expected_training_rows": expected_rows,
        "full_audit": audit_result,
        "audit_scratch_root": str(scratch_root.resolve()) if scratch_root is not None else None,
        "evaluation": evaluation,
        "zero_leakage_verified": bool(audit and exclusions),
        "loader_smoke": smoke,
        "baseline_configuration": OmegaConf.to_container(config, resolve=True),
        "verifier": _fingerprint(Path(__file__)),
    }
    with receipt_path.open("x") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    assert receipt_path.is_file()
    assert smoke["restart_batches_equal"] == 2
    logger.success("Training Arrow verification complete: {}", receipt_path)


if __name__ == "__main__":
    app()
