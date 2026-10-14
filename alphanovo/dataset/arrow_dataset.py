"""HF-native streaming dataset backed by path-specific Arrow shards."""

import copy
import json
import random
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import IterableDataset as HFIterableDataset
from datasets import load_dataset
from datasets.distributed import split_dataset_by_node
from loguru import logger
from torch.utils.data import IterableDataset

from alphanovo.dataset.checkpointable_shuffle import CheckpointableArrowShuffle
from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.dataset import BaseSpectraDataset, decoder_position_count
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.training_partition import TrainingPartition
from alphanovo.dataset.transforms import SpectrumTransform
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.io import get_worker_rng


def _discover_shards(root: Path) -> list[str]:
    """Find Arrow shards directly under ``root``.

    Parameters
    ----------
    root : Path
        Directory containing ``data-*-of-*.arrow`` shards for one split.

    Returns
    -------
    list[str]
        Sorted shard paths as strings.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"Expected Arrow shard directory at {root}")

    shards = sorted(root.glob("data-*-of-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards found in {root}")
    return [str(path) for path in shards]


def read_hf_split_num_examples(root_dir: str | Path) -> int:
    """Read HF split cardinality from ``dataset_info.json`` metadata.

    Parameters
    ----------
    root_dir : str | Path
        Directory containing Arrow shards for one split.

    Returns
    -------
    int
        Number of examples for the split.
    """
    split_dir = Path(root_dir)
    dataset_info = json.loads((split_dir.parent / "dataset_info.json").read_text())
    return int(dataset_info["splits"][split_dir.name]["num_examples"])


class StreamingDataset(BaseSpectraDataset, IterableDataset):
    """HF-native iterable dataset over path-specific Arrow shards.

    Parameters
    ----------
    root_dir : str | Path
        Directory containing one dataset split as Arrow shards named
        ``data-*-of-*.arrow``.
    columns : list[str] | None
        Precursor columns to include. Uses ``ColumnConfig`` defaults when None.
    preprocessing : PreprocessingConfig
        Shared preprocessing parameters used before collation.
    context_path : str | None
        Optional path to JSON context vectors.
    context_dim : int
        Context vector dimensionality.
    is_preprocessed : bool
        If True, skip spectrum preprocessing.
    min_sequence_coverage : float
        Optional sequence coverage filter threshold.
    shuffle : bool
        Whether to apply HF-native iterable shuffle.
    shuffle_buffer_size : int
        Buffer size passed to HF ``IterableDataset.shuffle``.
    seed : int
        Base shuffle seed.
    """

    def __init__(  # noqa: PLR0913
        self,
        root_dir: str | Path,
        *,
        columns: list[str] | None = None,
        preprocessing: PreprocessingConfig = PreprocessingConfig(),
        context_path: str | None = None,
        context_dim: int = 16,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
        shuffle_buffer_size: int,
        seed: int,
        shuffle: bool = False,
        augmentation: SpectrumTransform | None = None,
        precursor_mz_noise_ppm: float = 0.0,
        peak_field_columns: tuple[str, ...] = (),
        enable_peak_features: bool = False,
        load_isolation_windows: bool = False,  # only needed at inference
        alphabet: Alphabet | None = None,
        max_length: int | None = None,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self._augmentation = augmentation
        self._precursor_mz_noise_ppm = precursor_mz_noise_ppm
        self._enable_peak_features = enable_peak_features
        self._load_isolation_windows = load_isolation_windows
        self._alphabet = alphabet
        self._max_length = max_length
        self._context_lookup = ContextLookup(context_path, context_dim=context_dim) if context_path else None
        self._peak_field_columns = peak_field_columns
        self._preprocessing = preprocessing
        self._is_preprocessed = is_preprocessed
        self._min_sequence_coverage = min_sequence_coverage
        self._shuffle = shuffle
        self._shuffle_buffer_size = int(shuffle_buffer_size)
        self._seed = int(seed)
        self._epoch = 0
        self._active_iterable: HFIterableDataset | CheckpointableArrowShuffle | None = None
        self._resume_state: dict[str, Any] | None = None
        self._training_partition: TrainingPartition | None = None

        shard_paths = _discover_shards(self.root_dir)
        self._shard_paths = tuple(Path(path) for path in shard_paths)
        self._shard_names = tuple(Path(path).name for path in shard_paths)
        self._shard_versions = tuple((path.stat().st_size, path.stat().st_mtime_ns) for path in self._shard_paths)
        self._num_examples = read_hf_split_num_examples(self.root_dir)
        self._base_iterable = load_dataset(
            "arrow",
            data_files={"train": shard_paths},
            split="train",
            streaming=True,
        )

        self._precursor_mz_column = ColumnConfig.resolve_precursor_mz_column(self._base_iterable.column_names)
        self._columns = ColumnConfig.build_precursor_columns(
            columns,
            precursor_mz_column=self._precursor_mz_column,
            include_sequence_coverage=min_sequence_coverage > 0,
            include_context_metadata=context_path is not None,
            include_fragment_indices=False,
        )

        self._validate_schema()

    def _validate_schema(self) -> None:
        available = set(self._base_iterable.column_names)
        self._append_isolation_window_columns(available, where="materialized HF dataset")

        required = set(self._columns) | {"mzs", "intensities"} | set(self._peak_field_columns)
        missing = sorted(required - available)
        if missing:
            raise ValueError(f"Columns {missing} not found in materialized HF dataset.")

    def configure_training(self, *, batch_size: int, accumulate_grad_batches: int) -> None:
        """Index eligible rows before assigning equal distributed batch quotas.

        Parameters
        ----------
        batch_size : int
            Per-rank batch size.
        accumulate_grad_batches : int
            Batches per optimizer update. Worker quotas sum to an exact multiple.
        """
        if batch_size < 1 or accumulate_grad_batches < 1:
            raise ValueError("Training batch size and accumulation must be positive.")
        if self._training_partition is not None:
            if (batch_size, accumulate_grad_batches) != (
                self._training_partition.batch_size,
                self._training_partition.accumulate_grad_batches,
            ):
                raise ValueError("Cannot change the batch geometry of a configured training stream.")
            return
        counts = []
        indices = []
        raw_count = 0
        for path in self._shard_paths:
            with pa.memory_map(str(path), "r") as source:
                try:
                    reader = pa.ipc.open_stream(source)
                except pa.ArrowInvalid:
                    source.seek(0)
                    reader = pa.ipc.open_file(source)
                table = reader.read_all()
                if len(table) >= 1 << 32:
                    raise ValueError("Packed Arrow references require fewer than 2**32 rows per shard.")
                raw_count += len(table)
                keep = self._eligible_training_rows(table)
                counts.append(int(keep.sum()))
                indices.append(None if keep.all() else np.flatnonzero(keep).astype(np.uint32))
        if raw_count != self._num_examples:
            raise ValueError("Arrow row count differs from dataset_info.json; refusing an incorrect training schedule.")
        self._training_partition = TrainingPartition(
            tuple(counts), tuple(indices), batch_size, accumulate_grad_batches, self._shuffle
        )
        logger.info("Indexed training rows: eligible={}, filtered={}", sum(counts), raw_count - sum(counts))

    def _eligible_training_rows(self, table: pa.Table) -> np.ndarray:
        keep = np.ones(len(table), dtype=bool)
        if self._min_sequence_coverage > 0:
            keep &= pc.greater_equal(table[ColumnConfig.sequence_coverage_col], self._min_sequence_coverage).to_numpy()
        if self._alphabet is not None and self._max_length is not None:
            # Most peptides fit even if every modification were terminal. Only
            # ambiguous lengths need the exact tokenizer calculation.
            lengths = pc.utf8_length(table["sequence"])
            mods = pc.fill_null(table["mods"], "")
            upper = pc.add(
                lengths, pc.add(pc.count_substring(mods, pattern=";"), pc.cast(pc.not_equal(mods, ""), pa.int32()))
            )
            candidates = np.flatnonzero(keep & (upper.to_numpy() + 3 > self._max_length + 2))
            for row in candidates:
                fields = {key: table[key][int(row)].as_py() for key in ("sequence", "mods", "mod_sites")}
                keep[row] = not self._exceeds_length_budget(fields)
        return keep

    @property
    def training_num_examples(self) -> int:
        """Return eligible cardinality used by the balanced training schedule."""
        if self._training_partition is None:
            raise RuntimeError("Configure the training partition before reading its cardinality.")
        return self._training_partition.num_examples

    def set_epoch(self, epoch: int) -> None:
        """Set the shuffle epoch, retaining a restored cursor for the same epoch.

        Parameters
        ----------
        epoch : int
            Training epoch. A different epoch starts a fresh traversal.
        """
        epoch = int(epoch)
        if epoch != self._epoch:
            self._epoch = epoch
            self._active_iterable = None
            self._resume_state = None

    def state_dict(self) -> dict[str, Any]:
        """Capture the active Arrow cursor, epoch, and worker augmentation RNGs.

        Returns
        -------
        dict[str, Any]
            Worker-local state consumed by ``StatefulDataLoader``. Distributed
            ranks must checkpoint their loader states separately. Shuffled
            streams retain their complete bounded buffer as compact Arrow row
            references for exact continuation with a fixed worker/rank topology.
        """
        if self._resume_state is not None:
            return copy.deepcopy(self._resume_state)
        if self._active_iterable is None:
            self._active_iterable = self._build_epoch_iterable()
        return {
            "identity": self._state_identity(),
            "epoch": self._epoch,
            "iterable": self._active_iterable.state_dict(),
            "numpy_rng": copy.deepcopy(get_worker_rng().bit_generator.state),
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore a worker-local cursor and RNGs on the next traversal.

        Parameters
        ----------
        state_dict : dict[str, Any]
            State returned by :meth:`state_dict`. Restore with the same shard
            paths, rank assignment, loader worker count, and preprocessing.
        """
        identity = self._state_identity()
        if state_dict["identity"] != identity:
            saved_identity = state_dict["identity"]
            differing = sorted(
                key
                for key in set(identity) | set(saved_identity)
                if key not in identity or key not in saved_identity or identity[key] != saved_identity[key]
            )
            if self._training_partition is not None and "training_batch_size" not in saved_identity:
                raise ValueError(
                    f"Streaming checkpoint identity differs in {differing}. "
                    "An old shard-partitioned training cursor cannot continue under balanced row partitioning."
                )
            raise ValueError(f"Streaming checkpoint identity differs in {differing}.")
        self._epoch = int(state_dict["epoch"])
        self._active_iterable = None
        self._resume_state = copy.deepcopy(state_dict)

    def _state_identity(self) -> dict[str, Any]:
        worker = torch.utils.data.get_worker_info()
        identity: dict[str, Any] = {
            "root_dir": str(self.root_dir.resolve()),
            "shards": self._shard_names,
            "seed": self._seed,
            "shuffle": self._shuffle,
            "shuffle_buffer_size": self._shuffle_buffer_size,
            "is_preprocessed": self._is_preprocessed,
            "preprocessing": asdict(self._preprocessing),
            "min_sequence_coverage": self._min_sequence_coverage,
            "max_length": self._max_length,
            "worker_id": worker.id if worker is not None else None,
            "num_workers": worker.num_workers if worker is not None else 0,
        }
        if self._training_partition is not None:
            identity["training_batch_size"] = self._training_partition.batch_size
            identity["training_accumulation"] = self._training_partition.accumulate_grad_batches
            identity["training_row_counts"] = self._training_partition.row_counts
        if self._shuffle or self._training_partition is not None:
            identity["shard_versions"] = self._shard_versions
            identity["shuffle_version"] = 1
        return identity

    @property
    def global_num_examples(self) -> int:
        """Return global split size from ``dataset_info.json`` metadata."""
        return self._num_examples

    def _build_epoch_iterable(self) -> HFIterableDataset | CheckpointableArrowShuffle:
        if self._shuffle or self._training_partition is not None:
            worker = torch.utils.data.get_worker_info()
            distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
            return CheckpointableArrowShuffle(
                self._shard_paths,
                buffer_size=self._shuffle_buffer_size if self._shuffle else 1,
                seed=self._seed,
                epoch=self._epoch,
                rank=torch.distributed.get_rank() if distributed else 0,
                world_size=torch.distributed.get_world_size() if distributed else 1,
                worker_id=worker.id if worker is not None else None,
                num_workers=worker.num_workers if worker is not None else 0,
                training_partition=self._training_partition,
            )
        iterable: HFIterableDataset = self._base_iterable.with_format(None)

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            iterable = split_dataset_by_node(
                iterable,
                rank=torch.distributed.get_rank(),
                world_size=torch.distributed.get_world_size(),
            )

        return iterable

    def __iter__(self) -> Iterator[dict[str, Any]]:
        iterable = self._build_epoch_iterable()
        if self._resume_state is not None:
            state = self._resume_state
            iterable.load_state_dict(state["iterable"])
            get_worker_rng().bit_generator.state = state["numpy_rng"]
            random.setstate(state["python_rng"])
            torch.set_rng_state(state["torch_rng"].cpu())
            self._resume_state = None
        self._active_iterable = iterable
        seen = 0
        skipped_max_length = 0
        try:
            for row in iterable:
                if self._training_partition is None and (
                    self._min_sequence_coverage > 0
                    and row[ColumnConfig.sequence_coverage_col] < self._min_sequence_coverage
                ):
                    continue
                seen += 1
                if self._training_partition is None and self._exceeds_length_budget(row):
                    skipped_max_length += 1
                    continue
                yield self._build_streamed_item(row)
        finally:
            if isinstance(iterable, CheckpointableArrowShuffle):
                iterable.close()
            if skipped_max_length:
                budget = self._max_length + 2 if self._max_length is not None else None
                logger.info(
                    f"Filtered {skipped_max_length}/{seen} streamed peptides exceeding "
                    f"max_length={self._max_length} (more than {budget} decoder positions)."
                )

    def _exceeds_length_budget(self, row: dict[str, Any]) -> bool:
        """Return ``True`` when a peptide needs more decoder positions than ``max_length`` allows."""
        if self._alphabet is None or self._max_length is None:
            return False
        positions = decoder_position_count(
            self._alphabet,
            self._normalize_value(row["sequence"]),
            self._normalize_value(row["mods"]),
            self._normalize_value(row["mod_sites"]),
        )
        return positions > self._max_length + 2

    def _build_streamed_item(self, row: dict[str, Any]) -> dict[str, Any]:
        """Select peaks and quantize precursor m/z, returning a collatable item.

        Raw precursor m/z fields are rounded to float32 to match the in-memory HDF
        path before the per-item model precursor value is built.
        """
        mzs = np.asarray(row["mzs"], dtype=np.float32)
        intensities = np.asarray(row["intensities"], dtype=np.float32)
        peak_fields = {
            col: np.asarray(
                row[col], dtype=np.int64 if col in {"fragment_types", "fragment_charges", "fragment_numbers"} else None
            )
            for col in self._peak_field_columns
        }
        mzs, intensities, peak_fields = self._preprocess_if_needed(
            mzs,
            intensities,
            float(row[self._precursor_mz_column]),
            int(row["charge"]),
            peak_fields,
        )
        row = dict(row)
        for precursor_col in ("precursor_mz", "precursor_mz_observed"):
            if precursor_col in row:
                row[precursor_col] = float(np.float32(row[precursor_col]))
        return self._build_item(row, mzs, intensities, peak_fields)
