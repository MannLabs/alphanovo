"""Bounded Arrow row shuffling with equal distributed training batch counts."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from alphanovo.dataset.training_partition import TrainingPartition


class BalancedArrowShuffle(Iterator[dict[str, Any]]):
    """Shuffle one worker's eligible rows and emit its complete-batch quota.

    The buffer holds original shard and row indices packed into uint64 values.
    Spectra are decoded only when emitted. Excess source rows enter the shuffle
    so dropping its tail can omit different examples in later epochs.

    Parameters
    ----------
    shard_paths : tuple of Path
        Sorted materialized Arrow shard paths.
    buffer_size : int
        Maximum number of buffered rows. Use one for unshuffled traversal.
    seed : int
        Base shuffle seed.
    epoch : int
        Training epoch used for shard ordering and row rotation.
    rank : int
        Distributed rank.
    world_size : int
        Number of distributed ranks.
    worker_id : int or None
        Loader worker ID, or None when loading in the main process.
    num_workers : int
        Number of loader workers, using zero for inline loading.
    training_partition : TrainingPartition
        Eligible row indices and complete-batch geometry.
    """

    def __init__(  # noqa: PLR0913
        self,
        shard_paths: tuple[Path, ...],
        *,
        buffer_size: int,
        seed: int,
        epoch: int,
        rank: int,
        world_size: int,
        worker_id: int | None,
        num_workers: int,
        training_partition: TrainingPartition,
    ) -> None:
        if buffer_size < 1:
            raise ValueError("Shuffle buffer size must be positive.")
        if len(shard_paths) >= 1 << 32:
            raise ValueError("Packed Arrow references require fewer than 2**32 shards.")
        assert len(shard_paths) == len(training_partition.row_counts)
        assert len(shard_paths) == len(training_partition.row_indices)
        self._paths = shard_paths
        self._buffer_size = buffer_size
        order, self._rng = self._epoch_order(
            num_shards=len(shard_paths), seed=seed, epoch=epoch, worker_id=worker_id, shuffle=training_partition.shuffle
        )
        self._ranges, self._quota = training_partition.worker_ranges(
            order=order,
            seed=seed,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            worker_id=worker_id if worker_id is not None else 0,
            num_workers=max(1, num_workers),
        )
        self._row_indices = training_partition.row_indices
        self._range_index = 0
        self._range_offset = 0
        self._buffer = np.empty(buffer_size, dtype=np.uint64)
        self._buffer_count = 0
        self._random_indices = np.empty(0, dtype=np.int64)
        self._random_index_position = 0
        self._phase = "filling"
        self._drain_position = 0
        self._emitted_rows = 0
        self._tables: dict[int, pa.Table] = {}
        self._maps: dict[int, pa.MemoryMappedFile] = {}

    @staticmethod
    def _epoch_order(
        *, num_shards: int, seed: int, epoch: int, worker_id: int | None, shuffle: bool
    ) -> tuple[list[int], np.random.Generator]:
        order = list(range(num_shards))
        generator = np.random.default_rng(seed)
        if shuffle:
            # Shard ordering must not advance the row-buffer RNG.
            np.random.default_rng(seed).shuffle(order)
        if epoch:
            if shuffle:
                np.random.default_rng(epoch).shuffle(order)
            generator = np.random.default_rng(generator.integers(0, 1 << 63) - epoch)
        if worker_id is not None:
            generator = np.random.default_rng(generator.integers(0, 1 << 63) - worker_id)
        return order, generator

    def __iter__(self) -> "BalancedArrowShuffle":
        return self

    def __next__(self) -> dict[str, Any]:
        if self._emitted_rows >= self._quota:
            self.close()
            raise StopIteration
        try:
            reference = int(self._next_reference())
        except StopIteration:
            self.close()
            raise
        self._emitted_rows += 1
        shard = reference >> 32
        row = reference & 0xFFFFFFFF
        return self._table(shard).slice(row, 1).to_pylist()[0]

    def _table(self, shard: int) -> pa.Table:
        if shard not in self._tables:
            source = pa.memory_map(str(self._paths[shard]), "r")
            try:
                reader = pa.ipc.open_stream(source)
            except pa.ArrowInvalid:
                source.seek(0)
                reader = pa.ipc.open_file(source)
            self._maps[shard] = source
            self._tables[shard] = reader.read_all()
            if len(self._tables[shard]) >= 1 << 32:
                raise ValueError("Packed Arrow references require fewer than 2**32 rows per shard.")
        return self._tables[shard]

    def _source_reference(self) -> int:
        while self._range_index < len(self._ranges):
            shard, start, stop = self._ranges[self._range_index]
            if start + self._range_offset < stop:
                row = start + self._range_offset
                indices = self._row_indices[shard]
                if indices is not None:
                    row = int(indices[row])
                self._range_offset += 1
                return (shard << 32) | row
            self._range_index += 1
            self._range_offset = 0
        raise StopIteration

    def _fill_buffer(self) -> None:
        while self._buffer_count < self._buffer_size and self._range_index < len(self._ranges):
            shard, start, stop = self._ranges[self._range_index]
            first = start + self._range_offset
            count = min(stop - first, self._buffer_size - self._buffer_count)
            indices = self._row_indices[shard]
            rows = (
                np.arange(first, first + count, dtype=np.uint64) if indices is None else indices[first : first + count]
            )
            end = self._buffer_count + count
            self._buffer[self._buffer_count : end] = (np.uint64(shard) << np.uint64(32)) | rows.astype(np.uint64)
            self._buffer_count = end
            self._range_offset += count
            if first + count == stop:
                self._range_index += 1
                self._range_offset = 0
        self._phase = "replacing"

    def _next_reference(self) -> np.uint64:
        if self._phase == "filling":
            self._fill_buffer()
        if self._phase == "replacing":
            try:
                incoming = self._source_reference()
            except StopIteration:
                self._rng.shuffle(self._buffer[: self._buffer_count])
                self._phase = "draining"
            else:
                if self._random_index_position == len(self._random_indices):
                    self._random_indices = self._rng.integers(0, self._buffer_size, size=1000)
                    self._random_index_position = 0
                index = int(self._random_indices[self._random_index_position])
                self._random_index_position += 1
                outgoing = self._buffer[index]
                self._buffer[index] = incoming
                return outgoing
        if self._phase == "draining" and self._drain_position < self._buffer_count:
            reference = self._buffer[self._drain_position]
            self._drain_position += 1
            return reference
        self._phase = "done"
        raise StopIteration

    def close(self) -> None:
        """Release read-only mappings when a traversal ends or is abandoned."""
        self._tables.clear()
        for source in self._maps.values():
            source.close()
        self._maps.clear()
