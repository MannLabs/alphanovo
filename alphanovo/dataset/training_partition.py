"""Disjoint Arrow row ranges with equal distributed training batch counts."""

from dataclasses import dataclass

import numpy as np


@dataclass
class TrainingPartition:
    """Eligible rows and batch geometry shared by training loader workers.

    Parameters
    ----------
    row_counts : tuple of int
        Eligible row count in each source shard.
    row_indices : tuple of ndarray or None
        Original row offsets; ``None`` means every row in that shard is eligible.
    batch_size : int
        Per-rank batch size.
    accumulate_grad_batches : int
        Number of batches per optimizer update.
    shuffle : bool
        Rotate the global row origin each epoch when training is shuffled.
    """

    row_counts: tuple[int, ...]
    row_indices: tuple[np.ndarray | None, ...]
    batch_size: int
    accumulate_grad_batches: int
    shuffle: bool

    @property
    def num_examples(self) -> int:
        """Return the global eligible row count."""
        return sum(self.row_counts)

    def worker_ranges(  # noqa: PLR0913
        self, *, order: list[int], seed: int, epoch: int, rank: int, world_size: int, worker_id: int, num_workers: int
    ) -> tuple[tuple[tuple[int, int, int], ...], int]:
        """Assign disjoint row ranges and an accumulation-aligned batch quota.

        Parameters
        ----------
        order : list of int
            Epoch ordering of source shard indices.
        seed, epoch : int
            Shuffle seed and epoch used for deterministic row rotation.
        rank, world_size : int
            Rank index and number of training ranks.
        worker_id, num_workers : int
            Worker index and number of loader workers, using one for inline loading.

        Returns
        -------
        tuple
            Source ``(shard, start, stop)`` ranges in eligible-row coordinates
            and the worker's emitted row quota. Excess rows participate in the
            shuffle but its tail is dropped. A seeded global rotation also varies
            omissions when the shuffle buffer contains only one row.
        """
        assert 0 <= rank < world_size
        assert 0 <= worker_id < num_workers
        total = self.num_examples
        rows_per_update = world_size * self.batch_size * self.accumulate_grad_batches
        batches_per_rank = total // rows_per_update * self.accumulate_grad_batches
        if batches_per_rank == 0:
            raise ValueError("Eligible training rows cannot fill one distributed optimizer update.")
        total_workers = world_size * num_workers
        global_worker_id = rank * num_workers + worker_id
        batches_per_worker, workers_with_extra_batch = divmod(batches_per_rank, num_workers)
        worker_batches = batches_per_worker + int(worker_id < workers_with_extra_batch)
        quota = worker_batches * self.batch_size

        # Assign whole batches first. Remainder rows enter each worker's shuffle
        # so dropping its tail can omit different examples in later epochs.
        retained_rows = batches_per_rank * self.batch_size * world_size
        remainder = total - retained_rows
        extra_rows_per_worker, workers_with_extra_row = divmod(remainder, total_workers)
        count = quota + extra_rows_per_worker + int(global_worker_id < workers_with_extra_row)

        preceding_worker_batches = worker_id * batches_per_worker + min(worker_id, workers_with_extra_batch)
        start = (rank * batches_per_rank + preceding_worker_batches) * self.batch_size
        start += global_worker_id * extra_rows_per_worker + min(global_worker_id, workers_with_extra_row)
        origin = (
            int(np.random.default_rng(np.random.SeedSequence([seed, epoch])).integers(total)) if self.shuffle else 0
        )
        start = (start + origin) % total
        ranges = self._source_ranges(order, start, count)
        assert sum(upper - lower for _, lower, upper in ranges) == count
        return ranges, quota

    def _source_ranges(self, order: list[int], start: int, count: int) -> tuple[tuple[int, int, int], ...]:
        total = self.num_examples
        assert 0 <= start < total
        assert 0 <= count <= total
        stop = min(total, start + count)
        intervals = [(start, stop)]
        if start + count > total:
            intervals.append((0, start + count - total))
        ranges = []
        for lower, upper in intervals:
            offset = 0
            for shard in order:
                end = offset + self.row_counts[shard]
                if max(lower, offset) < min(upper, end):
                    ranges.append((shard, max(lower, offset) - offset, min(upper, end) - offset))
                offset = end
        return tuple(ranges)
