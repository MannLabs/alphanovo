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
        step_size = world_size * self.batch_size * self.accumulate_grad_batches
        batches = total // step_size * self.accumulate_grad_batches
        if batches == 0:
            raise ValueError("Eligible training rows cannot fill one distributed optimizer update.")
        lanes = world_size * num_workers
        lane = rank * num_workers + worker_id
        base, extra = divmod(batches, num_workers)
        quota = (base + int(worker_id < extra)) * self.batch_size
        remainder = total - batches * self.batch_size * world_size
        excess, excess_lanes = divmod(remainder, lanes)
        count = quota + excess + int(lane < excess_lanes)
        start = rank * batches * self.batch_size
        start += (worker_id * base + min(worker_id, extra)) * self.batch_size
        start += lane * excess + min(lane, excess_lanes)
        origin = (
            int(np.random.default_rng(np.random.SeedSequence([seed, epoch])).integers(total)) if self.shuffle else 0
        )
        start = (start + origin) % total
        ranges = self._source_ranges(order, start, count)
        assert sum(stop - start for _, start, stop in ranges) == count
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
