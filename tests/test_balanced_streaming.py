"""Equal distributed streaming epochs over uneven shards and filtered rows."""

import itertools
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.runtime.controller import ModelController
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.io import seed_worker
from tests.test_hf_streaming_dataset import _make_hf_split, _sample_shard_data_many


@pytest.fixture
def uneven_split(tmp_path: Path) -> Path:
    data = _sample_shard_data_many(173)
    data["sequence"] = ["PEPTIDE"] * 173
    data["nAA"] = [7] * 173
    data["fragment_types"] = [[0, 0]] * 173
    data["fragment_charges"] = [[1, 1]] * 173
    data["fragment_numbers"] = [[1, 2]] * 173
    boundaries = (0, 3, 20, 69, 173)
    shards = [{key: values[start:end] for key, values in data.items()} for start, end in itertools.pairwise(boundaries)]
    return _make_hf_split(tmp_path, "uneven", shards)


def _set_rank(monkeypatch, rank: int, world_size: int) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)


def _identity_collate(items):
    return items


def _dataset(split, *, buffer=7):
    return StreamingDataset(split, is_preprocessed=True, shuffle=True, shuffle_buffer_size=buffer, seed=3407)


def _training_loader(dataset, workers: int) -> DataLoader:
    dataset.configure_training(batch_size=4, accumulate_grad_batches=2)
    return DataLoader(
        dataset,
        batch_size=4,
        num_workers=workers,
        drop_last=True,
        collate_fn=_identity_collate,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(19),
    )


@pytest.mark.parametrize("workers", [0, 2, 3])
@pytest.mark.parametrize("buffer", [1, 7, 200])
@pytest.mark.parametrize("world_size", [2, 3])
def test_training_epochs_have_equal_complete_batches_and_rotating_omissions(
    uneven_split, monkeypatch, workers, buffer, world_size
):
    expected_batches = 173 // (world_size * 4 * 2) * 2
    epoch_ids = []
    for epoch in (0, 1):
        combined = []
        for rank in range(world_size):
            _set_rank(monkeypatch, rank, world_size)
            dataset = _dataset(uneven_split, buffer=buffer)
            dataset.set_epoch(epoch)
            batches = list(_training_loader(dataset, workers))
            assert len(batches) == expected_batches
            assert len(batches) % 2 == 0
            assert all(len(batch) == 4 for batch in batches)
            combined.extend(item["spec_idx"] for batch in batches for item in batch)
        assert len(set(combined)) == len(combined)
        assert len(combined) == expected_batches * world_size * 4
        assert len(set(range(173)) - set(combined)) == 173 % (world_size * 4 * 2)
        epoch_ids.append(set(combined))
    assert epoch_ids[0] != epoch_ids[1]


@pytest.mark.parametrize("workers", [0, 2])
def test_uninterrupted_training_repeats_deterministically(uneven_split, monkeypatch, workers):
    _set_rank(monkeypatch, 1, 2)
    traversals = []
    for _ in range(2):
        dataset = _dataset(uneven_split)
        dataset.set_epoch(2)
        traversals.append([[item["spec_idx"] for item in batch] for batch in _training_loader(dataset, workers)])
    assert traversals[0] == traversals[1]
    assert len(traversals[0]) == 20


@pytest.mark.parametrize("workers", [0, 2, 3])
def test_unshuffled_training_still_balances_uneven_shards(uneven_split, monkeypatch, workers):
    all_ids = []
    for rank in range(3):
        _set_rank(monkeypatch, rank, 3)
        dataset = StreamingDataset(uneven_split, is_preprocessed=True, shuffle_buffer_size=7, seed=3407)
        batches = list(_training_loader(dataset, workers))
        assert len(batches) == 14
        all_ids.extend(item["spec_idx"] for batch in batches for item in batch)
    assert len(all_ids) == 168
    assert len(set(all_ids)) == 168


@pytest.fixture
def filtered_split(tmp_path: Path) -> Path:
    data = _sample_shard_data_many(107)
    data["sequence"] = ["PEPTIDE" if index % 7 else "PEPTIDEPEPTIDE" for index in range(107)]
    data["sequence_coverage"] = [0.1 if index % 5 == 0 else 0.9 for index in range(107)]
    data["mods"][1] = "Acetyl"
    data["mod_sites"][1] = "0"
    data["mods"][2] = "Oxidation"
    data["mod_sites"][2] = "3"
    return _make_hf_split(
        tmp_path,
        "filtered",
        [{key: values[:9] for key, values in data.items()}, {key: values[9:] for key, values in data.items()}],
    )


@pytest.mark.parametrize("workers", [0, 2, 3])
def test_training_balances_eligible_rows_after_coverage_and_length_filters(filtered_split, monkeypatch, workers):
    eligible = {index for index in range(107) if index % 7 and index % 5} - {1}
    expected_batches = len(eligible) // (2 * 4 * 2) * 2
    all_ids = []
    for rank in range(2):
        _set_rank(monkeypatch, rank, 2)
        dataset = StreamingDataset(
            filtered_split,
            is_preprocessed=True,
            shuffle=True,
            shuffle_buffer_size=7,
            seed=3407,
            min_sequence_coverage=0.5,
            alphabet=Alphabet(),
            max_length=8,
        )
        batches = list(_training_loader(dataset, workers))
        assert len(batches) == expected_batches
        all_ids.extend(item["spec_idx"] for batch in batches for item in batch)
    assert set(all_ids) <= eligible
    assert len(all_ids) == len(set(all_ids))
    assert len(eligible) - len(all_ids) == len(eligible) % 16


def test_workers_with_zero_batch_quota_do_not_add_partial_batches(tmp_path, monkeypatch):
    split = _make_hf_split(tmp_path, "small", [_sample_shard_data_many(21)])
    combined = []
    for rank in range(2):
        _set_rank(monkeypatch, rank, 2)
        batches = list(_training_loader(_dataset(split), 3))
        assert len(batches) == 2
        combined.extend(item["spec_idx"] for batch in batches for item in batch)
    assert len(combined) == len(set(combined)) == 16


def test_runtime_schedule_uses_eligible_training_cardinality(filtered_split, test_config, monkeypatch):
    dataset = StreamingDataset(
        filtered_split,
        is_preprocessed=True,
        shuffle=True,
        shuffle_buffer_size=7,
        seed=3407,
        min_sequence_coverage=0.5,
        alphabet=Alphabet(),
        max_length=8,
    )
    dataset.configure_training(batch_size=4, accumulate_grad_batches=2)
    config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
    config.loaders.train_batch_size = 4
    config.training.accumulate_grad_batches = 2
    config.training.max_epochs = 2
    config.training.max_steps = -1
    config.training.val_check_interval = 1.0
    controller = ModelController.__new__(ModelController)
    controller.config = config
    controller.planned_world_size = 2

    def reject_raw_cardinality(_path):
        pytest.fail("The filtered training schedule must use its eligible cardinality.")

    monkeypatch.setattr("alphanovo.runtime.controller.read_hf_split_num_examples", reject_raw_cardinality)
    schedule = controller._resolve_training_schedule(train_examples=dataset.training_num_examples)
    assert schedule.max_steps == dataset.training_num_examples // 16 * 2
    assert schedule.val_check_interval == dataset.training_num_examples // 16 * 2
