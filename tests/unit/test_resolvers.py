import json

import pytest
from omegaconf import OmegaConf

from alphanovo.utils.resolvers import _hf_epochs_for_steps


@pytest.fixture
def training_split(tmp_path):
    split = tmp_path / "train"
    split.mkdir()
    metadata = tmp_path / "dataset_info.json"
    metadata.write_text(json.dumps({"splits": {"train": {"num_examples": 103}}}))
    return split, metadata


def test_epoch_ceiling_covers_step_budget_using_complete_effective_batches(training_split):
    split, _ = training_split
    compute = OmegaConf.create({"devices": 2, "num_nodes": 2})
    epochs = _hf_epochs_for_steps(str(split), 13, 4, compute, 2)
    steps_per_epoch = 103 // (4 * 2 * 2 * 2)

    assert epochs * steps_per_epoch >= 13
    assert (epochs - 1) * steps_per_epoch < 13


def test_epoch_ceiling_rejects_splits_without_an_effective_batch(training_split):
    split, metadata = training_split
    metadata.write_text(json.dumps({"splits": {"train": {"num_examples": 31}}}))
    compute = OmegaConf.create({"devices": 2, "num_nodes": 2})

    with pytest.raises(ValueError, match="too small"):
        _hf_epochs_for_steps(str(split), 13, 4, compute, 2)
