"""The launch preflight must reject missing or rank-incompatible GPU visibility."""

import pytest

from experiments.ablations.gpu_visibility import validate_gpu_visibility


@pytest.fixture
def slurm_rank(monkeypatch):
    monkeypatch.setattr("experiments.ablations.gpu_visibility.torch.cuda.init", lambda: None)
    monkeypatch.setenv("SLURM_PROCID", "3")
    monkeypatch.setenv("SLURM_LOCALID", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")


def test_all_allocated_gpus_are_required(slurm_rank, monkeypatch):
    monkeypatch.setattr("experiments.ablations.gpu_visibility.torch.cuda.device_count", lambda: 4)
    validate_gpu_visibility(4)
    monkeypatch.setattr("experiments.ablations.gpu_visibility.torch.cuda.device_count", lambda: 2)
    with pytest.raises(RuntimeError, match="sees 2 GPUs"):
        validate_gpu_visibility(4)


def test_local_rank_must_index_an_allocated_device(slurm_rank, monkeypatch):
    monkeypatch.setattr("experiments.ablations.gpu_visibility.torch.cuda.device_count", lambda: 4)
    monkeypatch.setenv("SLURM_LOCALID", "4")
    with pytest.raises(RuntimeError, match="requires 4"):
        validate_gpu_visibility(4)
