"""Exercise uninterrupted stream exhaustion with real NCCL gradients."""

import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from tests.test_balanced_streaming import _dataset, _training_loader
from tests.test_hf_streaming_dataset import _make_hf_split, _sample_shard_data_many
from tests.unit.distributed_utils import run_spawn_workers


def _train_epochs(split: Path, device: torch.device) -> tuple[torch.Tensor, list[int]]:
    torch.manual_seed(73)
    model = DistributedDataParallel(torch.nn.Linear(1, 1).to(device), device_ids=[device.index])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batch_counts = []
    for epoch in range(2):
        dataset = _dataset(split, buffer=7)
        dataset.set_epoch(epoch)
        loader = _training_loader(dataset, 0)
        iterator = iter(loader)
        count = 0
        for batch in iterator:
            values = torch.tensor([item["spec_idx"] / 173 for item in batch], device=device).reshape(-1, 1)
            with model.no_sync() if count % 2 == 0 else nullcontext():
                model(values).square().mean().div(2).backward()
            count += 1
            if count % 2 == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        assert count % 2 == 0
        batch_counts.append(count)
    weights = torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])
    return weights, batch_counts


def _balanced_worker(rank: int, world_size: int, init_method: str, split: str, queue) -> None:
    torch.cuda.set_device(rank)
    timeout = int(os.environ.get("DDP_TIMEOUT_SECONDS", "300"))
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        weights, counts = _train_epochs(Path(split), device)
        assert counts == [20, 20]
        queue.put((rank, counts, weights.cpu().tolist()))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or not dist.is_available()
    or not dist.is_nccl_available(),
    reason="Requires two CUDA devices and NCCL.",
)
def test_balanced_stream_exhaustion_keeps_nccl_steps_aligned(tmp_path):
    data = _sample_shard_data_many(173)
    data["sequence"] = ["PEPTIDE"] * 173
    split = _make_hf_split(
        tmp_path,
        "ddp_balanced",
        [{key: values[:13] for key, values in data.items()}, {key: values[13:] for key, values in data.items()}],
    )
    timeout = float(os.environ.get("DDP_TIMEOUT_SECONDS", "300")) + 60
    results = run_spawn_workers(_balanced_worker, extra_args=(str(split),), timeout=timeout)
    assert len(results) == 2
    assert results[0][1:] == results[1][1:]
