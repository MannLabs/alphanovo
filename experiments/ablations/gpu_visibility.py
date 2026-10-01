"""Verify Lightning's required full-node GPU visibility inside the actual job step."""

import os
from typing import Annotated

import torch
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging

app = typer.Typer()


def validate_gpu_visibility(devices: int) -> None:
    """Require the configured local device count in each SLURM rank.

    Parameters
    ----------
    devices : int
        GPUs configured per node, not per process.
    """
    torch.cuda.init()
    count = torch.cuda.device_count()
    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    logger.info(
        "GPU visibility rank={} local_rank={} configured={} visible={} count={}",
        rank,
        local_rank,
        devices,
        visible,
        count,
    )
    if devices < 1 or count != devices or not 0 <= local_rank < devices:
        raise RuntimeError(f"Rank {rank} sees {count} GPUs ({visible}), but Lightning requires {devices} per node.")


@app.command()
def main(devices: Annotated[int, typer.Option()]) -> None:
    """Fail before training if any rank cannot see all configured GPUs."""
    configure_logging()
    validate_gpu_visibility(devices)


if __name__ == "__main__":
    app()
