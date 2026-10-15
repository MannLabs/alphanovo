"""Custom OmegaConf resolvers for experiment tracking IDs.

These ensure consistent IDs across job restarts (using SLURM_JOB_ID when
available). Import this module before Hydra resolves the config to guarantee
the resolvers are registered.
"""

import os
import uuid

from omegaconf import DictConfig, OmegaConf

from alphanovo.dataset.arrow_dataset import read_hf_split_num_examples


def _hf_epochs_for_steps(
    root_dir: str,
    max_steps: int,
    train_batch_size: int,
    compute: DictConfig,
    accumulate_grad_batches: int,
) -> int:
    """Resolve an epoch ceiling that permits the complete optimizer-step budget."""
    world_size = compute.devices * compute.num_nodes
    if any(
        value <= 0
        for value in (max_steps, train_batch_size, compute.devices, compute.num_nodes, accumulate_grad_batches)
    ):
        raise ValueError("HF epoch resolution requires positive steps, batch size, devices, nodes, and accumulation.")
    examples = read_hf_split_num_examples(root_dir)
    steps_per_epoch = examples // (train_batch_size * world_size * accumulate_grad_batches)
    if steps_per_epoch <= 0:
        raise ValueError("HF training split is too small for the configured effective batch.")
    return (max_steps + steps_per_epoch - 1) // steps_per_epoch


def _generate_wandb_id() -> str:
    """Generate a W&B run ID, reusing the SLURM job ID when available."""
    return os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4())


def _generate_comet_key() -> str:
    """Generate a Comet experiment key, reusing the SLURM job ID when available."""
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        return slurm_job_id.zfill(32)[:50]
    return uuid.uuid4().hex


if not OmegaConf.has_resolver("wandb_id"):
    OmegaConf.register_new_resolver("wandb_id", _generate_wandb_id)

if not OmegaConf.has_resolver("comet_key"):
    OmegaConf.register_new_resolver("comet_key", _generate_comet_key)

if not OmegaConf.has_resolver("hf_epochs_for_steps"):
    OmegaConf.register_new_resolver("hf_epochs_for_steps", _hf_epochs_for_steps, use_cache=True)
