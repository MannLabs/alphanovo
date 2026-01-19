"""Mixin classes for the ModelController."""

from __future__ import annotations

import math
import os
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import torch
from lightning.pytorch.strategies import DDPStrategy
from loguru import logger
from torch.optim.lr_scheduler import LRScheduler

from alphanovo.model.alphanovo import InferenceOutput
from alphanovo.model.distributed import rank_zero_only
from alphanovo.model.evaluate import get_batchable_metrics, get_unbatchable_metrics
from alphanovo.model.schedulers import CosineWarmupScheduler, LinearWarmupScheduler
from alphanovo.runtime.instantiate import instantiate_model
from alphanovo.utils.data import _tensor_to_list, coerce_token_sequences, flatten_lists
from alphanovo.utils.progress import create_progress_bar

if TYPE_CHECKING:
    import lightning.pytorch as pl

    from alphanovo.tokenizers import Alphabet


def supports_compilation() -> bool:
    """Check if the hardware supports PyTorch compilation.

    PyTorch's torch.compile requires CUDA compute capability 7.0 or higher
    (Volta architecture and newer).

    Returns
    -------
    bool
        True if compilation is supported, False otherwise.
    """
    if not torch.cuda.is_available():
        return False
    try:
        # Get compute capability of the first available GPU
        capability = torch.cuda.get_device_capability(0)
        # Check if compute capability is >= 7.0 (Volta and newer)
        return capability[0] >= 7
    except (RuntimeError, IndexError):
        # RuntimeError: device not available or other CUDA errors
        # IndexError: device index out of range
        return False


def is_compiled(module: torch.nn.Module) -> bool:
    """Check if a module is already compiled.

    Compiled modules in PyTorch have an `_orig_mod` attribute or state dict
    keys prefixed with `_orig_mod.`. This function checks both to determine
    if a module is already compiled.

    Parameters
    ----------
    module : torch.nn.Module
        Module to check

    Returns
    -------
    bool
        True if the module is already compiled, False otherwise
    """
    if not isinstance(module, torch.nn.Module):
        return False
    return hasattr(module, "_orig_mod") or any("_orig_mod." in k for k in module.state_dict())


class TrainingMixin:
    """Mixin class for training-related methods including scheduler and model initialization."""

    config: Any
    trainer: Any
    model: Any
    datamodule: Any
    alphabet: Alphabet
    fit_epoch_progress: int
    fit_step_progress: int

    @property
    def effective_batch_size(self) -> int:
        """Calculate the effective batch size."""
        if self.trainer is None:
            raise RuntimeError("Trainer must be initialized to calculate effective batch size.")

        return (
            self.config.loaders.train.batch_size
            * self.config.training.accumulate_grad_batches
            * self.trainer.num_devices
            * self.trainer.num_nodes
        )

    def _get_schedule_params(self) -> tuple[float, float]:
        """Compute warmup iterations and decay iterations.

        Computes warmup iterations and decay (non-warmup) iterations for both
        cosine and linear schedules.

        Returns
        -------
        tuple[float, float]
            (warmup_iters, non_warmup_iters)
        """
        if self.datamodule is not None and self.datamodule.train_dataset is not None:
            total_iters = math.ceil(
                len(self.datamodule.train_dataset) * self.config.training.max_epochs / self.effective_batch_size
            )
        else:
            total_iters = 1.0

        if self.config.training.warmup_iters < 1.0:
            warmup_iters = self.config.training.warmup_iters * total_iters
        else:
            warmup_iters = self.config.training.warmup_iters
            if warmup_iters > total_iters:
                raise ValueError(
                    f"Warmup iterations ({warmup_iters}) cannot exceed total iterations ({total_iters}). "
                    f"Adjust warmup_iters in config or increase dataset size/max_epochs."
                )

        non_warmup_iters = total_iters - warmup_iters
        logger.info(f"Total iterations: {total_iters}, Warmup: {warmup_iters}, Decay: {non_warmup_iters}")
        return warmup_iters, non_warmup_iters

    def _compute_training_schedule(self) -> partial[LRScheduler]:
        """Compute the learning rate scheduler factory.

        Returns
        -------
        partial[LRScheduler]
            scheduler_factory
        """
        warmup_iters, non_warmup_iters = self._get_schedule_params()

        logger.info(f"Schedule type: {self.config.training.schedule_type}")
        logger.info(f"Warmup iterations: {warmup_iters}")
        if self.config.training.schedule_type == "cosine":
            return partial(
                CosineWarmupScheduler,
                warmup_iters=warmup_iters,
                decay_iters=non_warmup_iters,
            )
        if self.config.training.schedule_type == "linear":
            return partial(
                LinearWarmupScheduler,
                warmup_iters=warmup_iters,
                start_factor=self.config.training.linear.start_factor,
            )

        raise ValueError(f"Invalid schedule type: {self.config.training.schedule_type}")

    def _compile_model(self, model: pl.LightningModule) -> None:
        """Compile model components if enabled in configuration.

        This method is idempotent - safe to call multiple times. It checks if
        modules are already compiled before attempting to compile them again.

        Parameters
        ----------
        model : pl.LightningModule
            Model to compile

        Notes
        -----
        Compiled modules in PyTorch have an `_orig_mod` attribute. This method
        checks for this attribute to determine if a module is already compiled,
        preventing errors from attempting to compile an already-compiled module.
        """
        if not self.config.compute.compile:
            return

        if not supports_compilation():
            logger.warning(
                "Model compilation requested but hardware does not support it "
                "(requires CUDA compute capability >= 7.0). Skipping compilation."
            )
            return

        if hasattr(model, "model"):
            if isinstance(model.model, torch.nn.Module) and not is_compiled(model.model):
                model.model = torch.compile(model.model)
        elif hasattr(model, "encoder") and hasattr(model, "decoder"):
            if isinstance(model.encoder, torch.nn.Module) and not is_compiled(model.encoder):
                model.encoder = torch.compile(model.encoder)
            if isinstance(model.decoder, torch.nn.Module) and not is_compiled(model.decoder):
                model.decoder = torch.compile(model.decoder)

    def initialize_model(self, *, load_weights: bool = False) -> None:
        """Initialize the model based on configuration."""
        import lightning.pytorch as pl

        pl.seed_everything(
            self.config.training.seed.random_seed,
            workers=self.config.training.seed.workers,
        )

        self.model = instantiate_model(self.config, self.alphabet)
        self._compile_model(self.model)

        if load_weights:
            self._load_model()

    def _get_loader_state_from_ckpt(self, resume_from_checkpoint: str | None = None) -> None:
        """Get the state of the dataloader.

        Parameters
        ----------
        resume_from_checkpoint : str | None, optional
            Path to checkpoint to resume from. If None, starts from scratch.
        """
        if resume_from_checkpoint is None:
            self.fit_epoch_progress = 0
            self.fit_step_progress = 0
        else:
            checkpoint = torch.load(resume_from_checkpoint, weights_only=False)
            self.fit_epoch_progress = checkpoint["epoch"]
            self.fit_step_progress = checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"][
                "processed"
            ]

    def _get_strategy(self) -> str | DDPStrategy:
        """Get the strategy for the Trainer.

        The DDP strategy works best when multiple GPUs are used. It can work
        for CPU-only, but definitely fails using MPS (the Apple Silicon chip)
        due to Gloo.

        For SLURM jobs with multiple tasks (srun), each task sees only 1 GPU
        via CUDA_VISIBLE_DEVICES, but we still need DDP for cross-task
        communication.

        Returns
        -------
        str | DDPStrategy
            The strategy parameter for the Trainer.
        """
        timeout_s = int(os.environ.get("DDP_TIMEOUT_SECONDS", "1800"))
        ddp = DDPStrategy(timeout=timedelta(seconds=timeout_s))

        # CPU/MPS never use DDP
        if self.config.compute.accelerator in ("cpu", "mps"):
            return "auto"

        # Check for SLURM multi-task jobs (srun with multiple tasks)
        # Each task may only see 1 GPU, but we still need DDP for coordination
        slurm_ntasks = os.environ.get("SLURM_NTASKS")
        if slurm_ntasks is not None and int(slurm_ntasks) > 1:
            return ddp

        # Local multi-GPU: use DDP if multiple devices configured
        # Handle different device config formats:
        # - int (e.g., 2, -1 for all GPUs)
        # - list (e.g., [0], [0, 1])
        # - "auto" string
        devices = self.config.compute.devices
        n_configured_devices = 1
        if isinstance(devices, int):
            if devices == -1:
                n_configured_devices = torch.cuda.device_count()
            else:
                n_configured_devices = devices
        elif isinstance(devices, (list, tuple)):
            n_configured_devices = len(devices)
        elif devices == "auto":
            n_configured_devices = torch.cuda.device_count() if torch.cuda.is_available() else 1

        if n_configured_devices > 1 and torch.cuda.device_count() > 1:
            return ddp

        return "auto"

    @staticmethod
    def _is_compiled_checkpoint(weights: dict[str, Any]) -> bool:
        """Check if the weights are compiled."""
        if "state_dict" in weights:
            state_dict = weights["state_dict"]
            return any("_orig_mod." in k for k in state_dict)
        return False

    def _get_n_devices(self) -> int:
        if self.config.compute.devices == "auto":
            n_devices = torch.cuda.device_count() if torch.cuda.is_available() else 1
        elif self.config.compute.devices == -1:
            n_devices = torch.cuda.device_count()
        elif self.config.compute.devices in {"cpus", "mps"}:
            n_devices = 1
        else:
            n_devices = self.config.compute.devices

        return n_devices

    @staticmethod
    def _get_latest_checkpoint(checkpoint_path: str | Path) -> str:
        """Get the latest checkpoint from a checkpoint directory.

        Sometimes the checkpoint dir looks like this:
        .
        ├── last.ckpt
        ├── last-v1.ckpt
        ├── model-epoch06-step186750-vloss1.3842.ckpt
        └── model-epoch09-step295687-vloss1.2790.ckpt.

        This function returns the real last checkpoint.
        """
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        other_lasts = sorted(checkpoint_path.parent.glob("last*.ckpt"), reverse=True)
        if len(other_lasts) == 0:
            return str(checkpoint_path)
        if len(other_lasts) == 1:
            return str(other_lasts[0])
        return str(other_lasts[1])

    def _load_model(self) -> None:
        """Load the model from the checkpoint."""
        check_point_path = self._get_latest_checkpoint(self.config.inference.model.checkpoint)
        logger.info(f"Loading model from {check_point_path}")
        checkpoint = torch.load(check_point_path, weights_only=False)

        state_dict = checkpoint["state_dict"]
        checkpoint_is_compiled = self._is_compiled_checkpoint(checkpoint)
        model_is_compiled = is_compiled(self.model)

        if checkpoint_is_compiled and not model_is_compiled:
            logger.info("Detected compiled checkpoint, stripping _orig_mod. prefix from keys")
            state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        elif not checkpoint_is_compiled and model_is_compiled:
            logger.info("Detected non-compiled checkpoint but compiled model, adding _orig_mod. prefix to keys")
            state_dict = {
                k.replace("encoder.", "encoder._orig_mod.").replace("decoder.", "decoder._orig_mod.")
                if k.startswith(("encoder.", "decoder."))
                else k: v
                for k, v in state_dict.items()
            }

        # Move state dict to CPU to avoid device mismatch in DDP setup
        # This ensures PyTorch Lightning can properly place tensors on correct devices
        state_dict = {k: v.cpu() for k, v in state_dict.items()}

        result = self.model.load_state_dict(state_dict)
        logger.info(f"Missing keys: {result.missing_keys}")
        logger.info(f"Unexpected keys: {result.unexpected_keys}")

    @rank_zero_only
    def _log_hardware_configuration(self) -> None:
        """Log the hardware configuration."""
        logger.info("Training run configuration:")
        logger.info(f"Effective batch size: {self.effective_batch_size}")
        logger.info(f"Number of devices: {self.trainer.num_devices}")
        logger.info(f"Number of nodes: {self.trainer.num_nodes}")
        logger.info(f"Number of GPUs: {self.trainer.world_size}")


class InferenceMixin:
    """Mixin class for inference-related methods."""

    config: Any
    model: Any
    alphabet: Alphabet

    def _process_predictions(self, predictions: list) -> pd.DataFrame:
        """Process raw predictions into a DataFrame.

        Parameters
        ----------
        predictions : list
            Raw predictions from trainer.predict()

        Returns
        -------
        pd.DataFrame
            Processed predictions with predicted_mz and tensors converted to lists
        """
        if self.config.model.name == "alphanovo":
            predictions = InferenceOutput.concat(predictions, self.model.alphabet)
            if predictions.prediction.dim() == 2:
                predictions.prediction = predictions.prediction.unsqueeze(1)
            # Take the first sequence for each spectrum for now
            predictions.prediction = predictions.prediction[:, 0, :]
            if predictions.conf is not None and predictions.conf.dim() > 1:
                predictions.conf = predictions.conf[:, 0]
            predictions_df = InferenceOutput.to_df(predictions)
            predictions_df.rename(columns={"conf": "score"}, inplace=True)
        else:
            predictions = flatten_lists(predictions)
            predictions_df = pd.DataFrame(
                predictions,
                columns=["truth", "prec_charge", "prec_mz", "peptide_prediction", "score", "aa_scores", "spec_idx"],
            )

        if "peptide_prediction" in predictions_df.columns and "prec_charge" in predictions_df.columns:
            predictions_df["predicted_mz"] = [
                self.alphabet.get_sequence_mass(seq, int(charge))
                for seq, charge in zip(
                    predictions_df["peptide_prediction"], predictions_df["prec_charge"], strict=False
                )
            ]

        return predictions_df.applymap(_tensor_to_list)

    def _compute_dataset_metrics(self, predictions_df: pd.DataFrame) -> dict[str, float]:
        """Compute metrics for the dataset predictions."""
        metric_values = {}
        logger.info(f"Computing metrics for {len(predictions_df)} predictions")
        batchable_metrics = get_batchable_metrics("test", self.alphabet)
        unbatchable_metrics = get_unbatchable_metrics("test", self.alphabet)

        pred_sequences = coerce_token_sequences(predictions_df["peptide_prediction"].tolist())
        target_sequences = coerce_token_sequences(predictions_df["truth"].tolist())
        prec_mz = torch.tensor(predictions_df["prec_mz"].values)
        prec_charge = torch.tensor(predictions_df["prec_charge"].values)
        scores = torch.as_tensor(pd.to_numeric(predictions_df["score"], errors="coerce").to_numpy())

        with create_progress_bar(show_progress=True) as progress:
            task = progress.add_task(
                "[cyan]Computing metrics...",
                total=len(batchable_metrics) + len(unbatchable_metrics),
            )
            for metric in batchable_metrics:
                progress.update(task, advance=1, description=f"[cyan]Computing {metric}...")
                batchable_metrics[metric].update(
                    preds=pred_sequences,
                    targets=target_sequences,
                    prec_mz=prec_mz,
                    prec_charge=prec_charge,
                    conf=scores,
                )
                metric_values[metric] = batchable_metrics[metric].compute()
            for metric in unbatchable_metrics:
                progress.update(
                    task,
                    advance=1,
                    description=f"[cyan]Computing {metric}...",
                )
                metric_values[metric] = unbatchable_metrics[metric].compute(
                    preds=pred_sequences,
                    targets=target_sequences,
                    prec_mz=prec_mz,
                    prec_charge=prec_charge,
                    conf=scores,
                )
        return metric_values
