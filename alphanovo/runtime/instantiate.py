"""Hydra instantiation utilities for configuration-driven object creation.

This module provides helper functions to instantiate objects using Hydra's
`instantiate()` function with runtime-dependent values injected.

Example
-------
>>> from hydra import compose, initialize
>>> from alphanovo.runtime.instantiate import instantiate_model
>>> with initialize(version_base="1.3", config_path="../../config"):
...     config = compose(config_name="test")
...     # model = instantiate_model(config, alphabet)  # doctest: +SKIP
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import omegaconf
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    import lightning.pytorch as pl

    from alphanovo.model.datamodule import DeNovoDataModule
    from alphanovo.tokenizers import Alphabet


def instantiate_model(
    config: DictConfig,
    alphabet: Alphabet,
) -> pl.LightningModule:
    """Instantiate a model from config with runtime dependencies.

    Parameters
    ----------
    config : DictConfig
        The full Hydra configuration.
    alphabet : Alphabet
        The alphabet instance for tokenization.

    Returns
    -------
    pl.LightningModule
        The instantiated model (AlphaNovo or Casanovo).
    """
    # Convert model config to mutable dict
    model_cfg = OmegaConf.to_container(config.model, resolve=True)

    # Remove keys that aren't constructor parameters (common to all models)
    model_cfg.pop("name", None)
    model_cfg.pop("precursor_encoding", None)

    # Inject runtime dependencies
    model_cfg["alphabet"] = alphabet

    # Inject parameters from other config sections
    model_cfg["precursor_mass_tol"] = config.inference.precursor_mass_tol
    model_cfg["isotope_error_range"] = config.inference.isotope_error_range
    model_cfg["min_peptide_len"] = config.inference.min_peptide_len
    model_cfg["train_label_smoothing"] = config.training.train_label_smoothing
    model_cfg["schedule_type"] = config.training.schedule_type
    model_cfg["warmup_iters"] = config.training.warmup_iters

    is_alphanovo = "alphanovo" in config.model._target_.lower()

    if is_alphanovo:
        # AlphaNovo-specific params
        model_cfg["precursor_encoding_mode"] = config.model.precursor_encoding.mode
        model_cfg["include_rt"] = config.model.precursor_encoding.include_rt
        model_cfg["lr"] = config.training.learning_rate
        model_cfg["weight_decay"] = config.training.weight_decay
        # Remove Casanovo-only params
        model_cfg.pop("top_match", None)
        model_cfg.pop("reverse", None)
    else:
        # Casanovo model - remove AlphaNovo-only params
        model_cfg.pop("use_constraints", None)
        model_cfg.pop("do_sample", None)
        model_cfg.pop("top_k", None)
        model_cfg.pop("top_p", None)
        model_cfg.pop("temperature", None)
        model_cfg.pop("num_return_sequences", None)
        model_cfg.pop("prediction_method", None)
        model_cfg.pop("context_config", None)

    return instantiate(model_cfg)


def instantiate_loggers(config: DictConfig) -> list:
    """Instantiate enabled loggers from config.

    Parameters
    ----------
    config : DictConfig
        The full Hydra configuration containing 'loggers' section.

    Returns
    -------
    list
        List of instantiated logger objects.
    """
    loggers = []

    # Map of logger names to their enable flags in config.logs
    # This reads from config.logs directly to support runtime modifications
    enable_map = {
        "csv": config.logs.csv.enable,
        "tensorboard": config.logs.tb.enable,
        "wandb": config.logs.wandb.enable,
        "comet": config.logs.comet.enable,
    }

    for name, logger_cfg in config.loggers.items():
        # Check enable status from config.logs (not from interpolated value)
        if not enable_map.get(name, False):
            continue

        # Convert to mutable dict and remove the enable flag
        cfg = OmegaConf.to_container(logger_cfg, resolve=True)
        cfg.pop("enable", None)

        # Special handling for Comet logger - inject API key from environment
        if "CometLogger" in cfg.get("_target_", ""):
            cfg["api_key"] = os.environ.get("COMET_API_KEY")

        instantiated_logger = instantiate(cfg)

        # Log hyperparams for TensorBoard and Comet
        if "TensorBoardLogger" in cfg.get("_target_", ""):
            instantiated_logger.log_hyperparams(
                omegaconf.OmegaConf.to_container(
                    config,
                    resolve=True,
                    throw_on_missing=True,
                )
            )
        elif "CometLogger" in cfg.get("_target_", ""):
            instantiated_logger.experiment.log_parameters(
                omegaconf.OmegaConf.to_container(
                    config,
                    resolve=True,
                    throw_on_missing=True,
                )
            )
            if config.logs.comet.tags:
                instantiated_logger.experiment.add_tags(list(config.logs.comet.tags))

        loggers.append(instantiated_logger)

    return loggers


def instantiate_callbacks(
    config: DictConfig,
    loggers: list,
) -> list:
    """Instantiate callbacks from config.

    Parameters
    ----------
    config : DictConfig
        The full Hydra configuration containing 'callbacks' section.
    loggers : list
        List of instantiated loggers (used to determine if LR monitor is needed).

    Returns
    -------
    list
        List of instantiated callback objects.
    """
    # Static callbacks - always instantiated
    callbacks = [instantiate(cb_cfg) for cb_cfg in config.callbacks.static.values()]

    # Map of callback names to their enable flags in config.logs
    # This reads from config.logs directly to support runtime modifications
    enable_map = {
        "lr_monitor": bool(loggers),  # Only if loggers exist
        "log_decoded_peptides": config.logs.wandb.log_decoded_peptides.enable,
        "system_resource_logger": config.logs.system_resource_logger,
        "save_on_preemption": config.training.checkpoint.save_on_preemption,
        "model_summary": config.logs.model_summary.enable,
        "grad_check": config.logs.grad_check.enable,
        "memory_usage": config.logs.memory_usage.enable,
        "progress_bar": not config.debug.enable,  # Disabled in debug mode
    }

    # Optional callbacks - check enable flag from enable_map
    for name, cb_cfg in config.callbacks.optional.items():
        if not enable_map.get(name, False):
            continue

        # Convert to mutable dict and remove enable flag
        cfg = OmegaConf.to_container(cb_cfg, resolve=True)
        cfg.pop("enable", None)

        callbacks.append(instantiate(cfg))

    # Checkpoint callback - only if save_top_k is set
    if config.training.checkpoint.save_top_k is not None:
        callbacks.append(instantiate(config.callbacks.checkpoint))

    return callbacks


def instantiate_trainer(
    config: DictConfig,
    callbacks: list,
    loggers: list,
    strategy: Any,
    plugins: list | None = None,
) -> pl.Trainer:
    """Instantiate Lightning Trainer with runtime-dependent values.

    Parameters
    ----------
    config : DictConfig
        The full Hydra configuration containing 'trainer' section.
    callbacks : list
        List of callback instances.
    loggers : list
        List of logger instances.
    strategy : str | DDPStrategy
        The training strategy.
    plugins : list, optional
        List of plugins (e.g., SLURMEnvironment).

    Returns
    -------
    pl.Trainer
        The instantiated Trainer.
    """
    # Convert to mutable dict
    trainer_cfg = OmegaConf.to_container(config.trainer, resolve=True)

    # Inject runtime values
    trainer_cfg["callbacks"] = callbacks
    trainer_cfg["logger"] = loggers
    trainer_cfg["strategy"] = strategy

    if plugins:
        trainer_cfg["plugins"] = plugins

    # Handle debug mode limits
    if config.debug.enable:
        trainer_cfg["limit_train_batches"] = config.debug.limit_train_batches
        trainer_cfg["limit_val_batches"] = config.debug.limit_val_batches
        trainer_cfg["limit_test_batches"] = config.debug.limit_test_batches
        trainer_cfg["limit_predict_batches"] = config.debug.limit_predict_batches

    # Convert enable_checkpointing to boolean
    trainer_cfg["enable_checkpointing"] = trainer_cfg.get("enable_checkpointing") is not None

    logger.trace(f"Trainer configured with:\n{trainer_cfg}")
    return instantiate(trainer_cfg)


def instantiate_datamodule(  # noqa: PLR0913
    config: DictConfig,
    alphabet: Alphabet,
    train_paths: Iterable[str] | None = None,
    valid_paths: Iterable[str] | None = None,
    test_paths: Iterable[str] | None = None,
    fit_epoch_progress: int = 0,
    fit_step_progress: int = 0,
) -> DeNovoDataModule:
    """Instantiate DataModule with runtime paths and state.

    Parameters
    ----------
    config : DictConfig
        The full Hydra configuration containing 'datamodule' section.
    alphabet : Alphabet
        The alphabet instance for tokenization.
    train_paths : Iterable[str], optional
        Paths to training data.
    valid_paths : Iterable[str], optional
        Paths to validation data.
    test_paths : Iterable[str], optional
        Paths to test data.
    fit_epoch_progress : int, optional
        Epoch progress when resuming from checkpoint.
    fit_step_progress : int, optional
        Step progress when resuming from checkpoint.

    Returns
    -------
    DeNovoDataModule
        The instantiated data module.
    """
    # Convert to mutable dict
    dm_cfg = OmegaConf.to_container(config.datamodule, resolve=True)

    # Inject runtime values
    dm_cfg["alphabet"] = alphabet
    dm_cfg["train_paths"] = train_paths
    dm_cfg["valid_paths"] = valid_paths
    dm_cfg["test_paths"] = test_paths
    dm_cfg["fit_epoch_progress"] = fit_epoch_progress
    dm_cfg["fit_step_progress"] = fit_step_progress

    # Context conditioning
    if config.model.context_config.enabled:
        dm_cfg["context_path"] = config.data.context_path
        dm_cfg["context_dim"] = config.model.context_config.dim
    else:
        dm_cfg["context_path"] = None
        dm_cfg["context_dim"] = None

    return instantiate(dm_cfg)
