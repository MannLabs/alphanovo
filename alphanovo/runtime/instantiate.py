"""Hydra instantiation utilities for configuration-driven object creation."""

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


def instantiate_model(config: DictConfig, alphabet: Alphabet) -> pl.LightningModule:
    """Instantiate a model from config with runtime dependencies."""
    model_cfg = OmegaConf.to_container(config.model, resolve=True)

    # Remove non-constructor keys
    for key in ("name", "precursor_encoding"):
        model_cfg.pop(key, None)

    # Inject runtime dependency (alphabet can't be in YAML)
    model_cfg["alphabet"] = alphabet

    return instantiate(model_cfg)


def instantiate_loggers(config: DictConfig) -> list:
    """Instantiate enabled loggers from config."""
    loggers = []
    enable_flags = {
        "csv": config.logs.csv.enable,
        "tensorboard": config.logs.tb.enable,
        "wandb": config.logs.wandb.enable,
        "comet": config.logs.comet.enable,
    }

    for name, logger_cfg in config.loggers.items():
        if not enable_flags.get(name, False):
            continue

        cfg = OmegaConf.to_container(logger_cfg, resolve=True)
        cfg.pop("enable", None)

        if "CometLogger" in cfg.get("_target_", ""):
            cfg["api_key"] = os.environ.get("COMET_API_KEY")

        inst_logger = instantiate(cfg)

        # Log hyperparams
        hyperparams = omegaconf.OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        if "TensorBoardLogger" in cfg.get("_target_", ""):
            inst_logger.log_hyperparams(hyperparams)
        elif "CometLogger" in cfg.get("_target_", ""):
            inst_logger.experiment.log_parameters(hyperparams)
            if config.logs.comet.tags:
                inst_logger.experiment.add_tags(list(config.logs.comet.tags))

        loggers.append(inst_logger)

    return loggers


def instantiate_callbacks(config: DictConfig, loggers: list) -> list:
    """Instantiate callbacks from config."""
    callbacks = [instantiate(cb) for cb in config.callbacks.static.values()]

    enable_flags = {
        "lr_monitor": bool(loggers),
        "log_decoded_peptides": config.logs.wandb.log_decoded_peptides.enable,
        "system_resource_logger": config.logs.system_resource_logger,
        "save_on_preemption": config.training.checkpoint.save_on_preemption,
        "model_summary": config.logs.model_summary.enable,
        "grad_check": config.logs.grad_check.enable,
        "memory_usage": config.logs.memory_usage.enable,
        "progress_bar": not config.debug.enable,
    }

    for name, cb_cfg in config.callbacks.optional.items():
        if not enable_flags.get(name, False):
            continue
        cfg = OmegaConf.to_container(cb_cfg, resolve=True)
        cfg.pop("enable", None)
        callbacks.append(instantiate(cfg))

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
    """Instantiate Lightning Trainer with runtime-dependent values."""
    trainer_cfg = OmegaConf.to_container(config.trainer, resolve=True)
    trainer_cfg.update({"callbacks": callbacks, "logger": loggers, "strategy": strategy})

    if plugins:
        trainer_cfg["plugins"] = plugins

    if config.debug.enable:
        trainer_cfg.update(
            {
                "limit_train_batches": config.debug.limit_train_batches,
                "limit_val_batches": config.debug.limit_val_batches,
                "limit_test_batches": config.debug.limit_test_batches,
                "limit_predict_batches": config.debug.limit_predict_batches,
            }
        )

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
    """Instantiate DataModule with runtime paths and state."""
    dm_cfg = OmegaConf.to_container(config.datamodule, resolve=True)
    dm_cfg.update(
        {
            "alphabet": alphabet,
            "train_paths": train_paths,
            "valid_paths": valid_paths,
            "test_paths": test_paths,
            "fit_epoch_progress": fit_epoch_progress,
            "fit_step_progress": fit_step_progress,
            "context_path": config.data.context_path if config.model.context_config.enabled else None,
            "context_dim": config.model.context_config.dim if config.model.context_config.enabled else None,
        }
    )
    return instantiate(dm_cfg)
