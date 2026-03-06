"""Data loaders for the de novo sequencing task."""

import functools
import os
from typing import Any

import lightning.pytorch as pl
import torch
import torch.distributed as dist
from loguru import logger
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.dataset.augmentation import AugmentationConfig, build_augmentation
from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.io import seed_worker

DATASET_CLASSES = {
    "in_memory": InMemoryDataset,
    "streaming": StreamingDataset,
}


class DeNovoDataModule(pl.LightningDataModule):
    """
    Data loader to prepare MS/MS spectra for a Casanovo predictor.

    Parameters
    ----------
    train_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the training data.
    valid_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the validation data.
    test_paths : Optional[str]
        Path to the directory containing spectral library files corresponding to the testing data.
    train_batch_size : int
        The batch size to use for training.
    eval_batch_size : int
        The batch size to use for inference.
    preprocessing : PreprocessingConfig
        Shared spectrum preprocessing parameters.
    n_workers : int, optional
        The number of workers to use for data loading. By default, the number of
        available CPU cores on the current machine is used.
    is_preprocessed : bool
        Whether the data is preprocessed.
    min_sequence_coverage : float
        The minimum sequence coverage to include, ranges from 0 to 1.
    seed : int
        The seed to use for the random number generator.
    context_path : str | None
        Path to JSON file containing instrument context vectors. If provided,
        context vectors will be looked up and included in each batch.
    context_dim : int
        Dimension of the context vectors stored in the JSON file.
    """

    _MAX_ITERABLE_WORKERS = 4

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        train_paths: str | None = None,
        valid_paths: str | None = None,
        test_paths: str | None = None,
        limit_loaded_files: int | None = None,
        train_batch_size: int = 128,
        eval_batch_size: int = 128,
        preprocessing: PreprocessingConfig = PreprocessingConfig(),
        dataset_type: str = "in_memory",
        n_workers: int | None = None,
        min_sequence_coverage: float = 0.0,
        alphabet: Alphabet | None = None,
        seed: int = 42,
        context_path: str | None = None,
        context_dim: int = 16,
        *,
        shuffle_train: bool = True,
        shuffle_val: bool = False,
        is_preprocessed: bool = False,
        include_rt: bool = False,
        hf_shuffle_buffer_size: int,
        augmentation_config: AugmentationConfig | None = None,
        use_ms1: bool = False,
        ms1_window_da: float = 5.0,
        ms1_n_peaks: int = 200,
        include_pif: bool = False,
    ) -> None:
        super().__init__()
        self.augmentation_config = augmentation_config
        self.train_paths = train_paths
        self.valid_paths = valid_paths
        self.test_paths = test_paths
        self.limit_loaded_files = limit_loaded_files
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.preprocessing = preprocessing
        self.n_workers = n_workers if n_workers is not None else (os.cpu_count() or 1)
        self.train_dataset = None
        self.valid_dataset = None
        self.test_dataset = None
        self.shuffle_train = shuffle_train
        self.shuffle_val = shuffle_val
        self.dataset_type = dataset_type
        if self.dataset_type not in DATASET_CLASSES:
            raise ValueError(f"Unsupported dataset type: {self.dataset_type}, must be one of {sorted(DATASET_CLASSES)}")
        if alphabet is None:
            raise ValueError("Alphabet is required")
        self.context_path = context_path
        self.context_dim = context_dim
        self.use_ms1 = use_ms1
        self.ms1_window_da = ms1_window_da
        self.ms1_n_peaks = ms1_n_peaks
        self.include_pif = include_pif
        self.collate_fn = Collator(
            alphabet=alphabet,
            include_rt=include_rt,
            include_pif=include_pif,
            include_context=context_path is not None,
            use_ms1=use_ms1,
        )
        self.is_preprocessed = is_preprocessed
        self.min_sequence_coverage = min_sequence_coverage
        self.seed = seed
        self.include_rt = include_rt
        self.hf_shuffle_buffer_size = hf_shuffle_buffer_size

        self._generator = torch.Generator()
        self._generator.manual_seed(seed)

    def _create_and_log_dataset(
        self,
        name: str,
        paths: str,
        make_dataset_fn: Any,
        *,
        shuffle: bool = False,
        **extra_kwargs: Any,
    ) -> torch.utils.data.Dataset:
        """Create a dataset instance and log its size."""
        logger.trace(f"Creating {name} dataset")
        if self.dataset_type == "streaming":
            extra_kwargs["shuffle"] = shuffle
        ds = make_dataset_fn(paths, **extra_kwargs)
        if self.dataset_type == "streaming":
            logger.info(f"{name} dataset (global examples): {ds.global_num_examples}")
        elif hasattr(ds, "__len__"):
            logger.info(f"{name} dataset: {len(ds)}")
        else:
            logger.info(f"{name} dataset (Iterable) created.")
        return ds

    def setup(self, stage: str | None = None, *, annotated: bool = True) -> None:
        """
        Set up the PyTorch Datasets.

        Parameters
        ----------
        stage : str {"fit", "validate", "test", "predict"}
            The stage indicating which Datasets to prepare. All are prepared by
            default if stage is None (manual call).
        annotated: bool
            True if peptide sequence annotations are available for the test
            data.
        """
        dataset_class = DATASET_CLASSES[self.dataset_type]

        dataset_kwargs: dict[str, Any] = {
            "preprocessing": self.preprocessing,
            "is_preprocessed": self.is_preprocessed,
            "min_sequence_coverage": self.min_sequence_coverage,
            "context_path": self.context_path,
            "context_dim": self.context_dim,
            "include_pif": self.include_pif,
        }
        if self.dataset_type == "streaming":
            dataset_kwargs["shuffle_buffer_size"] = self.hf_shuffle_buffer_size
            dataset_kwargs["seed"] = self.seed
            if self.use_ms1:
                dataset_kwargs["use_ms1"] = True
                dataset_kwargs["ms1_window_da"] = self.ms1_window_da
                dataset_kwargs["ms1_n_peaks"] = self.ms1_n_peaks
        else:
            dataset_kwargs["limit_loaded_files"] = self.limit_loaded_files
            if self.use_ms1:
                dataset_kwargs["use_ms1"] = True
                dataset_kwargs["ms1_window_da"] = self.ms1_window_da
                dataset_kwargs["ms1_n_peaks"] = self.ms1_n_peaks

        make_dataset_fn = functools.partial(dataset_class, **dataset_kwargs)

        if (stage == "fit" or stage is None) and self.train_paths is not None and self.train_dataset is None:
            train_kwargs: dict[str, Any] = {}
            if self.augmentation_config is not None:
                train_kwargs["augmentation"] = build_augmentation(self.augmentation_config)
                train_kwargs["precursor_mz_noise_ppm"] = (
                    self.augmentation_config.precursor_mz_noise_sigma_ppm if self.augmentation_config.enabled else 0.0
                )
            self.train_dataset = self._create_and_log_dataset(
                "Training",
                self.train_paths,
                make_dataset_fn,
                shuffle=self.shuffle_train,
                **train_kwargs,
            )

        if (stage in ("fit", "validate") or stage is None) and (
            self.valid_paths is not None and self.valid_dataset is None
        ):
            self.valid_dataset = self._create_and_log_dataset(
                "Validation",
                self.valid_paths,
                make_dataset_fn,
                shuffle=self.shuffle_val,
            )

        if (stage in ("test", "predict") or stage is None) and (
            self.test_paths is not None and self.test_dataset is None
        ):
            self.test_dataset = self._create_and_log_dataset(
                "Test/Predict",
                self.test_paths,
                make_dataset_fn,
                shuffle=self.shuffle_val,
            )

    def _distributed_sampler(
        self,
        dataset: torch.utils.data.Dataset,
        *,
        shuffle: bool,
        drop_last: bool,
    ) -> DistributedSampler | None:
        if isinstance(dataset, torch.utils.data.IterableDataset):
            return None
        if not dist.is_initialized():
            return None
        world_size = int(dist.get_world_size())
        if world_size <= 1:
            return None
        return DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=int(dist.get_rank()),
            shuffle=shuffle,
            seed=self.seed,
            drop_last=drop_last,
        )

    def _resolve_num_workers(self, dataset: torch.utils.data.Dataset) -> int:
        """Return an effective worker count for the given dataset type."""
        num_workers = self.n_workers
        if isinstance(dataset, torch.utils.data.IterableDataset) and num_workers > self._MAX_ITERABLE_WORKERS:
            logger.warning(
                f"IterableDataset num_workers capped from {num_workers} to "
                f"{self._MAX_ITERABLE_WORKERS} to avoid performance degradation."
            )
            num_workers = self._MAX_ITERABLE_WORKERS
        return num_workers

    def _make_dataloader(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int,
        *,
        shuffle: bool,
        drop_last: bool,
        use_distributed_sampler: bool = True,
    ) -> DataLoader:
        """Build a DataLoader with optional distributed sampling."""
        sampler = (
            self._distributed_sampler(dataset, shuffle=shuffle, drop_last=drop_last)
            if use_distributed_sampler
            else None
        )
        num_workers = self._resolve_num_workers(dataset)
        return DataLoader(
            dataset,
            sampler=sampler,
            batch_size=batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            worker_init_fn=seed_worker,
            generator=self._generator,
            drop_last=drop_last,
            shuffle=shuffle if sampler is None and not isinstance(dataset, torch.utils.data.IterableDataset) else False,
        )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the training DataLoader."""
        if self.train_dataset is None:
            raise RuntimeError(
                "Training dataset is not initialized. Call setup(stage='fit') before train_dataloader()."
            )
        return self._make_dataloader(
            self.train_dataset,
            self.train_batch_size,
            shuffle=self.shuffle_train,
            drop_last=True,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the validation DataLoader."""
        if self.valid_dataset is None:
            raise RuntimeError("Validation dataset is not initialized. Call setup(stage='fit'|'validate') first.")
        return self._make_dataloader(
            self.valid_dataset,
            self.eval_batch_size,
            shuffle=self.shuffle_val,
            drop_last=False,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the test DataLoader."""
        if self.test_dataset is None:
            raise RuntimeError("Test dataset is not initialized. Call setup(stage='test') before test_dataloader().")
        return self._make_dataloader(
            self.test_dataset,
            self.eval_batch_size,
            shuffle=False,
            drop_last=False,
        )

    def predict_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the predict DataLoader."""
        if self.test_dataset is None:
            raise RuntimeError("Predict dataset is not initialized. Call setup(stage='predict') first.")
        return self._make_dataloader(
            self.test_dataset,
            self.eval_batch_size,
            shuffle=False,
            drop_last=False,
            use_distributed_sampler=False,
        )
