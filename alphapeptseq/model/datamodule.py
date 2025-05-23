"""Data loaders for the de novo sequencing task."""

import functools
import os
import random
from typing import Optional

import lightning.pytorch as pl
import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

from alphapeptseq.dataset.collate import custom_collate
from alphapeptseq.dataset.dataset import (
    SpectraDataset,
    SpectraIterableDataset,
    UniformSpectraDataset,
)
from alphapeptseq.tokenizers import Alphabet


class ResumableRandomSampler(torch.utils.data.Sampler):
    """A sampler that resumes from the last epoch. It skips the first
    `initial_num_batches_to_skip` batches of the dataset and proceeds to create
    indices for the rest of the dataset. For the subsequent epoch, all indices
    are used."""

    def __init__(
        self,
        data_source: torch.utils.data.Dataset,
        trainer: pl.Trainer,
        seed: int,
        batch_size: int = 1,
        initial_num_batches_to_skip: int = 0,
        epoch_to_resume_from: int = 0,
    ):
        self.data_source = data_source
        self.num_samples = len(self.data_source)
        self.trainer = trainer
        self.seed = seed
        self.batch_size = batch_size
        self.initial_num_batches_to_skip = initial_num_batches_to_skip
        self.epoch_to_resume_from = epoch_to_resume_from

        self._indices = []
        self._update_indices_for_epoch(self.epoch_to_resume_from, is_init=True)

    def _update_indices_for_epoch(
        self, current_epoch: int, is_init: bool = False
    ):
        if not is_init:
            return

        current_epoch_seed = self.seed + current_epoch
        g = torch.Generator()
        g.manual_seed(current_epoch_seed)
        all_indices = torch.randperm(self.num_samples, generator=g).tolist()

        samples_to_skip_count = 0
        if (
            current_epoch == self.epoch_to_resume_from
            and self.initial_num_batches_to_skip > 0
        ):
            samples_to_skip_count = (
                self.initial_num_batches_to_skip * self.batch_size
            )
            samples_to_skip_count = min(samples_to_skip_count, self.num_samples)

        self._indices = all_indices[samples_to_skip_count:]

    def __iter__(self):
        self._update_indices_for_epoch(self.trainer.current_epoch)
        return iter(self._indices)

    def __len__(self):
        self._update_indices_for_epoch(self.trainer.current_epoch)
        return len(self._indices)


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
    n_peaks : Optional[int]
        The number of top-n most intense peaks to keep in each spectrum. `None`
        retains all peaks.
    min_mz : float
        The minimum m/z to include. The default is 140 m/z, in order to exclude
        TMT and iTRAQ reporter ions.
    max_mz : float
        The maximum m/z to include.
    min_intensity : float
        Remove peaks whose intensity is below `min_intensity` percentage of the
        base peak intensity.
    remove_precursor_tol : float
        Remove peaks within the given mass tolerance in Dalton around the
        precursor mass.
    n_workers : int, optional
        The number of workers to use for data loading. By default, the number of
        available CPU cores on the current machine is used.
    random_state : Optional[int]
        The NumPy random state. ``None`` leaves mass spectra in the order they
        were parsed.
    is_preprocessed : bool
        Whether the data is preprocessed.
    min_sequence_coverage : float
        The minimum sequence coverage to include, ranges from 0 to 1.
    seed : int
        The seed to use for the random number generator.
    """

    def __init__(
        self,
        train_paths: Optional[str] = None,
        valid_paths: Optional[str] = None,
        test_paths: Optional[str] = None,
        limit_loaded_files: Optional[int] = None,
        train_batch_size: int = 128,
        eval_batch_size: int = 1028,
        n_peaks: Optional[int] = 150,
        min_mz: float = 50.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        dataset_type: str = "uniform",
        n_workers: Optional[int] = None,
        random_state: Optional[int] = None,
        shuffle_train: bool = True,
        shuffle_val: bool = False,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
        alphabet: Alphabet = None,
        seed: int = 42,
    ):
        super().__init__()
        self.train_paths = train_paths
        self.valid_paths = valid_paths
        self.test_paths = test_paths
        self.limit_loaded_files = limit_loaded_files
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.n_peaks = n_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol = remove_precursor_tol
        self.n_workers = n_workers if n_workers is not None else os.cpu_count()
        self.rng = np.random.default_rng(random_state)
        self.train_dataset = None
        self.valid_dataset = None
        self.test_dataset = None
        self.shuffle_train = shuffle_train
        self.shuffle_val = shuffle_val
        self.dataset_type = dataset_type
        if alphabet is None:
            raise ValueError("Alphabet is required")
        self.collate_fn = functools.partial(custom_collate, alphabet=alphabet)
        self.is_preprocessed = is_preprocessed
        self.min_sequence_coverage = min_sequence_coverage
        self.seed = seed

    def setup(self, stage: str = None, annotated: bool = True) -> None:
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
        if self.dataset_type == "uniform":
            dataset_class = UniformSpectraDataset
        elif self.dataset_type == "spectra":
            dataset_class = SpectraDataset
        elif self.dataset_type == "spectra_iterable":
            dataset_class = SpectraIterableDataset
        else:
            raise ValueError(
                f"Unknown dataset type: {self.dataset_type}, "
                "must be one of ['uniform', 'spectra', "
                "'spectra_iterable']"
            )

        make_dataset_fn = functools.partial(
            dataset_class,
            limit_loaded_files=self.limit_loaded_files,
            n_peaks=self.n_peaks,
            min_mz=self.min_mz,
            max_mz=self.max_mz,
            min_intensity=self.min_intensity,
            remove_precursor_tol=self.remove_precursor_tol,
            is_preprocessed=self.is_preprocessed,
            min_sequence_coverage=self.min_sequence_coverage,
        )

        if stage == "fit" or stage is None:
            if self.train_paths is not None and self.train_dataset is None:
                logger.trace("Creating training dataset")
                self.train_dataset = make_dataset_fn(
                    self.train_paths,
                    random_state=self.rng,
                )
                logger.info(f"Training dataset: {len(self.train_dataset)}")

        if stage in ("fit", "validate") or stage is None:
            if self.valid_paths is not None and self.valid_dataset is None:
                logger.trace("Creating validation dataset")
                self.valid_dataset = make_dataset_fn(self.valid_paths)
                logger.info(f"Validation dataset: {len(self.valid_dataset)}")

        if stage in ("test", "predict") or stage is None:
            if self.test_paths is not None and self.test_dataset is None:
                logger.trace("Creating test/predict dataset")
                self.test_dataset = make_dataset_fn(self.test_paths)
                if hasattr(
                    self.test_dataset, "__len__"
                ):  # Iterable datasets might not have len immediately
                    logger.info(
                        f"Test/Predict dataset: {len(self.test_dataset)}"
                    )
                else:
                    logger.info("Test/Predict dataset (Iterable) created.")

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the training DataLoader."""
        if self.train_dataset is None:
            raise RuntimeError(
                "The train_dataset is not initialized. Please call setup() before "
                "accessing the dataloader."
            )

        sampler = None
        if isinstance(self.train_dataset, torch.utils.data.IterableDataset):
            if self.shuffle_train:
                logger.warning(
                    "For IterableDatasets, shuffling is typically handled within the "
                    "dataset's __iter__ method. The `shuffle_train` flag of the "
                    "DataModule indicates intent but doesn't directly map to "
                    "DataLoader's shuffle parameter for IterableDatasets."
                )
            if self.n_workers > 4:
                logger.warning(
                    "Large number of workers degrades the performance of "
                    "IterableDatasets. Number of workers is set to 4. Consider reducing."
                )
        else:
            num_batches_to_skip_train = 0
            if (
                self.trainer
                and hasattr(self.trainer, "fit_loop")
                and hasattr(self.trainer.fit_loop, "epoch_loop")
                and hasattr(self.trainer.fit_loop.epoch_loop, "batch_progress")
                and self.trainer.fit_loop.epoch_loop.batch_progress.current.processed
                > 0
            ):
                num_batches_to_skip_train = self.trainer.fit_loop.epoch_loop.batch_progress.current.processed
                logger.info(f"Resuming. Skipping: {num_batches_to_skip_train}")

            if self.shuffle_train:
                epoch_for_sampler_init = 0
                if self.trainer and hasattr(self.trainer, "current_epoch"):
                    epoch_for_sampler_init = self.trainer.current_epoch

                sampler = ResumableRandomSampler(
                    data_source=self.train_dataset,
                    trainer=self.trainer,
                    seed=self.seed,
                    batch_size=self.train_batch_size,
                    initial_num_batches_to_skip=num_batches_to_skip_train,
                    epoch_to_resume_from=epoch_for_sampler_init,
                )
            else:
                if num_batches_to_skip_train * self.train_batch_size > 0:
                    logger.warning(
                        "Resuming a non-shuffled DataLoader: SequentialSampler will restart from the "
                        "beginning of the dataset. For resumable sequential loading, a custom sampler is needed."
                    )
                sampler = torch.utils.data.SequentialSampler(self.train_dataset)

        return DataLoader(
            self.train_dataset,
            sampler=sampler,
            batch_size=self.train_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=True if self.n_workers > 0 else False,
            worker_init_fn=seed_worker,
            shuffle=False,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the validation DataLoader."""
        return DataLoader(
            self.valid_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=True,
            worker_init_fn=seed_worker,
            shuffle=False,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the test DataLoader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=True,
            worker_init_fn=seed_worker,
            shuffle=False,
        )

    def predict_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the predict DataLoader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=self.n_workers,
            persistent_workers=True if self.n_workers > 0 else False,
            worker_init_fn=seed_worker,
            shuffle=False,
        )


def seed_worker(worker_id: int):
    """Seed each DataLoader worker for full reproducibility."""
    worker_seed = (
        torch.initial_seed() % 2**32
    )  # get seed set by pl.seed_everything
    np.random.seed(worker_seed)
    random.seed(worker_seed)
