"""Runtime wiring for matched ablations and bounded recovery checkpoints."""

from pathlib import Path
from unittest.mock import sentinel

import lightning.pytorch as pl
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from alphanovo.runtime.mixins import SetupMixin, TrainingMixin
from alphanovo.tokenizers import Alphabet
from tests.test_hf_streaming_dataset import _make_hf_split, _sample_shard_data_many

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@pytest.fixture
def runtime_config(tmp_path):
    def make_config(name="baseline", *overrides):
        with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
            cfg = compose(config_name="train", overrides=[f"+ablations/training={name}", *overrides])
        cfg.compute.n_workers = 0
        cfg.compute.accelerator = "cpu"
        cfg.training.checkpoint.model_save_folder_path = str(tmp_path / "checkpoints")
        cfg.logs.wandb.enable = False
        cfg.logs.comet.enable = False
        return cfg

    return make_config


@pytest.fixture
def training_runtime(runtime_config):
    def make_runtime(name="baseline", *overrides):
        runtime = TrainingMixin()
        runtime.config = runtime_config(name, *overrides)
        runtime.alphabet = Alphabet()
        return runtime

    return make_runtime


@pytest.mark.parametrize(
    ("variant", "overrides", "expected"),
    [
        ("baseline", ("model.decoder_directions=[n_to_c]", "model.decode_direction=n_to_c"), ("n_to_c",)),
        ("direction_c_to_n_train", (), ("c_to_n",)),
    ],
)
def test_runtime_passes_selected_decoder_directions(training_runtime, monkeypatch, variant, overrides, expected):
    runtime = training_runtime(variant, *overrides)
    monkeypatch.setattr("alphanovo.runtime.mixins.AlphaNovo", lambda **params: params)

    model_params = runtime._initialize_alphanovo_model()

    assert model_params["decoder_directions"] == expected
    assert model_params["decode_direction"] == expected[0]


@pytest.mark.parametrize(
    ("variant", "overrides"),
    [
        ("loss_ce_only", ()),
        ("baseline", ("training.multi_objective.fragment_annotation.enabled=false",)),
    ],
)
def test_runtime_preserves_annotations_for_augmentation_without_fragment_loss(training_runtime, variant, overrides):
    runtime = training_runtime(variant, *overrides)
    runtime.initialize_data_module(train_paths="/unused/train")

    assert runtime.datamodule.train_peak_field_columns == ("fragment_types", "fragment_charges", "fragment_numbers")
    assert runtime.datamodule.augmentation_config.peak_mask_target_keep_rate == 0.9


def test_runtime_rejects_in_memory_annotation_augmentation(training_runtime):
    runtime = training_runtime("loss_ce_only")
    runtime.config.data.dataset_type = "in_memory"

    with pytest.raises(ValueError, match="streaming"):
        runtime.initialize_data_module(train_paths="/unused/train")


def test_evaluation_only_runtime_does_not_require_peak_annotations(training_runtime):
    runtime = training_runtime("loss_ce_only")
    runtime.initialize_data_module(valid_paths="/unused/validation")

    assert runtime.datamodule.train_peak_field_columns == ()


def test_ce_only_annotation_augmentation_collates_real_arrow(training_runtime, tmp_path):
    data = _sample_shard_data_many(1)
    data.update(
        sequence=["PEPTIDE"],
        nAA=[7],
        mzs=[[100.0, 200.0, 300.0, 400.0, 600.0, 700.0]],
        intensities=[[0.1, 0.2, 0.3, 0.4, 0.6, 0.7]],
        fragment_types=[[98, 255, 121, 98, 255, 121]],
        fragment_charges=[[1, 255, 2, 1, 255, 2]],
        fragment_numbers=[[3, 255, 4, 3, 255, 4]],
    )
    split = _make_hf_split(tmp_path, "ce_only", [data])
    runtime = training_runtime("loss_ce_only")
    runtime.config.loaders.train_batch_size = 1
    runtime.config.training.accumulate_grad_batches = 1
    runtime.config.loaders.is_preprocessed = True
    runtime.initialize_data_module(train_paths=str(split))
    runtime.datamodule.setup("fit")

    batch = next(iter(runtime.datamodule.train_dataloader()))

    assert batch["fragment_types"].shape[1] >= 5
    assert batch["fragment_types"].shape == batch["fragment_charges"].shape == batch["fragment_numbers"].shape
    torch.testing.assert_close(
        batch["fragment_charges"][batch["fragment_types"] == 98],
        torch.ones_like(batch["fragment_charges"][batch["fragment_types"] == 98]),
    )
    assert batch["spectra"].shape[1] == batch["fragment_types"].shape[1]


def test_runtime_registers_training_session_callback(runtime_config, monkeypatch):
    setup = SetupMixin()
    setup.config = runtime_config()
    setup.callbacks = []
    monkeypatch.setattr(
        "alphanovo.runtime.mixins.TrainingSession",
        lambda config: sentinel.session if config is setup.config else None,
        raising=False,
    )
    setup._setup_callbacks()

    assert sentinel.session in setup.callbacks


def test_regular_streaming_runtime_registers_training_session_callback(runtime_config, monkeypatch):
    setup = SetupMixin()
    setup.config = OmegaConf.create(OmegaConf.to_container(runtime_config(), resolve=True))
    del setup.config["ablation"]
    setup.config.training.session.enabled = False
    setup.callbacks = []
    monkeypatch.setattr("alphanovo.runtime.mixins.TrainingSession", lambda config: sentinel.session, raising=False)
    setup._setup_callbacks()

    assert sentinel.session in setup.callbacks


def test_regular_in_memory_runtime_skips_training_session_callback(runtime_config, monkeypatch):
    setup = SetupMixin()
    setup.config = runtime_config()
    setup.config.data.dataset_type = "in_memory"
    setup.config.training.session.enabled = False
    setup.callbacks = []
    monkeypatch.setattr("alphanovo.runtime.mixins.TrainingSession", lambda config: sentinel.session)

    setup._setup_callbacks()

    assert sentinel.session not in setup.callbacks


class _CheckpointModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def training_step(self, batch, batch_idx):
        return self.weight.square()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_periodic_checkpoint_files_remain_bounded(runtime_config, tmp_path):
    setup = SetupMixin()
    setup.config = runtime_config()
    setup.config.training.checkpoint.every_n_train_steps = 1
    periodic, best = setup._create_checkpoint_callback()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=4,
        logger=False,
        callbacks=[periodic],
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(_CheckpointModel(), DataLoader(TensorDataset(torch.arange(8)), batch_size=1))
    checkpoints = list(Path(setup.config.training.checkpoint.model_save_folder_path).glob("*.ckpt"))

    assert sorted(path.name for path in checkpoints) == ["last.ckpt", "periodic-epoch00-step000004.ckpt"]
    assert best.monitor == "val/pep_recall"
    assert best.save_top_k == setup.config.training.checkpoint.save_top_k
