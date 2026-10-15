"""Runtime wiring for matched ablations."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from alphanovo.runtime.mixins import TrainingMixin
from alphanovo.tokenizers import Alphabet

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
