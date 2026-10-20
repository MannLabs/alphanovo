"""Composition tests for repository Hydra presets."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf.errors import InterpolationResolutionError
from pyprojroot import here


def test_v083_data_and_two_gpu_overrides_compose() -> None:
    """Production data composes with resource overrides on a queue preset."""
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        cfg = compose(
            config_name="train",
            overrides=[
                "data=dais_metaptcm_v083_hf",
                "hydra/launcher=slurm_dais_h200_gpu1",
                "hydra.launcher.cpus_per_task=8",
                "hydra.launcher.tasks_per_node=2",
                "hydra.launcher.mem_gb=480",
                "~hydra.launcher.gpus_per_node",
                "~hydra.launcher.gpus_per_task",
                "hydra.launcher.additional_parameters.gres=gpu:h200:2",
            ],
            return_hydra_config=True,
        )

    assert cfg.data.version == "v0.8.3_holdout10"
    assert cfg.data.training_data_path.endswith("/v0.8.3_holdout10/train_peptdeep_bootstrap_5")
    assert cfg.data.validation_data_path.endswith(
        "/v0.8.3_holdout10/validation_deleaked_by_species/Monodelphis_domestica"
    )
    assert cfg.hydra.launcher.tasks_per_node == 2
    assert cfg.hydra.launcher.additional_parameters.gres == "gpu:h200:2"


def test_only_canonical_augmentation_presets_exist() -> None:
    names = {path.name for path in (Path(here()) / "config" / "augmentation").glob("*.yaml")}

    assert names == {"default.yaml", "none.yaml"}


@pytest.mark.parametrize("variant", ["baseline", "bootstrap_none"])
@pytest.mark.parametrize(
    ("preset", "expected_max_steps"),
    [("production=reference", 58144), ("smoke=quick", 4)],
)
def test_ablation_training_uses_optimizer_budget(hydra_config, variant, preset, expected_max_steps) -> None:
    """The full optimizer budget derives from 10 epochs on MetaPTCM."""
    config = hydra_config(overrides=[f"+ablations/training={variant}", f"+ablations/training/{preset}"])

    assert config.training.max_epochs == -1
    assert config.training.max_steps == expected_max_steps


@pytest.fixture
def massive_config(hydra_config):
    return hydra_config(
        overrides=[
            "+ablations/training=baseline",
            "+ablations/training/production=massive",
        ],
    )


def test_massive_uses_operator_dataset_roots(massive_config, monkeypatch, tmp_path) -> None:
    massive_root = tmp_path / "massive"
    evaluation_root = tmp_path / "evaluation"
    monkeypatch.setenv("ALPHANOVO_MASSIVE_DATA_ROOT", str(massive_root))
    monkeypatch.setenv("ALPHANOVO_METAPTCM_EVAL_ROOT", str(evaluation_root))

    assert massive_config.data.training_data_path == str(massive_root / "train")
    assert massive_config.data.validation_data_path == str(evaluation_root / "Monodelphis_domestica")
    assert massive_config.data.version == "massive_metaptcm_deleaked"
    assert massive_config.data.context_path is None
    assert massive_config.data.dataset_type == "streaming"
    assert massive_config.data.limit_loaded_files is None
    assert massive_config.data.hf_streaming.shuffle_buffer_size == 1000000
    assert massive_config.training.max_steps == 58144  # Budget derived from 10 epochs on MetaPTCM.
    assert massive_config.training.max_epochs == -1


@pytest.mark.parametrize(
    ("environment_variable", "data_key"),
    [
        ("ALPHANOVO_MASSIVE_DATA_ROOT", "training_data_path"),
        ("ALPHANOVO_METAPTCM_EVAL_ROOT", "validation_data_path"),
    ],
)
def test_massive_requires_dataset_roots(massive_config, monkeypatch, environment_variable, data_key) -> None:
    monkeypatch.delenv(environment_variable, raising=False)

    with pytest.raises(InterpolationResolutionError, match=environment_variable):
        _ = massive_config.data[data_key]
