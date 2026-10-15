"""Executable configuration contracts for the matched ablation studies."""

import json
import math
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

import alphanovo.utils.resolvers  # noqa: F401
from alphanovo.dataset.augmentation import AugmentationConfig

VARIANTS = (
    "baseline",
    "rope_off",
    "pseudo_none",
    "rope_off_pseudo_none",
    "loss_ce_only",
    "direction_c_to_n_train",
    "bootstrap_none",
)
DATA_ROOT = "/dais/fs/scratch/mleb/alphanovo/metaptcm"
CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def _compose(name, *overrides):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="train",
            overrides=[f"+ablations/training={name}", *overrides],
            return_hydra_config=True,
        )
    cfg.hydra.runtime.output_dir = str(CONFIG_DIR.parent / "logs/test-ablation-compose" / name)
    HydraConfig.instance().set_config(cfg)
    return cfg


@pytest.fixture(autouse=True)
def restore_hydra_runtime():
    previous = HydraConfig.instance().cfg
    yield
    HydraConfig.instance().cfg = previous


@pytest.fixture
def massive_split(tmp_path):
    root = tmp_path / "massive"
    split = root / "train"
    split.mkdir(parents=True)
    metadata = root / "dataset_info.json"
    metadata.write_text(json.dumps({"splits": {"train": {"num_examples": 10 * 8192 + 17}}}))
    return split, metadata


@pytest.fixture(params=VARIANTS)
def study_config(request):
    return request.param, _compose(request.param)


def test_studies_keep_validation_update_budget_and_optimizer(study_config):
    name, cfg = study_config
    assert cfg.ablation.name == name
    assert cfg.data.version == "v0.8.3_ptmsplit"
    assert cfg.data.dataset_type == "streaming"
    assert (
        cfg.data.validation_data_path
        == f"{DATA_ROOT}/v0.8.3_holdout10/validation_deleaked_by_species/Monodelphis_domestica"
    )
    assert cfg.data.context_path == f"{DATA_ROOT}/v0.8.3_holdout10/tto/context.json"
    if name == "bootstrap_none":
        assert cfg.data.training_data_path == f"{DATA_ROOT}/v0.8.3_ptmsplit/train"
        assert cfg.training.max_epochs == 10
    else:
        assert cfg.data.training_data_path == f"{DATA_ROOT}/v0.8.3_ptmsplit/train_peptdeep_bootstrap_5"
        assert cfg.training.max_epochs == 9
    assert (
        cfg.loaders.train_batch_size
        * cfg.compute.devices
        * cfg.compute.num_nodes
        * cfg.training.accumulate_grad_batches
        == 8192
    )
    assert cfg.loaders.val_batch_size == 512
    assert cfg.training.max_steps == 58144
    assert cfg.training.warmup_iters == 1000
    assert cfg.training.precision == "bf16-mixed"
    assert cfg.training.schedule_type == "cosine"
    assert cfg.training.seed.random_seed == 3407
    assert cfg.optimizer.type == "muon"
    assert OmegaConf.to_container(cfg.optimizer, resolve=True) == {
        "type": "muon",
        "lr": 0.001,
        "momentum": 0.95,
        "nesterov": True,
        "ns_steps": 5,
        "weight_decay": 0.1,
        "adjust_lr_fn": "match_rms_adamw",
        "adamw_lr": 0.0003,
        "adamw_betas": [0.9, 0.999],
        "adamw_eps": 1e-8,
        "adamw_weight_decay": 1e-5,
    }


def test_studies_start_fresh_with_native_final_checkpoints(study_config):
    _, cfg = study_config
    assert cfg.training.resume_from_checkpoint == "none"
    assert "session" not in cfg.training
    assert cfg.training.checkpoint.every_n_train_steps == cfg.training.max_steps
    assert cfg.logs.wandb.resume == "never"
    assert cfg.training.checkpoint.model_save_folder_path == f"{cfg.logs.path}/checkpoints/"


def test_studies_supply_valid_architecture_and_augmentation(study_config):
    _, cfg = study_config
    assert cfg.model.dim_model == 512
    assert cfg.model.n_head == 8
    assert cfg.model.dim_feedforward == 2048
    assert cfg.model.encoder_n_layers == cfg.model.decoder_n_layers == 9
    assert cfg.model.activation == "swiglu"
    assert 0.0 <= cfg.model.partial_rotary_factor <= 1.0
    assert math.isfinite(cfg.model.partial_rotary_factor)
    assert cfg.model.decode_direction in cfg.model.decoder_directions
    assert set(cfg.model.decoder_directions) <= {"n_to_c", "c_to_n"}
    assert len(cfg.model.decoder_directions) == len(set(cfg.model.decoder_directions))
    assert cfg.model.context_conditioning.enabled is False
    assert cfg.model.precursor_encoding.include_rt is False
    assert cfg.model.cross_attn_geometry_mode == "multislope"
    aug = AugmentationConfig.from_mapping(OmegaConf.to_container(cfg.augmentation, resolve=True))
    assert math.isfinite(aug.intensity_noise_sigma)
    assert math.isfinite(aug.mz_jitter_sigma_ppm)


@pytest.mark.parametrize(
    ("name", "factor", "z1", "z2", "retrieval"),
    [
        ("baseline", 0.5, True, True, True),
        ("rope_off", 0.0, True, True, True),
        ("pseudo_none", 0.5, False, False, True),
        ("rope_off_pseudo_none", 0.0, False, False, True),
    ],
)
def test_rope_pseudopeak_and_retrieval_controls_compose(name, factor, z1, z2, retrieval):
    cfg = _compose(name)
    assert cfg.model.partial_rotary_factor == factor
    assert cfg.model.precursor_encoding.encoder_pseudo_peak is z1
    assert cfg.model.precursor_encoding.encoder_pseudo_peak_charge2 is z2
    assert cfg.training.multi_objective.fragment_annotation.retrieval_enabled is retrieval


def test_combined_ablation_changes_only_rope_and_precursor_pseudopeaks():
    baseline = _compose("baseline")
    combined = _compose("rope_off_pseudo_none")
    expected_model = OmegaConf.to_container(baseline.model, resolve=True)
    expected_model["partial_rotary_factor"] = 0.0
    expected_model["precursor_encoding"]["encoder_pseudo_peak"] = False
    expected_model["precursor_encoding"]["encoder_pseudo_peak_charge2"] = False
    assert OmegaConf.to_container(combined.model, resolve=True) == expected_model
    for key in ("data", "training", "optimizer", "augmentation", "preprocessing", "loaders", "compute"):
        expected = OmegaConf.to_container(baseline[key], resolve=True)
        actual = OmegaConf.to_container(combined[key], resolve=True)
        if key == "training":
            expected["checkpoint"].pop("model_save_folder_path")
            actual["checkpoint"].pop("model_save_folder_path")
        assert actual == expected


@pytest.mark.parametrize(
    ("name", "directions", "reporting", "corpus", "epochs"),
    [
        ("direction_c_to_n_train", ["c_to_n"], "c_to_n", "train_peptdeep_bootstrap_5", 9),
        ("bootstrap_none", ["n_to_c", "c_to_n"], "c_to_n", "train", 10),
    ],
)
def test_direction_and_corpus_controls_keep_matched_split(name, directions, reporting, corpus, epochs):
    cfg = _compose(name)
    assert list(cfg.model.decoder_directions) == directions
    assert cfg.model.decode_direction == reporting
    assert cfg.data.training_data_path == f"{DATA_ROOT}/v0.8.3_ptmsplit/{corpus}"
    assert cfg.training.max_epochs == epochs


def test_studies_use_current_default_augmentation(study_config):
    _, cfg = study_config
    expected = OmegaConf.load(CONFIG_DIR / "augmentation/default.yaml")
    assert OmegaConf.to_container(cfg.augmentation, resolve=True) == OmegaConf.to_container(expected, resolve=True)


def test_ce_only_disables_auxiliary_objectives():
    reference = _compose("baseline").training.multi_objective
    assert reference.enabled is True
    assert reference.fragment_annotation.enabled is True
    assert reference.fragment_annotation.weight == 0.2
    assert reference.composition.enabled is True
    assert reference.composition.weight == 0.2
    assert _compose("loss_ce_only").training.multi_objective.enabled is False


@pytest.mark.parametrize("name", VARIANTS)
def test_quick_smoke_keeps_each_study_model_and_dataset(name):
    study = _compose(name)
    smoke = _compose(name, "+ablations/training/smoke=quick")
    for key in ("model", "augmentation", "preprocessing"):
        assert OmegaConf.to_container(smoke[key], resolve=True) == OmegaConf.to_container(study[key], resolve=True)
    assert OmegaConf.to_container(smoke.training.multi_objective, resolve=True) == OmegaConf.to_container(
        study.training.multi_objective, resolve=True
    )
    assert smoke.data.training_data_path == study.data.training_data_path
    assert smoke.data.validation_data_path == study.data.validation_data_path
    assert smoke.data.context_path == study.data.context_path
    assert smoke.data.limit_loaded_files is None
    assert smoke.data.hf_streaming.shuffle_buffer_size == 1024
    assert smoke.compute.n_workers == 2
    assert smoke.loaders.train_batch_size == smoke.loaders.val_batch_size == 8
    assert smoke.compute.devices == 2
    assert smoke.compute.num_nodes == 1
    assert smoke.compute.accelerator == "gpu"
    assert smoke.training.accumulate_grad_batches == 1
    assert smoke.training.max_steps == 4
    assert smoke.training.max_epochs == 10
    assert smoke.training.warmup_iters == 1
    assert smoke.training.full_validation_inference is True
    assert smoke.training.val_check_interval == 0.5
    assert smoke.debug.enable is True
    assert smoke.debug.limit_train_batches == 4
    assert smoke.debug.limit_val_batches == 2
    assert smoke.training.checkpoint.every_n_train_steps == 1
    assert smoke.training.checkpoint.save_top_k == 1
    assert "session" not in smoke.training
    assert smoke.training.max_steps == 4
    assert smoke.logs.prefix == "./logs/ablations/training/smoke/quick"
    assert smoke.logs.path == HydraConfig.get().runtime.output_dir
    assert smoke.logs.wandb.enable is False
    assert smoke.logs.comet.enable is False
    assert smoke.logs.csv.enable is True


@pytest.mark.parametrize(
    ("profile", "devices", "partition", "minutes", "memory"),
    [
        ("+ablations/training/production=reference", 8, "gpu", 1440, 512),
        ("+ablations/training/smoke=quick", 2, "gpudev", 15, 64),
    ],
)
def test_submitit_allocation_matches_native_distributed_training(profile, devices, partition, minutes, memory):
    cfg = _compose("baseline", profile)
    launcher = cfg.hydra.launcher

    assert launcher._target_ == "hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher"
    assert launcher.nodes == cfg.compute.num_nodes == 1
    assert launcher.tasks_per_node == cfg.compute.devices == devices
    assert "gpus_per_node" not in launcher or launcher.gpus_per_node is None
    assert "gpus_per_task" not in launcher or launcher.gpus_per_task is None
    assert launcher.partition == partition
    assert launcher.timeout_min == minutes
    assert launcher.mem_gb == memory
    assert launcher.array_parallelism == 1
    assert launcher.max_num_timeout == 0
    assert launcher.additional_parameters["no-requeue"] is True
    assert launcher.additional_parameters.gres == f"gpu:b200:{devices}"
    assert "--gpu-bind=none" in launcher.srun_args
    assert "--gres-flags=allow-task-sharing" in launcher.srun_args


def test_full_study_can_depend_on_successful_smoke_without_a_custom_submitter():
    cfg = _compose(
        "baseline",
        "+ablations/training/production=reference",
        "+hydra.launcher.additional_parameters.dependency=afterok:12345",
    )

    assert cfg.hydra.launcher.additional_parameters.dependency == "afterok:12345"
    assert cfg.training.max_steps == 58144
    assert cfg.loaders.train_batch_size * cfg.compute.devices * cfg.training.accumulate_grad_batches == 8192


def test_massive_configuration_reaches_fixed_budget_from_saved_split_metadata(massive_split):
    split, _metadata = massive_split
    cfg = _compose(
        "baseline",
        "+ablations/training/production=massive",
        f"data.training_data_path={split}",
        f"data.validation_data_path={split.parents[1] / 'evaluation/Monodelphis_domestica'}",
    )
    steps_per_epoch = 10

    assert cfg.data.training_data_path == str(split)
    assert cfg.data.validation_data_path == str(split.parents[1] / "evaluation/Monodelphis_domestica")
    assert cfg.data.context_path is None
    assert cfg.model.context_conditioning.enabled is False
    assert cfg.model.precursor_encoding.include_rt is False
    assert cfg.training.max_steps == 58144
    assert cfg.training.max_epochs * steps_per_epoch >= cfg.training.max_steps
    assert (cfg.training.max_epochs - 1) * steps_per_epoch < cfg.training.max_steps
    assert cfg.hydra.launcher.tasks_per_node == cfg.compute.devices == 8


def test_massive_epoch_resolver_rejects_a_split_smaller_than_an_effective_batch(massive_split):
    split, metadata = massive_split
    metadata.write_text(json.dumps({"splits": {"train": {"num_examples": 8191}}}))
    cfg = _compose("baseline", "+ablations/training/production=massive", f"data.training_data_path={split}")

    with pytest.raises(InterpolationResolutionError, match="too small"):
        _ = cfg.training.max_epochs


def test_massive_smoke_preserves_corpus_and_uses_its_bounded_update_budget(massive_split):
    split, _metadata = massive_split
    cfg = _compose(
        "baseline",
        "+ablations/training/production=massive",
        f"data.training_data_path={split}",
        "+ablations/training/smoke=quick",
    )

    assert cfg.data.training_data_path == str(split)
    assert cfg.data.context_path is None
    assert cfg.training.max_steps == 4
    assert cfg.training.max_epochs == 10
    assert cfg.hydra.launcher.tasks_per_node == cfg.compute.devices == 2
