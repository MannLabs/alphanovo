"""Executable configuration contracts for the matched ablation studies."""

import math
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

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
        return compose(config_name="train", overrides=[f"+ablations/training={name}", *overrides])


@pytest.fixture(scope="module", params=VARIANTS)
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


def test_studies_have_stable_resumption_paths(study_config):
    name, cfg = study_config
    assert cfg.training.resume_from_checkpoint == "auto"
    assert cfg.training.checkpoint.every_n_train_steps == 100
    assert cfg.ablation.runtime.session_seconds is None
    assert cfg.ablation.runtime.session_steps is None
    assert cfg.ablation.runtime.require_resume is False
    assert cfg.ablation.runtime.verify_restoration is True
    assert cfg.logs.prefix == "./logs/ablations/training"
    assert cfg.logs.path == f"./logs/ablations/training/{name}/seed_3407"
    assert cfg.training.checkpoint.model_save_folder_path == f"./logs/ablations/training/{name}/seed_3407/checkpoints/"
    assert _compose(name, "training.seed.random_seed=3408").logs.path == f"./logs/ablations/training/{name}/seed_3408"
    assert cfg.logs.wandb.id == f"ablation-{name}-seed3407"
    assert cfg.logs.comet.enable is False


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


def test_reference_augmentation_keeps_annotation_masking_and_noise_transforms():
    reference = _compose("baseline")
    assert reference.augmentation.peak_mask_mode == "annotation_aware"
    assert reference.augmentation.peak_mask_prob is None
    assert reference.augmentation.peak_mask_target_keep_rate == 0.9
    assert list(reference.augmentation.peak_mask_intensity_bin_edges) == [
        0.000001,
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.2,
        0.5,
    ]
    assert list(reference.augmentation.peak_mask_intensity_keep_probs) == [
        0.581,
        0.581,
        0.663,
        0.738,
        0.832,
        0.905,
        0.949,
        0.978,
        0.991,
    ]
    assert list(reference.augmentation.peak_mask_noise_keep_probs) == [
        0.184,
        0.184,
        0.264,
        0.338,
        0.451,
        0.572,
        0.666,
        0.751,
        0.814,
    ]
    for key, expected in (
        ("intensity_noise_sigma", 0.1),
        ("mz_jitter_sigma_ppm", 5.0),
        ("precursor_mz_noise_sigma_ppm", 2.5),
    ):
        assert reference.augmentation[key] == expected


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
    assert smoke.compute.devices == 4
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
    assert smoke.ablation.runtime.session_steps == 2
    assert smoke.logs.path == f"./logs/ablations/training/smoke/quick/{name}/seed_3407"
    assert smoke.logs.wandb.enable is False
    assert smoke.logs.comet.enable is False
    assert smoke.logs.csv.enable is True


def test_restart_smoke_keeps_full_update_schedule_and_paths():
    cfg = _compose("baseline", "+ablations/training/smoke=resume_short")
    assert cfg.training.max_steps == 58144
    assert cfg.training.max_epochs == 9
    assert cfg.training.warmup_iters == 1000
    assert cfg.training.full_validation_inference is True
    assert cfg.training.val_check_interval == 0.00005
    assert cfg.debug.limit_train_batches is None
    assert cfg.debug.limit_val_batches == 2
    assert cfg.training.checkpoint.every_n_train_steps == 50
    assert cfg.ablation.runtime.session_seconds == 180
    assert cfg.ablation.runtime.session_steps is None
    assert cfg.loaders.train_batch_size == cfg.loaders.val_batch_size == 16
    assert cfg.compute.devices == 4
    assert cfg.compute.num_nodes == 1
    assert cfg.compute.accelerator == "gpu"
    assert cfg.compute.n_workers == 2
    assert cfg.training.accumulate_grad_batches == 1
    assert cfg.data.hf_streaming.shuffle_buffer_size == 4096
    assert cfg.data.training_data_path == f"{DATA_ROOT}/v0.8.3_ptmsplit/train_peptdeep_bootstrap_5"
    assert (
        cfg.data.validation_data_path
        == f"{DATA_ROOT}/v0.8.3_holdout10/validation_deleaked_by_species/Monodelphis_domestica"
    )
    assert cfg.logs.path == "./logs/ablations/training/smoke/resume_short/baseline/seed_3407"
    assert cfg.logs.wandb.enable is False
    assert cfg.logs.comet.enable is False
    assert cfg.logs.csv.enable is True
    reference = _compose("baseline")
    for key in ("model", "augmentation", "preprocessing"):
        assert OmegaConf.to_container(cfg[key], resolve=True) == OmegaConf.to_container(reference[key], resolve=True)
    assert cfg.data.version == reference.data.version
    assert cfg.data.context_path == reference.data.context_path
    override = _compose(
        "baseline",
        "+ablations/training/smoke=resume_short",
        "logs.prefix=./logs/ablations/training/custom_smoke",
    )
    assert override.compute.devices == 4
    assert override.logs.path == "./logs/ablations/training/custom_smoke/baseline/seed_3407"
