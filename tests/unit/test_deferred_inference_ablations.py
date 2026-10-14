"""Deferred inference uses completed weights and gates full runs on real smoke outputs."""

import json

import h5py
import pytest
import torch
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.ablations.inference import deferred


@pytest.fixture
def completed_checkpoint(tmp_path):
    directory = tmp_path / "training" / "checkpoints"
    directory.mkdir(parents=True)
    checkpoint = directory / "last.ckpt"
    torch.save({"global_step": 58144, "alphanovo_training_session": {"optimizer_boundary": True}}, checkpoint)
    return directory


@pytest.fixture
def inputs(tmp_path, completed_checkpoint):
    source = tmp_path / "source/spectra.hdf"
    source.parent.mkdir()
    with h5py.File(source, "w") as handle:
        handle.create_group("library/precursor_df")
    return {
        "checkpoints": {"baseline": str(completed_checkpoint / "last.ckpt")},
        "datasets": [
            {
                "name": "species",
                "regime": "tryptic",
                "path": str(source),
                "dataset_type": "in_memory",
                "is_preprocessed": False,
            }
        ],
    }


def test_freezes_final_checkpoint_without_linking_mutable_training_file(tmp_path, completed_checkpoint):
    destination = tmp_path / "inference/final.ckpt"
    record = deferred.freeze_checkpoint(completed_checkpoint, destination, 58144)
    assert record["global_step"] == 58144
    assert destination.read_bytes() == (completed_checkpoint / "last.ckpt").read_bytes()
    assert destination.stat().st_ino != (completed_checkpoint / "last.ckpt").stat().st_ino
    torch.save({"global_step": 0}, completed_checkpoint / "last.ckpt")
    assert torch.load(destination, weights_only=False)["global_step"] == 58144


def test_rejects_checkpoint_before_target_without_creating_frozen_file(tmp_path, completed_checkpoint):
    torch.save(
        {"global_step": 58143, "alphanovo_training_session": {"optimizer_boundary": True}},
        completed_checkpoint / "last.ckpt",
    )
    destination = tmp_path / "inference/final.ckpt"
    with pytest.raises(ValueError, match="Expected final step"):
        deferred.freeze_checkpoint(completed_checkpoint, destination, 58144)
    assert not destination.exists()


def test_smoke_retains_architecture_decoders_and_beam_budgets(inputs, tmp_path):
    full = deferred.inference_runner.build_plan(inputs, tmp_path / "full", ["directions", "holdouts"])
    smoke = deferred.smoke_plan(inputs, tmp_path / "smoke", ["directions", "holdouts"])
    assert len(smoke["jobs"]) == 4
    for full_job, smoke_job in zip(full["jobs"], smoke["jobs"], strict=True):
        original, reduced = OmegaConf.create(full_job["config_yaml"]), OmegaConf.create(smoke_job["config_yaml"])
        assert original.model == reduced.model
        assert original.inference.decoder_directions == reduced.inference.decoder_directions
        assert original.preprocessing == reduced.preprocessing
        assert reduced.loaders.val_batch_size == 8
        assert reduced.debug.enable is True
        assert reduced.debug.limit_predict_batches == 1


@pytest.mark.parametrize(
    "variant",
    ["rope_off", "pseudo_none", "rope_off_pseudo_none", "loss_ce_only", "direction_c_to_n_train", "bootstrap_none"],
)
def test_training_variant_smoke_loads_its_own_architecture(inputs, tmp_path, variant):
    inputs["checkpoints"] = {variant: inputs["checkpoints"]["baseline"]}
    record = deferred.smoke_plan(inputs, tmp_path / "smoke", ["holdouts"])
    assert len(record["jobs"]) == 1
    config = OmegaConf.create(record["jobs"][0]["config_yaml"])
    assert config.ablation.name == variant
    assert config.model.partial_rotary_factor == (0.0 if variant in {"rope_off", "rope_off_pseudo_none"} else 0.5)
    assert config.model.precursor_encoding.encoder_pseudo_peak is (
        variant not in {"pseudo_none", "rope_off_pseudo_none"}
    )
    assert config.model.precursor_encoding.encoder_pseudo_peak_charge2 is (
        variant not in {"pseudo_none", "rope_off_pseudo_none"}
    )
    assert list(config.model.decoder_directions) == (
        ["c_to_n"] if variant == "direction_c_to_n_train" else ["n_to_c", "c_to_n"]
    )


@pytest.mark.parametrize("value", ["0.5", "tensor(0.5)", "np.float64(0.5)"])
def test_smoke_validation_requires_actual_predictions_and_finite_metrics(tmp_path, value):
    root = tmp_path / "job/results"
    root.mkdir(parents=True)
    (root / "species_predictions.csv").write_text("spec_idx,score\n1,0.9\n")
    (root / "species_metrics.csv").write_text(f",value\ntest/recall,{value}\n")
    results = deferred.validate_smoke_results({"destination": str(root.parent), "profile": "holdouts"})
    assert results["prediction_rows"] == 1
    assert results["metrics"]["test/recall"] == 0.5
    (root / "species_metrics.csv").write_text(",value\ntest/recall,nan\n")
    with pytest.raises(RuntimeError, match="Nonfinite smoke metric"):
        deferred.validate_smoke_results({"destination": str(root.parent), "profile": "holdouts"})


def test_pilot_stops_on_failed_smoke_and_does_not_write_success(tmp_path, inputs, completed_checkpoint, monkeypatch):
    input_path = tmp_path / "inputs.yaml"
    OmegaConf.save(OmegaConf.create(inputs), input_path)
    output = tmp_path / "pilot"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "variant": "baseline",
                "inputs": str(input_path),
                "checkpoint_root": str(completed_checkpoint),
                "output_root": str(output),
                "studies": ["directions", "holdouts"],
                "target_steps": 58144,
            }
        )
    )
    monkeypatch.setenv("SLURM_JOB_ID", "pilot-test")
    monkeypatch.setenv("SLURM_NTASKS", "1")

    def fail(**kwargs):
        raise RuntimeError("GPU smoke failed")

    monkeypatch.setattr(deferred.inference_runner, "run", fail)
    result = CliRunner().invoke(deferred.app, ["--spec", str(spec)])
    assert isinstance(result.exception, RuntimeError)
    assert "GPU smoke failed" in str(result.exception)
    assert (output / "full/manifest.json").exists()
    assert not (output / "pilot.json").exists()
