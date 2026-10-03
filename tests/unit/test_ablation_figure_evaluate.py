"""Sparse figure inference preserves immutable inputs and requires real smoke outputs."""

import json
from pathlib import Path

import h5py
import pytest
import torch
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.ablations.figures import evaluate


@pytest.fixture
def figure_spec(tmp_path):
    checkpoint = tmp_path / "completed" / "final.ckpt"
    checkpoint.parent.mkdir()
    torch.save(
        {"global_step": 58144, "alphanovo_ablation_session": {"optimizer_boundary": True}, "weights": torch.ones(2)},
        checkpoint,
    )
    datasets = []
    for name, regime in (
        ("Monodelphis_domestica", "nontryptic"),
        ("Phaeodactylum_tricornutum", "tryptic"),
        ("Chromera_Velia", "nontryptic"),
        ("Oryzias_latipes", "nontryptic"),
        ("N_crassa", "phospho"),
    ):
        source = tmp_path / "source" / f"{name}.hdf"
        source.parent.mkdir(exist_ok=True)
        with h5py.File(source, "w") as handle:
            handle.create_group("library/precursor_df")
        datasets.append(
            {"name": name, "regime": regime, "path": str(source), "dataset_type": "in_memory", "is_preprocessed": False}
        )
    inputs = tmp_path / "inputs.yaml"
    OmegaConf.save(OmegaConf.create({"checkpoints": {"baseline": str(checkpoint)}, "datasets": datasets}), inputs)
    profiles = ["holdouts", "direction_n_to_c", "direction_c_to_n", "direction_pooled", "no_beam_search"]
    settings = {
        "checkpoint": str(checkpoint),
        "inputs": str(inputs),
        "output_root": str(tmp_path / "evaluations"),
        "studies": ["directions", "beam_search"],
        "selectors": [
            *[{"profile": profile, "dataset": datasets[0]["name"]} for profile in profiles],
            *[{"profile": "no_beam_search", "dataset": dataset["name"]} for dataset in datasets[1:]],
        ],
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(settings))
    return path, settings


@pytest.fixture
def allocation(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "figure-pilot-test")
    monkeypatch.setenv("SLURM_NTASKS", "1")


def successful_smoke(**kwargs):
    record = json.loads(kwargs["manifest"].read_text())
    job = record["jobs"][kwargs["index"]]
    root = Path(job["destination"]) / "results"
    root.mkdir()
    (root / "validation_predictions.csv").write_text("spec_idx,score\n1,0.9\n")
    (root / "validation_metrics.csv").write_text(",value\ntest/recall,0.5\n")


def test_sparse_pilot_reuses_checkpoint_and_plans_only_requested_measurements(figure_spec, allocation, monkeypatch):
    path, settings = figure_spec
    checkpoint = Path(settings["checkpoint"])
    identity = evaluate.inference_runner.file_provenance(checkpoint)
    payload = checkpoint.read_bytes()
    monkeypatch.setattr(evaluate.inference_runner, "run", successful_smoke)
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert result.exit_code == 0, result.output
    root = Path(settings["output_root"])
    full = json.loads((root / "full/manifest.json").read_text())
    smoke = json.loads((root / "smoke/manifest.json").read_text())
    proof = json.loads((root / "pilot.json").read_text())
    assert len(full["jobs"]) == 9
    assert [job["index"] for job in full["jobs"]] == list(range(9))
    assert {(job["profile"], job["dataset"]) for job in full["jobs"]} == {
        (selector["profile"], selector["dataset"]) for selector in settings["selectors"]
    }
    assert len(smoke["jobs"]) == 5
    assert {job["dataset"] for job in smoke["jobs"]} == {"Monodelphis_domestica"}
    assert all(OmegaConf.create(job["config_yaml"]).loaders.val_batch_size == 8 for job in smoke["jobs"])
    assert len(proof["smoke"]) == 5
    assert proof["checkpoint"]["source"] == identity
    assert proof["checkpoint"]["reused"] is True
    assert not list(root.rglob("*.ckpt"))
    assert checkpoint.read_bytes() == payload
    assert evaluate.inference_runner.file_provenance(checkpoint) == identity
    assert not list((root / "full").rglob("results"))


@pytest.mark.parametrize("selectors", [[], [{"profile": "missing", "dataset": "Monodelphis_domestica"}]])
def test_sparse_pilot_rejects_missing_selector_without_outputs(figure_spec, allocation, selectors):
    path, settings = figure_spec
    settings["selectors"] = selectors
    path.write_text(json.dumps(settings))
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert isinstance(result.exception, ValueError)
    assert not Path(settings["output_root"]).exists()


def test_sparse_pilot_rejects_duplicate_selectors(figure_spec, allocation):
    path, settings = figure_spec
    settings["selectors"].append(settings["selectors"][0])
    path.write_text(json.dumps(settings))
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert isinstance(result.exception, ValueError)
    assert "unique" in str(result.exception)
    assert not Path(settings["output_root"]).exists()


@pytest.mark.parametrize(("step", "boundary"), [(58143, True), (58144, False)])
def test_checkpoint_must_be_final_and_at_an_optimizer_boundary(figure_spec, step, boundary):
    _, settings = figure_spec
    path = Path(settings["checkpoint"])
    torch.save({"global_step": step, "alphanovo_ablation_session": {"optimizer_boundary": boundary}}, path)
    with pytest.raises(ValueError):
        evaluate.validate_checkpoint(path)


def test_checkpoint_replacement_during_read_is_rejected(figure_spec, monkeypatch):
    _, settings = figure_spec
    path = Path(settings["checkpoint"])
    original = evaluate.torch.load

    def replace_after_load(*args, **kwargs):
        checkpoint = original(*args, **kwargs)
        with path.open("ab") as handle:
            handle.write(b"changed")
        return checkpoint

    monkeypatch.setattr(evaluate.torch, "load", replace_after_load)
    with pytest.raises(ValueError, match="Checkpoint changed"):
        evaluate.validate_checkpoint(path)


@pytest.mark.parametrize("failure", ["raise", "empty", "nonfinite", "checkpoint_mutation"])
def test_smoke_failure_never_writes_pilot_success(figure_spec, allocation, monkeypatch, failure):
    path, settings = figure_spec

    def fail(**kwargs):
        if failure == "raise":
            raise RuntimeError("Inference smoke failed")
        successful_smoke(**kwargs)
        record = json.loads(kwargs["manifest"].read_text())
        root = Path(record["jobs"][kwargs["index"]]["destination"]) / "results"
        if failure == "empty":
            (root / "validation_predictions.csv").write_text("spec_idx,score\n")
        elif failure == "nonfinite":
            (root / "validation_metrics.csv").write_text(",value\ntest/recall,nan\n")
        else:
            with Path(settings["checkpoint"]).open("ab") as handle:
                handle.write(b"changed")

    monkeypatch.setattr(evaluate.inference_runner, "run", fail)
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert isinstance(result.exception, (RuntimeError, ValueError))
    assert (Path(settings["output_root"]) / "full/manifest.json").exists()
    assert not (Path(settings["output_root"]) / "pilot.json").exists()


def test_pilot_requires_a_single_allocated_task(figure_spec, monkeypatch):
    path, settings = figure_spec
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert isinstance(result.exception, RuntimeError)
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setenv("SLURM_NTASKS", "2")
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert isinstance(result.exception, RuntimeError)
    assert not Path(settings["output_root"]).exists()


def test_pilot_rejects_existing_output_and_shared_source_writes(figure_spec, allocation):
    path, settings = figure_spec
    root = Path(settings["output_root"])
    root.mkdir()
    marker = root / "retained.txt"
    marker.write_text("original")
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert isinstance(result.exception, FileExistsError)
    assert marker.read_text() == "original"
    settings["output_root"] = "/dais/fs/scratch/mleb/alphanovo/forbidden"
    path.write_text(json.dumps(settings))
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert isinstance(result.exception, ValueError)
    assert "read-only" in str(result.exception)


def test_pilot_rejects_an_input_checkpoint_different_from_specification(figure_spec, allocation):
    path, settings = figure_spec
    inputs = OmegaConf.load(settings["inputs"])
    inputs.checkpoints.baseline = str(Path(settings["checkpoint"]).with_name("different.ckpt"))
    OmegaConf.save(inputs, settings["inputs"])
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert isinstance(result.exception, ValueError)
    assert "exact specification file" in str(result.exception)
    assert not Path(settings["output_root"]).exists()


def test_single_training_checkpoint_validation_allows_omitted_selectors(figure_spec, allocation, monkeypatch):
    path, settings = figure_spec
    inputs = OmegaConf.load(settings["inputs"])
    inputs.checkpoints = {"rope_off_pseudo_none": settings["checkpoint"]}
    inputs.datasets = inputs.datasets[:1]
    OmegaConf.save(inputs, settings["inputs"])
    settings["studies"] = ["holdouts"]
    settings.pop("selectors")
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(evaluate.inference_runner, "run", successful_smoke)
    result = CliRunner().invoke(evaluate.app, ["--spec", str(path)])
    assert result.exit_code == 0, result.output
    root = Path(settings["output_root"])
    full = json.loads((root / "full/manifest.json").read_text())
    proof = json.loads((root / "pilot.json").read_text())
    assert len(full["jobs"]) == len(proof["smoke"]) == 1
    assert full["selectors"] is None
    job = full["jobs"][0]
    assert job["variant"] == "rope_off_pseudo_none"
    assert job["dataset"] == "Monodelphis_domestica"
    config = OmegaConf.create(job["config_yaml"])
    assert config.model.partial_rotary_factor == 0.0
    assert config.model.precursor_encoding.encoder_pseudo_peak is False
    assert config.model.precursor_encoding.encoder_pseudo_peak_charge2 is False
