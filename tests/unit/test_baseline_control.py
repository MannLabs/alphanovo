"""Baseline continuation must preserve the reference schedule and fail safely."""

import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


@pytest.fixture
def control():
    path = Path(__file__).resolve().parents[2] / "experiments/ablations/baseline.py"
    spec = importlib.util.spec_from_file_location("baseline_control", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def reference_config_tree(tmp_path, monkeypatch):
    repository = Path(__file__).resolve().parents[2]
    source = tmp_path / "source"
    shutil.copytree(repository / "config", source / "config")
    shutil.copytree(repository / "experiments/ablations/training", source / "experiments/ablations/training")
    monkeypatch.chdir(source)
    return source


@pytest.fixture
def baseline_manifest(control, tmp_path, reference_config_tree, monkeypatch):
    manifest = {
        "output_root": str(tmp_path),
        "wandb_id": "baseline-test",
        "source_digest": "frozen",
        "target_steps": 58144,
    }

    def archive(command, **kwargs):
        with initialize_config_dir(version_base="1.3", config_dir=str(reference_config_tree / "config")):
            configuration = compose(config_name="train", overrides=command[2:-3])
        return SimpleNamespace(stdout=OmegaConf.to_yaml(configuration, resolve=True))

    monkeypatch.setattr(control.subprocess, "run", archive)
    control.archive_configuration(tmp_path, reference_config_tree / ".venv", manifest)
    return manifest


def test_baseline_preparation_does_not_compress_scientific_schedule(control, baseline_manifest):
    fresh = control.preparation_overrides(baseline_manifest)
    assert "+ablations/training=baseline" in fresh
    assert "+ablations/training/production=reference" in fresh
    assert "training.resume_from_checkpoint=none" in fresh
    assert "training.session.require_resume=false" in fresh
    assert all("smoke" not in value and not value.startswith("training.max_steps=") for value in fresh)
    assert f"logs.wandb.id={baseline_manifest['wandb_id']}" in fresh


def test_continuation_requires_a_completed_safe_checkpoint(control, tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        control.checkpoint_progress(tmp_path)
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    torch.save({"global_step": 40, "alphanovo_training_session": {"optimizer_boundary": True}}, folder / "last.ckpt")
    assert control.checkpoint_progress(tmp_path) == 40


def test_requeue_only_when_incomplete_and_only_the_current_job(control, monkeypatch):
    commands = []
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setattr(control.subprocess, "run", lambda args, **kwargs: commands.append(args))
    control.continue_job(58144, 58144, "12345")
    assert not commands
    control.continue_job(2000, 58144, "12345")
    assert commands == [["scontrol", "requeue", "12345"]]
    with pytest.raises(ValueError, match="current"):
        control.continue_job(2000, 58144, "54321")


@pytest.mark.parametrize("resumed", [False, True])
def test_live_config_changes_do_not_alter_baseline_continuation(
    control, tmp_path, monkeypatch, baseline_manifest, reference_config_tree, resumed
):
    baseline_manifest["job_id"] = "12345"
    (tmp_path / "manifest.json").write_text(json.dumps(baseline_manifest))
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    if resumed:
        torch.save(
            {"global_step": 40, "alphanovo_training_session": {"optimizer_boundary": True}}, folder / "last.ckpt"
        )
    calls = []
    requeues = []
    source = reference_config_tree / "experiments/ablations/training/base.yaml"
    source.write_text(source.read_text().replace("  dropout: 0.1\n", "  dropout: 0.2\n"))
    with initialize_config_dir(version_base="1.3", config_dir=str(reference_config_tree / "config")):
        live_configuration = compose(config_name="train", overrides=control.preparation_overrides(baseline_manifest))
    assert live_configuration.model.dropout == 0.2

    def train(overrides, *, resumed):
        calls.append((overrides, resumed))
        with initialize_config_dir(version_base="1.3", config_dir=str(tmp_path)):
            configuration = compose(config_name="resolved-config", overrides=overrides[2:])
        assert configuration.model.dropout == 0.1
        assert configuration.training.resume_from_checkpoint == ("auto" if resumed else "none")
        assert configuration.training.session.require_resume is resumed
        torch.save(
            {"global_step": 42, "alphanovo_training_session": {"optimizer_boundary": True}}, folder / "last.ckpt"
        )

    monkeypatch.setattr(control, "source_digest", lambda: "modified")
    monkeypatch.setattr(control, "train_session", train)
    monkeypatch.setattr(control, "continue_job", lambda *args: requeues.append(args))
    control.run_session(tmp_path, requeue=True)
    assert calls == [(control.session_overrides(tmp_path, resumed=resumed), resumed)]
    assert not any(value.startswith("+ablations/") for value in calls[0][0])
    assert requeues == [(42, 58144, "12345")]
    assert json.loads((tmp_path / "manifest.json").read_text())["source_digest"] == "frozen"


def test_changed_archived_configuration_never_starts_training(control, tmp_path, monkeypatch, baseline_manifest):
    (tmp_path / "manifest.json").write_text(json.dumps(baseline_manifest))
    configuration = tmp_path / "resolved-config.yaml"
    configuration.write_text(configuration.read_text().replace("dropout: 0.1", "dropout: 0.2"))
    monkeypatch.setattr(
        control, "train_session", lambda *args, **kwargs: pytest.fail("Changed config started training")
    )
    with pytest.raises(ValueError, match="configuration changed"):
        control.run_session(tmp_path, requeue=False)


@pytest.mark.parametrize("field", ["output_root", "target_steps"])
def test_manifest_mismatch_never_starts_training(control, tmp_path, monkeypatch, baseline_manifest, field):
    baseline_manifest[field] = str(tmp_path / "other") if field == "output_root" else 2
    (tmp_path / "manifest.json").write_text(json.dumps(baseline_manifest))
    monkeypatch.setattr(control, "train_session", lambda *args, **kwargs: pytest.fail("No training may run"))
    with pytest.raises(ValueError, match="manifest"):
        control.run_session(tmp_path, requeue=False)


def test_submission_matches_original_hardware_and_has_explicit_limits(control, tmp_path):
    command = control.submission_command(tmp_path, tmp_path / "env")
    assert command[0] == "sbatch"
    for argument in ("--gres=gpu:b200:8", "--qos=g0008", "--time=24:00:00", "--mem=512G", "--signal=USR1@600"):
        assert argument in command
    assert "--requeue" in command


def test_submission_explicitly_gates_production_on_preflight(control, tmp_path):
    command = control.submission_command(tmp_path, tmp_path / "env", afterok="12345")
    assert "--dependency=afterok:12345" in command
    with pytest.raises(ValueError, match="numeric"):
        control.submission_command(tmp_path, tmp_path / "env", afterok="unknown")
