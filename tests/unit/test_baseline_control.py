"""Baseline continuation must preserve the reference schedule and fail safely."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def control():
    path = Path(__file__).resolve().parents[2] / "experiments/ablations/baseline.py"
    spec = importlib.util.spec_from_file_location("baseline_control", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def baseline_manifest(tmp_path):
    return {"output_root": str(tmp_path), "wandb_id": "baseline-test", "source_digest": "frozen", "target_steps": 58144}


def test_baseline_overrides_do_not_compress_scientific_schedule(control, baseline_manifest):
    fresh = control.session_overrides(baseline_manifest, resumed=False)
    resumed = control.session_overrides(baseline_manifest, resumed=True)
    assert "+ablations/training=baseline" in fresh
    assert "+ablations/training/production=reference" in fresh
    assert "training.resume_from_checkpoint=none" in fresh
    assert "ablation.runtime.require_resume=false" in fresh
    assert "training.resume_from_checkpoint=auto" in resumed
    assert "ablation.runtime.require_resume=true" in resumed
    assert all("smoke" not in value and not value.startswith("training.max_steps=") for value in fresh)
    assert all(f"logs.wandb.id={baseline_manifest['wandb_id']}" in values for values in (fresh, resumed))


def test_continuation_requires_a_completed_safe_checkpoint(control, tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        control.checkpoint_progress(tmp_path)
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    torch.save({"global_step": 40, "alphanovo_ablation_session": {"optimizer_boundary": True}}, folder / "last.ckpt")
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
def test_source_changes_do_not_block_baseline_continuation(control, tmp_path, monkeypatch, baseline_manifest, resumed):
    baseline_manifest["job_id"] = "12345"
    (tmp_path / "manifest.json").write_text(json.dumps(baseline_manifest))
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    if resumed:
        torch.save(
            {"global_step": 40, "alphanovo_ablation_session": {"optimizer_boundary": True}}, folder / "last.ckpt"
        )
    calls = []
    requeues = []

    def train(overrides, *, resumed):
        calls.append((overrides, resumed))
        torch.save(
            {"global_step": 42, "alphanovo_ablation_session": {"optimizer_boundary": True}}, folder / "last.ckpt"
        )

    monkeypatch.setattr(control, "source_digest", lambda: "modified")
    monkeypatch.setattr(control, "train_session", train)
    monkeypatch.setattr(control, "continue_job", lambda *args: requeues.append(args))
    control.run_session(tmp_path, requeue=True)
    assert calls == [(control.session_overrides(baseline_manifest, resumed=resumed), resumed)]
    assert requeues == [(42, 58144, "12345")]
    assert json.loads((tmp_path / "manifest.json").read_text())["source_digest"] == "frozen"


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
