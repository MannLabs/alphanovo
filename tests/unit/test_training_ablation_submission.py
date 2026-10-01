"""Production arrays preserve full schedules and safely resume only their own tasks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.ablations.training import run

CONFIG_DIRECTORY = Path(__file__).resolve().parents[2] / "config"


def compose_variant(manifest):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIRECTORY)):
        return compose(config_name="train", overrides=run.preparation_overrides(manifest))


@pytest.fixture
def prepared_task(tmp_path):
    environment = tmp_path / "environment"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/python").touch()
    destination = tmp_path / "rope_off"
    destination.mkdir()
    manifest = {
        "variant": "rope_off",
        "output_root": str(destination),
        "wandb_id": "ablation-rope-test",
        "source_digest": "old-sources",
        "target_steps": run.TARGET_STEPS,
    }
    configuration = destination / "resolved-config.yaml"
    OmegaConf.save(compose_variant(manifest), configuration, resolve=True)
    manifest["configuration_digest"] = run.configuration_digest(configuration)
    run.write_json(destination / "manifest.json", manifest)
    matrix = {
        "output_root": str(tmp_path),
        "environment": str(environment),
        "tasks": [{"variant": "rope_off", "output_root": str(destination)}],
        "job_id": "111",
    }
    matrix_path = tmp_path / "manifest.json"
    run.write_json(matrix_path, matrix)
    return matrix_path, destination, manifest


@pytest.mark.parametrize("variant", run.remaining_variants())
def test_production_configs_preserve_variant_and_full_budget(variant, tmp_path):
    manifest = {"variant": variant, "output_root": str(tmp_path), "wandb_id": f"test-{variant}"}
    cfg = compose_variant(manifest)
    run.validate_configuration(cfg, manifest)
    assert cfg.ablation.name == variant
    assert cfg.loaders.train_batch_size * cfg.compute.devices * cfg.training.accumulate_grad_batches == 8192
    assert cfg.training.max_epochs == (10 if variant == "bootstrap_none" else 9)
    assert cfg.logs.stonks.id == cfg.logs.wandb.id == manifest["wandb_id"]
    assert cfg.logs.stonks.save_dir == f"{tmp_path}/stonks"
    assert cfg.ablation.runtime.session_seconds == 22 * 3600


def test_resolved_config_can_execute_without_recomposing_presets(prepared_task):
    _, destination, manifest = prepared_task
    with initialize_config_dir(version_base="1.3", config_dir=str(destination)):
        cfg = compose(
            config_name="resolved-config",
            overrides=["training.resume_from_checkpoint=auto", "ablation.runtime.require_resume=true"],
        )
    run.validate_configuration(cfg, manifest)
    assert cfg.training.resume_from_checkpoint == "auto"
    assert cfg.ablation.runtime.require_resume is True
    assert cfg.model.partial_rotary_factor == 0.0


@pytest.mark.parametrize("resumed", [False, True])
def test_sessions_resume_archived_variant_after_source_changes(prepared_task, monkeypatch, resumed):
    matrix_path, destination, manifest = prepared_task
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "111")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_JOB_ID", "112")
    monkeypatch.setattr(run, "source_digest", lambda: "new-sources")
    folder = destination / "checkpoints"
    folder.mkdir()
    if resumed:
        torch.save({"global_step": 5, "alphanovo_ablation_session": {"optimizer_boundary": True}}, folder / "last.ckpt")
    launches = []
    requeues = []

    def train(overrides, *, resumed):
        launches.append((overrides, resumed))
        torch.save(
            {"global_step": 10, "alphanovo_ablation_session": {"optimizer_boundary": True}}, folder / "last.ckpt"
        )

    monkeypatch.setattr(run, "train_session", train)
    monkeypatch.setattr(run, "continue_job", lambda *args: requeues.append(args))
    run.run_session(matrix_path, 0, requeue=True)
    assert launches == [(run.session_overrides(destination, resumed=resumed), resumed)]
    assert requeues == [(10, run.TARGET_STEPS, "112")]
    assert json.loads((destination / "manifest.json").read_text())["source_digest"] == manifest["source_digest"]


def test_other_jobs_never_start_or_requeue_training(prepared_task, monkeypatch):
    matrix_path, _, _ = prepared_task
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "519042")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setattr(run, "train_session", lambda *args, **kwargs: pytest.fail("Unrelated job cannot train"))
    with pytest.raises(ValueError, match="submitted training array task"):
        run.run_session(matrix_path, 0, requeue=True)


def test_modified_config_never_starts_training(prepared_task, monkeypatch):
    matrix_path, destination, _ = prepared_task
    with (destination / "resolved-config.yaml").open("a") as stream:
        stream.write("\nchanged: true\n")
    monkeypatch.setattr(run, "train_session", lambda *args, **kwargs: pytest.fail("Changed config cannot train"))
    with pytest.raises(ValueError, match="configuration changed"):
        run.run_session(matrix_path, 0, requeue=False)


def test_no_progress_never_requeues(prepared_task, monkeypatch):
    matrix_path, destination, _ = prepared_task
    folder = destination / "checkpoints"
    folder.mkdir()
    torch.save({"global_step": 10, "alphanovo_ablation_session": {"optimizer_boundary": True}}, folder / "last.ckpt")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "111")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setattr(run, "train_session", lambda *args, **kwargs: None)
    monkeypatch.setattr(run, "continue_job", lambda *args: pytest.fail("No progress cannot requeue"))
    with pytest.raises(RuntimeError, match="did not advance"):
        run.run_session(matrix_path, 0, requeue=True)


@pytest.mark.parametrize("step", [run.TARGET_STEPS, run.TARGET_STEPS + 1])
def test_complete_or_out_of_range_checkpoint_never_starts_training(prepared_task, monkeypatch, step):
    matrix_path, destination, _ = prepared_task
    folder = destination / "checkpoints"
    folder.mkdir()
    torch.save({"global_step": step, "alphanovo_ablation_session": {"optimizer_boundary": True}}, folder / "last.ckpt")
    monkeypatch.setattr(run, "train_session", lambda *args, **kwargs: pytest.fail("No further training may start"))
    if step == run.TARGET_STEPS:
        run.run_session(matrix_path, 0, requeue=False)
    else:
        with pytest.raises(ValueError, match="outside the training schedule"):
            run.run_session(matrix_path, 0, requeue=False)


def test_array_has_explicit_baseline_resources_and_concurrency(prepared_task):
    matrix_path, _, _ = prepared_task
    matrix = run.load_matrix(matrix_path)
    command = run.submission_command(matrix_path, matrix, 1, "222")
    for value in (
        "--hold",
        "--array=0-0%1",
        "--gres=gpu:b200:8",
        "--qos=g0008",
        "--ntasks-per-node=8",
        "--mem=512G",
        "--time=24:00:00",
        "--signal=USR1@600",
        "--dependency=afterok:222",
    ):
        assert value in command
    assert "experiments/ablations/training/run.sh" in " ".join(command)
    with pytest.raises(ValueError, match="concurrency"):
        run.submission_command(matrix_path, matrix, 0, None)
    with pytest.raises(ValueError, match="numeric"):
        run.submission_command(matrix_path, matrix, 1, "unknown")


def test_job_identity_is_recorded_before_releasing_new_array(prepared_task, monkeypatch):
    matrix_path, _, _ = prepared_task
    matrix = run.load_matrix(matrix_path)
    del matrix["job_id"]
    run.write_json(matrix_path, matrix)
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        if command[0] == "scontrol":
            assert json.loads(matrix_path.read_text())["job_id"] == "12345"
            return SimpleNamespace(stdout="")
        assert command[0] == "sbatch"
        return SimpleNamespace(stdout="12345;dais\n")

    monkeypatch.setattr(run.subprocess, "run", execute)
    result = CliRunner().invoke(run.app, ["submit", "--manifest", str(matrix_path), "--concurrency", "1"])
    assert result.exit_code == 0, result.output
    assert calls[1] == ["scontrol", "release", "12345"]
    assert json.loads(matrix_path.read_text())["concurrency"] == 1
    second = CliRunner().invoke(run.app, ["submit", "--manifest", str(matrix_path)])
    assert second.exit_code != 0
    assert len(calls) == 2


def test_prepare_excludes_existing_baseline_before_creating_artifacts(tmp_path):
    assert len(run.remaining_variants()) == 5
    assert "baseline" not in run.remaining_variants()
    output = tmp_path / "study"
    result = CliRunner().invoke(run.app, ["prepare", "--output-root", str(output), "--variant", "baseline"])
    assert result.exit_code != 0
    assert not output.exists()
