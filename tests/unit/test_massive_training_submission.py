"""MASSIVE production runs preserve their budget and safely continue their own job."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.ablations.training import massive

CONFIG_DIRECTORY = Path(__file__).resolve().parents[2] / "config"


def compose_production(manifest):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIRECTORY)):
        return compose(config_name="train", overrides=massive.preparation_overrides(manifest))


@pytest.fixture
def prepared_run(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    (data_root / "train").mkdir(parents=True)
    (data_root / "dataset_info.json").write_text(json.dumps({"splits": {"train": {"num_examples": 28_207_031}}}))
    evaluation_root = tmp_path / "evaluation"
    (evaluation_root / "Monodelphis_domestica").mkdir(parents=True)
    (evaluation_root / "dataset_info.json").write_text(
        json.dumps({"splits": {"Monodelphis_domestica": {"num_examples": 16}}})
    )
    environment = tmp_path / "environment"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/python").touch()
    monkeypatch.setenv("ALPHANOVO_MASSIVE_DATA_ROOT", str(data_root))
    monkeypatch.setenv("ALPHANOVO_METAPTCM_EVAL_ROOT", str(evaluation_root))
    destination = tmp_path / "production"
    destination.mkdir()
    manifest = {
        "variant": "baseline",
        "output_root": str(destination),
        "wandb_id": "massive-baseline-test",
        "data_root": str(data_root),
        "evaluation_root": str(evaluation_root),
        "max_epochs": 17,
        "train_examples": 28_207_031,
        "target_steps": massive.TARGET_STEPS,
        "environment": str(environment),
        "gpus": 8,
        "gpu_type": "b200",
        "source_digest": "recorded-source",
        "job_id": "111",
    }
    configuration = destination / "resolved-config.yaml"
    OmegaConf.save(compose_production(manifest), configuration, resolve=True)
    manifest["configuration_digest"] = massive.configuration_digest(configuration)
    (destination / "manifest.json").write_text(json.dumps(manifest))
    return destination, manifest


def save_checkpoint(destination, step):
    folder = destination / "checkpoints"
    folder.mkdir(exist_ok=True)
    torch.save({"global_step": step, "alphanovo_ablation_session": {"optimizer_boundary": True}}, folder / "last.ckpt")


def finish_session(destination, step, *, reason="session_seconds"):
    save_checkpoint(destination, step)
    with (destination / "resume.jsonl").open("a") as stream:
        stream.write(json.dumps({"event": "train_end", "global_step": step, "stop_reason": reason}) + "\n")


def test_full_configuration_uses_massive_and_reaches_the_selected_update_budget(prepared_run):
    destination, manifest = prepared_run
    cfg = OmegaConf.load(destination / "resolved-config.yaml")
    massive.validate_configuration(cfg, manifest)

    assert cfg.data.training_data_path == f"{manifest['data_root']}/train"
    assert cfg.data.validation_data_path == f"{manifest['evaluation_root']}/Monodelphis_domestica"
    assert cfg.data.context_path is None
    assert cfg.model.dim_model == 512
    assert cfg.model.encoder_n_layers == cfg.model.decoder_n_layers == 9
    assert list(cfg.model.decoder_directions) == ["n_to_c", "c_to_n"]
    assert cfg.training.multi_objective.fragment_annotation.enabled is True
    assert cfg.training.multi_objective.composition.enabled is True
    assert cfg.augmentation.peak_mask_mode == "annotation_aware"
    assert cfg.loaders.train_batch_size * cfg.compute.devices * cfg.training.accumulate_grad_batches == 8192
    assert cfg.training.max_epochs == 17
    assert cfg.training.max_steps == 58_144
    assert cfg.logs.wandb.id == cfg.logs.stonks.id == manifest["wandb_id"]
    assert cfg.logs.stonks.save_dir == f"{destination}/stonks"
    assert cfg.logs.wandb.enable is True
    assert cfg.logs.stonks.enable is True


def test_nine_epochs_cannot_silently_shorten_the_fixed_update_budget(prepared_run):
    destination, manifest = prepared_run
    cfg = OmegaConf.load(destination / "resolved-config.yaml")
    cfg.training.max_epochs = 9
    manifest["max_epochs"] = 9

    with pytest.raises(ValueError, match=r"epoch|budget|step|schedule"):
        massive.validate_configuration(cfg, manifest)


def test_prepare_derives_the_epoch_guard_and_freezes_real_corpus_paths(prepared_run, monkeypatch):
    destination, manifest = prepared_run
    output_root = destination.parent / "fresh-production"
    monkeypatch.setattr(massive, "source_digest", lambda: "prepared-source")

    def archive(command, **kwargs):
        assert command[-3:] == ["--cfg", "job", "--resolve"]
        with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIRECTORY)):
            cfg = compose(config_name="train", overrides=command[2:-3])
        return SimpleNamespace(stdout=OmegaConf.to_yaml(cfg, resolve=True))

    monkeypatch.setattr(massive.subprocess, "run", archive)
    result = CliRunner().invoke(
        massive.app,
        [
            "prepare",
            "--data-root",
            manifest["data_root"],
            "--evaluation-root",
            manifest["evaluation_root"],
            "--output-root",
            str(output_root),
            "--environment",
            manifest["environment"],
        ],
    )

    assert result.exit_code == 0, result.output
    recorded = json.loads((output_root / "manifest.json").read_text())
    assert recorded["train_examples"] == 28_207_031
    assert recorded["max_epochs"] == 17
    assert recorded["target_steps"] == 58_144
    assert recorded["source_digest"] == "prepared-source"
    cfg = OmegaConf.load(output_root / "resolved-config.yaml")
    assert cfg.data.training_data_path == f"{manifest['data_root']}/train"
    assert cfg.data.validation_data_path == f"{manifest['evaluation_root']}/Monodelphis_domestica"
    assert cfg.logs.path == str(output_root)
    assert cfg.logs.wandb.id == cfg.logs.stonks.id == recorded["wandb_id"]
    assert recorded["configuration_digest"] == massive.configuration_digest(output_root / "resolved-config.yaml")


@pytest.mark.parametrize("source_root", ["data_root", "evaluation_root"])
def test_prepare_never_writes_outputs_into_a_source_dataset(prepared_run, monkeypatch, source_root):
    _, manifest = prepared_run
    output_root = Path(manifest[source_root]) / "generated-output"
    monkeypatch.setattr(
        massive.subprocess, "run", lambda *args, **kwargs: pytest.fail("Source-tree output must fail before preparing")
    )
    result = CliRunner().invoke(
        massive.app,
        [
            "prepare",
            "--data-root",
            manifest["data_root"],
            "--evaluation-root",
            manifest["evaluation_root"],
            "--output-root",
            str(output_root),
            "--environment",
            manifest["environment"],
        ],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "read-only" in str(result.exception)
    assert not output_root.exists()


@pytest.mark.parametrize("resumed", [False, True])
def test_continuation_executes_archived_configuration_after_source_changes(prepared_run, monkeypatch, resumed):
    destination, manifest = prepared_run
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.setattr(massive, "source_digest", lambda: "changed-source")
    if resumed:
        save_checkpoint(destination, 5)
    launches = []
    requeues = []

    def train(overrides, *, resumed):
        launches.append((overrides, resumed))
        finish_session(destination, 10)

    monkeypatch.setattr(massive, "train_session", train)
    monkeypatch.setattr(massive, "continue_job", lambda *args: requeues.append(args))
    massive.run_session(destination, requeue=True)

    assert len(launches) == 1
    overrides, restored = launches[0]
    assert restored is resumed
    assert f"--config-path={destination}" in overrides
    assert "--config-name=resolved-config" in overrides
    assert not any(override.startswith("+ablations/") for override in overrides)
    assert f"training.resume_from_checkpoint={'auto' if resumed else 'none'}" in overrides
    assert f"ablation.runtime.require_resume={str(resumed).lower()}" in overrides
    assert requeues == [(10, massive.TARGET_STEPS, "111")]
    assert json.loads((destination / "manifest.json").read_text())["source_digest"] == manifest["source_digest"]


def test_an_unrelated_job_cannot_start_or_requeue_this_run(prepared_run, monkeypatch):
    destination, _ = prepared_run
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    monkeypatch.setattr(massive, "train_session", lambda *args, **kwargs: pytest.fail("Unrelated job started training"))
    monkeypatch.setattr(massive, "continue_job", lambda *args: pytest.fail("Unrelated job requeued training"))

    with pytest.raises(ValueError, match=r"job|allocation"):
        massive.run_session(destination, requeue=True)


def test_modified_archived_configuration_cannot_start_training(prepared_run, monkeypatch):
    destination, _ = prepared_run
    with (destination / "resolved-config.yaml").open("a") as stream:
        stream.write("\nchanged: true\n")
    monkeypatch.setattr(
        massive, "train_session", lambda *args, **kwargs: pytest.fail("Modified config started training")
    )

    with pytest.raises(ValueError, match=r"config|changed"):
        massive.run_session(destination, requeue=False)


@pytest.mark.parametrize("saved_step", [10, 9])
def test_a_session_without_forward_progress_never_requeues(prepared_run, monkeypatch, saved_step):
    destination, _ = prepared_run
    save_checkpoint(destination, 10)
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.setattr(massive, "train_session", lambda *args, **kwargs: finish_session(destination, saved_step))
    monkeypatch.setattr(massive, "continue_job", lambda *args: pytest.fail("No progress must not requeue"))

    with pytest.raises(RuntimeError, match=r"advance|progress"):
        massive.run_session(destination, requeue=True)


def test_a_finished_budget_never_starts_another_session(prepared_run, monkeypatch):
    destination, _ = prepared_run
    save_checkpoint(destination, massive.TARGET_STEPS)
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.setattr(massive, "train_session", lambda *args, **kwargs: pytest.fail("Completed run restarted"))
    monkeypatch.setattr(massive, "continue_job", lambda *args: pytest.fail("Completed run requeued"))

    massive.run_session(destination, requeue=True)


def test_a_checkpoint_beyond_the_budget_never_starts_training(prepared_run, monkeypatch):
    destination, _ = prepared_run
    save_checkpoint(destination, massive.TARGET_STEPS + 1)
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.setattr(massive, "train_session", lambda *args, **kwargs: pytest.fail("Invalid checkpoint restarted"))

    with pytest.raises(ValueError, match=r"step|schedule|budget"):
        massive.run_session(destination, requeue=True)


def test_a_session_cannot_requeue_after_exceeding_its_budget(prepared_run, monkeypatch):
    destination, _ = prepared_run
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.setattr(
        massive, "train_session", lambda *args, **kwargs: finish_session(destination, massive.TARGET_STEPS + 1)
    )
    monkeypatch.setattr(massive, "continue_job", lambda *args: pytest.fail("Excess updates must not requeue"))

    with pytest.raises(ValueError, match=r"step|schedule|budget"):
        massive.run_session(destination, requeue=True)


def test_exhausting_the_epoch_guard_below_the_budget_never_requeues(prepared_run, monkeypatch):
    destination, _ = prepared_run
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.setattr(
        massive, "train_session", lambda *args, **kwargs: finish_session(destination, 10, reason="training_complete")
    )
    monkeypatch.setattr(massive, "continue_job", lambda *args: pytest.fail("Exhausted epoch guard must not requeue"))

    with pytest.raises(RuntimeError, match=r"epoch|budget|target|finish|complete|end"):
        massive.run_session(destination, requeue=True)


def test_submission_is_held_and_depends_on_the_smoke(prepared_run):
    destination, manifest = prepared_run
    command = massive.submission_command(destination, Path(manifest["environment"]), afterok="333")

    for argument in (
        "--hold",
        "--dependency=afterok:333",
        "--gres=gpu:b200:8",
        "--qos=g0008",
        "--ntasks-per-node=8",
        "--mem=512G",
        "--time=24:00:00",
        "--signal=USR1@600",
        "--requeue",
    ):
        assert argument in command
    with pytest.raises(ValueError, match=r"numeric|job|dependency"):
        massive.submission_command(destination, Path(manifest["environment"]), afterok="invalid")


def test_submission_records_its_job_before_release_and_cannot_submit_twice(prepared_run, monkeypatch):
    destination, manifest = prepared_run
    manifest_path = destination / "manifest.json"
    del manifest["job_id"]
    manifest_path.write_text(json.dumps(manifest))
    commands = []

    def execute(command, **kwargs):
        commands.append(command)
        if command[0] == "scontrol":
            assert json.loads(manifest_path.read_text())["job_id"] == "12345"
            return SimpleNamespace(stdout="")
        assert command[0] == "sbatch"
        assert "--hold" in command
        assert "--dependency=afterok:333" in command
        return SimpleNamespace(stdout="12345;dais\n")

    monkeypatch.setattr(massive.subprocess, "run", execute)
    arguments = ["submit", "--manifest", str(manifest_path), "--afterok", "333"]
    result = CliRunner().invoke(massive.app, arguments)

    assert result.exit_code == 0, result.output
    assert commands[1] == ["scontrol", "release", "12345"]
    repeated = CliRunner().invoke(massive.app, arguments)
    assert repeated.exit_code != 0
    assert len(commands) == 2
