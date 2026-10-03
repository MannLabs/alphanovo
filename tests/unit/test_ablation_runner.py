"""Smoke orchestration must reject incomplete or fake resume evidence."""

import importlib.util
import json
from pathlib import Path

import pytest


def write_validation(destination, version):
    path = destination / f"csv/csv_logs/version_{version}/metrics.csv"
    path.parent.mkdir(parents=True)
    path.write_text("step,train/train_teacher_forcing_loss,val/valid_greedy_loss,val/pep_recall\n2,4.5,4.1,0.0\n")


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[2] / "experiments/ablations/run.py"
    spec = importlib.util.spec_from_file_location("ablation_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def proof(tmp_path):
    records = [
        {"event": "train_start", "global_step": 0, "resumed": False, "restoration_verified": False},
        {"event": "train_end", "global_step": 2, "elapsed_seconds": 3.0},
        {"event": "train_start", "global_step": 2, "resumed": True, "restoration_verified": True},
        {"event": "train_end", "global_step": 4, "elapsed_seconds": 3.0},
    ]
    path = tmp_path / "resume.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path, records


def test_proof_requires_actual_restoration_and_progress(runner, proof):
    path, _ = proof
    result = runner.verify_proof(path)
    assert result["restored_step"] == 2
    assert result["final_step"] == 4


@pytest.mark.parametrize("change", ["fresh", "unverified", "wrong_step", "no_progress", "already_resumed"])
def test_proof_rejects_restart_or_unverified_state(runner, proof, change):
    path, records = proof
    if change == "fresh":
        records[2]["resumed"] = False
    elif change == "unverified":
        records[2]["restoration_verified"] = False
    elif change == "wrong_step":
        records[2]["global_step"] = 1
    elif change == "already_resumed":
        records[0]["resumed"] = True
        records[0]["global_step"] = 1
    else:
        records[3]["global_step"] = 2
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(RuntimeError, match="resume"):
        runner.verify_proof(path)


def test_variants_are_only_named_training_configs(runner):
    names = runner.variant_names()
    assert names == [
        "baseline",
        "bootstrap_none",
        "direction_c_to_n_train",
        "loss_ce_only",
        "pseudo_none",
        "rope_off",
        "rope_off_pseudo_none",
    ]
    assert [runner.variant_from_index(index) for index in range(len(names))] == names


def test_smoke_refuses_shared_data_output(runner):
    with pytest.raises(ValueError, match="read-only"):
        runner.validate_output_root(Path("/dais/fs/scratch/mleb/alphanovo/metaptcm/smoke"))


def test_index_out_of_range_fails(runner):
    with pytest.raises(ValueError, match="index"):
        runner.variant_from_index(len(runner.variant_names()))


def test_runner_uses_two_processes_and_only_then_reports_success(runner, tmp_path, monkeypatch):
    calls = []

    def train(command, **kwargs):
        calls.append((command, kwargs))
        destination = tmp_path / "baseline"
        resumed = len(calls) == 2
        records = [
            {
                "event": "train_start",
                "global_step": 2 if resumed else 0,
                "resumed": resumed,
                "restoration_verified": resumed,
            },
            {"event": "train_end", "global_step": 4 if resumed else 2, "elapsed_seconds": 1.0},
        ]
        with (destination / "resume.jsonl").open("a") as stream:
            stream.write("".join(json.dumps(record) + "\n" for record in records))
        write_validation(destination, int(resumed))

    monkeypatch.setattr(runner.subprocess, "run", train)
    monkeypatch.setattr(runner, "source_digest", lambda: "frozen" if not calls else "modified")
    runner.run_smoke("baseline", "quick", tmp_path, ["training.seed.random_seed=42"])
    assert len(calls) == 2
    assert all("+ablations/training=baseline" in command for command, _ in calls)
    assert all("+ablations/training/smoke=quick" in command for command, _ in calls)
    assert "ablation.runtime.require_resume=false" in calls[0][0]
    assert "ablation.runtime.require_resume=true" in calls[1][0]
    assert "training.resume_from_checkpoint=none" in calls[0][0]
    assert "training.resume_from_checkpoint=auto" in calls[1][0]
    assert all("training.seed.random_seed=42" in command for command, _ in calls)
    assert all(kwargs["check"] for _, kwargs in calls)
    report = json.loads((tmp_path / "baseline/smoke-report.json").read_text())
    assert report["source_digest"] == "frozen"
    assert report["restored_step"] == 2
    assert report["final_step"] == 4


def test_failed_process_never_emits_success_report(runner, tmp_path, monkeypatch):
    def fail(command, **kwargs):
        raise runner.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(runner.subprocess.CalledProcessError):
        runner.run_smoke("baseline", "quick", tmp_path, [])
    assert not (tmp_path / "baseline/smoke-report.json").exists()


def test_existing_smoke_outputs_are_never_overwritten(runner, tmp_path):
    (tmp_path / "baseline").mkdir()
    with pytest.raises(FileExistsError, match="fresh"):
        runner.run_smoke("baseline", "quick", tmp_path, [])


def test_training_command_uses_all_slurm_ranks(runner, monkeypatch):
    monkeypatch.setenv("SLURM_NTASKS", "8")
    command = runner.training_command(["+ablations/training=baseline"])
    assert command[:2] == ["srun", "--ntasks=8"]
    assert "+ablations/training=baseline" in command


@pytest.mark.parametrize("tasks", [4, 8])
def test_slurm_training_grants_each_rank_access_to_all_allocated_gpus(runner, monkeypatch, tasks):
    monkeypatch.setenv("SLURM_NTASKS", str(tasks))
    command = runner.training_command(["+ablations/training=baseline"])
    assert f"--ntasks={tasks}" in command
    assert "--gpu-bind=none" in command
    assert "--gres-flags=allow-task-sharing" in command
    assert all(not argument.startswith("--gpus-per-task") for argument in command)


def test_cross_allocation_sessions_preserve_identity_and_verify_resume(runner, tmp_path, monkeypatch):
    calls = []

    def train(command, **kwargs):
        calls.append(command)
        resumed = len(calls) == 2
        destination = tmp_path / "baseline"
        records = [
            {
                "event": "train_start",
                "global_step": 3 if resumed else 0,
                "resumed": resumed,
                "restoration_verified": resumed,
            },
            {"event": "train_end", "global_step": 6 if resumed else 3, "elapsed_seconds": 180.0},
        ]
        with (destination / "resume.jsonl").open("a") as stream:
            stream.write("".join(json.dumps(record) + "\n" for record in records))
        write_validation(destination, int(resumed))

    monkeypatch.setattr(runner.subprocess, "run", train)
    monkeypatch.setattr(runner, "source_digest", lambda: "frozen" if not calls else "modified")
    runner.run_resume_session(0, tmp_path, [])
    assert not (tmp_path / "baseline/smoke-report.json").exists()
    runner.run_resume_session(1, tmp_path, [])
    report = json.loads((tmp_path / "baseline/smoke-report.json").read_text())
    assert report["source_digest"] == "frozen"
    assert report["restored_step"] == 3
    assert report["final_step"] == 6
    assert "ablation.runtime.require_resume=true" in calls[1]


@pytest.mark.parametrize("field", ["variant", "profile", "overrides"])
def test_cross_allocation_sessions_reject_changed_run_settings(runner, tmp_path, monkeypatch, field):
    calls = []
    monkeypatch.setattr(runner, "train_session", lambda *args, **kwargs: calls.append((args, kwargs)))
    runner.run_resume_session(0, tmp_path, [])
    path = tmp_path / "baseline/session-manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = ["training.seed.random_seed=7"] if field == "overrides" else "other"
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="configuration"):
        runner.run_resume_session(1, tmp_path, [])
    assert len(calls) == 1
    assert not (tmp_path / "baseline/smoke-report.json").exists()


def test_second_allocation_cannot_silently_start_fresh(runner, tmp_path):
    with pytest.raises(FileNotFoundError):
        runner.run_resume_session(1, tmp_path, [])


def test_validation_requires_both_decoded_validation_runs(runner, tmp_path):
    write_validation(tmp_path, 0)
    with pytest.raises(RuntimeError, match="both"):
        runner.validation_proof(tmp_path)
    write_validation(tmp_path, 1)
    evidence = runner.validation_proof(tmp_path)
    assert len(evidence) == 2
    assert all(record["val/valid_greedy_loss"] == 4.1 for record in evidence)


@pytest.mark.parametrize("loss", ["nan", "inf"])
def test_validation_rejects_nonfinite_losses(runner, tmp_path, loss):
    for version in range(2):
        write_validation(tmp_path, version)
    path = tmp_path / "csv/csv_logs/version_1/metrics.csv"
    path.write_text(path.read_text().replace("4.1", loss))
    with pytest.raises(RuntimeError, match="nonfinite"):
        runner.validation_proof(tmp_path)


def test_validation_rejects_earlier_nonfinite_metrics(runner, tmp_path):
    for version in range(2):
        write_validation(tmp_path, version)
    path = tmp_path / "csv/csv_logs/version_1/metrics.csv"
    path.write_text(path.read_text().replace("2,4.5,4.1,0.0", "1,4.5,nan,nan\n2,4.5,4.1,0.0"))
    with pytest.raises(RuntimeError, match="nonfinite"):
        runner.validation_proof(tmp_path)
