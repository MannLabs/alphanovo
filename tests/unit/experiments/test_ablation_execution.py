"""Saved inference configs execute independently of the analysis index."""

import json
import subprocess
from pathlib import Path

import h5py
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import call
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.model.alphanovo import AlphaNovo
from experiments.ablations.inference import executors
from experiments.ablations.inference.evaluate_checkpoints import app
from experiments.ablations.inference.planning import build_plan, write_plan


@pytest.fixture
def prepared_evaluations(tmp_path):
    source = tmp_path / "source/spectra.hdf"
    source.parent.mkdir()
    with h5py.File(source, "w") as handle:
        for name in (
            "spec_idx",
            "isolation_window_target_mz",
            "isolation_window_lower_offset",
            "isolation_window_upper_offset",
        ):
            handle.create_dataset(f"library/precursor_df/{name}", data=[1])
    checkpoint = tmp_path / "checkpoint.ckpt"
    checkpoint.write_bytes(b"operator-selected checkpoint")
    inputs = {
        "checkpoints": {"baseline": str(checkpoint)},
        "datasets": [
            {
                "name": "sample",
                "regime": "tryptic",
                "path": str(source),
                "dataset_type": "in_memory",
                "is_preprocessed": False,
            }
        ],
    }
    record = build_plan(inputs, tmp_path / "evaluations", ["metadata"])
    index = write_plan(record)
    return record, index


@pytest.fixture
def inference_process(monkeypatch):
    calls = []

    def run(command, *, cwd, check):
        calls.append((command, cwd))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setattr(executors.subprocess, "run", run)
    monkeypatch.setattr(executors, "configure_logging", lambda *_args: None)
    return calls


def test_plan_records_paired_analysis_inputs_and_separate_configs(prepared_evaluations):
    record, index = prepared_evaluations
    saved = json.loads(index.read_text())
    assert set(saved) == {"checkpoints", "datasets", "jobs"}
    assert len(saved["jobs"]) == 2
    configs = [OmegaConf.load(Path(job["destination"]) / "config.yaml") for job in saved["jobs"]]
    assert {config.inference.precursor_match_mode for config in configs} == {"ppm", "window"}
    assert {config.inference.peak_path for config in configs} == {record["datasets"][0]["path"]}
    assert {config.inference.model.checkpoint for config in configs} == {saved["checkpoints"]["baseline"]}
    assert all("config_yaml" not in job and "command" not in job for job in saved["jobs"])


@pytest.mark.parametrize(
    ("variant", "directions"),
    [("baseline", ("n_to_c", "c_to_n")), ("direction_c_to_n_train", ("c_to_n",))],
)
def test_saved_holdout_config_selects_trained_decoders(
    prepared_evaluations, tiny_model_kwargs, tmp_path, variant, directions
):
    record, _index = prepared_evaluations
    inputs = {
        "checkpoints": {variant: record["checkpoints"]["baseline"]},
        "datasets": record["datasets"],
    }
    plan = build_plan(inputs, tmp_path / "holdouts", ["holdouts"])
    write_plan(plan)
    config = OmegaConf.load(Path(plan["jobs"][0]["destination"]) / "config.yaml")
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "decoder_directions": tuple(config.model.decoder_directions),
            "decode_direction": config.model.decode_direction,
        }
    )

    model.set_inference_decoder_directions(config.inference.decoder_directions)

    assert model.inference_decoder_directions == tuple(model.decoders) == directions


def test_cli_executes_saved_config_without_an_analysis_index(prepared_evaluations, inference_process):
    record, index = prepared_evaluations
    index.unlink()
    config = Path(record["jobs"][0]["destination"]) / "config.yaml"
    result = CliRunner().invoke(app, ["run", "--config", str(config)])
    assert result.exit_code == 0, result.output
    command, cwd = inference_process[0]
    assert command[:6] == ["uv", "run", "--no-sync", "python", "-m", "scripts.inference"]
    assert command[command.index("--config-path") + 1] == str(config.parent)
    assert cwd == executors.REPOSITORY
    status = json.loads((config.parent / "execution.json").read_text())
    assert status["returncode"] == 0
    assert status["slurm_job_id"] == "123"


def test_executor_records_subprocess_failure(prepared_evaluations, inference_process, monkeypatch):
    record, _index = prepared_evaluations
    config = Path(record["jobs"][0]["destination"]) / "config.yaml"
    monkeypatch.setattr(executors.subprocess, "run", lambda command, **_kwargs: subprocess.CompletedProcess(command, 7))
    with pytest.raises(subprocess.CalledProcessError) as failure:
        executors.execute_inference(config)
    assert failure.value.returncode == 7
    assert json.loads((config.parent / "execution.json").read_text())["returncode"] == 7


def test_hydra_dispatch_executes_a_saved_config(prepared_evaluations, inference_process):
    record, _index = prepared_evaluations
    config = Path(record["jobs"][0]["destination"]) / "config.yaml"
    with initialize_config_dir(version_base="1.3", config_dir=str(executors.REPOSITORY / "experiments/ablations")):
        task = compose(config_name="launch", overrides=["task=inference", f"+task.config_path={config}"])
    call(task.task)
    assert len(inference_process) == 1
    assert json.loads((config.parent / "execution.json").read_text())["returncode"] == 0


def test_executor_requires_a_slurm_allocation(prepared_evaluations, inference_process, monkeypatch):
    record, _index = prepared_evaluations
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(RuntimeError, match="sbatch"):
        executors.execute_inference(Path(record["jobs"][0]["destination"]) / "config.yaml")
    assert not inference_process
