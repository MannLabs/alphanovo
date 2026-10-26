"""Saved inference configs execute independently of the analysis index."""

import json
import subprocess

import h5py
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import call
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.model.alphanovo import AlphaNovo
from experiments.ablations.inference import executors
from experiments.ablations.inference.evaluate_checkpoints import app


@pytest.fixture
def saved_config_factory(tmp_path, hydra_config):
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

    def save(variant="baseline", profile="metadata_window"):
        destination = tmp_path / "evaluations" / variant / profile
        destination.mkdir(parents=True)
        config = hydra_config(
            "inference",
            overrides=[
                f"+ablations/training={variant}",
                f"+ablations/inference={profile}",
                f"inference.model.checkpoint={json.dumps(str(checkpoint))}",
                f"inference.peak_path={json.dumps(str(source))}",
                f"inference.output_path={json.dumps(str(destination / 'results'))}",
                "data.dataset_type=in_memory",
                "loaders.is_preprocessed=false",
                f"logs.path={json.dumps(str(destination))}",
            ],
        )
        path = destination / "config.yaml"
        OmegaConf.save(config, path, resolve=True)
        return path

    return save


@pytest.fixture
def saved_config(saved_config_factory):
    return saved_config_factory()


@pytest.fixture
def inference_process(monkeypatch):
    calls = []

    def run(command, *, cwd, check):
        calls.append((command, cwd, check))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setattr(executors.subprocess, "run", run)
    monkeypatch.setattr(executors, "configure_logging", lambda *_args: None)
    return calls


@pytest.mark.parametrize(
    ("variant", "directions"),
    [("baseline", ("n_to_c", "c_to_n")), ("direction_c_to_n_train", ("c_to_n",))],
)
def test_saved_holdout_config_selects_trained_decoders(saved_config_factory, tiny_model_kwargs, variant, directions):
    config = OmegaConf.load(saved_config_factory(variant, "holdouts"))
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "decoder_directions": config.model.decoder_directions,
        }
    )

    model.set_inference_decoder_directions(config.inference.decoder_directions)

    assert model.inference_decoder_directions == tuple(model.decoders) == directions


def test_cli_executes_saved_config_without_an_analysis_index(saved_config, inference_process):
    config = saved_config
    result = CliRunner().invoke(app, ["run", "--config", str(config)])
    assert result.exit_code == 0, result.output
    command, cwd, check = inference_process[0]
    assert command[:6] == ["uv", "run", "--no-sync", "python", "-m", "scripts.inference"]
    assert command[command.index("--config-path") + 1] == str(config.parent)
    assert cwd == executors.REPOSITORY
    assert check is True


def test_executor_propagates_subprocess_failure(saved_config, inference_process, monkeypatch):
    config = saved_config

    def fail(command, **_kwargs):
        raise subprocess.CalledProcessError(7, command)

    monkeypatch.setattr(executors.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        executors.execute_inference(config)
    assert failure.value.returncode == 7


def test_hydra_dispatch_executes_a_saved_config(saved_config, inference_process):
    config = saved_config
    with initialize_config_dir(version_base="1.3", config_dir=str(executors.REPOSITORY / "experiments/ablations")):
        task = compose(config_name="launch", overrides=["task=inference", f"+task.config_path={config}"])
    call(task.task)
    assert len(inference_process) == 1
    command, _cwd, _check = inference_process[0]
    assert command[command.index("--config-path") + 1] == str(config.parent)


def test_executor_requires_a_slurm_allocation(saved_config, inference_process, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(RuntimeError, match="sbatch"):
        executors.execute_inference(saved_config)
    assert not inference_process
