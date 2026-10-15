"""Paired inference controls preserve checkpoint weights, inputs, and decode budgets."""

import importlib.util
import json
import subprocess
from pathlib import Path

import h5py
import pyarrow as pa
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import call
from omegaconf import OmegaConf
from pyarrow import ipc
from typer.testing import CliRunner

from alphanovo.model.constraints import MinimumLengthLogitsProcessor, PrecursorMassLogitsProcessor
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from experiments.ablations.inference import run as inference_runner

REPOSITORY = Path(__file__).resolve().parents[2]
VARIANTS = {
    "baseline",
    "rope_off",
    "pseudo_none",
    "rope_off_pseudo_none",
    "loss_ce_only",
    "direction_c_to_n_train",
    "bootstrap_none",
}


@pytest.fixture
def runner():
    path = REPOSITORY / "experiments/ablations/inference/run.py"
    spec = importlib.util.spec_from_file_location("inference_ablation_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compose_inference(profile, variant="baseline"):
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY / "config")):
        return compose(
            config_name="inference",
            overrides=[f"+ablations/training={variant}", f"+ablations/inference={profile}"],
        )


@pytest.fixture
def inputs(tmp_path, runner):
    checkpoints = {}
    for variant in sorted(VARIANTS):
        checkpoint = tmp_path / "checkpoints" / f"{variant}.ckpt"
        checkpoint.parent.mkdir(exist_ok=True)
        checkpoint.write_bytes(variant.encode())
        checkpoints[variant] = str(checkpoint)
    datasets = []
    for regime in sorted(runner.REGIMES):
        path = tmp_path / "source" / f"{regime}.hdf"
        path.parent.mkdir(exist_ok=True)
        with h5py.File(path, "w") as handle:
            group = handle.create_group("library/precursor_df")
            for field, value in zip(ISOLATION_WINDOW_COLUMNS, (400.0, 0.7, 0.7), strict=True):
                group.create_dataset(field, data=[value])
        datasets.append(
            {"name": regime, "regime": regime, "path": str(path), "dataset_type": "in_memory", "is_preprocessed": False}
        )
    return {"checkpoints": checkpoints, "datasets": datasets}


@pytest.fixture
def planned(tmp_path, inputs, runner):
    path = tmp_path / "inputs.yaml"
    OmegaConf.save(OmegaConf.create(inputs), path)
    destination = tmp_path / "outputs"
    result = CliRunner().invoke(
        runner.app, ["plan", "--inputs", str(path), "--output-root", str(destination), "--study", "metadata"]
    )
    assert result.exit_code == 0, result.output
    manifest = destination / "manifest.json"
    return manifest, json.loads(manifest.read_text())


def test_metadata_controls_change_only_precursor_matching():
    window = compose_inference("metadata_window")
    ppm = compose_inference("metadata_ppm")
    assert window.inference.precursor_match_mode == "window"
    assert ppm.inference.precursor_match_mode == "ppm"
    window_inference = OmegaConf.to_container(window.inference, resolve=True)
    ppm_inference = OmegaConf.to_container(ppm.inference, resolve=True)
    window_inference.pop("precursor_match_mode")
    ppm_inference.pop("precursor_match_mode")
    assert window_inference == ppm_inference
    for key in ("model", "preprocessing", "augmentation", "loaders", "compute"):
        assert OmegaConf.to_container(window[key], resolve=True) == OmegaConf.to_container(ppm[key], resolve=True)
    training_window = OmegaConf.to_container(window.training, resolve=True)
    training_ppm = OmegaConf.to_container(ppm.training, resolve=True)
    training_window["checkpoint"].pop("model_save_folder_path")
    training_ppm["checkpoint"].pop("model_save_folder_path")
    assert training_window == training_ppm
    assert window.model.n_beams == ppm.model.n_beams == 10
    assert list(window.inference.isotope_error_range) == [0, 1]
    assert window.inference.precursor_mass_tol == 50
    assert window.model.num_return_sequences == 1
    assert window.model.prediction_method == "constrained"
    assert window.preprocessing.min_intensity == 0.01


@pytest.mark.parametrize("profile", ["direction_n_to_c", "direction_c_to_n", "direction_pooled"])
def test_direction_controls_share_weights_and_total_beam_budget(profile):
    config = compose_inference(profile)
    assert list(config.model.decoder_directions) == ["n_to_c", "c_to_n"]
    assert len(config.inference.decoder_directions) * config.model.n_beams == 10
    assert config.model.num_return_sequences == 1
    assert config.inference.precursor_match_mode == "ppm"
    assert config.training.multi_objective.enabled is False


@pytest.mark.parametrize("profile", ["direction_n_to_c_20", "direction_c_to_n_20", "holdouts"])
def test_twenty_beam_direction_comparisons_share_total_budget(profile):
    config = compose_inference(profile)
    directions = (
        config.model.decoder_directions
        if config.inference.decoder_directions is None
        else config.inference.decoder_directions
    )
    assert len(directions) * config.model.n_beams == 20
    assert list(config.model.decoder_directions) == ["n_to_c", "c_to_n"]
    assert config.model.use_constraints is True
    assert config.model.num_return_sequences == 1
    assert config.inference.precursor_match_mode == "ppm"


@pytest.mark.parametrize("beams", [2, 20])
def test_joint_beam_count_profiles_change_only_beam_width(beams):
    config = compose_inference(f"joint_beams_{beams}")
    reference = compose_inference("holdouts")
    model = OmegaConf.to_container(config.model, resolve=True)
    baseline_model = OmegaConf.to_container(reference.model, resolve=True)
    assert model.pop("n_beams") == beams
    assert baseline_model.pop("n_beams") == 10
    assert model == baseline_model
    assert list(config.inference.decoder_directions) == ["n_to_c", "c_to_n"]
    for key in ("preprocessing", "augmentation", "loaders", "compute"):
        assert OmegaConf.to_container(config[key], resolve=True) == OmegaConf.to_container(reference[key], resolve=True)


def test_no_beam_search_retains_constraints_and_changes_only_search_width():
    beam = compose_inference("holdouts")
    greedy = compose_inference("no_beam_search")
    assert greedy.model.prediction_method == "constrained"
    assert greedy.model.n_beams == 1
    assert beam.model.prediction_method == "constrained"
    assert beam.model.n_beams == 10
    assert greedy.model.use_constraints is beam.model.use_constraints is True
    assert greedy.inference.decoder_directions is None
    assert greedy.inference_ablation.study == "beam_search"
    beam_model = OmegaConf.to_container(beam.model, resolve=True)
    greedy_model = OmegaConf.to_container(greedy.model, resolve=True)
    beam_model.pop("n_beams")
    greedy_model.pop("n_beams")
    assert greedy_model == beam_model
    for key in ("inference", "preprocessing", "augmentation", "loaders", "compute"):
        assert OmegaConf.to_container(greedy[key], resolve=True) == OmegaConf.to_container(beam[key], resolve=True)


def test_no_beam_search_runs_greedy_generation_with_constraints_and_geometric_confidence(
    greedy_alphanovo_model, create_test_batch, monkeypatch
):
    model = greedy_alphanovo_model
    config = compose_inference("no_beam_search")
    assert model.generation_config.num_beams == config.model.n_beams == 1
    assert model.generation_config.get_generation_mode().value == "greedy_search"
    assert model.use_constraints is config.model.use_constraints is True
    generate = model.generate
    calls = []

    def constrained_generate(**kwargs):
        processors = kwargs["logits_processor"]
        assert any(isinstance(processor, PrecursorMassLogitsProcessor) for processor in processors)
        assert any(isinstance(processor, MinimumLengthLogitsProcessor) for processor in processors)
        calls.append(kwargs["generation_config"].num_beams)
        return generate(**kwargs)

    monkeypatch.setattr(model, "generate", constrained_generate)
    batch = create_test_batch(batch_size=2, n_peaks=10)
    output = model.inference_step(batch, prediction_method=config.model.prediction_method)
    assert calls == [1, 1]
    assert output.prediction.shape[:2] == (2, 1)
    assert torch.isfinite(output.conf).all()
    scored = output.token_scores > 0
    log_probs = torch.where(scored, output.token_scores, torch.ones_like(output.token_scores)).log()
    geometric = torch.exp(log_probs.sum(dim=-1) / scored.sum(dim=-1).clamp_min(1))
    depenalized = torch.where(output.conf < 0, output.conf + 1, output.conf)
    torch.testing.assert_close(geometric, depenalized, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("study", ["metadata", "directions", "beam_search"])
def test_paired_studies_require_the_baseline_checkpoint(runner, inputs, tmp_path, study):
    inputs["checkpoints"].pop("baseline")
    path = tmp_path / "inputs.yaml"
    OmegaConf.save(OmegaConf.create(inputs), path)
    with pytest.raises(ValueError, match="require the baseline checkpoint"):
        runner.load_inputs(path, [study])


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_holdout_evaluation_retains_each_checkpoint_architecture(variant):
    config = compose_inference("holdouts", variant)
    assert config.ablation.name == variant
    assert config.inference.decoder_directions is None
    assert config.model.partial_rotary_factor == (0.0 if variant in {"rope_off", "rope_off_pseudo_none"} else 0.5)
    assert config.model.precursor_encoding.encoder_pseudo_peak is (
        variant not in {"pseudo_none", "rope_off_pseudo_none"}
    )
    assert config.model.precursor_encoding.encoder_pseudo_peak_charge2 is (
        variant not in {"pseudo_none", "rope_off_pseudo_none"}
    )
    directions = ["c_to_n"] if variant == "direction_c_to_n_train" else ["n_to_c", "c_to_n"]
    assert list(config.model.decoder_directions) == directions
    assert config.training.multi_objective.enabled is False
    assert config.compute.devices == 1


def test_plan_pairs_each_checkpoint_and_dataset_without_starting_inference(runner, inputs, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    path = tmp_path / "inputs.yaml"
    OmegaConf.save(OmegaConf.create(inputs), path)
    studies = ["metadata", "directions", "holdouts", "beam_search", "directions_20", "beam_count"]
    validated = runner.load_inputs(path, studies)
    manifest = runner.build_plan(validated, tmp_path / "outputs", studies)
    assert not calls
    assert len(manifest["jobs"]) == 90
    for study in studies:
        profiles = runner.PROFILES[study]
        jobs = [job for job in manifest["jobs"] if job["study"] == study]
        variants = VARIANTS if study == "holdouts" else {"baseline"}
        assert {(job["variant"], job["profile"], job["dataset"]) for job in jobs} == {
            (variant, profile, dataset["name"])
            for variant in variants
            for profile in profiles
            for dataset in inputs["datasets"]
        }
        for job in jobs:
            config = OmegaConf.create(job["config_yaml"])
            assert config.inference.model.checkpoint == inputs["checkpoints"][job["variant"]]
            assert config.inference.peak_path == next(
                dataset["path"] for dataset in inputs["datasets"] if dataset["name"] == job["dataset"]
            )
            assert config.inference.output_path == str(Path(job["destination"]) / "results")
    assert len({job["destination"] for job in manifest["jobs"]}) == len(manifest["jobs"])


@pytest.mark.parametrize("index", [-1, 999])
def test_native_task_rejects_out_of_range_index(runner, planned, index):
    path, _record = planned
    with pytest.raises(ValueError, match="Invalid task index"):
        runner.run(manifest=str(path), index=index, execute=False)


def test_saved_plan_runs_full_config_snapshot_and_defaults_to_no_execution(runner, planned, monkeypatch):
    path, record = planned
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    result = CliRunner().invoke(runner.app, ["run", "--manifest", str(path), "--index", "0"])
    assert result.exit_code == 0, result.output
    assert not calls
    assert record["jobs"][0]["command"][2:] == [
        "--config-path",
        record["jobs"][0]["destination"],
        "--config-name",
        "config",
        f"hydra.run.dir={json.dumps(record['jobs'][0]['destination'])}",
    ]
    assert Path(record["jobs"][0]["destination"], "config.yaml").read_text() == record["jobs"][0]["config_yaml"]


def test_execute_requires_allocation_then_launches_one_task_and_records_provenance(runner, planned, monkeypatch):
    path, record = planned
    calls = []

    def launch(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    result = CliRunner().invoke(runner.app, ["run", "--manifest", str(path), "--index", "0", "--execute"])
    assert isinstance(result.exception, RuntimeError)
    assert "sbatch" in str(result.exception)
    assert not calls
    monkeypatch.setenv("SLURM_JOB_ID", "test-allocation")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    result = CliRunner().invoke(runner.app, ["run", "--manifest", str(path), "--index", "0", "--execute"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0][0] == record["jobs"][0]["command"]
    assert calls[0][1]["cwd"] == REPOSITORY
    execution = json.loads(Path(record["jobs"][0]["destination"], "execution.json").read_text())
    assert execution["slurm_job_id"] == "test-allocation"
    assert execution["checkpoint"] == record["checkpoints"]["baseline"]
    assert execution["dataset"] == record["datasets"][0]
    assert execution["config_sha256"] == record["jobs"][0]["config_sha256"]


def test_submitit_task_executes_the_frozen_manifest_configuration(planned, monkeypatch):
    manifest, record = planned
    commands = []

    def launch(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(inference_runner.subprocess, "run", launch)
    monkeypatch.setenv("SLURM_JOB_ID", "submitit-test")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY / "experiments/ablations")):
        config = compose(
            config_name="launch",
            overrides=["task=inference", f"task.manifest={manifest}", "task.index=1"],
            return_hydra_config=True,
        )
    call(config.task)
    job = record["jobs"][1]
    assert commands == [job["command"]]
    receipt = json.loads(Path(job["destination"], "execution.json").read_text())
    assert receipt["config_sha256"] == job["config_sha256"]
    assert receipt["checkpoint"] == record["checkpoints"]["baseline"]
    assert receipt["slurm_job_id"] == "submitit-test"
    launcher = config.hydra.launcher
    assert launcher.tasks_per_node == launcher.nodes == 1
    assert launcher.gpus_per_node is None
    assert launcher.gpus_per_task is None
    assert launcher.array_parallelism == 1
    assert launcher.max_num_timeout == 0
    assert launcher.additional_parameters["no-requeue"] is True
    assert "requeue" not in launcher.additional_parameters


@pytest.mark.parametrize("changed", ["checkpoint", "dataset"])
def test_execution_refuses_changed_paired_input_artifacts(runner, planned, monkeypatch, changed):
    path, record = planned
    identity = record["checkpoints"]["baseline"] if changed == "checkpoint" else record["datasets"][0]["files"][0]
    with Path(identity["path"]).open("ab") as handle:
        handle.write(b"changed")
    monkeypatch.setenv("SLURM_JOB_ID", "test-allocation")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    result = CliRunner().invoke(runner.app, ["run", "--manifest", str(path), "--index", "0", "--execute"])
    assert isinstance(result.exception, ValueError)
    assert "Paired input changed" in str(result.exception)
    assert not calls


def test_checkpoint_not_ready_at_planning_requires_new_plan(runner, planned, monkeypatch):
    path, record = planned
    record["checkpoints"]["baseline"] = {"path": record["checkpoints"]["baseline"]["path"], "exists": False}
    path.write_text(json.dumps(record))
    monkeypatch.setenv("SLURM_JOB_ID", "test-allocation")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    result = CliRunner().invoke(runner.app, ["run", "--manifest", str(path), "--index", "0", "--execute"])
    assert isinstance(result.exception, FileNotFoundError)
    assert "create a new plan" in str(result.exception)


def test_paired_directory_inputs_refuse_newly_added_source_files(runner, inputs):
    dataset = {**inputs["datasets"][0], "path": str(Path(inputs["datasets"][0]["path"]).parent)}
    record = {
        "checkpoints": {"baseline": runner.file_provenance(Path(inputs["checkpoints"]["baseline"]))},
        "datasets": [runner.dataset_provenance(dataset)],
    }
    Path(dataset["path"], "newly-added.hdf").write_bytes(b"new source")
    with pytest.raises(ValueError, match="Paired input files changed"):
        runner.verify_input_identity(record, {"variant": "baseline", "dataset": dataset["name"]})


def test_explicit_partial_holdout_plan_reports_coverage_without_inventing_inputs(runner, inputs, tmp_path):
    inputs["checkpoints"] = {"baseline": inputs["checkpoints"]["baseline"]}
    inputs["datasets"] = [inputs["datasets"][0]]
    path = tmp_path / "inputs.yaml"
    OmegaConf.save(OmegaConf.create(inputs), path)
    manifest = runner.build_plan(runner.load_inputs(path, ["holdouts"]), tmp_path / "outputs", ["holdouts"])
    assert len(manifest["jobs"]) == 1
    assert manifest["coverage"]["checkpoint_variants"] == ["baseline"]
    assert set(manifest["coverage"]["missing_training_variants"]) == VARIANTS - {"baseline"}
    assert manifest["coverage"]["dataset_regimes"] == [inputs["datasets"][0]["regime"]]
    assert set(manifest["coverage"]["missing_regimes"]) == runner.REGIMES - {inputs["datasets"][0]["regime"]}


def test_streaming_provenance_uses_actual_split_and_parent_cardinality_metadata(runner, tmp_path):
    split = tmp_path / "source" / "tryptic"
    split.mkdir(parents=True)
    arrow = split / "data-00000-of-00001.arrow"
    with arrow.open("wb") as handle, ipc.new_stream(handle, pa.schema([("precursor_mz", pa.float64())])) as writer:
        writer.write_batch(pa.record_batch([pa.array([400.0])], names=["precursor_mz"]))
    metadata = split.parent / "dataset_info.json"
    metadata.write_text(json.dumps({"splits": {split.name: {"num_examples": 1}}}))
    dataset = {
        "name": "tryptic",
        "regime": "tryptic",
        "path": str(split),
        "dataset_type": "streaming",
        "is_preprocessed": False,
    }
    provenance = runner.dataset_provenance(dataset)
    assert [identity["path"] for identity in provenance["files"]] == [str(arrow), str(metadata)]
    with pytest.raises(ValueError, match="requires recorded isolation windows"):
        runner.dataset_provenance(dataset, require_windows=True)


def test_planner_refuses_writes_to_shared_sources(runner):
    with pytest.raises(ValueError, match="read-only"):
        runner.validate_output_root(Path("/dais/fs/scratch/mleb/alphanovo/new-results"), [])
