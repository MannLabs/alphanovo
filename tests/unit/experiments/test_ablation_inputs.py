"""Ablation planning and execution validate the files inference will read."""

import json
from pathlib import Path

import h5py
import pyarrow as pa
import pytest
from omegaconf import OmegaConf
from pyarrow import ipc

from alphanovo.errors import IsolationWindowMissing
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from experiments.ablations.figures.evaluate import load_specification
from experiments.ablations.inference.validation import (
    dataset_inputs,
    load_inputs,
    validate_evaluation,
    validate_output_root,
)


@pytest.fixture
def dataset_factory(tmp_path):
    def build(kind="hdf", columns=ISOLATION_WINDOW_COLUMNS, name="spectra"):
        directory = tmp_path / "sources" / name
        directory.mkdir(parents=True)
        window_values = dict(zip(ISOLATION_WINDOW_COLUMNS, (500.0, 0.5, 0.5), strict=True))
        values = {"spec_idx": [11], **{column: [window_values[column]] for column in columns}}
        if kind == "hdf":
            source = directory / "spectra.hdf"
            with h5py.File(source, "w") as handle:
                precursors = handle.create_group("library/precursor_df")
                for column, data in values.items():
                    precursors.create_dataset(column, data=data)
            dataset_type = "in_memory"
        else:
            source = directory / "validation"
            source.mkdir()
            table = pa.table(values)
            with (
                (source / "data-00000-of-00001.arrow").open("wb") as handle,
                ipc.new_stream(handle, table.schema) as writer,
            ):
                writer.write_table(table)
            (directory / "dataset_info.json").write_text(json.dumps({"splits": {"validation": {"num_examples": 1}}}))
            dataset_type = "streaming"
        return {
            "name": name,
            "regime": "tryptic",
            "path": str(source),
            "dataset_type": dataset_type,
            "is_preprocessed": False,
        }

    return build


@pytest.fixture
def evaluation_config(tmp_path, dataset_factory):
    dataset = dataset_factory()
    checkpoint = tmp_path / "checkpoints" / "trained.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"operator-selected checkpoint")
    return OmegaConf.create(
        {
            "inference": {
                "model": {"checkpoint": str(checkpoint)},
                "peak_path": dataset["path"],
                "output_path": str(tmp_path / "evaluation" / "results"),
                "precursor_match_mode": "ppm",
            },
            "data": {"dataset_type": dataset["dataset_type"]},
            "logs": {"path": str(tmp_path / "evaluation")},
        }
    )


def test_planning_resolves_inputs_relative_to_the_yaml(tmp_path, dataset_factory, monkeypatch):
    dataset = dataset_factory()
    inputs = tmp_path / "plans" / "inputs.yaml"
    inputs.parent.mkdir()
    dataset["path"] = "../sources/spectra/spectra.hdf"
    OmegaConf.save(
        {"checkpoints": {"baseline": "../checkpoints/future.ckpt"}, "datasets": [dataset]},
        inputs,
    )
    monkeypatch.chdir(inputs.parent)
    record = load_inputs(Path("inputs.yaml"), ["metadata"])
    assert record["checkpoints"]["baseline"] == str(tmp_path / "checkpoints" / "future.ckpt")
    assert not Path(record["checkpoints"]["baseline"]).exists()
    assert record["datasets"][0]["path"] == str(tmp_path / "sources" / "spectra" / "spectra.hdf")
    assert Path(dataset_inputs(record["datasets"][0])["files"][0]).is_file()


def test_pilot_uses_the_checkpoint_selected_in_inputs(tmp_path, dataset_factory, evaluation_config):
    inputs = tmp_path / "inputs.yaml"
    OmegaConf.save(
        {"checkpoints": {"baseline": "checkpoints/trained.ckpt"}, "datasets": [dataset_factory(name="pilot")]},
        inputs,
    )
    output_root = tmp_path / "pilot"
    spec = tmp_path / "pilot.json"
    spec.write_text(json.dumps({"inputs": str(inputs), "output_root": str(output_root), "studies": ["metadata"]}))

    _settings, selected, checkpoint, output = load_specification(spec)

    assert checkpoint == Path(evaluation_config.inference.model.checkpoint)
    assert selected["checkpoints"] == {"baseline": str(checkpoint)}
    assert output == output_root
    assert not output.exists()


@pytest.mark.parametrize("kind", ["hdf", "arrow"])
def test_dataset_sources_record_files_and_check_requested_loader(dataset_factory, kind):
    dataset = dataset_factory(kind)
    source = Path(dataset["path"])
    if kind == "hdf":
        dataset["path"] = str(source.parent)
        expected = [source]
    else:
        dataset["path"] = str(source.parent)
        expected = [source / "data-00000-of-00001.arrow", source.parent / "dataset_info.json"]
    record = dataset_inputs(dataset, require_windows=True)
    assert [Path(file) for file in record["files"]] == expected
    dataset["dataset_type"] = "streaming" if kind == "hdf" else "in_memory"
    with pytest.raises(ValueError, match="resolves to"):
        dataset_inputs(dataset)


@pytest.mark.parametrize("kind", ["hdf", "arrow"])
@pytest.mark.parametrize("columns", [(), ISOLATION_WINDOW_COLUMNS[:1]])
def test_window_mode_requires_complete_columns_but_ppm_allows_missing_metadata(dataset_factory, kind, columns):
    dataset = dataset_factory(kind, columns)
    assert dataset_inputs(dataset)["files"]
    expected = IsolationWindowMissing if columns else ValueError
    with pytest.raises(expected, match=r"isolation.window|Isolation.window"):
        dataset_inputs(dataset, require_windows=True)


def test_all_hdf_sources_require_window_metadata(dataset_factory):
    dataset = dataset_factory()
    source = Path(dataset["path"])
    with h5py.File(source.parent / "missing_windows.hdf", "w") as handle:
        handle.create_group("library/precursor_df").create_dataset("spec_idx", data=[12])
    dataset["path"] = str(source.parent)
    with pytest.raises(ValueError, match=r"missing_windows\.hdf"):
        dataset_inputs(dataset, require_windows=True)


def test_arrow_inputs_require_the_cardinality_metadata_read_by_inference(dataset_factory):
    dataset = dataset_factory("arrow")
    (Path(dataset["path"]).parent / "dataset_info.json").unlink()
    with pytest.raises(FileNotFoundError, match="No complete HDF or Arrow input"):
        dataset_inputs(dataset)


def test_non_spectrum_file_is_not_accepted_as_an_hdf_input(tmp_path):
    source = tmp_path / "not_a_spectrum.txt"
    source.write_text("unrelated data")
    with pytest.raises(ValueError, match="Expected an HDF file"):
        dataset_inputs({"name": "invalid", "path": str(source), "dataset_type": "in_memory"})


def test_evaluation_validates_without_creating_outputs(evaluation_config):
    destination = validate_evaluation(evaluation_config)
    assert destination == Path(evaluation_config.logs.path)
    assert not destination.exists()


@pytest.mark.parametrize("checkpoint_kind", ["missing", "directory", "wrong_suffix"])
def test_execution_requires_an_existing_exact_checkpoint(evaluation_config, tmp_path, checkpoint_kind):
    checkpoint = tmp_path / "checkpoints" / "new.ckpt"
    if checkpoint_kind == "directory":
        checkpoint.mkdir()
    elif checkpoint_kind == "wrong_suffix":
        checkpoint = checkpoint.with_suffix(".pt")
        checkpoint.write_bytes(b"weights")
    evaluation_config.inference.model.checkpoint = str(checkpoint)
    expected = ValueError if checkpoint_kind == "wrong_suffix" else FileNotFoundError
    with pytest.raises(expected, match=r"Checkpoint|exact \.ckpt"):
        validate_evaluation(evaluation_config)


@pytest.mark.parametrize(
    "field", ["inference.model.checkpoint", "inference.peak_path", "inference.output_path", "logs.path"]
)
def test_execution_rejects_ambiguous_relative_paths(evaluation_config, field):
    OmegaConf.update(evaluation_config, field, "relative/path")
    with pytest.raises(ValueError, match="must be an absolute path"):
        validate_evaluation(evaluation_config)


def test_execution_checks_the_actual_dataset_loader(evaluation_config):
    evaluation_config.data.dataset_type = "streaming"
    with pytest.raises(ValueError, match="resolves to in_memory, not streaming"):
        validate_evaluation(evaluation_config)


def test_execution_requires_windows_only_for_window_scoring(evaluation_config, dataset_factory):
    dataset = dataset_factory(columns=(), name="no_windows")
    evaluation_config.inference.peak_path = dataset["path"]
    assert validate_evaluation(evaluation_config) == Path(evaluation_config.logs.path)
    evaluation_config.inference.precursor_match_mode = "window"
    with pytest.raises(ValueError, match="requires recorded isolation windows"):
        validate_evaluation(evaluation_config)


@pytest.mark.parametrize("field", ["logs.path", "inference.output_path"])
def test_execution_protects_input_directories_for_every_output(evaluation_config, field):
    source = Path(evaluation_config.inference.peak_path)
    OmegaConf.update(evaluation_config, field, str(source.parent / "evaluation"))
    with pytest.raises(ValueError, match="Input source data is read-only"):
        validate_evaluation(evaluation_config)


def test_execution_rejects_an_existing_results_directory(evaluation_config):
    Path(evaluation_config.inference.output_path).mkdir(parents=True)
    with pytest.raises(FileExistsError, match="Results already exist"):
        validate_evaluation(evaluation_config)


def test_output_guard_resolves_symlinks_before_allowing_writes(tmp_path, dataset_factory):
    dataset = dataset_factory()
    alias = tmp_path / "source_alias"
    alias.symlink_to(Path(dataset["path"]).parent, target_is_directory=True)
    with pytest.raises(ValueError, match="Input source data is read-only"):
        validate_output_root(alias / "outputs", [dataset])


def test_shared_source_tree_remains_read_only():
    with pytest.raises(ValueError, match="Shared source data is read-only"):
        validate_output_root(Path("/dais/fs/scratch/mleb/outputs"), [])
