"""Ablation input discovery and protection of source data and existing results."""

import json
from pathlib import Path

import h5py
import pyarrow as pa
import pytest
from omegaconf import OmegaConf
from pyarrow import ipc

from experiments.ablations.inference.validation import (
    dataset_inputs,
    validate_evaluation,
    validate_output_root,
)


@pytest.fixture
def dataset_factory(tmp_path):
    def build(kind="hdf"):
        directory = tmp_path / "sources" / "spectra"
        directory.mkdir(parents=True)
        values = {"spec_idx": [11]}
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
            "name": "spectra",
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
    record = dataset_inputs(dataset)
    assert [Path(file) for file in record["files"]] == expected
    dataset["dataset_type"] = "streaming" if kind == "hdf" else "in_memory"
    with pytest.raises(ValueError, match="resolves to"):
        dataset_inputs(dataset)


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
