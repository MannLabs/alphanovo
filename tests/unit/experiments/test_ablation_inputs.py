"""Configured ablation datasets enumerate their inference source files."""

import json
from pathlib import Path

import h5py
import pyarrow as pa
import pytest
from pyarrow import ipc

from experiments.ablations.inference.validation import dataset_inputs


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


@pytest.mark.parametrize("kind", ["hdf", "arrow"])
def test_dataset_sources_record_all_inference_files(dataset_factory, kind):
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
