"""Input identity and acquisition-key checks for isolation-window measurements."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from experiments.ablations.isolation_window.audit import (
    acquisition_tasks,
    acquisitions,
    compare_hdf,
    finalize,
    normalized_raw_name,
    prepare,
)


@pytest.fixture
def hdf_pair(tmp_path):
    paths = (tmp_path / "original.hdf", tmp_path / "windows.hdf")
    for path in paths:
        with h5py.File(path, "w") as handle:
            handle.create_dataset("library/precursor_df/sequence", data=[b"PEPTIDE"])
            handle.create_dataset("library/fragment_df/mz", data=[100.5, 201.25, np.nan])
    with h5py.File(paths[1], "a") as handle:
        for name, value in (("target_mz", 500.0), ("lower_offset", 0.7), ("upper_offset", 0.7)):
            handle.create_dataset(f"library/precursor_df/isolation_window_{name}", data=[value])
    return paths


def test_mirror_comparison_covers_spectral_values(hdf_pair):
    assert compare_hdf(*hdf_pair)["original_columns_and_spectral_arrays_exact"]
    with h5py.File(hdf_pair[1], "a") as handle:
        handle["library/fragment_df/mz"][1] = 201.5
    with pytest.raises(ValueError, match="HDF values differ: library/fragment_df/mz"):
        compare_hdf(*hdf_pair)


def test_mirror_comparison_rejects_changed_labels(hdf_pair):
    with h5py.File(hdf_pair[1], "a") as handle:
        handle["library/precursor_df/sequence"][0] = b"PEPTLDE"
    with pytest.raises(ValueError, match="HDF values differ: library/precursor_df/sequence"):
        compare_hdf(*hdf_pair)


def test_raw_filename_normalization_is_explicit():
    assert normalized_raw_name("Species+iRT_F1") == "speciesirt_f1"
    assert normalized_raw_name("Species_iRT_F1") == "species_irt_f1"


def test_acquisition_lookup_rejects_normalization_collision():
    frame = pd.DataFrame({"dataset": ["Monodelphis_domestica"]})
    plan = {
        "Monodelphis_domestica": {
            "files": [
                "/projects/project/raw_data/folder/Species+iRT.raw",
                "/projects/project/raw_data/folder/speciesirt.raw",
            ]
        }
    }
    with pytest.raises(ValueError, match="Source normalization collision"):
        acquisition_tasks(frame, plan, Path("/unused"))


@pytest.fixture
def acquisition_audit(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "acquisition_tasks.json").write_text(json.dumps([{"task": 0}]))
    (tmp_path / "cohort_audit.json").write_text(json.dumps({"species": {"N_crassa": {}}}))
    (tmp_path / "raw/000.json").write_text("{}")
    keys = {
        "dataset": "N_crassa",
        "metadata_project_name": "project",
        "normalized_raw_name": "run",
        "source_spec_idx": 100,
    }
    metadata = {
        "rt": 12.0,
        "isolation_window_target_mz": 500.0,
        "isolation_window_lower_offset": 0.7,
        "isolation_window_upper_offset": 0.7,
    }
    rows = [
        {
            **keys,
            **metadata,
            "row_index": index,
            "charge": charge,
            "precursor_mz_observed": 500.0,
            "observed_offset_th": 0.0,
            "theoretical_offset_th": offset,
        }
        for index, charge, offset in [(0, 2, -0.2), (1, 3, 0.1)]
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "source_offsets.csv", index=False)
    raw = {
        **keys,
        **{f"raw_{name}": value for name, value in metadata.items()},
        "raw_ms_order": 2,
        "raw_recorded_centre": 500.0,
        "raw_charge": 2,
    }
    pd.DataFrame([raw]).to_csv(tmp_path / "raw/000.csv", index=False)
    return tmp_path


def test_raw_join_preserves_multiple_labels_for_one_scan(acquisition_audit):
    prepared = (acquisition_audit / "source_offsets.csv").read_bytes()
    finalize(acquisition_audit)
    rows = pd.read_csv(acquisition_audit / "offsets.csv")
    assert rows.row_index.tolist() == [0, 1]
    assert rows.charge.tolist() == [2, 3]
    assert rows.theoretical_offset_th.tolist() == [-0.2, 0.1]
    assert json.loads((acquisition_audit / "audit.json").read_text())["acquisition_verified"]
    assert (acquisition_audit / "source_offsets.csv").read_bytes() == prepared


def test_raw_join_rejects_a_nearby_scan(acquisition_audit):
    path = acquisition_audit / "raw/000.csv"
    raw = pd.read_csv(path)
    raw["raw_rt"] += 0.0001
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Recorded acquisition differs from HDF: rt"):
        finalize(acquisition_audit)
    assert not (acquisition_audit / "offsets.csv").exists()


@pytest.mark.parametrize("stage", ["prepare", "acquisitions", "finalize"])
def test_completed_audit_stages_reject_overwrite_before_changing_files(acquisition_audit, stage):
    if stage == "finalize":
        finalize(acquisition_audit)
    before = {
        path.relative_to(acquisition_audit): path.read_bytes()
        for path in acquisition_audit.rglob("*")
        if path.is_file()
    }
    function, args = {
        "prepare": (prepare, (Path("/unused"), Path("/unused"), Path("/unused"), acquisition_audit)),
        "acquisitions": (acquisitions, (acquisition_audit, Path("/unused"), 1)),
        "finalize": (finalize, (acquisition_audit,)),
    }[stage]
    with pytest.raises(FileExistsError):
        function(*args)
    after = {
        path.relative_to(acquisition_audit): path.read_bytes()
        for path in acquisition_audit.rglob("*")
        if path.is_file()
    }
    assert after == before
