"""Plasma derivatives add recorded windows while preserving their original data."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from experiments.ablations.isolation_window import plasma_inputs


@pytest.fixture
def plasma_source(tmp_path, monkeypatch):
    source = tmp_path / "sources" / "run.hdf"
    source.parent.mkdir()
    with h5py.File(source, "w") as handle:
        for key, values in {
            "spec_idx": [5, 7],
            "scan_id": [5, 7],
            "rt": [1.0, 2.0],
            "charge": [2, 3],
            "precursor_mz": [500.01, 600.02],
            "source_file": [b"run.mzML", b"run.mzML"],
            "sequence": [b"", b""],
        }.items():
            handle.create_dataset(f"library/precursor_df/{key}", data=values)
        handle.create_dataset("library/fragment_df/mz", data=[100.0, 200.0, 300.0])
    metadata = {
        scan: {
            "rt": rt,
            "charge": charge,
            "observed_mz": mz,
            "target_mz": target,
            "lower_offset": 0.7,
            "upper_offset": 0.8,
            "rt_unit": "minute",
        }
        for scan, rt, charge, mz, target in [(5, 1.0, 2, 500.01, 500.2), (7, 2.0, 3, 600.02, 600.3)]
    }
    monkeypatch.setattr(plasma_inputs, "read_mzml_metadata", lambda path, scans: (metadata, {"path": str(path)}))
    output = tmp_path / "derivative/hdf/run.hdf"
    output.parent.mkdir(parents=True)
    (output.parent.parent / "receipts").mkdir()
    return source, output, metadata


def test_plasma_windows_are_recorded_and_original_arrays_preserved(plasma_source):
    source, output, _ = plasma_source
    receipt = plasma_inputs.prepare_file(source, source.parent, output)
    assert receipt["comparison"]["original_columns_and_spectral_arrays_exact"]
    with h5py.File(output, "r") as handle:
        group = handle["library/precursor_df"]
        np.testing.assert_array_equal(group["isolation_window_target_mz"][:], [500.2, 600.3])
        np.testing.assert_array_equal(group["precursor_mz"][:], [500.01, 600.02])


def test_plasma_rejects_wrong_scan_metadata_before_copy(plasma_source):
    source, output, metadata = plasma_source
    metadata[5]["rt"] += 0.01
    with pytest.raises(ValueError, match="Acquisition rt differs"):
        plasma_inputs.prepare_file(source, Path("/unused"), output)
    assert not output.exists()


def test_plasma_does_not_overwrite_an_existing_derivative(plasma_source):
    source, output, _ = plasma_source
    output.write_bytes(b"existing")
    with pytest.raises(ValueError, match="fresh path"):
        plasma_inputs.prepare_file(source, Path("/unused"), output)
    assert output.read_bytes() == b"existing"
