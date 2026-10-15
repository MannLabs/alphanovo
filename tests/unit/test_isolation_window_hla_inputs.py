"""Protect the full-spectrum HLA input population while adding recorded windows."""

import json

import h5py
import numpy as np
import pytest

from experiments.ablations.isolation_window import hla_finalize, hla_inputs
from experiments.ablations.isolation_window.audit import WINDOW_COLUMNS, compare_hdf, file_identity


@pytest.fixture
def raw_hla_input(tmp_path, monkeypatch):
    source = tmp_path / "source.hdf"
    with h5py.File(source, "w") as handle:
        handle.attrs["name"] = "input"
        group = handle.create_group("library/precursor_df")
        group.create_dataset("scan_id", data=[2, 5])
        group.create_dataset("spec_idx", data=[2, 5])
        group.create_dataset("precursor_mz", data=[500.25, 600.25])
        handle.create_dataset("library/fragment_df/mz", data=[100.5, 200.5, 300.5])
    output, receipt, arrays = tmp_path / "output.hdf", tmp_path / "receipt.json", tmp_path / "windows.npz"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"tasks": [{"source_hdf": str(source), "output_hdf": str(output), "receipt": str(receipt)}]})
    )
    windows = {column: np.asarray([0.5, 0.5]) for column in WINDOW_COLUMNS}
    windows[WINDOW_COLUMNS[0]] = np.asarray([500.0, 600.0])
    np.savez(arrays, scan_id=[2, 5], **windows)
    raw_receipt = {
        "status": "verified",
        "n_spectra": 2,
        "source_hdf": file_identity(source),
        "arrays": file_identity(arrays),
    }
    receipt.with_suffix(".raw.json").write_text(json.dumps(raw_receipt))
    monkeypatch.setattr(hla_finalize, "_local_output", lambda path: path)
    return source, output, receipt, arrays, manifest


def test_finalization_preserves_spectra_attributes_and_order(raw_hla_input):
    source, output, receipt, _, manifest = raw_hla_input
    before = file_identity(source)
    hla_finalize.run(manifest=manifest, task_index=0)
    assert file_identity(source) == before
    assert compare_hdf(source, output)["original_columns_and_spectral_arrays_exact"]
    result = json.loads(receipt.read_text())
    assert result["status"] == "verified"
    assert result["n_spectra"] == 2
    with pytest.raises(FileExistsError, match="not be overwritten"):
        hla_finalize.run(manifest=manifest, task_index=0)


def test_changed_window_arrays_fail_before_copying_spectra(raw_hla_input):
    _, output, _, arrays, manifest = raw_hla_input
    np.savez(arrays, scan_id=[5, 2])
    with pytest.raises(ValueError, match="arrays changed"):
        hla_finalize.run(manifest=manifest, task_index=0)
    assert not output.exists()


def test_mzml_mismatch_remains_exact_and_scan_order_is_respected():
    frame = {
        "scan_id": np.asarray([5, 2]),
        "rt": np.asarray([3.0, 1.0]),
        "charge": np.asarray([2, 3]),
        "precursor_mz": np.asarray([600.5, 500.5]),
    }
    rows = {
        2: {"rt_unit": "minute", "rt": 1.0, "charge": 3, "observed_mz": 500.5},
        5: {"rt_unit": "minute", "rt": 3.0, "charge": 2, "observed_mz": np.nextafter(600.5, 601.0)},
    }
    comparison = hla_inputs._compare_metadata(frame, rows)
    assert comparison["precursor_mz"]["mismatching_rows"] == 1
    assert comparison["charge"]["mismatching_rows"] == 0
    assert comparison["rt"]["mismatching_rows"] == 0
