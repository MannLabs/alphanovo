"""Recorded acquisition measurements preserve spectrum and label alignment."""

import json
import shutil

import h5py
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from experiments.ablations.isolation_window.acquisition_metadata import compare_hdf, finalize


@pytest.fixture
def hdf_window_copy(tmp_path):
    original, windows = (tmp_path / name for name in ("original.hdf", "windows.hdf"))
    with h5py.File(original, "w") as handle:
        handle.attrs["source"] = "recorded spectra"
        handle.create_dataset("library/precursor_df/spec_idx", data=[21, 7])
        handle.create_dataset("library/precursor_df/sequence", data=[b"PEPTIDE", b"ALANINE"])
        mz = handle.create_dataset("library/fragment_mz_df/b_z1", data=[100.0, np.nan, 300.0])
        mz.attrs["unit"] = "m/z"
        handle.create_dataset("library/fragment_intensity_df/b_z1", data=[1.0, 0.0, 0.25])
    shutil.copyfile(original, windows)
    with h5py.File(windows, "a") as handle:
        for column, values in {
            "isolation_window_target_mz": [500.0, 600.0],
            "isolation_window_lower_offset": [0.5, 1.0],
            "isolation_window_upper_offset": [1.0, 0.5],
        }.items():
            handle.create_dataset(f"library/precursor_df/{column}", data=values)
    return original, windows


def test_hdf_window_copy_preserves_peak_arrays_labels_and_attributes_exactly(hdf_window_copy):
    assert compare_hdf(*hdf_window_copy)["original_columns_and_spectral_arrays_exact"]


@pytest.mark.parametrize(
    ("dataset", "replacement"),
    [("fragment_mz_df/b_z1", [100.0, np.nan, 300.00001]), ("precursor_df/spec_idx", [7, 21])],
)
def test_hdf_window_copy_rejects_changed_peaks_or_spectrum_order(hdf_window_copy, dataset, replacement):
    with h5py.File(hdf_window_copy[1], "a") as handle:
        handle[f"library/{dataset}"][:] = replacement
    with pytest.raises(ValueError, match="HDF values differ"):
        compare_hdf(*hdf_window_copy)


def test_hdf_window_copy_rejects_changed_peak_units(hdf_window_copy):
    with h5py.File(hdf_window_copy[1], "a") as handle:
        handle["library/fragment_mz_df/b_z1"].attrs["unit"] = "ppm"
    with pytest.raises(ValueError, match="HDF attribute differs"):
        compare_hdf(*hdf_window_copy)


@pytest.fixture
def acquisition_join(tmp_path):
    output = tmp_path / "prepared"
    (output / "raw").mkdir(parents=True)
    spectra = pd.DataFrame(
        {
            "dataset": ["species"] * 3,
            "metadata_project_name": ["study"] * 3,
            "normalized_raw_name": ["acquisition"] * 3,
            "source_spec_idx": [11, 5, 11],
            "spec_idx": [91, 27, 83],
            "sequence": ["PEPTIDE", "ALANINE", "MASS"],
            "rt": [1.25, 2.0, 1.25],
            "isolation_window_target_mz": [500.0, 600.0, 500.0],
            "isolation_window_lower_offset": [1.25, 0.5, 1.25],
            "isolation_window_upper_offset": [0.75, 1.5, 0.75],
        }
    )
    raw = (
        spectra.iloc[[1, 0]]
        .drop(columns=["spec_idx", "sequence"])
        .rename(
            columns={
                column: f"raw_{column}"
                for column in spectra
                if column == "rt" or column.startswith("isolation_window_")
            }
        )
    )
    spectra.to_csv(output / "source_offsets.csv", index=False)
    raw.to_csv(output / "raw/000.csv", index=False)
    (output / "acquisition_tasks.json").write_text(json.dumps([{"task": 0}]))
    return output, spectra


def test_acquisition_join_retains_distinct_labels_on_repeated_scans_and_original_order(acquisition_join):
    output, spectra = acquisition_join
    finalize(output)
    joined = pd.read_csv(output / "offsets.csv", float_precision="round_trip")
    assert_frame_equal(joined[spectra.columns], spectra, check_exact=True)
    assert joined.raw_rt.tolist() == [1.25, 2.0, 1.25]
    assert joined.raw_isolation_window_target_mz.tolist() == [500.0, 600.0, 500.0]


@pytest.mark.parametrize(
    "column", ["rt", "isolation_window_target_mz", "isolation_window_lower_offset", "isolation_window_upper_offset"]
)
def test_acquisition_join_rejects_recorded_time_or_window_mismatches(acquisition_join, column):
    output, _ = acquisition_join
    path = output / "raw/000.csv"
    raw = pd.read_csv(path)
    raw.loc[0, f"raw_{column}"] += 0.125
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match=f"Recorded acquisition differs from HDF: {column}"):
        finalize(output)


def test_acquisition_join_rejects_missing_scan_measurements(acquisition_join):
    output, _ = acquisition_join
    path = output / "raw/000.csv"
    pd.read_csv(path).iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Every spectrum-label entry requires recorded acquisition metadata"):
        finalize(output)
