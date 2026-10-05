"""Raw offset quantities retain their distinct physical denominators."""

import numpy as np
import pandas as pd
import pytest

from experiments.ablations.isolation_window.mass_offsets import quantities, summaries


@pytest.fixture
def paired_masses():
    return pd.DataFrame(
        {
            "dataset": ["sample", "sample"],
            "spec_idx": [1, 2],
            "isolation_window_target_mz": [100.0, 200.0],
            "precursor_mz_observed": [100.5, 199.5],
            "isolation_window_lower_offset": [1.0, 1.0],
            "isolation_window_upper_offset": [2.0, 2.0],
            "ppm_predicted_mz": [101.0, 199.0],
            "window_predicted_mz": [100.2, 199.8],
            "ppm_emitted": [True, True],
            "window_emitted": [True, True],
            "raw_monoisotopic_mz": [100.25, 199.75],
            "raw_monoisotopic_mz_valid": [True, True],
        }
    )


def test_raw_offsets_keep_sign_and_distinct_ppm_denominators(paired_masses):
    measured = quantities(paired_masses)
    np.testing.assert_array_equal(measured["observed_offset_th"], [0.5, -0.5])
    np.testing.assert_array_equal(measured["ppm_predicted_offset_th"], [1.0, -1.0])
    np.testing.assert_allclose(
        measured["ppm_prediction_observed_error_ppm"], 1e6 * np.array([0.5, -0.5]) / [100.5, 199.5]
    )
    summary = summaries(measured).set_index(["dataset", "quantity"])
    assert summary.loc[("all_spectra", "window_lower_half_width_ppm"), "mean_signed"] == 7500
    assert summary.loc[("all_spectra", "window_upper_half_width_ppm"), "mean_signed"] == 15000
    assert summary.loc[("all_spectra", "observed_offset_th"), "mean_signed"] == 0
    assert summary.loc[("all_spectra", "observed_offset_th"), "mean_absolute"] == 0.5


def test_nonemission_does_not_change_observed_population(paired_masses):
    paired_masses.loc[0, "window_emitted"] = False
    paired_masses.loc[0, "window_predicted_mz"] = np.nan
    measured = quantities(paired_masses)
    assert np.isnan(measured.loc[0, "window_predicted_offset_th"])
    summary = summaries(measured).set_index(["dataset", "quantity"])
    assert summary.loc[("all_spectra", "observed_offset_th"), "n_values"] == 2
    assert summary.loc[("all_spectra", "window_predicted_offset_th"), "n_values"] == 1
    assert summary.loc[("all_spectra", "window_predicted_offset_th"), "n_spectra"] == 2


def test_invalid_emitted_mass_fails(paired_masses):
    paired_masses.loc[0, "ppm_predicted_mz"] = np.nan
    with pytest.raises(ValueError, match="Emitted peptides require"):
        quantities(paired_masses)


def test_missing_trailer_stays_undefined_without_centre_fallback(paired_masses):
    paired_masses.loc[0, "raw_monoisotopic_mz"] = np.nan
    paired_masses.loc[0, "raw_monoisotopic_mz_valid"] = False
    measured = quantities(paired_masses)
    assert np.isnan(measured.loc[0, "raw_monoisotopic_offset_th"])
    assert np.isnan(measured.loc[0, "ppm_prediction_raw_mono_error_ppm"])
    assert measured.loc[0, "ppm_predicted_offset_th"] == 1
    np.testing.assert_allclose(measured.loc[1, "ppm_prediction_raw_mono_error_ppm"], 1e6 * -0.75 / 199.75)


def test_zero_support_reports_undefined_statistics_without_losing_source_rows(paired_masses):
    paired_masses["raw_monoisotopic_mz"] = np.nan
    paired_masses["raw_monoisotopic_mz_valid"] = False
    paired_masses["window_emitted"] = False
    paired_masses["window_predicted_mz"] = np.nan
    summary = summaries(quantities(paired_masses))
    empty = summary.loc[summary["n_values"] == 0]
    assert len(empty) == 10
    assert empty["n_spectra"].eq(2).all()
    assert (
        empty[["mean_signed", "mean_absolute", "median_signed", "median_absolute", "minimum", "maximum"]]
        .isna()
        .all()
        .all()
    )
    assert summary.loc[summary["quantity"] == "observed_offset_th", "n_values"].eq(2).all()
