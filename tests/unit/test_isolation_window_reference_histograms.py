"""Reference offsets and both boundary distributions share the model-input origin."""

import numpy as np
import pandas as pd
import pytest
import torch

from alphanovo.utils.window_scoring import compute_isotope_adjusted_precursor_bounds
from experiments.ablations.isolation_window.reference_histograms import (
    QUANTITIES,
    HistogramUnit,
    histogram_counts,
    reference_offsets,
)


@pytest.fixture
def source_offsets():
    return pd.DataFrame(
        {
            "dataset": ["first", "first", "second"],
            "precursor_mz": [100.25, 198.5, 403.0],
            "precursor_mz_observed": [100.0, 200.0, 400.0],
            "isolation_window_target_mz": [100.5, 199.5, 400.1],
            "isolation_window_lower_offset": [0.7, 0.8, 0.5],
            "isolation_window_upper_offset": [0.9, 1.0, 1.5],
        }
    )


@pytest.fixture
def workflow_descriptions():
    return pd.DataFrame(
        {
            "dataset": ["first", "second", "all_spectra"],
            "search_workflow": ["engine one / explicit settings", "engine two / explicit settings", "pooled"],
            "extra": [1, 2, 3],
        }
    )


@pytest.mark.parametrize("unit", list(HistogramUnit))
def test_boundaries_match_unshifted_production_bounds_and_preserve_signed_reference(source_offsets, unit):
    offsets = reference_offsets(source_offsets, precursor_mass_tol=50, unit=unit)
    observed = source_offsets["precursor_mz_observed"].to_numpy()
    precursors = torch.tensor(np.column_stack([np.zeros(3), np.full(3, 2), observed]), dtype=torch.float64)
    windows = torch.tensor(
        source_offsets[
            ["isolation_window_target_mz", "isolation_window_lower_offset", "isolation_window_upper_offset"]
        ].to_numpy(),
        dtype=torch.float64,
    )
    factor = 1e6 / observed if unit == HistogramUnit.ppm else 1
    for mode in ("ppm", "window"):
        lower, upper = compute_isotope_adjusted_precursor_bounds(
            precursors,
            windows,
            50,
            (0, 0),
            mode,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )
        np.testing.assert_allclose(offsets[f"{mode}_lower_edge"], (lower[:, 0].numpy() - observed) * factor)
        np.testing.assert_allclose(offsets[f"{mode}_upper_edge"], (upper[:, 0].numpy() - observed) * factor)
    np.testing.assert_allclose(offsets["reference_minus_input"], np.array([0.25, -1.5, 3.0]) * factor)
    if unit == HistogramUnit.ppm:
        np.testing.assert_array_equal(offsets["ppm_lower_edge"], -50)
        np.testing.assert_array_equal(offsets["ppm_upper_edge"], 50)


def test_full_range_shared_bins_retain_each_distribution_and_dataset(source_offsets, workflow_descriptions):
    counts, edges = histogram_counts(
        source_offsets, workflow_descriptions, precursor_mass_tol=50, unit=HistogramUnit.th, bin_width=0.25
    )
    assert edges[0] <= -1.5
    assert edges[-1] >= 3.0
    np.testing.assert_allclose(np.diff(edges), 0.25)
    assert set(counts["dataset"]) == {"first", "second"}
    assert set(counts["quantity"]) == set(QUANTITIES)
    for (dataset, _), group in counts.groupby(["dataset", "quantity"], sort=False):
        expected = 2 if dataset == "first" else 1
        np.testing.assert_array_equal(group["bin_left"], edges[:-1])
        np.testing.assert_array_equal(group["bin_right"], edges[1:])
        assert group["count"].sum() == expected
        assert group["n_spectra"].eq(expected).all()
        assert group["proportion"].sum() == pytest.approx(1)
    reference = counts.loc[counts["quantity"] == "reference_minus_input"]
    negative_tail = reference.loc[reference["bin_left"] == -1.5]
    assert negative_tail.loc[negative_tail["dataset"] == "first", "count"].item() == 1
    right_edge = reference.loc[(reference["dataset"] == "second") & (reference["bin_right"] == edges[-1])]
    assert right_edge["count"].item() == 1


def test_ppm_tolerance_edges_are_not_numerically_split_between_adjacent_bins(source_offsets, workflow_descriptions):
    observed = np.array([314.159265, 477.735928, 987.000003])
    source_offsets["precursor_mz_observed"] = observed
    source_offsets["precursor_mz"] = observed + np.array([0.001, -0.002, 0.003])
    source_offsets["isolation_window_target_mz"] = observed
    counts, _ = histogram_counts(
        source_offsets, workflow_descriptions, precursor_mass_tol=50, unit=HistogramUnit.ppm, bin_width=25
    )
    for quantity in ("ppm_lower_edge", "ppm_upper_edge"):
        for _, group in counts.loc[counts["quantity"] == quantity].groupby("dataset"):
            assert (group["count"] > 0).sum() == 1
            assert group["proportion"].max() == 1


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("precursor_mz", np.nan),
        ("precursor_mz_observed", 0),
        ("isolation_window_target_mz", np.inf),
        ("isolation_window_lower_offset", -0.1),
        ("isolation_window_upper_offset", np.nan),
        ("isolation_window_lower_offset", 200),
    ],
)
def test_invalid_source_values_fail_without_dropping_rows(source_offsets, column, value):
    source_offsets.loc[0, column] = value
    with pytest.raises(ValueError):
        reference_offsets(source_offsets, precursor_mass_tol=50, unit=HistogramUnit.th)


def test_complete_bounds_and_explicit_workflows_are_required(source_offsets, workflow_descriptions):
    with pytest.raises(ValueError, match="Missing reference-offset columns"):
        reference_offsets(
            source_offsets.drop(columns="isolation_window_upper_offset"),
            precursor_mass_tol=50,
            unit=HistogramUnit.th,
        )
    with pytest.raises(ValueError, match="exactly one explicit search workflow"):
        histogram_counts(
            source_offsets,
            workflow_descriptions.iloc[:1],
            precursor_mass_tol=50,
            unit=HistogramUnit.th,
            bin_width=0.25,
        )
