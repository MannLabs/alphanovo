"""Recall estimates preserve paired, spectrum-weighted backbone resampling."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.ablations.figures.data import PanelData
from experiments.ablations.figures.statistics import absolute_bootstrap, paired_bootstrap


@pytest.fixture
def panel():
    return PanelData(
        "pooled",
        ("baseline", "removed"),
        (("first", 1), ("second", 1), ("second", 2), ("second", 3)),
        np.asarray(["PEPTLDE", "PEPTLDE", "MASS", "PEPTLDE"]),
        np.asarray([[True, False], [True, False], [False, True], [True, False]]),
        {
            species: {variant: {"training_seed": 3407} for variant in ("baseline", "removed")}
            for species in ("first", "second")
        },
    )


def test_full_cluster_draws_preserve_paired_spectrum_weighted_recall(panel):
    absolute = absolute_bootstrap(panel, replicates=200, seed=42)
    relative = paired_bootstrap(panel, replicates=200, seed=42)
    weights = np.random.default_rng(42).multinomial(2, [0.5, 0.5], size=200)
    expected_baseline = weights[:, 1] * 3 / (weights @ np.asarray([1, 3])) * 100
    np.testing.assert_array_equal(absolute.replicates[:, 0], expected_baseline)
    np.testing.assert_allclose(
        relative.replicates, absolute.replicates - absolute.replicates[:, :1], rtol=0, atol=1e-12
    )
    assert [row["recall_percent"] for row in absolute.rows] == [75, 25]
    assert [row["delta_pp"] for row in relative.rows] == [0, -50]
    assert all((row["n_spectra"], row["n_groups"]) == (4, 2) for row in absolute.rows)
    assert absolute.metadata["draw_size"] == relative.metadata["draw_size"] == 2
    assert (absolute.rows[0]["lower_percent"], absolute.rows[0]["upper_percent"]) == (0, 100)
    assert (relative.rows[1]["lower_pp"], relative.rows[1]["upper_pp"]) == (-100, 100)


@pytest.mark.parametrize("bootstrap", [absolute_bootstrap, paired_bootstrap])
def test_chunk_size_does_not_change_draws(panel, bootstrap):
    first = bootstrap(panel, replicates=99, chunk_size=1)
    second = bootstrap(panel, replicates=99, chunk_size=32)
    np.testing.assert_array_equal(first.replicates, second.replicates)


def test_identical_models_retain_absolute_sampling_uncertainty(panel):
    identical = replace(panel, correctness=np.repeat(panel.correctness[:, :1], 2, axis=1))
    absolute = absolute_bootstrap(identical, replicates=100)
    relative = paired_bootstrap(identical, replicates=100)
    np.testing.assert_array_equal(absolute.replicates[:, 0], absolute.replicates[:, 1])
    assert all(row["lower_percent"] < row["upper_percent"] for row in absolute.rows)
    assert relative.rows[1]["delta_pp"] == 0
    assert relative.rows[1]["status"] == "degenerate"
    assert np.isnan(relative.rows[1]["lower_pp"])
    assert np.isnan(relative.rows[1]["upper_pp"])


@pytest.mark.parametrize("bootstrap", [absolute_bootstrap, paired_bootstrap])
def test_one_cluster_cannot_supply_empirical_interval(panel, bootstrap):
    one_group = replace(panel, backbone_ids=np.repeat("PEPTLDE", len(panel.spectrum_ids)))
    result = bootstrap(one_group, replicates=20)
    assert result.rows[1]["status"] == "insufficient_units"
    interval_fields = (
        ("lower_percent", "upper_percent") if bootstrap is absolute_bootstrap else ("lower_pp", "upper_pp")
    )
    assert all(np.isnan(result.rows[1][field]) for field in interval_fields)


def test_reference_is_selected_by_name(panel):
    reordered = replace(panel, variants=("removed", "baseline"), correctness=panel.correctness[:, ::-1])
    absolute = absolute_bootstrap(reordered, replicates=100)
    relative = paired_bootstrap(reordered, replicates=100)
    assert [row["is_reference"] for row in absolute.rows] == [False, True]
    assert absolute.rows[1]["recall_percent"] == 75
    assert [row["delta_pp"] for row in relative.rows] == [-50, 0]
    assert relative.rows[1]["status"] == "reference"
