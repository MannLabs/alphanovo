"""Bootstrap draws preserve paired comparisons and observed backbone clusters."""

import numpy as np
import pytest

from experiments.ablations.figures.bootstrap import paired_bootstrap
from experiments.ablations.figures.data import PanelData


@pytest.fixture
def panel():
    return PanelData(
        "pooled",
        ("baseline", "removed"),
        (("a", 1), ("a", 2), ("a", 3), ("b", 4)),
        np.asarray(["PEPTLDE", "PEPTLDE", "MASS", "PEPTLDE"]),
        np.asarray([[True, False], [True, False], [False, True], [True, False]]),
        {"a": {"baseline": {"training_seed": 3407}, "removed": {"training_seed": 3407}}},
    )


def test_uses_shared_full_cluster_draws_and_spectrum_weighted_points(panel):
    result = paired_bootstrap(panel, replicates=200, seed=42)
    assert result.metadata["draw_size"] == 2
    assert result.rows[1]["delta_pp"] == -50
    assert result.rows[1]["n_spectra"] == 4
    assert result.rows[1]["n_groups"] == 2
    assert result.rows[0]["status"] == "reference"
    assert np.all(result.replicates[:, 0] == 0)
    assert set(result.replicates[:, 1]) == {-100.0, -50.0, 100.0}
    assert result.rows[1]["lower_pp"] == -100
    assert result.rows[1]["upper_pp"] == 100


def test_chunk_size_does_not_change_draws(panel):
    first = paired_bootstrap(panel, replicates=99, chunk_size=1)
    second = paired_bootstrap(panel, replicates=99, chunk_size=32)
    np.testing.assert_array_equal(first.replicates, second.replicates)


def test_identical_ablation_is_degenerate_without_claiming_zero_uncertainty(panel):
    identical = PanelData(
        panel.name,
        panel.variants,
        panel.spectrum_ids,
        panel.backbone_ids,
        np.repeat(panel.correctness[:, :1], 2, axis=1),
        panel.metadata,
    )
    result = paired_bootstrap(identical, replicates=30)
    assert result.rows[1]["delta_pp"] == 0
    assert result.rows[1]["status"] == "degenerate"
    assert np.isnan(result.rows[1]["lower_pp"])
    assert np.isnan(result.rows[1]["upper_pp"])


def test_one_cluster_cannot_supply_empirical_interval(panel):
    one_group = PanelData(
        panel.name, panel.variants, panel.spectrum_ids, np.repeat("PEPTLDE", 4), panel.correctness, panel.metadata
    )
    result = paired_bootstrap(one_group, replicates=20)
    assert result.rows[1]["status"] == "insufficient_units"
    assert np.isnan(result.rows[1]["lower_pp"])


@pytest.mark.parametrize("chunk_size", [0, 33])
def test_rejects_unbounded_or_empty_chunks(panel, chunk_size):
    with pytest.raises(ValueError, match="chunk size"):
        paired_bootstrap(panel, chunk_size=chunk_size)
