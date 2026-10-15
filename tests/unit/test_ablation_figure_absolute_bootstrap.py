"""Absolute recall intervals use the same paired backbone draws as ablation effects."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.ablations.figures.bootstrap import absolute_bootstrap, paired_bootstrap
from experiments.ablations.figures.data import PanelData


@pytest.fixture
def panel():
    variants = ("baseline", "removed")
    return PanelData(
        "nontryptic",
        variants,
        (("first", 1), ("second", 1), ("second", 2), ("second", 3)),
        np.asarray(["PEPTLDE", "PEPTLDE", "MASS", "PEPTLDE"]),
        np.asarray([[True, False], [True, False], [False, True], [True, False]]),
        {species: {variant: {"training_seed": 3407} for variant in variants} for species in ("first", "second")},
    )


def test_absolute_points_are_spectrum_weighted_with_real_reference_intervals(panel):
    result = absolute_bootstrap(panel, replicates=200, seed=42)
    baseline, removed = result.rows
    assert baseline["recall_percent"] == 75
    assert removed["recall_percent"] == 25
    assert baseline["recall_percent"] != np.mean([0, 100])
    assert baseline["is_reference"] is True
    assert removed["is_reference"] is False
    assert baseline["status"] == removed["status"] == "estimable"
    assert (baseline["lower_percent"], baseline["upper_percent"]) == (0, 100)
    assert np.ptp(result.replicates[:, 0]) > 0
    assert all((row["n_spectra"], row["n_groups"]) == (4, 2) for row in result.rows)
    assert np.all((result.replicates >= 0) & (result.replicates <= 100))


def test_reuses_global_shared_backbones_and_full_cluster_draw_size(panel):
    result = absolute_bootstrap(panel, replicates=73, seed=42)
    weights = np.random.default_rng(42).multinomial(2, [0.5, 0.5], size=73)
    assert np.all(weights.sum(axis=1) == 2)
    expected_baseline = weights[:, 1] * 3 / (weights @ np.asarray([1, 3])) * 100
    np.testing.assert_array_equal(result.replicates[:, 0], expected_baseline)
    assert result.metadata["draw_size"] == 2
    assert result.metadata["resampling_unit"] == "unmodified_I_to_L_backbone"
    assert result.metadata["estimand"] == "spectrum_weighted_absolute_peptide_recall"
    assert result.metadata["reference"] == "baseline"
    assert result.metadata["inference_scope"] == "evaluation_sample_conditional_on_fixed_trained_checkpoints"
    assert result.metadata["training_seed"] == {variant: {"first": 3407, "second": 3407} for variant in panel.variants}


def test_paired_difference_draws_match_absolute_draws_with_identical_rng(panel):
    absolute = absolute_bootstrap(panel, replicates=73, seed=42, chunk_size=7)
    relative = paired_bootstrap(panel, replicates=73, seed=42, chunk_size=7)
    np.testing.assert_allclose(
        relative.replicates, absolute.replicates - absolute.replicates[:, :1], rtol=0, atol=1e-12
    )
    assert relative.rows[0]["status"] == "reference"
    assert relative.rows[0]["lower_pp"] == relative.rows[0]["upper_pp"] == 0
    assert relative.rows[1]["delta_pp"] == absolute.rows[1]["recall_percent"] - absolute.rows[0]["recall_percent"]


def test_relative_outputs_retain_the_original_multinomial_arithmetic(panel):
    result = paired_bootstrap(panel, replicates=73, seed=42, chunk_size=7)
    weights = np.random.default_rng(42).multinomial(2, [0.5, 0.5], size=73)
    expected = np.column_stack(
        [np.zeros(73), (weights[:, 0] - weights[:, 1] * 3) / (weights[:, 0] + weights[:, 1] * 3) * 100]
    )
    np.testing.assert_array_equal(result.replicates, expected)
    assert result.rows[1]["delta_pp"] == -50
    assert result.metadata["estimand"] == "spectrum_weighted_ablation_minus_baseline"


def test_absolute_draws_are_chunk_invariant(panel):
    first = absolute_bootstrap(panel, replicates=99, chunk_size=1)
    second = absolute_bootstrap(panel, replicates=99, chunk_size=32)
    np.testing.assert_array_equal(first.replicates, second.replicates)
    assert first.rows == second.rows


def test_identical_models_still_have_sampling_uncertainty(panel):
    identical = replace(panel, correctness=np.repeat(panel.correctness[:, :1], 2, axis=1))
    result = absolute_bootstrap(identical, replicates=100)
    np.testing.assert_array_equal(result.replicates[:, 0], result.replicates[:, 1])
    assert all(row["status"] == "estimable" for row in result.rows)
    assert all(row["lower_percent"] < row["upper_percent"] for row in result.rows)


@pytest.mark.parametrize("success", [False, True])
def test_constant_recall_reports_degenerate_intervals_for_every_model(panel, success):
    constant = replace(panel, correctness=np.full_like(panel.correctness, success))
    result = absolute_bootstrap(constant, replicates=30)
    assert all(row["recall_percent"] == int(success) * 100 for row in result.rows)
    assert all(row["status"] == "degenerate" for row in result.rows)
    assert all(np.isnan(row["lower_percent"]) and np.isnan(row["upper_percent"]) for row in result.rows)
    assert result.rows[0]["is_reference"] is True


def test_one_backbone_cannot_supply_reference_or_ablation_intervals(panel):
    one = replace(panel, backbone_ids=np.repeat("PEPTLDE", len(panel.spectrum_ids)))
    result = absolute_bootstrap(one, replicates=20)
    assert all(row["status"] == "insufficient_units" for row in result.rows)
    assert all(np.isnan(row["lower_percent"]) and np.isnan(row["upper_percent"]) for row in result.rows)
    assert result.rows[0]["recall_percent"] == 75


@pytest.mark.parametrize("chunk_size", [0, 33])
def test_rejects_invalid_chunk_sizes(panel, chunk_size):
    with pytest.raises(ValueError, match="chunk size"):
        absolute_bootstrap(panel, chunk_size=chunk_size)


def test_declared_reference_need_not_be_the_first_column(panel):
    reordered = replace(panel, variants=("removed", "baseline"), correctness=panel.correctness[:, ::-1])
    result = absolute_bootstrap(reordered, replicates=100)
    assert result.rows[0]["is_reference"] is False
    assert result.rows[1]["is_reference"] is True
    assert result.rows[1]["status"] == "estimable"
    assert result.rows[1]["recall_percent"] == 75


def test_preserves_the_pooled_direction_reference_and_profile_provenance(panel):
    variants = ("pooled", "direction_c_to_n")
    metadata = {
        species: {
            alias: {"training_seed": 3407, "profile": profile}
            for alias, profile in zip(variants, ("direction_pooled", "direction_c_to_n"), strict=True)
        }
        for species in ("first", "second")
    }
    directional = replace(panel, variants=variants, reference="pooled", metadata=metadata)
    result = absolute_bootstrap(directional, replicates=100)
    assert result.metadata["reference"] == "pooled"
    assert result.metadata["source_settings"] == metadata
    assert result.rows[0]["is_reference"] is True
    assert result.rows[0]["status"] == "estimable"
    assert result.rows[0]["recall_percent"] == 75
