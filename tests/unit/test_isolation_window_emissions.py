"""Unlabelled paired diagnostics never rely on fabricated peptide references."""

import numpy as np
import torch
from alphabase.constants.atom import MASS_ISOTOPE

from experiments.ablations.isolation_window.application_reporting import aggregate_applications
from experiments.ablations.isolation_window.paired_emissions import (
    emission_summary,
    precursor_diagnostics,
    prediction_agreement,
)


def test_precursor_diagnostics_keep_asymmetric_bounds_isotope_direction_and_empty_exclusion(alphabet):
    tokens = torch.tensor([alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx])
    mz = float(alphabet.calc_mass_batch_from_tokens(tokens[None, :], torch.tensor([2]))[0])
    observed = mz + float(MASS_ISOTOPE) / 2
    source = {
        "charge": np.array([2, 2, 2, 2]),
        "precursor_mz_observed": np.array([observed, mz + 0.3, mz - 0.3, mz]),
        "isolation_window_target_mz": np.array([observed, mz + 0.3, mz - 0.3, mz]),
        "isolation_window_lower_offset": np.array([0.4, 0.4, 0.4, 0.4]),
        "isolation_window_upper_offset": np.array([0.1, 0.1, 0.1, 0.1]),
    }
    result = precursor_diagnostics(
        [tokens, tokens, tokens, torch.tensor([], dtype=torch.long)],
        source,
        {"precursor_mass_tol": 50, "isotope_error_range": [0, 1]},
        alphabet,
    )
    assert result["ppm"].tolist() == [[False, True], [False, False], [False, False], [False, False]]
    assert result["window"].tolist() == [[False, True], [True, False], [False, False], [False, False]]
    assert np.isnan(result["predicted_mz"][3])


def test_paired_emission_states_partition_the_original_spectra():
    predictions = {}
    for mode, scores, emitted in (
        ("ppm", [0.8, -0.2, 0.8, np.nan, np.nan], [True, True, True, False, False]),
        ("window", [0.8, 0.8, np.nan, 0.8, np.nan], [True, True, False, True, False]),
    ):
        predictions[mode] = {
            "scores": np.asarray(scores),
            "emitted": np.asarray(emitted),
            "diagnostics": {rule: np.asarray(emitted)[:, None] for rule in ("ppm", "window")},
        }
    predictions["agreement"] = {"token_exact": np.asarray([True, False, False, False, True])}
    summary, changes = emission_summary({"name": "sample", "application": "plasma"}, predictions)

    assert [row["n_retained"] for row in summary] == [3, 3, 2, 3]
    assert [row["coverage"] for row in summary] == [0.6, 0.6, 0.4, 0.6]
    assert all(row["n_spectra"] == 5 for row in [*summary, *changes])
    states = {
        point: {row["state"]: row["count"] for row in changes if row["operating_point"] == point}
        for point in ("all_emitted", "score_ge_zero")
    }
    assert states["all_emitted"] == {
        "both_retained_unchanged": 1,
        "both_retained_changed": 1,
        "ppm_only": 1,
        "window_only": 1,
        "neither_retained": 1,
    }
    assert states["score_ge_zero"] == {
        "both_retained_unchanged": 1,
        "both_retained_changed": 0,
        "ppm_only": 1,
        "window_only": 2,
        "neither_retained": 1,
    }


def test_mass_agreement_retains_full_production_matching_beyond_exact_or_il_tokens(alphabet):
    pairs = [("PEPTIDEK", "PEPTIDEQ"), ("PEPTIDEK", "PEPTIDEL"), ("", "")]
    predictions = {
        mode: {"tokens": [tuple(alphabet.encode(pair[index], "", "")) for pair in pairs]}
        for index, mode in enumerate(("ppm", "window"))
    }
    agreement = prediction_agreement(predictions, alphabet)
    assert agreement["token_exact"].tolist() == [False, False, True]
    assert agreement["mass_matched"].tolist() == [True, False, False]


def test_application_rates_weight_spectra_instead_of_averaging_samples():
    summary, changes = [], []
    for sample, size, ppm_count in (("small", 1, 1), ("large", 9, 0)):
        for mode, retained in (("ppm", ppm_count), ("window", size)):
            summary.append(
                {
                    "dataset": sample,
                    "application": "immunopeptidomics",
                    "mode": mode,
                    "operating_point": "all_emitted",
                    "n_spectra": size,
                    "n_emitted": retained,
                    "n_retained": retained,
                    "n_matches_ppm": retained,
                    "n_matches_window": retained,
                }
            )
        for agreement in ("token_exact", "mass_matched"):
            for state, count in (
                ("both_retained_unchanged", ppm_count),
                ("both_retained_changed", 0),
                ("ppm_only", 0),
                ("window_only", size - ppm_count),
                ("neither_retained", 0),
            ):
                changes.append(
                    {
                        "dataset": sample,
                        "application": "immunopeptidomics",
                        "operating_point": "all_emitted",
                        "agreement_definition": agreement,
                        "state": state,
                        "n_spectra": size,
                        "count": count,
                    }
                )
    result = aggregate_applications(summary, changes)
    difference = result["application_coverage_differences"][0]
    assert difference["n_spectra"] == 10
    assert difference["n_samples"] == 2
    assert difference["ppm_coverage"] == 0.1
    assert difference["window_coverage"] == 1
    assert difference["coverage_delta_pp"] == 90
    window_only = [row for row in result["application_prediction_changes"] if row["state"] == "window_only"]
    assert [row["fraction_of_all_spectra"] for row in window_only] == [0.9, 0.9]
