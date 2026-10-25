import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.massive_annotations import annotate_fragments


@pytest.fixture
def precursors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence": ["PEPTIDEK", "MPEPTIDEK", "PEPTIDE"],
            "mods": ["", "Oxidation@M", ""],
            "mod_sites": ["", "1", ""],
            "charge": [2, 2, 1],
            "nAA": [8, 9, 7],
            "frag_start_idx": [-1, -2, -3],
            "frag_stop_idx": [-1, -2, -3],
        },
        index=[18, 4, 18],
    )


def test_annotations_preserve_unsorted_row_order_modifications_and_precursor_charge(precursors: pd.DataFrame) -> None:
    original = precursors.copy(deep=True)
    mzs = [
        np.array([98.060043, 49.533657, 9999.0]),
        np.array([148.042679, 147.112808, 9999.0]),
        np.array([98.060043, 148.060434, 74.533855]),
    ]
    results = annotate_fragments(precursors, mzs)

    for result, types, charges in zip(
        results,
        ([98, 98, 255], [98, 121, 255], [98, 121, 255]),
        ([1, 2, 255], [1, 1, 255], [1, 1, 255]),
        strict=True,
    ):
        np.testing.assert_array_equal(result["fragment_types"], types)
        np.testing.assert_array_equal(result["fragment_charges"], charges)
        np.testing.assert_array_equal(result["fragment_numbers"], [1, 1, 255])
    pd.testing.assert_frame_equal(precursors, original)


def test_annotations_cover_all_metaptcm_series_and_loss_channels(precursors: pd.DataFrame) -> None:
    mzs = np.array(
        [
            70.065125,
            35.536201,
            98.060043,
            49.533657,
            115.086586,
            58.046932,
            80.049477,
            40.528378,
            81.033493,
            41.020386,
            114.078766,
            57.543022,
            173.092072,
            87.049675,
            147.112808,
            74.060043,
            131.094086,
            66.050682,
            129.102234,
            65.054756,
            130.086258,
            65.546768,
            132.101898,
            66.554588,
        ],
        dtype=np.float32,
    )
    result = annotate_fragments(precursors.iloc[:1], [mzs])[0]

    expected_series = [97, 98, 99, 98, 98, 99, 120, 121, 122, 121, 121, 122]
    np.testing.assert_array_equal(result["fragment_types"], np.repeat(expected_series, 2))
    np.testing.assert_array_equal(result["fragment_charges"], np.tile([1, 2], 12))
    np.testing.assert_array_equal(result["fragment_numbers"], np.ones(24, dtype=np.uint8))


def test_annotations_apply_the_metaptcm_ppm_boundary(precursors: pd.DataFrame) -> None:
    mzs = np.array([98.060043 * 1.000019, 98.060043 * 1.000021, 9999.0], dtype=np.float32)
    result = annotate_fragments(precursors.iloc[:1], [mzs], mass_error_ppm=20.0)[0]

    np.testing.assert_array_equal(result["fragment_types"], [98, 255, 255])
    np.testing.assert_array_equal(result["fragment_numbers"], [1, 255, 255])


def test_glygly_mass_alias_preserves_source_names_and_fragment_labels(precursors: pd.DataFrame) -> None:
    source = precursors.iloc[:1].copy()
    source["mods"] = "GlyGly@K"
    source["mod_sites"] = "8"
    original = source.copy(deep=True)
    canonical = source.copy(deep=True)
    canonical["mods"] = "GG@K"
    mzs = [np.array([98.060043, 261.155735, 9999.0], dtype=np.float32)]

    aliased_labels = annotate_fragments(source, mzs)[0]
    canonical_labels = annotate_fragments(canonical, mzs)[0]

    for field in ("fragment_types", "fragment_charges", "fragment_numbers"):
        np.testing.assert_array_equal(aliased_labels[field], canonical_labels[field])
    np.testing.assert_array_equal(aliased_labels["fragment_types"], [98, 121, 255])
    np.testing.assert_array_equal(aliased_labels["fragment_numbers"], [1, 1, 255])
    pd.testing.assert_frame_equal(source, original)


def test_theoretical_candidates_are_not_truncated_by_top_k() -> None:
    precursor = pd.DataFrame(
        {"sequence": ["P" * 49 + "K"], "mods": [""], "mod_sites": [""], "charge": [2], "nAA": [50]}
    )
    result = annotate_fragments(precursor, [np.array([4756.5928], dtype=np.float32)])[0]

    np.testing.assert_array_equal(result["fragment_types"], [98])
    np.testing.assert_array_equal(result["fragment_charges"], [1])
    np.testing.assert_array_equal(result["fragment_numbers"], [49])


def test_annotations_reject_mismatched_rows(precursors: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="exactly one observed"):
        annotate_fragments(precursors, [])


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("nan"), float("inf")])
def test_annotations_reject_invalid_tolerance(precursors: pd.DataFrame, tolerance: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        annotate_fragments(precursors, [np.array([])] * len(precursors), mass_error_ppm=tolerance)
