import math

import pandas as pd
import pytest

from experiments.ablations.isolation_window.direct_monoisotopic import join_rows, parse_trailer


@pytest.mark.parametrize(
    ("text", "present", "status", "fallback"),
    [
        ("", False, "missing", False),
        (" ", True, "empty", False),
        ("0", True, "nonpositive", True),
        ("-1", True, "nonpositive", True),
        ("NaN", True, "nonfinite", False),
        ("unavailable", True, "unparseable", False),
    ],
)
def test_undefined_monoisotopic_mass_is_never_replaced(text, present, status, fallback):
    row = parse_trailer(text, present=present)
    assert math.isnan(row["raw_monoisotopic_mz"])
    assert not row["raw_monoisotopic_mz_valid"]
    assert row["raw_monoisotopic_status"] == status
    assert row["legacy_helper_would_fallback"] == fallback


def test_trailer_mass_is_parsed_without_correction():
    row = parse_trailer(" 498.123400 ", present=True)
    assert row["raw_monoisotopic_mz"] == 498.1234
    assert row["raw_monoisotopic_mz_valid"]
    assert not row["legacy_helper_would_fallback"]


def test_many_label_rows_keep_order_when_one_acquisition_has_no_monoisotopic_mass():
    key = {"dataset": "species", "metadata_project_name": "project", "normalized_raw_name": "run", "source_spec_idx": 6}
    original = pd.DataFrame(
        [
            {
                **key,
                "spec_idx": index,
                "raw_rt": 2.0,
                "raw_recorded_centre": 500.0,
                "raw_scan_number": 7,
                "isolation_window_target_mz": 500.0,
                "raw_monoisotopic_mz": 500.0,
            }
            for index in (99, 2)
        ]
    )
    raw = pd.DataFrame(
        [
            {
                **key,
                "raw_scan_number": 7,
                "direct_raw_rt": 2.0,
                "direct_raw_centre": 500.0,
                "raw_trailer_monoisotopic_present": True,
                "raw_trailer_monoisotopic_value": "0",
            }
        ]
    )
    result = join_rows(original, raw)
    assert result.spec_idx.tolist() == [99, 2]
    assert result.raw_monoisotopic_mz.isna().all()
    assert result.legacy_helper_monoisotopic_mz.tolist() == [500.0, 500.0]
    assert result.raw_monoisotopic_offset_th.isna().all()
    assert result.legacy_helper_would_fallback.all()
