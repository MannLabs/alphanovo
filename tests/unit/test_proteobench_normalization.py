"""Verify chemical equivalence and confidence preservation during normalization."""

import csv

import pytest

from experiments.proteobench.normalization import normalize_csv, normalize_row


@pytest.fixture
def prediction_row():
    return {
        "spectrum_id": "scan=275",
        "sequence": "Q[UNIMOD:28]HLDNVR",
        "score": "0.9876543210123456",
        "aa_scores": "[0.98, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96]",
    }


def test_terminal_rewrite_keeps_identity_and_shares_annotation_confidence(prediction_row):
    normalized, changed = normalize_row(prediction_row)
    assert changed
    assert normalized["sequence"] == "[UNIMOD:385]-QHLDNVR"
    assert normalized["aa_scores"] == "[0.98, 0.98, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96]"
    assert normalized["score"] == prediction_row["score"]
    assert normalized["spectrum_id"] == prediction_row["spectrum_id"]
    assert prediction_row["sequence"] == "Q[UNIMOD:28]HLDNVR"


@pytest.mark.parametrize(
    "sequence",
    ["AQ[UNIMOD:28]R", "E[UNIMOD:27]AR", "AE[UNIMOD:27]R", "[UNIMOD:1]-Q[UNIMOD:28]AR"],
)
def test_other_annotations_remain_exactly_unchanged(prediction_row, sequence):
    prediction_row["sequence"] = sequence
    normalized, changed = normalize_row(prediction_row)
    assert not changed
    assert normalized == prediction_row


def test_export_preserves_full_population_order_and_textual_scores(tmp_path, prediction_row):
    source, destination = tmp_path / "original.csv", tmp_path / "normalized.csv"
    unchanged = {**prediction_row, "spectrum_id": "scan=316", "sequence": "AQ[UNIMOD:28]R"}
    with source.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_row))
        writer.writeheader()
        writer.writerows([prediction_row, unchanged])
    receipt = normalize_csv(source, destination, expected_spectra=2)
    with destination.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["spectrum_id"] for row in rows] == ["scan=275", "scan=316"]
    assert [row["score"] for row in rows] == [prediction_row["score"], unchanged["score"]]
    assert rows[1] == unchanged
    assert receipt["spectra"] == 2
    assert receipt["normalized_spectra"] == receipt["unchanged_spectra"] == 1
    assert receipt["input_sha256"] != receipt["output_sha256"]
    with pytest.raises(FileExistsError):
        normalize_csv(source, destination, expected_spectra=2)
