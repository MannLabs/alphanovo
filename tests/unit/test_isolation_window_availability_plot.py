import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments.ablations.isolation_window import availability_plot as plot


@pytest.fixture
def direct_audit(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "dataset": species,
                "spec_idx": index,
                "raw_monoisotopic_mz": 500.0 if index == 1 else np.nan,
                "raw_monoisotopic_mz_valid": index == 1,
            }
            for species in plot.COHORTS
            for index in (1, 2)
        ]
    )
    source = tmp_path / "offsets.csv"
    frame.to_csv(source, index=False)
    audit = {
        "status": "verified",
        "rows": len(frame),
        "valid_rows": len(plot.COHORTS),
        "undefined_rows": len(plot.COHORTS),
        "species": {species: {"rows": 2, "valid_rows": 1} for species in plot.COHORTS},
        "offsets": {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
    }
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit))
    return path, source, frame, audit


def test_availability_uses_all_original_rows(direct_audit):
    path, _, frame, _ = direct_audit
    counts, _ = plot.audited_counts(path)
    assert counts.n_spectra.sum() == len(frame)
    assert counts.valid.eq(1).all()
    assert counts.unavailable.eq(1).all()
    assert counts.dataset.tolist() == list(plot.COHORTS)


def test_changed_measurements_and_substituted_missing_mass_are_rejected(direct_audit):
    path, source, frame, audit = direct_audit
    frame.loc[~frame.raw_monoisotopic_mz_valid, "raw_monoisotopic_mz"] = 500.0
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="measurements changed"):
        plot.audited_counts(path)
    audit["offsets"]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="Validity flags disagree"):
        plot.audited_counts(path)


def test_zero_counts_have_labels_without_fabricated_bar_width():
    counts = pd.DataFrame(
        [
            {"dataset": species, "n_spectra": total, "valid": valid, "unavailable": total - valid}
            for species, total, valid in [("Monodelphis_domestica", 2, 2), ("N_crassa", 3, 0)]
        ]
    )
    fig, ax = plot.draw_counts(counts)
    try:
        assert [patch.get_width() for patch in ax.patches] == [100, 0, 0, 100]
        labels = {text.get_gid(): text.get_text() for text in ax.texts}
        assert labels == {
            "count-Monodelphis_domestica-valid": "2",
            "count-Monodelphis_domestica-unavailable": "0",
            "count-N_crassa-valid": "0",
            "count-N_crassa-unavailable": "3",
        }
        assert ax.get_xlabel() == "Fraction of all source spectra (%)"
    finally:
        plt.close(fig)


def test_existing_output_is_untouched(direct_audit, tmp_path):
    destination = tmp_path / "existing"
    destination.mkdir()
    prior = destination / "availability_counts.csv"
    prior.write_text("preserved")
    with pytest.raises(FileExistsError, match="must be fresh"):
        plot.render(direct_audit[0], destination)
    assert prior.read_text() == "preserved"
    assert list(destination.iterdir()) == [prior]
