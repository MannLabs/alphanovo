"""Observation evidence joins must fail closed before reference screening."""

import numpy as np
import pytest

from alphanovo.tokenizers.tokenizers import Alphabet
from experiments.metaproteomics_explorations.figure5_screening import source_observation


@pytest.fixture
def source_evidence():
    alphabet = Alphabet()
    sequence = "PEPTIDEAA"
    row = {
        "peptide_prediction": str(alphabet.encode(sequence, "", "")),
        "modified_sequence": sequence,
        "sequence": sequence,
        "spec_idx": 42,
        "charge": 2,
        "precursor_mz": float(np.float32(500.123456)),
        "observation_id": "A:run2:4",
        "fold": "A",
        "run": "run2",
    }
    raw = {
        "scan": 42,
        "charge": 2,
        "precursor_mz": 500.123456,
        "peak_mz": np.array([100.0, 200.0]),
        "peak_intensity": np.array([5.0, 8.0]),
    }
    return alphabet, row, raw


@pytest.mark.parametrize("charge", [2, 5])
def test_raw_observation_keeps_owner_and_actual_peak_evidence(source_evidence, charge):
    alphabet, row, raw = source_evidence
    row["charge"] = raw["charge"] = charge
    observed = source_observation(row, raw, alphabet)
    assert (observed.observation_id, observed.fold, observed.run, observed.scan) == ("A:run2:4", "A", "run2", 42)
    assert observed.charge == charge
    assert observed.precursor_mz == raw["precursor_mz"]
    assert observed.peak_mz is raw["peak_mz"]
    assert observed.peak_intensity is raw["peak_intensity"]


@pytest.mark.parametrize(("field", "value"), [("scan", 43), ("charge", 3), ("precursor_mz", 500.625)])
def test_source_cannot_borrow_scan_charge_or_isotope_corrected_precursor(source_evidence, field, value):
    alphabet, row, raw = source_evidence
    raw[field] = value
    with pytest.raises(ValueError, match="mismatch"):
        source_observation(row, raw, alphabet)


def test_changed_prediction_vocabulary_is_not_chemical_ineligibility(source_evidence):
    alphabet, row, raw = source_evidence
    row["modified_sequence"] = "PEPTIDEAG"
    with pytest.raises(ValueError, match="vocabulary or modified form"):
        source_observation(row, raw, alphabet)


def test_saved_modification_names_override_stale_numeric_vocabulary(source_evidence):
    alphabet, row, raw = source_evidence
    row["sequence"] = "ASVHENDMHGK"
    row["modified_sequence"] = "ASVHEND[Oxidation@M]HGK"
    row["peptide_prediction"] = str(alphabet.encode("ASVHENDKHGK", "Benzyl@K", "8"))
    observed = source_observation(row, raw, alphabet)
    assert (observed.sequence, observed.mods, observed.mod_sites) == ("ASVHENDMHGK", "Oxidation@M", "8")
