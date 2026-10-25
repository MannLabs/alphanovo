import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
from alphabase.peptide.precursor import update_precursor_mz

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.massive_annotations import _theoretical_fragments
from scripts.preprocessing.prepare_massive import normalize_terminal_sites
from scripts.preprocessing.verify_training_arrow import _normalized, _validate_spectrum_identity


@pytest.fixture
def legacy_terminal_table() -> pa.Table:
    return pa.table(
        {
            "sequence": ["QYTSFHFASLEDVQAK", "EPEPTIDE", "PEPM", "PEPTIDE"],
            "mods": [
                "Gln->pyro-Glu@Q^Any_N-term",
                "Glu->pyro-Glu@E^Any_N-term",
                "Met->Hse@M^Any_C-term",
                "Acetyl@Any_N-term",
            ],
            "mod_sites": ["0", "0", "-1", "0"],
            "charge": [3, 2, 2, 2],
            "nAA": [16, 8, 4, 7],
        }
    )


def test_terminal_sites_preserve_chemical_masses_and_fragments(legacy_terminal_table: pa.Table) -> None:
    migrated = normalize_terminal_sites(legacy_terminal_table)
    original_precursor = legacy_terminal_table.to_pandas()
    migrated_precursor = migrated.to_pandas()
    update_precursor_mz(original_precursor)
    update_precursor_mz(migrated_precursor)
    original_working, original_fragments = _theoretical_fragments(original_precursor)
    migrated_working, migrated_fragments = _theoretical_fragments(migrated_precursor)

    assert migrated["mod_sites"].to_pylist() == ["1", "1", "4", "0"]
    assert migrated["source_mod_sites"].equals(legacy_terminal_table["mod_sites"])
    assert legacy_terminal_table["mod_sites"].to_pylist() == ["0", "0", "-1", "0"]
    np.testing.assert_array_equal(original_precursor["precursor_mz"], migrated_precursor["precursor_mz"])
    pd.testing.assert_frame_equal(original_fragments, migrated_fragments)
    np.testing.assert_array_equal(original_working["flat_frag_start_idx"], migrated_working["flat_frag_start_idx"])


def test_migrated_pyro_targets_agree_with_source_precursor_mass(legacy_terminal_table: pa.Table) -> None:
    alphabet = Alphabet()
    source = legacy_terminal_table.slice(0, 1).to_pylist()[0]
    migrated = normalize_terminal_sites(legacy_terminal_table.slice(0, 1)).to_pylist()[0]
    source_observed_mz = 618.626586914063
    old_mz = alphabet.get_sequence_mass(alphabet.encode(source["sequence"], source["mods"], source["mod_sites"]), 3)
    migrated_mz = alphabet.get_sequence_mass(
        alphabet.encode(migrated["sequence"], migrated["mods"], migrated["mod_sites"]), 3
    )

    assert abs((migrated_mz - source_observed_mz) / source_observed_mz * 1e6) < 10
    assert abs((old_mz - migrated_mz) * 3 - alphabet.masses["Q"]) < 0.001
    assert (
        alphabet.decode(
            torch.tensor(alphabet.encode(migrated["sequence"], migrated["mods"], migrated["mod_sites"])),
            remove_modifications=True,
        )
        == migrated["sequence"]
    )


@pytest.mark.parametrize(
    ("sequence", "mods", "sites"),
    [
        ("APEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "0"),
        ("PEPA", "Met->Hse@M^Any_C-term", "-1"),
        ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "0;2"),
    ],
)
def test_terminal_migration_rejects_invalid_chemistry(sequence: str, mods: str, sites: str) -> None:
    table = pa.table({"sequence": [sequence], "mods": [mods], "mod_sites": [sites]})
    with pytest.raises(ValueError, match="mismatch"):
        normalize_terminal_sites(table)


def test_terminal_migration_retains_unmodified_rows_and_rejects_repeated_migration() -> None:
    table = pa.table({"sequence": ["PEPTIDE"], "mods": [""], "mod_sites": [""]})
    migrated = normalize_terminal_sites(table)

    assert migrated["mod_sites"].to_pylist() == [""]
    assert migrated["source_mod_sites"].to_pylist() == [""]
    with pytest.raises(ValueError, match="must run once"):
        normalize_terminal_sites(migrated)


def test_verifier_normalization_matches_holdout_whitespace_case_and_isoleucine() -> None:
    assert _normalized(pa.array([" \tqLr\n", "LIL"])).to_pylist() == ["QIR", "III"]


def test_spectrum_id_validation_preserves_encoded_source_identity() -> None:
    valid = pa.table(
        {
            "spec_idx": [(5 << 32) + 2, (5 << 32) + 4],
            "source_row_idx": [2, 4],
            "source_file": ["source.hdf", "source.hdf"],
        }
    ).to_batches()[0]
    _validate_spectrum_identity(valid)
    duplicate = pa.table({"spec_idx": [1, 1]}).to_batches()[0]
    with pytest.raises(ValueError, match="Duplicate"):
        _validate_spectrum_identity(duplicate)
    conflicting = pa.table(
        {"spec_idx": [(5 << 32) + 2], "source_row_idx": [3], "source_file": ["source.hdf"]}
    ).to_batches()[0]
    with pytest.raises(ValueError, match="encoded source row"):
        _validate_spectrum_identity(conflicting)
