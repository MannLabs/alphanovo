"""Terminal modification parsing preserves peptide chemistry and residue counts."""

import pytest

from alphanovo.constants import MODIFICATIONS
from alphanovo.utils.converters.modification_parser import Modification, ModificationConfig, ModificationParser


@pytest.mark.parametrize(
    ("sequence", "residues", "modification"),
    [
        ("-17.027QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
        ("[-17.027]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
        ("[Gln->pyro-Glu]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
        ("[Ammonia-loss]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
        ("Q[-17.027]PEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
        ("-18.011EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
        ("[-18.011]-EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
        ("E[Glu->pyro-Glu]PEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
    ],
)
def test_pyro_glu_replaces_first_residue(sequence, residues, modification, alphabet):
    parsed = ModificationParser.parse_modifications(sequence)
    assert parsed == (residues, [modification], [1], len(residues))
    tokens = alphabet.tokenize(parsed[0], ";".join(parsed[1]), ";".join(map(str, parsed[2])))
    assert tokens == [f"[{modification}]", *residues[1:]]
    assert len(tokens) == len(residues)
    expected_mass = alphabet.masses[residues[0]] + MODIFICATIONS[f"[{modification}]"]
    assert alphabet.masses[tokens[0]] == pytest.approx(expected_mass, abs=1e-4)


@pytest.mark.parametrize("sequence", ["PEPTM-29.993", "PEPTM[-29.993]", "PEPTM[Met->Hse]"])
def test_residue_specific_cterm_modification_occupies_last_residue(sequence):
    assert ModificationParser.parse_modifications(sequence) == ("PEPTM", ["Met->Hse@M^Any_C-term"], [5], 5)


@pytest.mark.parametrize(
    "sequence",
    [
        "A[-17.027]PEPTIDE",
        "AQ[-17.027]PEPTIDE",
        "AQ[Gln->pyro-Glu]PEPTIDE",
        "[Gln->pyro-Glu]-EPEPTIDE",
        "[Glu->pyro-Glu]-QPEPTIDE",
        "AM-29.993A",
        "AM[-29.993]A",
        "AM[Met->Hse]A",
        "[-145.085]-QPEPTIDE",
        "-147.053EPEPTIDE",
    ],
)
def test_wrong_residues_termini_and_malformed_deltas_are_rejected(sequence):
    with pytest.raises(ValueError, match="Unknown"):
        ModificationParser.parse_modifications(sequence)


def test_closest_mass_wins_after_residue_and_position_filtering(monkeypatch):
    candidates = (
        Modification("K", 42.019, "Farther@K", position=1),
        Modification("M", 42.011, "WrongResidue@M"),
        Modification("K", 42.011, "WrongPosition@K", position=2),
        Modification("K", 42.012, "Closest@K"),
    )
    monkeypatch.setattr(ModificationConfig, "ALLOWED_MODIFICATIONS", candidates)
    assert ModificationParser.get_modification_name("K", 42.011, 1) == "Closest@K"
    monkeypatch.setattr(ModificationConfig, "ALLOWED_MODIFICATIONS", candidates[::-1])
    assert ModificationParser.get_modification_name("K", 42.011, 1) == "Closest@K"


@pytest.mark.parametrize("sequence", ["+42.011KPEPTIDE", "[+42.011]-KPEPTIDE", "[Acetyl]-KPEPTIDE"])
def test_independent_nterm_delta_remains_at_site_zero(sequence):
    assert ModificationParser.parse_modifications(sequence) == ("KPEPTIDE", ["Acetyl@Any_N-term"], [0], 8)
    assert ModificationParser.parse_modifications("K[+42.011]PEPTIDE") == ("KPEPTIDE", ["Acetyl@K"], [1], 8)
