"""Chemical reference regressions independent of checkpoint token encodings."""

import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.constants.aa import calc_AA_masses
from alphabase.constants.modification import MOD_DF, MOD_MASS, calc_modification_mass

from alphanovo.peptides import (
    format_sequence_with_mods,
    modification_metadata,
    parse_modified_sequence,
    reference_residue_masses,
)
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError
from alphanovo.utils.mass_metrics import mass_peptide_match
from alphanovo.utils.metrics import MassAUC, MassPrecisionRecall, MassPrecisionRecallBatched, MassRecallAtFDR


@pytest.mark.parametrize(
    ("annotation", "residue", "site", "unimod"),
    [
        ("Pyro-carbamidomethyl@C^Any_N-term", "C", 1, 26),
        ("Label:13C(6)15N(2)+Acetyl@K", "K", 2, 836),
        ("Label:13C(6)15N(2)+Dimethyl@K", "K", 2, 987),
        ("Label:13C(6)15N(2)+GG@K", "K", 2, 864),
        ("Label:13C(1)2H(3)+Oxidation@M", "M", 2, 885),
        ("Oxidation+NEM@C", "C", 2, 1390),
        ("Methyl+Deamidated@N", "N", 2, 528),
        ("Methyl+Deamidated@Q", "Q", 2, 528),
        ("Methyl+Acetyl:2H(3)@K", "K", 2, 768),
        ("Glu->pyro-Glu+Methyl@E^Any_N-term", "E", 1, 1826),
    ],
)
def test_combined_catalogue_annotations_roundtrip(annotation, residue, site, unimod):
    sequence = residue + "AA" if site == 1 else "A" + residue + "A"
    metadata = modification_metadata(annotation)
    assert metadata.unimod_id == unimod
    assert metadata.composition == MOD_DF.loc[annotation, "composition"]
    assert metadata.mass_shift == MOD_DF.loc[annotation, "mass"]
    formatted = format_sequence_with_mods(sequence, annotation, str(site))
    assert parse_modified_sequence(formatted) == (sequence, [annotation], [site], len(sequence))
    expected = calc_AA_masses(sequence) + calc_modification_mass(len(sequence), [annotation], [site])
    np.testing.assert_array_equal(reference_residue_masses(sequence, annotation, str(site)), expected)


@pytest.mark.parametrize(
    "split", ["Carbamidomethyl@C;Ammonia-loss@C^Any_N-term", "Carboxymethyl@C;Dehydrated@C^Any_N-term"]
)
def test_established_incremental_cyclization_routes_match_combined_product(split):
    sequence = "CHEGGQSYK"
    masses = reference_residue_masses(sequence, split, "1;1")
    combined = reference_residue_masses(sequence, "Pyro-carbamidomethyl@C^Any_N-term", "1")
    np.testing.assert_allclose(masses, combined, rtol=0, atol=1e-12)
    assert masses[0] == pytest.approx(143.00409957912, abs=1e-12)


def test_mus_musculus_overwrite_regression(alphabet):
    row = pd.read_csv("tests/test_data/conversion/mus_musculus_stacked.csv").iloc[0]
    assert row["source_row"] == 79
    assert row["sequence"] == "CHEGGQSYK"
    assert row["mod_sites"] == "1;1"
    names = row["mods"].split(";")
    assert names == ["Ammonia-loss@C^Any_N-term", "Carbamidomethyl@C"]
    independent = calc_AA_masses(row["sequence"]) + calc_modification_mass(len(row["sequence"]), names, [1, 1])
    np.testing.assert_array_equal(reference_residue_masses(row["sequence"], row["mods"], row["mod_sites"]), independent)
    assert independent[0] == pytest.approx(143.00409957912, abs=1e-12)
    with pytest.raises(UnsupportedPeptideEncodingError, match="Multiple residue annotations at site 1"):
        alphabet.encode(row["sequence"], row["mods"], row["mod_sites"])


@pytest.mark.parametrize(
    ("sequence", "mods", "sites", "normalized"),
    [
        ("CHEGGQSYK", "Carbamidomethyl@C;Ammonia-loss@C^Any_N-term", "1;1", [1, 1]),
        ("MPEPTIDE", "Acetyl@Any_N-term;Oxidation@M", "0;1", [0, 1]),
        ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term;Deamidated@Q", "0;1", [1, 1]),
        ("AMM", "Met->Hse@M^Any_C-term;Oxidation@M", "-1;3", [3, 3]),
        ("MPEPTIDE", "MassShift:+1.125@M;MassShift:-2.5@M", "1;1", [1, 1]),
    ],
)
def test_multiple_annotations_preserve_identities(sequence, mods, sites, normalized):
    label = format_sequence_with_mods(sequence, mods, sites)
    assert parse_modified_sequence(label) == (sequence, mods.split(";"), normalized, len(sequence))


def test_literal_reference_masses_do_not_modify_global_registry():
    names = set(MOD_MASS)
    actual = reference_residue_masses("MPEPTIDE", "MassShift:+1.125@Any_N-term;MassShift:-2.5@M", "0;1")
    expected = np.asarray(calc_AA_masses("MPEPTIDE"), dtype=np.float64).copy()
    expected[0] += 1.125 - 2.5
    np.testing.assert_array_equal(actual, expected)
    assert set(MOD_MASS) == names


@pytest.mark.parametrize("metric_type", [MassPrecisionRecall, MassPrecisionRecallBatched])
def test_chemical_denominators_include_abstentions_and_unresolved_predictions(alphabet, metric_type):
    truth = [[100.0, 110.0]] * 3
    preds = [[100.0, 110.0], [], [float("nan"), 110.0]]
    metric = metric_type(alphabet)
    if metric_type is MassPrecisionRecallBatched:
        metric.update_masses(preds, truth)
        result = metric.compute()
    else:
        result = metric.compute_masses(preds, truth, torch.ones(3))
    assert float(result["aa_prec"]) == pytest.approx(0.5)
    assert float(result["aa_recall"]) == pytest.approx(1 / 3)
    assert float(result["pep_precision"]) == pytest.approx(0.5)
    assert float(result["pep_recall"]) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("target", "prediction", "expected"),
    [
        ([100.0, 110.0], [100.0, 110.0], True),
        ([100.0, 110.0], [100.0625, 109.9375], True),
        ([100.0, 110.0], [101.0, 109.0], False),
        ([100.0, 110.0], [100.0, 110.0, 120.0], False),
        ([100.0, 110.0], [100.0, float("nan")], False),
        ([100.0, 110.0], [], False),
        ([], [100.0], False),
        ([], [], False),
    ],
)
def test_shared_peptide_matching_preserves_metric_correctness(alphabet, target, prediction, expected):
    assert mass_peptide_match(target, prediction) is expected
    metric = MassRecallAtFDR(alphabet)
    counts = metric.aa_pep_matching_masses([prediction], [target], conf=None, threshold=None)
    assert bool(counts[4]) is expected


@pytest.mark.parametrize(
    ("target", "prediction", "tolerances"),
    [
        ([100.0], [100.0625], {"ind_mass_threshold": 0.0625}),
        ([100.0, 100.0], [100.0625, 100.0625], {"cum_mass_threshold": 0.125}),
    ],
)
def test_shared_peptide_matching_keeps_exclusive_tolerance_boundaries(alphabet, target, prediction, tolerances):
    assert mass_peptide_match(target, prediction)
    assert not mass_peptide_match(target, prediction, **tolerances)
    metric = MassRecallAtFDR(alphabet, **tolerances)
    assert metric.aa_pep_matching_masses([prediction], [target], conf=None, threshold=None)[4] == 0


def test_fdr_recall_keeps_abstaining_references_in_denominator(alphabet):
    metric = MassRecallAtFDR(alphabet)
    result = metric.compute_masses([[100.0], [], [float("nan")]], [[100.0]] * 3, torch.tensor([0.9, 0.99, 0.1]))
    assert result["recall"] == pytest.approx(1 / 3)
    assert result["threshold"] == pytest.approx(0.9)
    assert MassAUC(alphabet).compute_masses([[], []], [[100.0], [100.0]], torch.ones(2)) == 0.0


def test_unknown_emitted_residue_keeps_its_precision_denominator(alphabet):
    pred = torch.tensor([[alphabet.cls_idx, alphabet.unk_idx, alphabet.eos_idx]])
    masses = alphabet.residue_mass_rows(pred)
    assert len(masses) == 1
    assert len(masses[0]) == 1
    assert np.isnan(masses[0][0])
    metric = MassPrecisionRecallBatched(alphabet)
    metric.update_masses(masses, [[100.0]])
    assert metric.n_pred_pep == 1
    assert metric.n_pred_aa == 1
    assert metric.compute()["pep_precision"] == 0


@pytest.mark.parametrize("metric_type", [MassPrecisionRecall, MassPrecisionRecallBatched])
def test_acetylated_token_metrics_count_residues_with_abstention(alphabet, test_data, metric_type):
    sequence = test_data["vhkphk"]["sequence"]
    acetylated = torch.tensor(alphabet.encode(sequence, "Acetyl@Any_N-term", "0"))
    abstention = torch.tensor([], dtype=torch.long)
    pred = alphabet.pad_to_length([acetylated, abstention], 30)
    other = test_data["rpisadsaimnpask"]
    truth = alphabet.pad_to_length([acetylated, other["expected_tokens"]], 30)
    masses = alphabet.residue_mass_rows(pred)
    unmodified = alphabet.residue_mass_rows(test_data["vhkphk"]["expected_tokens"].unsqueeze(0))[0]
    assert len(masses[0]) == len(sequence)
    assert masses[0][0] == pytest.approx(unmodified[0] + MOD_MASS["Acetyl@Any_N-term"], rel=0, abs=1e-12)
    assert masses[0][1:] == unmodified[1:]
    assert masses[1] == []
    metric = metric_type(alphabet)
    if metric_type is MassPrecisionRecallBatched:
        metric.update(pred, truth)
        result = metric.compute()
        assert metric.n_pred_aa == len(sequence)
        assert metric.n_targ_aa == len(sequence) + len(other["sequence"])
        assert metric.n_pred_pep == 1
        assert metric.n_targ_pep == 2
    else:
        result = metric.compute_unbatched(pred, truth, conf=torch.ones(2))
    expected = {
        "aa_prec": 1.0,
        "aa_recall": len(sequence) / (len(sequence) + len(other["sequence"])),
        "pep_precision": 1.0,
        "pep_recall": 0.5,
    }
    assert {key: float(value) for key, value in result.items()} == pytest.approx(expected)
