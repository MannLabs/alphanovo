"""Tests for the calculations behind fitting and evaluating confidence heads."""

import numpy as np
import pytest
import torch

from alphanovo.model.confidence import ConfidenceHead
from alphanovo.tokenizers import Alphabet
from experiments.confidence_head.fit_confidence_head import (
    accepted_at_false_discovery_rate,
    calibration_error,
    evidence_batch,
)


def test_tied_psms_are_accepted_together() -> None:
    correct = np.array([True, True, False])
    ranking = np.array([0.9, 0.8, 0.8])

    # Breaking the tie in favour of the correct PSM would accept two.
    assert accepted_at_false_discovery_rate(correct, ranking, rate=0.1) == 1
    assert accepted_at_false_discovery_rate(correct, ranking, rate=0.4) == 3


@pytest.mark.parametrize(
    ("confidence", "n_correct", "expected"),
    [(0.8, 8, 0.0), (0.9, 5, 0.4)],
)
def test_calibration_error_is_the_gap_between_stated_and_observed(
    confidence: float, n_correct: int, expected: float
) -> None:
    correct = np.arange(10) < n_correct

    assert calibration_error(correct, np.full(10, confidence), n_bins=10) == pytest.approx(expected)


def test_evidence_batch_pads_candidates_of_different_length(alphabet: Alphabet) -> None:
    lengths = torch.tensor([3, 5, 2])
    n_tokens = int(lengths.sum())
    store = {
        "offsets": torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths, dim=0)]),
        "tokens": torch.arange(1, n_tokens + 1, dtype=torch.int16),
        "states": torch.arange(n_tokens, dtype=torch.float16).unsqueeze(-1).repeat(1, 4),
        "residue_features": torch.ones(n_tokens, 4),
        "residue_correct": torch.ones(n_tokens, dtype=torch.bool),
        "peptide_features": torch.arange(3, dtype=torch.float32).unsqueeze(-1).repeat(1, 6),
        "peptide_correct": torch.tensor([False, True, True]),
    }

    evidence, residue_correct, peptide_correct = evidence_batch(store, np.array([2, 0]), ConfidenceHead(2, alphabet))

    assert evidence.tokens.tolist() == [[9, 10, 0], [1, 2, 3]]
    assert evidence.states[:, :, 0].tolist() == [[8.0, 9.0, 0.0], [0.0, 1.0, 2.0]]
    assert residue_correct.tolist() == [[True, True, False], [True, True, True]]
    assert evidence.peptide_features[:, 0].tolist() == [2.0, 0.0]
    assert peptide_correct.tolist() == [True, False]
