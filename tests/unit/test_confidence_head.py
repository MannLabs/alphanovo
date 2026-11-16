"""Tests for the confidence heads on the decoder states."""

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.confidence import LOG_PROBABILITY_FLOOR, RESIDUE_FEATURE_NAMES, candidate_labels
from alphanovo.tokenizers import DECODER_DIRECTIONS, Alphabet


@pytest.fixture
def confidence_model(tiny_model_kwargs: dict) -> AlphaNovo:
    model = AlphaNovo(**{**tiny_model_kwargs, "n_beams": 3, "num_return_sequences": 2, "confidence_head": True}).eval()
    model.precursor_match_mode = "ppm"
    return model


def encode(alphabet: Alphabet, sequence: str) -> list[int]:
    return [alphabet.cls_idx, *alphabet.encode(sequence, "", ""), alphabet.eos_idx]


@pytest.mark.parametrize("direction", DECODER_DIRECTIONS)
def test_evidence_log_probabilities_match_greedy_token_scores(
    confidence_model: AlphaNovo, create_test_batch, direction: str
) -> None:
    """The teacher-forced pass reports for every token the probability its own decoder generated it with."""
    batch = create_test_batch(batch_size=3, n_peaks=60)
    batch["gt_tokens"] = None
    output = confidence_model._directional_inference_step(batch, prediction_method="greedy")[direction]

    candidates = confidence_model.with_cls(output.prediction.unsqueeze(1))
    evidence = confidence_model.candidate_evidence(batch, candidates, output.conf.unsqueeze(1))

    generated = output.prediction != confidence_model.alphabet.padding_idx
    feature = RESIDUE_FEATURE_NAMES.index(f"{direction}_log_probability")
    expected = output.token_scores[generated].log().clamp_min(LOG_PROBABILITY_FLOOR)
    torch.testing.assert_close(evidence.residue_features[:, 1:, feature][generated], expected, atol=1e-4, rtol=0.0)


def test_predict_step_returns_confidence_for_residues_only(confidence_model: AlphaNovo, create_test_batch) -> None:
    confidence_model.prediction_method = "constrained"
    batch = create_test_batch(batch_size=2, n_peaks=60)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = confidence_model.predict_step(batch)

    assert output.peptide_confidence.dtype == torch.float32
    assert output.peptide_confidence.shape == output.conf.shape
    assert output.residue_confidence.shape == output.prediction.shape
    residues = confidence_model.confidence_head.residue_mask(output.prediction)
    assert bool((output.residue_confidence[residues] > 0).all())
    assert bool((output.residue_confidence[~residues] == 0).all())


def test_confidence_loss_reaches_only_the_head(confidence_model: AlphaNovo, create_test_batch) -> None:
    batch = create_test_batch(batch_size=2, n_peaks=60)
    batch["gt_tokens"] = None
    output = confidence_model.inference_step(batch, prediction_method="greedy")
    evidence = confidence_model.candidate_evidence(
        batch, confidence_model.with_cls(output.prediction.unsqueeze(1)), output.conf.unsqueeze(1)
    )

    residue_logits, peptide_logits = confidence_model.confidence_head(evidence)
    (residue_logits.sum() + peptide_logits.sum()).backward()

    with_gradient = {
        name.split(".")[0] for name, parameter in confidence_model.named_parameters() if parameter.grad is not None
    }
    assert with_gradient == {"confidence_head"}


@pytest.mark.parametrize(
    ("target", "candidate", "residue_correct", "peptide_correct"),
    [
        ("ACDEFK", "ACDEFK", [True] * 6, True),
        # Leucine and isoleucine have the same mass.
        ("ACDEIK", "ACDELK", [True] * 6, True),
        # A swapped pair shifts the cumulative mass at the first residue and has the wrong residue at the second.
        ("ACDEFK", "CADEFK", [False, False, True, True, True, True], False),
        ("ACDEFK", "ACDEF", [True] * 5, False),
        # Lysine is within the Novor mass tolerance of glutamine but is another residue.
        ("ACDEQK", "ACDEKK", [True, True, True, True, False, True], False),
    ],
)
def test_candidate_labels(
    alphabet: Alphabet, target: str, candidate: str, residue_correct: list[bool], *, peptide_correct: bool
) -> None:
    candidates = torch.tensor([[*encode(alphabet, candidate), alphabet.padding_idx]])
    targets = torch.tensor([encode(alphabet, target)])

    residues, peptides = candidate_labels(alphabet, candidates, targets)

    assert residues[0, 1 : 1 + len(candidate)].tolist() == residue_correct
    assert not residues[0, 0]
    assert not residues[0, 1 + len(candidate) :].any()
    assert peptides.tolist() == [peptide_correct]


def test_unfitted_peptide_logit_ranks_like_the_score(confidence_model: AlphaNovo, create_test_batch) -> None:
    """With the correction zeroed, the peptide logit orders candidates as the score does."""
    batch = create_test_batch(batch_size=3, n_peaks=60)
    batch["gt_tokens"] = None
    output = confidence_model.inference_step(batch, prediction_method="constrained")
    evidence = confidence_model.candidate_evidence(batch, confidence_model.with_cls(output.prediction), output.conf)
    torch.nn.init.zeros_(confidence_model.confidence_head.peptide_head[-1].weight)
    torch.nn.init.zeros_(confidence_model.confidence_head.peptide_head[-1].bias)

    _, peptide_logits = confidence_model.confidence_head(evidence)

    score = evidence.peptide_features[:, 0]
    assert torch.equal(peptide_logits.argsort(stable=True), score.argsort(stable=True))
