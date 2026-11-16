"""Confidence heads that read the frozen decoders.

A candidate peptide is passed once through both direction-specific decoders with
teacher forcing. For every token this gives the hidden state from which each decoder
predicted it, the probability each decoder assigned to it and the entropy of each
decoder's prediction (:class:`CandidateEvidence`). :class:`ConfidenceHead` maps this
evidence to two outputs: the probability that each residue is correct and the
probability that the whole peptide is correct.

The peptide logit starts from the score on a log-odds scale
(:func:`log_odds_scale`), so an unfitted head ranks peptides as the score does and
fitting learns a correction to it. The scale stretches scores near 1, where most
accepted predictions lie and a linear layer could not tell them apart.

The decoder states enter the heads detached, so training the heads leaves the encoder
and decoders unchanged. The heads are trained on the model's own predictions for
peptides it has not seen. A candidate is labelled correct when it equals the reference
residue for residue (:func:`candidate_labels`); residues that only agree within the
Novor mass tolerance, such as K for Q, count as wrong.

Limits: the confidence describes a candidate given the spectrum and the model that
produced it. It is calibrated only for data that resembles the labelled predictions
the heads were fitted on.
"""

from dataclasses import dataclass

import torch
from torch import nn

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import novor_matched_residues

RESIDUE_FEATURE_NAMES = (
    "n_to_c_log_probability",
    "c_to_n_log_probability",
    "n_to_c_entropy",
    "c_to_n_entropy",
)
PEPTIDE_FEATURE_NAMES = (
    "score_without_precursor_penalty",
    "matches_precursor",
    "n_to_c_mean_log_probability",
    "c_to_n_mean_log_probability",
    "n_to_c_min_log_probability",
    "c_to_n_min_log_probability",
)
# Token log-probabilities below this carry no further information for the heads and would dominate the feature scale.
LOG_PROBABILITY_FLOOR = -10.0
# The score and the weakest token probability, appended to the peptide features on the log-odds scale.
ODDS_FEATURE_COUNT = 2
# Smallest -log probability the log-odds scale tells apart: below it float32 log-probabilities are rounding noise.
IMPROBABILITY_FLOOR = 1e-5
SCORE_FLOOR = 1e-30


def log_odds_scale(log_probability: torch.Tensor) -> torch.Tensor:
    """Stretch a log-probability where it nears zero.

    Parameters
    ----------
    log_probability : torch.Tensor
        Log-probabilities, at most zero.

    Returns
    -------
    torch.Tensor
        ``-log(-log p)``, which rises by the same amount for every tenfold drop of ``1 - p``.
    """
    return -torch.log((-log_probability).clamp_min(IMPROBABILITY_FLOOR))


@dataclass
class CandidateEvidence:
    """What both decoders report about candidate peptides.

    All tensors hold one row per candidate. Token positions follow ``tokens``:
    the CLS token, the residues in N-to-C order, the EOS token, then padding.

    Attributes
    ----------
    tokens : torch.Tensor
        Candidate token ids, shape ``(C, L)``.
    states : torch.Tensor
        Decoder hidden states that predicted each token, the N-to-C decoder's
        followed by the C-to-N decoder's, shape ``(C, L, 2 * D)``.
    residue_features : torch.Tensor
        Per-token features named in ``RESIDUE_FEATURE_NAMES``, shape ``(C, L, 4)``.
    peptide_features : torch.Tensor
        Per-candidate features named in ``PEPTIDE_FEATURE_NAMES``, shape ``(C, 6)``.
    """

    tokens: torch.Tensor
    states: torch.Tensor
    residue_features: torch.Tensor
    peptide_features: torch.Tensor


class ConfidenceHead(nn.Module):
    """Residue and peptide correctness heads on detached decoder states.

    Parameters
    ----------
    dim_model : int
        Width of the decoder hidden states.
    alphabet : Alphabet
        Peptide alphabet; its control tokens delimit the residues.
    """

    def __init__(self, dim_model: int, alphabet: Alphabet) -> None:
        super().__init__()
        self.padding_idx = alphabet.padding_idx
        self.cls_idx = alphabet.cls_idx
        self.eos_idx = alphabet.eos_idx
        n_peptide_features = len(PEPTIDE_FEATURE_NAMES) + ODDS_FEATURE_COUNT
        self.score_feature = PEPTIDE_FEATURE_NAMES.index("score_without_precursor_penalty")
        self.min_log_probability_features = [
            index for index, name in enumerate(PEPTIDE_FEATURE_NAMES) if name.endswith("min_log_probability")
        ]
        self.odds_weight = nn.Parameter(torch.ones(()))
        self.state_norm = nn.LayerNorm(2 * dim_model)
        self.state_projection = nn.Linear(2 * dim_model, dim_model)
        self.token_embedding = nn.Embedding(alphabet.vocab_size, dim_model)
        self.residue_feature_projection = nn.Linear(len(RESIDUE_FEATURE_NAMES), dim_model)
        self.peptide_feature_projection = nn.Linear(n_peptide_features, dim_model)
        self.residue_head = nn.Sequential(nn.Linear(dim_model, dim_model), nn.GELU(), nn.Linear(dim_model, 1))
        self.peptide_head = nn.Sequential(
            nn.Linear(2 * dim_model + n_peptide_features, dim_model), nn.GELU(), nn.Linear(dim_model, 1)
        )

    def residue_mask(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mark the positions that hold residues or terminal modifications.

        Parameters
        ----------
        tokens : torch.Tensor
            Candidate token ids, shape ``(C, L)``.

        Returns
        -------
        torch.Tensor
            Boolean mask, shape ``(C, L)``.
        """
        return (tokens != self.padding_idx) & (tokens != self.cls_idx) & (tokens != self.eos_idx)

    def forward(self, evidence: CandidateEvidence) -> tuple[torch.Tensor, torch.Tensor]:
        """Score candidates from their evidence.

        Parameters
        ----------
        evidence : CandidateEvidence
            Evidence for ``C`` candidates of up to ``L`` tokens.

        Returns
        -------
        residue_logits : torch.Tensor
            Correctness logit of every token position, shape ``(C, L)``. Only
            positions inside :meth:`residue_mask` are meaningful.
        peptide_logits : torch.Tensor
            Correctness logit of every candidate, shape ``(C,)``.
        """
        tokens = evidence.tokens
        peptide_features = evidence.peptide_features.float()
        score_odds = log_odds_scale(peptide_features[:, self.score_feature].clamp_min(SCORE_FLOOR).log())
        weakest_odds = log_odds_scale(peptide_features[:, self.min_log_probability_features].amin(dim=1))
        peptide_features = torch.cat([peptide_features, score_odds.unsqueeze(1), weakest_odds.unsqueeze(1)], dim=1)
        hidden = (
            self.state_projection(self.state_norm(evidence.states.detach().float()))
            + self.token_embedding(tokens)
            + self.residue_feature_projection(evidence.residue_features.float())
            + self.peptide_feature_projection(peptide_features).unsqueeze(1)
        )
        residues = self.residue_mask(tokens).unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * residues).sum(dim=1) / residues.sum(dim=1).clamp_min(1.0)
        # The position after the last residue: both decoders have read the whole peptide there.
        final_position = (tokens != self.padding_idx).sum(dim=1).clamp_min(1) - 1
        final = hidden[torch.arange(hidden.size(0), device=hidden.device), final_position]
        summary = torch.cat([pooled, final, peptide_features], dim=1)
        peptide_logits = self.peptide_head(summary).squeeze(-1) + self.odds_weight * score_odds
        return self.residue_head(hidden).squeeze(-1), peptide_logits


def candidate_labels(
    alphabet: Alphabet,
    candidates: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Label candidates against their reference peptides, residue for residue.

    Residues are aligned by cumulative mass as in the Novor matching rule. An aligned
    residue is correct when it is the reference's residue or a token of identical mass,
    such as leucine for isoleucine.

    Parameters
    ----------
    alphabet : Alphabet
        Peptide alphabet providing token masses.
    candidates : torch.Tensor
        Candidate token ids in N-to-C order, shape ``(C, L)``.
    targets : torch.Tensor
        Reference token ids in N-to-C order, one row per candidate, shape ``(C, T)``.

    Returns
    -------
    residue_correct : torch.Tensor
        Whether each candidate token equals the reference's, shape ``(C, L)``;
        control tokens and padding are False.
    peptide_correct : torch.Tensor
        Whether every residue is correct and both peptides have the same number of
        residues, shape ``(C,)``.
    """
    special = alphabet.special_indices
    residue_correct = torch.zeros(candidates.shape, dtype=torch.bool)
    peptide_correct = torch.zeros(candidates.size(0), dtype=torch.bool)
    for row, (candidate, target) in enumerate(zip(candidates.tolist(), targets.tolist(), strict=True)):
        positions = [position for position, token in enumerate(candidate) if token not in special]
        candidate_masses = [alphabet.idx_to_mass[candidate[position]] for position in positions]
        target_masses = [alphabet.idx_to_mass[token] for token in target if token not in special]
        matched = novor_matched_residues(
            target_masses, candidate_masses, ind_mass_threshold=Alphabet.MASS_EQUIVALENCE_TOLERANCE_DA
        )
        residue_correct[row, positions] = torch.from_numpy(matched)
        peptide_correct[row] = (
            len(candidate_masses) == len(target_masses) and len(target_masses) > 0 and bool(matched.all())
        )
    return residue_correct, peptide_correct
