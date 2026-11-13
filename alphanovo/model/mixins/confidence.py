"""Mixin that collects decoder evidence for candidate peptides and scores it with the confidence head."""

import torch

from alphanovo.dataset.types import BatchDict
from alphanovo.model.confidence import LOG_PROBABILITY_FLOOR, CandidateEvidence
from alphanovo.model.outputs import InferenceOutput
from alphanovo.tokenizers import DECODER_DIRECTIONS, aligned_values_to_canonical_order


class ConfidenceMixin:
    """Teacher-forced evidence for candidate peptides and their confidence.

    Notes
    -----
    The inheriting class must provide the following attributes:

    - alphabet : Alphabet
        Alphabet object with padding_idx and cls_idx.
    - decoders : torch.nn.ModuleDict
        Direction-specific decoders keyed by ``DECODER_DIRECTIONS``.
    - confidence_head : ConfidenceHead | None
        Heads applied by ``candidate_confidence``.
    - encode_inputs, _get_context, _tokens_for_direction, _compute_precursor_match_mask,
      _resolve_isolation_windows
        Inference helpers of the other mixins.
    """

    @torch.no_grad()
    def candidate_evidence(
        self,
        batch: BatchDict,
        candidates: torch.Tensor,
        scores: torch.Tensor,
    ) -> CandidateEvidence:
        """Pass candidates through both decoders with teacher forcing.

        Parameters
        ----------
        batch : BatchDict
            Spectra and precursors of ``B`` spectra.
        candidates : torch.Tensor
            Candidate token ids in N-to-C order starting with the CLS token,
            shape ``(B, N, L)``.
        scores : torch.Tensor
            Scores of the candidates, shape ``(B, N)``.

        Returns
        -------
        CandidateEvidence
            Evidence for the ``B * N`` candidates, spectrum by spectrum.
        """
        batch_size, n_candidates, length = candidates.shape
        tokens = candidates.reshape(batch_size * n_candidates, length)
        context = self._get_context(batch)
        encoder_outputs, encoder_attention_mask, encoder_mz = self.encode_inputs(
            batch["spectra"],
            precursors=batch["precursors"],
            context=context,
            peak_features=batch.get("peak_features"),
        )
        memory = encoder_outputs.last_hidden_state.repeat_interleave(n_candidates, dim=0)
        memory_padding_mask = encoder_attention_mask.repeat_interleave(n_candidates, dim=0)
        memory_mz = encoder_mz.repeat_interleave(n_candidates, dim=0)
        precursors = batch["precursors"].repeat_interleave(n_candidates, dim=0)
        if context is not None:
            context = context.repeat_interleave(n_candidates, dim=0)

        positions = torch.arange(length, device=tokens.device).expand(tokens.shape)
        states, log_probabilities, entropies = [], [], []
        for direction in DECODER_DIRECTIONS:
            direction_tokens = self._tokens_for_direction(tokens, direction)
            output = self.decoders[direction](
                direction_tokens,
                precursors,
                memory,
                memory_padding_mask,
                memory_mz,
                context=context,
                return_aux_cache=True,
            )
            # Position t of the decoder output predicts token t; the last position predicts beyond the input.
            log_probability = torch.log_softmax(output.logits[:, :length].float(), dim=-1)
            entropy = -(log_probability.exp() * log_probability).sum(dim=-1)
            token_log_probability = log_probability.gather(-1, direction_tokens.unsqueeze(-1)).squeeze(-1)
            canonical_position = aligned_values_to_canonical_order(
                positions, direction_tokens, direction, self.alphabet
            )
            hidden = output.aux.hidden_states[:, :length].float()
            states.append(hidden.gather(1, canonical_position.unsqueeze(-1).expand(-1, -1, hidden.size(-1))))
            log_probabilities.append(token_log_probability.gather(1, canonical_position))
            entropies.append(entropy.gather(1, canonical_position))

        # Every generated token is scored; the leading CLS token is the decoder's fixed start.
        scored = tokens != self.alphabet.padding_idx
        scored[:, 0] = False
        log_probabilities = [values.clamp_min(LOG_PROBABILITY_FLOOR) for values in log_probabilities]
        residue_features = torch.stack([*log_probabilities, *entropies], dim=-1) * scored.unsqueeze(-1)
        n_scored = scored.sum(dim=1).clamp_min(1)
        matches_precursor = self._compute_precursor_match_mask(
            candidates, batch["precursors"], self._resolve_isolation_windows(batch)
        ).reshape(-1)
        peptide_features = torch.stack(
            [
                # The score subtracts 1.0 from candidates outside the precursor bounds; the flag carries that instead.
                scores.reshape(-1).float() + (~matches_precursor).float(),
                matches_precursor.float(),
                *[(values * scored).sum(dim=1) / n_scored for values in log_probabilities],
                *[values.masked_fill(~scored, 0.0).amin(dim=1) for values in log_probabilities],
            ],
            dim=-1,
        )
        return CandidateEvidence(
            tokens=tokens,
            states=torch.cat(states, dim=-1),
            residue_features=residue_features,
            peptide_features=peptide_features,
        )

    def with_cls(self, candidates: torch.Tensor) -> torch.Tensor:
        """Return candidates starting with the CLS token, adding it where decoding left it out.

        Parameters
        ----------
        candidates : torch.Tensor
            Candidate token ids, shape ``(B, N, L)``.

        Returns
        -------
        torch.Tensor
            ``candidates`` itself or a copy with a leading CLS column.
        """
        if bool((candidates[..., 0] == self.alphabet.cls_idx).all()):
            return candidates
        cls = torch.full_like(candidates[..., :1], self.alphabet.cls_idx)
        return torch.cat([cls, candidates], dim=-1)

    @torch.no_grad()
    def candidate_confidence(self, batch: BatchDict, output: InferenceOutput) -> tuple[torch.Tensor, torch.Tensor]:
        """Confidence of the predictions of one inference step.

        Parameters
        ----------
        batch : BatchDict
            The batch the predictions were decoded from.
        output : InferenceOutput
            Predictions ``(B, L)`` with scores ``(B,)``, or ``(B, N, L)`` with
            scores ``(B, N)``.

        Returns
        -------
        peptide_confidence : torch.Tensor
            Probability that each prediction is correct, shaped like the scores.
        residue_confidence : torch.Tensor
            Probability that each predicted token is correct, shaped like the
            predictions; control tokens and padding hold 0.0.
        """
        prediction, scores = output.prediction, output.conf
        candidates = prediction if prediction.dim() == 3 else prediction.unsqueeze(1)
        with_cls = self.with_cls(candidates)
        evidence = self.candidate_evidence(batch, with_cls, scores.reshape(candidates.shape[:2]))
        # Mixed precision would quantise the confidence and tie many predictions at the confident end.
        with torch.autocast(device_type=evidence.states.device.type, enabled=False):
            residue_logits, peptide_logits = self.confidence_head(evidence)
        residue_confidence = residue_logits.sigmoid().masked_fill(
            ~self.confidence_head.residue_mask(evidence.tokens), 0.0
        )
        residue_confidence = residue_confidence[:, with_cls.size(-1) - candidates.size(-1) :]
        return peptide_logits.sigmoid().reshape(scores.shape), residue_confidence.reshape(prediction.shape)
