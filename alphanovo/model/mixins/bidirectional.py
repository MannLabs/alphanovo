"""Mixin implementing directional decoding and candidate fusion."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch

from alphanovo.dataset.types import BatchDict
from alphanovo.model.outputs import InferenceOutput
from alphanovo.tokenizers import (
    DECODER_DIRECTIONS,
    DecodeDirection,
    reverse_peptide_token_tensors,
    validate_decode_direction,
)

_CHECKPOINT_DECODER_DIRECTIONS_KEY = "alphanovo_decoder_directions"


class BidirectionalDecodingMixin:
    """Directional inference, fusion, diagnostics, and checkpoint metadata.

    Must precede ``lightning.pytorch.LightningModule`` in the inheriting class's
    base list so that ``on_save_checkpoint`` overrides Lightning's no-op hook.

    Notes
    -----
    The inheriting class must provide the following attributes:

    - alphabet : Alphabet
        Alphabet object with padding and reversal support.
    - encoder : SpectrumEncoder
        Shared spectrum encoder.
    - decoders : torch.nn.ModuleDict
        Direction-specific decoders keyed by ``decoder_directions``.
    - decoder_directions : tuple[DecodeDirection, ...]
        Configured subset of ``DECODER_DIRECTIONS`` in canonical order.
    - inference_decoder_directions : tuple[DecodeDirection, ...]
        Transient selection for inference and prediction; leaves training intact.
    - num_return_sequences : int
        Number of fused sequences returned per spectrum for beam decoding,
        at most the configured decoder count times the per-direction beam count.
    - gradient_cosine_interval : int | None
        Optimizer-step interval for the gradient-cosine diagnostic.
    - _last_gradient_cosine_step : int | None
        Deduplication marker for the diagnostic.
    - encode_inputs, _get_context, _autoregressive_greedy_decode, _constrained_generation
        Inference helpers (see ``InferenceHelpersMixin``).
    - global_step, log
        Provided by ``LightningModule``.
    """

    def _tokens_for_direction(self, canonical_tokens: torch.Tensor, direction: DecodeDirection) -> torch.Tensor:
        """Convert canonical training targets to one decoder's model order."""
        if direction == "n_to_c":
            return canonical_tokens
        return reverse_peptide_token_tensors(canonical_tokens, self.alphabet)

    def _resolve_decoder_directions(self, directions: Sequence[DecodeDirection] | None) -> tuple[DecodeDirection, ...]:
        """Validate a decoder selection and order it canonically for stable fusion."""
        if directions is None:
            return self.decoder_directions
        invalid_type = isinstance(directions, str) or not isinstance(directions, Sequence)
        if invalid_type:
            raise TypeError("Inference decoder directions must be a sequence or None.")
        invalid_selection = (
            not directions
            or any(direction not in DECODER_DIRECTIONS for direction in directions)
            or len(set(directions)) != len(directions)
        )
        if invalid_selection:
            raise ValueError(
                f"Inference decoder directions must be a nonempty, unique subset of {DECODER_DIRECTIONS!r}."
            )
        unavailable = tuple(direction for direction in directions if direction not in self.decoder_directions)
        if unavailable:
            raise ValueError(
                f"Inference decoder directions {unavailable!r} are unavailable in checkpoint "
                f"decoder_directions={self.decoder_directions!r}."
            )
        return tuple(direction for direction in DECODER_DIRECTIONS if direction in directions)

    def set_inference_decoder_directions(self, directions: Sequence[DecodeDirection] | None) -> None:
        """Select checkpoint decoders for inference without changing its architecture.

        Parameters
        ----------
        directions : sequence of {"n_to_c", "c_to_n"} | None
            Unique, nonempty selection of trained decoders, or None for all.

        Raises
        ------
        TypeError
            If directions are neither a non-string sequence nor None.
        ValueError
            If directions are invalid, absent from the checkpoint, or cannot
            provide the requested number of returned beam candidates.
        """
        resolved = self._resolve_decoder_directions(directions)
        candidate_count = len(resolved) * self.generation_config.num_beams
        if self.num_return_sequences > candidate_count:
            raise ValueError(
                f"num_return_sequences={self.num_return_sequences} exceeds the fused candidate pool of "
                f"{candidate_count} sequences from inference decoder directions {resolved!r}."
            )
        self.inference_decoder_directions = resolved

    def _directional_inference_step(
        self,
        batch: BatchDict,
        *,
        prediction_method: Literal["greedy", "constrained"],
        decoder_directions: Sequence[DecodeDirection] | None = None,
    ) -> dict[DecodeDirection, InferenceOutput]:
        """Encode spectra once and run the requested or all trained decoders."""
        directions = self._resolve_decoder_directions(decoder_directions)
        context = self._get_context(batch)
        encoder_outputs, encoder_attention_mask, encoder_mz = self.encode_inputs(
            batch["spectra"],
            precursors=batch["precursors"],
            context=context,
            peak_features=batch.get("peak_features"),
        )

        outputs: dict[DecodeDirection, InferenceOutput] = {}
        for direction in directions:
            decode_kwargs = {
                "encoder_outputs": encoder_outputs,
                "encoder_attention_mask": encoder_attention_mask,
                "batch": batch,
                "context": context,
                "encoder_mz": encoder_mz,
                "decode_direction": direction,
            }
            if prediction_method == "greedy":
                outputs[direction] = self._autoregressive_greedy_decode(**decode_kwargs)
            elif prediction_method == "constrained":
                outputs[direction] = self._constrained_generation(**decode_kwargs)
            else:
                raise ValueError(f"prediction_method must be 'greedy' or 'constrained', got {prediction_method!r}")
        return outputs

    @staticmethod
    def _beams_and_scores(output: InferenceOutput) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Normalize one decoder's output to beam form: (B, N, L) predictions, (B, N) scores,
        and optional (B, N, L) per-token scores."""
        if output.prediction is None or output.conf is None:
            raise RuntimeError("Decoder fusion requires predictions and confidence scores from every decoder.")
        if output.prediction.dim() == 2 and output.conf.dim() == 1:
            token_scores = output.token_scores.unsqueeze(1) if output.token_scores is not None else None
            return output.prediction.unsqueeze(1), output.conf.unsqueeze(1), token_scores
        if output.prediction.dim() == 3 and output.conf.dim() == 2:
            return output.prediction, output.conf, output.token_scores
        raise ValueError(
            "Expected prediction/confidence shapes (B, L)/(B,) or (B, N, L)/(B, N), "
            f"got {tuple(output.prediction.shape)} and {tuple(output.conf.shape)}."
        )

    def _fuse_direction_outputs(
        self,
        outputs: dict[DecodeDirection, InferenceOutput],
        *,
        decoder_directions: Sequence[DecodeDirection] | None = None,
    ) -> InferenceOutput:
        """Merge configured decoders' pools and keep the highest-scoring sequences.

        Greedy (2-D) inputs yield the single highest-scoring direction's
        prediction; beam (3-D) inputs yield the ``num_return_sequences``
        best candidates across configured directions, sorted by descending score.
        """
        directions = self._resolve_decoder_directions(decoder_directions)
        if set(outputs) != set(directions):
            raise ValueError(f"Output decoder directions {tuple(outputs)!r} must match {directions!r}.")
        ordered_outputs = [outputs[direction] for direction in directions]
        beams = [self._beams_and_scores(output) for output in ordered_outputs]
        max_length = max(prediction.size(-1) for prediction, _, _ in beams)
        pool_prediction = torch.cat(
            [self.alphabet.pad_to_length(prediction, max_length) for prediction, _, _ in beams], dim=1
        )
        pool_confidence = torch.cat([confidence for _, confidence, _ in beams], dim=1)
        pool_direction = torch.cat(
            [
                torch.full_like(confidence, DECODER_DIRECTIONS.index(direction), dtype=torch.long)
                for direction, (_, confidence, _) in zip(directions, beams, strict=True)
            ],
            dim=1,
        )
        token_scores_present = [token_scores is not None for _, _, token_scores in beams]
        if any(token_scores_present) and not all(token_scores_present):
            raise ValueError("Decoder fusion requires per-token scores from every decoder or none.")
        pool_token_scores = None
        if all(token_scores_present):
            pool_token_scores = torch.cat(
                [self.alphabet.pad_to_length(scores, max_length) for _, _, scores in beams], dim=1
            )

        greedy_inputs = all(output.prediction.dim() == 2 for output in ordered_outputs)
        num_fused = 1 if greedy_inputs else self.num_return_sequences
        if num_fused > pool_confidence.size(1):
            raise ValueError(
                f"num_return_sequences={num_fused} exceeds the fused candidate pool of "
                f"{pool_confidence.size(1)} sequences from selected decode directions."
            )
        # Canonical pool order preserves N-to-C tie breaking when both decoders exist.
        order = pool_confidence.argsort(dim=1, descending=True, stable=True)[:, :num_fused]
        conf = pool_confidence.gather(1, order)
        prediction = pool_prediction.gather(1, order.unsqueeze(-1).expand(-1, -1, max_length))
        token_scores = (
            pool_token_scores.gather(1, order.unsqueeze(-1).expand(-1, -1, max_length))
            if pool_token_scores is not None
            else None
        )
        chosen_direction = pool_direction.gather(1, order)
        if greedy_inputs:
            prediction = prediction.squeeze(1)
            conf = conf.squeeze(1)
            chosen_direction = chosen_direction.squeeze(1)
            token_scores = token_scores.squeeze(1) if token_scores is not None else None
        reference_decoder_output = ordered_outputs[0]
        return InferenceOutput(
            prediction=prediction,
            conf=conf,
            chosen_direction=chosen_direction,
            spec_idx=reference_decoder_output.spec_idx,
            gt_tokens=reference_decoder_output.gt_tokens,
            precursors=reference_decoder_output.precursors,
            isolation_windows=reference_decoder_output.isolation_windows,
            gen_config=reference_decoder_output.gen_config,
            token_scores=token_scores,
        )

    def inference_step(
        self,
        batch: BatchDict,
        *,
        prediction_method: Literal["greedy", "constrained"] = "greedy",
    ) -> InferenceOutput:
        """Run selected inference decoders and return the highest-scoring candidates.

        All decoders reuse one spectrum-encoder pass. Each direction computes its
        existing confidence score independently; the candidate pools are merged
        and sorted by score. Ties select the N-to-C direction.

        Parameters
        ----------
        batch : BatchDict
            Batched spectra, precursors, spectrum indices, and optional targets.
        prediction_method : {"greedy", "constrained"}, optional
            Decoding strategy used independently by each selected decoder.

        Returns
        -------
        InferenceOutput
            Canonical predictions and confidence scores in descending score
            order: shapes (B, L)/(B,) for greedy decoding, or (B, N, L)/(B, N)
            with N = ``num_return_sequences`` for constrained decoding.
            Direction-specific greedy logits remain available only from the
            directional inference method because fused rows may come from
            different decoder coordinate systems.
        """
        directions = self.inference_decoder_directions
        outputs = self._directional_inference_step(
            batch, prediction_method=prediction_method, decoder_directions=directions
        )
        return self._fuse_direction_outputs(outputs, decoder_directions=directions)

    def _log_encoder_gradient_cosine(self, ce_losses: dict[DecodeDirection, torch.Tensor]) -> None:
        """Sample exact encoder-parameter gradient agreement without host synchronization."""
        interval = self.gradient_cosine_interval
        if interval is None:
            return

        step = self.global_step
        if step % interval != 0 or self._last_gradient_cosine_step == step:
            return
        self._last_gradient_cosine_step = step

        parameters = tuple(parameter for parameter in self.encoder.parameters() if parameter.requires_grad)
        forward_grads = torch.autograd.grad(
            ce_losses["n_to_c"],
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        reverse_grads = torch.autograd.grad(
            ce_losses["c_to_n"],
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        gradient_pairs = [
            (forward.float(), reverse.float())
            for forward, reverse in zip(forward_grads, reverse_grads, strict=True)
            if forward is not None and reverse is not None
        ]
        if not gradient_pairs:
            raise RuntimeError("No shared encoder parameters received gradients from both decoder losses.")

        dot = torch.stack([torch.sum(forward * reverse) for forward, reverse in gradient_pairs]).sum()
        forward_norm_sq = torch.stack([torch.sum(forward.square()) for forward, _ in gradient_pairs]).sum()
        reverse_norm_sq = torch.stack([torch.sum(reverse.square()) for _, reverse in gradient_pairs]).sum()
        denominator = torch.sqrt(forward_norm_sq * reverse_norm_sq).clamp_min(torch.finfo(dot.dtype).tiny)
        cosine = dot / denominator
        self.log("train/encoder_gradient_cosine", cosine.detach(), on_step=True, sync_dist=True)

    def validate_checkpoint_decoder_directions(
        self,
        checkpoint: dict[str, Any],
        checkpoint_path: str | Path | None = None,
    ) -> None:
        """Ensure checkpoint decoder metadata matches the configured architecture.

        Parameters
        ----------
        checkpoint : dict[str, Any]
            Loaded Lightning checkpoint.
        checkpoint_path : str | pathlib.Path | None, optional
            Source path used to make validation errors actionable.

        Raises
        ------
        ValueError
            If the checkpoint does not declare the configured decoder architecture.
        """
        checkpoint_source = f" {str(checkpoint_path)!r}" if checkpoint_path is not None else ""
        checkpoint_directions = checkpoint.get(_CHECKPOINT_DECODER_DIRECTIONS_KEY)
        if checkpoint_directions is None:
            raise ValueError(
                f"Checkpoint{checkpoint_source} has no {_CHECKPOINT_DECODER_DIRECTIONS_KEY!r} metadata and is not "
                "a checkpoint with an explicit decoder architecture. Train a new checkpoint."
            )
        checkpoint_directions = tuple(validate_decode_direction(direction) for direction in checkpoint_directions)
        if checkpoint_directions != self.decoder_directions:
            raise ValueError(
                f"Checkpoint{checkpoint_source} decoder architecture mismatch: "
                f"{_CHECKPOINT_DECODER_DIRECTIONS_KEY}={checkpoint_directions!r}, expected {self.decoder_directions!r}."
            )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Store immutable decoder architecture metadata outside Lightning hyperparameters.

        Parameters
        ----------
        checkpoint : dict[str, Any]
            Lightning checkpoint being assembled.

        Notes
        -----
        The top-level metadata distinguishes explicitly configured architectures
        from incompatible checkpoints that omit decoder identity.
        """
        checkpoint[_CHECKPOINT_DECODER_DIRECTIONS_KEY] = self.decoder_directions
