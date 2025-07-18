"""A de novo peptide sequencing model."""

from __future__ import annotations

from typing import Any

import einops
import lightning.pytorch as pl
import numpy as np
import torch
from transformers.configuration_utils import PretrainedConfig
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.utils import GenerationMixin

from alphanovo.model.denovo import DeNovoModel
from alphanovo.model.encoder_decoder.modules import PeptideDecoder, SpectrumEncoder
from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.model.schedulers import CosineWarmupScheduler
from alphanovo.tokenizers import Alphabet


class EncoderDecoderModel(pl.LightningModule, DeNovoModel, GenerationMixin):
    """
    A Transformer model for de novo peptide sequencing.

    Use this model in conjunction with a pytorch-lightning Trainer.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality used by the transformer model.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the transformer
        model.
    n_layers : int
        The number of transformer layers.
    activation : str, optional
        The activation function to use in the Transformer layers.
    norm_first : bool, optional
        If True, normalization is applied before each sub-layer.
    dropout : float
        The dropout probability for all layers.
    dim_intensity : Optional[int]
        The number of features to use for encoding peak intensity. The remaining
        (``dim_model - dim_intensity``) are reserved for encoding the m/z value.
        If ``None``, the intensity will be projected up to ``dim_model`` using a
        linear layer, then summed with the m/z encoding for each peak.
    max_length : int
        The maximum peptide length to decode.
    max_charge : int
        The maximum precursor charge to consider.
    precursor_mass_tol : float, optional
        The maximum allowable precursor mass tolerance (in ppm) for correct
        predictions.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a non-monoisotopic
        peak for fragmentation by not penalizing predicted precursor m/z's that
        fit the specified isotope error:
        `abs(calc_mz - (precursor_mz - isotope * 1.00335 / precursor_charge))
        < precursor_mass_tol`
    min_peptide_len : int
        The minimum length of predicted peptides.
    n_beams : int
        Number of beams used during beam search decoding.
    top_match : int
        Number of PSMs to return for each spectrum.
    train_label_smoothing : float
        Smoothing factor when calculating the training loss.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the learning rate.
    log_train_metrics : bool
        Whether to log training metrics.
    log_val_metrics : bool
        Whether to log validation metrics.
    **kwargs : Dict
        Additional keyword arguments passed to the Adam optimizer.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        alphabet: Alphabet,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        activation: str = "gelu",
        dropout: float = 0.0,
        dim_intensity: int | None = None,
        max_length: int = 100,
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        n_beams: int = 10,
        top_match: int = 10,
        num_return_sequences: int = 3,
        train_label_smoothing: float = 0.01,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        temperature: float = 0.7,
        *,
        norm_first: bool = True,
        reverse: bool = False,
        **kwargs: dict,
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.save_hyperparameters(ignore=["alphabet"])
        # Build the model.
        self.encoder = SpectrumEncoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            activation=activation,
            norm_first=norm_first,
            dropout=dropout,
            dim_intensity=dim_intensity,
        )
        self.decoder = PeptideDecoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            activation=activation,
            norm_first=norm_first,
            dropout=dropout,
            max_charge=max_charge,
            reverse=reverse,
            alphabet=self.alphabet,
        )
        self.softmax = torch.nn.Softmax(2)
        self.train_loss = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=train_label_smoothing)
        self.valid_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        self.test_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        # Optimizer settings.
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        self.opt_kwargs = kwargs

        # Data properties.
        self.max_length = max_length
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.min_peptide_len = min_peptide_len
        self.n_beams = n_beams
        self.top_match = top_match
        self.num_return_sequences = num_return_sequences
        self.temperature = temperature
        self.peptide_mass_calculator = self.decoder.alphabet
        self.stop_token = self.alphabet.eos_idx
        self.padding_idx = self.alphabet.padding_idx

        self.aa_neg_mass = [None] + [aa for aa, mass in self.peptide_mass_calculator.masses.items() if mass < 0]

        # Precompute N-terminal residue indices
        self.n_term = torch.tensor(
            [self.alphabet.tok_to_idx[aa] for aa in self.peptide_mass_calculator.masses if "@Any_N-term" in aa],
            device=self.device,
            dtype=torch.long,
        )
        self.val_metrics = get_batchable_metrics("val", self.alphabet, self.max_length)
        self.test_metrics = get_batchable_metrics("test", self.alphabet, self.max_length)

        # Necessary attributes and configuration for compability with `transformers`.
        # self.generation_config = GenerationConfig(
        #     max_new_tokens=self.max_length,
        #     num_beams=self.n_beams,
        #     top_k=self.top_match,
        #     top_p=1.0,
        #     temperature=1.0,
        # )
        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_length,
            do_sample=True,
            num_beams=self.n_beams,
            top_k=self.top_match,
            num_return_sequences=self.num_return_sequences,
            temperature=self.temperature,
        )
        self.base_model_prefix = "alphanovo"
        self.main_input_name = "input_values"
        self.config = PretrainedConfig(
            is_encoder_decoder=True,
            vocab_size=self.alphabet.vocab_size,
        )
        self._supports_cache_class = False

    def get_encoder(self) -> SpectrumEncoder:
        """This is needed for compability with the GenerationMixin from `transformers`"""
        return self.encoder

    def get_decoder(self) -> PeptideDecoder:
        """This is needed for compability with the GenerationMixin from `transformers`"""
        return self.decoder

    def _post_process_training_predictions(
        self, pred: torch.Tensor, truth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert raw model predictions to token indices and handle
        end-of-sequence padding.

        Takes raw model logits, converts them to token indices using argmax, and
        adds padding tokens after any end-of-sequence (EOS) tokens. If no EOS
        token is found, pads after the full sequence length. For reverse mode,
        flips both predictions and truth tensors.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            The input batch containing MS/MS spectra and metadata.
        pred : torch.Tensor
            Raw model predictions tensor (logits).
        truth : torch.Tensor
            Ground truth tensor.

        Returns
        -------
        pred_tokens_modified : torch.Tensor
            Token indices with padding after EOS tokens or sequence end.
        truth : torch.Tensor
            Ground truth tensor, reversed if decoder is in reverse mode.
        """
        # TODO: move this to a separate method
        batch_size = truth.shape[0]
        pred_tokens = torch.argmax(pred.reshape(batch_size, -1, self.alphabet.vocab_size), dim=-1)
        if self.decoder.reverse:
            pred_tokens = pred_tokens.flip(dims=[1])
            truth = truth.flip(dims=[1])
        eos_positions = pred_tokens == self.stop_token  # Shape: (batch_size, sequence_length)
        eos_found = eos_positions.any(dim=1)  # Shape: (batch_size,)
        sequence_length = pred_tokens.size(1)
        eos_indices = torch.where(
            eos_found,
            eos_positions.float().argmax(dim=1),
            torch.full_like(eos_found, sequence_length),
        )  # Shape: (batch_size,)
        indices = torch.arange(sequence_length).unsqueeze(0).expand(batch_size, -1).to(pred_tokens.device)
        mask = indices > eos_indices.unsqueeze(1)  # Shape: (batch_size, sequence_length)
        pred_tokens_modified = pred_tokens.clone()
        pred_tokens_modified[mask] = self.padding_idx
        return pred_tokens_modified, truth

    def forward(
        self,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if "input_values" in kwargs:
            # This is run on the training step and on the first generation pass during inference.
            encoded_spectra, padding_mask = self.encoder(input_values=kwargs["input_values"], **kwargs)
            pred, truth = self.decoder(
                input_ids=kwargs["decoder_input_ids"],
                precursors=kwargs["decoder_precursors"],
                memory=encoded_spectra,
                memory_key_padding_mask=padding_mask,
            )
            return pred[:, :-1, :].reshape(-1, self.alphabet.vocab_size), truth
        input_ids = kwargs["decoder_input_ids"]
        precursors = kwargs["decoder_precursors"]
        memory, memory_key_padding_mask = (
            kwargs["encoder_outputs"]["last_hidden_state"],
            kwargs["encoder_outputs"]["attention_mask"],
        )
        return self.decoder(
            input_ids=input_ids,
            precursors=precursors,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
        )

    def inference_step(
        self,
        input_values: torch.Tensor,
        precursors: torch.Tensor,
        *_args,  # TODO: (types) unused args for interface compatibility
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Common inference step.

        We have n predictions per spectrum, so we rearrange the sequences and logits along a new
        dimension to make clear that we have multiple predictions per spectrum.
        """
        generation_output = self.generate(
            input_values=input_values,
            decoder_precursors=precursors,
            bos_token_id=self.alphabet.cls_idx,
            return_dict_in_generate=True,
            output_scores=True,
        )
        logits = torch.stack(generation_output.scores, dim=1)
        logits = einops.rearrange(logits, "(b n) s v -> b n s v", n=self.n_beams)
        sequences = einops.rearrange(generation_output.sequences, "(b n) s -> b n s", n=self.num_return_sequences)
        return sequences, logits

    def _trim_to_truth(
        self, predictions: torch.Tensor, logits: torch.Tensor, truth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:  # TODO: (types) clarify type
        """
        We pad or cut the predictions to the same length as the truth.
        """
        return predictions[:, :, : truth.shape[1]], logits[:, :, : truth.shape[1], :]

    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, list[str]],
        *_args,  # TODO: (types) unused args for interface compatibility
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences as torch Tensors.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        pred, truth = self(*batch)

        # TODO: this is not the best way to handle this, format pred as part of forward method.
        loss = self.train_loss(pred, truth.flatten())
        self.log(
            "train_loss",
            loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return loss

    """
    Note: this decorator is only required when running model.validate()
    _before_ model.fit() to get random weight performance as a sanity check
    TODO: maybe at some point investigate why this is necessary?
    Vague answer here https://github.com/Lightning-AI/torchmetrics/issues/1993
    """

    @torch.inference_mode()
    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], *_args
    ) -> dict[str, torch.Tensor]:  # TODO: (types) unused args for interface compatibility
        """
        A single validation step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences.

        Returns
        -------
        torch.Tensor
            The loss of the validation step.
        """
        spectra, precursors, truth = batch
        pred, logits = self.inference_step(spectra, precursors)
        pred, logits = self._trim_to_truth(pred, logits, truth)
        peptides_probs = self.softmax(logits)

        mask = torch.Tensor(truth != self.padding_idx).type_as(peptides_probs)
        max_probs = torch.max(peptides_probs, dim=-1).values
        mask = mask.unsqueeze(1).expand(-1, max_probs.size(1), -1)
        masked_probs = max_probs * mask
        conf = masked_probs.sum(dim=2) / mask.sum(dim=2)

        prec_mz = precursors[:, 2]
        prec_charge = precursors[:, 1]
        self._log_metrics(
            self.val_metrics,
            pred,
            truth,
            prec_mz,
            prec_charge,
            conf=conf,
        )
        valid_loss = self.valid_loss(
            einops.rearrange(pred[:, 0, :], "b s v -> (b s) v"),
            einops.rearrange(truth, "b s -> (b s)"),
        )
        self.log(
            "valid_loss",
            valid_loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return {"loss": valid_loss, "pred": peptides_pred}

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], *_args
    ) -> torch.Tensor:  # TODO: (types) unused args for interface compatibility
        spectra, precursors, truth = batch
        pred = self.inference_step(spectra, precursors, return_logits=True)
        pred_logits, truth = self._trim_to_truth(pred, truth)
        peptides_probs = self.softmax(pred_logits)
        peptides_pred = torch.argmax(peptides_probs, dim=-1)
        mask = peptides_pred != self.padding_idx
        max_probs = torch.max(peptides_probs, dim=-1).values
        masked_probs = max_probs * mask.float()
        conf = masked_probs.sum(dim=1) / mask.float().sum(dim=1)
        prec_mz = precursors[:, 2]
        prec_charge = precursors[:, 1]
        self._log_metrics(
            self.test_metrics,
            peptides_pred,
            truth,
            prec_mz,
            prec_charge,
            conf=conf,
        )
        loss = self.test_loss(
            einops.rearrange(pred_logits, "b s v -> (b s) v"),
            einops.rearrange(truth, "b s -> (b s)"),
        )
        self.log(
            "test_loss",
            loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=False,
        )
        return loss

    def on_test_epoch_end(self) -> None:
        """Log the test metrics at the end of each epoch."""
        for v in self.test_metrics.values():
            v.reset()

    def predict_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *_args,  # TODO: (types) unused args for interface compatibility
    ) -> list[dict[str, Any]]:
        """
        A single prediction step.

        TODO: Build a use case of this function where the gt is not available.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            spectrum identifiers as torch Tensors.

        Returns
        -------
        predictions: List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]
            Model predictions for the given batch of spectra containing spectrum
            ids, precursor information, peptide sequences as well as peptide
            and amino acid-level confidence scores.
        """
        precursor_charges = batch[1][:, 1].cpu().detach()
        precursor_mzs = batch[1][:, 2].cpu().detach()
        truths = batch[2].cpu().detach()
        model_outputs = self.forward(batch[0], batch[1], as_tokens=True)

        predictions = []
        for prec_charge, prec_mz, truth, model_output in zip(
            precursor_charges,
            precursor_mzs,
            truths,
            model_outputs,
            strict=False,
        ):
            # we loop over the predictions for each spectrum
            for score, aa_scores, peptide, _ in model_output:
                predictions.append(
                    {
                        "truth": truth,
                        "prec_charge": prec_charge.item(),
                        "prec_mz": prec_mz.item(),
                        "peptide_prediction": peptide,
                        "score": score,
                        "aa_scores": aa_scores,
                    }
                )

        return predictions

    def on_train_epoch_end(self) -> None:
        """Log the training loss at the end of each epoch."""

    def on_validation_epoch_end(self) -> None:
        """Log the validation metrics at the end of each epoch."""
        for v in self.val_metrics.values():
            v.reset()

    def on_predict_batch_end(
        self,
        outputs: list[
            tuple[int, float, float, list[str], float, np.ndarray]
        ],  # TODO: (types) verify this matches actual data structure
        *_args,  # TODO: (types) unused args for interface compatibility
    ) -> None:
        """
        Write the predicted peptide sequences and amino acid scores to the
        output file.
        """
        # Triply nested lists: results -> batch -> step -> spectrum.
        for (
            _spectrum_i,
            _charge,
            _precursor_mz,
            peptide,
            _peptide_score,
            _aa_scores,
        ) in outputs:
            if len(peptide) == 0:
                continue

    def configure_optimizers(
        self,
    ) -> tuple[list[torch.optim.Optimizer], dict[str, Any]]:
        """
        Initialize the optimizer.

        This is used by pytorch-lightning when preparing the model for training.

        Returns
        -------
        Tuple[torch.optim.Optimizer, Dict[str, Any]]
            The initialized Adam optimizer and its learning rate scheduler.
        """
        optimizer = torch.optim.AdamW(self.parameters(), **self.opt_kwargs)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(optimizer, self.warmup_iters, self.cosine_schedule_period_iters)
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}
