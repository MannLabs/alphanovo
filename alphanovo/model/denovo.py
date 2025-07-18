from __future__ import annotations

from typing import Any

import torch

from alphanovo.dataset.batch_types import BatchDict


class DeNovoModel:
    def __init__(self) -> None:
        pass

    def _log_metrics(  # noqa: PLR0913 # Too many arguments
        self,
        metrics: dict[str, Any],  # TODO: (types) clarify type
        peptides_pred: torch.Tensor,
        peptide_truth: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_charge: torch.Tensor,
        conf: torch.Tensor,
        *,
        on_step: bool = True,
        on_epoch: bool = True,
        sync_dist: bool = True,
        prog_bar: bool = False,
    ) -> None:
        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and predicted ({len(peptides_pred)}) peptide counts"
            )

        if peptides_pred.numel() == 0 or peptide_truth.numel() == 0:
            raise ValueError("Skipping metrics calculation: predictions or truth is empty")

        for name, metric in metrics.items():
            metric.update(
                peptides_pred.cpu(),
                peptide_truth.cpu(),
                prec_mz.cpu() if metric.prec_mz_required else None,
                prec_charge.cpu() if metric.prec_charge_required else None,
                conf.cpu() if metric.conf_required else None,
            )
            value = metric.compute()
            if isinstance(value, float) or (isinstance(value, torch.Tensor) and value.numel() == 1):
                self.log(
                    name,
                    value,
                    on_step=on_step,
                    on_epoch=on_epoch,
                    sync_dist=sync_dist,
                    prog_bar=prog_bar,
                )
            elif isinstance(value, dict):
                self.log_dict(
                    value,
                    on_step=on_step,
                    on_epoch=on_epoch,
                    sync_dist=sync_dist,
                    prog_bar=prog_bar,
                )
            else:
                raise ValueError(f"Unknown metric value type: {type(value)} for metric {name}")

    def _post_process_predictions(
        self, batch: BatchDict, outputs: Any, spectra_embeds_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Post-process model outputs to obtain decoded tokens and logits.

        Parameters
        ----------
        batch : BatchDict
            The batched inputs produced by `custom_collate` containing the keys specified in BatchDict.
        outputs : Any
            The raw outputs returned by the underlying HF model.
        spectra_embeds_mask : torch.Tensor
            Boolean mask indicating which positions correspond to the spectral
            embeddings (i.e. non-peptide tokens).
        """

        peptides = batch["seq_tokens"]
        tokens = outputs.logits[:, spectra_embeds_mask.shape[1] :, :].argmax(dim=-1)
        # Create logits and set all spectral logits to -100
        logits = torch.full_like(outputs.logits[:, spectra_embeds_mask.shape[1] :, :], -100)
        logits = outputs.logits[:, spectra_embeds_mask.shape[1] :, :]
        return tokens, peptides, logits
