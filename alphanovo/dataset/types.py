from typing import Required, TypedDict

import torch


class BatchDict(TypedDict, total=False):
    """Type describing a batched input for AlphaNovo models.

    Attributes
    ----------
    spectra : torch.Tensor
        Padded peak data. For MS2/MS1 tokens the two channels are [m/z, intensity].
        For trace tokens they are [intensity, delta_rt].
        Shape: (batch, n_peaks, 2).
    precursors : torch.Tensor
        Precursor information containing m/z, charge, and neutral mass.
        Shape: (batch, 3) where the last dimension contains [m/z, charge, mass].
    gt_tokens : torch.Tensor
        Tokenized peptide sequences.
        Shape: (batch, max_length).
    spec_idx : torch.Tensor
        Spectrum indices within the original file or library.
        Shape: (batch,).
    context : torch.Tensor
        Instrument context vectors for conditioning.
        Shape: (batch, context_dim). Optional, only present when context is enabled.
    ms_levels : torch.Tensor
        Per-peak MS level indicator: 0 = MS2, 1 = MS1, 2 = trace.
        Shape: (batch, n_peaks). Optional, present when ms1.enabled is True.
    """

    spectra: Required[torch.Tensor]
    precursors: Required[torch.Tensor]
    gt_tokens: Required[torch.Tensor]
    spec_idx: Required[torch.Tensor]
    context: torch.Tensor
    ms_levels: torch.Tensor
