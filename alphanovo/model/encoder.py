"""Encoder module."""

import torch
import torch.nn.functional as F  # noqa: N812
from depthcharge.components.encoders import FloatEncoder, PeakEncoder

from alphanovo.model.rope import MassBasis, RoPEEncoderLayer, negate_rope


class TraceEncoder(torch.nn.Module):
    """Encode XIC trace tokens (intensity, delta_RT) into dim_model space.

    Trace tokens carry two channels: normalised intensity and delta retention
    time (seconds relative to the MS2 trigger).  Each channel is independently
    encoded with a sinusoidal ``FloatEncoder`` and the results are summed.

    Parameters
    ----------
    dim_model : int
        Output embedding dimensionality.
    """

    def __init__(self, dim_model: int) -> None:
        super().__init__()
        self.intensity_encoder = FloatEncoder(dim_model, min_wavelength=1e-6, max_wavelength=1.0)
        self.delta_rt_encoder = FloatEncoder(dim_model, min_wavelength=0.01, max_wavelength=100.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode trace tokens.

        Parameters
        ----------
        x : torch.Tensor of shape (B, P, 2)
            Channel 0: intensity, Channel 1: delta_RT.

        Returns
        -------
        torch.Tensor of shape (B, P, dim_model)
        """
        intensity = self.intensity_encoder(x[:, :, 0])
        delta_rt = self.delta_rt_encoder(x[:, :, 1])
        return intensity + delta_rt


class SpectrumEncoder(torch.nn.Module):
    """A Transformer-based encoder for tandem mass spectra with RoPE.

    This module embeds a batch of variable-length spectra into a fixed-width
    latent representation suitable for cross-attending peptide decoders.
    Rotary Positional Embeddings (RoPE) on continuous m/z values encode
    peak spacing directly inside the attention dot product.

    Each input spectrum is provided as a padded list of peaks with m/z and
    intensity. A learned "spectrum token" is prepended to the peak embeddings
    so the encoder output length becomes (n_peaks + 1). A boolean key-padding
    mask is returned alongside the latents to indicate padding positions.

    Parameters
    ----------
    dim_model : int, optional
        Latent dimensionality D for peak and spectrum embeddings. Default: 128.
    n_head : int, optional
        Number of attention heads per encoder layer. ``dim_model`` must be
        divisible by ``n_head``. Default: 8.
    dim_feedforward : int, optional
        Hidden size of the feed-forward layers in Transformer blocks. Default: 1024.
    n_layers : int, optional
        Number of encoder layers. Default: 1.
    activation : str, optional
        Activation used by encoder layers (e.g., "gelu", "relu"). Default: "gelu".
    dropout : float, optional
        Dropout probability for Transformer layers. Default: 0.0.
    peak_encoder : bool, optional
        If True, use a ``PeakEncoder`` to embed m/z and intensity; otherwise, use
        a linear layer over the raw 2D inputs. Default: True.
    dim_intensity : int | None, optional
        When using ``PeakEncoder``, number of channels reserved for intensity
        features; the remainder of ``dim_model`` is used for m/z encoding. If None,
        intensity is projected to ``dim_model`` and combined with m/z internally.
    use_context : bool, optional
        If True, accept optional context vectors for conditioning. Default: False.
    final_layer_norm : bool, optional
        If True, apply LayerNorm after all encoder layers. Default: False.
    rope_lambda_max : float, optional
        Maximum wavelength for RoPE frequency schedule. Default: 1e4.
    rope_lambda_min : float, optional
        Minimum wavelength for RoPE frequency schedule. Default: 1e-5.
    partial_rotary_factor : float, optional
        Fraction of head dimensions that receive RoPE (0, 1]. The remaining
        dimensions are position-free content channels. Default: 1.0 (full RoPE).
    use_ms1 : bool, optional
        If True, create MS level embedding and trace encoder for MS1/trace tokens.
        Default: False.
    ms1_dropout : float, optional
        Per-item probability of masking all MS1 and trace tokens during training.
        Default: 0.0.

    Attributes
    ----------
    latent_spectrum : torch.nn.Parameter
        Learnable spectrum token of shape (1, 1, D) that is prepended to peak
        embeddings for every spectrum in the batch.
    peak_encoder : torch.nn.Module
        Module that maps raw peak pairs (m/z, intensity) to D-dimensional embeddings.
    layers : torch.nn.ModuleList
        Stack of :class:`RoPEEncoderLayer` operating over the sequence
        [spectrum_token, peak_1, ..., peak_P].
    mass_basis : MassBasis
        Computes RoPE sin/cos embeddings from m/z values.

    Input
    -----
    spectra : torch.Tensor
        Shape (B, P, 2). Padded peaks per spectrum. Padding
        positions must be all-zeros across both channels (m/z and intensity).
    context : torch.Tensor, optional
        Shape (B, D). Projected context vectors to add to the spectrum token.
        Only used if use_context=True.
    ms_levels : torch.Tensor, optional
        Shape (B, P). Integer tensor with 0=MS2, 1=MS1, 2=trace.
        Only used if use_ms1=True.
    precursor_mz : torch.Tensor, optional
        Shape (B,). Precursor m/z values used as RoPE position for trace tokens.
        Required when ms_levels contains trace tokens (value 2).

    Output
    ------
    latent : torch.Tensor
        Shape (B, P+1, D). Encoder representations for the spectrum token (index 0)
        followed by each peak.
    mem_mask : torch.Tensor
        Shape (B, P+1), dtype=bool. True indicates positions that should be
        masked (ignored) by attention. The prepended spectrum token is always
        unmasked (False). Padded peak positions are True.
    encoder_mz : torch.Tensor
        Shape (B, P+1). The m/z values used for RoPE, with 0.0 for the
        spectrum token. Returned for the decoder's cross-attention RoPE.

    Notes
    -----
    - Padding detection uses ``zeros = ~spectra.sum(dim=2).bool()``. Ensure padded
      peaks have both m/z and intensity equal to 0.
    - The returned ``mem_mask`` is suitable for PyTorch's ``src_key_padding_mask``
      (True = masked) in ``nn.TransformerEncoder``.

    Example
    -------
    >>> B, P, D = 8, 150, 128
    >>> spectra = torch.zeros(B, P, 2).float()         # (B, P, 2)
    >>> encoder = SpectrumEncoder(dim_model=D, n_layers=2, n_head=8)
    >>> latent, mem_mask, encoder_mz = encoder(spectra)
    >>> latent.shape, mem_mask.shape, encoder_mz.shape
    (torch.Size([8, 151, 128]), torch.Size([8, 151]), torch.Size([8, 151]))
    """

    main_input_name = "spectra"

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        dim_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        activation: str = "gelu",
        dropout: float = 0,
        dim_intensity: int | None = None,
        *,
        peak_encoder: bool = True,
        use_context: bool = False,
        final_layer_norm: bool = False,
        rope_lambda_max: float = 1e4,
        rope_lambda_min: float = 1e-5,
        partial_rotary_factor: float = 1.0,
        use_ms1: bool = False,
        ms1_dropout: float = 0.0,
    ) -> None:
        """Initialize a SpectrumEncoder."""
        super().__init__()

        self.use_context = use_context
        self.use_ms1 = use_ms1
        self.ms1_dropout = ms1_dropout
        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, dim_model))

        if peak_encoder:
            self.peak_encoder = PeakEncoder(
                dim_model,
                dim_intensity=dim_intensity,
            )
        else:
            self.peak_encoder = torch.nn.Linear(2, dim_model)

        if use_ms1:
            self.ms_level_embedding = torch.nn.Embedding(3, dim_model)
            self.trace_encoder = TraceEncoder(dim_model)

        head_dim = dim_model // n_head
        rotary_dim = int(head_dim * partial_rotary_factor) // 2 * 2
        self.mass_basis = MassBasis(rotary_dim, lambda_max=rope_lambda_max, lambda_min=rope_lambda_min)

        self.layers = torch.nn.ModuleList(
            [
                RoPEEncoderLayer(
                    dim_model=dim_model,
                    n_head=n_head,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(n_layers)
            ]
        )

        self.final_norm = torch.nn.LayerNorm(dim_model) if final_layer_norm else None

    def forward(
        self,
        spectra: torch.Tensor,
        context: torch.Tensor | None = None,
        ms_levels: torch.Tensor | None = None,
        precursor_mz: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The forward pass.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.
        context : torch.Tensor of shape (n_spectra, dim_model), optional
            Projected context vectors to add to the spectrum token. Only used
            if use_context=True was set during initialization.
        ms_levels : torch.Tensor of shape (n_spectra, n_peaks), optional
            Integer tensor indicating peak type: 0=MS2, 1=MS1, 2=trace.
            Only used if use_ms1=True was set during initialization.
        precursor_mz : torch.Tensor of shape (n_spectra,), optional
            Precursor m/z values. Used as the RoPE position for trace tokens
            (ms_level=2), since all trace points measure intensity at the
            precursor m/z across different retention times.

        Returns
        -------
        latent : torch.Tensor of shape (n_spectra, n_peaks + 1, dim_model)
            The latent representations for the spectrum and each of its
            peaks.
        mem_mask : torch.Tensor
            The memory mask specifying which elements were padding in X.
        encoder_mz : torch.Tensor of shape (n_spectra, n_peaks + 1)
            The m/z values used for RoPE (0.0 for the spectrum token),
            needed by the decoder for cross-attention RoPE.
        """
        zeros = ~spectra.sum(dim=2).bool()

        # MS1 dropout: during training, with per-item probability ms1_dropout,
        # mask all MS1 and trace token positions in the attention mask.
        if self.use_ms1 and ms_levels is not None and self.training and self.ms1_dropout > 0:
            ms1_trace_mask = ms_levels > 0  # (B, P) — True for MS1 and trace
            dropout_mask = torch.rand(spectra.shape[0], 1, device=spectra.device) < self.ms1_dropout
            zeros = zeros | (ms1_trace_mask & dropout_mask)

        mask = torch.cat(
            [
                torch.zeros((spectra.shape[0], 1), dtype=torch.bool, device=zeros.device),
                zeros,
            ],
            dim=1,
        )

        peaks = self.peak_encoder(spectra)

        if self.use_ms1 and ms_levels is not None:
            trace_mask = (ms_levels == 2).unsqueeze(-1)  # (B, P, 1)
            trace_embeddings = self.trace_encoder(spectra)
            peaks = torch.where(trace_mask, trace_embeddings, peaks)
            peaks = peaks + self.ms_level_embedding(ms_levels)

        peak_mz = spectra[:, :, 0]  # (B, P)

        # For trace tokens, channel 0 is intensity (not m/z). Override with
        # precursor_mz so RoPE uses the physically correct m/z position.
        if self.use_ms1 and ms_levels is not None and precursor_mz is not None:
            trace_positions = ms_levels == 2  # (B, P)
            peak_mz = torch.where(trace_positions, precursor_mz.unsqueeze(1), peak_mz)

        encoder_mz = F.pad(peak_mz, (1, 0), value=0.0)  # (B, P+1) — 0 for spectrum token
        rope_embed = self.mass_basis(encoder_mz)  # (B, P+1, head_dim)
        rope_embed_neg = negate_rope(rope_embed)

        latent_spectra = self.latent_spectrum.expand(peaks.shape[0], -1, -1)

        if self.use_context and context is not None:
            latent_spectra = latent_spectra + context.unsqueeze(1)  # (B, D) -> (B, 1, D)

        peaks = torch.cat([latent_spectra, peaks], dim=1)

        for layer in self.layers:
            peaks = layer(peaks, rope_embed, rope_embed_neg, padding_mask=mask)

        if self.final_norm is not None:
            peaks = self.final_norm(peaks)

        return peaks, mask, encoder_mz

    @property
    def device(self) -> torch.device:
        """The current device for the model."""
        return next(self.parameters()).device
