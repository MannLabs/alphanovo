"""Tests for MS1 integration in SpectrumEncoder."""

import torch

from alphanovo.model.encoder import SpectrumEncoder, TraceEncoder


class TestTraceEncoder:
    def test_output_shape(self):
        enc = TraceEncoder(dim_model=64)
        x = torch.randn(2, 10, 2)
        out = enc(x)
        assert out.shape == (2, 10, 64)

    def test_different_inputs_different_outputs(self):
        enc = TraceEncoder(dim_model=64)
        x1 = torch.randn(2, 10, 2)
        x2 = torch.randn(2, 10, 2)
        out1 = enc(x1)
        out2 = enc(x2)
        assert not torch.allclose(out1, out2)


class TestEncoderMS1:
    def _make_mixed_batch(self, batch_size=2, n_ms2=10, n_ms1=5, n_trace=3, dim_model=64):
        n_peaks = n_ms2 + n_ms1 + n_trace
        spectra = torch.randn(batch_size, n_peaks, 2).abs()
        ms_levels = torch.zeros(batch_size, n_peaks, dtype=torch.long)
        ms_levels[:, n_ms2 : n_ms2 + n_ms1] = 1
        ms_levels[:, n_ms2 + n_ms1 :] = 2
        precursor_mz = torch.linspace(500.0, 600.0, batch_size)
        return spectra, ms_levels, precursor_mz

    def test_backward_compatible_no_ms1(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=False)
        spectra = torch.randn(2, 10, 2)
        latent, mask, encoder_mz = encoder(spectra)
        assert latent.shape == (2, 11, 64)
        assert mask.shape == (2, 11)
        assert encoder_mz.shape == (2, 11)

    def test_forward_with_ms1_and_trace(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)
        spectra, ms_levels, precursor_mz = self._make_mixed_batch()
        latent, mask, encoder_mz = encoder(spectra, ms_levels=ms_levels, precursor_mz=precursor_mz)
        n_peaks = spectra.shape[1]
        assert latent.shape == (2, n_peaks + 1, 64)
        assert mask.shape == (2, n_peaks + 1)
        assert encoder_mz.shape == (2, n_peaks + 1)

    def test_ms_levels_none_backward_compat(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)
        spectra = torch.randn(2, 10, 2)
        latent, _mask, _encoder_mz = encoder(spectra, ms_levels=None)
        assert latent.shape == (2, 11, 64)

    def test_trace_rope_uses_precursor_mz(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)
        spectra, ms_levels, precursor_mz = self._make_mixed_batch(batch_size=1, n_ms2=3, n_ms1=2, n_trace=2)
        _, _, encoder_mz = encoder(spectra, ms_levels=ms_levels, precursor_mz=precursor_mz)
        # encoder_mz has shape (1, P+1) where index 0 is the spectrum token (0.0)
        # Trace positions are at indices 6 and 7 (0-indexed in spectra), +1 for spectrum token
        trace_start = 3 + 2 + 1  # n_ms2 + n_ms1 + spectrum_token_offset
        assert encoder_mz[0, trace_start].item() == precursor_mz[0].item()
        assert encoder_mz[0, trace_start + 1].item() == precursor_mz[0].item()

    def test_ms1_dropout_masks_ms1_trace(self):
        torch.manual_seed(42)
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True, ms1_dropout=1.0)
        encoder.train()
        spectra, ms_levels, precursor_mz = self._make_mixed_batch(batch_size=4, n_ms2=5, n_ms1=3, n_trace=2)
        _, mask, _ = encoder(spectra, ms_levels=ms_levels, precursor_mz=precursor_mz)
        # With dropout=1.0, all MS1+trace positions should be masked (True)
        # mask includes spectrum token at index 0
        for i in range(4):
            ms1_trace_mask = mask[i, 6:]  # skip spectrum token (1) + MS2 (5) = 6
            assert ms1_trace_mask.all(), f"MS1/trace positions not fully masked for item {i}"

    def test_ms1_dropout_inactive_during_eval(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True, ms1_dropout=1.0)
        encoder.eval()
        spectra, ms_levels, precursor_mz = self._make_mixed_batch(batch_size=2, n_ms2=5, n_ms1=3, n_trace=2)
        # Make all values nonzero so nothing is padding
        spectra = spectra.abs() + 0.1
        _, mask, _ = encoder(spectra, ms_levels=ms_levels, precursor_mz=precursor_mz)
        # During eval, no dropout — MS1/trace positions should NOT be masked
        for i in range(2):
            ms1_trace_mask = mask[i, 6:]  # skip spectrum token (1) + MS2 (5)
            assert not ms1_trace_mask.any(), f"MS1/trace positions masked during eval for item {i}"

    def test_ms_level_embedding_present(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)
        assert hasattr(encoder, "ms_level_embedding")
        assert encoder.ms_level_embedding.num_embeddings == 3
        assert encoder.ms_level_embedding.embedding_dim == 64

    def test_ms_level_embedding_absent_when_disabled(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=False)
        assert not hasattr(encoder, "ms_level_embedding")
        assert not hasattr(encoder, "trace_encoder")

    def test_gradient_flow_through_trace_encoder(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)
        encoder.train()
        spectra, ms_levels, precursor_mz = self._make_mixed_batch(batch_size=2, n_ms2=5, n_ms1=3, n_trace=3)
        spectra.requires_grad_(True)  # noqa: FBT003

        latent, _mask, _encoder_mz = encoder(spectra, ms_levels=ms_levels, precursor_mz=precursor_mz)
        loss = latent.sum()
        loss.backward()

        assert encoder.trace_encoder.intensity_encoder.sin_term.grad is None  # buffers, no grad
        assert encoder.ms_level_embedding.weight.grad is not None
        assert encoder.ms_level_embedding.weight.grad.abs().sum() > 0

    def test_gradient_flow_trace_encoder_params(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)
        encoder.train()
        spectra, ms_levels, precursor_mz = self._make_mixed_batch(batch_size=2, n_ms2=5, n_ms1=3, n_trace=3)

        latent, _mask, _encoder_mz = encoder(spectra, ms_levels=ms_levels, precursor_mz=precursor_mz)
        loss = latent.sum()
        loss.backward()

        # PeakEncoder's learned intensity layer should have gradients
        assert encoder.peak_encoder.int_encoder.weight.grad is not None
        assert encoder.peak_encoder.int_encoder.weight.grad.abs().sum() > 0

    def test_output_shape_consistency_with_and_without_ms1(self):
        encoder_ms1 = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)
        encoder_base = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=False)

        spectra = torch.randn(2, 10, 2)
        latent1, mask1, mz1 = encoder_base(spectra)
        latent2, mask2, mz2 = encoder_ms1(spectra, ms_levels=None)

        # Same shapes when ms_levels=None
        assert latent1.shape == latent2.shape
        assert mask1.shape == mask2.shape
        assert mz1.shape == mz2.shape


class TestCheckpointCompatibility:
    def test_old_checkpoint_loads_into_ms1_model(self):
        old_encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=False)
        old_state = old_encoder.state_dict()

        new_encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)

        result = new_encoder.load_state_dict(old_state, strict=False)

        ms1_prefixes = ("ms_level_embedding.", "trace_encoder.")
        ms1_missing = [k for k in result.missing_keys if k.startswith(ms1_prefixes)]
        other_missing = [k for k in result.missing_keys if not k.startswith(ms1_prefixes)]

        assert len(other_missing) == 0, f"Non-MS1 keys missing: {other_missing}"
        assert len(ms1_missing) > 0, "Expected MS1 keys to be missing"
        assert len(result.unexpected_keys) == 0

    def test_ms1_keys_are_expected(self):
        encoder = SpectrumEncoder(dim_model=64, n_layers=1, n_head=2, use_ms1=True)
        state = encoder.state_dict()
        ms1_keys = [k for k in state if k.startswith(("ms_level_embedding.", "trace_encoder."))]
        assert len(ms1_keys) > 0
        expected_prefixes = {
            "ms_level_embedding.weight",
            "trace_encoder.intensity_encoder.",
            "trace_encoder.delta_rt_encoder.",
        }
        for key in ms1_keys:
            assert any(key.startswith(p) for p in expected_prefixes), f"Unexpected MS1 key: {key}"
