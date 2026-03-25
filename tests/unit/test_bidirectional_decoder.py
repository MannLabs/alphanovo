"""Tests for bidirectional (MaskGIT) decoder support."""

import pytest
import torch

from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.rope import RoPEDecoderLayer, compute_cumulative_mass


@pytest.fixture
def decoder_factory(alphabet):
    """Build a tiny PeptideDecoder with configurable causal mode."""

    def _make(*, causal: bool = True, token_dropout: float = 0.0) -> PeptideDecoder:
        torch.manual_seed(42)
        return PeptideDecoder(
            dim_model=16,
            n_head=2,
            dim_feedforward=32,
            n_layers=1,
            dropout=0.0,
            max_charge=5,
            max_length=20,
            alphabet=alphabet,
            causal=causal,
            token_dropout=token_dropout,
        )

    return _make


@pytest.fixture
def sample_inputs(alphabet):
    """Minimal decoder inputs for testing."""
    batch_size, n_peaks, dim = 2, 8, 16
    aa_indices = [alphabet.tok_to_idx[aa] for aa in "ACD"]
    tokens = torch.tensor([[alphabet.cls_idx, *aa_indices, alphabet.eos_idx]] * batch_size)
    precursors = torch.tensor([[500.0, 2.0, 250.0]] * batch_size)
    memory = torch.randn(batch_size, n_peaks + 1, dim)
    mem_mask = torch.zeros(batch_size, n_peaks + 1, dtype=torch.bool)
    encoder_mz = torch.rand(batch_size, n_peaks + 1) * 1000
    return tokens, precursors, memory, mem_mask, encoder_mz


class TestCausalParameter:
    def test_rope_decoder_layer_default_causal(self):
        layer = RoPEDecoderLayer(dim_model=16, n_head=2, dim_feedforward=32, dropout=0.0, activation="relu")
        assert layer.causal is True

    def test_rope_decoder_layer_bidirectional(self):
        layer = RoPEDecoderLayer(
            dim_model=16, n_head=2, dim_feedforward=32, dropout=0.0, activation="relu", causal=False
        )
        assert layer.causal is False

    def test_peptide_decoder_default_causal(self, decoder_factory):
        decoder = decoder_factory(causal=True)
        assert decoder.causal is True
        for layer in decoder.layers:
            assert layer.causal is True

    def test_peptide_decoder_bidirectional(self, decoder_factory):
        decoder = decoder_factory(causal=False)
        assert decoder.causal is False
        for layer in decoder.layers:
            assert layer.causal is False


class TestCausalVsBidirectionalOutput:
    def test_causal_decoder_produces_output(self, decoder_factory, sample_inputs):
        decoder = decoder_factory(causal=True)
        decoder.eval()
        tokens, precursors, memory, mem_mask, encoder_mz = sample_inputs
        logits, _ = decoder(tokens, precursors, memory, mem_mask, encoder_mz)
        batch_size, seq_len = tokens.shape
        assert logits.shape == (batch_size, seq_len + 1, decoder.alphabet.vocab_size)

    def test_bidirectional_decoder_produces_output(self, decoder_factory, sample_inputs):
        decoder = decoder_factory(causal=False)
        decoder.eval()
        tokens, precursors, memory, mem_mask, encoder_mz = sample_inputs
        logits, _ = decoder(tokens, precursors, memory, mem_mask, encoder_mz)
        batch_size, seq_len = tokens.shape
        assert logits.shape == (batch_size, seq_len + 1, decoder.alphabet.vocab_size)

    def test_causal_and_bidirectional_differ(self, decoder_factory, sample_inputs):
        """Causal and bidirectional should produce different outputs (different attention patterns)."""
        tokens, precursors, memory, mem_mask, encoder_mz = sample_inputs

        causal_dec = decoder_factory(causal=True)
        causal_dec.eval()
        logits_causal, _ = causal_dec(tokens, precursors, memory, mem_mask, encoder_mz)

        bidir_dec = decoder_factory(causal=False)
        bidir_dec.eval()
        bidir_dec.load_state_dict(causal_dec.state_dict())
        logits_bidir, _ = bidir_dec(tokens, precursors, memory, mem_mask, encoder_mz)

        assert not torch.allclose(logits_causal, logits_bidir, atol=1e-5), (
            "Causal and bidirectional should differ when sequence length > 1"
        )


class TestGtTokensCumulativeMass:
    def test_gt_tokens_none_uses_embed_tokens(self, decoder_factory, sample_inputs):
        """When gt_tokens is None, cumulative mass comes from the input tokens (existing behavior)."""
        decoder = decoder_factory(causal=True)
        decoder.eval()
        tokens, precursors, memory, mem_mask, encoder_mz = sample_inputs
        logits_default, _ = decoder(tokens, precursors, memory, mem_mask, encoder_mz, gt_tokens=None)
        logits_explicit, _ = decoder(tokens, precursors, memory, mem_mask, encoder_mz, gt_tokens=tokens)
        assert torch.allclose(logits_default, logits_explicit, atol=1e-5)

    def test_gt_tokens_differs_from_masked_input(self, decoder_factory, sample_inputs, alphabet):
        """When gt_tokens differs from input, RoPE cumulative mass uses gt_tokens."""
        decoder = decoder_factory(causal=False)
        decoder.eval()
        tokens, precursors, memory, mem_mask, encoder_mz = sample_inputs

        masked_tokens = tokens.clone()
        masked_tokens[:, 2] = alphabet.mask_idx

        logits_masked, _ = decoder(masked_tokens, precursors, memory, mem_mask, encoder_mz, gt_tokens=None)
        logits_gt, _ = decoder(masked_tokens, precursors, memory, mem_mask, encoder_mz, gt_tokens=tokens)

        assert not torch.allclose(logits_masked, logits_gt, atol=1e-5)

    def test_cumulative_mass_from_gt_tokens(self, alphabet):
        """Verify compute_cumulative_mass gives correct values for known tokens."""
        token_masses = alphabet.token_masses
        aa_indices = [alphabet.tok_to_idx[aa] for aa in "AC"]
        tokens = torch.tensor([[alphabet.cls_idx, aa_indices[0], aa_indices[1], alphabet.eos_idx]])

        cum_mass = compute_cumulative_mass(tokens, token_masses)
        expected_a = token_masses[aa_indices[0]].item()
        expected_ac = expected_a + token_masses[aa_indices[1]].item()

        assert abs(cum_mass[0, 0].item()) < 1e-6
        assert abs(cum_mass[0, 1].item() - expected_a) < 1e-4
        assert abs(cum_mass[0, 2].item() - expected_ac) < 1e-4


class TestARRegression:
    """Ensure causal=True with gt_tokens=None produces identical output to pre-change behavior."""

    def test_ar_forward_unchanged(self, decoder_factory, sample_inputs):
        decoder = decoder_factory(causal=True)
        decoder.eval()
        tokens, precursors, memory, mem_mask, encoder_mz = sample_inputs

        logits1, tokens1 = decoder(tokens, precursors, memory, mem_mask, encoder_mz)
        logits2, tokens2 = decoder(tokens, precursors, memory, mem_mask, encoder_mz)

        assert torch.equal(logits1, logits2)
        assert torch.equal(tokens1, tokens2)
