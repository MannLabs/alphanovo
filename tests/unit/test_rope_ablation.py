"""Regressions for disabling mass RoPE."""

import pytest
import torch
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.encoder import SpectrumEncoder
from alphanovo.model.rope import MassBasis, apply_rope, compute_cumulative_mass


def test_empty_mass_basis_preserves_content_and_gradients():
    content = torch.randn(2, 3, 4, 8, requires_grad=True)
    rotary = MassBasis(0)(torch.rand(2, 3) * 1000)
    actual = apply_rope(content, rotary)

    torch.testing.assert_close(actual, content)
    actual.square().sum().backward()
    torch.testing.assert_close(content.grad, 2 * content)


@pytest.mark.parametrize("geometry", ["parity", "multislope"])
def test_zero_factor_attention_preserves_cached_logits(alphabet, create_test_batch, geometry):
    settings = {"dim_model": 32, "n_head": 4, "n_layers": 1, "dim_feedforward": 64, "partial_rotary_factor": 0.0}
    encoder = SpectrumEncoder(**settings)
    decoder = PeptideDecoder(**settings, alphabet=alphabet, cross_attn_geometry_mode=geometry)
    batch = create_test_batch(batch_size=2, n_peaks=10)
    memory, mask, mz, _ = encoder(batch["spectra"])
    tokens = batch["gt_tokens"][:, :3]
    inputs = (batch["precursors"], memory, mask, mz)
    expected = decoder(tokens, *inputs).logits

    assert encoder.mass_basis(mz).shape[-1] == decoder.mass_basis(mz).shape[-1] == 0
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    prefill = decoder(tokens[:, :-1], *inputs, past_key_values=cache).logits
    increment = decoder(
        tokens[:, -1:],
        *inputs,
        past_key_values=cache,
        step_mass_last=compute_cumulative_mass(tokens, decoder.token_masses)[:, -1:],
    ).logits
    torch.testing.assert_close(torch.cat([prefill, increment], dim=1), expected, atol=1e-6, rtol=1e-5)
