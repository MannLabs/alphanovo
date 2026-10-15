"""Behavioral checks for removing mass RoPE from attention."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from alphanovo.model.rope import (
    CachedDecoderState,
    MassBasis,
    RoPEDecoderLayer,
    RoPEEncoderLayer,
    negate_rope,
)


def _plain_attention(q, k, v, output_projection, n_head, mask=None, *, causal=False):
    batch, length, dim = q.shape
    q = q.reshape(batch, length, n_head, dim // n_head).transpose(1, 2)
    k = k.reshape(batch, -1, n_head, dim // n_head).transpose(1, 2)
    v = v.reshape(batch, -1, n_head, dim // n_head).transpose(1, 2)
    attention_mask = None if mask is None else (~mask[:, None, None, :])
    attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=causal)
    return output_projection(attended.transpose(1, 2).reshape(batch, length, dim))


def _plain_decoder(layer, tgt, memory, mask):
    normalized = layer.norm1(tgt)
    tgt = tgt + _plain_attention(
        layer.self_q(normalized),
        layer.self_k(normalized),
        layer.self_v(normalized),
        layer.self_o,
        layer.n_head,
        causal=True,
    )
    normalized = layer.norm2(tgt)
    tgt = tgt + _plain_attention(
        layer.cross_q(normalized),
        layer.cross_k(memory),
        layer.cross_v(memory),
        layer.cross_o,
        layer.n_head,
        mask,
    )
    return tgt + layer.ffn(layer.norm3(tgt))


@pytest.fixture
def attention_inputs():
    return (
        torch.randn(2, 3, 32, requires_grad=True),
        torch.randn(2, 5, 32, requires_grad=True),
        torch.tensor([[False, False, False, True, True], [False, False, False, False, True]]),
        torch.tensor([[0.0, 71.0, 128.0], [0.0, 87.0, 184.0]]),
        torch.tensor([[100.0, 180.0, 340.0, 0.0, 0.0], [90.0, 160.0, 270.0, 450.0, 0.0]]),
    )


def test_zero_rotary_encoder_matches_content_attention_and_gradients(attention_inputs):
    _, memory, mask, _, mz = attention_inputs
    basis = MassBasis(0)
    layer = RoPEEncoderLayer(32, 4, 64, 0.0, "gelu")
    normalized = layer.norm1(memory)
    residual = memory + _plain_attention(
        layer.w_q(normalized),
        layer.w_k(normalized),
        layer.w_v(normalized),
        layer.w_o,
        4,
        mask,
    )
    expected = residual + layer.ffn(layer.norm2(residual))
    rotary = basis(mz)
    actual = layer(memory, rotary, negate_rope(rotary), mask)
    torch.testing.assert_close(actual, expected)
    actual_gradients = torch.autograd.grad(actual.square().sum(), (memory, layer.w_q.weight), retain_graph=True)
    expected_gradients = torch.autograd.grad(expected.square().sum(), (memory, layer.w_q.weight))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("geometry", ["parity", "multislope"])
def test_zero_rotary_decoder_matches_content_attention_and_cached_steps(attention_inputs, geometry):
    tgt, memory, mask, mass, mz = attention_inputs
    basis = MassBasis(0)
    layer = RoPEDecoderLayer(32, 4, 64, 0.0, "gelu", cross_attn_geometry_mode=geometry)
    query_rope, key_rope = basis(mass), basis(mz)
    actual = layer(
        tgt,
        memory,
        query_rope,
        negate_rope(query_rope),
        query_rope,
        negate_rope(query_rope),
        key_rope,
        mask,
        cross_rope_k_charge2=basis(2 * mz),
    )
    expected = _plain_decoder(layer, tgt, memory, mask)
    torch.testing.assert_close(actual, expected)
    actual_gradients = torch.autograd.grad(actual.square().sum(), (tgt, memory), retain_graph=True)
    expected_gradients = torch.autograd.grad(expected.square().sum(), (tgt, memory))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)

    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    cached_outputs = []
    for start, stop in [(0, 2), (2, 3)]:
        query_rope = basis(mass[:, start:stop])
        state = CachedDecoderState(
            query_rope,
            negate_rope(query_rope),
            key_rope if start == 0 else None,
            basis(2 * mz) if start == 0 else None,
            cache,
        )
        cached_outputs.append(layer.forward_cached(tgt[:, start:stop], memory, state, mask, 0))
    torch.testing.assert_close(torch.cat(cached_outputs, dim=1), expected, atol=1e-6, rtol=1e-5)
