"""Behavioral checks for removing mass RoPE from attention."""

import math

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

import alphanovo.model.rope as rope_module
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.encoder import SpectrumEncoder
from alphanovo.model.losses.fragment_annotation import FragmentAnnotationHead, FragmentRetrievalInputs
from alphanovo.model.rope import (
    CachedDecoderState,
    MassBasis,
    RoPEDecoderLayer,
    RoPEEncoderLayer,
    apply_multislope_cross_attn_rope_packed,
    apply_rope,
    apply_rope_split_packed,
    build_cross_attn_head_group_ids,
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
    assert cache.self_attention_cache.get_seq_length() == 3
    assert cache.cross_attention_cache.get_seq_length() == 5


@pytest.mark.parametrize("geometry", ["parity", "multislope"])
def test_zero_rotary_packed_queries_and_keys_keep_content_and_gradients(geometry):
    q = torch.randn(7, 4, 8, requires_grad=True)
    k = torch.randn(9, 4, 8, requires_grad=True)
    basis = MassBasis(0)
    query_rope, key_rope = basis(torch.arange(7)), basis(torch.arange(9))
    if geometry == "parity":
        actual_q, actual_k = apply_rope_split_packed(q, k, query_rope, negate_rope(query_rope), key_rope)
    else:
        actual_q, actual_k = apply_multislope_cross_attn_rope_packed(
            q,
            k,
            query_rope,
            negate_rope(query_rope),
            key_rope,
            key_rope,
            build_cross_attn_head_group_ids(4),
        )
    torch.testing.assert_close(actual_q, q)
    torch.testing.assert_close(actual_k, k)
    actual_q.sum().backward()
    actual_k.sum().backward()
    torch.testing.assert_close(q.grad, torch.ones_like(q))
    torch.testing.assert_close(k.grad, torch.ones_like(k))


@pytest.mark.parametrize("geometry", ["parity", "multislope"])
def test_zero_rotary_retrieval_uses_unrotated_decoder_projections(attention_inputs, geometry):
    tgt, memory, mask, mass, mz = attention_inputs
    layer = RoPEDecoderLayer(32, 4, 64, 0.0, "gelu", cross_attn_geometry_mode=geometry)
    inputs = FragmentRetrievalInputs(
        cross_tgt=tgt,
        memory=memory,
        step_mass=mass,
        memory_padding_mask=mask,
        encoder_mz=mz,
        fragment_numbers=torch.ones_like(mz, dtype=torch.long),
        gt_tokens=torch.ones_like(mass, dtype=torch.long),
        decoder_layer=layer,
        mass_basis=MassBasis(0),
        peak_token_start_idx=0,
        padding_idx=0,
        cls_idx=1,
        eos_idx=2,
    )
    q, k = FragmentAnnotationHead._project_retrieval_qk(inputs, memory, mz)
    torch.testing.assert_close(q, layer.cross_q(tgt).reshape(2, 3, 4, 8))
    torch.testing.assert_close(k, layer.cross_k(memory).reshape(2, 5, 4, 8))
    (q.square().sum() + k.square().sum()).backward()
    assert layer.cross_q.weight.grad.abs().sum() > 0
    assert layer.cross_k.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("factor", [-0.1, 1.1, float("nan"), float("inf")])
@pytest.mark.parametrize("component", ["encoder", "decoder"])
def test_rotary_fraction_rejects_out_of_range_values(alphabet, factor, component):
    factory = SpectrumEncoder if component == "encoder" else PeptideDecoder
    kwargs = {} if component == "encoder" else {"alphabet": alphabet}
    with pytest.raises(ValueError, match="partial_rotary_factor"):
        factory(dim_model=32, n_head=4, partial_rotary_factor=factor, **kwargs)


@pytest.mark.parametrize("factor", [0.0, 0.5, 1.0])
def test_rotary_fraction_real_model_keeps_embeddings_and_two_pseudopeaks(alphabet, create_test_batch, factor):
    encoder = SpectrumEncoder(
        dim_model=32,
        n_head=4,
        n_layers=1,
        dim_feedforward=64,
        partial_rotary_factor=factor,
        use_precursor_pseudo_peak=True,
        use_precursor_pseudo_peak_charge2=True,
    )
    decoder = PeptideDecoder(
        dim_model=32,
        n_head=4,
        n_layers=1,
        dim_feedforward=64,
        alphabet=alphabet,
        partial_rotary_factor=factor,
        cross_attn_geometry_mode="multislope",
    )
    batch = create_test_batch(batch_size=2, n_peaks=10)
    memory, mask, mz, _ = encoder(batch["spectra"], precursors=batch["precursors"])
    assert memory.shape[1] == batch["spectra"].shape[1] + 3
    assert encoder.peak_token_start_idx == 3
    logits = decoder(batch["gt_tokens"], batch["precursors"], memory, mask, mz).logits
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    for component in (encoder, decoder):
        for name, parameter in component.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad).all(), name
    assert decoder.aa_encoder.weight.grad.abs().sum() > 0
    assert decoder.pos_embedding.weight.grad.abs().sum() > 0
    assert encoder.precursor_peak_intensity.grad.abs().sum() > 0
    assert encoder.precursor_peak_intensity_charge2.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (0.0, [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]),
        (0.5, [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]),
        (1.0, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
    ],
)
def test_rotary_fraction_rotates_only_selected_content_channels(factor, expected):
    encoder = SpectrumEncoder(
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        partial_rotary_factor=factor,
        rope_lambda_max=2 * math.pi,
        rope_lambda_min=2 * math.pi,
    )
    content = torch.tensor([[[[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]]]])
    rotated = apply_rope(content, encoder.mass_basis(torch.tensor([[math.pi / 2]])))
    torch.testing.assert_close(rotated, torch.tensor(expected).reshape(1, 1, 1, 8), atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(
    not torch.cuda.is_available() or rope_module.flash_attn_varlen_func is None,
    reason="Requires CUDA and flash-attn for real packed attention",
)
def test_zero_rotary_flash_varlen_matches_padded_model(alphabet, create_test_batch):
    encoder_kwargs = {
        "dim_model": 32,
        "n_head": 4,
        "dim_feedforward": 64,
        "n_layers": 1,
        "partial_rotary_factor": 0.0,
        "use_precursor_pseudo_peak": True,
        "use_precursor_pseudo_peak_charge2": True,
    }
    padded_encoder = SpectrumEncoder(**encoder_kwargs).cuda()
    packed_encoder = SpectrumEncoder(**encoder_kwargs, varlen=True).cuda()
    packed_encoder.load_state_dict(padded_encoder.state_dict())
    decoder = PeptideDecoder(
        dim_model=32,
        n_head=4,
        dim_feedforward=64,
        n_layers=1,
        alphabet=alphabet,
        partial_rotary_factor=0.0,
        cross_attn_geometry_mode="multislope",
    ).cuda()
    batch = create_test_batch(batch_size=2, n_peaks=10)
    spectra, precursors, tokens = (batch[key].cuda() for key in ("spectra", "precursors", "gt_tokens"))
    memory, mask, mz, _ = padded_encoder(spectra, precursors=precursors)
    expected = decoder(tokens, precursors, memory, mask, mz).logits
    memory, mask, mz, packed = packed_encoder(spectra, precursors=precursors)
    actual = decoder(tokens, precursors, memory, mask, mz, packed_encoder=packed).logits
    torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
    actual.square().mean().backward()
    for component in (packed_encoder, decoder):
        for name, parameter in component.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad).all(), name
