"""Tests for MaskGIT configuration guard rails."""

import pytest

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig
from alphanovo.tokenizers import Alphabet


@pytest.fixture
def base_kwargs(alphabet):
    return {
        "dim_model": 16,
        "n_head": 2,
        "n_layers": 1,
        "dim_feedforward": 32,
        "max_length": 20,
        "alphabet": alphabet,
        "context_config": ContextConfig(enabled=False),
        "decoding_strategy": "maskgit",
        "maskgit_length_head_hidden_dim": 16,
    }


class TestMaskGITGuardRails:
    def test_reverse_raises(self, base_kwargs):
        alphabet = Alphabet(reverse=True)
        with pytest.raises(ValueError, match="incompatible with reverse"):
            AlphaNovo(**{**base_kwargs, "alphabet": alphabet})

    def test_token_dropout_raises(self, base_kwargs):
        with pytest.raises(ValueError, match="incompatible with token_dropout"):
            AlphaNovo(**{**base_kwargs, "token_dropout": 0.1})

    def test_varlen_raises(self, base_kwargs):
        with pytest.raises(ValueError, match="does not yet support varlen"):
            AlphaNovo(**{**base_kwargs, "varlen": True})

    def test_valid_maskgit_config(self, base_kwargs):
        model = AlphaNovo(**base_kwargs)
        assert model.decoding_strategy == "maskgit"
        assert model.decoder.causal is False

    def test_ar_config_unaffected(self, base_kwargs):
        model = AlphaNovo(**{**base_kwargs, "decoding_strategy": "autoregressive"})
        assert model.decoding_strategy == "autoregressive"
        assert model.decoder.causal is True
        assert not hasattr(model, "length_head")
