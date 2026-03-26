"""Tests for MaskGIT training step and length prediction head."""

from unittest.mock import MagicMock

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig


@pytest.fixture
def maskgit_model(alphabet):
    """Create a tiny MaskGIT model."""
    model = AlphaNovo(
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        max_length=20,
        alphabet=alphabet,
        decoding_strategy="maskgit",
        maskgit_length_head_hidden_dim=16,
        context_config=ContextConfig(enabled=False),
    )
    trainer = MagicMock()
    trainer.precision = "32-true"
    trainer.world_size = 1
    model._trainer = trainer
    return model


@pytest.fixture
def ar_model(alphabet):
    """Create a tiny AR model for regression comparison."""
    model = AlphaNovo(
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        max_length=20,
        alphabet=alphabet,
        decoding_strategy="autoregressive",
        context_config=ContextConfig(enabled=False),
    )
    trainer = MagicMock()
    trainer.precision = "32-true"
    trainer.world_size = 1
    model._trainer = trainer
    return model


@pytest.fixture
def mini_batch(alphabet):
    """Create a minimal batch for training."""
    batch_size, n_peaks = 2, 10
    aa_indices = [alphabet.tok_to_idx[aa] for aa in "ACDEFG"]
    gt_tokens = torch.tensor(
        [
            [alphabet.cls_idx, *aa_indices, alphabet.eos_idx],
            [alphabet.cls_idx, *aa_indices, alphabet.eos_idx],
        ]
    )
    return {
        "spectra": torch.rand(batch_size, n_peaks, 2),
        "precursors": torch.tensor([[500.0, 2.0, 250.0]] * batch_size),
        "gt_tokens": gt_tokens,
        "spec_idx": torch.arange(batch_size),
    }


class TestMaskGITModelInit:
    def test_has_length_head(self, maskgit_model):
        assert maskgit_model.length_head is not None

    def test_has_mask_schedule(self, maskgit_model):
        assert maskgit_model.mask_schedule is not None

    def test_decoder_is_bidirectional(self, maskgit_model):
        assert maskgit_model.decoder.causal is False

    def test_ar_model_no_length_head(self, ar_model):
        assert not hasattr(ar_model, "length_head")
        assert not hasattr(ar_model, "mask_schedule")
        assert ar_model.decoder.causal is True


class TestLengthHead:
    def test_output_shape(self, maskgit_model):
        latent = torch.randn(4, 16)
        logits = maskgit_model.length_head(latent)
        assert logits.shape == (4, 20)  # (B, max_length)

    def test_gradient_flows(self, maskgit_model):
        latent = torch.randn(4, 16, requires_grad=True)
        logits = maskgit_model.length_head(latent)
        loss = logits.sum()
        loss.backward()
        assert latent.grad is not None


class TestMaskGITTrainingStep:
    def test_produces_loss(self, maskgit_model, mini_batch):
        maskgit_model.train()
        loss = maskgit_model.training_step(mini_batch)
        assert loss.shape == ()
        assert loss.requires_grad
        assert loss.item() > 0

    def test_loss_is_finite(self, maskgit_model, mini_batch):
        maskgit_model.train()
        loss = maskgit_model.training_step(mini_batch)
        assert torch.isfinite(loss)

    def test_backward_pass(self, maskgit_model, mini_batch):
        maskgit_model.train()
        loss = maskgit_model.training_step(mini_batch)
        loss.backward()
        for name, param in maskgit_model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


class TestARTrainingStepUnchanged:
    def test_ar_produces_loss(self, ar_model, mini_batch):
        ar_model.train()
        loss = ar_model.training_step(mini_batch)
        assert loss.shape == ()
        assert loss.requires_grad
        assert torch.isfinite(loss)
