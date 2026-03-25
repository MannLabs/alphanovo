"""Tests for MaskGIT iterative inference."""

from unittest.mock import MagicMock

import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig


@pytest.fixture
def maskgit_model(alphabet):
    """Create a tiny MaskGIT model for inference testing."""
    model = AlphaNovo(
        dim_model=16,
        n_head=2,
        n_layers=1,
        dim_feedforward=32,
        max_length=20,
        alphabet=alphabet,
        decoding_strategy="maskgit",
        maskgit_length_head_hidden_dim=16,
        maskgit_num_decode_iterations=5,
        context_config=ContextConfig(enabled=False),
    )
    trainer = MagicMock()
    trainer.precision = "32-true"
    trainer.world_size = 1
    model._trainer = trainer
    model.eval()
    return model


@pytest.fixture
def inference_batch(alphabet):
    """Create a minimal batch for inference testing."""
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


class TestMaskGITDecode:
    def test_produces_predictions(self, maskgit_model, inference_batch):
        with torch.no_grad():
            output = maskgit_model.inference_step(inference_batch)
        assert output.prediction is not None
        assert output.prediction.shape[0] == 2

    def test_produces_confidence(self, maskgit_model, inference_batch):
        with torch.no_grad():
            output = maskgit_model.inference_step(inference_batch)
        assert output.conf is not None
        assert output.conf.shape == (2,)
        assert (output.conf >= 0).all()

    def test_produces_aa_scores(self, maskgit_model, inference_batch):
        with torch.no_grad():
            output = maskgit_model.inference_step(inference_batch)
        assert output.aa_scores is not None
        assert output.aa_scores.shape[0] == 2
        assert (output.aa_scores >= 0).all()
        assert (output.aa_scores <= 1).all()

    def test_preserves_gt_tokens(self, maskgit_model, inference_batch):
        with torch.no_grad():
            output = maskgit_model.inference_step(inference_batch)
        assert output.gt_tokens is not None
        assert torch.equal(output.gt_tokens, inference_batch["gt_tokens"])

    def test_preserves_spec_idx(self, maskgit_model, inference_batch):
        with torch.no_grad():
            output = maskgit_model.inference_step(inference_batch)
        assert output.spec_idx is not None
        assert torch.equal(output.spec_idx, inference_batch["spec_idx"])

    def test_predictions_are_valid_tokens(self, maskgit_model, inference_batch, alphabet):
        with torch.no_grad():
            output = maskgit_model.inference_step(inference_batch)
        pred = output.prediction
        assert (pred >= 0).all()
        assert (pred < alphabet.vocab_size).all()

    def test_no_mask_tokens_in_output(self, maskgit_model, inference_batch, alphabet):
        """After iterative decoding, no <mask> tokens should remain in predictions."""
        with torch.no_grad():
            output = maskgit_model.inference_step(inference_batch)
        pred = output.prediction
        non_pad = pred != alphabet.padding_idx
        assert not (pred[non_pad] == alphabet.mask_idx).any(), "Mask tokens should not remain in predictions"

    def test_deterministic_in_eval(self, maskgit_model, inference_batch):
        """Two inference calls should produce the same result in eval mode."""
        with torch.no_grad():
            out1 = maskgit_model.inference_step(inference_batch)
            out2 = maskgit_model.inference_step(inference_batch)
        assert torch.equal(out1.prediction, out2.prediction)
        assert torch.allclose(out1.conf, out2.conf)


class TestInferenceOutputIntegration:
    def test_to_cpu(self, maskgit_model, inference_batch):
        with torch.no_grad():
            output = maskgit_model.inference_step(inference_batch)
        cpu_output = output.to_cpu()
        assert cpu_output.aa_scores is not None
        assert cpu_output.aa_scores.device == torch.device("cpu")
        assert cpu_output.prediction.device == torch.device("cpu")
