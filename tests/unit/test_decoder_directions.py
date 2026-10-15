"""Production behavior for single-direction decoder ablations."""

import pytest
import torch
from torch.nn import functional

from alphanovo.model.alphanovo import AlphaNovo


@pytest.mark.parametrize("direction", ["n_to_c", "c_to_n"])
def test_single_direction_training_uses_full_ce_and_backpropagates(
    tiny_model_kwargs, mock_trainer, create_test_batch, direction
):
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "decoder_directions": (direction,),
            "decode_direction": direction,
        }
    )
    model._trainer = mock_trainer
    model.trainer.global_step = 0
    assert tuple(model.decoders) == (direction,)
    captured = {}

    def capture_decoder(_module, args, output):
        captured["targets"] = args[0]
        captured["logits"] = output.logits

    handle = model.decoder.register_forward_hook(capture_decoder)
    batch = create_test_batch(batch_size=2, n_peaks=10)
    loss = model.training_step(batch)
    handle.remove()
    expected = functional.cross_entropy(
        captured["logits"][:, :-1].reshape(-1, model.alphabet.vocab_size),
        captured["targets"].reshape(-1),
        ignore_index=model.alphabet.padding_idx,
        label_smoothing=model.train_label_smoothing,
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    for component in (model.encoder, model.decoder):
        assert any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in component.parameters()
        )
