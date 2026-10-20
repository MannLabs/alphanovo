"""Single-direction decoder ablations preserve inference and training behavior."""

import pytest
import torch
from omegaconf import OmegaConf
from torch.nn import functional

from alphanovo.model.alphanovo import AlphaNovo


@pytest.mark.parametrize(
    ("directions", "expected"),
    [
        (("n_to_c", "c_to_n"), ("n_to_c", "c_to_n")),
        (("n_to_c",), ("n_to_c",)),
        (["c_to_n"], ("c_to_n",)),
        (["c_to_n", "n_to_c"], ("n_to_c", "c_to_n")),
        (OmegaConf.create(["c_to_n", "n_to_c"]), ("n_to_c", "c_to_n")),
    ],
)
def test_inference_decoder_selection_keeps_canonical_order(alphanovo_model, directions, expected):
    alphanovo_model.set_inference_decoder_directions(directions)

    assert alphanovo_model.inference_decoder_directions == expected
    assert alphanovo_model.decoder_directions == ("n_to_c", "c_to_n")
    alphanovo_model.set_inference_decoder_directions(("n_to_c", "c_to_n"))
    assert alphanovo_model.inference_decoder_directions == ("n_to_c", "c_to_n")


@pytest.mark.parametrize(
    ("directions", "exception_type", "message"),
    [
        (None, TypeError, "sequence"),
        ("n_to_c", TypeError, "sequence"),
        ({"n_to_c"}, TypeError, "sequence"),
        ([], ValueError, "nonempty"),
        (("n_to_c", "n_to_c"), ValueError, "unique"),
        (("invalid",), ValueError, "subset"),
        (("n_to_c", "invalid"), ValueError, "subset"),
    ],
)
def test_inference_decoder_selection_rejects_invalid_directions(alphanovo_model, directions, exception_type, message):
    with pytest.raises(exception_type, match=message):
        alphanovo_model.set_inference_decoder_directions(directions)

    assert alphanovo_model.inference_decoder_directions == ("n_to_c", "c_to_n")


@pytest.mark.parametrize(("trained_direction", "unavailable_direction"), [("n_to_c", "c_to_n"), ("c_to_n", "n_to_c")])
def test_inference_decoder_selection_rejects_unavailable_direction(
    tiny_model_kwargs, trained_direction, unavailable_direction
):
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "decoder_directions": (trained_direction,),
            "decode_direction": trained_direction,
        }
    )

    with pytest.raises(ValueError, match="unavailable in checkpoint"):
        model.set_inference_decoder_directions((unavailable_direction,))

    assert model.inference_decoder_directions == (trained_direction,)


@pytest.mark.parametrize("direction", ["n_to_c", "c_to_n"])
def test_inference_decoder_selection_rejects_insufficient_candidates(tiny_model_kwargs, direction):
    model = AlphaNovo(**{**tiny_model_kwargs, "n_beams": 2, "num_return_sequences": 3})

    with pytest.raises(ValueError, match="exceeds the fused candidate pool"):
        model.set_inference_decoder_directions((direction,))

    assert model.inference_decoder_directions == ("n_to_c", "c_to_n")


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
