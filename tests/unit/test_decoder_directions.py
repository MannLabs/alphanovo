"""Single-direction decoder ablations preserve inference and training behavior."""

import pytest
import torch
from lightning import __version__ as lightning_version
from omegaconf import OmegaConf
from torch.nn import functional

from alphanovo.model.alphanovo import AlphaNovo


@pytest.mark.parametrize(
    ("directions", "expected"),
    [
        ("both", ("n_to_c", "c_to_n")),
        ("n_to_c", ("n_to_c",)),
        ("c_to_n", ("c_to_n",)),
    ],
)
@pytest.mark.parametrize("selection", ["construction", "inference"])
def test_decoder_selection_resolves_strings(tiny_model_kwargs, directions, expected, selection):
    alphanovo_model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "decoder_directions": directions if selection == "construction" else "both",
        }
    )
    alphanovo_model.set_inference_decoder_directions(directions)

    assert alphanovo_model.inference_decoder_directions == expected
    assert tuple(alphanovo_model.decoders) == (expected if selection == "construction" else ("n_to_c", "c_to_n"))
    assert alphanovo_model.hparams.decoder_directions == (directions if selection == "construction" else "both")


@pytest.mark.parametrize(
    "directions",
    [None, {"n_to_c"}, [], ["n_to_c"], ("n_to_c", "c_to_n"), OmegaConf.create(["n_to_c", "c_to_n"]), "invalid", ""],
)
@pytest.mark.parametrize("selection", ["construction", "inference"])
def test_decoder_selection_rejects_invalid_directions(alphanovo_model, tiny_model_kwargs, directions, selection):
    if selection == "construction":
        with pytest.raises(ValueError, match="decoder_directions must be"):
            AlphaNovo(**{**tiny_model_kwargs, "decoder_directions": directions})
    else:
        with pytest.raises(ValueError, match="unavailable in checkpoint"):
            alphanovo_model.set_inference_decoder_directions(directions)

    assert alphanovo_model.inference_decoder_directions == ("n_to_c", "c_to_n")


@pytest.mark.parametrize(
    ("trained_direction", "unavailable_direction"),
    [("n_to_c", "c_to_n"), ("c_to_n", "n_to_c"), ("n_to_c", "both"), ("c_to_n", "both")],
)
def test_inference_decoder_selection_rejects_unavailable_direction(
    tiny_model_kwargs, trained_direction, unavailable_direction
):
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "decoder_directions": trained_direction,
        }
    )

    with pytest.raises(ValueError, match="unavailable in checkpoint"):
        model.set_inference_decoder_directions(unavailable_direction)

    assert model.inference_decoder_directions == (trained_direction,)


@pytest.mark.parametrize("direction", ["n_to_c", "c_to_n"])
def test_inference_decoder_selection_rejects_insufficient_candidates(tiny_model_kwargs, direction):
    model = AlphaNovo(**{**tiny_model_kwargs, "n_beams": 2, "num_return_sequences": 3})

    with pytest.raises(ValueError, match="exceeds the fused candidate pool"):
        model.set_inference_decoder_directions(direction)

    assert model.inference_decoder_directions == ("n_to_c", "c_to_n")


@pytest.mark.parametrize("direction", ["n_to_c", "c_to_n"])
def test_single_decoder_construction_rejects_insufficient_candidates(tiny_model_kwargs, direction):
    with pytest.raises(ValueError, match="exceeds the fused candidate pool"):
        AlphaNovo(
            **{
                **tiny_model_kwargs,
                "decoder_directions": direction,
                "n_beams": 2,
                "num_return_sequences": 3,
            }
        )


@pytest.mark.parametrize(
    ("selection", "expected"),
    [("both", ("n_to_c", "c_to_n")), ("n_to_c", ("n_to_c",)), ("c_to_n", ("c_to_n",))],
)
def test_checkpoint_round_trip_preserves_selection_string_and_decoder_weights(
    tiny_model_kwargs, tmp_path, selection, expected
):
    model = AlphaNovo(**{**tiny_model_kwargs, "decoder_directions": selection})
    model.set_inference_decoder_directions(expected[0])
    checkpoint = {
        "state_dict": model.state_dict(),
        "hyper_parameters": dict(model.hparams),
        "pytorch-lightning_version": lightning_version,
    }
    model.on_save_checkpoint(checkpoint)
    path = tmp_path / "model.ckpt"
    torch.save(checkpoint, path)

    loaded = AlphaNovo.load_from_checkpoint(path, alphabet=model.alphabet, weights_only=False)

    assert checkpoint["hyper_parameters"]["decoder_directions"] == selection
    assert checkpoint["alphanovo_decoder_directions"] == expected
    assert loaded.hparams.decoder_directions == selection
    assert loaded.inference_decoder_directions == loaded.decoder_directions == tuple(loaded.decoders) == expected
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)


@pytest.mark.parametrize("direction", ["n_to_c", "c_to_n"])
def test_single_direction_training_uses_full_ce_and_backpropagates(
    tiny_model_kwargs, mock_trainer, create_test_batch, direction
):
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "decoder_directions": direction,
        }
    )
    model._trainer = mock_trainer
    model.trainer.global_step = 0
    assert tuple(model.decoders) == (direction,)
    captured = {}

    def capture_decoder(_module, args, output):
        captured["targets"] = args[0]
        captured["logits"] = output.logits

    handle = model.decoders[direction].register_forward_hook(capture_decoder)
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
    for component in (model.encoder, model.decoders[direction]):
        assert any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in component.parameters()
        )


@pytest.mark.parametrize("direction", ["n_to_c", "c_to_n"])
def test_gradient_diagnostic_requires_both_decoders(tiny_model_kwargs, direction):
    with pytest.raises(ValueError, match="requires both decoder directions"):
        AlphaNovo(
            **{
                **tiny_model_kwargs,
                "decoder_directions": direction,
                "gradient_cosine_interval": 1,
            }
        )


def test_c_to_n_only_forward_requires_explicit_direction(tiny_model_kwargs, create_test_batch):
    model = AlphaNovo(**{**tiny_model_kwargs, "decoder_directions": "c_to_n"})
    batch = create_test_batch(batch_size=2, n_peaks=10)
    encoder_outputs, encoder_mask, encoder_mz = model.encode_inputs(batch["spectra"])
    inputs = {
        "input_ids": model._tokens_for_direction(batch["gt_tokens"], "c_to_n"),
        "encoder_outputs": encoder_outputs,
        "encoder_attention_mask": encoder_mask,
        "encoder_mz": encoder_mz,
        "precursors": batch["precursors"],
    }

    with pytest.raises(KeyError, match="n_to_c"):
        model(**inputs)

    output = model(**inputs, decode_direction="c_to_n")
    assert output.logits.shape == (2, inputs["input_ids"].size(1) + 1, model.alphabet.vocab_size)
