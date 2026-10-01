"""Production behavior for single-direction decoder ablations."""

import pytest
import torch
from lightning import __version__ as lightning_version
from torch.nn import functional

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.outputs import InferenceOutput


@pytest.fixture(params=["n_to_c", "c_to_n"])
def single_direction_model(request, tiny_model_kwargs, mock_trainer):
    direction = request.param
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "decoder_directions": (direction,),
            "decode_direction": direction,
        }
    )
    model._trainer = mock_trainer
    model.trainer.global_step = 0
    return model


def test_single_direction_training_builds_only_active_parameters_and_uses_full_ce(
    single_direction_model, create_test_batch
):
    model = single_direction_model
    direction = model.decode_direction
    assert tuple(model.decoders) == (direction,)
    assert tuple(model.val_direction_metrics) == (direction,)
    assert tuple(model.test_direction_metrics) == (direction,)
    assert tuple(model._val_direction_outputs) == (direction,)
    assert tuple(model._test_direction_outputs) == (direction,)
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
    assert any(parameter.grad is not None for parameter in model.decoder.parameters())
    assert any(parameter.grad is not None for parameter in model.encoder.parameters())
    inactive = "c_to_n" if direction == "n_to_c" else "n_to_c"
    assert not any(name.startswith(f"decoders.{inactive}.") for name, _ in model.named_parameters())


@pytest.mark.parametrize("directions", [(), ("n_to_c", "n_to_c"), ("unknown",), "n_to_c"])
def test_decoder_directions_reject_invalid_architectures(tiny_model_kwargs, directions):
    with pytest.raises(ValueError, match="decoder_directions"):
        AlphaNovo(**{**tiny_model_kwargs, "decoder_directions": directions})


def test_reporting_direction_must_have_a_decoder(tiny_model_kwargs):
    with pytest.raises(ValueError, match=r"decode_direction.*decoder_directions"):
        AlphaNovo(**{**tiny_model_kwargs, "decoder_directions": ("c_to_n",)})


def test_single_direction_rejects_joint_gradient_diagnostic(tiny_model_kwargs):
    with pytest.raises(ValueError, match=r"gradient_cosine_interval.*both"):
        AlphaNovo(**{**tiny_model_kwargs, "decoder_directions": ("n_to_c",), "gradient_cosine_interval": 1})


def test_single_direction_candidate_pool_is_one_decoder(tiny_model_kwargs):
    with pytest.raises(ValueError, match="exceeds the fused candidate pool"):
        AlphaNovo(**{**tiny_model_kwargs, "decoder_directions": ("n_to_c",), "num_return_sequences": 2})


@pytest.mark.parametrize("prediction_method", ["greedy", "constrained"])
def test_single_direction_inference_and_validation_use_available_decoder(
    single_direction_model, create_test_batch, prediction_method
):
    model = single_direction_model.eval()
    batch = create_test_batch(batch_size=2, n_peaks=10)
    with torch.inference_mode():
        output = model.inference_step(batch, prediction_method=prediction_method)
    assert output.prediction.shape[0] == 2
    assert torch.isfinite(output.conf).all()
    expected_direction = 0 if model.decode_direction == "n_to_c" else 1
    assert torch.equal(output.chosen_direction, torch.full_like(output.chosen_direction, expected_direction))
    validation = model.validation_step(batch, 0)
    assert torch.isfinite(validation["val/valid_greedy_loss"])
    assert len(model._val_outputs) == 1
    assert len(model._val_direction_outputs[model.decode_direction]) == 1


def test_single_direction_fusion_sorts_beams_and_preserves_canonical_direction(single_direction_model):
    model = single_direction_model
    output = InferenceOutput(
        prediction=torch.tensor([[[11, 12], [13, 14]]]),
        conf=torch.tensor([[0.2, 0.8]]),
        token_scores=torch.tensor([[[0.1, 0.2], [0.7, 0.8]]]),
    )
    fused = model._fuse_direction_outputs({model.decode_direction: output})
    assert torch.equal(fused.prediction, torch.tensor([[[13, 14]]]))
    torch.testing.assert_close(fused.token_scores, torch.tensor([[[0.7, 0.8]]]))
    expected_direction = 0 if model.decode_direction == "n_to_c" else 1
    assert fused.chosen_direction.item() == expected_direction


def test_directional_fusion_requires_exact_architecture_outputs(single_direction_model):
    with pytest.raises(ValueError, match=r"decoder.*directions"):
        single_direction_model._fuse_direction_outputs({})


def test_inactive_decoder_selection_fails_explicitly(single_direction_model):
    inactive = "c_to_n" if single_direction_model.decode_direction == "n_to_c" else "n_to_c"
    with pytest.raises(ValueError, match="decoder_directions"):
        single_direction_model._decoder_for_direction(inactive)


def test_single_direction_epoch_metrics_publish_available_decoder(single_direction_model, create_test_batch):
    model = single_direction_model.eval()
    logged = {}

    def capture_log(name, value, **_kwargs):
        logged[name] = value

    model.log = capture_log
    batch = create_test_batch(batch_size=2, n_peaks=10)
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()
    model.test_step(batch, 0)
    model.on_test_epoch_end()
    direction = model.decode_direction
    inactive = "c_to_n" if direction == "n_to_c" else "n_to_c"
    assert any(name.startswith(f"val/{direction}/") for name in logged)
    assert any(name.startswith(f"test/{direction}/") for name in logged)
    assert not any(name.startswith((f"val/{inactive}/", f"test/{inactive}/")) for name in logged)
    assert not model._val_outputs
    assert not model._test_outputs


def test_single_direction_checkpoint_roundtrip_and_architecture_mismatch(single_direction_model, tmp_path):
    model = single_direction_model
    checkpoint = {
        "state_dict": model.state_dict(),
        "hyper_parameters": dict(model.hparams),
        "pytorch-lightning_version": lightning_version,
    }
    model.on_save_checkpoint(checkpoint)
    assert checkpoint["alphanovo_decoder_directions"] == (model.decode_direction,)
    path = tmp_path / "single.ckpt"
    torch.save(checkpoint, path)
    loaded = AlphaNovo.load_from_checkpoint(path, alphabet=model.alphabet, weights_only=False)
    assert tuple(loaded.decoders) == (model.decode_direction,)
    assert loaded.decoder_directions == (model.decode_direction,)
    with pytest.raises(ValueError, match="decoder architecture mismatch"):
        AlphaNovo.load_from_checkpoint(
            path,
            alphabet=model.alphabet,
            decoder_directions=("n_to_c", "c_to_n"),
            weights_only=False,
        )
