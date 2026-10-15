"""Checkpoint-preserving decoder selection for inference ablations."""

import pytest
import torch
from lightning import __version__ as lightning_version

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.outputs import InferenceOutput


@pytest.fixture
def joint_checkpoint_model(tiny_model_kwargs, mock_trainer, tmp_path):
    source = AlphaNovo(**tiny_model_kwargs)
    checkpoint = {
        "state_dict": source.state_dict(),
        "hyper_parameters": dict(source.hparams),
        "pytorch-lightning_version": lightning_version,
    }
    source.on_save_checkpoint(checkpoint)
    checkpoint_path = tmp_path / "joint.ckpt"
    torch.save(checkpoint, checkpoint_path)
    model = AlphaNovo.load_from_checkpoint(checkpoint_path, alphabet=source.alphabet, weights_only=False)
    model._trainer = mock_trainer
    model.trainer.global_step = 0
    return model.eval()


@pytest.mark.parametrize("direction", ["n_to_c", "c_to_n"])
@pytest.mark.parametrize("prediction_method", ["greedy", "constrained"])
def test_joint_checkpoint_predict_executes_only_selected_decoder_and_keeps_weights(
    joint_checkpoint_model, create_test_batch, direction, prediction_method
):
    model = joint_checkpoint_model
    before = {key: value.clone() for key, value in model.state_dict().items()}
    calls = dict.fromkeys(("encoder", "n_to_c", "c_to_n"), 0)

    def count(name):
        def hook(*_args):
            calls[name] += 1

        return hook

    handles = [model.encoder.register_forward_hook(count("encoder"))]
    handles.extend(decoder.register_forward_hook(count(name)) for name, decoder in model.decoders.items())
    model.set_inference_decoder_directions((direction,))
    model.prediction_method = prediction_method
    batch = create_test_batch(batch_size=2, n_peaks=10)
    with torch.inference_mode():
        output = model.predict_step(batch)
    for handle in handles:
        handle.remove()

    inactive = "c_to_n" if direction == "n_to_c" else "n_to_c"
    assert calls["encoder"] == 1
    assert calls[direction] > 0
    assert calls[inactive] == 0
    assert torch.equal(output.gt_tokens, batch["gt_tokens"])
    expected = 0 if direction == "n_to_c" else 1
    assert torch.equal(output.chosen_direction, torch.full_like(output.chosen_direction, expected))
    assert model.decoder_directions == ("n_to_c", "c_to_n")
    assert tuple(model.decoders) == ("n_to_c", "c_to_n")
    assert "inference_decoder_directions" not in model.hparams
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value)
    checkpoint = {}
    model.on_save_checkpoint(checkpoint)
    assert checkpoint["alphanovo_decoder_directions"] == ("n_to_c", "c_to_n")


def test_inference_selection_leaves_training_validation_and_test_directions_intact(
    joint_checkpoint_model, create_test_batch
):
    model = joint_checkpoint_model
    model.set_inference_decoder_directions(("c_to_n",))
    batch = create_test_batch(batch_size=2, n_peaks=10)
    model.training_step(batch).backward()
    for decoder in model.decoders.values():
        assert any(parameter.grad is not None for parameter in decoder.parameters())
    validation = model.validation_step(batch, 0)
    assert torch.isfinite(validation["val/valid_greedy_loss"])
    model.test_step(batch, 0)
    assert all(len(rows) == 1 for rows in model._val_direction_outputs.values())
    assert all(len(rows) == 1 for rows in model._test_direction_outputs.values())
    assert tuple(model.val_direction_metrics) == ("n_to_c", "c_to_n")
    assert tuple(model.test_direction_metrics) == ("n_to_c", "c_to_n")


@pytest.mark.parametrize("directions", [(), ("n_to_c", "n_to_c"), ("unknown",), "n_to_c", 1])
def test_inference_selection_rejects_invalid_directions(joint_checkpoint_model, directions):
    with pytest.raises(ValueError, match="Inference decoder directions"):
        joint_checkpoint_model.set_inference_decoder_directions(directions)
    assert joint_checkpoint_model.inference_decoder_directions == ("n_to_c", "c_to_n")


def test_inference_selection_rejects_unavailable_checkpoint_decoder(tiny_model_kwargs):
    model = AlphaNovo(**{**tiny_model_kwargs, "decoder_directions": ("n_to_c",)})
    with pytest.raises(ValueError, match="unavailable in checkpoint"):
        model.set_inference_decoder_directions(("c_to_n",))
    assert model.inference_decoder_directions == ("n_to_c",)


def test_inference_selection_is_canonical_and_null_restores_all_decoders(joint_checkpoint_model):
    model = joint_checkpoint_model
    model.set_inference_decoder_directions(("c_to_n", "n_to_c"))
    assert model.inference_decoder_directions == ("n_to_c", "c_to_n")
    model.set_inference_decoder_directions(("c_to_n",))
    model.set_inference_decoder_directions(None)
    assert model.inference_decoder_directions == model.decoder_directions


def test_inference_selection_rejects_return_count_exceeding_active_pool(tiny_model_kwargs):
    model = AlphaNovo(**{**tiny_model_kwargs, "n_beams": 2, "num_return_sequences": 3})
    with pytest.raises(ValueError, match="exceeds the fused candidate pool"):
        model.set_inference_decoder_directions(("n_to_c",))
    assert model.inference_decoder_directions == ("n_to_c", "c_to_n")


def test_selected_fusion_keeps_canonical_tie_breaking_and_validates_exact_directions(joint_checkpoint_model):
    model = joint_checkpoint_model
    outputs = {
        "c_to_n": InferenceOutput(prediction=torch.tensor([[3, 4]]), conf=torch.tensor([0.8])),
        "n_to_c": InferenceOutput(prediction=torch.tensor([[1, 2]]), conf=torch.tensor([0.8])),
    }
    fused = model._fuse_direction_outputs(outputs, decoder_directions=("c_to_n", "n_to_c"))
    assert torch.equal(fused.prediction, outputs["n_to_c"].prediction)
    assert fused.chosen_direction.item() == 0
    reverse = model._fuse_direction_outputs({"c_to_n": outputs["c_to_n"]}, decoder_directions=("c_to_n",))
    assert torch.equal(reverse.prediction, outputs["c_to_n"].prediction)
    assert reverse.chosen_direction.item() == 1
    with pytest.raises(ValueError, match="must match"):
        model._fuse_direction_outputs(outputs, decoder_directions=("c_to_n",))
    with pytest.raises(ValueError, match="must match"):
        model._fuse_direction_outputs({}, decoder_directions=("c_to_n",))
