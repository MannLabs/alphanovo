"""The selected-checkpoint pilot binds weights to the inference vocabulary."""

import json

import pytest
import torch

from alphanovo.tokenizers.tokenizers import Alphabet
from experiments.ablations.isolation_window.pilot import checkpoint_identity, digest


@pytest.fixture
def selected_checkpoint(tmp_path):
    alphabet = Alphabet()
    alphabet_path = tmp_path / "alphabet.json"
    alphabet_path.write_text(json.dumps({"tokens": alphabet.tokens}))
    checkpoint = {
        "global_step": 123,
        "epoch": 4,
        "alphanovo_decoder_directions": ("n_to_c", "c_to_n"),
        "state_dict": {
            f"decoders.{direction}.token_masses": alphabet.token_masses for direction in ("n_to_c", "c_to_n")
        },
    }
    path = tmp_path / "selected.ckpt"
    torch.save(checkpoint, path)
    return path, alphabet_path, checkpoint


def test_selected_checkpoint_records_actual_progress_without_ablation_claim(selected_checkpoint):
    path, alphabet_path, _ = selected_checkpoint
    result = checkpoint_identity(path, digest(path), alphabet_path)
    assert result["global_step"] == 123
    assert result["epoch"] == 4
    assert "optimizer_boundary" not in result


def test_replaced_checkpoint_rejected(selected_checkpoint):
    path, alphabet_path, _ = selected_checkpoint
    with pytest.raises(ValueError, match="digest differs"):
        checkpoint_identity(path, "0" * 64, alphabet_path)


def test_same_size_reordered_vocabulary_rejected(selected_checkpoint):
    path, alphabet_path, _ = selected_checkpoint
    tokens = Alphabet().tokens.copy()
    tokens[-1], tokens[-2] = tokens[-2], tokens[-1]
    alphabet_path.write_text(json.dumps({"tokens": tokens}))
    with pytest.raises(ValueError, match="alphabet differs"):
        checkpoint_identity(path, digest(path), alphabet_path)


def test_checkpoint_mass_drift_rejected(selected_checkpoint):
    path, alphabet_path, checkpoint = selected_checkpoint
    checkpoint["state_dict"]["decoders.n_to_c.token_masses"] = Alphabet().token_masses + 1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="token masses differ"):
        checkpoint_identity(path, digest(path), alphabet_path)
