"""Tests for experiment context integration.

These tests validate that:
1. collator constructs BatchDict['context'] from a provided context_map
   and dataset-provided experiment_id values.
2. DeNovoDataModule merges data paths, builds a context map, and forwards it to
   collate when enabled via the data config.
3. AlphaNovo consumes BatchDict['context'] and it influences outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from alphanovo.dataset.collate import CustomCollator
from alphanovo.dataset.dataset import UniformSpectraDataset
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.tokenizers import Alphabet


def _make_context_json(tmp_path: Path, mapping: dict[str, list[float]]) -> Path:
    p = tmp_path / "contexts.json"
    p.write_text(json.dumps(mapping))
    return p


def test_custom_collate_builds_context_from_map(alphabet: Alphabet) -> None:
    # Use a single small HDF from test_data and request experiment_id
    ds_path = Path("tests/test_data/Homo_sapiens.hdf").resolve()
    ds = UniformSpectraDataset(str(ds_path), n_peaks=16, include_experiment_id=True)

    batch = [ds[0], ds[1]]
    # Build a simple context map keyed by file stem
    cdim = 3
    ctx_map = {ds_path.stem: torch.arange(cdim).float()}

    out = CustomCollator(alphabet=alphabet, context_map=ctx_map)(batch)

    assert "context" in out, "collate should attach 'context' when context_map is provided"
    assert out["context"].shape == (len(batch), cdim)
    # Each item comes from the same file in this test, so rows should be equal
    assert torch.allclose(out["context"][0], out["context"][1])


def test_datamodule_builds_context_map_and_passes_to_collate(tmp_path: Path, alphabet: Alphabet) -> None:
    data_root = Path("tests/test_data").resolve()
    # Create a mock JSON mapping for all three toy libraries in test_data
    mapping = {
        "Homo_sapiens": [0.1, 0.2, 0.3],
        "Mus_musculus": [0.4, 0.5, 0.6],
        "Apis_mellifera": [0.7, 0.8, 0.9],
    }
    json_path = _make_context_json(tmp_path, mapping)

    dm = DeNovoDataModule(
        train_paths=str(data_root),
        valid_paths=str(data_root),
        test_paths=None,
        dataset_type="spectra",  # merges libraries; ensures experiment_id is available when enabled
        n_peaks=16,
        alphabet=alphabet,
        context_enable=True,
        context_json_path=str(json_path),
    )

    dm.setup(stage="fit")

    # Collate should carry a context_map when enabled
    assert hasattr(dm, "collate_fn")
    assert callable(dm.collate_fn)

    # CustomCollator stores context_map as an attribute
    cmap = dm.collate_fn.context_map
    assert isinstance(cmap, dict), "Context map should be a dict"
    assert cmap, "Context map should be built in setup()"
    for k in mapping:
        assert k in cmap

    # Datasets should include experiment_id when context is enabled; spot-check first item
    assert dm.train_dataset is not None
    sample = dm.train_dataset[0]
    assert "experiment_id" in sample


def test_alphanovo_uses_context_to_influence_outputs(alphabet: Alphabet) -> None:
    # Tiny model
    model = AlphaNovo(
        alphabet=alphabet,
        dim_model=8,
        n_head=2,
        n_layers=1,
        dim_feedforward=16,
        max_length=10,
        num_return_sequences=1,
    )

    # Minimal synthetic batch
    B, P, Dspec = 2, 5, 2
    batch = {
        "spectra": torch.zeros(B, P, Dspec),
        "precursors": torch.zeros(B, 3),
        "gt_tokens": torch.zeros(B, 1, dtype=torch.long),
        "spec_idx": torch.arange(B),
    }

    # Baseline without context
    out_base = model.inference_step(batch, prediction_method="greedy")

    # Provide context with same dimensionality as dim_model and make projection identity
    ctx = torch.ones(B, model.dim_model)
    # Trigger lazy init
    _ = model._apply_context(torch.zeros(B, P + 1, model.dim_model), ctx)
    with torch.no_grad():
        model.context_proj.weight.zero_()
        model.context_proj.bias.zero_()
        # Make it identity on the first dim_model inputs
        model.context_proj.weight.copy_(torch.eye(model.dim_model))

    batch_with_ctx = dict(batch)
    batch_with_ctx["context"] = ctx
    out_ctx = model.inference_step(batch_with_ctx, prediction_method="greedy")

    # With non-zero context and identity proj, outputs should differ from baseline
    assert not torch.allclose(out_base.logits, out_ctx.logits)

