"""Inference comparisons must use the same completed checkpoint."""

from types import SimpleNamespace

import pytest

from experiments.ablations.figures.run import validate_inference_checkpoints


@pytest.mark.parametrize("family", ["inference/directions", "inference/beam_search"])
def test_inference_comparisons_reject_a_replaced_checkpoint(family):
    checkpoint = {"path": "/checkpoints/baseline.ckpt", "exists": True, "size_bytes": 100, "mtime_ns": 123}
    panel = SimpleNamespace(
        reference="baseline",
        metadata={
            "species": {alias: {"manifest_checkpoint": dict(checkpoint)} for alias in ("baseline", "comparison")}
        },
    )
    validate_inference_checkpoints(panel, family)
    panel.metadata["species"]["comparison"]["manifest_checkpoint"]["mtime_ns"] += 1
    with pytest.raises(ValueError, match="Inference checkpoint differs"):
        validate_inference_checkpoints(panel, family)
    validate_inference_checkpoints(panel, "training")
