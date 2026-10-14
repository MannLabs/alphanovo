"""Adapt and score the full de novo population after inference completes."""

import json
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from experiments.proteobench.dda import PROTEOBENCH_COMMIT, adapt, score
from experiments.proteobench.settings import read_settings


def collect_predictions(root: Path, expected_shards: list[dict]) -> tuple[list[Path], Path]:
    """Collect only completed shards and verify population and tokenizer consistency.

    Parameters
    ----------
    root : pathlib.Path
        Benchmark artifact root.
    expected_shards : list[dict]
        Exact prepared input paths and their spectrum counts.

    Returns
    -------
    tuple
        Completed prediction CSVs and their common tokenizer map.
    """
    expected = {row["path"]: row["spectra"] for row in expected_shards}
    assert len(expected) == len(expected_shards)
    expected_spectra = sum(expected.values())
    assert expected_spectra > 0
    predictions, inputs, token_maps = [], [], []
    spectra = 0
    workers = sorted((root / "predictions/dda").iterdir())
    assert 0 < len(workers) <= 1000
    for worker in workers:
        timing = worker / "timings.json"
        if not timing.is_file():
            continue
        token_maps.append(worker / "token-map.json")
        for row in json.loads(timing.read_text()):
            path = Path(row["input"])
            if str(path) not in expected or row["spectra"] != expected[str(path)]:
                raise ValueError(f"Unexpected prepared input or spectrum count: {path}")
            inputs.append(str(path))
            prediction = worker / path.stem / f"{path.stem}_predictions.csv"
            if not prediction.is_file():
                raise FileNotFoundError(prediction)
            predictions.append(prediction)
            spectra += row["spectra"]
    if len(inputs) != len(set(inputs)):
        raise ValueError("A prepared shard has more than one completed prediction producer")
    if spectra != expected_spectra:
        raise ValueError(f"Incomplete dda inference: {spectra} of {expected_spectra} spectra")
    assert set(inputs) == set(expected)
    assert token_maps
    mapping = token_maps[0].read_bytes()
    if any(path.read_bytes() != mapping for path in token_maps):
        raise ValueError("Inference workers used different tokenizer maps")
    logger.info("Collected {} completed DDA shards: {} spectra", len(predictions), spectra)
    return predictions, token_maps[0]


def main(
    settings_path: Annotated[Path, typer.Option("--settings", exists=True)],
) -> None:
    """Adapt every completed DDA prediction and run the official full-set scorer."""
    root = Path(read_settings(settings_path)["paths"]["output_root"])
    manifest = json.loads((root / "prepared/dda/manifest.json").read_text())
    predictions, token_map = collect_predictions(root, manifest["shards"])
    destination = root / "predictions/dda_custom.csv"
    if destination.exists():
        raise FileExistsError(destination)
    adapt(predictions=predictions, token_map=token_map, output=destination)
    score(
        custom_csv=destination,
        inputs=root / "inputs/dda",
        source=root / "references/ProteoBench",
        output=root / "results/dda",
        commit=PROTEOBENCH_COMMIT,
    )


if __name__ == "__main__":
    typer.run(main)
