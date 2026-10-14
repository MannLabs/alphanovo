import json
from pathlib import Path

import pandas as pd
import pytest
import typer
import yaml
from typer.testing import CliRunner

from experiments.proteobench import complete
from experiments.proteobench.complete import collect_predictions
from experiments.proteobench.dda import PROTEOBENCH_COMMIT


@pytest.fixture
def completed_worker(tmp_path):
    def make_worker(name: str, source: Path, spectra: int, mapping: dict):
        worker = tmp_path / "predictions/dda" / name
        worker.mkdir(parents=True)
        (worker / "timings.json").write_text(json.dumps([{"input": str(source), "spectra": spectra}]))
        (worker / "token-map.json").write_text(json.dumps(mapping))
        destination = worker / source.stem
        destination.mkdir()
        prediction = destination / f"{source.stem}_predictions.csv"
        prediction.write_text("spec_idx,score\n0,0.9\n")
        return prediction

    return make_worker


def test_collect_predictions_requires_exact_input_population(tmp_path, completed_worker):
    source = tmp_path / "prepared/run.hdf"
    prediction = completed_worker("worker", source, 1, {"0": "A"})
    paths, token_map = collect_predictions(tmp_path, [{"path": str(source), "spectra": 1}])
    assert paths == [prediction]
    assert json.loads(token_map.read_text()) == {"0": "A"}
    with pytest.raises(ValueError, match="Unexpected prepared input"):
        collect_predictions(tmp_path, [{"path": str(tmp_path / "another.hdf"), "spectra": 1}])
    with pytest.raises(ValueError, match="Incomplete dda"):
        collect_predictions(
            tmp_path,
            [{"path": str(source), "spectra": 1}, {"path": str(tmp_path / "missing.hdf"), "spectra": 1}],
        )


def test_collect_predictions_rejects_duplicate_completed_producers(tmp_path, completed_worker):
    source = tmp_path / "run.hdf"
    completed_worker("first", source, 1, {"0": "A"})
    completed_worker("second", source, 1, {"0": "A"})
    with pytest.raises(ValueError, match="more than one completed prediction"):
        collect_predictions(tmp_path, [{"path": str(source), "spectra": 1}])


def test_collect_predictions_rejects_inconsistent_tokenizers(tmp_path, completed_worker):
    first, second = tmp_path / "first.hdf", tmp_path / "second.hdf"
    completed_worker("first", first, 1, {"0": "A"})
    completed_worker("second", second, 1, {"0": "K"})
    with pytest.raises(ValueError, match="different tokenizer maps"):
        collect_predictions(tmp_path, [{"path": str(first), "spectra": 1}, {"path": str(second), "spectra": 1}])


def test_completion_cli_adapts_full_population_before_pinned_scoring(tmp_path, completed_worker, monkeypatch):
    source = tmp_path / "prepared/dda/shard.hdf"
    source.parent.mkdir(parents=True)
    (source.parent / "manifest.json").write_text(json.dumps({"shards": [{"path": str(source), "spectra": 1}]}))
    prediction = completed_worker("worker", source, 1, {"0": "A", "1": "<eos>"})
    pd.DataFrame(
        {
            "spec_idx": [0],
            "beam_rank": [0],
            "peptide_prediction": ["[0, 1]"],
            "aa_scores": ["[0.8, 0.0]"],
            "peptide_prediction_detokenized": ["A"],
            "score": [0.42],
        }
    ).to_csv(prediction, index=False)
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump({"paths": {"output_root": str(tmp_path)}, "inference": {}}))
    scored = []
    monkeypatch.setattr(complete, "score", lambda **kwargs: scored.append(kwargs))
    app = typer.Typer()
    app.command()(complete.main)

    result = CliRunner().invoke(app, ["--settings", str(settings)])

    assert result.exit_code == 0, result.exception
    destination = tmp_path / "predictions/dda_custom.csv"
    assert pd.read_csv(destination).to_dict("records") == [
        {"spectrum_id": "scan=0", "sequence": "A", "score": 0.42, "aa_scores": "[0.8]"}
    ]
    assert scored == [
        {
            "custom_csv": destination,
            "inputs": tmp_path / "inputs/dda",
            "source": tmp_path / "references/ProteoBench",
            "output": tmp_path / "results/dda",
            "commit": PROTEOBENCH_COMMIT,
        }
    ]
