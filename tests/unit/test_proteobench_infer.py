import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import h5py
import pandas as pd
import pytest
import typer
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.utils.data import (
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    Results,
)
from experiments.proteobench import infer
from experiments.proteobench.settings import read_settings


@pytest.fixture
def settings_path():
    return Path(infer.__file__).with_name("settings.yaml")


@pytest.fixture
def prepared_inputs(tmp_path):
    inputs = [(tmp_path / "first.hdf", [37, 19]), (tmp_path / "second.hdf", [103])]
    for path, identities in inputs:
        with h5py.File(path, "w") as library:
            library.create_dataset("library/precursor_df/spec_idx", data=identities)
    return inputs


@pytest.fixture
def inference_worker(monkeypatch, alphabet):
    controller = MagicMock(
        spec=["model", "prepare_inference", "evaluate_prepared", "release_inference_data"],
        model=SimpleNamespace(alphabet=alphabet),
    )
    factory = MagicMock(return_value=controller)
    teardown = MagicMock()
    logging = MagicMock()
    monkeypatch.setattr(infer, "ModelController", factory)
    monkeypatch.setattr(infer, "teardown_distributed", teardown)
    monkeypatch.setattr(infer, "configure_logging", logging)
    return SimpleNamespace(controller=controller, factory=factory, teardown=teardown, logging=logging)


@pytest.fixture
def prediction_results(prepared_inputs, alphabet):
    tokens = [alphabet.cls_idx, alphabet.tok_to_idx["[Oxidation@M]"], alphabet.tok_to_idx["K"], alphabet.eos_idx]
    return [
        Results(
            metrics=None,
            name=path.stem,
            predictions=pd.DataFrame(
                {
                    "spec_idx": identities[::-1],
                    "peptide_prediction": [tokens.copy() for _ in identities],
                    "score": scores,
                    "aa_scores": [[0.0, 0.75, 0.5, 0.0] for _ in identities],
                }
            ),
        )
        for (path, identities), scores in zip(prepared_inputs, [[-0.5, 0.25], [0.875]], strict=True)
    ]


def test_inference_config_uses_shipped_denovo_settings(settings_path, tmp_path):
    settings = read_settings(settings_path)
    config = infer.inference_config(settings, tmp_path)
    parameters = settings["inference"]

    assert config.inference.model.checkpoint == settings["paths"]["checkpoint"]
    assert config.inference.output_path == str(tmp_path)
    assert config.model.n_beams == parameters["n_beams"]
    assert config.model.prediction_method == parameters["prediction_method"]
    assert config.model.num_return_sequences == 1
    assert config.model.varlen == parameters["varlen"]
    assert config.inference.precursor_match_mode == parameters["precursor_match_mode"]
    assert config.inference.precursor_mass_tol == parameters["precursor_mass_tol"]
    assert list(config.inference.isotope_error_range) == parameters["isotope_error_range"]
    assert config.loaders.val_batch_size == parameters["batch_size"]
    assert config.compute.n_workers == parameters["n_workers"]
    assert config.training.precision == parameters["precision"]
    assert config.compute.accelerator == "gpu"
    assert config.compute.devices == 1
    assert config.inference.compute_metrics is False


def test_main_reuses_checkpoint_and_retains_predictions(
    tmp_path, monkeypatch, settings_path, prepared_inputs, prediction_results, inference_worker, alphabet
):
    output = tmp_path / "predictions"
    original_predictions = [prediction.predictions.copy(deep=True) for prediction in prediction_results]
    inference_worker.controller.evaluate_prepared.side_effect = prediction_results
    monkeypatch.setattr(infer, "time", SimpleNamespace(monotonic=MagicMock(side_effect=[10.0, 10.75, 20.0, 21.25])))
    app = typer.Typer()
    app.command()(infer.main)
    arguments = [argument for path, _ in prepared_inputs for argument in ("--input", str(path))]

    result = CliRunner().invoke(app, [*arguments, "--output", str(output), "--settings", str(settings_path)])

    assert result.exit_code == 0, result.output
    inference_worker.factory.assert_called_once()
    inference_worker.controller.prepare_inference.assert_called_once_with()
    assert inference_worker.controller.evaluate_prepared.call_args_list == [
        call([path.resolve()], name=path.stem) for path, _ in prepared_inputs
    ]
    assert inference_worker.controller.release_inference_data.call_count == len(prepared_inputs)
    inference_worker.teardown.assert_called_once_with()
    inference_worker.logging.assert_called_once_with(output / "inference.log")
    assert json.loads((output / "token-map.json").read_text()) == {
        str(index): token for index, token in alphabet.idx_to_tok.items()
    }
    config = OmegaConf.load(output / "config.yaml")
    assert config.inference.model.checkpoint == read_settings(settings_path)["paths"]["checkpoint"]
    assert json.loads((output / "timings.json").read_text()) == [
        {"input": str(path.resolve()), "spectra": len(identities), "seconds": seconds}
        for (path, identities), seconds in zip(prepared_inputs, [0.75, 1.25], strict=True)
    ]
    for (path, identities), original in zip(prepared_inputs, original_predictions, strict=True):
        saved = pd.read_csv(output / path.stem / f"{path.stem}_predictions.csv")
        assert saved["spec_idx"].is_unique
        assert set(saved["spec_idx"]) == set(identities)
        pd.testing.assert_series_equal(saved["score"], original["score"])
        assert saved["peptide_prediction"].map(ast.literal_eval).tolist() == original["peptide_prediction"].tolist()
        assert saved["aa_scores"].map(ast.literal_eval).tolist() == original["aa_scores"].tolist()
        assert saved[PREDICTION_COLUMN_PEPTIDE_MODIFIED].tolist() == ["[Oxidation@M]K"] * len(identities)
        assert saved[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].tolist() == ["MK"] * len(identities)


@pytest.mark.parametrize(
    ("identities", "message"),
    [([37], "did not retain all spectrum identities"), ([37, 19, 19], "duplicate spectrum identities")],
)
def test_main_rejects_missing_or_duplicate_predictions(
    identities, message, tmp_path, settings_path, prepared_inputs, inference_worker
):
    source, _ = prepared_inputs[0]
    inference_worker.controller.evaluate_prepared.return_value = Results(
        metrics=None, predictions=pd.DataFrame({"spec_idx": identities}), name=source.stem
    )
    output = tmp_path / "predictions"

    with pytest.raises(RuntimeError, match=message):
        infer.main([source], output, settings_path)

    inference_worker.teardown.assert_called_once_with()
    assert not (output / source.stem / f"{source.stem}_predictions.csv").exists()
    assert not (output / "timings.json").exists()


def test_main_tears_down_distributed_resources_after_inference_failure(
    tmp_path, settings_path, prepared_inputs, inference_worker
):
    failure = RuntimeError("inference failed")
    inference_worker.controller.evaluate_prepared.side_effect = failure
    output = tmp_path / "predictions"

    with pytest.raises(RuntimeError, match="inference failed") as caught:
        infer.main([path for path, _ in prepared_inputs], output, settings_path)

    assert caught.value is failure
    inference_worker.controller.evaluate_prepared.assert_called_once()
    inference_worker.teardown.assert_called_once_with()
    assert not (output / "timings.json").exists()
