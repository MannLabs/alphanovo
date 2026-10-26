"""Full-reference chemical scoring and external benchmark exports."""

import ast

import pandas as pd
import pytest
from click import unstyle
from typer.testing import CliRunner

from alphanovo.peptides import format_sequence_with_mods
from external_model_evals import cli
from external_model_evals.eval_casanovo_predictions import _load_casanovo_predictions_helper
from external_model_evals.external_model_helpers import calculate_metrics, prepare_file_pair, process_prediction_folder


@pytest.fixture
def benchmark_files(tmp_path):
    stacked = pd.read_csv("tests/test_data/conversion/mus_musculus_stacked.csv").iloc[0]
    stacked_label = format_sequence_with_mods(stacked["sequence"], stacked["mods"], stacked["mod_sites"])
    references = [stacked_label, "[Carbamyl]-LDTEMSTWGYHHNVNK", "PEPTIDE", "PEPTIDE"]
    mgf_path = tmp_path / "benchmark.mgf"
    mgf_path.write_text(
        "".join(
            f"BEGIN IONS\nTITLE=spectrum_{index}\nSEQ={label}\n100 10\nEND IONS\n"
            for index, label in enumerate(references)
        )
    )
    pred_path = tmp_path / "benchmark_predictions.mztab"
    # Out-of-order predictions leave an internal gap that the baseline loader aligns as an abstention.
    pd.DataFrame(
        {
            "PSH": ["PSM"] * 3,
            "sequence": ["PEPTLDE", stacked_label, "+43.006LDTEMSTWGYHHNVNK"],
            "spectra_ref": [f"ms_run[1]:index={index}" for index in [3, 0, 1]],
            **{f"unused_{index}": [0] * 3 for index in range(5)},
            "score": [0.7, 0.9, 0.8],
        }
    ).to_csv(pred_path, sep="\t", index=False)
    return pred_path, mgf_path, stacked


def test_chemical_benchmark_preparation_scoring_and_export(benchmark_files, tmp_path):
    pred_path, mgf_path, stacked = benchmark_files
    prepared = prepare_file_pair(str(pred_path), str(mgf_path), _load_casanovo_predictions_helper)
    assert prepared is not None
    assert prepared.rows["spectrum_index"].tolist() == [0, 1, 2, 3]
    assert prepared.rows["prediction_mods"].tolist() == [stacked["mods"], "Carbamyl@Any_N-term", "", ""]
    assert prepared.rows["reference_mod_sites"].tolist() == ["1;1", "0", "", ""]
    assert prepared.prediction_masses[0] == prepared.reference_masses[0]
    assert prepared.prediction_masses[1] == prepared.reference_masses[1]
    assert prepared.prediction_masses[2] == []
    metrics = calculate_metrics(prepared)
    assert set(metrics) == {"test/mass_precision_recall", "test/mass_auc", "test/mass_recall_at_fdr"}
    n_residues = sum(map(len, prepared.rows["reference_sequence"]))
    expected_pr = {"aa_prec": 1.0, "aa_recall": (n_residues - 7) / n_residues, "pep_recall": 0.75, "pep_precision": 1.0}
    assert {key: float(value) for key, value in metrics["test/mass_precision_recall"].items()} == pytest.approx(
        expected_pr
    )
    assert metrics["test/mass_auc"] == pytest.approx(0.5)
    assert metrics["test/mass_recall_at_fdr"] == pytest.approx({"recall": 0.75, "threshold": 0.7})

    loaded_paths = []

    def load_predictions(path):
        loaded_paths.append(path)
        return _load_casanovo_predictions_helper(path)

    metrics_path, export_path = tmp_path / "metrics.csv", tmp_path / "predictions.csv"
    process_prediction_folder(
        str(tmp_path), str(tmp_path), str(metrics_path), ".mztab", load_predictions, output_predictions=str(export_path)
    )
    assert loaded_paths == [str(pred_path)]
    summary = pd.read_csv(metrics_path)
    assert summary["species"].tolist() == ["benchmark"]
    assert set(summary.columns) == {"species", *metrics}
    assert ast.literal_eval(summary.loc[0, "test/mass_precision_recall"]) == pytest.approx(expected_pr)
    exported = pd.read_csv(export_path, keep_default_na=False, na_values={"score": [""]})
    expected = prepared.rows.copy()
    expected["is_correct"] = [True, True, False, True]
    pd.testing.assert_frame_equal(exported, expected, check_dtype=False)
    assert exported.loc[0, "reference_mods"] == stacked["mods"]
    assert exported.loc[0, "prediction_mod_sites"] == "1;1"


def test_chemical_scoring_without_confidence(benchmark_files):
    pred_path, mgf_path, _ = benchmark_files

    def load_without_confidence(path):
        sequences, mods, sites, _ = _load_casanovo_predictions_helper(path)
        return sequences, mods, sites, None

    prepared = prepare_file_pair(str(pred_path), str(mgf_path), load_without_confidence)
    metrics = calculate_metrics(prepared)
    assert set(metrics) == {"test/mass_precision_recall"}
    assert float(metrics["test/mass_precision_recall"]["pep_recall"]) == 0.75
    assert "score" not in prepared.rows


@pytest.mark.parametrize("label", ["PEP[UnresolvedModification]TIDE", "", "PEPTIDEX"])
def test_unresolved_reference_fails_with_file_and_row(benchmark_files, label):
    pred_path, mgf_path, _ = benchmark_files
    text = mgf_path.read_text().replace("SEQ=PEPTIDE", f"SEQ={label}", 1)
    mgf_path.write_text(text)
    with pytest.raises(ValueError, match=rf"{mgf_path.name}: spectrum_index=2"):
        prepare_file_pair(str(pred_path), str(mgf_path), _load_casanovo_predictions_helper)


@pytest.mark.parametrize("command", ["casanovo", "instanovo", "piprimenovo"])
@pytest.mark.parametrize("mode", [None, "--export-only", "--export-with-metrics"])
def test_cli_scoring_and_export_options(tmp_path, command, mode):
    mgf_path = tmp_path / "example.mgf"
    mgf_path.write_text("BEGIN IONS\nSEQ=PEPTIDE\n100 10\nEND IONS\n" * 2)
    if command == "casanovo":
        pd.DataFrame({"PSH": ["PSM", "PSM"], "sequence": ["PEPTIDE", ""]}).to_csv(
            tmp_path / "example.mztab", sep="\t", index=False
        )
    elif command == "instanovo":
        pd.DataFrame({"transformer_predictions": ["PEPTIDE", ""]}).to_csv(tmp_path / "example.csv", index=False)
    else:
        pd.DataFrame({"label": ["Index=0", "Index=1"], "prediction": ["PEPTIDE", ""], "score": [0.9, 0.5]}).to_csv(
            tmp_path / "example.tsv", sep="\t", index=False
        )
    # Keep destinations outside the prediction folder so input suffixes stay unambiguous.
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    metrics_path, export_path = output_dir / "metrics.csv", output_dir / "predictions.csv"
    args = [command, str(tmp_path), "--mgf-dir", str(tmp_path), "--output", str(metrics_path)]
    if mode is not None:
        args.extend([mode, "--output-predictions", str(export_path)])
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert metrics_path.exists() is (mode != "--export-only")
    assert export_path.exists() is (mode is not None)
    if export_path.exists():
        assert pd.read_csv(export_path)["is_correct"].tolist() == [True, False]
    if metrics_path.exists():
        summary = pd.read_csv(metrics_path)
        assert summary.loc[0, "species"] == "example"
        assert ast.literal_eval(summary.loc[0, "test/mass_precision_recall"])["pep_recall"] == 0.5
        if command == "piprimenovo":
            assert ast.literal_eval(summary.loc[0, "test/mass_recall_at_fdr"])["recall"] == 0.5


@pytest.mark.parametrize("command", ["casanovo", "instanovo", "piprimenovo"])
@pytest.mark.parametrize("mode", ["--export-only", "--export-with-metrics"])
def test_cli_requires_prediction_destination(tmp_path, command, mode):
    result = CliRunner().invoke(cli.app, [command, str(tmp_path), "--output", str(tmp_path / "metrics.csv"), mode])
    assert result.exit_code == 2
    assert "--output-predictions is required" in " ".join(unstyle(result.output).split())
