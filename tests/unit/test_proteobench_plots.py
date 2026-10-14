"""Preserve native comparison metrics and bind their DDA input identities."""

import hashlib
import json

import pandas as pd
import pytest

from experiments.proteobench import plots


@pytest.fixture
def dda_comparison_inputs(tmp_path):
    public = tmp_path / "references/comparison_dda"
    public.mkdir(parents=True)
    paths = []
    tools = ["Casanovo", "ContraNovo", "AdaNovo", "Pi-PrimeNovo", "Pi-HelixNovo", "PepNet", "DeepNovo"]
    for index, tool in enumerate(tools):
        path = public / f"{index:040x}.json"
        point = {
            "id": tool,
            "software_name": tool,
            "software_version": "1.0",
            "results": {
                "peptide": {
                    "mass": {
                        "precision": 0.8 if index == 0 else 0.65,
                        "recall": 0.8 if index == 0 else 0.65,
                        "coverage": 1.0,
                        "auc": 0.96 if index == 0 else 0.9,
                        "curve": {"coverage": [0.0, 1.0], "precision": [1.0, 0.1]},
                    },
                },
            },
        }
        path.write_text(json.dumps(point))
        paths.append(path)
    receipt = public / "comparison-summary.json"
    receipt.write_text(json.dumps({"source_commit": "f16c90e71392813c31e1dd1f94d9013cf0d916c1"}))
    paths.append(receipt)
    for directory, recall, auc in (("dda", 0.7612, 0.9351), ("dda_pyro_normalized", 0.7711, 0.9404)):
        path = tmp_path / "results" / directory / "metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "spectra": 779879,
                    "peptide": {
                        "mass": {
                            "precision": recall,
                            "recall": recall,
                            "coverage": 1.0,
                            "auc": auc,
                            "curve": {"coverage": [0.0, 1.0], "precision": [1.0, 0.1]},
                        },
                    },
                },
            ),
        )
        paths.append(path)
    return tmp_path, paths


def test_comparison_preserves_native_auc_and_dda_input_digests(dda_comparison_inputs, monkeypatch):
    root, paths = dda_comparison_inputs
    monkeypatch.setattr(plots.panel_style, "apply_panel_style", lambda: None)
    for name in ("_precision_coverage", "_recall", "_legends"):
        monkeypatch.setattr(plots, name, lambda *args: None)
    output = root / "comparison"
    plots.main(root=root, output=output)
    table = pd.read_csv(output / "denovo.csv").set_index("key")
    assert table.loc["alphanovo", ["recall", "auc"]].tolist() == [0.7711, 0.9404]
    assert table.loc["casanovo", ["recall", "auc"]].tolist() == [0.8, 0.96]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["denovo"] == {"workflows": 8, "recall_rank": 2, "auc_rank": 2}
    assert summary["input_sha256"] == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    assert not (root / "results/astral").exists()
    assert not (root / "results/assessment.json").exists()
