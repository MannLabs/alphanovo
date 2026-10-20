"""Numerical scientific definitions and interrupted job safety remain meaningful."""

import json
from pathlib import Path

import pytest

from experiments.metaproteomics_explorations import reinjection_provenance as provenance
from experiments.metaproteomics_explorations import reinjection_screen


@pytest.fixture
def scientific_proof(tmp_path, native_digest):
    directory = tmp_path / "provenance"
    directory.mkdir()
    definitions = directory / "definitions.json"
    definitions.write_text(json.dumps(reinjection_screen.current_scientific_definitions()))
    native_path = native_digest()
    native = json.loads(native_path.read_text())
    engine = directory / "fixture_engine"
    engine.write_text("native engine path for isolated scientific-definition tests")
    parameters = directory / "fixture.params"
    parameters.write_text("digest_mass_range = 500.0 5000.0\n")
    native["origin"] = {
        "engine": str(engine),
        "parameters": str(parameters),
    }
    native_path.write_text(json.dumps(native))
    export_path = directory / "native_export.json"
    export_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "output": str(native_path),
                "inputs": native["origin"],
                "actual_search_parameters": native["origin"]["parameters"],
                "only_computational_parameter_changes": {},
            }
        )
    )
    payload = {
        "status": "complete",
        "package_boundary": {"tests": "deterministic fixture"},
        "scientific_definitions": str(definitions),
        "native_digest": str(native_path),
        "native_digest_export": str(export_path),
        "direct_comparison": {"passed": True, "cases": 1},
        "exhaustive_small_cases": {"passed": True, "cases": 1, "domain_exhausted": True},
        "resource_probe": {"passed": True, "elapsed_seconds": 1, "peak_rss_kib": 1},
        "evidence": {"definitions": str(definitions)},
    }
    marker = directory / "SCREEN_VALIDATION.json"
    marker.write_text(json.dumps(payload))
    return tmp_path, marker, payload


def test_current_numerical_chemistry_drift_invalidates_completed_proof(scientific_proof, monkeypatch):
    root, marker, _ = scientific_proof
    assert provenance.validate_screen_proof(root) == str(marker)
    changed = dict(reinjection_screen.current_scientific_definitions())
    changed["local_mass_tolerance_da"] *= 2
    monkeypatch.setattr(reinjection_screen, "current_scientific_definitions", lambda: changed)
    with pytest.raises(ValueError, match="numerical chemistry"):
        provenance.validate_screen_proof(root)


def test_failed_direct_comparison_cannot_publish_proof(scientific_proof):
    root, marker, payload = scientific_proof
    payload["direct_comparison"]["passed"] = False
    marker.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="direct complete-reference"):
        provenance.validate_screen_proof(root)


def test_native_export_cannot_change_scientific_parameters(scientific_proof):
    root, _marker, payload = scientific_proof
    export_path = Path(payload["native_digest_export"])
    exported = json.loads(export_path.read_text())
    exported["only_computational_parameter_changes"]["digest_mass_range"] = {
        "actual": "500 5000",
        "export": "0 5000",
    }
    export_path.write_text(json.dumps(exported))
    with pytest.raises(ValueError, match="Native digestion export"):
        provenance.validate_screen_proof(root)


def test_matching_interrupted_stage_restarts_without_losing_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    stage = tmp_path / "screen" / "A" / "shards" / "0_of_4"
    binding = {"discovery": "observations.parquet", "shard": 0, "shards": 4}
    provenance.start_workspace(stage, tmp_path, binding)
    (stage / "partial.tsv").write_text("incomplete observation evidence\n")
    provenance.start_workspace(stage, tmp_path, binding, resume=True)
    archived = list((tmp_path / "interrupted").rglob("partial.tsv"))
    assert len(archived) == 1
    assert archived[0].read_text() == "incomplete observation evidence\n"
    assert not (stage / "partial.tsv").exists()
    assert json.loads((stage / "STARTED.json").read_text())["binding"] == binding
    assert not (stage / "COMPLETE.json").exists()


def test_restart_rejects_foreign_fold_and_completed_results(tmp_path):
    stage = tmp_path / "screen" / "A"
    provenance.start_workspace(stage, tmp_path, {"fold": "A"})
    with pytest.raises(ValueError, match="incompatible resume"):
        provenance.start_workspace(stage, tmp_path, {"fold": "B"}, resume=True)
    (stage / "COMPLETE.json").write_text("{}")
    with pytest.raises(ValueError, match="completed scientific stage"):
        provenance.start_workspace(stage, tmp_path, {"fold": "A"}, resume=True)
