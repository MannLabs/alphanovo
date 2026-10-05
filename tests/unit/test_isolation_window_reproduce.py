"""Verify portable figure inputs without trusting obsolete recorded host paths."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.ablations.isolation_window import reproduce


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value))


def _receipt(path: Path) -> dict:
    return {"path": f"/unavailable/original/host/{path.name}", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def relocated_bundle(tmp_path):
    bundle = tmp_path / "relocated"
    labelled = bundle / "data/labelled_analysis"
    mass = bundle / "data/mass_offsets"
    direct = bundle / "data/direct_monoisotopic_audit"
    acquisition = bundle / "audits/acquisition"
    for directory in (labelled, mass, direct, acquisition):
        directory.mkdir(parents=True)
    _json(acquisition / "audit.json", {"status": "verified"})
    (acquisition / "offsets.csv").write_text("original acquisition offsets\n")
    for name in reproduce.LABELLED_TABLES:
        (labelled / name).write_text("fixture\n0\n")
    _json(
        labelled / "pairing_audit.json",
        {
            "artifacts": {name: _receipt(labelled / name)["sha256"] for name in reproduce.LABELLED_TABLES},
            "acquisition_audit": _receipt(acquisition / "audit.json"),
        },
    )
    rows = [
        {
            "dataset": dataset,
            "spec_idx": index,
            "raw_monoisotopic_mz": 500.0 if index == 0 else float("nan"),
            "raw_monoisotopic_mz_valid": index == 0,
        }
        for dataset in reproduce.plot.COHORTS
        for index in range(2)
    ]
    pd.DataFrame(rows).to_csv(direct / "offsets.csv", index=False)
    _json(
        direct / "audit.json",
        {
            "status": "verified",
            "rows": 10,
            "valid_rows": 5,
            "undefined_rows": 5,
            "species": {name: {"rows": 2, "valid_rows": 1} for name in reproduce.plot.COHORTS},
            "offsets": _receipt(direct / "offsets.csv"),
            "source_offsets": _receipt(acquisition / "offsets.csv"),
            "source_acquisition_audit": _receipt(acquisition / "audit.json"),
        },
    )
    (mass / "per_spectrum_offsets.csv").write_text("fixture mass quantities\n")
    _json(mass / "figure_source.json", _receipt(mass / "per_spectrum_offsets.csv"))
    _json(
        mass / "audit.json",
        {
            "pairing_audit": _receipt(labelled / "pairing_audit.json"),
            "direct_raw_audit": _receipt(direct / "audit.json"),
            "acquisition_audit": _receipt(acquisition / "audit.json"),
        },
    )
    return bundle


@pytest.mark.parametrize("include_applications", [False, True])
def test_relocation_uses_local_verified_files_and_preserves_original_receipts(
    relocated_bundle, tmp_path, monkeypatch, include_applications
):
    if include_applications:
        applications = relocated_bundle / "data/applications"
        applications.mkdir()
        for name in reproduce.APPLICATION_TABLES:
            (applications / name).write_text("completed application table fixture\n")
        _json(
            applications / "figure_source.json",
            {name: _receipt(applications / name) for name in reproduce.APPLICATION_TABLES},
        )
    before = {str(path): path.read_bytes() for path in relocated_bundle.rglob("*.json")}

    def rendered(_source: Path, destination: Path, *_args: Path) -> None:
        destination.mkdir()
        for extension in ("png", "pdf", "svg"):
            (destination / f"fixture.{extension}").write_bytes(b"rendered fixture")

    for module, function in (
        (reproduce.plot, "precision_recall"),
        (reproduce.mass_offset_plot, "render"),
        (reproduce.mass_offset_zoom, "render"),
        (reproduce.mass_offset_connected, "render"),
        (reproduce.effect_plot, "render"),
        (reproduce.application_plot, "render"),
    ):
        monkeypatch.setattr(module, function, rendered)

    def availability(counts: pd.DataFrame, destination: Path, _sources: dict) -> None:
        assert counts.n_spectra.sum() == 10
        assert counts.valid.sum() == 5
        rendered(Path(), destination)

    monkeypatch.setattr(reproduce, "_render_availability", availability)
    explicit = tmp_path / "explicit_direct.csv"
    (relocated_bundle / "data/direct_monoisotopic_audit/offsets.csv").rename(explicit)
    result = reproduce.render_bundle(relocated_bundle, tmp_path / "fresh", direct_csv=explicit)
    assert len(result["figure_directories"]) == 6 + int(include_applications)
    assert result["n_figures"] == 6 + int(include_applications)
    assert result["applications"] == ("rendered" if include_applications else "not_in_bundle")
    assert result["sources"]["direct_offsets"]["path"] == str(explicit)
    assert {str(path): path.read_bytes() for path in relocated_bundle.rglob("*.json")} == before


def test_digest_mismatch_fails_before_output_creation(relocated_bundle, tmp_path):
    (relocated_bundle / "data/labelled_analysis/curves.csv").write_text("changed\n")
    output = tmp_path / "fresh"
    with pytest.raises(ValueError, match="differs from its original digest"):
        reproduce.render_bundle(relocated_bundle, output)
    assert not output.exists()


def test_existing_output_is_preserved_before_reading_inputs(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    previous = output / "previous.svg"
    previous.write_text("original scientific artifact")
    with pytest.raises(FileExistsError, match="must be fresh"):
        reproduce.render_bundle(tmp_path / "unavailable_bundle", output)
    assert previous.read_text() == "original scientific artifact"
    assert list(output.iterdir()) == [previous]
