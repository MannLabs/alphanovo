"""Catalog publication and readers preserve actual terminal occurrence context."""

import json
from contextlib import closing
from dataclasses import replace

import pytest

from experiments.metaproteomics_explorations import reference_files
from experiments.metaproteomics_explorations import reinjection_catalog as catalog
from experiments.metaproteomics_explorations import reinjection_screen as screen


@pytest.fixture
def source_binding(tmp_path, native_digest):
    fasta = tmp_path / "reference.fasta"
    # ACMMPEPTIDEK has both clipped initiator-M and nonterminal occurrences.
    fasta.write_text(
        ">terminal\nMACMMPEPTIDEK\n>internal\nPEPTIDERACMMPEPTIDEK\n"
        ">duplicate\nMACMMPEPTIDEK\n>nonterminal\nPEPTIDERACPEPTIDEK\n"
        ">high_fixed_mass\n" + "C" * 45 + "\n"
    )
    source = tmp_path / "source.json"
    settings = replace(screen.ScreenSettings(), min_length=3, min_mass=200.0)
    metadata = screen.build_reference_index([fasta], source, settings, native_digest=native_digest(settings))
    part = {
        "index": str(source),
        "metadata": metadata,
    }
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(part))
    return source, binding, part


def _built(tmp_path, source_binding):
    source, binding, part = source_binding
    destination, report = tmp_path / "catalog.index.json", tmp_path / "catalog.json"
    payload = catalog.build_catalog(binding, destination, report)
    part = part | catalog.validate_catalog(source, report)
    return source, destination, report, part, payload


def test_exact_source_masses_and_any_occurrence_terminal_context(tmp_path, source_binding):
    source, _destination, _report, part, payload = _built(tmp_path, source_binding)
    with closing(reference_files.ReferenceFile(source)) as reader:
        expected = list(reader.mass_rows(-float("inf"), float("inf")))
        mixed = next(
            peptide_id
            for _, peptide_id, sequence, _ in expected
            if sequence == "ACMMPEPTIDEK" and {row[3] for row in reader.occurrences(peptide_id)} == {False, True}
        )
    with catalog.open_catalog(part) as db:
        actual = list(catalog.catalog_rows(db, [(-float("inf"), float("inf"))], batch_size=2))
        for row in expected:
            assert row in list(catalog.catalog_rows(db, [(row[0], row[0])]))
    with pytest.raises(ValueError, match="closed"):
        list(db.between(0, 10000))
    assert actual == expected
    assert next(row[3] for row in actual if row[1] == mixed) == 1
    assert any(row[3] == 0 for row in actual)
    assert next(row[0] for row in actual if row[2] == "C" * 45) > part["metadata"]["settings"]["max_mass"]
    assert part["index"] == str(source)
    assert payload["coverage"]["peptides"] == len(expected)


@pytest.mark.parametrize("change", ["report_coverage", "file_completion", "layout", "definitions", "incomplete"])
def test_rebound_report_cannot_hide_incompatible_actual_file_index(tmp_path, source_binding, change):
    source, destination, report, _, payload = _built(tmp_path, source_binding)
    if change == "report_coverage":
        payload["coverage"]["peptides"] += 1
    elif change == "definitions":
        payload["coverage"]["scientific_definitions"]["water_mass"] += 1
    elif change == "incomplete":
        payload["status"] = "building"
    else:
        actual = json.loads(destination.read_text())
        if change == "file_completion":
            actual["status"] = "building"
        else:
            actual["lookup"]["path"] = actual["files"]["mass_keys"]
        destination.write_text(json.dumps(actual))
        payload["coverage"] = actual
    report.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        catalog.validate_catalog(source, report)


def test_legacy_source_without_native_domain_cannot_publish(tmp_path, source_binding):
    source, binding, part = source_binding
    part["metadata"].pop("native_digest")
    source.write_text(json.dumps(part["metadata"]))
    part["index"] = str(source)
    binding.write_text(json.dumps(part))
    destination, report = tmp_path / "legacy.index.json", tmp_path / "legacy.json"
    with pytest.raises(ValueError, match="completed native digestion"):
        catalog.build_catalog(binding, destination, report)
    assert not destination.exists()
    assert not report.exists()
