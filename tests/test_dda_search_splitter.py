"""Search whole AlphaNovo peptides through the installed database splitter."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from lxml import etree

from scripts.dda_search import protein_assignments
from tests.integration.experiments.metaproteomics import (
    test_metaproteomics_intact_msfragger as native_tests,
)

native_runtime = native_tests.native_runtime


@pytest.fixture(scope="module")
def native_splitter() -> Path:
    """Use the explicitly configured installed splitter without changing its code."""
    configured = os.environ.get("MSFRAGGER_SPLITTER")
    if configured is None:
        pytest.skip("Set MSFRAGGER_SPLITTER for the installed splitter integration test")
    splitter = Path(configured).resolve()
    assert splitter.is_file(), f"Missing explicitly configured MSFragger splitter: {splitter}"
    return splitter


def test_installed_splitter_identifies_whole_an_targets_and_keeps_sources(tmp_path, native_runtime, native_splitter):
    stage = tmp_path / "stage"
    sequence = "MMPEPTIDERKAAAARAAAAK"
    decoy = sequence[0] + sequence[1:-1][::-1] + sequence[-1]
    parameters = native_tests._inputs(
        stage,
        [
            ("reference", "QLNLELGVPK"),
            (native_tests.AN_ID, sequence),
            ("rev_reference", "LGVPELNLQK"),
            (f"rev_{native_tests.AN_ID}", decoy),
        ],
        use_all_mods_in_first_search="0",
    )
    spectra = stage / "toy.mgf"
    native_tests._mgf(spectra, [sequence])
    java, _, adapter = native_runtime
    command = [
        sys.executable,
        str(native_splitter),
        "2",
        f"{java} -Xmx4G -jar",
        str(adapter),
        str(parameters),
        str(spectra),
    ]
    result = subprocess.run(  # noqa: S603
        command,
        cwd=stage,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    source_shards = stage / "split_peptide_index_tempdir"
    assert not source_shards.exists(), "The original splitter must finish its own temporary-directory cleanup"
    protein_assignments.normalize_native_outputs(parameters, adapter, java.parent.parent, stage, raw_files=[spectra])
    hits = etree.parse(spectra.with_suffix(".pepXML")).findall(".//{*}search_hit")
    assert any(hit.attrib["peptide"] == sequence and hit.attrib["protein"] == native_tests.AN_ID for hit in hits)
    assert spectra.with_suffix(".pin").is_file()
