"""Exact scan-index and metadata extraction without peak-array decoding."""

import hashlib

import h5py
import pandas as pd
import pytest

from experiments.ablations.isolation_window.audit_metaproteomics import _audit_run
from experiments.ablations.isolation_window.mzml_windows import read_mzml_metadata


@pytest.fixture
def mzml(tmp_path):
    spectrum = """<spectrum id="controllerType=0 controllerNumber=1 scan=5">
      <cvParam accession="MS:1000511" value="2"/>
      <scanList><scan><cvParam accession="MS:1000016" value="60.123" unitName="second"/></scan></scanList>
      <precursorList><precursor><isolationWindow>
        <cvParam accession="MS:1000827" value="500.25"/>
        <cvParam accession="MS:1000828" value="0.7"/>
        <cvParam accession="MS:1000829" value="0.75"/>
      </isolationWindow><selectedIonList><selectedIon>
        <cvParam accession="MS:1000744" value="500.3456789"/>
        <cvParam accession="MS:1000041" value="2"/>
      </selectedIon></selectedIonList></precursor></precursorList>
      <binaryDataArrayList><binaryDataArray><binary>never decode this</binary></binaryDataArray></binaryDataArrayList>
    </spectrum>"""
    path = tmp_path / "source.mzML"
    path.write_text(
        f'<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList>{spectrum}</spectrumList></run></mzML>'
    )
    return path


def test_mzml_exact_metadata_native_scan_and_source_hash(mzml):
    rows, receipt = read_mzml_metadata(mzml, {5})
    assert rows == {
        5: {
            "scan_id": 5,
            "rt": 60.123,
            "rt_unit": "second",
            "observed_mz": 500.3456789,
            "charge": 2,
            "target_mz": 500.25,
            "lower_offset": 0.7,
            "upper_offset": 0.75,
        }
    }
    assert receipt["sha256"] == hashlib.sha256(mzml.read_bytes()).hexdigest()


def test_mzml_missing_scan_cannot_be_a_nearby_match(mzml):
    with pytest.raises(ValueError, match="Missing requested acquisition scans"):
        read_mzml_metadata(mzml, {4})


def test_mzml_missing_window_is_not_fabricated(mzml):
    mzml.write_text(mzml.read_text().replace('<cvParam accession="MS:1000828" value="0.7"/>', ""))
    with pytest.raises(ValueError, match="MS:1000828"):
        read_mzml_metadata(mzml, {5})


def test_metaproteomics_joins_exact_observed_fields_and_preserves_rows(mzml, tmp_path):
    hdf = tmp_path / "input.hdf"
    output = tmp_path / "audit"
    (output / "offsets").mkdir(parents=True)
    (output / "runs").mkdir()
    columns = {
        "spec_idx": [5],
        "scan_id": [5],
        "rt": [60.123],
        "charge": [2],
        "precursor_mz": [500.3456789],
        "isolation_window_target_mz": [500.25],
        "isolation_window_lower_offset": [0.7],
        "isolation_window_upper_offset": [0.75],
        "sequence": [b""],
        "source_file": [mzml.name.encode()],
    }
    with h5py.File(hdf, "w") as handle:
        for column, values in columns.items():
            handle.create_dataset(f"library/precursor_df/{column}", data=values)
    receipt = _audit_run({"input_hdf": str(hdf), "source_mzml": str(mzml), "output": str(output), "dataset": "test"})
    assert receipt["rows"] == 1
    assert receipt["nonempty_label_rows"] == 0
    frame = pd.read_parquet(output / "offsets/test.parquet")
    assert frame.spec_idx.tolist() == [5]
    assert frame.observed_offset_th.tolist() == [500.3456789 - 500.25]
