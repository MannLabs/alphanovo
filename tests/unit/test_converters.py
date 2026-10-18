"""
Test suite for alphanovo converter modules.

This module contains comprehensive tests for all converter functionality including:
- Base converter functionality
- MGF to HDF conversion
- mzML to HDF conversion
- HDF to MGF conversion
- Modification parsing
- Integration tests with real data files
"""

import re
import shutil
import subprocess
import tempfile
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from typing import NamedTuple
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pyteomics
import pytest
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from pyprojroot import here
from pyteomics import mgf
from typer.testing import CliRunner

from alphanovo.constants.constants import MODIFICATIONS
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.modification_parser import (
    Modification,
    ModificationConfig,
    ModificationParser,
    _alphabet_modifications,
)
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.speclib_to_mgf import (
    _get_mass_shift,
    convert_speclib_to_mgf,
    format_sequence_with_mods,
    process_folder,
)
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from scripts.preprocessing.convert_hdf_arrow import arrow_to_hdf, hdf_to_arrow

# Test data paths
TEST_DATA_DIR = here() / "tests" / "test_data" / "conversion"

SMALL_MGF = TEST_DATA_DIR / "small.mgf"
SMALL_HDF = TEST_DATA_DIR / "small.hdf"
SMALL_MZML = TEST_DATA_DIR / "small.mzML"

ALPHANOVO_PPM_INFERENCE_WARNING_REGEX = r"AlphaNovo inference.*precursor_match_mode='ppm'"

_DEFAULT_ISOLATION_WINDOW = object()


def _mzml_spectrum(
    isolation_window=_DEFAULT_ISOLATION_WINDOW,
    *,
    scan_id: str = "scan=123",
    include_peaks: bool = False,
) -> dict:
    if isolation_window is _DEFAULT_ISOLATION_WINDOW:
        isolation_window = {
            "isolation window target m/z": 500.0,
            "isolation window lower offset": 0.7,
            "isolation window upper offset": 0.7,
        }
    precursor = {
        "selectedIonList": {
            "selectedIon": {
                "selected ion m/z": 500.0,
                "charge state": 2,
            }
        }
    }
    if isolation_window is not None:
        precursor["isolationWindow"] = isolation_window
    spectrum = {
        "precursorList": {"precursor": precursor},
        "scan start time": 100.0,
        "ms level": 2,
        "id": scan_id,
    }
    if include_peaks:
        spectrum["m/z array"] = [100.0, 200.0]
        spectrum["intensity array"] = [10.0, 20.0]
    return spectrum


class ConvertedMGF(NamedTuple):
    """Product of converting ``small.mgf`` to HDF once for the whole module.

    Attributes
    ----------
    hdf_path : Path
        Location of the converted HDF file.
    num_spectra : int
        Spectrum count reported by the converter.
    """

    hdf_path: Path
    num_spectra: int


@pytest.fixture(scope="module")
def converted_mgf(tmp_path_factory) -> ConvertedMGF:
    """Convert ``small.mgf`` to HDF once and share the product across tests."""
    output_folder = tmp_path_factory.mktemp("mgf_to_hdf")
    num_spectra = MGFParser.process_single_file(SMALL_MGF, output_folder, mode=ConversionMode.SPECTRA_ONLY)
    return ConvertedMGF(output_folder / "small.hdf", num_spectra)


@pytest.fixture(scope="module")
def converted_mzml(tmp_path_factory) -> tuple[Path, int]:
    """Convert ``small.mzML`` to HDF once and share the product across tests."""
    output_folder = tmp_path_factory.mktemp("mzml_to_hdf")
    num_spectra = MzMLParser.process_single_file(SMALL_MZML, output_folder, mode=ConversionMode.SPECTRA_ONLY)
    return output_folder / "small.hdf", num_spectra


@pytest.fixture
def valid_labels():
    return [
        "M[+15.99]PEP",
        "C[Carbamidomethyl][Ammonia-loss]HEGGQSYK",
        "AK[Label:13C(6)15N(2)+Acetyl]A",
        "M[+1.125]PEP",
        "PEPTIDE",
    ]


@pytest.fixture
def converter_batch_files(tmp_path):
    return [tmp_path / f"input_{index}.mgf" for index in range(12)]


def _write_label_mgf(path, labels, *, missing_peaks=False, charges=None):
    charges = [2] * len(labels) if charges is None else charges
    path.write_text(
        "".join(
            f"BEGIN IONS\nSCANS={index}\nPEPMASS=500.0\nRTINSECONDS=100\n"
            + (f"CHARGE={charge}+\n" if charge is not None else "")
            + (f"SEQ={label}\n" if label is not None else "")
            + "ISOLATION_WINDOW_TARGET_MZ=500.0\nISOLATION_WINDOW_LOWER_OFFSET=0.7\n"
            + "ISOLATION_WINDOW_UPPER_OFFSET=0.7\n"
            + (f"{100.0 + index} 10.0\n{200.0 + index} 20.0\n" if not missing_peaks or index == 10 else "")
            + "END IONS\n"
            for index, (label, charge) in enumerate(zip(labels, charges, strict=True), start=10)
        )
    )


@pytest.fixture(params=[(MGFParser, "mgf"), (MzMLParser, "mzML")], ids=["mgf", "mzml"])
def label_source(request, tmp_path, monkeypatch):
    converter, suffix = request.param

    def write_source(labels, *, missing_peaks=False):
        path = tmp_path / f"labels.{suffix}"
        if suffix == "mgf":
            _write_label_mgf(path, labels, missing_peaks=missing_peaks)
        else:
            spectra = [
                {
                    **_mzml_spectrum(include_peaks=not missing_peaks or index == 10, scan_id=f"scan={index}"),
                    "seq": label,
                    "m/z array": [100.0 + index, 200.0 + index],
                }
                for index, label in enumerate(labels, start=10)
            ]
            monkeypatch.setattr(
                "alphanovo.utils.converters.mzml_to_speclib.mzml.MzML",
                lambda *args, **kwargs: nullcontext(iter(spectra)),
            )
        return converter, path

    return write_source


@pytest.mark.parametrize("mode", [pytest.param(None, id="default-labeled"), *ConversionMode])
def test_conversion_label_modes(label_source, valid_labels, tmp_path, mode):
    converter, path = label_source(valid_labels)
    expected_ids = list(range(10, 10 + len(valid_labels)))
    parser = (
        patch(
            "alphanovo.utils.converters.base_converter.parse_modified_sequence",
            side_effect=AssertionError("labels must not be parsed"),
        )
        if mode == ConversionMode.SPECTRA_ONLY
        else nullcontext()
    )
    with parser:
        options = {} if mode is None else {"mode": mode}
        assert converter.process_single_file(path, tmp_path, **options) == len(expected_ids)
    library = SpecLibFlat()
    library.load_hdf(str(path.with_suffix(".hdf")))
    df = library.precursor_df
    assert df["spec_idx"].tolist() == expected_ids
    assert df["source_file"].tolist() == [path.name] * len(expected_ids)
    assert "source_spectrum_id" not in df
    assert df["precursor_mz"].tolist() == [500.0] * len(expected_ids)
    assert df["charge"].tolist() == [2] * len(expected_ids)
    assert df["rt"].tolist() == [100.0] * len(expected_ids)
    assert df["nAA"].tolist() == df["sequence"].str.len().tolist()
    if mode != ConversionMode.SPECTRA_ONLY:
        assert df["sequence"].tolist() == ["MPEP", "CHEGGQSYK", "AKA", "MPEP", "PEPTIDE"]
        assert df.loc[1, "mods"] == "Carbamidomethyl@C;Ammonia-loss@C^Any_N-term"
        assert df.loc[1, "mod_sites"] == "1;1"
        assert df.loc[2, "mods"] == "Label:13C(6)15N(2)+Acetyl@K"
        assert df.loc[3, "mods"] == "MassShift:+1.125@M"
    else:
        assert df[["sequence", "mods", "mod_sites"]].eq("").all().all()
    np.testing.assert_array_equal(
        library.fragment_df["mz"], [mz + index for index in expected_ids for mz in (100.0, 200.0)]
    )
    np.testing.assert_array_equal(library.fragment_df["intensity"], [10.0, 20.0] * len(expected_ids))
    assert df["flat_frag_start_idx"].tolist() == list(range(0, len(expected_ids) * 2, 2))
    assert df["flat_frag_stop_idx"].tolist() == list(range(2, len(expected_ids) * 2 + 1, 2))


@pytest.mark.parametrize(
    ("label", "sequence", "mods", "sites", "mods_encoded"),
    [
        ("C+57.021PEP", "CPEP", "Carbamidomethyl@C", "1", "Carbamidomethyl@C"),
        ("C+57.04PEP", "CPEP", "Carbamidomethyl@C", "1", "Carbamidomethyl@C"),
        ("M[+15.995]PEP", "MPEP", "Oxidation@M", "1", "Oxidation@M"),
        ("AN+0.984Q+0.984", "ANQ", "Deamidated@N;Deamidated@Q", "2;3", "Deamidated@N;Deamidated@Q"),
        ("-17.027QPEP", "QPEP", "Gln->pyro-Glu@Q^Any_N-term", "1", "Gln->pyro-Glu@Q^Any_N-term"),
        ("Q[-17.027]PEP", "QPEP", "Gln->pyro-Glu@Q^Any_N-term", "1", "Gln->pyro-Glu@Q^Any_N-term"),
        ("-18.011EPEP", "EPEP", "Glu->pyro-Glu@E^Any_N-term", "1", "Glu->pyro-Glu@E^Any_N-term"),
        ("+42.011M+15.995PEP", "MPEP", "Acetyl@Any_N-term;Oxidation@M", "0;1", "Acetyl@Any_N-term;Oxidation@M"),
        ("PEP-[-0.984]", "PEP", "Amidated@Any_C-term", "-1", "Amidated@Any_C-term"),
        ("K+114.036PEP", "KPEP", "Glutarylation@K", "1", "Gluratylation@K"),
        ("K+114.040PEP", "KPEP", "GG@K", "1", "GG@K"),
        ("K[Gluratylation]PEP", "KPEP", "Glutarylation@K", "1", "Gluratylation@K"),
        ("K[Glutarylation]PEP", "KPEP", "Glutarylation@K", "1", "Gluratylation@K"),
        ("K[UNIMOD:1848]PEP", "KPEP", "Glutarylation@K", "1", "Gluratylation@K"),
    ],
)
def test_converted_modifications_encode(label_source, tmp_path, alphabet, label, sequence, mods, sites, mods_encoded):
    converter, path = label_source([label])
    assert converter.process_single_file(path, tmp_path) == 1
    library = SpecLibFlat()
    library.load_hdf(str(path.with_suffix(".hdf")))
    row = library.precursor_df.iloc[0]

    assert (row["sequence"], row["mods"], row["mod_sites"]) == (sequence, mods, sites)
    assert alphabet.encode(row["sequence"], row["mods"], row["mod_sites"]) == alphabet.encode(
        sequence, mods_encoded, sites
    )


def test_conversion_retains_spectra_with_unusable_labels(label_source, tmp_path, converter_label_case, caplog):
    label, columns, malformed = converter_label_case
    converter, path = label_source(["PEPTIDE", label])
    assert converter.process_single_file(path, tmp_path) == 2
    library = SpecLibFlat()
    library.load_hdf(str(path.with_suffix(".hdf")))
    precursors = library.precursor_df
    expected = columns if columns and columns[0].strip() and not malformed else ("", "", "")
    assert tuple(precursors.loc[1, ["sequence", "mods", "mod_sites"]]) == expected
    assert precursors["nAA"].tolist() == [7, len(expected[0])]
    assert precursors["spec_idx"].tolist() == [10, 11]
    assert precursors["precursor_mz"].tolist() == [500.0, 500.0]
    assert precursors["charge"].tolist() == [2, 2]
    assert precursors["rt"].tolist() == [100.0, 100.0]
    np.testing.assert_array_equal(library.fragment_df["mz"], [110.0, 210.0, 111.0, 211.0])
    np.testing.assert_array_equal(library.fragment_df["intensity"], [10.0, 20.0, 10.0, 20.0])
    warnings = [record.message for record in caplog.records if record.levelname == "WARNING"]
    assert bool(warnings) == malformed
    if malformed:
        assert str(path) in warnings[0]
        assert "11" in warnings[0]
        assert "index 1" in warnings[0]
        assert repr(label) in warnings[0]


@pytest.mark.parametrize("error_type", [AttributeError, TypeError, RuntimeError])
def test_conversion_propagates_unexpected_label_errors(label_source, tmp_path, monkeypatch, error_type):
    converter, path = label_source(["PEPTIDE"])

    def parse_label(_label):
        raise error_type("parser bug")

    monkeypatch.setattr("alphanovo.utils.converters.base_converter.parse_modified_sequence", parse_label)
    with pytest.raises(error_type, match="parser bug"):
        converter.process_single_file(path, tmp_path)
    assert not path.with_suffix(".hdf").exists()


@pytest.mark.parametrize("mode", list(ConversionMode))
def test_conversion_rejects_invalid_spectrum_data(label_source, tmp_path, mode):
    converter, path = label_source(["PEPTIDE", "PEPTIDE"], missing_peaks=True)
    with pytest.raises(ValueError, match=r"Invalid spectrum.*11.*missing"):
        converter.process_single_file(path, tmp_path, mode=mode)
    assert not path.with_suffix(".hdf").exists()


@pytest.mark.parametrize("label_source", [(MGFParser, "mgf")], indirect=True, ids=["mgf"])
def test_reference_labels_arrow_roundtrip(label_source, valid_labels, tmp_path):
    converter, path = label_source(valid_labels)
    converter.process_single_file(path, tmp_path, mode=ConversionMode.LABELED)
    library = SpecLibFlat()
    library.load_hdf(str(path.with_suffix(".hdf")))
    arrow_root = tmp_path / "arrow"
    hdf_to_arrow(path.with_suffix(".hdf"), arrow_root)
    arrow_to_hdf(arrow_root / "validation", tmp_path / "roundtrip.hdf")
    restored = SpecLibFlat()
    restored.load_hdf(str(tmp_path / "roundtrip.hdf"))
    assert "source_spectrum_id" not in restored.precursor_df
    columns = [
        "sequence",
        "mods",
        "mod_sites",
        "nAA",
        "spec_idx",
        "source_file",
        "spectrum_title",
        "charge",
        "precursor_mz",
        "rt",
    ]
    pd.testing.assert_frame_equal(library.precursor_df[columns], restored.precursor_df[columns], check_dtype=False)
    pd.testing.assert_frame_equal(library.fragment_df, restored.fragment_df, check_dtype=False)


@pytest.mark.parametrize("label_source", [(MGFParser, "mgf")], indirect=True, ids=["mgf"])
@pytest.mark.parametrize("mode", [None, *ConversionMode], ids=["default", "spectra-only", "labeled"])
def test_mgf_export_label_modes(label_source, valid_labels, tmp_path, mode):
    converter, source = label_source(valid_labels)
    converter.process_single_file(source, tmp_path)
    library = SpecLibFlat()
    library.load_hdf(str(source.with_suffix(".hdf")))
    output = tmp_path / "export.mgf"
    options = {} if mode is None else {"mode": mode}
    convert_speclib_to_mgf(source.with_suffix(".hdf"), output, **options)
    assert "SOURCE_SPECTRUM_ID=" not in output.read_text()
    spectra = _parse_mgf_content(output)
    assert len(spectra) == len(library.precursor_df)
    if mode == ConversionMode.SPECTRA_ONLY:
        assert all("sequence" not in spectrum for spectrum in spectra)
    else:
        assert [spectrum["sequence"] for spectrum in spectra] == [
            format_sequence_with_mods(row.sequence, row.mods, row.mod_sites)
            for row in library.precursor_df.itertuples()
        ]
    for spectrum, start, stop in zip(
        spectra,
        library.precursor_df["flat_frag_start_idx"],
        library.precursor_df["flat_frag_stop_idx"],
        strict=True,
    ):
        np.testing.assert_array_equal(spectrum["peaks"], library.fragment_df.iloc[start:stop][["mz", "intensity"]])


@pytest.mark.parametrize("label_source", [(MGFParser, "mgf")], indirect=True, ids=["mgf"])
@pytest.mark.parametrize("mode", list(ConversionMode))
@pytest.mark.parametrize(
    ("metadata", "headers_expected"),
    [
        pytest.param(
            {
                "spectrum_title": "Index=999,SourceFile=run_A",
                "source_file": "run_A.mzML",
                "source_spectrum_id": "0009876",
            },
            ("Index=999,SourceFile=run_A", "10", "run_A.mzML"),
            id="stored-metadata",
        ),
        pytest.param(
            {"source_file": "labels.mgf"},
            ("Index=10,SourceFile=input", "10", "labels.mgf"),
            id="source-file-only",
        ),
        pytest.param(
            {},
            ("Index=10,SourceFile=input", "10", "input.hdf"),
            id="no-source-metadata",
        ),
    ],
)
def test_mgf_export_spectrum_identity(label_source, tmp_path, mode, metadata, headers_expected):
    converter, source = label_source(["PEPTIDE"])
    assert converter.process_single_file(source, tmp_path) == 1
    library = SpecLibFlat()
    library.load_hdf(str(source.with_suffix(".hdf")))
    metadata_columns = ["spectrum_title", "source_file", "source_spectrum_id"]
    library._precursor_df = library.precursor_df.drop(
        columns=library.precursor_df.columns.intersection(metadata_columns)
    )
    for column, value in metadata.items():
        library.precursor_df[column] = value
    input_hdf = tmp_path / "input.hdf"
    library.save_hdf(str(input_hdf))
    output_mgf = tmp_path / "output.mgf"

    convert_speclib_to_mgf(input_hdf, output_mgf, mode=mode)

    with mgf.read(str(output_mgf), use_index=False) as reader:
        spectra = list(reader)
    assert len(spectra) == 1
    params = spectra[0]["params"]
    assert tuple(params[key] for key in ("title", "scans", "source_file")) == headers_expected
    assert "source_spectrum_id" not in params
    assert MGFParser.process_single_file(output_mgf, tmp_path, mode=mode) == 1
    restored = SpecLibFlat()
    restored.load_hdf(str(output_mgf.with_suffix(".hdf")))
    assert restored.precursor_df["spec_idx"].tolist() == [10]


@pytest.mark.parametrize("label_source", [(MGFParser, "mgf")], indirect=True, ids=["mgf"])
def test_mgf_export_preserves_spectra_with_unusable_labels(label_source, tmp_path, converter_label_case, caplog):
    _raw_label, label, malformed = converter_label_case
    converter, source = label_source(["PEPTIDE", "PEPTIDE"])
    converter.process_single_file(source, tmp_path)
    hdf = source.with_suffix(".hdf")
    library = SpecLibFlat()
    library.load_hdf(str(hdf))
    if label is None:
        library._precursor_df = library.precursor_df.drop(columns=["sequence", "mods", "mod_sites", "nAA"])
    else:
        library.precursor_df.loc[1, ["sequence", "mods", "mod_sites"]] = label
    library.save_hdf(str(hdf))
    output = tmp_path / "export.mgf"
    convert_speclib_to_mgf(hdf, output)
    spectra = _parse_mgf_content(output)
    assert len(spectra) == 2
    expected = label if label and label[0].strip() and not malformed else ("", "", "")
    assert spectra[1]["sequence"] == format_sequence_with_mods(*expected)
    np.testing.assert_array_equal(spectra[1]["peaks"], library.fragment_df.iloc[2:4][["mz", "intensity"]])
    warnings = [record.message for record in caplog.records if record.levelname == "WARNING"]
    assert bool(warnings) == malformed
    if malformed:
        assert str(hdf) in warnings[0]
        assert "index 1" in warnings[0]


@pytest.mark.parametrize("label_source", [(MGFParser, "mgf")], indirect=True, ids=["mgf"])
@pytest.mark.parametrize("folder", [False, True], ids=["file", "folder"])
@pytest.mark.parametrize("mode", [None, *ConversionMode], ids=["default", "spectra-only", "labeled"])
def test_mgf_export_cli_modes(label_source, tmp_path, folder, mode):
    converter, source = label_source(["PEPTIDE", "M[+1.125]PEP"])
    converter.process_single_file(source, tmp_path)
    output = tmp_path / "exported"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "alphanovo.utils.converters.speclib_to_mgf",
            str(tmp_path if folder else source.with_suffix(".hdf")),
            str(output),
            *([] if mode is None else ["--mode", mode.value]),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    spectra = _parse_mgf_content(output / "labels.mgf")
    assert len(spectra) == 2
    assert all("sequence" in spectrum for spectrum in spectra) == (mode != ConversionMode.SPECTRA_ONLY)


@pytest.mark.parametrize(
    ("names", "jobs"),
    [(("first",), 1), (("first", "second"), 1), (("first", "second"), 2)],
    ids=["single-file", "serial-files", "parallel-files"],
)
@pytest.mark.parametrize("mode", [pytest.param(None, id="default-labeled"), *ConversionMode])
def test_mode_cli_reaches_file_workers(tmp_path, names, jobs, mode):
    for name in names:
        _write_label_mgf(tmp_path / f"{name}.mgf", ["PEPTIDE", "M[+1.125]PEP"])
    app = BaseSpectrumConverter.create_cli_app("MGF", "*.mgf", MGFParser)
    arguments = [str(tmp_path / "*.mgf"), "--output", str(tmp_path), "--jobs", str(jobs)]
    if mode is not None:
        arguments.extend(["--mode", mode.value])
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    for name in names:
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / f"{name}.hdf"))
        assert library.precursor_df["spec_idx"].tolist() == [10, 11]
        assert library.precursor_df["mods"].tolist() == (
            ["", ""] if mode == ConversionMode.SPECTRA_ONLY else ["", "MassShift:+1.125@M"]
        )


class TestBaseSpectrumConverter:
    """Test the base converter functionality."""

    @pytest.mark.parametrize("n_jobs", [1, 2], ids=["serial", "parallel"])
    @pytest.mark.parametrize("has_failures", [False, True], ids=["success", "multiple-failures"])
    def test_file_batch_finishes_all_files(self, converter_batch_files, tmp_path, monkeypatch, n_jobs, has_failures):
        files = converter_batch_files
        failures = (
            {
                files[0]: ValueError("invalid label"),
                files[2]: OSError("write failed"),
                files[11]: RuntimeError("parser bug"),
            }
            if has_failures
            else {}
        )
        attempted = []

        def convert(file_path, output_folder, *, mode):
            assert mode == ConversionMode.SPECTRA_ONLY
            attempted.append(file_path)
            if file_path in failures:
                raise failures[file_path]
            (output_folder / file_path.with_suffix(".complete").name).write_text("finished")
            return 1

        monkeypatch.setattr(MGFParser, "process_single_file", convert)
        expectation = pytest.raises(ExceptionGroup) if failures else nullcontext()
        with expectation as caught:
            MGFParser.process_files_parallel(files, tmp_path, n_jobs=n_jobs, mode=ConversionMode.SPECTRA_ONLY)

        assert sorted(attempted) == sorted(files)
        assert {path.name for path in tmp_path.glob("*.complete")} == {
            path.with_suffix(".complete").name for path in files if path not in failures
        }
        if failures:
            assert caught.value.exceptions == tuple(failures.values())
            for file_path in failures:
                assert str(file_path) in str(caught.value)

    def test_parallel_file_failure_waits_for_other_worker(self, converter_batch_files, tmp_path, monkeypatch):
        files = converter_batch_files
        writer_started = Event()
        writer_release = Event()
        failure_reached = Event()
        conversion_error = ValueError("invalid label")
        output = tmp_path / "writer.complete"

        def convert(file_path, output_folder, *, mode):
            if file_path == files[10]:
                writer_started.set()
                assert writer_release.wait(timeout=10)
                output.write_text("finished")
            elif file_path == files[0]:
                assert writer_started.wait(timeout=10)
                failure_reached.set()
                raise conversion_error
            return 1

        monkeypatch.setattr(MGFParser, "process_single_file", convert)
        with ThreadPoolExecutor(max_workers=1) as executor:
            batch = executor.submit(MGFParser.process_files_parallel, files, tmp_path, n_jobs=2)
            try:
                assert failure_reached.wait(timeout=10)
                with pytest.raises(TimeoutError):
                    batch.result(timeout=0.1)
                assert not output.exists()
            finally:
                writer_release.set()
            with pytest.raises(ExceptionGroup) as caught:
                batch.result(timeout=10)

        assert caught.value.exceptions == (conversion_error,)
        assert output.read_text() == "finished"

    @pytest.mark.parametrize(
        ("seq", "expected"),
        [
            (
                "[Acetyl]-PEPTM[Oxidation]K",
                {"sequence": "PEPTMK", "mods": "Acetyl@Any_N-term;Oxidation@M", "mod_sites": "0;5", "nAA": 6},
            ),
            ("PEPK[GlyGly]", {"sequence": "PEPK", "mods": "GG@K", "mod_sites": "4", "nAA": 4}),
        ],
    )
    def test_label_columns_use_alphabase_modification_names(self, seq, expected):
        assert BaseSpectrumConverter.label_columns(seq, mode=ConversionMode.LABELED) == expected

    @pytest.mark.parametrize(
        ("label", "mods", "sites"),
        [
            ("M[+1.12500]PEP", "MassShift:+1.12500@M", "1"),
            ("C+57.05PEP", "MassShift:+57.05@C", "1"),
            ("A+57.021PEP", "MassShift:+57.021@A", "1"),
            ("AQ-17.027PEP", "MassShift:-17.027@Q", "2"),
            ("AM-29.992806M", "MassShift:-29.992806@M", "2"),
            ("+43.006-17.027QPEP", "MassShift:+43.006@Any_N-term;Gln->pyro-Glu@Q^Any_N-term", "0;1"),
            ("M[+15.995][-1.125]PEP", "Oxidation@M;MassShift:-1.125@M", "1;1"),
            ("-17.027C+57.021HEGGQSYK", "Ammonia-loss@C^Any_N-term;Carbamidomethyl@C", "1;1"),
        ],
    )
    def test_mass_matching_preserves_unmatched_and_stacked_annotations(self, label, mods, sites):
        columns = BaseSpectrumConverter.label_columns(label)
        assert (columns["mods"], columns["mod_sites"]) == (mods, sites)

    def test_label_columns_clear_unusable_annotations(self, converter_label_case, caplog):
        label, columns, malformed = converter_label_case
        result = BaseSpectrumConverter.label_columns(label)
        expected = columns if columns and columns[0].strip() and not malformed else ("", "", "")
        assert result == dict(zip(("sequence", "mods", "mod_sites", "nAA"), (*expected, len(expected[0])), strict=True))
        assert ("Clearing invalid peptide label" in caplog.text) == malformed

    @pytest.mark.parametrize("error_type", [AttributeError, TypeError, RuntimeError])
    def test_unexpected_parser_errors_propagate(self, error_type):
        with (
            patch(
                "alphanovo.utils.converters.base_converter.parse_modified_sequence",
                side_effect=error_type("parser bug"),
            ),
            pytest.raises(error_type, match="parser bug"),
        ):
            BaseSpectrumConverter.label_columns("M[Oxidation]PEP", mode=ConversionMode.LABELED)

    @pytest.mark.parametrize(
        ("mz", "intensity", "valid"),
        [([100.0], [10.0], True), ([], [10.0], False), ([100.0], [], False)],
    )
    def test_validate_spectrum_arrays(self, mz, intensity, valid):
        expectation = (
            nullcontext() if valid else pytest.raises(ValueError, match="Spectrum m/z or intensity data is missing")
        )
        with expectation:
            BaseSpectrumConverter.validate_spectrum_arrays(mz, intensity)

    @pytest.mark.parametrize(
        ("existing_mz", "existing_intensity", "mz", "intensity"),
        [([], [], [100.0, 200.0, 300.0], [10.0, 20.0, 30.0]), ([100.0], [10.0], [400.0, 500.0], [40.0, 50.0])],
    )
    def test_create_fragment_data(self, existing_mz, existing_intensity, mz, intensity):
        fragment_mz = array("d", existing_mz)
        fragment_intensity = array("d", existing_intensity)
        start, stop = BaseSpectrumConverter.create_fragment_data(mz, intensity, fragment_mz, fragment_intensity)
        assert (start, stop) == (len(existing_mz), len(existing_mz) + len(mz))
        assert list(fragment_mz) == existing_mz + mz
        assert list(fragment_intensity) == existing_intensity + intensity

    def test_resolve_file_patterns_direct_file(self):
        """Test resolving direct file paths."""
        # Use existing test file
        files = BaseSpectrumConverter.resolve_file_patterns([str(SMALL_MGF)])
        assert len(files) == 1
        assert files[0] == SMALL_MGF

    def test_resolve_file_patterns_glob(self):
        """Test resolving glob patterns."""
        pattern = str(TEST_DATA_DIR / "*.mgf")
        files = BaseSpectrumConverter.resolve_file_patterns([pattern])

        # Should find at least small.mgf and small.mgf
        assert len(files) >= 1
        assert any(f.name == "small.mgf" for f in files)

    def test_resolve_file_patterns_no_matches(self):
        """Test error when no files match pattern."""
        with pytest.raises(ValueError, match="No files found matching patterns"):
            BaseSpectrumConverter.resolve_file_patterns(["nonexistent/*.xyz"])

    @pytest.mark.parametrize(
        ("retention_times", "expected_rt_norm", "warning"),
        [
            pytest.param([100.0], [1.0], None, id="single-spectrum"),
            pytest.param([50.0, 100.0], [0.5, 1.0], None, id="normalized"),
            pytest.param([0.0], [0.0], "RT max is 0.0 (expected > 0)", id="zero"),
            pytest.param([None], [0.0], "RT column not found", id="missing"),
        ],
    )
    def test_save_results(self, tmp_path, test_peptide_base, caplog, retention_times, expected_rt_norm, warning):
        precursors = []
        for index, rt in enumerate(retention_times):
            precursor = {
                "charge": 2 + index,
                "precursor_mz": 500.0 + 100.0 * index,
                "sequence": test_peptide_base,
                "nAA": len(test_peptide_base),
                "flat_frag_start_idx": 2 * index,
                "flat_frag_stop_idx": 2 * (index + 1),
            }
            if rt is not None:
                precursor["rt"] = rt
            precursors.append(precursor)
        BaseSpectrumConverter.save_results(
            precursors,
            array("d", [100.0, 200.0] * len(precursors)),
            array("d", [10.0, 20.0] * len(precursors)),
            tmp_path,
            "test.hdf",
        )
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / "test.hdf"))
        assert len(library.precursor_df) == len(precursors)
        assert len(library._fragment_df) == 2 * len(precursors)
        assert library.precursor_df["rt_norm"].tolist() == expected_rt_norm
        if warning:
            assert warning in caplog.text

    @pytest.mark.parametrize("rt_fields", [{}, {"rt": None}, {"rt": 100.0}], ids=["missing", "none", "valid"])
    def test_validate_precursor_data(self, monkeypatch, rt_fields):
        monkeypatch.setattr(BaseSpectrumConverter, "REQUIRED_PRECURSOR_FIELDS", ("charge", "precursor_mz", "rt"))
        expectation = (
            nullcontext()
            if rt_fields.get("rt") is not None
            else pytest.raises(ValueError, match="Missing required fields")
        )
        with expectation:
            BaseSpectrumConverter.validate_precursor_data({"charge": 2, "precursor_mz": 500.0, **rt_fields})


class TestModifiedSequenceParsing:
    @pytest.mark.parametrize(
        ("label", "sequence", "mods", "sites"),
        [
            ("PEPTIDE", "PEPTIDE", [], []),
            ("", "", [], []),
            ("-17.027C+57.021HEGGQSYK", "CHEGGQSYK", ["MassShift:-17.027@Any_N-term", "MassShift:+57.021@C"], [0, 1]),
            ("+43.006-17.027QPEP", "QPEP", ["MassShift:+43.006@Any_N-term", "MassShift:-17.027@Any_N-term"], [0, 0]),
            (
                "[+43.006][-17.027]QPEP",
                "QPEP",
                ["MassShift:+43.006@Any_N-term", "MassShift:-17.027@Any_N-term"],
                [0, 0],
            ),
            ("[Acetyl][Carbamyl]-PEP", "PEP", ["Acetyl@Any_N-term", "Carbamyl@Any_N-term"], [0, 0]),
            ("[Acetyl]-[Carbamyl]-PEP", "PEP", ["Acetyl@Any_N-term", "Carbamyl@Any_N-term"], [0, 0]),
            ("[Acetyl]PEP", "PEP", ["Acetyl@Any_N-term"], [0]),
            ("M[+15.995][-1.125]PEP", "MPEP", ["MassShift:+15.995@M", "MassShift:-1.125@M"], [1, 1]),
            ("M[UNIMOD:35]PEP", "MPEP", ["Oxidation@M"], [1]),
            ("K[UNIMOD:121]PEP", "KPEP", ["GG@K"], [1]),
            ("K[GlyGly]PEP", "KPEP", ["GG@K"], [1]),
            ("K[UNIMOD:836]PEP", "KPEP", ["Label:13C(6)15N(2)+Acetyl@K"], [1]),
            ("D[Cation:Fe[II]]PEP", "DPEP", ["Cation:Fe[II]@D"], [1]),
            ("PEPM[Met->Hse]", "PEPM", ["Met->Hse@M^Any_C-term"], [4]),
            ("[Gln->pyro-Glu]-QPEP", "QPEP", ["Gln->pyro-Glu@Q^Any_N-term"], [1]),
            ("[Ammonia-loss]-QPEP", "QPEP", ["Gln->pyro-Glu@Q^Any_N-term"], [1]),
            (
                "C[Carbamidomethyl][Ammonia-loss]HEGGQSYK",
                "CHEGGQSYK",
                ["Carbamidomethyl@C", "Ammonia-loss@C^Any_N-term"],
                [1, 1],
            ),
            ("PEP-[Amidated][Amidated]", "PEP", ["Amidated@Any_C-term", "Amidated@Any_C-term"], [-1, -1]),
            ("M[+12.345678901234567]PEP", "MPEP", ["MassShift:+12.345678901234567@M"], [1]),
            ("M[+.98][-2.50]PEP", "MPEP", ["MassShift:+.98@M", "MassShift:-2.50@M"], [1, 1]),
            ("PEPC+57.021E+1K", "PEPCEK", ["MassShift:+57.021@C", "MassShift:+1@E"], [4, 5]),
        ],
    )
    def test_annotations(self, label, sequence, mods, sites):
        assert parse_modified_sequence(label) == (sequence, mods, sites, len(sequence))
        formatted = format_sequence_with_mods(sequence, ";".join(mods), ";".join(map(str, sites)))
        assert parse_modified_sequence(formatted) == (sequence, mods, sites, len(sequence))

    def test_alphabet_candidates_preserve_nearby_distinct_mass_deltas(self, monkeypatch):
        monkeypatch.setattr(
            "alphanovo.utils.converters.modification_parser.MODIFICATIONS",
            {"[First@K]": 10.00001, "[Closest@K]": 10.00002, "[ExactAlias@K]": 10.00001},
        )
        candidates = _alphabet_modifications()
        assert [(mod.name, mod.mass_shift) for mod in candidates] == [
            ("First@K", 10.00001),
            ("Closest@K", 10.00002),
        ]
        monkeypatch.setattr(ModificationConfig, "ALLOWED_MODIFICATIONS", candidates)
        assert ModificationParser.get_modification_name("K", 10.000019, 1) == "Closest@K"

    def test_modification_types(self):
        """Test that modifications include various types."""
        mod_names = [mod.name for mod in ModificationConfig.ALLOWED_MODIFICATIONS]

    @pytest.mark.parametrize(
        "label",
        [
            "PEP@TIDE",
            "PEP[TIDE",
            "PEP[]TIDE",
            "M(+15.99)PEP",
            "M(Oxidation)PEP",
            "M(+15.99PER",
            "MC+57.02)PEPR",
            "PEP()TIDE",
            "M[UNIMOD:999999]",
            "A[UNIMOD:35]",
            "M[Formula:O]",
            "[+43.006-17.027]QPEP",
            "M[MassShift:+1.125]PEP",
            "M[MassShift:+1.125@M]PEP",
            "M[Oxidation@M]PEP",
            "[Acetyl@Any_N-term]-PEP",
            "K[U:121]PEP",
            "M[MassShift:+1.5@K]",
            "M[MassShift:+1.5@Any_N-term]",
            "AM[Met->Hse]A",
            "PEP-[Amidated]MORE",
            "M[Oxidation|INFO:label]",
            "M[Oxidation#g1]",
            "M[+15.995]PEP/2",
            "[Acetyl]?PEPTIDE",
            "{Acetyl}PEPTIDE",
            "<13C>PEPTIDE",
            "[Acetyl]-",
            "+42.011",
            "M+1.2.3",
            "M[MassShift:+nan]",
            "C[160]PEPM[147]K",
            "M[35]PEP",
            "57.021CPEP",
            "C57.021PEP",
            "C(57.021)PEP",
            "C[57.021]PEP",
            "M+1e-9PEP",
            "M[+1e-9]PEP",
            "M(+1E-9)PEP",
        ],
    )
    def test_invalid_labels_include_original_text(self, label):
        with pytest.raises(ValueError) as error:
            parse_modified_sequence(label)
        assert repr(label) in "".join(traceback.format_exception_only(error.value))

    def test_expanded_residue_masses(self):
        """ModaNovo's expanded residues must be allowed with their Unimod masses.

        The alphabet-derived entries carry the full-precision monoisotopic delta,
        so they are only equal to the published three-decimal value within the
        rounding the parser's mass tolerance already absorbs.
        """
        masses = {(mod.residue, mod.name): mod.mass_shift for mod in ModificationConfig.ALLOWED_MODIFICATIONS}

        assert masses[("K", "GG@K")] == pytest.approx(114.043, abs=1e-3)
        assert masses[("K", "Acetyl@K")] == pytest.approx(42.011, abs=1e-3)
        assert masses[("K", "Methyl@K")] == pytest.approx(14.016, abs=1e-3)
        assert masses[("R", "Methyl@R")] == pytest.approx(14.016, abs=1e-3)
        assert masses[("R", "Deamidated@R")] == pytest.approx(0.984, abs=1e-3)
        assert masses[("S", "HexNAc@S")] == 203.079
        assert masses[("T", "HexNAc@T")] == 203.079
        assert masses[("E", "Glu->pyro-Glu@E^Any_N-term")] == pytest.approx(-18.011, abs=1e-3)

    def test_allow_list_is_derived_from_the_model_alphabet(self):
        """Every allowed modification must come from the alphabet or the competitor extras.

        The allow-list used to be a hand-written literal that silently discarded
        ground-truth PSMs carrying any of the alphabet's other modifications.
        Re-hardcoding it would reintroduce that loss, so pin the provenance.
        """
        alphabet_names = {token.strip("[]") for token in MODIFICATIONS}
        competitor_names = {mod.name for mod in ModificationConfig.COMPETITOR_ONLY_MODIFICATIONS}

        ungrounded = [
            mod.name
            for mod in ModificationConfig.ALLOWED_MODIFICATIONS
            if mod.name not in alphabet_names and mod.name not in competitor_names
        ]

        assert ungrounded == []
        assert competitor_names.isdisjoint(alphabet_names)
        assert len(ModificationConfig.ALLOWED_MODIFICATIONS) > len(competitor_names)


class TestModificationParser:
    """Test the ModificationParser class."""

    def test_get_modification_name_exact_match(self):
        """Test getting modification name for exact match."""
        result = ModificationParser.get_modification_name("M", 15.995, 1)
        assert result == "Oxidation@M"

    def test_get_modification_name_within_tolerance(self):
        """Test getting modification name within mass tolerance."""
        result = ModificationParser.get_modification_name("M", 15.996, 1)  # Slightly off
        assert result == "Oxidation@M"

    def test_get_modification_name_outside_tolerance(self):
        """Test no match when outside mass tolerance."""
        result = ModificationParser.get_modification_name("M", 16.5, 1)  # Too far off
        assert result is None

    def test_get_modification_name_nterm(self):
        """Test N-terminal modification matching."""
        result = ModificationParser.get_modification_name(None, 42.011, 0)
        assert result == "Acetyl@Any_N-term"

    def test_get_modification_name_chooses_nearest_compatible_mass(self, monkeypatch):
        candidates = (
            Modification("K", 42.019, "Farther@K", position=1),
            Modification("M", 42.011, "WrongResidue@M"),
            Modification("K", 42.011, "WrongPosition@K", position=2),
            Modification("K", 42.012, "Closest@K"),
        )
        monkeypatch.setattr(ModificationConfig, "ALLOWED_MODIFICATIONS", candidates)

        assert ModificationParser.get_modification_name("K", 42.011, 1) == "Closest@K"

    def test_parse_modifications_simple_sequence(self, test_peptide_base):
        """Test parsing simple unmodified sequence."""
        sequence = test_peptide_base
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == test_peptide_base
        assert mods == []
        assert mod_sites == []
        assert n_aa == 7

    def test_parse_modifications_with_oxidation(self):
        """Test parsing sequence with oxidation."""
        sequence = "PEPTM+15.995IDE"
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPTMIDE"
        assert mods == ["Oxidation@M"]
        assert mod_sites == [5]
        assert n_aa == 8

    def test_parse_modifications_nterm_acetyl(self, test_peptide_base):
        """Test parsing sequence with N-terminal acetylation."""
        sequence = "+42.011" + test_peptide_base
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == test_peptide_base
        assert mods == ["Acetyl@Any_N-term"]
        assert mod_sites == [0]
        assert n_aa == 7

    def test_parse_modifications_nterm_mass_with_hyphen_delimiter(self, test_peptide_base):
        """A hyphen may delimit a bare N-terminal mass from the peptide."""
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(f"+42.011-{test_peptide_base}")

        assert aa_seq == test_peptide_base
        assert mods == ["Acetyl@Any_N-term"]
        assert mod_sites == [0]
        assert n_aa == 7

    def test_parse_modifications_multiple_mods(self):
        """Test parsing sequence with multiple modifications."""
        sequence = "+42.011PEPTM+15.995IDE"
        aa_seq, mods, mod_sites, _n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPTMIDE"
        assert len(mods) == 2
        assert "Acetyl@Any_N-term" in mods
        assert "Oxidation@M" in mods
        assert 0 in mod_sites
        assert 5 in mod_sites

    def test_parse_modifications_adjacent_proforma_mods(self):
        """Adjacent bracketed ProForma modifications should keep residue positions."""
        sequence = "PEPC[Carbamidomethyl]M[Oxidation]IDE"
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPCMIDE"
        assert mods == ["Carbamidomethyl@C", "Oxidation@M"]
        assert mod_sites == [4, 5]
        assert n_aa == 8

    def test_parse_modifications_with_unsigned_proforma_masses(self):
        """Unsigned bracketed numbers are mass shifts, not ontology names."""
        sequence = "PEPC[57.020]M[15.995]IDE"

        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPCMIDE"
        assert mods == ["Carbamidomethyl@C", "Oxidation@M"]
        assert mod_sites == [4, 5]
        assert n_aa == 8

    def test_parse_modifications_unknown_mod(self):
        """Test error on unknown modification."""
        sequence = "PEPTM+999.999IDE"  # Unknown mass shift

        with pytest.raises(ValueError, match="Unknown modification"):
            ModificationParser.parse_modifications(sequence)

    @pytest.mark.parametrize(
        "sequence",
        [
            "-145.085QTSEFLPSLF",
            "-147.053EKSGDVEM",
            "[-145.085]-QTSEFLPSLF",
            "[-147.053]-EKSGDVEM",
            "Q[-145.085]TSEFLPSLF",
            "E[-147.053]KSGDVEM",
            "PEPTQ-145.085IDE",
            "PEPTE-147.053IDE",
        ],
    )
    def test_pyro_glu_rejects_shifts_that_give_negative_residue_mass(self, sequence):
        with pytest.raises(ValueError, match="Unknown .*modification"):
            ModificationParser.parse_modifications(sequence)

    @pytest.mark.parametrize(
        ("sequence", "expected_sequence", "expected_mod"),
        [
            ("-17.027QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("[-17.027]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("(-17.03)QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("Q[-17.027]PEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("[Gln->pyro-Glu]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("Q[Gln->pyro-Glu]PEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("[Ammonia-loss]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("-18.011EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
            ("[-18.011]-EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
            ("E[-18.011]PEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
            ("[Glu->pyro-Glu]-EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
            ("E[Glu->pyro-Glu]PEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
        ],
    )
    def test_pyro_glu_replaces_first_residue(self, sequence, expected_sequence, expected_mod, alphabet):
        result = ModificationParser.parse_modifications(sequence)
        assert result == (expected_sequence, [expected_mod], [1], len(expected_sequence))
        tokens = alphabet.tokenize(result[0], ";".join(result[1]), ";".join(map(str, result[2])))
        assert tokens == [f"[{expected_mod}]", *expected_sequence[1:]]
        expected_mass = alphabet.masses[expected_sequence[0]] + MODIFICATIONS[f"[{expected_mod}]"]
        assert alphabet.masses[tokens[0]] == expected_mass

    @pytest.mark.parametrize("sequence", ["A[-17.027]PEPTIDE", "AQ[-17.027]PEPTIDE", "AE[-18.011]PEPTIDE"])
    def test_pyro_glu_requires_matching_first_residue(self, sequence):
        with pytest.raises(ValueError, match="Unknown modification at position"):
            ModificationParser.parse_modifications(sequence)

    def test_parse_modifications_invalid_format(self):
        """Test error on invalid sequence format."""
        sequence = "PEP@TIDE"  # Invalid character

        with pytest.raises(ValueError, match="Invalid sequence format"):
            ModificationParser.parse_modifications(sequence)

    def test_parse_modifications_negative_mass(self):
        """Test parsing with negative mass shift."""
        sequence = "+42.011Q-17.027PEPTIDE"
        aa_seq, mods, _mod_sites, _n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "QPEPTIDE"
        assert len(mods) == 2
        assert "Acetyl@Any_N-term" in mods
        assert "Gln->pyro-Glu@Q^Any_N-term" in mods

    @pytest.mark.parametrize(
        ("sequence", "expected_aa", "expected_mod", "expected_site"),
        [
            ("PEPTIDEK[+114.043]", "PEPTIDEK", "GG@K", 8),
            ("PEPTIDEK[+42.011]", "PEPTIDEK", "Acetyl@K", 8),
            ("PEPTIDEK[+14.016]", "PEPTIDEK", "Methyl@K", 8),
            ("PEPTIDER[+14.016]", "PEPTIDER", "Methyl@R", 8),
            ("PEPTIDER[+0.984]", "PEPTIDER", "Deamidated@R", 8),
            ("PEPTIDES[+203.079]", "PEPTIDES", "HexNAc@S", 8),
            ("PEPTIDET[+203.079]", "PEPTIDET", "HexNAc@T", 8),
            ("E[-18.011]PEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", 1),
        ],
    )
    def test_expanded_residues_parse(self, sequence, expected_aa, expected_mod, expected_site):
        """ModaNovo's expanded residues must parse, not fail.

        A parse failure nulls the confidence and drops the PSM from the
        confidence-gated metrics; an unmatched PTM must stay an ordinary miss.
        """
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == expected_aa
        assert mods == [expected_mod]
        assert mod_sites == [expected_site]
        assert n_aa == len(expected_aa)

    @pytest.mark.parametrize(
        ("sequence", "expected"),
        [
            ("[+42.011]-GKGPAGPR", ("GKGPAGPR", ["Acetyl@Any_N-term"], [0], 8)),
            ("[+43.006]-MHLANLK", ("MHLANLK", ["Carbamyl@Any_N-term"], [0], 7)),
            ("[-17.027]-QTSEFLPSLF", ("QTSEFLPSLF", ["Gln->pyro-Glu@Q^Any_N-term"], [1], 10)),
        ],
    )
    def test_proforma_terminal_bracket_sequence(self, sequence, expected):
        """ModaNovo writes N-terminal mods as a bracket tag with a '-' linker."""
        assert ModificationParser.parse_modifications(sequence) == expected

    def test_bracket_and_numeric_notation_agree(self):
        """ModaNovo's ProForma brackets and Casanovo's bare numerics must parse identically."""
        bracket = ModificationParser.parse_modifications("[+42.011]-M[+15.995]PEPTC[+57.021]IDE")
        numeric = ModificationParser.parse_modifications("+42.011M+15.995PEPTC+57.021IDE")

        assert bracket == numeric
        assert bracket == (
            "MPEPTCIDE",
            ["Acetyl@Any_N-term", "Oxidation@M", "Carbamidomethyl@C"],
            [0, 1, 6],
            9,
        )

    def test_bare_numeric_sequence_never_reaches_proforma_parser(self, monkeypatch):
        """Casanovo/AdaNovo output has no brackets and must keep taking the numeric path."""
        seen = []
        monkeypatch.setattr(
            ModificationParser,
            "_parse_proforma",
            staticmethod(lambda seq, **_kwargs: seen.append(seq)),
        )

        result = ModificationParser.parse_modifications("+42.011PEPTM+15.995IDEC+57.021")

        assert seen == []
        assert result == (
            "PEPTMIDEC",
            ["Acetyl@Any_N-term", "Oxidation@M", "Carbamidomethyl@C"],
            [0, 5, 9],
            9,
        )

    def test_nterm_acetyl_on_lysine_stays_terminal(self):
        """A leading +42.011 is the N-terminal acetyl even when the first residue is K.

        The lysine side-chain acetyl shares its mass, so only the bracket notation
        that attaches the tag to the residue may resolve to it.
        """
        assert ModificationParser.parse_modifications("+42.011KPEPTIDE") == (
            "KPEPTIDE",
            ["Acetyl@Any_N-term"],
            [0],
            8,
        )
        assert ModificationParser.parse_modifications("K[+42.011]PEPTIDE") == (
            "KPEPTIDE",
            ["Acetyl@K"],
            [1],
            8,
        )

    @pytest.mark.parametrize(
        ("sequence", "message"),
        [
            ("PEPT[+999.999]IDE", "Unknown modification at position 4"),
            ("[+999.999]-PEPTIDE", "Unknown N-terminal modification"),
            ("M[Acetyl]PEPTIDE", "Unknown modifications"),
            ("PEP[TIDE", "Invalid sequence format"),
            ("PEP[]TIDE", "Invalid sequence format"),
        ],
    )
    def test_bracket_sequences_still_raise_when_unparseable(self, sequence, message):
        """Both parse paths reject an unknown modification; neither silently falls back."""
        with pytest.raises(ValueError, match=message):
            ModificationParser.parse_modifications(sequence)

    @pytest.mark.parametrize(
        ("sequence", "expected"),
        [
            ("EQMM(+15.99)PER", ("EQMMPER", ["Oxidation@M"], [4], 7)),
            ("DC(+57.02)C(+57.02)PEPR", ("DCCPEPR", ["Carbamidomethyl@C", "Carbamidomethyl@C"], [2, 3], 7)),
            ("VEN(+.98)GNEATESVK", ("VENGNEATESVK", ["Deamidated@N"], [3], 12)),
            ("PEPTQ(+.98)IDE", ("PEPTQIDE", ["Deamidated@Q"], [5], 8)),
            ("(+42.01)PEPTIDE", ("PEPTIDE", ["Acetyl@Any_N-term"], [0], 7)),
        ],
    )
    def test_parenthesised_two_decimal_mass_shifts_parse(self, sequence, expected):
        """AdaNovo parenthesises its mass shifts and rounds them to two decimals.

        The mass tolerance absorbs the rounding, and '+.98' has no integer part.
        """
        assert ModificationParser.parse_modifications(sequence) == expected

    def test_parenthesised_and_bare_notation_agree(self):
        """AdaNovo's parentheses and Casanovo's bare numerics must parse identically."""
        parenthesised = ModificationParser.parse_modifications("(+42.01)M(+15.99)PEPTC(+57.02)IDE")
        bare = ModificationParser.parse_modifications("+42.011M+15.995PEPTC+57.021IDE")

        assert parenthesised == bare

    def test_parenthesised_mass_stays_residue_specific(self):
        """A rounded mass still has to match the residue it sits on.

        +15.99 is not a counter-example any more: the alphabet carries
        4-hydroxyproline, so it legitimately resolves on P as well as on M.
        """
        assert ModificationParser.parse_modifications("PEM(+15.99)PTIDE")[1] == ["Oxidation@M"]
        assert ModificationParser.parse_modifications("PEM(+57.02)PTIDE")[1] == ["Carbamidomethyl@M"]

        with pytest.raises(ValueError, match="Unknown modification at position 1"):
            ModificationParser.parse_modifications("P(+57.02)EPTIDE")

    @pytest.mark.parametrize(
        ("sequence", "message"),
        [
            ("M(+15.99PER", "Invalid sequence format"),
            ("MC+57.02)PEPR", "Invalid sequence format"),
            ("PEP()TIDE", "Invalid sequence format"),
            ("M(Oxidation)PEP", "Invalid sequence format"),
            ("M(+999.99)PER", "Unknown modification at position 1"),
            ("(+999.99)PEPTIDE", "Unknown N-terminal modification"),
        ],
    )
    def test_parenthesised_sequences_still_raise_when_unparseable(self, sequence, message):
        """An unbalanced parenthesis or an unresolvable mass must raise, never fall back."""
        with pytest.raises(ValueError, match=message):
            ModificationParser.parse_modifications(sequence)


class TestMGFParser:
    """Test the MGFParser class."""

    @pytest.mark.parametrize(
        ("headers", "scan_expected"),
        [
            pytest.param("TITLE=Index=999\nSCANS=123\n", 123, id="scans-over-title"),
            pytest.param("TITLE=999\nSCANS=0\n", 0, id="scan-zero-over-title"),
            pytest.param("SCANS=123\n", 123, id="scans-only"),
            pytest.param("TITLE=Index=999\n", 999, id="index-title"),
            pytest.param("TITLE=999\n", 999, id="numeric-title"),
            pytest.param("TITLE=descriptive title\n", 0, id="descriptive-title"),
            pytest.param("", 0, id="block-position"),
        ],
    )
    def test_process_single_file_scan_precedence(self, tmp_path, headers, scan_expected):
        input_mgf = tmp_path / "scan_metadata.mgf"
        input_mgf.write_text(
            f"BEGIN IONS\n{headers}PEPMASS=500.0\nCHARGE=2+\nSEQ=PEPTIDE\n"
            "ISOLATION_WINDOW_TARGET_MZ=500.0\nISOLATION_WINDOW_LOWER_OFFSET=0.7\n"
            "ISOLATION_WINDOW_UPPER_OFFSET=0.7\n100.0 10.0\nEND IONS\n"
        )

        assert MGFParser.process_single_file(input_mgf, tmp_path) == 1
        library = SpecLibFlat()
        library.load_hdf(str(input_mgf.with_suffix(".hdf")))
        assert library.precursor_df["spec_idx"].tolist() == [scan_expected]

    @pytest.mark.parametrize(("charge", "expected"), [("2+", 2), ("10+", 10)])
    def test_extract_charge(self, charge, expected):
        assert MGFParser._extract_charge({"charge": charge}) == expected

    @pytest.mark.parametrize("mode", list(ConversionMode))
    def test_missing_charge_survives_conversion_without_inventing_a_value(self, tmp_path, mode):
        source = tmp_path / "charges.mgf"
        _write_label_mgf(source, ["PEPTIDE"] * 3, charges=[2, None, 0])

        assert MGFParser.process_single_file(source, tmp_path, mode=mode) == 3
        library = SpecLibFlat()
        library.load_hdf(str(source.with_suffix(".hdf")))
        assert library.precursor_df["spec_idx"].tolist() == [10, 11, 12]
        np.testing.assert_equal(library.precursor_df["charge"].to_numpy(), [2.0, np.nan, 0.0])
        assert library.fragment_df["mz"].tolist() == [110.0, 210.0, 111.0, 211.0, 112.0, 212.0]

        output = tmp_path / "exported.mgf"
        convert_speclib_to_mgf(source.with_suffix(".hdf"), output, mode=mode)
        spectra = _parse_mgf_content(output)
        assert len(spectra) == 3
        assert [spectrum.get("charge") for spectrum in spectra] == [2, None, None]

    @pytest.mark.parametrize(
        ("params", "expected"),
        [({"rtinseconds": "120.5"}, 120.5), ({"rtinminutes": "2.5"}, 150.0), ({}, 0.0)],
    )
    def test_extract_retention_time(self, params, expected):
        assert MGFParser._extract_retention_time(params) == expected

    def test_extract_isolation_window_explicit_offsets(self):
        params = {
            "isolation_window_target_mz": "500.0",
            "isolation_window_lower_offset": "0.6",
            "isolation_window_upper_offset": "0.8",
        }

        window = MGFParser._extract_isolation_window_info(params)

        assert window == {
            "isolation_window_target_mz": 500.0,
            "isolation_window_lower_offset": 0.6,
            "isolation_window_upper_offset": 0.8,
        }

    def test_extract_isolation_window_total_width(self):
        params = {
            "isolation_window_target_mz": "500.0",
            "isolation_width": "1.4",
        }

        window = MGFParser._extract_isolation_window_info(params)

        assert window == {
            "isolation_window_target_mz": 500.0,
            "isolation_window_lower_offset": 0.7,
            "isolation_window_upper_offset": 0.7,
        }

    def test_extract_isolation_window_explicit_offsets_take_precedence(self):
        params = {
            "isolation_window_target_mz": "500.0",
            "isolation_window_lower_offset": "0.6",
            "isolation_window_upper_offset": "0.8",
            "isolation_width": "10.0",
        }

        window = MGFParser._extract_isolation_window_info(params)

        assert window["isolation_window_lower_offset"] == 0.6
        assert window["isolation_window_upper_offset"] == 0.8

    @pytest.mark.parametrize(
        "params",
        [
            pytest.param({}, id="absent"),
            pytest.param({"isolation_width": "1.4"}, id="width-without-target"),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_window_lower_offset": "0.7",
                },
                id="partial-offsets",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_window_lower_offset": "0.7",
                    "isolation_width": "1.4",
                },
                id="partial-offsets-do-not-fall-back-to-width",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "not-a-number",
                    "isolation_window_lower_offset": "0.7",
                    "isolation_window_upper_offset": "0.7",
                },
                id="nonnumeric",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_window_lower_offset": "inf",
                    "isolation_window_upper_offset": "0.7",
                },
                id="nonfinite",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_window_lower_offset": "-0.1",
                    "isolation_window_upper_offset": "0.7",
                },
                id="negative-offset",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_width": "-1.4",
                },
                id="negative-width",
            ),
        ],
    )
    def test_extract_isolation_window_invalid_metadata_returns_nan(self, params):
        window = MGFParser._extract_isolation_window_info(params)

        assert set(window) == set(ISOLATION_WINDOW_COLUMNS)
        assert all(np.isnan(value) for value in window.values())

    @patch("subprocess.run")
    @patch("builtins.open")
    def test_count_spectra_fallback(self, mock_open, mock_run):
        """Test fallback counting method when subprocess fails."""
        # Make subprocess fail
        mock_run.side_effect = subprocess.CalledProcessError(2, "Subprocess failed")

        # Mock file content
        mock_file = Mock()
        mock_file.__iter__ = Mock(return_value=iter(["BEGIN IONS\n", "TITLE=Test\n", "BEGIN IONS\n", "TITLE=Test2\n"]))
        mock_open.return_value.__enter__.return_value = mock_file

        count = MGFParser.count_spectra("test.mgf")
        assert count == 2


class TestMzMLParser:
    """Test the MzMLParser class."""

    @pytest.mark.parametrize(("scan_id", "index", "expected_id"), [("scan=123", 0, 123), ("scan_123", 5, 5)])
    def test_extract_precursor_info(self, scan_id, index, expected_id):
        info = MzMLParser._extract_precursor_info(_mzml_spectrum(scan_id=scan_id), index)
        assert info["precursor_mz"] == 500.0
        assert info["charge"] == 2
        assert info["rt"] == 100.0
        assert info["spec_idx"] == expected_id
        assert info["ms_level"] == 2

    @pytest.mark.parametrize(
        ("measured_mz", "charge", "expected_mz", "source"),
        [
            (499.5, 3, 499.5, "selected_ion"),
            (None, None, 500.0, "isolation_target"),
            (0, 0, 500.0, "isolation_target"),
        ],
    )
    def test_acquisition_precursors_survive_conversion(
        self, tmp_path, monkeypatch, caplog, measured_mz, charge, expected_mz, source
    ):
        spectrum = _mzml_spectrum(include_peaks=True)
        ion = spectrum["precursorList"]["precursor"]["selectedIonList"]["selectedIon"]
        ion.clear()
        if measured_mz is not None:
            ion["selected ion m/z"] = measured_mz
        if charge is not None:
            ion["charge state"] = charge
        spectrum.update(sequence="PEPTIDE", precursor_mz=999.0, charge=7)
        monkeypatch.setattr(
            "alphanovo.utils.converters.mzml_to_speclib.mzml.MzML",
            lambda *args, **kwargs: nullcontext(iter([spectrum])),
        )

        assert (
            MzMLParser.process_single_file(tmp_path / "acquired.mzML", tmp_path, mode=ConversionMode.SPECTRA_ONLY) == 1
        )
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / "acquired.hdf"))
        precursor = library.precursor_df.iloc[0]
        assert precursor.precursor_mz == expected_mz
        if charge is None:
            assert np.isnan(precursor.charge)
        else:
            assert precursor.charge == charge
        assert precursor.precursor_mz_source == source
        assert f"{int(source == 'isolation_target')} spectra use the instrument isolation target" in caplog.text
        assert f"{int(charge is None or charge == 0)} have unknown acquisition charge" in caplog.text
        assert library._fragment_df.mz.tolist() == spectrum["m/z array"]

    def test_extract_precursor_info_with_isolation_window(self):
        """Test extracting precursor isolation-window metadata from spectrum dict."""
        spectrum = _mzml_spectrum(
            isolation_window={
                "isolation window target m/z": 501.0,
                "isolation window lower offset": 0.4,
                "isolation window upper offset": 0.6,
            }
        )

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert info["precursor_mz"] == 500.0
        assert info["isolation_window_target_mz"] == 501.0
        assert info["isolation_window_lower_offset"] == 0.4
        assert info["isolation_window_upper_offset"] == 0.6

    def test_extract_precursor_info_without_isolation_window_records_nan(self, caplog):
        """A missing isolation window is recorded as NaN and logged, not raised.

        Enforcement is deferred to the inference scoring chokepoint (window mode).
        """
        spectrum = _mzml_spectrum(isolation_window=None)

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert np.isnan(info["isolation_window_target_mz"])
        assert np.isnan(info["isolation_window_lower_offset"])
        assert np.isnan(info["isolation_window_upper_offset"])
        assert "no isolation window" in caplog.text

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("isolation window target m/z", float("inf")),
            ("isolation window lower offset", "bad"),
            ("isolation window upper offset", -0.1),
        ],
    )
    def test_extract_precursor_info_malformed_isolation_window_records_nan(self, field, value, caplog):
        """Malformed isolation-window metadata is recorded as NaN and logged, not raised."""
        isolation_window = {
            "isolation window target m/z": 501.0,
            "isolation window lower offset": 0.4,
            "isolation window upper offset": 0.6,
        }
        isolation_window[field] = value
        spectrum = _mzml_spectrum(isolation_window=isolation_window)

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert np.isnan(info["isolation_window_target_mz"])
        assert np.isnan(info["isolation_window_lower_offset"])
        assert np.isnan(info["isolation_window_upper_offset"])
        assert "recording nan" in caplog.text.lower()

    def test_process_single_file_records_nan_for_incomplete_isolation_window(self, tmp_path, monkeypatch, caplog):
        """An incomplete isolation window is recorded as NaN; the spectrum is still written."""
        spectrum = _mzml_spectrum(
            isolation_window={
                "isolation window target m/z": 501.0,
                "isolation window lower offset": 0.4,
            },
            include_peaks=True,
        )
        monkeypatch.setattr(
            "alphanovo.utils.converters.mzml_to_speclib.mzml.MzML",
            lambda *args, **kwargs: nullcontext(iter([spectrum])),
        )

        count = MzMLParser.process_single_file(tmp_path / "bad.mzML", tmp_path, mode=ConversionMode.SPECTRA_ONLY)

        assert count == 1
        assert "missing isolation-window field" in caplog.text
        assert re.search(ALPHANOVO_PPM_INFERENCE_WARNING_REGEX, caplog.text)

    def test_conversion_only_reads_ms2_spectra(self, tmp_path, monkeypatch):
        spectra = [
            {**_mzml_spectrum(), "ms level": 1},
            _mzml_spectrum(include_peaks=True),
        ]
        monkeypatch.setattr(
            "alphanovo.utils.converters.mzml_to_speclib.mzml.MzML",
            lambda *args, **kwargs: nullcontext(iter(spectra)),
        )

        assert (
            MzMLParser.process_single_file(tmp_path / "validation.mzML", tmp_path, mode=ConversionMode.SPECTRA_ONLY)
            == 1
        )
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / "validation.hdf"))
        assert library.precursor_df["ms_level"].tolist() == [2]


class TestSpecLibToMGF:
    """Test the spectral library to MGF conversion functions."""

    @pytest.mark.parametrize("modification", ["Gln->pyro-Glu@Q^Any_N-term", "Glu->pyro-Glu@E^Any_N-term"])
    def test_get_mass_shift_keeps_full_precision(self, modification):
        assert _get_mass_shift(modification) == MODIFICATIONS[f"[{modification}]"]

    def test_format_sequence_with_mods_no_mods(self, test_peptide_base):
        """Test formatting sequence without modifications."""
        sequence = test_peptide_base
        mods_str = ""
        mod_sites_str = ""

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == test_peptide_base

    def test_format_sequence_with_mods_oxidation(self):
        """Test formatting sequence with oxidation."""
        sequence = "PEPTMIDE"
        mods_str = "Oxidation@M"
        mod_sites_str = "5"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "PEPTM+15.995IDE"

    @pytest.mark.parametrize(
        ("sequence", "modification", "expected"),
        [
            pytest.param(
                "QTSEFLPSLF",
                "Gln->pyro-Glu@Q^Any_N-term",
                "Q-17.027TSEFLPSLF",
                id="glutamine",
            ),
            pytest.param(
                "ETAAKIW",
                "Glu->pyro-Glu@E^Any_N-term",
                "E-18.011TAAKIW",
                id="glutamate",
            ),
        ],
    )
    @pytest.mark.parametrize("site", ["0", "1"])
    def test_format_sequence_with_residue_specific_nterm_modification(
        self,
        sequence,
        modification,
        expected,
        site,
    ):
        result = format_sequence_with_mods(sequence, modification, site)

        assert result == expected
        assert ModificationParser.parse_modifications(result) == (
            sequence,
            [modification],
            [1],
            len(sequence),
        )

    @pytest.mark.parametrize(
        ("sequence", "modification", "site"),
        [
            ("EPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "0"),
            ("QPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", "1"),
            ("AQPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "2"),
        ],
    )
    def test_format_pyro_glu_rejects_incompatible_residue_or_site(self, sequence, modification, site):
        with pytest.raises(ValueError, match="requires the first residue"):
            format_sequence_with_mods(sequence, modification, site)

    def test_format_rejects_annotations_that_would_overwrite_residue_modification(self):
        with pytest.raises(ValueError, match="Multiple modifications at site 1"):
            format_sequence_with_mods(
                "QPEPTIDE",
                "Gln->pyro-Glu@Q^Any_N-term;Deamidated@Q",
                "0;1",
            )

    def test_format_sequence_with_mods_nterm(self, test_peptide_base):
        """Test formatting sequence with N-terminal modification."""
        sequence = test_peptide_base
        mods_str = "Acetyl@Any_N-term"
        mod_sites_str = "0"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "+42.011" + test_peptide_base

    def test_format_sequence_with_mods_multiple(self):
        """Test formatting sequence with multiple modifications."""
        sequence = "PEPTMIDE"
        mods_str = "Acetyl@Any_N-term;Oxidation@M"
        mod_sites_str = "0;5"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "+42.011PEPTM+15.995IDE"

    def test_format_sequence_with_mods_unknown(self, test_peptide_base):
        with pytest.raises(ValueError, match="Unknown modification"):
            format_sequence_with_mods(test_peptide_base, "UnknownMod@P", "1")

    def test_mixed_reference_mass_shift_roundtrip_preserves_internal_methionine(self):
        sequence = "AMGIMNSFVNDIFER"
        modifications = ["Carbamidomethyl@M", "MassShift:-29.992806@M", "Deamidated@N"]
        formatted = format_sequence_with_mods(sequence, ";".join(modifications), "2;5;6")
        assert "M[MassShift:-29.992806]" in formatted
        parsed = ModificationParser.parse_modifications(formatted)
        assert parsed == (sequence, modifications, [2, 5, 6], len(sequence))
        assert _get_mass_shift(modifications[1]) == -29.992806
        literal = "[MassShift:-29.992806@M]"
        alphabet = Alphabet(modifications=MODIFICATIONS | {literal: -29.992806})
        tokens = alphabet.tokenize(parsed[0], ";".join(parsed[1]), ";".join(map(str, parsed[2])))
        assert len(tokens) == len(sequence)
        assert tokens[4] == literal
        assert alphabet.masses[tokens[4]] == alphabet.masses["M"] - 29.992806

    def test_literal_internal_shift_is_distinct_from_named_terminal_chemistry(self):
        modifications = ["MassShift:-29.992806@M", "Met->Hse@M^Any_C-term"]
        formatted = format_sequence_with_mods("AMM", ";".join(modifications), "2;-1")
        assert ModificationParser.parse_modifications(formatted) == ("AMM", modifications, [2, 3], 3)

    def test_literal_terminal_and_residue_deltas_preserve_exact_text_and_sites(self):
        modifications = [
            "MassShift:+3.5@Any_N-term",
            "MassShift:+12.345678901234567@M",
            "MassShift:-1.25@Any_C-term",
        ]
        formatted = format_sequence_with_mods("PEPTMIDE", ";".join(modifications), "0;5;-1")
        assert ModificationParser.parse_modifications(formatted) == ("PEPTMIDE", modifications, [0, 5, -1], 8)
        assert "[MassShift:+12.345678901234567]" in formatted

    @pytest.mark.parametrize("delta", ["+nan", "+inf", "-inf", "+1e999"])
    def test_literal_nonfinite_mass_fails_export_and_parse(self, delta):
        with pytest.raises(ValueError, match="Nonfinite literal mass shift"):
            format_sequence_with_mods("MPEPTIDE", f"MassShift:{delta}@M", "1")
        with pytest.raises(ValueError, match="Nonfinite literal mass shift"):
            ModificationParser.parse_modifications(f"M[MassShift:{delta}]PEPTIDE")

    @pytest.mark.parametrize("delta", ["+", "12.3", "+1_000"])
    def test_malformed_literal_mass_fails_export_and_parse(self, delta):
        with pytest.raises(ValueError, match="Invalid literal mass shift"):
            format_sequence_with_mods("MPEPTIDE", f"MassShift:{delta}@M", "1")
        with pytest.raises(ValueError, match="Invalid literal mass shift"):
            ModificationParser.parse_modifications(f"M[MassShift:{delta}]PEPTIDE")

    @pytest.mark.parametrize("site", ["0", "-1", "99"])
    def test_residue_annotation_cannot_disappear_at_an_invalid_site(self, site):
        with pytest.raises(ValueError, match="does not match site"):
            format_sequence_with_mods("MPEPTIDE", "MassShift:+3.5@M", site)


class TestIntegratedConversions:
    """Integration tests using real test data files."""

    @pytest.mark.parametrize(
        ("annotated_sequence", "sequence", "modification"),
        [
            ("[-17.027]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("-18.011EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
        ],
    )
    def test_pyro_glu_mgf_hdf_roundtrip_preserves_residues_and_observed_mass(
        self, tmp_path, alphabet, annotated_sequence, sequence, modification
    ):
        input_mgf = tmp_path / "pyroglu.mgf"
        input_mgf.write_text(
            "BEGIN IONS\nTITLE=Index=17\nPEPMASS=500.123456\nCHARGE=2+\nRTINSECONDS=10\n"
            f"SEQ={annotated_sequence}\nISOLATION_WINDOW_TARGET_MZ=500.1\nISOLATION_WIDTH=1.4\n"
            "100.0 10.0\n200.0 20.0\nEND IONS\n"
        )
        assert MGFParser.process_single_file(input_mgf, tmp_path) == 1
        hdf = tmp_path / "pyroglu.hdf"
        library = SpecLibFlat()
        library.load_hdf(str(hdf))
        row = library.precursor_df.iloc[0]
        assert (row["sequence"], row["mods"], row["mod_sites"], row["nAA"]) == (
            sequence,
            modification,
            "1",
            len(sequence),
        )
        assert row["precursor_mz_observed"] == 500.123456
        assert row["charge_observed"] == 2
        tokens = alphabet.encode(row["sequence"], row["mods"], row["mod_sites"])
        assert len(tokens) == len(sequence)
        assert alphabet.tokens_to_mod_annotations(tokens) == (sequence, modification, "1")

        library.precursor_df["precursor_mz"] = 123.456
        library.precursor_df["charge"] = 5
        library.save_hdf(str(hdf))
        output_mgf = tmp_path / "exported.mgf"
        convert_speclib_to_mgf(hdf, output_mgf)
        with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
            assert MGFParser.process_single_file(output_mgf, tmp_path) == 1
        roundtrip = SpecLibFlat()
        roundtrip.load_hdf(str(tmp_path / "exported.hdf"))
        result = roundtrip.precursor_df.iloc[0]
        assert (result["sequence"], result["mods"], result["mod_sites"], result["nAA"]) == (
            sequence,
            modification,
            "1",
            len(sequence),
        )
        assert result["precursor_mz"] == 500.123456
        assert result["precursor_mz_observed"] == 500.123456
        assert result["charge"] == 2
        assert result["charge_observed"] == 2

    def test_mgf_to_hdf_conversion(self, converted_mgf):
        """Test complete MGF to HDF conversion without window metadata."""
        assert converted_mgf.warning_count == 1
        assert converted_mgf.num_spectra > 0
        assert converted_mgf.hdf_path.exists()

        speclib = SpecLibFlat()
        speclib.load_hdf(str(converted_mgf.hdf_path))
        assert len(speclib.precursor_df) == converted_mgf.num_spectra
        assert speclib.precursor_df["charge_observed"].equals(speclib.precursor_df["charge"])
        window_columns = list(ISOLATION_WINDOW_COLUMNS)
        assert speclib.precursor_df[window_columns].isna().all().all()

    def test_mgf_to_hdf_conversion_persists_isolation_width(self, tmp_path):
        mgf_file = tmp_path / "with_windows.mgf"
        mgf_file.write_text(
            """BEGIN IONS
TITLE=Index=1,SourceFile=with_windows
PEPMASS=500.0
CHARGE=2+
RTINSECONDS=10.0
ISOLATION_WINDOW_TARGET_MZ=500.1
ISOLATION_WIDTH=1.4
100.0 10.0
END IONS
"""
        )

        num_spectra = MGFParser.process_single_file(mgf_file, tmp_path, mode=ConversionMode.SPECTRA_ONLY)

        assert num_spectra == 1
        speclib = SpecLibFlat()
        speclib.load_hdf(str(tmp_path / "with_windows.hdf"))
        row = speclib.precursor_df.iloc[0]
        assert row["isolation_window_target_mz"] == pytest.approx(500.1)
        assert row["isolation_window_lower_offset"] == pytest.approx(0.7)
        assert row["isolation_window_upper_offset"] == pytest.approx(0.7)

    def test_mzml_to_hdf_conversion(self, converted_mzml):
        """Test complete mzML to HDF conversion."""
        hdf_path, num_spectra = converted_mzml
        assert hdf_path.exists()
        assert num_spectra > 0

        speclib = SpecLibFlat()
        speclib.load_hdf(str(hdf_path))
        assert len(speclib.precursor_df) == num_spectra
        assert speclib.precursor_df["charge_observed"].equals(speclib.precursor_df["charge"])
        np.testing.assert_allclose(
            speclib.precursor_df["isolation_window_lower_offset"].dropna().unique(),
            [0.699999988079],
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            speclib.precursor_df["isolation_window_upper_offset"].dropna().unique(),
            [0.699999988079],
            rtol=1e-6,
        )
        assert speclib.precursor_df["isolation_window_target_mz"].notna().any()

    def test_hdf_to_mgf_conversion(self, converted_mgf):
        """Test complete HDF to MGF conversion."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = Path(temp_dir) / "output.mgf"

            # Convert the file
            convert_speclib_to_mgf(converted_mgf.hdf_path, output_file)

            # Check output file exists and has content
            assert output_file.exists()
            assert output_file.stat().st_size > 0

            # Verify MGF format
            with open(output_file) as f:
                content = f.read()
                assert "BEGIN IONS" in content
                assert "END IONS" in content

    def test_process_folder_conversion(self, converted_mgf):
        """Test folder processing for HDF to MGF conversion."""
        input_folder = tmp_path / "input"
        output_folder = tmp_path / "output"

        # Copy test file to input folder
        input_folder.mkdir()

            shutil.copy2(converted_mgf.hdf_path, input_folder / "test.hdf")

        # Process folder
        process_folder(input_folder, output_folder, mode=ConversionMode.SPECTRA_ONLY)

        # Check output
        output_file = output_folder / "test.mgf"
        assert output_file.exists()

    def test_file_pattern_processing(self, tmp_path):
        """Test processing files using patterns."""
        output_folder = tmp_path

        # Use pattern to find MGF files
        pattern = str(TEST_DATA_DIR / "small.mgf")

        # This should process without errors
        BaseSpectrumConverter.process_file_patterns(
            [pattern], output_folder, MGFParser, n_jobs=1, mode=ConversionMode.SPECTRA_ONLY
        )
        assert (output_folder / "small.hdf").is_file()

    def test_parallel_processing(self, tmp_path):
        """Test parallel processing functionality."""
        output_folder = tmp_path

        # Test with n_jobs > 1 (but still using only one file)
        files = [SMALL_MGF]
        MGFParser.process_files_parallel(files, output_folder, n_jobs=2, mode=ConversionMode.SPECTRA_ONLY)

        # Should complete without errors
        output_file = output_folder / "small.hdf"
        assert output_file.exists()


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_mgf_titles_without_scan_numbers_get_their_running_index(self, tmp_path):
        """Spectra whose TITLE carries no number are numbered by position, with the file recorded."""
        mgf_path = tmp_path / "untitled.mgf"
        mgf_path.write_text(
            "BEGIN IONS\nTITLE=first\nPEPMASS=500.0\nCHARGE=2+\nRTINSECONDS=10\n100.0 1.0\nEND IONS\n"
            "BEGIN IONS\nTITLE=second\nPEPMASS=600.0\nCHARGE=2+\nRTINSECONDS=20\n200.0 1.0\nEND IONS\n"
        )
        output_folder = tmp_path / "output"
        output_folder.mkdir()

        MGFParser.process_single_file(mgf_path, output_folder, mode=ConversionMode.SPECTRA_ONLY)

        converted = SpecLibFlat()
        converted.load_hdf(str(output_folder / "untitled.hdf"))
        assert converted.precursor_df["spec_idx"].tolist() == [0, 1]
        assert converted.precursor_df["source_file"].tolist() == ["untitled.mgf", "untitled.mgf"]

    @pytest.mark.parametrize("sequence", ["-145.085QPEPTIDE", "-147.053EPEPTIDE"])
    def test_mgf_conversion_rejects_invalid_annotation_without_reducing_cohort(self, tmp_path, sequence):
        input_mgf = tmp_path / "invalid_annotation.mgf"
        input_mgf.write_text(
            "".join(
                "BEGIN IONS\nTITLE=Index="
                f"{index}\nPEPMASS=500.0\nCHARGE=2+\nSEQ={peptide}\n"
                "ISOLATION_WINDOW_TARGET_MZ=500.0\nISOLATION_WIDTH=1.4\n100.0 10.0\nEND IONS\n"
                for index, peptide in enumerate(("PEPTIDE", sequence), start=1)
            )
        )

        with pytest.raises(ValueError, match="Unknown N-terminal modification"):
            MGFParser.process_single_file(input_mgf, tmp_path)
        assert not (tmp_path / "invalid_annotation.hdf").exists()

    def test_hdf_export_rejects_missing_observed_precursor(self, tmp_path):
        output = tmp_path / "unproven.mgf"
        with pytest.raises(ValueError, match="requires precursor_mz_observed"):
            convert_speclib_to_mgf(SMALL_HDF, output)
        assert not output.exists()

    def test_hdf_export_rejects_missing_observed_charge(self, tmp_path, converted_mgf):
        library = SpecLibFlat()
        library.load_hdf(str(converted_mgf.hdf_path))
        library.precursor_df.drop(columns="charge_observed", inplace=True)
        input_hdf = tmp_path / "missing_charge.hdf"
        library.save_hdf(str(input_hdf))
        output = tmp_path / "missing_charge.mgf"

        with pytest.raises(ValueError, match="requires charge_observed"):
            convert_speclib_to_mgf(input_hdf, output)
        assert not output.exists()

    @pytest.mark.parametrize("invalid_charge", [np.nan, np.inf, 0.0, -1.0, 2.5])
    def test_hdf_export_rejects_invalid_observed_charge(self, tmp_path, converted_mgf, invalid_charge):
        library = SpecLibFlat()
        library.load_hdf(str(converted_mgf.hdf_path))
        library.precursor_df["charge_observed"] = library.precursor_df["charge_observed"].astype(float)
        library.precursor_df.loc[0, "charge_observed"] = invalid_charge
        input_hdf = tmp_path / "invalid_charge.hdf"
        library.save_hdf(str(input_hdf))
        output = tmp_path / "invalid_charge.mgf"

        with pytest.raises(ValueError, match="requires finite positive integer observed charges"):
            convert_speclib_to_mgf(input_hdf, output)
        assert not output.exists()

    @pytest.mark.parametrize("invalid_mz", [np.nan, np.inf, 0.0, -1.0])
    def test_hdf_export_rejects_invalid_observed_precursor(self, tmp_path, converted_mgf, invalid_mz):
        library = SpecLibFlat()
        library.load_hdf(str(converted_mgf.hdf_path))
        library.precursor_df.loc[0, "precursor_mz_observed"] = invalid_mz
        input_hdf = tmp_path / "invalid_mz.hdf"
        library.save_hdf(str(input_hdf))
        output = tmp_path / "invalid_mz.mgf"

        with pytest.raises(ValueError, match="requires finite positive observed precursor"):
            convert_speclib_to_mgf(input_hdf, output)
        assert not output.exists()

    def test_mgf_parser_malformed_spectrum(self):
        """Test MGF parser raises ValueError for malformed spectrum."""
        # Create malformed MGF file
        malformed_mgf = tmp_path / "malformed.mgf"
        with open(malformed_mgf, "w") as f:
            f.write("BEGIN IONS\n")
            f.write("TITLE=Test\n")
            f.write("PEPMASS=\n")  # Missing value
            f.write("CHARGE=invalid\n")  # Invalid charge
            f.write("END IONS\n")

        output_folder = tmp_path / "output"
        output_folder.mkdir()

        # Should raise ValueError for malformed spectrum
        with pytest.raises(pyteomics.auxiliary.structures.PyteomicsError):
            MGFParser.process_single_file(malformed_mgf, output_folder, mode=ConversionMode.SPECTRA_ONLY)

    def test_empty_file_handling(self, tmp_path):
        """Test handling of empty files."""
        empty_mgf = tmp_path / "empty.mgf"
        empty_mgf.touch()  # Create empty file

        output_folder = tmp_path / "output"
        output_folder.mkdir()

        # Should raise ValueError for empty file
        with pytest.raises(ValueError):
            MGFParser.process_single_file(empty_mgf, output_folder, mode=ConversionMode.SPECTRA_ONLY)

    def test_invalid_hdf_file(self, tmp_path):
        """Test error handling for invalid HDF files."""
        invalid_hdf = tmp_path / "invalid.hdf"
        invalid_hdf.write_text("This is not an HDF file")

        output_mgf = tmp_path / "output.mgf"

        # Should raise appropriate error
        with pytest.raises(typer.Exit):
            convert_speclib_to_mgf(invalid_hdf, output_mgf)

    def test_nonexistent_input_file(self, tmp_path):
        """Test error handling for nonexistent input files."""
        nonexistent_file = Path("does_not_exist.mgf")

        output_folder = tmp_path

        # Should raise appropriate error
        with pytest.raises(FileNotFoundError):
            MGFParser.process_single_file(nonexistent_file, output_folder, mode=ConversionMode.SPECTRA_ONLY)


def _assert_column_values_match(converted, reference, column):
    """Assert two precursor columns hold the same values, tolerating integer width."""
    if np.issubdtype(converted.dtype, np.floating) and np.issubdtype(reference.dtype, np.floating):
        np.testing.assert_allclose(
            converted.values,
            reference.values,
            rtol=1e-5,
            atol=1e-8,
            err_msg=f"Float column {column} values don't match",
        )
    else:
        np.testing.assert_array_equal(converted.values, reference.values, err_msg=f"Column {column} values don't match")


def _parse_mgf_content(mgf_path):
    """Parse MGF file and extract comparable data."""
    spectra = []
    with open(mgf_path) as f:
        content = f.read()

    # Split by spectrum
    spectrum_blocks = content.split("BEGIN IONS")[1:]  # Skip empty first element

    for block in spectrum_blocks:
        if "END IONS" not in block:
            continue

        lines = block.strip().split("\n")
        spectrum_data = {}
        peaks = []

        for line in lines:
            stripped_line = line.strip()
            if stripped_line.startswith("PEPMASS="):
                spectrum_data["pepmass"] = float(stripped_line.split("=")[1])
            elif stripped_line.startswith("CHARGE="):
                spectrum_data["charge"] = int(stripped_line.split("=")[1].replace("+", ""))
            elif stripped_line.startswith("SEQ="):
                spectrum_data["sequence"] = stripped_line.split("=")[1]
            elif stripped_line.startswith("RTINSECONDS="):
                spectrum_data["rt"] = float(stripped_line.split("=")[1])
            elif " " in stripped_line and not stripped_line.startswith(("TITLE=", "END")):
                # This should be a peak line
                try:
                    mz, intensity = map(float, stripped_line.split())
                    peaks.append((mz, intensity))
                except ValueError:
                    continue

        spectrum_data["peaks"] = peaks
        spectra.append(spectrum_data)

    return spectra


class TestReferenceFileComparison:
    """Test that conversion outputs match reference files in the conversion directory."""

    def test_hdf_to_mgf_matches_reference(self, tmp_path, converted_mgf):
        """Test that HDF to MGF conversion produces output matching the reference MGF file."""
        converted_path = tmp_path / "converted.mgf"
        convert_speclib_to_mgf(converted_mgf.hdf_path, converted_path)

        converted_spectra = _parse_mgf_content(converted_path)
        reference_spectra = _parse_mgf_content(SMALL_MGF)

        assert len(converted_spectra) == len(reference_spectra)

        for conv_spec, ref_spec in zip(converted_spectra, reference_spectra, strict=False):
            if "pepmass" in conv_spec and "pepmass" in ref_spec:
                assert abs(conv_spec["pepmass"] - ref_spec["pepmass"]) < 1e-6
            if "charge" in conv_spec and "charge" in ref_spec:
                assert conv_spec["charge"] == ref_spec["charge"]
            if "rt" in conv_spec and "rt" in ref_spec:
                assert abs(conv_spec["rt"] - ref_spec["rt"]) < 1e-6

            assert len(conv_spec["peaks"]) == len(ref_spec["peaks"])
            for (conv_mz, conv_int), (ref_mz, ref_int) in zip(conv_spec["peaks"], ref_spec["peaks"], strict=False):
                assert abs(conv_mz - ref_mz) < 1e-6
                assert abs(conv_int - ref_int) < 1e-6

    @pytest.mark.parametrize("source_format", ["mgf", "mzml"])
    def test_conversion_preserves_data_integrity(self, request, source_format):
        hdf_path, count = request.getfixturevalue(f"converted_{source_format}")
        reference = SpecLibFlat()
        reference.load_hdf(str(SMALL_HDF))
        converted = SpecLibFlat()
        converted.load_hdf(str(hdf_path))

        assert count > 0
        assert len(converted.precursor_df) == count == len(reference.precursor_df)
        assert len(converted._fragment_df) == len(reference._fragment_df)
        assert {"charge_observed", "precursor_mz_observed"}.isdisjoint(converted.precursor_df.columns)
        required_columns = {
            "charge",
            "precursor_mz",
            "rt",
            "nAA",
            "sequence",
            "flat_frag_start_idx",
            "flat_frag_stop_idx",
            "spec_idx",
        }
        if source_format == "mzml":
            required_columns.add("ms_level")
            for column in ISOLATION_WINDOW_COLUMNS[1:]:
                np.testing.assert_allclose(
                    converted.precursor_df[column].dropna().unique(), [0.699999988079], rtol=1e-6
                )
            assert converted.precursor_df["isolation_window_target_mz"].notna().any()
        else:
            assert converted.precursor_df[list(ISOLATION_WINDOW_COLUMNS)].isna().all().all()
        assert required_columns <= set(converted.precursor_df.columns) & set(reference.precursor_df.columns)
        for column in ("mz", "intensity"):
            np.testing.assert_allclose(
                converted._fragment_df[column], reference._fragment_df[column], rtol=1e-5, atol=1e-8
            )

        # source_file identifies the input, which differs between the MGF and mzML copies.
        common_columns = (set(converted.precursor_df.columns) & set(reference.precursor_df.columns)) - {"source_file"}
        for column in common_columns:
            if source_format == "mgf" and column in ISOLATION_WINDOW_COLUMNS:
                assert reference.precursor_df[column].notna().all()
            else:
                _assert_column_values_match(converted.precursor_df[column], reference.precursor_df[column], column)
