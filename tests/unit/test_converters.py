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

import csv
import math
import re
import shutil
import subprocess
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
from alphanovo.peptides import format_sequence_with_mods, modification_metadata
from alphanovo.peptides.parsing import (
    NUMERIC_MODIFICATIONS,
    Modification,
    match_modification_mass,
    parse_modified_sequence,
)
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.speclib_to_mgf import (
    convert_speclib_to_mgf,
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
    num_spectra = MGFParser.process_single_file(SMALL_MGF, output_folder)
    return ConvertedMGF(output_folder / "small.hdf", num_spectra)


@pytest.fixture(scope="module")
def converted_mzml(tmp_path_factory) -> tuple[Path, int]:
    """Convert ``small.mzML`` to HDF once and share the product across tests."""
    output_folder = tmp_path_factory.mktemp("mzml_to_hdf")
    num_spectra = MzMLParser.process_single_file(SMALL_MZML, output_folder, mode=ConversionMode.SPECTRA_ONLY)
    return output_folder / "small.hdf", num_spectra


@pytest.fixture(params=[(MGFParser, "mgf"), (MzMLParser, "mzML")], ids=["mgf", "mzml"])
def label_source(request, tmp_path, monkeypatch):
    converter, suffix = request.param
    labels = [
        "M(+15.99)PEP",
        "C[Carbamidomethyl][Ammonia-loss]HEGGQSYK",
        "AK[Label:13C(6)15N(2)+Acetyl]A",
        "M[MassShift:+1.125]PEP",
        "M[+999]PEP",
        "",
        "PEPTIDE",
    ]
    path = tmp_path / f"labels.{suffix}"
    spectra = [
        {
            **_mzml_spectrum(include_peaks=True, scan_id=f"scan={index}"),
            "seq": label,
            "m/z array": [100.0 + index, 200.0 + index],
        }
        for index, label in enumerate(labels, start=10)
    ]
    if suffix == "mgf":
        path.write_text(
            "".join(
                f"BEGIN IONS\nSCANS={index}\nPEPMASS=500.0\nCHARGE=2+\nRTINSECONDS=100\nSEQ={label}\n"
                "ISOLATION_WINDOW_TARGET_MZ=500.0\nISOLATION_WINDOW_LOWER_OFFSET=0.7\n"
                f"ISOLATION_WINDOW_UPPER_OFFSET=0.7\n{100.0 + index} 10.0\n{200.0 + index} 20.0\nEND IONS\n"
                for index, label in enumerate(labels, start=10)
            )
        )
    else:
        monkeypatch.setattr(
            "alphanovo.utils.converters.mzml_to_speclib.mzml.MzML", lambda *args, **kwargs: nullcontext(iter(spectra))
        )
    return converter, path, labels


@pytest.mark.parametrize(
    ("reference_labels", "require_labels"),
    [(False, False), (False, True), (True, False)],
    ids=["inference", "supervised", "reference"],
)
def test_conversion_label_modes(label_source, tmp_path, caplog, reference_labels, require_labels):
    converter, path, labels = label_source
    expected_ids = [10, 16] if require_labels else list(range(10, 17))
    assert converter.process_single_file(
        path, tmp_path, reference_labels=reference_labels, require_labels=require_labels
    ) == len(expected_ids)
    library = SpecLibFlat()
    library.load_hdf(str(path.with_suffix(".hdf")))
    df = library.precursor_df
    assert df["spec_idx"].tolist() == expected_ids
    assert df["source_file"].tolist() == [path.name] * len(expected_ids)
    assert "source_spectrum_id" not in df
    assert df["precursor_mz"].tolist() == [500.0] * len(expected_ids)
    assert df["charge"].tolist() == [2] * len(expected_ids)
    assert df["rt"].tolist() == [100.0] * len(expected_ids)
    if require_labels:
        assert df["sequence"].tolist() == ["MPEP", "PEPTIDE"]
        assert "dropped 5 of 7 spectra" in caplog.text
    else:
        assert df["sequence"].tolist() == (
            ["MPEP", "CHEGGQSYK", "AKA", "MPEP", "", "", "PEPTIDE"]
            if reference_labels
            else ["MPEP", "", "", "", "", "", "PEPTIDE"]
        )
    assert df["nAA"].tolist() == df["sequence"].str.len().tolist()
    if reference_labels:
        assert df.loc[1, "mods"] == "Carbamidomethyl@C;Ammonia-loss@C^Any_N-term"
        assert df.loc[1, "mod_sites"] == "1;1"
        assert df.loc[2, "mods"] == "Label:13C(6)15N(2)+Acetyl@K"
        assert df.loc[3, "mods"] == "MassShift:+1.125@M"
    else:
        assert df.loc[1:, ["mods", "mod_sites"]].eq("").all().all()
        assert "Multiple residue annotations at site 1" in caplog.text
        assert "tokens outside the fixed vocabulary" in caplog.text
    assert "no compatible candidate within 0.01 Da" in caplog.text
    assert labels[4] in caplog.text
    assert "Clearing label." in caplog.text
    np.testing.assert_array_equal(
        library.fragment_df["mz"], [mz + index for index in expected_ids for mz in (100.0, 200.0)]
    )
    np.testing.assert_array_equal(library.fragment_df["intensity"], [10.0, 20.0] * len(expected_ids))
    assert df["flat_frag_start_idx"].tolist() == list(range(0, len(expected_ids) * 2, 2))
    assert df["flat_frag_stop_idx"].tolist() == list(range(2, len(expected_ids) * 2 + 1, 2))


@pytest.mark.parametrize("label_source", [(MGFParser, "mgf")], indirect=True, ids=["mgf"])
def test_reference_labels_arrow_roundtrip(label_source, tmp_path):
    converter, path, _labels = label_source
    converter.process_single_file(path, tmp_path, reference_labels=True)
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


@pytest.mark.parametrize(
    ("names", "jobs"),
    [(("first",), 1), (("first", "second"), 1), (("first", "second"), 2)],
    ids=["single-file", "serial-files", "parallel-files"],
)
@pytest.mark.parametrize(
    ("option", "expected_ids", "expected_mods"),
    [
        ("--reference-labels", [10, 11, 12], ["", "MassShift:+1.125@M", ""]),
        ("--require-labels", [10], [""]),
    ],
)
def test_label_options_cli_reach_file_workers(tmp_path, names, jobs, option, expected_ids, expected_mods):
    for name in names:
        (tmp_path / f"{name}.mgf").write_text(
            "".join(
                f"BEGIN IONS\nSCANS={index}\nPEPMASS=500.0\nCHARGE=2+\nSEQ={label}\n100.0 10.0\nEND IONS\n"
                for index, label in enumerate(["PEPTIDE", "M[MassShift:+1.125]PEP", ""], start=10)
            )
        )
    app = BaseSpectrumConverter.create_cli_app("MGF", "*.mgf", MGFParser)
    result = CliRunner().invoke(app, [str(tmp_path / "*.mgf"), "--output", str(tmp_path), option, "--jobs", str(jobs)])
    assert result.exit_code == 0, result.output
    for name in names:
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / f"{name}.hdf"))
        assert library.precursor_df["spec_idx"].tolist() == expected_ids
        assert library.precursor_df["mods"].tolist() == expected_mods


@pytest.mark.parametrize("label", ["", "M[MassShift:+1.125]PEP"])
def test_supervised_conversion_rejects_files_without_usable_labels(tmp_path, label):
    source = tmp_path / "unusable.mgf"
    source.write_text(f"BEGIN IONS\nSCANS=10\nPEPMASS=500.0\nCHARGE=2+\nSEQ={label}\n100.0 10.0\nEND IONS\n")
    with pytest.raises(ValueError, match="No precursor or fragment data to save"):
        MGFParser.process_single_file(source, tmp_path, require_labels=True)
    assert not source.with_suffix(".hdf").exists()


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
            (None, {"sequence": "", "mods": "", "mod_sites": "", "nAA": 0}),
            ("", {"sequence": "", "mods": "", "mod_sites": "", "nAA": 0}),
            (
                "[Acetyl]-PEPTM[Oxidation]K",
                {"sequence": "PEPTMK", "mods": "Acetyl@Any_N-term;Oxidation@M", "mod_sites": "0;5", "nAA": 6},
            ),
            ("PEPK[GlyGly]", {"sequence": "PEPK", "mods": "GG@K", "mod_sites": "4", "nAA": 4}),
        ],
    )
    def test_label_columns_use_alphabase_modification_names(self, seq, expected):
        assert BaseSpectrumConverter.label_columns(seq) == expected

    @pytest.mark.parametrize(
        ("label", "mods", "sites"),
        [
            ("-145.085QPEPTIDE", "no compatible candidate within 0.01 Da"),
            ("[Acetyl]-[Carbamyl]-PEPTIDE", "Repeated bracketed N-terminal tags"),
            ("AM[Met->Hse]A", "not defined for residue M at position 2"),
        ],
    )
    def test_invalid_label_warns_and_clears_columns(self, label, reason, caplog):
        assert BaseSpectrumConverter.label_columns(label) == {"sequence": "", "mods": "", "mod_sites": "", "nAA": 0}
        assert any(
            record.levelname == "WARNING" and label in record.message and reason in record.message
            for record in caplog.records
        )
        with expectation:
            BaseSpectrumConverter.validate_spectrum_arrays(mz, intensity)

    @pytest.mark.parametrize("error_type", [AttributeError, TypeError, RuntimeError])
    def test_unexpected_parser_errors_propagate(self, error_type):
        with (
            patch("pyteomics.proforma.ProForma.parse", side_effect=error_type("parser bug")),
            pytest.raises(error_type, match="parser bug"),
        ):
            BaseSpectrumConverter.label_columns("M[Oxidation]PEP")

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


class TestNumericModifications:
    """Test alphabet coverage and preservation of distinct modification masses."""

    def test_numeric_matching_preserves_nearby_distinct_mass_deltas(self, monkeypatch):
        candidates = (
            Modification("K", 10.00001, "First@K"),
            Modification("K", 10.00002, "Closest@K"),
            Modification("K", 10.00001, "ExactAlias@K"),
        )
        monkeypatch.setattr("alphanovo.peptides.parsing.NUMERIC_MODIFICATIONS", candidates)
        assert match_modification_mass("K", 10.000019, 1) == "Closest@K"

    def test_allow_list_covers_alphabet_chemistry_and_declared_additions(self):
        alphabet_masses = {token.strip("[]"): mass for token, mass in MODIFICATIONS.items()}
        additional_masses = {"HexNAc@S": 203.079, "HexNAc@T": 203.079, "Carbamyl@Any_N-term": 43.006}
        alphabet_chemistry = {
            (name.partition("@")[2].replace("Protein_N-term", "Any_N-term"), mass)
            for name, mass in alphabet_masses.items()
        }
        assert all((name.partition("@")[2], mass) not in alphabet_chemistry for name, mass in additional_masses.items())
        assert [(mod.name, mod.mass_shift) for mod in NUMERIC_MODIFICATIONS] == list(
            (alphabet_masses | additional_masses).items()
        )


class TestModifiedSequenceParsing:
    """Test annotation identities, notation support, and invalid input handling."""

    @pytest.mark.parametrize(
        ("fixture", "sequence", "modifications", "sites"),
        [
            ("adanovo_n_crassa_psm.mztab", "MLMPAGR", ["Oxidation@M", "Oxidation@M"], [1, 3]),
            ("modanovo_h_sapiens_psm.mztab", "SRGGGGGGGYQVSNLNAR", ["Methyl@R"], [2]),
        ],
    )
    def test_benchmark_prediction_files(self, fixture, sequence, modifications, sites):
        with (TEST_DATA_DIR / fixture).open(newline="") as source:
            prediction = next(csv.DictReader(source, delimiter="\t"))

        assert parse_modified_sequence(prediction["sequence"]) == (
            sequence,
            modifications,
            sites,
            len(sequence),
        )

    @pytest.mark.parametrize(
        ("residue", "mass", "site", "expected"),
        [
            ("M", 15.995, 1, "Oxidation@M"),
            ("M", 15.996, 1, "Oxidation@M"),
            ("M", 16.5, 1, None),
            (None, 42.011, 0, "Acetyl@Any_N-term"),
        ],
    )
    def test_get_modification_name(self, residue, mass, site, expected):
        assert match_modification_mass(residue, mass, site) == expected

    def test_get_modification_name_chooses_nearest_compatible_mass(self, monkeypatch):
        candidates = (
            Modification("K", 42.019, "Farther@K", position=1),
            Modification("M", 42.011, "WrongResidue@M"),
            Modification("K", 42.011, "WrongPosition@K", position=2),
            Modification("K", 42.012, "Closest@K"),
        )
        monkeypatch.setattr("alphanovo.peptides.parsing.NUMERIC_MODIFICATIONS", candidates)
        assert match_modification_mass("K", 42.011, 1) == "Closest@K"
        monkeypatch.setattr("alphanovo.peptides.parsing.NUMERIC_MODIFICATIONS", candidates[::-1])
        assert match_modification_mass("K", 42.011, 1) == "Closest@K"

    @pytest.mark.parametrize("sign", [-1, 1])
    @pytest.mark.parametrize(
        ("delta", "expected"),
        [(math.nextafter(0.01, 0), "Boundary@K"), (0.01, "Boundary@K"), (math.nextafter(0.01, math.inf), None)],
    )
    def test_numeric_tolerance_is_inclusive(self, monkeypatch, sign, delta, expected):
        monkeypatch.setattr("alphanovo.peptides.parsing.NUMERIC_MODIFICATIONS", (Modification("K", 0.0, "Boundary@K"),))
        assert match_modification_mass("K", sign * delta, 1) == expected

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(("position", "expected"), [(1, "Terminal@K"), (2, None)])
    def test_equal_errors_prefer_terminal_then_candidate_order(self, monkeypatch, reverse, position, expected):
        candidates = (
            Modification("K", 10.0, "First@K"),
            Modification("K", 10.0, "Second@K"),
            Modification("K", 10.0, "Terminal@K", position=1),
        )
        if reverse:
            candidates = candidates[::-1]
        monkeypatch.setattr("alphanovo.peptides.parsing.NUMERIC_MODIFICATIONS", candidates)
        assert match_modification_mass("K", 10.0, position) == (expected or ("Second@K" if reverse else "First@K"))

    @pytest.mark.parametrize(
        ("sequence", "expected"),
        [
            # Existing test_peptide_base fixture: unmodified control for the original converter tests.
            ("PEPTIDE", ("PEPTIDE", [], [])),
            # Existing converter test: bare oxidation delta on a constructed PEPTMIDE sequence.
            ("PEPTM+15.995IDE", ("PEPTMIDE", ["Oxidation@M"], [5])),
            # Existing converter test: constructed N-terminal acetylation of test_peptide_base.
            ("+42.011PEPTIDE", ("PEPTIDE", ["Acetyl@Any_N-term"], [0])),
            # Constructed hyphenated variant of the original bare N-terminal acetylation test.
            ("+42.011-PEPTIDE", ("PEPTIDE", ["Acetyl@Any_N-term"], [0])),
            # Added with bracketed-label conversion support; source spectrum for MHLANLK was not recorded.
            ("[+43.006]-MHLANLK", ("MHLANLK", ["Carbamyl@Any_N-term"], [0])),
            # Existing converter test: adjacent named CAM/Oxidation tags must retain their residue positions.
            ("PEPC[Carbamidomethyl]M[Oxidation]IDE", ("PEPCMIDE", ["Carbamidomethyl@C", "Oxidation@M"], [4, 5])),
            # Constructed numeric equivalent of the adjacent named-tag regression above.
            ("PEPC[57.020]M[15.995]IDE", ("PEPCMIDE", ["Carbamidomethyl@C", "Oxidation@M"], [4, 5])),
            # Existing converter test: constructed acetylation plus N-terminal pyro-Glu example.
            ("+42.011Q-17.027PEPTIDE", ("QPEPTIDE", ["Acetyl@Any_N-term", "Gln->pyro-Glu@Q^Any_N-term"], [0, 1])),
            # Added with parenthesized-label support; source spectrum for DCCPEPR was not recorded.
            ("DC(+57.02)C(+57.02)PEPR", ("DCCPEPR", ["Carbamidomethyl@C", "Carbamidomethyl@C"], [2, 3])),
            # Added for leading-decimal N deamidation; source spectrum for VENGNEATESVK was not recorded.
            ("VEN(+.98)GNEATESVK", ("VENGNEATESVK", ["Deamidated@N"], [3])),
            # Constructed Q counterpart to the leading-decimal N-deamidation regression.
            ("PEPTQ(+.98)IDE", ("PEPTQIDE", ["Deamidated@Q"], [5])),
            # Added for parenthesized CAM on M; source spectrum for PEMPTIDE was not recorded.
            ("PEM(+57.02)PTIDE", ("PEMPTIDE", ["Carbamidomethyl@M"], [3])),
            # Existing terminal-placement test: constructed bare Met->Hse delta on the last residue.
            ("PEPTM-29.993", ("PEPTM", ["Met->Hse@M^Any_C-term"], [5])),
            # Existing terminal-placement test: numeric-bracket variant of the Met->Hse case.
            ("PEPTM[-29.993]", ("PEPTM", ["Met->Hse@M^Any_C-term"], [5])),
            # Existing terminal-placement test: named-tag variant of the Met->Hse case.
            ("PEPTM[Met->Hse]", ("PEPTM", ["Met->Hse@M^Any_C-term"], [5])),
            # Constructed empty-label control for spectra without peptide annotations.
            ("", ("", [], [])),
            # Numeric rendering of mus_musculus_stacked.csv row 79: preserve both deltas on its first C.
            ("C[+57.021][-17.027]HEGGQSYK", ("CHEGGQSYK", ["Carbamidomethyl@C", "Ammonia-loss@C^Any_N-term"], [1, 1])),
            # Constructed ProForma case for independent C-terminal amidation at site -1.
            ("PEPTIDE-[Amidated]", ("PEPTIDE", ["Amidated@Any_C-term"], [-1])),
        ],
    )
    def test_parse_sequence_annotations_and_residue_count(self, sequence, expected):
        aa_sequence, modifications, sites = expected
        assert parse_modified_sequence(sequence) == (aa_sequence, modifications, sites, len(aa_sequence))

    @pytest.mark.parametrize(
        "sequence",
        [
            "+42.011M+15.995PEPTC+57.021IDE",
            "[+42.011]-M[+15.995]PEPTC[+57.021]IDE",
            "(+42.01)M(+15.99)PEPTC(+57.02)IDE",
            "+42.011M[Oxidation]PEPTC(+57.02)IDE",
        ],
    )
    def test_modification_notations_share_annotations(self, sequence):
        assert parse_modified_sequence(sequence) == (
            "MPEPTCIDE",
            ["Acetyl@Any_N-term", "Oxidation@M", "Carbamidomethyl@C"],
            [0, 1, 6],
            9,
        )

    @pytest.mark.parametrize(
        ("sequence", "modifications", "sites"),
        [
            ("+42.011+43.006QPEPTIDE", ["Acetyl@Any_N-term", "Carbamyl@Any_N-term"], [0, 0]),
            ("(+42.011)(+43.006)-QPEPTIDE", ["Acetyl@Any_N-term", "Carbamyl@Any_N-term"], [0, 0]),
            ("+42.011-17.027QPEPTIDE", ["Acetyl@Any_N-term", "Gln->pyro-Glu@Q^Any_N-term"], [0, 1]),
            ("-17.027+42.011QPEPTIDE", ["Gln->pyro-Glu@Q^Any_N-term", "Acetyl@Any_N-term"], [1, 0]),
        ],
    )
    def test_leading_numeric_shifts_keep_order_and_first_residue_context(self, sequence, modifications, sites):
        assert parse_modified_sequence(sequence) == ("QPEPTIDE", modifications, sites, 8)

    @pytest.mark.parametrize(
        ("sequence", "expected_sequence", "modification", "site"),
        [
            ("M[UNIMOD:35]PEP", "MPEP", "Oxidation@M", 1),
            ("M[U:Oxidation]PEP", "MPEP", "Oxidation@M", 1),
            ("[UNIMOD:1]-KPEP", "KPEP", "Acetyl@Any_N-term", 0),
            ("K[UNIMOD:1]PEP", "KPEP", "Acetyl@K", 1),
            ("K[GlyGly]PEP", "KPEP", "GG@K", 1),
            ("K[U:121]PEP", "KPEP", "GG@K", 1),
            ("K[Butyryl]PEP", "KPEP", "Butyryl@K", 1),
            ("K[Crotonaldehyde]PEP", "KPEP", "Crotonaldehyde@K", 1),
            ("K[UNIMOD:1289]PEP", "KPEP", "Butyryl@K", 1),
            ("K[UNIMOD:253]PEP", "KPEP", "Crotonaldehyde@K", 1),
            ("K[Label:13C(6)15N(2)+Acetyl@K]PEP", "KPEP", "Label:13C(6)15N(2)+Acetyl@K", 1),
            ("K[UNIMOD:836]PEP", "KPEP", "Label:13C(6)15N(2)+Acetyl@K", 1),
            ("M[Methyl:2H(3)@Anywhere]PEP", "MPEP", "Methyl:2H(3)@Anywhere", 1),
            ("[Methyl:2H(3)@Anywhere]-MPEP", "MPEP", "Methyl:2H(3)@Anywhere", 1),
            ("[MassShift:+1.5@M^Any_N-term]-MPEP", "MPEP", "MassShift:+1.5@M^Any_N-term", 1),
            ("PEPM-[MassShift:+1.5@M^Any_C-term]", "PEPM", "MassShift:+1.5@M^Any_C-term", 4),
        ],
    )
    def test_named_and_unimod_tags_preserve_identity(self, sequence, expected_sequence, modification, site):
        assert parse_modified_sequence(sequence) == (expected_sequence, [modification], [site], len(expected_sequence))

    @pytest.mark.parametrize(
        ("sequence", "expected_sequence", "expected_mod"),
        [
            ("-17.027QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("(-17.03)QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("[-17.027]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("[Gln->pyro-Glu]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("[Ammonia-loss]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("Q[-17.027]PEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term"),
            ("-18.011EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
            ("[-18.011]-EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
            ("E[-18.011]PEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
            ("E[Glu->pyro-Glu]PEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term"),
        ],
    )
    def test_pyro_glu_parsing_tokenization_and_mass(self, sequence, expected_sequence, expected_mod, alphabet):
        result = parse_modified_sequence(sequence)
        assert result == (expected_sequence, [expected_mod], [1], len(expected_sequence))
        tokens = alphabet.tokenize(result[0], ";".join(result[1]), ";".join(map(str, result[2])))
        assert tokens == [f"[{expected_mod}]", *expected_sequence[1:]]
        assert len(tokens) == len(expected_sequence)
        expected_mass = alphabet.masses[expected_sequence[0]] + MODIFICATIONS[f"[{expected_mod}]"]
        assert alphabet.masses[tokens[0]] == pytest.approx(expected_mass, rel=0, abs=1e-4)

    @pytest.mark.parametrize(
        ("residue", "delta", "modification"),
        [
            ("K", 114.043, "GG@K"),
            ("K", 42.011, "Acetyl@K"),
            ("K", 14.016, "Methyl@K"),
            ("R", 14.016, "Methyl@R"),
            ("R", 0.984, "Deamidated@R"),
            ("S", 203.079, "HexNAc@S"),
            ("T", 203.079, "HexNAc@T"),
        ],
    )
    def test_expanded_modifications_parse_with_their_declared_masses(self, residue, delta, modification):
        sequence = f"PEPTIDE{residue}"
        assert parse_modified_sequence(f"{sequence}[{delta:+.3f}]") == (
            sequence,
            [modification],
            [len(sequence)],
            len(sequence),
        )
        masses = {mod.name: mod.mass_shift for mod in NUMERIC_MODIFICATIONS}
        assert masses[modification] == pytest.approx(delta, abs=1e-3)

    @pytest.mark.parametrize(
        ("sequence", "modification", "site"),
        [
            ("+42.011KPEPTIDE", "Acetyl@Any_N-term", 0),
            ("[+42.011]-KPEPTIDE", "Acetyl@Any_N-term", 0),
            ("[Acetyl]-KPEPTIDE", "Acetyl@Any_N-term", 0),
            ("K[+42.011]PEPTIDE", "Acetyl@K", 1),
        ],
    )
    def test_acetyl_on_lysine_preserves_its_site(self, sequence, modification, site):
        assert parse_modified_sequence(sequence) == ("KPEPTIDE", [modification], [site], 8)

    @pytest.mark.parametrize(
        ("sequence", "message"),
        [
            ("PEPTM+999.999IDE", "Unknown modification"),
            ("PEP@TIDE", "Invalid sequence format"),
            ("-145.085QTSEFLPSLF", "Unknown N-terminal modification"),
            ("-147.053EKSGDVEM", "Unknown N-terminal modification"),
            ("[-145.085]-QTSEFLPSLF", "Unknown N-terminal modification"),
            ("E[-147.053]KSGDVEM", "Unknown modification at position"),
            ("A[-17.027]PEPTIDE", "Unknown modification at position"),
            ("AQ[-17.027]PEPTIDE", "Unknown modification at position"),
            ("AQ[Gln->pyro-Glu]PEPTIDE", "Unknown modifications"),
            ("[Gln->pyro-Glu]-EPEPTIDE", "Unknown modifications"),
            ("[Glu->pyro-Glu]-QPEPTIDE", "Unknown modifications"),
            ("AM-29.993A", "Unknown modification at position 2"),
            ("AM[-29.993]A", "Unknown modification at position 2"),
            ("AM[Met->Hse]A", "Unknown modifications"),
            ("AM[Met->Hse@M^Any_C-term]A", "Unknown modifications"),
            ("PEPT[+999.999]IDE", "Unknown modification at position 4"),
            ("[+999.999]-PEPTIDE", "Unknown N-terminal modification"),
            ("PEP[TIDE", "Invalid sequence format"),
            ("PEP[]TIDE", "Invalid sequence format"),
            ("M[Acetyl]PEPTIDE", "Unknown modifications"),
            ("M(+15.99PER", "Invalid sequence format"),
            ("MC+57.02)PEPR", "Invalid sequence format"),
            ("PEP()TIDE", "Invalid sequence format"),
            ("M(Oxidation)PEP", "Invalid sequence format"),
            ("M(+999.99)PER", "Unknown modification at position 1"),
            ("(+999.99)PEPTIDE", "Unknown N-terminal modification"),
            ("P(+57.02)EPTIDE", "Unknown modification at position 1"),
            ("M[UNIMOD:999999]", "Unknown modifications"),
            ("A[UNIMOD:35]", "Unknown modifications"),
            ("M[Formula:O]", "Unsupported ProForma tag"),
            ("M[MassShift:+1.5@K]", "requires residue K"),
            ("M[MassShift:+1.5@Any_N-term]", "requires N-terminal site 0"),
            ("AM[MassShift:+1.5@M^Any_N-term]", "requires the first residue"),
            ("MPEP-[Methyl:2H(3)@Anywhere]", "Unknown modifications"),
            ("[Acetyl]-[Carbamyl]-PEPTIDE", "Repeated bracketed N-terminal tags"),
            ("[Acetyl][Carbamyl]-PEPTIDE", "Repeated bracketed N-terminal tags"),
            ("+42.011[Acetyl]-[Carbamyl]-PEPTIDE", "Repeated bracketed N-terminal tags"),
            ("PEPTIDE-[Amidated][Amidated]", "Trailing content after a C-terminal tag"),
            ("PEPTIDE-[Amidated]-[Amidated]", "Trailing content after a C-terminal tag"),
            ("PEPTIDE-[Amidated]MORE", "Trailing content after a C-terminal tag"),
            ("M[Oxidation|INFO:label]", "Tag alternatives, metadata and localization groups"),
            ("M[Oxidation|]", "Tag alternatives, metadata and localization groups"),
            ("M[Oxidation#g1]", "Tag alternatives, metadata and localization groups"),
            ("M[+15.995]PEP/2", "Unsupported syntax"),
            ("[Acetyl]?PEPTIDE", "Unsupported syntax"),
            ("{Acetyl}PEPTIDE", "Unsupported syntax"),
            ("<[Carbamidomethyl]@C>PEPC", "Unsupported syntax"),
            ("<13C>PEPTIDE", "Unsupported syntax"),
            ("PEP(TIDE)", "Unsupported syntax"),
            ("PEP(TIDE", "Unbalanced parentheses"),
            ("[Acetyl]-", "Modification without a peptide"),
            ("+42.011", "Modification without a peptide"),
        ],
    )
    def test_invalid_label_is_rejected(self, sequence, message):
        with pytest.raises(ValueError, match=message):
            parse_modified_sequence(sequence)


class TestMGFParser:
    """Test the MGFParser class."""

    def test_process_single_file_warns_on_dropped_spectra(self, tmp_path, caplog):
        mgf_path = tmp_path / "two_spectra.mgf"
        mgf_path.write_text(
            "BEGIN IONS\n"
            "TITLE=good\n"
            "PEPMASS=500.0\n"
            "CHARGE=2+\n"
            "RTINSECONDS=100\n"
            "SEQ=PEPTIDE\n"
            "110.0 10.0\n"
            "120.0 20.0\n"
            "END IONS\n"
            "BEGIN IONS\n"
            "TITLE=bad\n"
            "PEPMASS=600.0\n"
            "CHARGE=2+\n"
            "RTINSECONDS=100\n"
            "SEQ=PEPTIDE\n"
            "END IONS\n"
        )
        kept = MGFParser.process_single_file(mgf_path, tmp_path)
        assert kept == 1
        assert caplog.text.count("dropped 1 of 2") == 1

    def test_process_single_file_prefers_scans_to_title(self, tmp_path):
        input_mgf = tmp_path / "scan_metadata.mgf"
        input_mgf.write_text(
            "BEGIN IONS\nTITLE=Index=999\nSCANS=123\nPEPMASS=500.0\nCHARGE=2+\nSEQ=PEPTIDE\n100.0 10.0\nEND IONS\n"
        )

        assert MGFParser.process_single_file(input_mgf, tmp_path) == 1
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / "scan_metadata.hdf"))
        assert library.precursor_df["spec_idx"].tolist() == [123]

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

        assert MzMLParser.process_single_file(tmp_path / "acquired.mzML", tmp_path) == 1
        library = SpecLibFlat()
        library.load_hdf(str(tmp_path / "acquired.hdf"))
        precursor = library.precursor_df.iloc[0]
        assert precursor.precursor_mz == expected_mz
        assert precursor.charge == (charge or 0)
        assert precursor.precursor_mz_source == source
        assert f"{int(source == 'isolation_target')} spectra use the instrument isolation target" in caplog.text
        assert library._fragment_df.mz.tolist() == spectrum["m/z array"]

    @pytest.mark.parametrize("charge", [-1, 2.5, float("inf")])
    def test_invalid_acquisition_charge_is_not_truncated(self, charge):
        spectrum = _mzml_spectrum()
        spectrum["precursorList"]["precursor"]["selectedIonList"]["selectedIon"]["charge state"] = charge
        with pytest.raises(ValueError, match="acquisition charge"):
            MzMLParser._extract_precursor_info(spectrum, 0)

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

    def test_dropped_spectrum_summary_counts_only_ms2(self, tmp_path, monkeypatch, caplog):
        spectra = [
            {**_mzml_spectrum(), "ms level": 1},
            _mzml_spectrum(include_peaks=True),
            _mzml_spectrum(include_peaks=False),
        ]
        monkeypatch.setattr(
            "alphanovo.utils.converters.mzml_to_speclib.mzml.MzML",
            lambda *args, **kwargs: nullcontext(iter(spectra)),
        )

        assert MzMLParser.process_single_file(tmp_path / "validation.mzML", tmp_path) == 1
        assert caplog.text.count("dropped 1 of 2 spectra") == 1


class TestSpecLibToMGF:
    """Test the spectral library to MGF conversion functions."""

    @pytest.mark.parametrize(
        ("sequence", "modifications", "sites", "expected"),
        [
            ("PEPTIDE", "", "", "PEPTIDE"),
            ("PEPTMIDE", "Oxidation@M", "5", "PEPTM[Oxidation@M]IDE"),
            ("PEPTIDE", "Acetyl@Any_N-term", "0", "[Acetyl@Any_N-term]-PEPTIDE"),
            ("PEPTMIDE", "Acetyl@Any_N-term;Oxidation@M", "0;5", "[Acetyl@Any_N-term]-PEPTM[Oxidation@M]IDE"),
        ],
    )
    def test_format_sequence_with_mods(self, sequence, modifications, sites, expected):
        assert format_sequence_with_mods(sequence, modifications, sites) == expected

    @pytest.mark.parametrize(
        ("sequence", "modification", "site", "expected"),
        [
            ("QTSEFLPSLF", "Gln->pyro-Glu@Q^Any_N-term", "0", "Q[Gln->pyro-Glu@Q^Any_N-term]TSEFLPSLF"),
            ("ETAAKIW", "Glu->pyro-Glu@E^Any_N-term", "1", "E[Glu->pyro-Glu@E^Any_N-term]TAAKIW"),
        ],
    )
    def test_residue_terminal_export_preserves_mass_and_annotations(self, sequence, modification, site, expected):
        assert modification_metadata(modification).mass_shift == MODIFICATIONS[f"[{modification}]"]
        result = format_sequence_with_mods(sequence, modification, site)
        assert result == expected
        assert parse_modified_sequence(result) == (sequence, [modification], [1], len(sequence))

    @pytest.mark.parametrize("annotation", [mod.name for mod in NUMERIC_MODIFICATIONS])
    def test_named_annotation_roundtrip_preserves_every_declared_identity(self, annotation):
        location = annotation.partition("@")[2]
        if "^Any_N-term" in location:
            sequence, site = location.partition("^")[0] + "AA", 1
        elif "^Any_C-term" in location:
            sequence, site = "AA" + location.partition("^")[0], 3
        elif location.endswith("N-term"):
            sequence, site = "AAA", 0
        elif location.endswith("C-term"):
            sequence, site = "AAA", -1
        else:
            sequence, site = "A" + location + "A", 2

        formatted = format_sequence_with_mods(sequence, annotation, str(site))

        assert f"[{annotation}]" in formatted
        assert parse_modified_sequence(formatted) == (sequence, [annotation], [site], len(sequence))

    @pytest.mark.parametrize(
        ("sequence", "modifications", "sites", "message"),
        [
            ("PEPTIDE", "UnknownMod@P", "1", "Unknown modification"),
            ("M", "", "1", "must both be supplied"),
            ("MM", "Oxidation@M;Oxidation@M", "1", "Modification/site count differs"),
            ("MM", "Oxidation@M", "1;2", "Modification/site count differs"),
            ("AM", "Oxidation@M", "1", "does not match site"),
            ("M", "Acetyl@Any_N-term", "1", "requires N-terminal site 0"),
            ("M", "Amidated@Any_C-term", "1", "requires C-terminal site -1"),
            ("EPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "0", "requires the first residue"),
            ("QPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", "1", "requires the first residue"),
            ("AQPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "2", "requires the first residue"),
            ("AMA", "Met->Hse@M^Any_C-term", "-1", "requires the last residue"),
            ("AMM", "Met->Hse@M^Any_C-term", "2", "requires the last residue"),
            ("MPEPTIDE", "MassShift:+3.5@M", "0", "does not match site"),
            ("MPEPTIDE", "MassShift:+3.5@M", "-1", "does not match site"),
            ("MPEPTIDE", "MassShift:+3.5@M", "99", "does not match site"),
            ("QM", "MassShift:+3.5@M^Typo", "2", "Unknown modification site"),
            ("QM", "MassShift:+3.5", "2", "requires @site"),
            ("QM", "MassShift:+3.5@", "2", "requires @site"),
        ],
    )
    def test_export_rejects_invalid_annotations(self, sequence, modifications, sites, message):
        with pytest.raises(ValueError, match=message):
            format_sequence_with_mods(sequence, modifications, sites)

    def test_mixed_reference_mass_shift_roundtrip_preserves_internal_methionine(self):
        sequence = "AMGIMNSFVNDIFER"
        modifications = ["Carbamidomethyl@M", "MassShift:-29.992806@M", "Deamidated@N"]
        formatted = format_sequence_with_mods(sequence, ";".join(modifications), "2;5;6")
        assert "M[MassShift:-29.992806]" in formatted
        parsed = parse_modified_sequence(formatted)
        assert parsed == (sequence, modifications, [2, 5, 6], len(sequence))
        assert modification_metadata(modifications[1]).mass_shift == -29.992806
        literal = "[MassShift:-29.992806@M]"
        alphabet = Alphabet(modifications=MODIFICATIONS | {literal: -29.992806})
        tokens = alphabet.tokenize(parsed[0], ";".join(parsed[1]), ";".join(map(str, parsed[2])))
        assert len(tokens) == len(sequence)
        assert tokens[4] == literal
        assert alphabet.masses[tokens[4]] == pytest.approx(alphabet.masses["M"] - 29.992806, rel=0, abs=1e-4)

    @pytest.mark.parametrize("terminal_site", ["-1", "3"])
    def test_literal_internal_shift_is_distinct_from_named_terminal_chemistry(self, terminal_site):
        modifications = ["MassShift:-29.992806@M", "Met->Hse@M^Any_C-term"]
        formatted = format_sequence_with_mods("AMM", ";".join(modifications), f"2;{terminal_site}")
        assert parse_modified_sequence(formatted) == ("AMM", modifications, [2, 3], 3)

    def test_literal_terminal_and_residue_deltas_preserve_exact_text_and_sites(self):
        modifications = [
            "MassShift:+3.5@Any_N-term",
            "MassShift:+12.345678901234567@M",
            "MassShift:-1.25@Any_C-term",
        ]
        formatted = format_sequence_with_mods("PEPTMIDE", ";".join(modifications), "0;5;-1")
        assert parse_modified_sequence(formatted) == ("PEPTMIDE", modifications, [0, 5, -1], 8)
        assert "[MassShift:+12.345678901234567]" in formatted

    @pytest.mark.parametrize(
        ("delta", "message"),
        [
            ("+nan", "Nonfinite literal mass shift"),
            ("+1e999", "Nonfinite literal mass shift"),
            ("+", "Invalid literal mass shift"),
            ("12.3", "Invalid literal mass shift"),
            ("+1_000", "Invalid literal mass shift"),
        ],
    )
    def test_invalid_literal_mass_fails_export_and_parse(self, delta, message):
        with pytest.raises(ValueError, match=message):
            format_sequence_with_mods("MPEPTIDE", f"MassShift:{delta}@M", "1")
        with pytest.raises(ValueError, match=message):
            parse_modified_sequence(f"M[MassShift:{delta}]PEPTIDE")


class TestIntegratedConversions:
    """Integration tests using real test data files."""

    def test_pyro_glu_roundtrip_preserves_annotations_tokens_and_precursors(self, tmp_path, alphabet, caplog):
        spectra = [
            ("[-17.027]-QPEPTIDE", "QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", 500.123456, 2),
            ("-18.011EPEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", 600.234567, 3),
        ]
        input_mgf = tmp_path / "pyroglu.mgf"
        input_mgf.write_text(
            "".join(
                f"BEGIN IONS\nTITLE=Index={index}\nPEPMASS={mz}\nCHARGE={charge}+\nRTINSECONDS=10\n"
                f"SEQ={raw}\nISOLATION_WINDOW_TARGET_MZ={mz}\nISOLATION_WIDTH=1.4\n"
                "100.0 10.0\n200.0 20.0\nEND IONS\n"
                for index, (raw, sequence, modification, mz, charge) in enumerate(spectra, start=17)
            )
        )
        expected = {
            sequence: {
                "mods": modification,
                "mod_sites": "1",
                "nAA": len(sequence),
                "precursor_mz": mz,
                "charge": charge,
            }
            for raw, sequence, modification, mz, charge in spectra
        }
        assert MGFParser.process_single_file(input_mgf, tmp_path) == len(spectra)
        hdf = tmp_path / "pyroglu.hdf"
        library = SpecLibFlat()
        library.load_hdf(str(hdf))
        columns = ["mods", "mod_sites", "nAA", "precursor_mz", "charge"]
        assert library.precursor_df.set_index("sequence")[columns].to_dict("index") == expected
        for sequence, annotation in expected.items():
            tokens = alphabet.encode(sequence, annotation["mods"], annotation["mod_sites"])
            assert len(tokens) == len(sequence)
            assert alphabet.tokens_to_mod_annotations(tokens) == (sequence, annotation["mods"], "1")

        output_mgf = tmp_path / "exported.mgf"
        convert_speclib_to_mgf(hdf, output_mgf)
        caplog.clear()
        assert MGFParser.process_single_file(output_mgf, tmp_path) == len(spectra)
        assert re.search(ALPHANOVO_PPM_INFERENCE_WARNING_REGEX, caplog.text)
        roundtrip = SpecLibFlat()
        roundtrip.load_hdf(str(tmp_path / "exported.hdf"))
        assert roundtrip.precursor_df.set_index("sequence")[columns].to_dict("index") == expected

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

    def test_process_folder_conversion(self, tmp_path, converted_mgf):
        """Test folder processing for HDF to MGF conversion."""
        input_folder = tmp_path / "input"
        output_folder = tmp_path / "output"

        # Copy test file to input folder
        input_folder.mkdir()

        shutil.copy2(converted_mgf.hdf_path, input_folder / "test.hdf")

        # Process folder
        process_folder(input_folder, output_folder)

        # Check output
        output_file = output_folder / "test.mgf"
        assert output_file.exists()

    def test_file_pattern_processing(self, tmp_path):
        """Test processing files using patterns."""
        output_folder = tmp_path

        # Use pattern to find MGF files
        pattern = str(TEST_DATA_DIR / "small.mgf")

        # This should process without errors
        BaseSpectrumConverter.process_file_patterns([pattern], output_folder, MGFParser, n_jobs=1)
        assert (output_folder / "small.hdf").is_file()

    def test_parallel_processing(self, tmp_path):
        """Test parallel processing functionality."""
        output_folder = tmp_path

        # Test with n_jobs > 1 (but still using only one file)
        files = [SMALL_MGF]
        MGFParser.process_files_parallel(files, output_folder, n_jobs=2, description="Test parallel processing")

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

        MGFParser.process_single_file(mgf_path, output_folder)

        converted = SpecLibFlat()
        converted.load_hdf(str(output_folder / "untitled.hdf"))
        assert converted.precursor_df["spec_idx"].tolist() == [0, 1]
        assert converted.precursor_df["source_file"].tolist() == ["untitled.mgf", "untitled.mgf"]

    @pytest.mark.parametrize(
        ("rows", "values"),
        [([0], {"charge": 0}), (slice(None), {"precursor_mz": 123.456, "charge": 5})],
        ids=["unknown-charge", "supplied-precursors"],
    )
    def test_hdf_export_uses_library_precursors(self, tmp_path, converted_mgf, rows, values):
        library = SpecLibFlat()
        library.load_hdf(str(converted_mgf.hdf_path))
        for column, value in values.items():
            library.precursor_df.loc[rows, column] = value
        input_hdf = tmp_path / "library_precursors.hdf"
        library.save_hdf(str(input_hdf))
        output = tmp_path / "library_precursors.mgf"

        convert_speclib_to_mgf(input_hdf, output)

        spectra = _parse_mgf_content(output)
        assert len(spectra) == len(library.precursor_df)
        assert [spectrum["pepmass"] for spectrum in spectra] == library.precursor_df["precursor_mz"].tolist()
        assert [spectrum["charge"] for spectrum in spectra] == library.precursor_df["charge"].tolist()
        assert [spectrum["sequence"] for spectrum in spectra] == [
            format_sequence_with_mods(precursor.sequence, precursor.mods, precursor.mod_sites)
            for precursor in library.precursor_df.itertuples()
        ]

    def test_mgf_parser_malformed_spectrum(self, tmp_path):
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
            MGFParser.process_single_file(malformed_mgf, output_folder)

    def test_empty_file_handling(self, tmp_path):
        """Test handling of empty files."""
        empty_mgf = tmp_path / "empty.mgf"
        empty_mgf.touch()  # Create empty file

        output_folder = tmp_path / "output"
        output_folder.mkdir()

        # Should raise ValueError for empty file
        with pytest.raises(ValueError):
            MGFParser.process_single_file(empty_mgf, output_folder)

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
            MGFParser.process_single_file(nonexistent_file, output_folder)

    @pytest.mark.parametrize(
        ("column", "invalid_value", "message"),
        [
            ("precursor_mz", None, "requires precursor fields"),
            ("charge", None, "requires precursor fields"),
            ("charge", np.nan, "requires finite nonnegative integer precursor charges"),
            ("charge", -1.0, "requires finite nonnegative integer precursor charges"),
            ("charge", 2.5, "requires finite nonnegative integer precursor charges"),
            ("precursor_mz", np.nan, "requires finite positive precursor"),
            ("precursor_mz", 0.0, "requires finite positive precursor"),
        ],
    )
    def test_hdf_export_requires_valid_library_precursors(
        self, tmp_path, converted_mgf, column, invalid_value, message
    ):
        library = SpecLibFlat()
        library.load_hdf(str(converted_mgf[0]))
        if invalid_value is None:
            library.precursor_df.drop(columns=column, inplace=True)
        else:
            library.precursor_df[column] = library.precursor_df[column].astype(float)
            library.precursor_df.loc[0, column] = invalid_value
        input_hdf = tmp_path / "invalid_metadata.hdf"
        library.save_hdf(str(input_hdf))
        output = tmp_path / "invalid_metadata.mgf"
        with pytest.raises(ValueError, match=message):
            convert_speclib_to_mgf(input_hdf, output)
        assert not output.exists()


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
