"""Shared conversion of spectrum files to HDF spectral libraries."""

import math
from abc import ABC, abstractmethod
from array import array
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.constants import MODIFICATION_ALIASES, normalize_mod_names
from alphanovo.peptides.masses import reference_residue_masses
from alphanovo.peptides.parsing import parse_modified_sequence
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import distribute_function, make_chunks
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

_ALPHANOVO_ALPHABET = Alphabet()


class BaseSpectrumConverter(ABC):
    """Abstract base class for converting spectrum files to HDF spectral libraries.

    This class contains shared functionality for processing spectrum files
    and converting them to HDF spectral library format.

    Conversion owns label validation and supervised exclusion. Use ``require_labels=True``
    to prepare supervised inputs; dataset backends trust those labels. Default conversion
    retains spectra for prediction, clearing unusable labels. Prepare benchmark truths
    separately with ``reference_labels=True`` and ``require_labels=False``.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS: tuple[str, ...] = ()

    @staticmethod
    def validate_spectrum_arrays(mz_array: list[float], intensity_array: list[float]) -> None:
        """
        Validate spectrum arrays are not empty.

        Parameters
        ----------
        mz_array : list of float
            List of m/z values
        intensity_array : list of float
            List of intensity values

        Raises
        ------
        ValueError
            If either array is empty
        """
        if len(mz_array) == 0 or len(intensity_array) == 0:
            raise ValueError("Spectrum m/z or intensity data is missing.")

    @staticmethod
    def create_fragment_data(
        mz_array: list[float],
        intensity_array: list[float],
        fragment_mz: array,
        fragment_intensity: array,
    ) -> tuple[int, int]:
        """
        Append fragment m/z and intensity arrays to compact buffers.

        Parameters
        ----------
        mz_array : list of float
            List of m/z values
        intensity_array : list of float
            List of intensity values
        fragment_mz : array
            Buffer for m/z values
        fragment_intensity : array
            Buffer for intensity values

        Returns
        -------
        tuple[int, int]
            Start and stop indices for the fragment data
        """
        fragment_start_idx = len(fragment_mz)
        fragment_mz.extend(mz_array)
        fragment_intensity.extend(intensity_array)
        fragment_stop_idx = len(fragment_mz)
        return fragment_start_idx, fragment_stop_idx

    @staticmethod
    def label_columns(seq: str | None, *, reference_labels: bool = False) -> dict[str, str | int]:
        """
        Convert a spectrum's peptide label into spectral-library label columns.

        Parameters
        ----------
        seq : str | None
            Modified peptide from the spectrum file, or None or empty for an unlabelled spectrum.
        reference_labels : bool
            Preserve valid reference chemistry independently of the model vocabulary.

        Returns
        -------
        dict[str, str | int]
            ``sequence``, semicolon-separated ``mods`` and ``mod_sites``, and ``nAA``. Modification
            names use alphabase spellings (``MODIFICATION_ALIASES``). An unlabelled spectrum gets
            empty strings and ``nAA`` 0. Invalid labels emit a warning explaining
            the parsing or encoding failure and use the same empty fields.
        """
        empty_label = {"sequence": "", "mods": "", "mod_sites": "", "nAA": 0}
        if not seq or not seq.strip():
            return empty_label
        try:
            sequence, mods, mod_sites, n_aa = parse_modified_sequence(seq)
            names = normalize_mod_names(";".join(mods), aliases=MODIFICATION_ALIASES)
            sites = ";".join(map(str, mod_sites))
            if reference_labels:
                reference_residue_masses(sequence, names, sites)
            else:
                _ALPHANOVO_ALPHABET.encode(sequence, names, sites)
        except ValueError as error:
            logger.warning(f"Invalid peptide label {seq!r}: {error}. Clearing label.")
            return empty_label
        assert len(mods) == len(mod_sites)
        assert n_aa == len(sequence) > 0
        return {
            "sequence": sequence,
            "mods": names,
            "mod_sites": sites,
            "nAA": n_aa,
        }

    @staticmethod
    def log_conversion_summary(file_name: str, spectrum_count: int, precursor_list: list[dict]) -> None:
        """
        Warn once per file about dropped spectra and spectra without an isolation window.

        Parameters
        ----------
        file_name : str
            Name of the converted file.
        spectrum_count : int
            Number of spectra the converter attempted to convert.
        precursor_list : list of dict
            Precursor data of the converted spectra, including the isolation-window columns.
        """
        spectrum_count_dropped = spectrum_count - len(precursor_list)
        assert spectrum_count_dropped >= 0
        spectrum_count_missing_window = sum(
            math.isnan(precursor[ISOLATION_WINDOW_COLUMNS[0]]) for precursor in precursor_list
        )
        if spectrum_count_missing_window:
            logger.warning(
                f"{file_name}: {spectrum_count_missing_window}/{len(precursor_list)} converted spectra "
                "lack a complete valid isolation window. AlphaNovo inference using the affected spectra "
                "must set inference.precursor_match_mode='ppm'; precursor_match_mode='window' will reject them."
            )
        if spectrum_count_dropped:
            logger.warning(
                f"{file_name}: dropped {spectrum_count_dropped} of {spectrum_count} spectra during conversion"
            )

    @staticmethod
    def save_results(
        precursor_list: list[dict],
        fragment_mz: array,
        fragment_intensity: array,
        output_folder: Path,
        output_filename: str,
    ) -> None:
        """
        Save processed data as a spectral library.

        Parameters
        ----------
        precursor_list : list of dict
            List of precursor data dictionaries
        fragment_mz : array
            Flattened fragment m/z values
        fragment_intensity : array
            Flattened fragment intensity values
        output_folder : Path
            Output directory path
        output_filename : str
            Name for output file
        """
        if len(precursor_list) == 0 or len(fragment_mz) == 0:
            raise ValueError("No precursor or fragment data to save.")
        if len(fragment_mz) != len(fragment_intensity):
            raise ValueError("Fragment m/z and intensity buffers have mismatched lengths.")

        precursor_df = pd.DataFrame(precursor_list)
        fragment_df = pd.DataFrame(
            {
                "mz": np.frombuffer(fragment_mz, dtype=np.float64),
                "intensity": np.frombuffer(fragment_intensity, dtype=np.float64),
            }
        )

        if "mods" not in precursor_df.columns:
            precursor_df["mods"] = ""
        if "mod_sites" not in precursor_df.columns:
            precursor_df["mod_sites"] = ""

        rt_max = precursor_df["rt"].max() if "rt" in precursor_df.columns else 0
        if rt_max > 0:
            precursor_df["rt_norm"] = precursor_df["rt"] / rt_max
        else:
            if "rt" not in precursor_df.columns:
                logger.warning("RT column not found in precursor data. Setting rt_norm to 0.")
            else:
                logger.warning(f"RT max is {rt_max} (expected > 0). Likely missing in the file. Setting rt_norm to 0.")
            precursor_df["rt_norm"] = 0.0

        speclib = SpecLibFlat()
        speclib._precursor_df = precursor_df
        speclib._fragment_df = fragment_df
        speclib._protein_df = pd.DataFrame()

        speclib.save_hdf(str(output_folder / output_filename))

        logger.info(f"\nSaved {output_filename}:")
        logger.info(f"Number of precursors: {len(precursor_df)}")
        logger.info(f"Number of fragments: {len(fragment_df)}")

    @staticmethod
    def resolve_file_patterns(file_patterns: list[str]) -> list[Path]:
        """
        Resolve file patterns (like *.hdf, *.mgf) to actual file paths.

        Parameters
        ----------
        file_patterns : list of str
            List of file patterns or explicit file paths

        Returns
        -------
        list[Path]
            List of resolved file paths

        Raises
        ------
        ValueError
            If no files are found matching the patterns
        """
        all_files = []

        for pattern in file_patterns:
            pattern_path = Path(pattern)

            if pattern_path.is_file():
                all_files.append(pattern_path)
            else:
                matched_files = list(pattern_path.parent.glob(pattern_path.name))
                if matched_files:
                    all_files.extend(matched_files)
                else:
                    logger.warning(f"No files found matching pattern: {pattern}")

        if not all_files:
            raise ValueError(f"No files found matching patterns: {file_patterns}")

        return list({f for f in dict.fromkeys(all_files) if f.is_file()})

    @classmethod
    def process_files_parallel(  # noqa: PLR0913
        cls,
        input_files: list[Path],
        output_folder: Path,
        n_jobs: int = 1,
        description: str = "Processing files",
        *,
        reference_labels: bool = False,
        require_labels: bool = False,
    ) -> None:
        """Process multiple files in parallel.

        Parameters
        ----------
        input_files : list[Path]
            List of input file paths to process
        output_folder : Path
            Output directory for HDF files
        n_jobs : int
            Number of parallel jobs to run
        description : str
            Description for progress bar
        reference_labels : bool
            Preserve valid reference chemistry independently of the model vocabulary.
        require_labels : bool
            Exclude empty labels when preparing supervised model data. The default retains spectra.
        """
        if not input_files:
            raise ValueError("No input files provided")

        logger.info(f"Found {len(input_files)} files to process")

        if n_jobs == 1:
            for file_path in input_files:
                cls.process_single_file(
                    file_path, output_folder, reference_labels=reference_labels, require_labels=require_labels
                )
        else:
            chunks = make_chunks(input_files, n=10)
            failures_by_chunk = distribute_function(
                func=cls.process_file_worker,
                X=chunks,
                cls=cls,
                n_jobs=n_jobs,
                total=len(chunks),
                output_folder=output_folder,
                reference_labels=reference_labels,
                require_labels=require_labels,
            )
            failures = [failure for chunk_failures in failures_by_chunk for failure in chunk_failures]

        if failures:
            paths_failed = "\n".join(str(file_path) for file_path, _ in failures)
            raise ExceptionGroup(
                f"Failed to convert {len(failures)} file(s):\n{paths_failed}",
                [error for _, error in failures],
            )

    @staticmethod
    def process_file_worker(
        files: list[Path],
        output_folder: Path,
        cls: type["BaseSpectrumConverter"],
        *,
        reference_labels: bool = False,
        require_labels: bool = False,
    ) -> None:
        """
        Process a batch of files and convert them to HDF format.

        Parameters
        ----------
        files : list[Path]
            List of paths to files to process
        output_folder : Path
            Directory where the output HDF files will be saved
        cls : type["BaseSpectrumConverter"]
            The converter class
        reference_labels : bool
            Preserve valid reference chemistry independently of the model vocabulary.
        require_labels : bool
            Exclude empty labels when preparing supervised model data. The default retains spectra.
        """
        failures = []
        for file_path in files:
            cls.process_single_file(
                file_path, output_folder, reference_labels=reference_labels, require_labels=require_labels
            )

    @classmethod
    def validate_precursor_data(cls, precursor_data: dict) -> None:
        """
        Validate that precursor data contains all required fields.

        Parameters
        ----------
        precursor_data : dict
            Dictionary containing precursor data

        Raises
        ------
        ValueError
            If required fields are missing
        """
        missing_fields = [
            key for key in cls.REQUIRED_PRECURSOR_FIELDS if key not in precursor_data or precursor_data[key] is None
        ]
        if missing_fields:
            raise ValueError(f"Missing required fields: {missing_fields} in {precursor_data}")

    @classmethod
    @abstractmethod
    def process_single_file(
        cls,
        file_path: Path,
        output_folder: Path,
        *,
        reference_labels: bool = False,
        require_labels: bool = False,
    ) -> int:
        """Process a single file and save the result.

        Parameters
        ----------
        file_path : Path
            Path to the input file
        output_folder : Path
            The folder to save the output files
        reference_labels : bool
            Preserve valid reference chemistry independently of the model vocabulary.
        require_labels : bool
            Exclude empty labels when preparing supervised model data. The default retains spectra.

        Returns
        -------
        int
            Number of processed spectra
        """

    @staticmethod
    def process_file_patterns(  # noqa: PLR0913
        file_patterns: list[str],
        output_folder: Path,
        converter_class: type["BaseSpectrumConverter"],
        n_jobs: int = 1,
        description: str = "Processing files",
        *,
        reference_labels: bool = False,
        require_labels: bool = False,
    ) -> None:
        """Process files from patterns or explicit file paths.

        Parameters
        ----------
        file_patterns : list[str]
            List of file patterns (like "*.hdf", "*.mgf") or explicit file paths
        output_folder : Path
            Output directory for processed files
        converter_class : type["BaseSpectrumConverter"]
            The converter class to use
        n_jobs : int
            Number of parallel jobs to run
        description : str
            Description for progress bar
        reference_labels : bool
            Preserve valid reference chemistry independently of the model vocabulary.
        require_labels : bool
            Exclude empty labels when preparing supervised model data. The default retains spectra.
        """
        files = BaseSpectrumConverter.resolve_file_patterns(file_patterns)

        if len(files) == 1:
            logger.info(f"Processing single file: {files[0]}")
            converter_class.process_single_file(
                files[0], output_folder, reference_labels=reference_labels, require_labels=require_labels
            )
        else:
            logger.info(f"Processing {len(files)} files")
            converter_class.process_files_parallel(
                files,
                output_folder,
                n_jobs=n_jobs,
                description=description,
                reference_labels=reference_labels,
                require_labels=require_labels,
            )

    @staticmethod
    def create_cli_app(
        file_type: str,
        file_extension: str,
        converter_class: type["BaseSpectrumConverter"],
    ) -> typer.Typer:
        """
        Create a standardized CLI application for file conversion.

        Parameters
        ----------
        file_type : str
            Human-readable file type name (e.g., "MGF", "mzML")
        file_extension : str
            File extension pattern (e.g., "*.mgf", "*.mzML")
        converter_class : type["BaseSpectrumConverter"]
            The converter class to use

        Returns
        -------
        typer.Typer
            Configured typer application
        """
        app = typer.Typer()

        @app.command()
        def convert(
            files: Annotated[
                list[str],
                typer.Argument(help="File patterns (like *.hdf, *.mgf) or explicit file paths to convert"),
            ],
            output_dir: Annotated[Path, typer.Option("--output", "-o", help="Output directory for converted files")],
            n_jobs: Annotated[
                int,
                typer.Option("--jobs", "-j", help="Number of parallel jobs to run"),
            ] = 1,
            *,
            reference_labels: Annotated[
                bool, typer.Option("--reference-labels", help="Preserve valid chemistry outside the model vocabulary")
            ] = False,
            require_labels: Annotated[
                bool, typer.Option("--require-labels", help="Exclude empty labels for supervised model data")
            ] = False,
        ) -> None:
            """Convert files to HDF spectral library format with parallel processing."""
            output_dir.mkdir(parents=True, exist_ok=True)

            BaseSpectrumConverter.process_file_patterns(
                files,
                output_dir,
                converter_class,
                n_jobs=n_jobs,
                description=f"Processing {file_type} files",
                reference_labels=reference_labels,
                require_labels=require_labels,
            )

        convert.__doc__ = f"Convert {file_type} files to HDF spectral library format with parallel processing."

        return app


def _resolve_mass_shift(sequence: str, name: str, site: int) -> tuple[str, int]:
    """Match numeric annotations to the closest supported chemistry at their site."""
    annotation = modification_metadata(name)
    if annotation.kind != "mass_delta":
        return name, site

    annotation_closest = (name, site)
    mass_error_da_min = math.inf
    for token, mass_shift in MODIFICATIONS.items():
        mass_error_da = abs(mass_shift - annotation.mass_shift)
        if mass_error_da > INSTRUMENT_MASS_TOL_DA or mass_error_da >= mass_error_da_min:
            continue
        name_candidate = token[1:-1]
        try:
            site_candidate = normalize_modification_site(sequence, name_candidate, site)
        except ValueError:
            continue
        annotation_closest = (name_candidate, site_candidate)
        mass_error_da_min = mass_error_da
    return annotation_closest
