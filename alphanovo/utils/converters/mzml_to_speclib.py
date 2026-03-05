"""
Module for converting mzML files to HDF spectral library format.

This module provides functionality to parse mzML files using pyteomics
and convert them into HDF spectral library format. It tracks spectrum indices
and optionally extracts parent MS1 peaks and precursor XIC traces.
"""

import re
import warnings
from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from loguru import logger
from pyteomics import mzml
from tqdm import tqdm

from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.modification_parser import ModificationParser


@dataclass
class MS1Scan:
    """Cached MS1 scan data."""

    scan_id: int
    rt: float
    mz_array: np.ndarray
    intensity_array: np.ndarray


@dataclass
class PendingMS2:
    """Buffered MS2 spectrum awaiting trace extraction."""

    precursor_data: dict
    fragment_start_idx: int
    fragment_stop_idx: int
    trigger_rt: float
    precursor_mz: float
    parent_ms1_scan_id: int | None


@dataclass
class MS1ExtractionState:
    """Mutable state for MS1 extraction during single-pass conversion."""

    ms1_cache: OrderedDict[int, MS1Scan] = field(default_factory=OrderedDict)
    pending_ms2s: list[PendingMS2] = field(default_factory=list)
    ms1_flat_mz: array = field(default_factory=lambda: array("d"))
    ms1_flat_intensity: array = field(default_factory=lambda: array("d"))
    trace_flat_intensity: array = field(default_factory=lambda: array("d"))
    trace_flat_delta_rt: array = field(default_factory=lambda: array("d"))
    ms1_scan_indices: dict[int, tuple[int, int]] = field(default_factory=dict)
    finalized_ms2s: list[dict] = field(default_factory=list)

    def cache_ms1(self, scan: MS1Scan) -> None:
        self.ms1_cache[scan.scan_id] = scan

    def store_ms1_peaks(self, scan_id: int, mz_array: np.ndarray, intensity_array: np.ndarray) -> tuple[int, int]:
        if scan_id in self.ms1_scan_indices:
            return self.ms1_scan_indices[scan_id]
        start_idx = len(self.ms1_flat_mz)
        self.ms1_flat_mz.extend(mz_array)
        self.ms1_flat_intensity.extend(intensity_array)
        stop_idx = len(self.ms1_flat_mz)
        self.ms1_scan_indices[scan_id] = (start_idx, stop_idx)
        return start_idx, stop_idx

    def store_trace(self, intensities: np.ndarray, delta_rts: np.ndarray) -> tuple[int, int]:
        start_idx = len(self.trace_flat_intensity)
        self.trace_flat_intensity.extend(intensities)
        self.trace_flat_delta_rt.extend(delta_rts)
        stop_idx = len(self.trace_flat_intensity)
        return start_idx, stop_idx

    def prune_old_ms1_scans(self, min_rt: float) -> None:
        keys_to_remove = [k for k, v in self.ms1_cache.items() if v.rt < min_rt]
        for k in keys_to_remove:
            del self.ms1_cache[k]


class MzMLParser(BaseSpectrumConverter):
    """
    Class for parsing mzML files and creating spectral library dataframes.

    Supports optional extraction of parent MS1 peaks and precursor XIC traces
    for each MS2 spectrum. MS1 extraction uses a single-pass approach with a
    sliding-window cache of MS1 scans.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS = (
        "charge",
        "precursor_mz",
        "rt",
        "spec_idx",
        "ms_level",
    )

    DEFAULT_TRACE_RT_WINDOW = 30.0
    DEFAULT_TRACE_MZ_TOLERANCE_PPM = 10.0
    DEFAULT_TRACE_MAX_POINTS = 50

    @staticmethod
    def _parse_scan_number(scan_number: str, index: int) -> int:
        if scan_number.isdigit():
            return int(scan_number)

        match = re.search(r"scan=(\d+)", scan_number)
        if match:
            return int(match.group(1))

        return index

    @staticmethod
    def _extract_precursor_info(spectrum: dict, spectrum_index: int) -> dict:
        """
        Extract precursor information from spectrum.

        Parameters
        ----------
        spectrum : dict
            Spectrum dictionary from pyteomics
        spectrum_index : int
            Index/position of this spectrum in the file

        Returns
        -------
        dict
            Precursor information dictionary

        Raises
        ------
        ValueError
            If a required precursor field is missing.
        """
        try:
            precursor_info = spectrum["precursorList"]["precursor"]
            if isinstance(precursor_info, list):
                precursor_info = precursor_info[0]

            selected_ion_info = precursor_info["selectedIonList"]["selectedIon"]
            if isinstance(selected_ion_info, list):
                selected_ion_info = selected_ion_info[0]

            sel_ion = selected_ion_info

            precursor_mz = float(sel_ion.get("selected ion m/z") or sel_ion.get("isolation window target m/z"))
            charge = int(sel_ion["charge state"])

            try:
                rt = float(spectrum["scan start time"])
            except KeyError:
                rt = float(spectrum["scanList"]["scan"][0]["scan start time"])

            ms_level = int(spectrum["ms level"])

        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ValueError(f"Missing or invalid precursor field: {e!r}") from e

        return {
            "precursor_mz": precursor_mz,
            "charge": charge,
            "rt": rt,
            "spec_idx": MzMLParser._parse_scan_number(spectrum.get("id", f"scan_{spectrum_index}"), spectrum_index),
            "ms_level": ms_level,
            "scan_id": MzMLParser._parse_scan_number(spectrum.get("id", f"scan_{spectrum_index}"), spectrum_index),
        }

    @staticmethod
    def _parse_spectrum_ref(spectrum: dict) -> int | None:
        """
        Extract the parent MS1 scan ID from an MS2 spectrum's precursorList.

        Parameters
        ----------
        spectrum : dict
            Spectrum dictionary from pyteomics

        Returns
        -------
        int or None
            Parent MS1 scan number, or None if not found.
        """
        try:
            precursor_info = spectrum["precursorList"]["precursor"]
            if isinstance(precursor_info, list):
                precursor_info = precursor_info[0]
            spectrum_ref = precursor_info.get("spectrumRef", "")
            if spectrum_ref:
                match = re.search(r"scan=(\d+)", spectrum_ref)
                if match:
                    return int(match.group(1))
        except (KeyError, IndexError, TypeError):
            pass
        return None

    @staticmethod
    def _extract_xic_trace(  # noqa: PLR0913
        state: MS1ExtractionState,
        trigger_rt: float,
        precursor_mz: float,
        rt_window: float,
        mz_tolerance_ppm: float,
        max_points: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract precursor XIC trace from cached MS1 scans.

        For each MS1 scan within the RT window, sum intensities within the
        m/z tolerance of the precursor m/z.

        Parameters
        ----------
        state : MS1ExtractionState
            Current extraction state with cached MS1 scans
        trigger_rt : float
            Retention time of the MS2 trigger (minutes)
        precursor_mz : float
            Precursor m/z value
        rt_window : float
            RT window in seconds (+/-) around the trigger
        mz_tolerance_ppm : float
            m/z tolerance in ppm for intensity extraction
        max_points : int
            Maximum number of trace points

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (intensities, delta_rts) arrays. Intensities are max-normalized
            to [0, 1]. Arrays are sorted by delta_rt.
        """
        rt_window_min = rt_window / 60.0
        mz_tol = precursor_mz * mz_tolerance_ppm * 1e-6

        intensities = []
        delta_rts = []

        for scan in state.ms1_cache.values():
            delta_rt_min = scan.rt - trigger_rt
            if abs(delta_rt_min) > rt_window_min:
                continue
            mask = np.abs(scan.mz_array - precursor_mz) <= mz_tol
            if mask.any():
                intensities.append(float(scan.intensity_array[mask].sum()))
            else:
                intensities.append(0.0)
            delta_rts.append(delta_rt_min * 60.0)

        if not intensities:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

        intensities = np.array(intensities, dtype=np.float64)
        delta_rts = np.array(delta_rts, dtype=np.float64)

        sort_idx = np.argsort(np.abs(delta_rts))
        if len(sort_idx) > max_points:
            sort_idx = sort_idx[:max_points]
        intensities = intensities[sort_idx]
        delta_rts = delta_rts[sort_idx]

        time_order = np.argsort(delta_rts)
        intensities = intensities[time_order]
        delta_rts = delta_rts[time_order]

        max_intensity = intensities.max()
        if max_intensity > 0:
            intensities = intensities / max_intensity

        return intensities, delta_rts

    @classmethod
    def _finalize_pending_ms2(
        cls,
        pending: PendingMS2,
        state: MS1ExtractionState,
        trace_rt_window: float,
        trace_mz_tolerance_ppm: float,
        trace_max_points: int,
    ) -> dict:
        """
        Finalize a pending MS2 by linking its parent MS1 and extracting its XIC trace.

        Parameters
        ----------
        pending : PendingMS2
            The buffered MS2 record
        state : MS1ExtractionState
            Current extraction state
        trace_rt_window : float
            RT window in seconds for trace extraction
        trace_mz_tolerance_ppm : float
            m/z tolerance in ppm for trace extraction
        trace_max_points : int
            Maximum number of trace points

        Returns
        -------
        dict
            Finalized precursor data with MS1 and trace indices.
        """
        data = pending.precursor_data

        if pending.parent_ms1_scan_id is not None and pending.parent_ms1_scan_id in state.ms1_cache:
            parent_scan = state.ms1_cache[pending.parent_ms1_scan_id]
            ms1_start, ms1_stop = state.store_ms1_peaks(
                parent_scan.scan_id, parent_scan.mz_array, parent_scan.intensity_array
            )
        elif pending.parent_ms1_scan_id is not None and pending.parent_ms1_scan_id in state.ms1_scan_indices:
            ms1_start, ms1_stop = state.ms1_scan_indices[pending.parent_ms1_scan_id]
        else:
            nearest = cls._find_nearest_preceding_ms1(state, pending.trigger_rt)
            if nearest is not None:
                ms1_start, ms1_stop = state.store_ms1_peaks(nearest.scan_id, nearest.mz_array, nearest.intensity_array)
            else:
                ms1_start, ms1_stop = 0, 0

        data["flat_ms1_start_idx"] = ms1_start
        data["flat_ms1_stop_idx"] = ms1_stop

        trace_intensities, trace_delta_rts = cls._extract_xic_trace(
            state, pending.trigger_rt, pending.precursor_mz, trace_rt_window, trace_mz_tolerance_ppm, trace_max_points
        )

        if len(trace_intensities) > 0:
            trace_start, trace_stop = state.store_trace(trace_intensities, trace_delta_rts)
        else:
            trace_start, trace_stop = 0, 0

        data["flat_trace_start_idx"] = trace_start
        data["flat_trace_stop_idx"] = trace_stop

        return data

    @staticmethod
    def _find_nearest_preceding_ms1(state: MS1ExtractionState, trigger_rt: float) -> MS1Scan | None:
        """Find the MS1 scan with RT closest to but not exceeding trigger_rt."""
        best = None
        for scan in state.ms1_cache.values():
            if scan.rt <= trigger_rt and (best is None or scan.rt > best.rt):
                best = scan
        return best

    @classmethod
    def _try_finalize_pending(
        cls,
        state: MS1ExtractionState,
        current_max_rt: float,
        trace_rt_window: float,
        trace_mz_tolerance_ppm: float,
        trace_max_points: int,
    ) -> None:
        """
        Check buffered MS2s and finalize those whose trace RT window is fully covered.

        Parameters
        ----------
        state : MS1ExtractionState
            Current extraction state
        current_max_rt : float
            The maximum RT seen so far (in minutes)
        trace_rt_window : float
            RT window in seconds for trace extraction
        trace_mz_tolerance_ppm : float
            m/z tolerance in ppm for trace extraction
        trace_max_points : int
            Maximum number of trace points
        """
        rt_window_min = trace_rt_window / 60.0
        still_pending = []
        for pending in state.pending_ms2s:
            if current_max_rt >= pending.trigger_rt + rt_window_min:
                data = cls._finalize_pending_ms2(
                    pending, state, trace_rt_window, trace_mz_tolerance_ppm, trace_max_points
                )
                state.finalized_ms2s.append(data)
            else:
                still_pending.append(pending)
        state.pending_ms2s = still_pending

        if state.finalized_ms2s:
            oldest_pending_rt = min(p.trigger_rt for p in state.pending_ms2s) if state.pending_ms2s else current_max_rt
            state.prune_old_ms1_scans(oldest_pending_rt - rt_window_min)

    @classmethod
    def process_single_file(  # noqa: PLR0913, C901, PLR0912, PLR0915
        cls,
        mzml_file: Path,
        output_folder: Path,
        *,
        extract_ms1: bool = True,
        trace_rt_window: float = DEFAULT_TRACE_RT_WINDOW,
        trace_mz_tolerance_ppm: float = DEFAULT_TRACE_MZ_TOLERANCE_PPM,
        trace_max_points: int = DEFAULT_TRACE_MAX_POINTS,
    ) -> int:
        """
        Process a single mzML file and save the result.

        Parameters
        ----------
        mzml_file : Path
            Path to the mzML file
        output_folder : Path
            The folder to save the output files
        extract_ms1 : bool
            Whether to extract parent MS1 peaks and XIC traces
        trace_rt_window : float
            RT window in seconds (+/-) for XIC trace extraction
        trace_mz_tolerance_ppm : float
            m/z tolerance in ppm for XIC trace extraction
        trace_max_points : int
            Maximum number of XIC trace points per spectrum

        Returns
        -------
        int
            Number of processed spectra
        """
        precursor_list: list[dict] = []
        fragment_mz = array("d")
        fragment_intensity = array("d")
        state = MS1ExtractionState() if extract_ms1 else None

        logger.info(f"Processing {mzml_file.name}...")

        with mzml.MzML(str(mzml_file), use_index=False, iterative=True) as mzml_reader:
            for spectrum_index, spectrum in enumerate(tqdm(mzml_reader, desc=f"Processing {mzml_file.name}")):
                try:
                    ms_level = spectrum.get("ms level", None)

                    if ms_level == 1 and state is not None:
                        scan_id = cls._parse_scan_number(spectrum.get("id", f"scan_{spectrum_index}"), spectrum_index)
                        try:
                            rt = float(spectrum["scan start time"])
                        except KeyError:
                            rt = float(spectrum["scanList"]["scan"][0]["scan start time"])

                        mz_arr = np.asarray(spectrum.get("m/z array", []), dtype=np.float64)
                        int_arr = np.asarray(spectrum.get("intensity array", []), dtype=np.float64)

                        if len(mz_arr) > 0:
                            state.cache_ms1(MS1Scan(scan_id=scan_id, rt=rt, mz_array=mz_arr, intensity_array=int_arr))
                            cls._try_finalize_pending(
                                state, rt, trace_rt_window, trace_mz_tolerance_ppm, trace_max_points
                            )
                        continue

                    if ms_level != 2:
                        continue

                    precursor_data = cls._extract_precursor_info(spectrum, spectrum_index)
                    precursor_data["source_file"] = mzml_file.name

                    sequence = spectrum.get("seq")
                    if sequence:
                        try:
                            aa_sequence, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)
                        except ValueError as e:
                            warnings.warn(f"Could not parse sequence for spectrum {spectrum_index}: {e}")
                            aa_sequence, mods, mod_sites, n_aa = "", [], [], 0
                    else:
                        aa_sequence, mods, mod_sites, n_aa = "", [], [], 0

                    mz_array = spectrum.get("m/z array", [])
                    intensity_array = spectrum.get("intensity array", [])
                    cls.validate_spectrum_arrays(mz_array, intensity_array)

                    fragment_start_idx, fragment_stop_idx = cls.create_fragment_data(
                        mz_array, intensity_array, fragment_mz, fragment_intensity
                    )

                    precursor_data.update(
                        {
                            "flat_frag_start_idx": fragment_start_idx,
                            "flat_frag_stop_idx": fragment_stop_idx,
                            "nAA": n_aa,
                            "sequence": aa_sequence,
                            "mods": ";".join(mods) if mods else "",
                            "mod_sites": ";".join(map(str, mod_sites)) if mod_sites else "",
                        }
                    )

                    cls.validate_precursor_data(precursor_data)

                    if state is not None:
                        parent_scan_id = cls._parse_spectrum_ref(spectrum)
                        state.pending_ms2s.append(
                            PendingMS2(
                                precursor_data=precursor_data,
                                fragment_start_idx=fragment_start_idx,
                                fragment_stop_idx=fragment_stop_idx,
                                trigger_rt=precursor_data["rt"],
                                precursor_mz=precursor_data["precursor_mz"],
                                parent_ms1_scan_id=parent_scan_id,
                            )
                        )
                    else:
                        precursor_list.append(precursor_data)

                except ValueError as e:
                    logger.warning(f"Skipping spectrum {spectrum_index} in {mzml_file.name}: {e}")
                    continue
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Error processing spectrum {spectrum_index} in {mzml_file.name}: {e}")
                    continue

        if state is not None:
            for pending in state.pending_ms2s:
                data = cls._finalize_pending_ms2(
                    pending, state, trace_rt_window, trace_mz_tolerance_ppm, trace_max_points
                )
                state.finalized_ms2s.append(data)
            state.pending_ms2s.clear()
            precursor_list = state.finalized_ms2s

        output_filename = mzml_file.stem + ".hdf"

        ms1_data = None
        trace_data = None
        if state is not None and len(state.ms1_flat_mz) > 0:
            ms1_data = (
                np.frombuffer(state.ms1_flat_mz, dtype=np.float64),
                np.frombuffer(state.ms1_flat_intensity, dtype=np.float64),
            )
        if state is not None and len(state.trace_flat_intensity) > 0:
            trace_data = (
                np.frombuffer(state.trace_flat_intensity, dtype=np.float64),
                np.frombuffer(state.trace_flat_delta_rt, dtype=np.float64),
            )

        cls.save_results(
            precursor_list,
            fragment_mz,
            fragment_intensity,
            output_folder,
            output_filename,
            ms1_data=ms1_data,
            trace_data=trace_data,
        )
        return len(precursor_list)

    @classmethod
    def process_mzml_files(
        cls,
        input_files: list[Path],
        output_folder: Path,
        n_jobs: int = 1,
    ) -> None:
        """
        Process multiple mzML files in parallel.

        Parameters
        ----------
        input_files : list[Path]
            List of input file paths to process
        output_folder : Path
            Output directory for HDF files
        n_jobs : int
            Number of parallel jobs to run
        """
        cls.process_files_parallel(
            input_files,
            output_folder,
            n_jobs=n_jobs,
            description="Processing mzML files",
        )


def main() -> None:
    """Convert mzML files to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("mzML", "*.mzML", MzMLParser)
    app()


if __name__ == "__main__":
    main()
