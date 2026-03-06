from pathlib import Path
from typing import Any

import numpy as np
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from torch.utils.data import Dataset

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.spectra_utils import (
    get_ms1_spectrum_data,
    get_spectrum_data,
    get_trace_data,
    load_speclibs,
    preprocess_ms1_peaks,
    preprocess_spectrum,
    resolve_hdf_paths,
)
from alphanovo.dataset.transforms import SpectrumTransform
from alphanovo.utils.io import get_worker_rng


class BaseSpectraDataset(Dataset):
    """Common behaviour for all spectra dataset variants."""

    _columns: list[str]
    _preprocessing: PreprocessingConfig
    _is_preprocessed: bool

    def __init__(self) -> None:
        super().__init__()
        self._context_lookup: ContextLookup | None = None
        self._augmentation: SpectrumTransform | None = None
        self._precursor_mz_noise_ppm: float = 0.0
        self._ms1_data: dict[str, np.ndarray] | None = None
        self._trace_data: dict[str, np.ndarray] | None = None
        self._ms1_window_da: float = 5.0
        self._ms1_n_peaks: int = 200

    def _validate_columns(self, available_columns: list[str]) -> None:
        missing_columns = set(self._columns) - set(available_columns)
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in precursor data")

    @staticmethod
    def _normalize_value(value: Any) -> Any:
        """Normalize string-like scalar values."""
        if isinstance(value, np.bytes_):
            return value.tobytes().decode()
        if isinstance(value, bytes):
            return value.decode()
        if isinstance(value, np.str_):
            return str(value)
        return value

    def _build_item(self, row: Any, mzs: np.ndarray, intensities: np.ndarray) -> dict[str, Any]:
        """Build one dataset item."""
        if self._augmentation is not None:
            mzs, intensities = self._augmentation(mzs, intensities)

        item = {col: self._normalize_value(row[col]) for col in self._columns}
        item["mzs"] = mzs
        item["intensities"] = intensities

        if self._precursor_mz_noise_ppm > 0.0:
            rng = get_worker_rng()
            precursor_mz = float(item["precursor_mz"])
            sigma_abs = precursor_mz * (self._precursor_mz_noise_ppm * 1e-6)
            noisy = precursor_mz + rng.normal(loc=0.0, scale=sigma_abs)
            item["precursor_mz"] = np.float32(max(noisy, np.finfo(np.float32).tiny))

        self._attach_ms1_trace(item, row)
        item["context"] = self._lookup_context(item)
        return item

    def _attach_ms1_trace(self, item: dict[str, Any], row: Any) -> None:
        """Attach MS1 peaks and trace data to item if available."""
        empty_f32 = np.array([], dtype=np.float32)

        if self._ms1_data is not None and "flat_ms1_start_idx" in self._columns:
            ms1_start = int(row["flat_ms1_start_idx"])
            ms1_stop = int(row["flat_ms1_stop_idx"])
            if ms1_stop > ms1_start:
                ms1_mzs, ms1_intensities = get_ms1_spectrum_data(self._ms1_data, ms1_start, ms1_stop)
                ms1_mzs, ms1_intensities = preprocess_ms1_peaks(
                    ms1_mzs,
                    ms1_intensities,
                    float(item["precursor_mz"]),
                    window_da=self._ms1_window_da,
                    n_peaks=self._ms1_n_peaks,
                )
                item["ms1_mzs"] = ms1_mzs
                item["ms1_intensities"] = ms1_intensities
            else:
                item["ms1_mzs"] = empty_f32
                item["ms1_intensities"] = empty_f32
        else:
            item["ms1_mzs"] = empty_f32
            item["ms1_intensities"] = empty_f32

        if self._trace_data is not None and "flat_trace_start_idx" in self._columns:
            trace_start = int(row["flat_trace_start_idx"])
            trace_stop = int(row["flat_trace_stop_idx"])
            if trace_stop > trace_start:
                trace_intensities, trace_delta_rts = get_trace_data(self._trace_data, trace_start, trace_stop)
                item["trace_intensities"] = trace_intensities
                item["trace_delta_rts"] = trace_delta_rts
            else:
                item["trace_intensities"] = empty_f32
                item["trace_delta_rts"] = empty_f32
        else:
            item["trace_intensities"] = empty_f32
            item["trace_delta_rts"] = empty_f32

    def _preprocess_if_needed(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        charge: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply spectrum preprocessing when needed."""
        if self._is_preprocessed:
            return mzs, intensities
        return preprocess_spectrum(
            mzs,
            intensities,
            precursor_mz,
            charge,
            preprocessing=self._preprocessing,
        )

    def _lookup_context(self, item: dict[str, Any]) -> np.ndarray | None:
        """Look up context vector for an item using metadata columns.

        Parameters
        ----------
        item : dict
            Item dictionary containing metadata columns.

        Returns
        -------
        np.ndarray | None
            Context vector or None if no context lookup is configured.
            Returns zeros if context key is not found (rare, ~3% of data).
        """
        if self._context_lookup is None:
            return None

        project = item.get("metadata_project_name", "")
        partition = item.get("metadata_partition_name", "")
        raw_name = item.get("metadata_raw_name", "")

        context = self._context_lookup.get_context(project, partition, raw_name)
        if context is None:
            # TODO: add data
            logger.warning(f"Context not found for: {project}/{partition}/{raw_name}")
            return np.zeros(self._context_lookup.context_dim, dtype=np.float32)
        return context


class InMemoryDataset(BaseSpectraDataset):
    """
    A PyTorch Dataset for handling spectral data from mass spectrometry experiments.

    This dataset loads and merges spectral library files, providing access to precursor
    and fragment data for peptide spectra.

    Parameters
    ----------
    root_dir : str | Path
        Path to the directory containing spectral library files.
    columns : list[str], optional
        List of column names to include in the dataset. If None, default columns are used.
    preprocessing : PreprocessingConfig, optional
        Shared preprocessing parameters used before collation.
    context_path : str | None, optional
        Path to JSON file containing instrument context vectors. If provided,
        context vectors will be looked up and included in each item.
    context_dim : int, optional
        Dimension of the context vectors stored in the JSON file.

    Attributes
    ----------
    root_dir : str | Path
        Path to the directory containing spectral library files.
    speclib_flat : SpecLibFlat
        Merged spectral library data.
    columns : list[str]
        List of column names included in the dataset.

    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        root_dir: str | Path,
        limit_loaded_files: int | None = None,
        columns: list[str] | None = None,
        preprocessing: PreprocessingConfig = PreprocessingConfig(),
        context_path: str | None = None,
        context_dim: int = 16,
        *,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
        augmentation: SpectrumTransform | None = None,
        precursor_mz_noise_ppm: float = 0.0,
        use_ms1: bool = False,
        ms1_window_da: float = 5.0,
        ms1_n_peaks: int = 200,
        include_pif: bool = False,
    ) -> None:
        super().__init__()
        self.root_dir = root_dir
        self._augmentation = augmentation
        self._precursor_mz_noise_ppm = precursor_mz_noise_ppm
        self._ms1_window_da = ms1_window_da
        self._ms1_n_peaks = ms1_n_peaks

        self._context_lookup = ContextLookup(context_path, context_dim=context_dim) if context_path else None
        self._columns = ColumnConfig.build_precursor_columns(
            columns,
            include_sequence_coverage=min_sequence_coverage > 0,
            include_context_metadata=context_path is not None,
            include_ms1_indices=use_ms1,
            include_trace_indices=use_ms1,
            include_pif=include_pif,
        )

        files = resolve_hdf_paths(root_dir, limit=limit_loaded_files)
        fragment_columns = ColumnConfig.build_fragment_columns()
        accumulated_precursors, accumulated_fragments, ms1_data, trace_data = load_speclibs(
            files,
            self._columns,
            fragment_columns,
            min_sequence_coverage=min_sequence_coverage,
            load_ms1=use_ms1,
        )
        self._ms1_data = ms1_data
        self._trace_data = trace_data

        spec_col = accumulated_precursors["spec_idx"]
        if (spec_col == 0).all():
            accumulated_precursors["spec_idx"] = np.arange(len(accumulated_precursors), dtype=int)
        self.speclib_flat = SpecLibFlat()
        self.speclib_flat._precursor_df = accumulated_precursors
        self.speclib_flat._fragment_df = accumulated_fragments

        self._validate_columns(self.speclib_flat.precursor_df.columns)
        self._preprocessing = preprocessing
        logger.trace(f"InMemoryDataset initialized with {len(self)} items")
        self._is_preprocessed = is_preprocessed

    def __len__(self) -> int:
        return len(self.speclib_flat.precursor_df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """
        Get a single item from the dataset.

        Parameters
        ----------
        idx : int
            Index of the item to retrieve.

        Returns
        -------
        dict[str, Any]
            Dictionary containing the requested data.
        """
        precursor = self.speclib_flat.precursor_df.iloc[idx]

        start = precursor["flat_frag_start_idx"]
        stop = precursor["flat_frag_stop_idx"]

        mzs, intensities = get_spectrum_data(self.speclib_flat.fragment_df, start, stop)
        mzs, intensities = self._preprocess_if_needed(
            mzs,
            intensities,
            precursor["precursor_mz"],
            precursor["charge"],
        )

        return self._build_item(precursor, mzs, intensities)
