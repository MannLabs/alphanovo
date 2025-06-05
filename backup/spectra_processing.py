import logging
import numpy as np
from alphabase.peptide.fragment import remove_unused_fragments
from alphabase.spectral_library.flat import SpecLibFlat
import pandas as pd

from alphapeptseq.dataset.dataset import SpectraDataset


def remove_noise_peaks_and_precursor_and_scale(
    spectra: SpecLibFlat,
) -> tuple[list[np.ndarray], list[np.ndarray], list[bool]]:
    """
    Preprocess the spectra by removing noise peaks and scaling the peak intensities.

    Parameters
    ----------
    spectra : SpecLibFlat
        The spectral library to preprocess

    Returns
    -------
    tuple[list[np.ndarray], list[np.ndarray], list[bool]]
        Lists of preprocessed m/z values, intensities, and success flags
    """
    preprocessed_mzs = []
    preprocessed_intensities = []
    preprocessed_success_mask = []
    for n, (start, stop, precursor_mz, precursor_charge) in enumerate(
        zip(
            spectra.precursor_df["flat_frag_start_idx"],
            spectra.precursor_df["flat_frag_stop_idx"],
            spectra.precursor_df["precursor_mz"],
            spectra.precursor_df["charge"],
        )
    ):
        mzs, intensities = SpectraDataset._get_spectrum_data(
            spectra.fragment_df, start, stop
        )
        try:
            mzs, intensities = SpectraDataset._preprocess_spectrum(
                mzs,
                intensities,
                precursor_mz,
                precursor_charge,
                n_peaks=2000,  # a value larger than any expected spectrum
            )
        except ValueError as e:
            logging.warning(f"Error preprocessing spectrum {n}: {e}")
            preprocessed_success_mask.append(False)
            continue
        preprocessed_mzs.append(mzs)
        preprocessed_intensities.append(intensities)
        preprocessed_success_mask.append(True)
    return preprocessed_mzs, preprocessed_intensities, preprocessed_success_mask


def process_spectra(
    spectra: SpecLibFlat,
    preprocessing_mode: str = "none",
    activations_to_exclude: list[str] = [],
) -> SpecLibFlat:
    """
    Process a spectral library by filtering activations and preprocessing spectra.

    Parameters
    ----------
    spectra : SpecLibFlat
        The spectral library to process
    preprocessing_mode : str
        Spectra preprocessing mode:
        - "none": No preprocessing
        - "filter_only": Preprocess to identify and filter out bad spectra but
            keep original data
        - "replace": Preprocess and replace with preprocessed versions
    activations_to_exclude : list[str]
        List of activations to exclude

    Returns
    -------
    SpecLibFlat
        The processed spectral library
    """
    # Make a copy to avoid modifying the original
    processed_lib = SpecLibFlat()
    processed_lib.precursor_df = spectra.precursor_df.copy()
    processed_lib._fragment_df = spectra.fragment_df.copy()
    processed_lib._protein_df = pd.DataFrame()

    # Filter by activation
    if activations_to_exclude:
        activation_mask = ~processed_lib.precursor_df["activation"].str.contains(
            "|".join(activations_to_exclude), case=False, na=False
        )
        processed_lib.precursor_df = processed_lib.precursor_df[activation_mask]

        if processed_lib.precursor_df.empty:
            return processed_lib

    # Apply preprocessing if required
    if preprocessing_mode in ["filter_only", "replace"]:
        (
            preprocessed_mzs,
            preprocessed_intensities,
            preprocessed_success_mask,
        ) = remove_noise_peaks_and_precursor_and_scale(processed_lib)
        processed_lib.precursor_df = processed_lib.precursor_df[
            preprocessed_success_mask
        ]

        if preprocessing_mode == "filter_only":
            processed_lib.precursor_df, processed_fragment_dfs = (
                remove_unused_fragments(
                    processed_lib.precursor_df,
                    [processed_lib._fragment_df],
                    frag_start_col="flat_frag_start_idx",
                    frag_stop_col="flat_frag_stop_idx",
                )
            )
            processed_lib._fragment_df = processed_fragment_dfs[0]

        elif preprocessing_mode == "replace":
            processed_lib._fragment_df = pd.DataFrame()
            processed_lib._fragment_df["mz"] = np.concatenate(preprocessed_mzs)
            processed_lib._fragment_df["intensity"] = np.concatenate(
                preprocessed_intensities
            )
            indices = np.cumsum([0] + [len(mzs) for mzs in preprocessed_mzs])
            processed_lib.precursor_df["flat_frag_start_idx"] = indices[:-1]
            processed_lib.precursor_df["flat_frag_stop_idx"] = indices[1:]

    return processed_lib
