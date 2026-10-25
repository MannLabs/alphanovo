"""Observed-peak annotations using the MetaPTCM fragment matching procedure."""

import numpy as np
import pandas as pd
from alphabase.peptide.fragment import create_fragment_mz_dataframe, flatten_fragments, get_charged_frag_types
from alphabase.spectral_library.annotate import annotate_spectrum

from alphanovo.constants import MODIFICATION_ALIASES, normalize_mod_names

METAPTCM_FRAGMENT_TYPES = (
    "a",
    "x",
    "b",
    "y",
    "c",
    "z",
    "b_NH3",
    "y_NH3",
    "b_H2O",
    "y_H2O",
    "c_lossH",
    "z_addH",
)
_PRECURSOR_COLUMNS = ("sequence", "mods", "mod_sites", "charge", "nAA")


def _theoretical_fragments(precursor: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    working = precursor.loc[:, list(_PRECURSOR_COLUMNS)].copy().reset_index(drop=True)
    working["mods"] = working["mods"].map(lambda mods: normalize_mod_names(mods, MODIFICATION_ALIASES))
    working["_source_row"] = np.arange(len(working), dtype=np.int64)
    assert len(working) == len(precursor)
    assert working["_source_row"].is_unique
    charged_types = get_charged_frag_types(list(METAPTCM_FRAGMENT_TYPES), max_frag_charge=2)
    dense = create_fragment_mz_dataframe(
        working,
        charged_types,
        reference_fragment_df=None,
        inplace_in_reference=False,
        batch_size=10_000,
        dtype=np.float32,
    )
    # With no intensity matrix, MetaPTCM retains every positive theoretical m/z.
    working, flat = flatten_fragments(
        working,
        dense,
        pd.DataFrame(),
        min_fragment_intensity=0.001,
        keep_top_k_fragments=1000,
        custom_columns=["type", "number", "position", "charge", "loss_type"],
        custom_df={},
    )
    working = working.sort_values("_source_row", kind="stable").reset_index(drop=True)
    assert np.array_equal(working["_source_row"].to_numpy(), np.arange(len(precursor)))
    return working, flat


def annotate_fragments(
    precursor: pd.DataFrame,
    mzs: list[np.ndarray],
    mass_error_ppm: float = 20.0,
) -> list[dict[str, np.ndarray]]:
    """Match observed peaks to theoretical fragments in the original row order.

    Parameters
    ----------
    precursor : pd.DataFrame
        Peptide rows with ``sequence``, ``mods``, ``mod_sites``, ``charge`` and
        ``nAA``. Modifications must use AlphaBase names and site notation.
    mzs : list of numpy.ndarray
        One observed m/z array per precursor, in the same positional order.
    mass_error_ppm : float, optional
        Maximum absolute mass error relative to theoretical fragment m/z.

    Returns
    -------
    list of dict
        Per-peak ``fragment_types``, ``fragment_charges`` and
        ``fragment_numbers`` arrays, with unmatched peaks marked by 255.
        Fragment candidates use the MetaPTCM ion series and charges up to two,
        capped by the precursor charge.

    Raises
    ------
    ValueError
        If row counts disagree or the tolerance is nonpositive or nonfinite.
    """
    if len(precursor) != len(mzs):
        raise ValueError("Each precursor must have exactly one observed m/z array.")
    if not np.isfinite(mass_error_ppm) or mass_error_ppm <= 0:
        raise ValueError("mass_error_ppm must be finite and positive.")
    if precursor.empty:
        return []
    working, flat = _theoretical_fragments(precursor)
    theoretical = {name: flat[name].to_numpy() for name in ("mz", "type", "loss_type", "charge", "number", "position")}
    pointers = working[["flat_frag_start_idx", "flat_frag_stop_idx"]].to_numpy()
    annotations = []
    for observed, (start, stop) in zip(mzs, pointers, strict=True):
        labels = annotate_spectrum(
            np.asarray(observed, dtype=np.float32),
            *(theoretical[name][start:stop] for name in theoretical),
            mass_error_ppm=mass_error_ppm,
        )
        assert len(labels[0]) == len(observed)
        assert np.array_equal(labels[0] == 255, labels[2] == 255)
        annotations.append({"fragment_types": labels[0], "fragment_charges": labels[2], "fragment_numbers": labels[3]})
    assert len(annotations) == len(precursor)
    return annotations
