"""Canonical cumulative-mass matching used by chemical metrics."""

import numpy as np


def mass_aa_match_count(
    masses_targ: list[float], masses_pred: list[float], cum_mass_threshold: float, ind_mass_threshold: float
) -> int:
    """Count residue matches using cumulative and individual mass thresholds.

    Parameters
    ----------
    masses_targ, masses_pred : list[float]
        Reference and prediction residue masses. Unresolved predictions use NaN.
    cum_mass_threshold, ind_mass_threshold : float
        Existing cumulative and individual matching tolerances in Da.

    Returns
    -------
    int
        Number of matched reference residues.
    """
    n = 0
    cum_mass_targ = np.cumsum(masses_targ)
    cum_mass_pred = np.cumsum(masses_pred)
    i, j = 0, 0
    while i < len(masses_targ) and j < len(masses_pred):
        if abs(cum_mass_targ[i] - cum_mass_pred[j]) < cum_mass_threshold:
            n += int(abs(masses_targ[i] - masses_pred[j]) < ind_mass_threshold)
            i += 1
            j += 1
        elif cum_mass_pred[j] > cum_mass_targ[i]:
            i += 1
        else:
            j += 1
    return n
