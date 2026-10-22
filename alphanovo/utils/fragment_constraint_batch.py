"""Check candidate peptides against observed fragments from one source spectrum.

The caller supplies AlphaBase's theoretical fragment-mass matrix, the matrix
interval belonging to each candidate peptide, and observed source constraints
grouped by ion type and charge. Each group first checks whether its first observed
peak can match any positive theoretical fragment using AlphaBase's exact ppm
comparison. A missing match rejects the candidate before annotation arrays are
allocated. Remaining groups pass to AlphaBase's annotator, which rejects the
candidate if any required observed fragment remains unmatched.

The output is one boolean per candidate in the supplied order. Only the given
fragment constraints are checked; chemistry, precursor compatibility and allowed
sequence substitutions remain the caller's responsibility. Empty constraints
accept every candidate, so the caller must require observed evidence when needed.
"""

import numba
import numpy as np
from alphabase.peptide.fragment import UNANNOTATED_TYPE
from alphabase.spectral_library.annotate import annotate_spectrum


@numba.njit(nogil=True, inline="always")
def _first_fragment_matches(theoretical: np.ndarray, observed: float, mass_error_ppm: float) -> bool:
    """Check one necessary fragment with the annotator's exact ppm comparison."""
    index = 0
    while index < len(theoretical):
        value = theoretical[index]
        if value > 0 and abs(observed - value) / value * 1e6 <= mass_error_ppm:
            return True
        index += 1
    return False


@numba.njit(nogil=True)
def compatible_fragment_candidates(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    fragment_mass_matrix: np.ndarray,
    candidate_starts: np.ndarray,
    candidate_stops: np.ndarray,
    observed_mz: np.ndarray,
    fragment_columns: np.ndarray,
    observed_group_offsets: np.ndarray,
    mass_error_ppm: float,
) -> np.ndarray:
    """Return which candidates explain every supplied typed fragment constraint.

    Parameters
    ----------
    fragment_mass_matrix : numpy.ndarray
        AlphaBase dense theoretical fragment matrix, without precision changes.
    candidate_starts, candidate_stops : numpy.ndarray
        Half-open matrix-row ranges, one per candidate in its current dataframe
        order. Each matrix row contains the theoretical ions at a cleavage site.
    observed_mz : numpy.ndarray
        Observed fragment m/z constraints from one source spectrum, concatenated
        by ion type and charge.
    fragment_columns : numpy.ndarray
        Corresponding dense matrix column for each group.
    observed_group_offsets : numpy.ndarray
        Half-open group boundaries into observed_mz, including final boundary.
    mass_error_ppm : float
        Passed unchanged to the package annotator.

    Returns
    -------
    numpy.ndarray
        Boolean per candidate, true when every supplied constraint is matched by
        a theoretical ion of the same type and charge within ``mass_error_ppm``. This
        function supplies no precursor, chemical, or substitution-chain proof.
    """
    compatible = np.ones(len(candidate_starts), dtype=np.bool_)
    max_fragment_count = 0
    for candidate_index in range(len(candidate_starts)):
        max_fragment_count = max(
            max_fragment_count, candidate_stops[candidate_index] - candidate_starts[candidate_index]
        )
    # Metadata is immaterial to this boolean result; zero is a valid type,
    # while the dependency's sentinel is reserved for unmatched peaks.
    metadata = np.zeros(max_fragment_count, dtype=np.uint8)
    for candidate_index in range(len(candidate_starts)):
        start, stop = candidate_starts[candidate_index], candidate_stops[candidate_index]
        for group_index in range(len(fragment_columns)):
            theoretical = fragment_mass_matrix[start:stop, fragment_columns[group_index]]
            observed_start = observed_group_offsets[group_index]
            observed_stop = observed_group_offsets[group_index + 1]
            if observed_start < observed_stop and not _first_fragment_matches(
                theoretical, observed_mz[observed_start], mass_error_ppm
            ):
                compatible[candidate_index] = False
                break
            for value in theoretical:
                if value <= 0:
                    theoretical = theoretical[theoretical > 0]
                    break
            annotation = annotate_spectrum(
                observed_mz[observed_start:observed_stop],
                theoretical,
                metadata[: len(theoretical)],
                metadata[: len(theoretical)],
                metadata[: len(theoretical)],
                metadata[: len(theoretical)],
                metadata[: len(theoretical)],
                mass_error_ppm=mass_error_ppm,
            )
            for ion_type in annotation[0]:
                if ion_type == UNANNOTATED_TYPE:
                    compatible[candidate_index] = False
                    break
            if not compatible[candidate_index]:
                break
    return compatible
