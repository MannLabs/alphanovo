"""Check several measured spectra against reference peptides together.

Inputs are identified peptides with their original spectra, the reference peptide
files and matching settings. The sorted masses select reference peptides near
each measured precursor mass. Allowed modifications are added before checking
fragment masses against the measured peaks supporting each identification.

Each spectrum keeps its own peaks. Results list matching reference peptides and
state whether all reference files were searched. An interrupted search remains
incomplete.
"""

from bisect import bisect_right
from collections.abc import Iterable, Iterator

import numpy as np
import pandas as pd

from . import reinjection_screen as screen

REFERENCE_BATCH_SIZE_PEPTIDES = 4096


def _fragment_mz_matrices(records: list[tuple], charge: int) -> list[np.ndarray]:
    frame = pd.DataFrame(
        [
            {
                "sequence": row[4],
                "mods": row[2],
                "mod_sites": row[3],
                "nAA": row[5],
                "charge": charge,
                "query_ordinal": ordinal,
            }
            for ordinal, row in enumerate(records)
        ]
    ).sort_values("nAA", ignore_index=True)
    matrix = screen.create_fragment_mz_dataframe(frame, list(screen.FRAGMENT_TYPES))
    values = matrix.to_numpy()
    arrays = {
        row.query_ordinal: values[row.frag_start_idx : row.frag_stop_idx] for row in frame.itertuples(index=False)
    }
    return [arrays[ordinal] for ordinal in range(len(records))]


def _merge_windows(windows: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    merged = []
    for low, high in sorted(windows):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return merged


def _base_peptide_mass_windows(
    windows: Iterable[tuple[float, float]], settings: screen.ScreenSettings
) -> tuple[list[tuple[float, float]], float]:
    # gamma_n bounds the summation error for n floating point operations.
    # Base chemistry and modified chemistry each sum <= max_length fixed
    # modifications + max_variable_mods variable modifications. Four gamma_n
    # bounds cover both sums and the forward/inverse mass shifts. nextafter
    # additionally rounds each indexed bound outwards. Residue masses are identical
    # in both paths and cancel; scale bounds their mass and modification sums.
    count = settings.max_length + settings.max_variable_mods + 8
    mass_scale = max((abs(bound) for window in windows for bound in window), default=0.0)
    scale = (
        mass_scale
        + settings.max_length * abs(screen.MOD_MASS[screen.CAM_MODIFICATION])
        + settings.max_variable_mods
        * (abs(screen.MOD_MASS[screen.OXIDATION_MODIFICATION]) + abs(screen.MOD_MASS[screen.ACETYLATION_MODIFICATION]))
    )
    epsilon = np.finfo(np.float64).eps
    margin = 4 * count * epsilon / (1 - count * epsilon) * scale
    shifted = []
    for acetyl in (0, 1):
        for oxidation in range(settings.max_variable_mods - acetyl + 1):
            delta = (
                acetyl * screen.MOD_MASS[screen.ACETYLATION_MODIFICATION]
                + oxidation * screen.MOD_MASS[screen.OXIDATION_MODIFICATION]
            )
            shifted.extend(
                (float(np.nextafter(low - delta - margin, -np.inf)), float(np.nextafter(high - delta + margin, np.inf)))
                for low, high in windows
            )
    return _merge_windows(shifted), margin


def _reference_batches(
    reference: screen.reference_files.ReferenceFile,
    windows: Iterable[tuple[float, float]],
    settings: screen.ScreenSettings,
    stats: dict,
) -> Iterator[list[tuple]]:
    base_windows, margin = _base_peptide_mass_windows(windows, settings)
    stats["base_union_windows"] += len(base_windows)
    stats["base_window_rounding_margin_da"] = margin
    lowers = tuple(low for low, _ in windows)
    pending = []
    for _, peptide_id, sequence, terminal in (
        row for low, high in base_windows for row in reference.mass_rows(low, high)
    ):
        stats["reference_peptides"] += 1
        for form in screen.enumerate_reference_forms(
            str(peptide_id), sequence, protein_nterm=bool(terminal), settings=settings
        ):
            stats["enumerated_forms"] += 1
            mods, sites, mass = screen._chemistry(
                sequence, form.mods, form.mod_sites, settings, protein_nterm=bool(terminal)
            )
            index = bisect_right(lowers, mass) - 1
            if index < 0 or mass > windows[index][1]:
                continue
            pending.append(
                (
                    mass,
                    peptide_id,
                    mods,
                    sites,
                    sequence,
                    len(sequence),
                    screen.ACETYLATION_MODIFICATION in mods.split(";"),
                )
            )
            if len(pending) == REFERENCE_BATCH_SIZE_PEPTIDES:
                yield pending
                pending = []
    if pending:
        yield pending


def _prepare(
    observations: Iterable[screen.ScreenObservation], settings: screen.ScreenSettings
) -> tuple[list, list, list]:
    prepared, owner_windows, initial = [], [], []
    for owner, observation in enumerate(observations):
        # Invalid or missing peaks in one spectrum must not stop the others.
        result = screen.screen_complete_pairwise(observation, (), settings)
        initial.append(result)
        if not result["status"].startswith("complete"):
            prepared.append(None)
            continue
        mods, sites, _ = screen._chemistry(
            observation.sequence,
            observation.mods,
            observation.mod_sites,
            settings,
            protein_nterm=observation.protein_nterm,
        )
        constraints = screen._constraints(observation, mods, sites, settings)
        prepared.append(screen._fragment_constraint_arrays(constraints))
        owner_windows.extend(
            (low, high, owner) for low, high in _merge_windows(screen.precursor_neutral_windows(observation, settings))
        )
    return prepared, owner_windows, initial


def _join(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    batches: Iterable[list[tuple]],
    source: screen.reference_files.ReferenceFile,
    prepared: list,
    owner_windows: list,
    settings: screen.ScreenSettings,
    matches: list,
    stats: dict,
) -> None:
    lowers = np.asarray([low for low, _, _ in owner_windows], dtype=np.float64)
    uppers = np.asarray([high for _, high, _ in owner_windows], dtype=np.float64)
    for batch in batches:
        batch.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
        masses = np.asarray([row[0] for row in batch], dtype=np.float64)
        lengths = np.asarray([row[5] - 1 for row in batch], dtype=np.int64)
        stops = np.cumsum(lengths)
        starts = np.concatenate((np.asarray([0], dtype=np.int64), stops[:-1]))
        arrays = _fragment_mz_matrices(
            batch, max(settings.max_charge, *(int(kind.rsplit("_z", 1)[1]) for kind in screen.FRAGMENT_TYPES))
        )
        matrix = np.concatenate(arrays)
        stats["distinct_candidate_forms"] += len(batch)
        stats["native_fragment_bytes"] += matrix.nbytes
        stats["max_batch_forms"] = max(stats["max_batch_forms"], len(batch))
        left = np.searchsorted(masses, lowers, side="left")
        right = np.searchsorted(masses, uppers, side="right")
        forms_by_row, occurrences_by_peptide = {}, {}
        for window in np.flatnonzero(left < right):
            owner = owner_windows[window][2]
            begin, end = int(left[window]), int(right[window])
            observed, columns, offsets = prepared[owner]
            admitted = screen.compatible_fragment_candidates(
                matrix, starts[begin:end], stops[begin:end], observed, columns, offsets, settings.fragment_ppm
            )
            stats["candidate_owner_visits"] += end - begin
            for index in np.flatnonzero(admitted) + begin:
                if index not in forms_by_row:
                    _, peptide_id, mods, sites, sequence, _, terminal_only = batch[index]
                    if peptide_id not in occurrences_by_peptide:
                        occurrences_by_peptide[peptide_id] = list(source.occurrences(peptide_id))
                        stats["occurrence_queries"] += 1
                    forms_by_row[index] = [
                        screen.ReferenceForm(reference_id, sequence, mods, sites, start, end_, bool(terminal))
                        for reference_id, start, end_, terminal in occurrences_by_peptide[peptide_id]
                        if not terminal_only or terminal
                    ]
                matches[owner].extend(forms_by_row[index])
        stats["batches"] += 1


def screen_cohort(
    observations: Iterable[screen.ScreenObservation], reference: screen.ReferenceIndex, settings: screen.ScreenSettings
) -> tuple[list[dict], dict]:
    """Check each spectrum for matching reference peptides.

    The sorted peptide files are read for the combined precursor-mass ranges, so
    several spectra can share file reads. Fragment matches are checked separately
    using each spectrum's own peaks.

    Parameters
    ----------
    observations : iterable of ScreenObservation
        Identified peptides and their measured spectra.
    reference : ReferenceIndex
        Reference peptide files opened by the caller with a ``with`` block.
    settings : ScreenSettings
        Allowed modifications and precursor/fragment mass tolerances.

    Returns
    -------
    list of dict
        Results in input order, including matching peptides and whether the
        reference search finished. Interrupted searches remain incomplete.
    dict
        Counts of file reads, peptides compared and other resource measurements.
    """
    observations = tuple(observations)
    if not reference.partitions:
        raise ValueError("Reference index is closed")
    stats = dict.fromkeys(
        (
            "reference_peptides",
            "enumerated_forms",
            "distinct_candidate_forms",
            "native_fragment_bytes",
            "max_batch_forms",
            "candidate_owner_visits",
            "occurrence_queries",
            "batches",
            "base_union_windows",
            "partitions_exhausted",
        ),
        0,
    )
    matches = [[] for _ in observations]
    failure = None
    prepared, owner_windows, initial = _prepare(observations, settings)
    windows = _merge_windows((low, high) for low, high, _ in owner_windows)
    stats.update(
        owners=len(observations),
        active_owners=sum(item is not None for item in prepared),
        owner_windows=len(owner_windows),
        union_windows=len(windows),
        reference_partitions=len(reference.partitions),
    )
    try:
        for source in reference.partitions:
            _join(
                _reference_batches(source, windows, settings, stats),
                source,
                prepared,
                owner_windows,
                settings,
                matches,
                stats,
            )
            stats["partitions_exhausted"] += 1
    except (ValueError, TypeError, KeyError, OverflowError, MemoryError, OSError) as error:
        failure = f"cohort_domain_interrupted: {error}"
    results = []
    for owner, observation in enumerate(observations):
        result = (
            initial[owner]
            if prepared[owner] is None
            else screen.screen_complete_pairwise(observation, matches[owner], settings)
        )
        result["coverage"].update(
            reference_proteins=reference.metadata["proteins"],
            reference_occurrences=reference.metadata["occurrences"],
            reference_partitions=len(reference.partitions),
        )
        if failure and prepared[owner] is not None:
            result.update(
                status="incomplete", reason=failure, chemical_domain_exhausted=False, package_status="incomplete"
            )
            result["coverage"].update(domain_exhausted=False, failure_reason=failure)
            result["package_coverage"]["domain_exhausted"] = False
        results.append(result)
    stats["physical_candidate_owner_occurrences"] = sum(map(len, matches))
    stats["domain_exhausted"] = failure is None
    return results, stats
