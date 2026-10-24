"""Check whether reference peptides explain the peaks of an identified peptide.

Inputs are an identified peptide with its measured spectrum, reference proteins
and matching settings. Proteins are cut with the configured enzyme and peptide
length limits, including removal of the first methionine where allowed. The
search adds allowed modifications and selects peptides near the measured
precursor mass, including the configured isotope offsets.

A reference peptide matches when it explains every measured peak assigned to the
identified peptide's b/y fragments, using the same ion type and charge. Results
list those reference peptides and their protein locations. A separate result
records whether allowed amino-acid replacements connect the peptide sequences.
An interrupted search remains incomplete; it does not establish reference absence.
"""

import itertools
import json
import re
import time
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
import pandas as pd
import torch
from alphabase.constants import aa as aa_constants
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_MASS
from alphabase.peptide.fragment import FRAGMENT_TYPES as PACKAGE_FRAGMENT_TYPES
from alphabase.peptide.fragment import UNANNOTATED_TYPE, create_fragment_mz_dataframe, flatten_fragments
from alphabase.spectral_library.annotate import annotate_spectrum
from pyteomics import fasta, parser

from alphanovo.utils.composition_reachability import CompositionReachability, ReachabilityResult
from alphanovo.utils.fragment_constraint_batch import compatible_fragment_candidates
from alphanovo.utils.mass_equivalent import AA_MASS, CAM_MODIFICATION, generate_modified_mass_equivalent_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.window_scoring import compute_isotope_adjusted_precursor_bounds
from experiments.metaproteomics_explorations import reference_files
from experiments.metaproteomics_explorations.validation import require as _require

OXIDATION_MODIFICATION = "Oxidation@M"
ACETYLATION_MODIFICATION = "Acetyl@Protein_N-term"
FRAGMENT_TYPES = ("b_z1", "b_z2", "y_z1", "y_z2")
RESIDUE_MASS_DA = AA_MASS | {aa: float(mass) for aa, mass in zip("OU", aa_constants.calc_AA_masses("OU"), strict=True)}


@dataclass(frozen=True)
class ScreenSettings:
    """Settings for reference digestion and spectrum matching.

    Notes
    -----
    ``min_charge`` and ``max_charge`` record the search engine's range for guessing
    missing charges. Measured positive charges are retained outside that range.
    ``min_mass`` and ``max_mass`` record the engine's mass limits before water and
    modifications are added. This reference check keeps all enzyme/length-compatible
    peptides and instead compares their modified masses with the measured precursor.
    """

    precursor_ppm: float = 20.0
    fragment_ppm: float = 20.0
    isotope_min: int = 0
    isotope_max: int = 3
    min_length: int = 7
    max_length: int = 50
    min_mass: float = 500.0
    max_mass: float = 5000.0
    missed_cleavages: int = 2
    max_variable_mods: int = 3
    protein_nterm_acetyl: bool = True
    enzyme_rule: str = "Trypsin/P"
    min_charge: int = 1
    max_charge: int = 4


@dataclass(frozen=True)
class ScreenObservation:
    """An identified peptide together with its measured spectrum.

    The run and scan identify the measurement. Peaks from different spectra are
    kept separate, even when their identified peptide sequences are identical.
    """

    observation_id: str
    fold: str
    run: str
    scan: int
    sequence: str
    mods: str
    mod_sites: str
    precursor_mz: float
    charge: int
    peak_mz: object
    peak_intensity: object
    protein_nterm: bool = False


@dataclass(frozen=True)
class ReferenceForm:
    """A reference peptide with specified modifications and protein location.

    ``start0`` is the first peptide residue and ``end0`` is the position after
    its last residue, using zero-based protein coordinates. ``protein_nterm``
    records whether this location allows protein-N-terminal modifications.
    """

    reference_id: str
    sequence: str
    mods: str = ""
    mod_sites: str = ""
    start0: int = 0
    end0: int | None = None
    protein_nterm: bool = False


@lru_cache(maxsize=65536)
def _chemistry(
    sequence: str, mods: str, sites: str, settings: ScreenSettings, *, protein_nterm: bool
) -> tuple[str, str, float]:
    _require(sequence and (not set(sequence) - set(RESIDUE_MASS_DA)), "Unsupported residue alphabet")
    names = mods.split(";") if mods else []
    positions = [int(x) for x in sites.split(";")] if sites else []
    _require(
        len(names) == len(positions) and len(set(positions)) == len(positions),
        "Modification localization is missing or duplicated",
    )
    assigned = {}
    for assigned_name, site in zip(names, positions, strict=True):
        name = ACETYLATION_MODIFICATION if assigned_name == "Acetyl@Any_N-term" and protein_nterm else assigned_name
        valid = (
            (name == CAM_MODIFICATION and 1 <= site <= len(sequence) and sequence[site - 1] == "C")
            or (name == OXIDATION_MODIFICATION and 1 <= site <= len(sequence) and sequence[site - 1] == "M")
            or (name == ACETYLATION_MODIFICATION and site == 0 and protein_nterm)
        )
        if not valid:
            raise ValueError(f"Unsupported chemical form: {name}@{site}")
        assigned[site] = name
    for site, aa in enumerate(sequence, 1):
        if aa == "C":
            _require(
                site not in assigned or assigned[site] == CAM_MODIFICATION,
                "Fixed CAM conflicts with assigned modification",
            )
            assigned[site] = CAM_MODIFICATION
    _require(
        not sum(name != CAM_MODIFICATION for name in assigned.values()) > settings.max_variable_mods,
        "Variable modification count exceeds frozen domain",
    )
    ordered = sorted(assigned.items())
    mass = sum(RESIDUE_MASS_DA[aa] for aa in sequence) + MASS_H2O + sum(MOD_MASS[name] for _, name in ordered)
    return ";".join(name for _, name in ordered), ";".join(str(site) for site, _ in ordered), mass


@lru_cache(maxsize=1024)
def _flat_fragments(sequence: str, mods: str, sites: str, charge: int) -> pd.DataFrame:
    frame = pd.DataFrame(
        [{"sequence": sequence, "mods": mods, "mod_sites": sites, "nAA": len(sequence), "charge": charge}]
    )
    fragments = create_fragment_mz_dataframe(frame, list(FRAGMENT_TYPES))
    _, flat = flatten_fragments(
        frame, fragments, pd.DataFrame(), keep_top_k_fragments=max(1, (len(sequence) - 1) * len(FRAGMENT_TYPES))
    )
    return flat


@lru_cache(maxsize=1024)
def _fragments(sequence: str, mods: str, sites: str, charge: int = 2) -> dict[str, np.ndarray]:
    flat = _flat_fragments(sequence, mods, sites, charge)
    return {
        kind: np.sort(
            flat.loc[
                (flat["type"] == PACKAGE_FRAGMENT_TYPES[kind[0]].series_id) & (flat["charge"] == int(kind[-1])), "mz"
            ].to_numpy()
        )
        for kind in FRAGMENT_TYPES
    }


def _annotate(peaks: Iterable[float] | np.ndarray, flat: pd.DataFrame, ppm: float) -> tuple[np.ndarray, ...]:
    return annotate_spectrum(
        np.asarray(peaks, dtype=np.float64),
        flat["mz"].to_numpy(),
        flat["type"].to_numpy(),
        flat["loss_type"].to_numpy(),
        flat["charge"].to_numpy(),
        flat["number"].to_numpy(),
        flat["position"].to_numpy(),
        mass_error_ppm=ppm,
    )


def _constraints(
    observation: ScreenObservation, mods: str, sites: str, settings: ScreenSettings
) -> tuple[tuple[str, float], ...]:
    peaks = np.asarray(observation.peak_mz, dtype=np.float64)
    intensity = np.asarray(observation.peak_intensity, dtype=np.float64)
    _require(
        peaks.ndim == 1 and peaks.shape == intensity.shape and len(peaks),
        "Missing or malformed raw peak arrays",
    )
    _require(
        np.isfinite(peaks).all()
        and np.isfinite(intensity).all()
        and (not (peaks <= 0).any())
        and (not (intensity < 0).any()),
        "Nonphysical raw spectrum values",
    )
    peaks = np.sort(peaks[intensity > 0])
    flat = _flat_fragments(observation.sequence, mods, sites, observation.charge)
    types, _, charges, _, _, _ = _annotate(peaks, flat, settings.fragment_ppm)
    names = {PACKAGE_FRAGMENT_TYPES[name].series_id: name for name in ("b", "y")}
    constraints = {
        (f"{names[int(kind)]}_z{int(charge)}", float(mz))
        for kind, charge, mz in zip(types, charges, peaks, strict=True)
        if kind != UNANNOTATED_TYPE
    }
    return tuple(sorted(constraints))


def _fragment_differences(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    constraints: Iterable[tuple[str, float]], sequence: str, mods: str, sites: str, charge: int, ppm: float
) -> list[dict] | None:
    flat = _flat_fragments(sequence, mods, sites, charge)
    differences = []
    for kind in sorted({kind for kind, _ in constraints}):
        observed = np.asarray([mz for ion, mz in constraints if ion == kind], dtype=np.float64)
        subset = flat[(flat["type"] == PACKAGE_FRAGMENT_TYPES[kind[0]].series_id) & (flat["charge"] == int(kind[-1]))]
        types, _, _, numbers, _, _ = _annotate(observed, subset, ppm)
        if (types == UNANNOTATED_TYPE).any():
            return None
        theoretical = dict(zip(subset["number"], subset["mz"], strict=True))
        differences.extend(
            {"ion_type": kind, "observed_mz": float(mz), "delta_mz": float(theoretical[int(number)]) - float(mz)}
            for mz, number in zip(observed, numbers, strict=True)
        )
    return differences


def _precursor_bounds(observation: ScreenObservation, settings: ScreenSettings) -> tuple[tuple[float, float], ...]:
    _require(not observation.charge <= 0 and int(observation.charge) == observation.charge, "Invalid precursor charge")
    low, high = compute_isotope_adjusted_precursor_bounds(
        torch.tensor([[0.0, observation.charge, observation.precursor_mz]], dtype=torch.float64),
        None,
        settings.precursor_ppm,
        (settings.isotope_min, settings.isotope_max),
        "ppm",
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    return tuple(zip(low[0].tolist(), high[0].tolist(), strict=True))


def _source_seeds(observation: ScreenObservation, mods: str, sites: str) -> tuple[str, ...]:
    assigned = dict(zip((int(x) for x in sites.split(";")), mods.split(";"), strict=True)) if mods else {}
    representatives = {"": ""}
    for index, aa in enumerate(observation.sequence, 1):
        alternatives = {aa}
        if assigned.get(index) == CAM_MODIFICATION:
            alternatives.update(generate_modified_mass_equivalent_variants(f"[{assigned[index]}]"))
        following = {}
        for prefix in representatives.values():
            for suffix in sorted(alternatives):
                sequence = normalize_peptide_sequence(prefix + suffix)
                key = _rewrite_signature(sequence)
                previous = following.get(key)
                if previous is None or sequence < previous:
                    following[key] = sequence
        representatives = following
    return tuple(sorted(representatives.values()))


@lru_cache(maxsize=1)
def _engine() -> CompositionReachability:
    return CompositionReachability(allow_deamidation=False)


def _rewrite_signature(sequence: str) -> tuple[str, ...]:
    return tuple("".join(sorted(part)) for part in re.split("([OU])", normalize_peptide_sequence(sequence)))


def _rewrite_compare(source: str, target: str, *, deadline: float | None) -> ReachabilityResult:
    # The package has no rule containing U/O. They separate independently
    # rewritable canonical blocks; treating them as freely permutable is unsound.
    source_parts, target_parts = re.split("([OU])", source), re.split("([OU])", target)
    if source_parts[1::2] != target_parts[1::2]:
        return ReachabilityResult("complete_no_hit", 0, reason="inert_residues_differ")
    visited, rules = 0, []
    for left, right in zip(source_parts[::2], target_parts[::2], strict=True):
        if not left or not right:
            if left != right:
                return ReachabilityResult("complete_no_hit", visited, reason="empty_canonical_block")
            continue
        decision = _engine().compare(left, right, deadline=deadline)
        visited += decision.visited_states
        if decision.status != "complete_hit":
            return ReachabilityResult(decision.status, visited, reason=decision.reason)
        rules.extend(decision.rules)
    return ReachabilityResult("complete_hit", visited, tuple(rules))


@lru_cache(maxsize=65536)
def _nominal_sequence_mass(sequence: str) -> int:
    return sum(round(RESIDUE_MASS_DA[aa]) for aa in sequence)


def _fragment_constraint_arrays(constraints: Iterable[tuple[str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    columns = np.asarray(sorted({FRAGMENT_TYPES.index(kind) for kind, _ in constraints}), dtype=np.int64)
    groups = [[mz for kind, mz in constraints if kind == FRAGMENT_TYPES[column]] for column in columns]
    observed = np.asarray([mz for group in groups for mz in group], dtype=np.float64)
    offsets = np.asarray([0, *itertools.accumulate(len(group) for group in groups)], dtype=np.int64)
    return observed, columns, offsets


def _verified_forms(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    forms: Iterable[ReferenceForm],
    observation: ScreenObservation,
    settings: ScreenSettings,
    bounds: Iterable[tuple[float, float]],
    constraints: Iterable[tuple[str, float]],
    coverage: dict,
    deadline: float | None,
    nominal_masses: set[int] | None,
) -> Iterator[tuple[ReferenceForm, str, str, float, float, list[int]]]:
    iterator = iter(forms)
    observed, columns, offsets = _fragment_constraint_arrays(constraints)
    while batch := list(itertools.islice(iterator, 1024)):
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
        coverage["forms_examined"] += len(batch)
        candidates, unique = [], {}
        for form in batch:
            mods, sites, mass = _chemistry(
                form.sequence, form.mods, form.mod_sites, settings, protein_nterm=form.protein_nterm
            )
            if not settings.min_length <= len(form.sequence) <= settings.max_length:
                continue
            mz = mass / observation.charge + MASS_PROTON
            isotopes = [settings.isotope_min + i for i, (low, high) in enumerate(bounds) if low <= mz <= high]
            if not isotopes:
                continue
            coverage["forms_compatible_precursor"] += 1
            if nominal_masses is not None and _nominal_sequence_mass(form.sequence) not in nominal_masses:
                continue
            coverage["forms_compatible_nominal"] += 1
            key = (form.sequence, mods, sites)
            ordinal = unique.setdefault(key, len(unique))
            candidates.append((ordinal, form, mods, sites, mass, mz, isotopes))
        if not candidates:
            continue
        frame = pd.DataFrame(
            [
                {
                    "sequence": sequence,
                    "mods": mods,
                    "mod_sites": sites,
                    "charge": observation.charge,
                    "nAA": len(sequence),
                    "query_ordinal": ordinal,
                }
                for (sequence, mods, sites), ordinal in unique.items()
            ]
        )
        frame.sort_values("nAA", inplace=True, ignore_index=True)
        matrix = create_fragment_mz_dataframe(frame, list(FRAGMENT_TYPES))
        _require(
            set(frame.query_ordinal) == set(range(len(unique))),
            "Package fragment batching lost alternative ownership",
        )
        compatible = compatible_fragment_candidates(
            matrix.to_numpy(),
            frame.frag_start_idx.to_numpy(dtype=np.int64),
            frame.frag_stop_idx.to_numpy(dtype=np.int64),
            observed,
            columns,
            offsets,
            settings.fragment_ppm,
        )
        admitted = set(frame.loc[compatible, "query_ordinal"])
        for ordinal, form, mods, sites, mass, mz, isotopes in candidates:
            if ordinal in admitted:
                yield form, mods, sites, mass, mz, isotopes


def _validate_observation_ownership(observation: ScreenObservation) -> None:
    _require(
        observation.observation_id and observation.fold and observation.run and (not observation.scan < 0),
        "Missing observation ownership",
    )
    _require(not observation.charge < 1, "Nonpositive native precursor charge")


def screen_pairwise(
    observation: ScreenObservation,
    forms: Iterable[ReferenceForm],
    settings: ScreenSettings = ScreenSettings(),
    *,
    deadline: float | None = None,
) -> dict:
    """Find matching reference peptides connected by allowed amino-acid replacements.

    Each alternative must fit the measured precursor mass and explain the measured
    b/y peaks supporting the identified peptide. This function also requires a chain
    of the package's allowed amino-acid replacements between their sequences.

    Parameters
    ----------
    observation : ScreenObservation
        Identified peptide and its measured spectrum.
    forms : iterable of ReferenceForm
        Reference peptides and modifications to compare.
    settings : ScreenSettings
        Allowed modifications and mass tolerances.
    deadline : float or None
        Time limit expressed using ``time.monotonic()``; None allows all comparisons.

    Returns
    -------
    dict
        Matching reference peptides, protein locations and search completion state.
    """
    result = {
        "observation_id": observation.observation_id,
        "fold": observation.fold,
        "run": observation.run,
        "scan": observation.scan,
        "status": "invalid",
        "witnesses": [],
        "reason": "",
        "coverage": {
            "forms_examined": 0,
            "forms_compatible_precursor": 0,
            "graph_states": 0,
            "forms_compatible_nominal": 0,
            "fragment_constraints": 0,
            "domain_exhausted": False,
        },
    }
    coverage = result["coverage"]
    try:
        _validate_observation_ownership(observation)
        mods, sites, source_mass = _chemistry(
            observation.sequence,
            observation.mods,
            observation.mod_sites,
            settings,
            protein_nterm=observation.protein_nterm,
        )
        bounds = _precursor_bounds(observation, settings)
        constraints = _constraints(observation, mods, sites, settings)
        coverage["fragment_constraints"] = len(constraints)
        if not constraints:
            result.update(status="incomplete", reason="no_observed_source_fragments")
            return result
        seeds = _source_seeds(observation, mods, sites)
        nominal_masses = {_nominal_sequence_mass(seed) for seed in seeds}
        decisions = {}
        incomplete = False
        for form, target_mods, target_sites, target_mass, target_mz, isotopes in _verified_forms(
            forms, observation, settings, bounds, constraints, coverage, deadline, nominal_masses
        ):
            deltas = _fragment_differences(
                constraints, form.sequence, target_mods, target_sites, observation.charge, settings.fragment_ppm
            )
            _require(deltas is not None, "Native/scalar package fragment verification disagrees", error=RuntimeError)
            target = normalize_peptide_sequence(form.sequence)
            key = _rewrite_signature(target)
            if key not in decisions:
                alternatives = []
                for seed in seeds:
                    decision = _rewrite_compare(seed, target, deadline=deadline)
                    coverage["graph_states"] += decision.visited_states
                    alternatives.append((seed, decision))
                    if decision.status == "complete_hit":
                        break
                decisions[key] = alternatives
            alternatives = decisions[key]
            selected = next(((seed, d) for seed, d in alternatives if d.status == "complete_hit"), None)
            if selected is None:
                incomplete |= any(d.status == "incomplete" for _, d in alternatives)
                continue
            seed, decision = selected
            result["witnesses"].append(
                {
                    "reference_id": form.reference_id,
                    "start0": form.start0,
                    "end0": form.end0 if form.end0 is not None else form.start0 + len(form.sequence),
                    "literal_sequence": form.sequence,
                    "normalized_sequence": target,
                    "mods": target_mods,
                    "mod_sites": target_sites,
                    "mode": "exact"
                    if form.sequence == observation.sequence and (mods, sites) == (target_mods, target_sites)
                    else "package_composed_spectrum_compatible",
                    "source_seed": seed,
                    "rewrite_rules": decision.rules,
                    "neutral_mass_difference_da": target_mass - source_mass,
                    "isotope_errors": isotopes,
                    "precursor_delta_mz": target_mz - observation.precursor_mz,
                    "fragment_differences": deltas,
                }
            )
        coverage["domain_exhausted"] = not incomplete
        result["witnesses"] = sorted(
            result["witnesses"], key=lambda x: (x["reference_id"], x["start0"], x["end0"], x["mods"], x["mod_sites"])
        )
        result["status"] = "incomplete" if incomplete else "complete_hit" if result["witnesses"] else "complete_no_hit"
        result["reason"] = "rewrite_deadline" if incomplete else ""
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        result.update(status="invalid", reason=str(error))
    except (MemoryError, OSError) as error:
        result.update(status="incomplete", reason=f"resource_or_input_failure: {error}")
    return result


def chemical_candidates(
    observation: ScreenObservation,
    forms: Iterable[ReferenceForm],
    settings: ScreenSettings = ScreenSettings(),
    *,
    deadline: float | None = None,
) -> tuple[list[tuple[ReferenceForm, dict]], dict]:
    """Find reference peptides with matching precursor and fragment masses.

    All supplied peptides are compared with their specified modifications. Matching
    requires every measured peak assigned to the identified peptide's b/y fragments
    to match the alternative with the same ion type and charge. No limit on sequence
    substitutions is applied.

    Parameters
    ----------
    observation : ScreenObservation
        Identified peptide and its measured spectrum.
    forms : iterable of ReferenceForm
        Reference peptides and modifications to compare.
    settings : ScreenSettings
        Allowed modifications and mass tolerances.
    deadline : float or None
        Time limit expressed using ``time.monotonic()``; None allows all comparisons.

    Returns
    -------
    matches : list of tuple[ReferenceForm, dict]
        Matching peptides with their protein locations and mass differences.
    coverage : dict
        Comparison counts, whether the search finished and any interruption reason.
    """
    mods, sites, source_mass = _chemistry(
        observation.sequence,
        observation.mods,
        observation.mod_sites,
        settings,
        protein_nterm=observation.protein_nterm,
    )
    constraints = _constraints(observation, mods, sites, settings)
    _require(bool(constraints), "no_observed_source_fragments")
    coverage: dict = {
        "forms_examined": 0,
        "forms_compatible_precursor": 0,
        "forms_compatible_nominal": 0,
        "fragment_constraints": len(constraints),
        "domain_exhausted": False,
    }
    matches = []
    try:
        for form, target_mods, target_sites, target_mass, target_mz, isotopes in _verified_forms(
            forms,
            observation,
            settings,
            _precursor_bounds(observation, settings),
            constraints,
            coverage,
            deadline,
            None,
        ):
            differences = _fragment_differences(
                constraints,
                form.sequence,
                target_mods,
                target_sites,
                observation.charge,
                settings.fragment_ppm,
            )
            _require(
                differences is not None, "Package batched/scalar fragment verification disagrees", error=RuntimeError
            )
            matches.append(
                (
                    form,
                    {
                        "reference_id": form.reference_id,
                        "start0": form.start0,
                        "end0": form.end0 if form.end0 is not None else form.start0 + len(form.sequence),
                        "literal_sequence": form.sequence,
                        "normalized_sequence": normalize_peptide_sequence(form.sequence),
                        "mods": target_mods,
                        "mod_sites": target_sites,
                        "mode": "frozen_chemistry_spectrum_compatible",
                        "neutral_mass_difference_da": target_mass - source_mass,
                        "isotope_errors": isotopes,
                        "precursor_delta_mz": target_mz - observation.precursor_mz,
                        "fragment_differences": differences,
                    },
                )
            )
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
        coverage["domain_exhausted"] = True
    except (ValueError, TypeError, KeyError, OverflowError, MemoryError, OSError) as error:
        coverage["failure_reason"] = f"chemical_domain_interrupted: {error}"
    return matches, coverage


def screen_complete_pairwise(
    observation: ScreenObservation,
    forms: Iterable[ReferenceForm],
    settings: ScreenSettings = ScreenSettings(),
    *,
    deadline: float | None = None,
) -> dict:
    """Compare all supplied modified reference peptides with one measured spectrum.

    Matching uses precursor and observed fragment masses. A separate result records
    which matches can also be reached by the package's allowed amino-acid replacements.

    Parameters
    ----------
    observation : ScreenObservation
        Identified peptide and its measured spectrum.
    forms : iterable of ReferenceForm
        Reference peptides and modifications to compare.
    settings : ScreenSettings
        Allowed modifications and mass tolerances.
    deadline : float or None
        Time limit expressed using ``time.monotonic()``; None allows all comparisons.

    Returns
    -------
    dict
        Matching reference peptides and search completion state. ``package_status``,
        ``package_witnesses`` and ``package_coverage`` describe the separate
        amino-acid-replacement check. Matches already found are retained if later
        comparisons are interrupted.
    """
    matches = []
    chemical_coverage = {"domain_exhausted": False}
    attempted = False

    def compatible_forms() -> Iterator[ReferenceForm]:
        nonlocal matches, chemical_coverage, attempted
        attempted = True
        matches, chemical_coverage = chemical_candidates(observation, forms, settings, deadline=deadline)
        yield from (form for form, _ in matches)

    result = screen_pairwise(observation, compatible_forms(), settings, deadline=deadline)
    package_status = result["status"]
    package_witnesses = result["witnesses"]
    package_coverage = result["coverage"]
    result.update(
        package_status=package_status,
        package_witnesses=package_witnesses,
        package_coverage=package_coverage,
        chemical_domain_exhausted=chemical_coverage["domain_exhausted"],
    )
    if not attempted:
        return result

    def key(witness: dict) -> tuple[str, int, int, str, str]:
        return (
            witness["reference_id"],
            witness["start0"],
            witness["end0"],
            witness["mods"],
            witness["mod_sites"],
        )

    package_by_key = {key(witness): witness for witness in package_witnesses}
    witnesses = []
    for _, witness in matches:
        matching = package_by_key.get(key(witness))
        if matching is not None:
            combined = witness | matching | {"package_reachable": True}
        else:
            combined = witness | {"package_reachable": False if package_status.startswith("complete") else None}
        witnesses.append(combined)
    result["witnesses"] = sorted(witnesses, key=key)
    result["coverage"] = chemical_coverage | {
        "domain_exhausted": chemical_coverage["domain_exhausted"] and package_coverage["domain_exhausted"],
        "graph_states": package_coverage["graph_states"],
        "reference_domain": "full_frozen_chemistry_with_separate_backbone_rewrite_evidence",
    }
    if package_status == "invalid":
        return result
    if not result["coverage"]["domain_exhausted"]:
        result.update(status="incomplete", reason=chemical_coverage.get("failure_reason", result["reason"]))
    else:
        result.update(status="complete_hit" if witnesses else "complete_no_hit", reason="")
    return result


def observation_from_evidence(record: dict, fold: str, raw_spectrum: dict) -> ScreenObservation:
    """Combine a peptide identification with its original spectrum's peaks.

    Parameters
    ----------
    record : dict
        Identified sequence, modifications, charge, run and scan.
    fold : str
        Discovery/held-out split containing this identification.
    raw_spectrum : dict
        Measured peak masses and intensities for the same scan.

    Returns
    -------
    ScreenObservation
        Identification and measured spectrum to compare with reference peptides.
    """
    return ScreenObservation(
        str(record["observation_id"] if "observation_id" in record else record["spectrum"]),
        fold,
        record["sample"],
        int(record["native_scan"]),
        record["sequence"],
        record["mods"],
        record["mod_sites"],
        float(
            record["precursor_mz"]
            if "precursor_mz" in record
            else record["observed_neutral_mass"] / record["charge"] + MASS_PROTON
        ),
        int(record["charge"]),
        raw_spectrum["peak_mz"],
        raw_spectrum["peak_intensity"],
        bool(record.get("protein_nterm", False)),
    )


def enumerate_reference_forms(
    reference_id: str,
    sequence: str,
    *,
    start0: int = 0,
    protein_nterm: bool = False,
    settings: ScreenSettings = ScreenSettings(),
) -> Iterator[ReferenceForm]:
    """Add every allowed modification placement to a reference peptide.

    Methionine oxidation and protein-N-terminal acetylation are combined up to the
    configured modification limit. Fixed cysteine carbamidomethylation is added
    when the peptide mass and fragments are calculated.

    Parameters
    ----------
    reference_id : str
        Reference protein identifier.
    sequence : str
        Peptide sequence from that protein.
    start0 : int
        Zero-based position of the first peptide residue in the protein.
    protein_nterm : bool
        Whether this location allows protein-N-terminal acetylation.
    settings : ScreenSettings
        Maximum number of variable modifications.

    Yields
    ------
    ReferenceForm
        Reference peptide with one allowed choice of modifications.
    """
    methionines = [i for i, aa in enumerate(sequence, 1) if aa == "M"]
    for acetyl in range(int(protein_nterm and settings.protein_nterm_acetyl) + 1):
        for count in range(settings.max_variable_mods - acetyl + 1):
            for oxidized in itertools.combinations(methionines, count):
                assigned = [(i, OXIDATION_MODIFICATION) for i in oxidized] + (
                    [(0, ACETYLATION_MODIFICATION)] if acetyl else []
                )
                assigned.sort()
                yield ReferenceForm(
                    reference_id,
                    sequence,
                    ";".join(name for _, name in assigned),
                    ";".join(str(site) for site, _ in assigned),
                    start0,
                    start0 + len(sequence),
                    protein_nterm,
                )


def form_neutral_mass(form: ReferenceForm, settings: ScreenSettings = ScreenSettings()) -> float:
    """Calculate a modified reference peptide's neutral mass in daltons.

    Parameters
    ----------
    form : ReferenceForm
        Reference peptide and its modification placements.
    settings : ScreenSettings
        Allowed modifications.

    Returns
    -------
    float
        Peptide mass including water and all fixed and variable modifications.
    """
    return _chemistry(form.sequence, form.mods, form.mod_sites, settings, protein_nterm=form.protein_nterm)[2]


def precursor_neutral_windows(
    observation: ScreenObservation, settings: ScreenSettings = ScreenSettings()
) -> tuple[tuple[float, float], ...]:
    """Calculate reference peptide mass ranges for a measured precursor.

    Parameters
    ----------
    observation : ScreenObservation
        Measured precursor m/z and charge.
    settings : ScreenSettings
        Precursor mass tolerance and allowed isotope offsets.

    Returns
    -------
    tuple of tuple[float, float]
        Inclusive lower and upper neutral-mass bounds in daltons, rounded outwards
        to retain matches at floating-point boundaries.
    """
    return tuple(
        (
            float(np.nextafter((low - MASS_PROTON) * observation.charge, -np.inf)),
            float(np.nextafter((high - MASS_PROTON) * observation.charge, np.inf)),
        )
        for low, high in _precursor_bounds(observation, settings)
    )


def digest_intervals(sequence: str, settings: ScreenSettings = ScreenSettings()) -> set[tuple[int, str]]:
    """Cut one protein into peptides with the configured enzyme and limits.

    Peptides starting after an initial methionine are included, so the result
    covers searches with and without initiator-methionine removal.

    Parameters
    ----------
    sequence : str
        Protein sequence.
    settings : ScreenSettings
        Enzyme, peptide lengths and missed cleavages.

    Returns
    -------
    set of tuple[int, str]
        Zero-based start positions and peptide sequences.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.reinjection_screen import ScreenSettings, digest_intervals
    >>> sorted(digest_intervals("MPEPTLDEKAAAAAAAR", ScreenSettings(missed_cleavages=0)))
    [(0, 'MPEPTLDEK'), (1, 'PEPTLDEK'), (9, 'AAAAAAAR')]
    """
    rule = parser.psims_rules[settings.enzyme_rule]
    limits = {
        "missed_cleavages": settings.missed_cleavages,
        "min_length": settings.min_length,
        "max_length": settings.max_length,
    }
    intervals = set(parser.icleave(sequence, rule, **limits))
    if sequence.startswith("M"):
        intervals.update(
            (start + 1, peptide) for start, peptide in parser.icleave(sequence[1:], rule, **limits) if start == 0
        )
    return intervals


def build_reference_index(
    fasta_paths: Iterable[Path],
    index_path: Path,
    settings: ScreenSettings = ScreenSettings(),
    *,
    memory_bytes: int = 256 * 1024**2,
) -> dict:
    """Cut reference proteins into peptides and write their masses and locations.

    The configured enzyme, peptide lengths and missed cleavages select the peptides.
    Removal of an initial methionine is included. Peptides outside the search engine's
    mass limits are retained; modified masses are compared with measured precursors
    later.

    Parameters
    ----------
    fasta_paths : iterable of Path
        Reference protein FASTAs to process.
    index_path : Path
        Output JSON listing the peptide files.
    settings : ScreenSettings
        Enzyme, peptide lengths, missed cleavages and allowed modifications.
    memory_bytes : int
        Memory budget for grouping and sorting peptide files.

    Returns
    -------
    dict
        Settings, protein/peptide-location counts and paths to the peptide files.
    """
    index_path = Path(index_path)
    fasta_paths = tuple(Path(path) for path in fasta_paths)
    inputs = [str(path.resolve()) for path in fasta_paths]
    metadata = {}

    def rows() -> Iterator[dict]:
        proteins = occurrences = 0
        excluded_intervals = nonstandard_proteins = 0
        unsupported_residues = set()
        for source, path in enumerate(fasta_paths):
            with fasta.read(str(path)) as records:
                for description, sequence in records:
                    proteins += 1
                    unsupported = set(sequence) - set(RESIDUE_MASS_DA)
                    unsupported_residues.update(unsupported)
                    nonstandard_proteins += bool(unsupported)
                    for start, peptide in sorted(digest_intervals(sequence, settings)):
                        if set(peptide) - set(RESIDUE_MASS_DA):
                            excluded_intervals += 1
                            continue
                        mass = _chemistry(peptide, "", "", settings, protein_nterm=False)[2]
                        yield dict(
                            zip(
                                reference_files.STAGED_SCHEMA.names,
                                (
                                    peptide,
                                    mass,
                                    f"{source}:{description.split()[0]}",
                                    start,
                                    start + len(peptide),
                                    bool(start == 0 or (start == 1 and sequence.startswith("M"))),
                                ),
                                strict=True,
                            )
                        )
                        occurrences += 1
        metadata.update(
            {
                "inputs": inputs,
                "settings": asdict(settings),
                "proteins": proteins,
                "occurrences": occurrences,
                "status": "complete",
                "declared_alphabet": "".join(sorted(RESIDUE_MASS_DA)),
                "nonstandard_proteins": nonstandard_proteins,
                "excluded_nonstandard_intervals": excluded_intervals,
                "unsupported_reference_residues": sorted(unsupported_residues),
            }
        )

    return reference_files.build_reference(
        rows(),
        index_path,
        metadata,
        memory_bytes=memory_bytes,
    )


def _fragment_filtered_routes(
    routes: dict,
    observation: ScreenObservation,
    settings: ScreenSettings,
    constraints: Iterable[tuple[str, float]],
    deadline: float | None,
) -> Iterator[tuple]:
    observed, columns, offsets = _fragment_constraint_arrays(constraints)
    iterator = iter(routes)
    while batch := list(itertools.islice(iterator, 1024)):
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
        records = []
        for ordinal, (_, sequence, acetyl, mods, sites) in enumerate(batch):
            canonical_mods, canonical_sites, _ = _chemistry(
                sequence,
                mods,
                sites,
                settings,
                protein_nterm=bool(acetyl),
            )
            records.append(
                {
                    "sequence": sequence,
                    "mods": canonical_mods,
                    "mod_sites": canonical_sites,
                    "charge": observation.charge,
                    "nAA": len(sequence),
                    "query_ordinal": ordinal,
                }
            )
        frame = pd.DataFrame(records).sort_values("nAA", ignore_index=True)
        matrix = create_fragment_mz_dataframe(frame, list(FRAGMENT_TYPES))
        _require(
            set(frame.query_ordinal) == set(range(len(batch))),
            "Package fragment prefilter lost indexed form ownership",
        )
        compatible = compatible_fragment_candidates(
            matrix.to_numpy(),
            frame.frag_start_idx.to_numpy(dtype=np.int64),
            frame.frag_stop_idx.to_numpy(dtype=np.int64),
            observed,
            columns,
            offsets,
            settings.fragment_ppm,
        )
        admitted = set(frame.loc[compatible, "query_ordinal"])
        for ordinal, route in enumerate(batch):
            if ordinal in admitted:
                yield route


def _indexed_routes(
    reference: reference_files.ReferenceFile, observation: ScreenObservation, settings: ScreenSettings
) -> Iterator[tuple]:
    routes = {}
    for neutral_low, neutral_high in precursor_neutral_windows(observation, settings):
        for acetyl in (0, 1):
            for oxidations in range(settings.max_variable_mods - acetyl + 1):
                delta = acetyl * MOD_MASS[ACETYLATION_MODIFICATION] + oxidations * MOD_MASS[OXIDATION_MODIFICATION]
                rows = reference.mass_rows(
                    float(np.nextafter(neutral_low - delta, -np.inf)),
                    float(np.nextafter(neutral_high - delta, np.inf)),
                )
                for _, peptide_id, _, _ in rows:
                    routes.setdefault(peptide_id, set()).add((acetyl, oxidations))
    for identifiers in itertools.batched(sorted(routes), 512, strict=False):
        rows = reference.peptide_rows(identifiers)
        for peptide_id, sequence in rows:
            methionines = [i for i, aa in enumerate(sequence, 1) if aa == "M"]
            for acetyl, oxidations in sorted(routes[peptide_id]):
                for oxidized in itertools.combinations(methionines, oxidations):
                    assignments = [(i, OXIDATION_MODIFICATION) for i in oxidized] + (
                        [(0, ACETYLATION_MODIFICATION)] if acetyl else []
                    )
                    assignments.sort()
                    mods = ";".join(name for _, name in assignments)
                    sites = ";".join(str(site) for site, _ in assignments)
                    yield peptide_id, sequence, acetyl, mods, sites


def _indexed_forms(
    reference: reference_files.ReferenceFile,
    observation: ScreenObservation,
    settings: ScreenSettings,
    fragment_constraints: Iterable[tuple[str, float]] | None,
    deadline: float | None,
) -> Iterator[ReferenceForm]:
    routes = _indexed_routes(reference, observation, settings)
    if fragment_constraints is not None:
        routes = _fragment_filtered_routes(routes, observation, settings, fragment_constraints, deadline)
    for peptide_id, sequence, acetyl, mods, sites in routes:
        for reference_id, start, end, terminal in reference.occurrences(peptide_id):
            if not acetyl or terminal:
                yield ReferenceForm(reference_id, sequence, mods, sites, start, end, bool(terminal))


class ReferenceIndex:
    """Keep reference peptide files open while spectra are compared.

    The input JSON lists peptide masses and protein locations, either in one set
    of files or split across several files. Use a ``with`` block to close all readers
    when the comparisons finish.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.metadata = json.loads(self.path.read_text())
        self.partitions = []
        self.stack = ExitStack()

    def _entries(self) -> list[Path]:
        if "partitions" in self.metadata:
            return [Path(part["index"]) for part in self.metadata["partitions"]]
        return [self.path]

    def __enter__(self) -> Self:
        _require(not self.partitions, "Reference index context is already open")
        try:
            entries = self._entries()
            for path in entries:
                self.partitions.append(self.stack.enter_context(closing(reference_files.ReferenceFile(path))))
        except BaseException:
            self.stack.close()
            self.partitions.clear()
            raise
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.stack.close()
        self.partitions.clear()

    def forms(
        self,
        observation: ScreenObservation,
        settings: ScreenSettings,
        *,
        fragment_constraints: Iterable[tuple[str, float]] | None = None,
        deadline: float | None = None,
    ) -> Iterator[ReferenceForm]:
        """Find modified reference peptides near one measured precursor mass.

        Parameters
        ----------
        observation : ScreenObservation
            Identified peptide and its measured spectrum.
        settings : ScreenSettings
            Allowed modifications and mass tolerances.
        fragment_constraints : iterable of tuple[str, float] or None
            Measured fragment ion types and m/z values. When supplied, alternatives
            must explain these peaks before their protein locations are loaded.
        deadline : float or None
            Time limit expressed using ``time.monotonic()``; None allows all comparisons.

        Yields
        ------
        ReferenceForm
            Matching peptide and modifications at each location in the reference.
        """
        _require(
            self.partitions,
            "Reference index is closed",
        )
        for reference in self.partitions:
            _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)
            yield from _indexed_forms(reference, observation, settings, fragment_constraints, deadline)
        _require(deadline is None or not time.monotonic() >= deadline, "screen_deadline", error=TimeoutError)

    def screen(
        self,
        observation: ScreenObservation,
        settings: ScreenSettings = ScreenSettings(),
        *,
        deadline: float | None = None,
        full_chemistry: bool = False,
    ) -> dict:
        """Check one measured spectrum for matching reference peptides.

        Parameters
        ----------
        observation : ScreenObservation
            Identified peptide and its measured spectrum.
        settings : ScreenSettings
            Allowed modifications and mass tolerances.
        deadline : float or None
            Time limit expressed using ``time.monotonic()``; None allows all comparisons.
        full_chemistry : bool
            True compares all modified reference peptides near the precursor mass.
            False additionally requires a chain of allowed amino-acid replacements
            connecting each reference sequence to the identified sequence.

        Returns
        -------
        dict
            Matching reference peptides, protein locations and search completion state.
        """
        _require(
            self.partitions,
            "Reference index is closed",
        )

        def compatible_forms() -> Iterator[ReferenceForm]:
            mods, sites, _ = _chemistry(
                observation.sequence,
                observation.mods,
                observation.mod_sites,
                settings,
                protein_nterm=observation.protein_nterm,
            )
            constraints = _constraints(observation, mods, sites, settings)
            yield from self.forms(observation, settings, fragment_constraints=constraints, deadline=deadline)

        compare = screen_complete_pairwise if full_chemistry else screen_pairwise
        result = compare(observation, compatible_forms(), settings, deadline=deadline)
        result["coverage"].update(
            reference_proteins=self.metadata["proteins"],
            reference_occurrences=self.metadata["occurrences"],
            reference_partitions=len(self.partitions),
        )
        return result
