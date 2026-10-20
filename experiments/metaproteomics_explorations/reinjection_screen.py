"""Observation-owned, depth-free reference and pairwise reinjection screening."""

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
from alphabase.constants import atom
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_MASS
from alphabase.peptide import fragment
from alphabase.peptide.fragment import FRAGMENT_TYPES as PACKAGE_FRAGMENT_TYPES
from alphabase.peptide.fragment import UNANNOTATED_TYPE, create_fragment_mz_dataframe, flatten_fragments
from alphabase.spectral_library.annotate import annotate_spectrum
from pyteomics import fasta, parser

from alphanovo.utils import mass_equivalent
from alphanovo.utils.composition_reachability import CompositionReachability, ReachabilityResult
from alphanovo.utils.fragment_constraint_batch import compatible_fragment_rows
from alphanovo.utils.mass_equivalent import AA_MASS, CAM_MODIFICATION, generate_modified_mass_equivalent_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.window_scoring import compute_isotope_adjusted_precursor_bounds
from experiments.metaproteomics_explorations import reference_files
from experiments.metaproteomics_explorations.validation import require as _require

OXIDATION = "Oxidation@M"
ACETYL = "Acetyl@Protein_N-term"
FRAGMENT_TYPES = ("b_z1", "b_z2", "y_z1", "y_z2")
PHYSICAL_AA_MASS = AA_MASS | {aa: float(mass) for aa, mass in zip("OU", aa_constants.calc_AA_masses("OU"), strict=True)}


@dataclass(frozen=True)
class ScreenSettings:
    """Frozen chemical and spectrum constraints, independent of observations.

    Notes
    -----
    ``min_charge`` and ``max_charge`` are the frozen MSFragger guessing range
    for missing charges. With ``override_charge=false``, known positive native
    charges are retained even outside that range.

    ``min_mass`` and ``max_mass`` bound the native engine's bare-residue
    digestion accumulator, before water, fixed or variable modifications.
    They are not a final modified-neutral-mass filter.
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
    enzyme_rule: str = "Trypsin/P"
    min_charge: int = 1
    max_charge: int = 4


@dataclass(frozen=True)
class ScreenObservation:
    """One physical spectrum and its independently owned source hypothesis."""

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
    """One alternative peptidoform at one zero-based half-open occurrence."""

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
    _require(sequence and (not set(sequence) - set(PHYSICAL_AA_MASS)), "Unsupported residue alphabet")
    names = mods.split(";") if mods else []
    positions = [int(x) for x in sites.split(";")] if sites else []
    _require(
        len(names) == len(positions) and len(set(positions)) == len(positions),
        "Modification localization is missing or duplicated",
    )
    assigned = {}
    for assigned_name, site in zip(names, positions, strict=True):
        name = ACETYL if assigned_name == "Acetyl@Any_N-term" and protein_nterm else assigned_name
        valid = (
            (name == CAM_MODIFICATION and 1 <= site <= len(sequence) and sequence[site - 1] == "C")
            or (name == OXIDATION and 1 <= site <= len(sequence) and sequence[site - 1] == "M")
            or (name == ACETYL and site == 0 and protein_nterm)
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
    mass = sum(PHYSICAL_AA_MASS[aa] for aa in sequence) + MASS_H2O + sum(MOD_MASS[name] for _, name in ordered)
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
    return sum(round(PHYSICAL_AA_MASS[aa]) for aa in sequence)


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
        compatible = compatible_fragment_rows(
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
    """Verify every supplied alternative, keeping partial coverage explicit.

    Parameters
    ----------
    observation : ScreenObservation
        Raw peaks and source form owned by this observation only.
    forms : iterable of ReferenceForm
        Exhaustive caller-declared comparison domain; no sequence clustering.
    settings : ScreenSettings
        Shared frozen spectrum and chemistry constraints.
    deadline : float | None
        Absolute monotonic deadline. A stopped comparison remains incomplete.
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
    """Verify the full frozen-chemistry domain independently of backbone rewrites.

    Parameters
    ----------
    observation : ScreenObservation
        Source hypothesis and raw peaks belonging to one physical observation.
    forms : iterable of ReferenceForm
        Complete caller-declared reference peptidoform domain.
    settings : ScreenSettings
        Frozen precursor, fragment and chemical constraints.
    deadline : float | None
        Absolute monotonic deadline; interrupted coverage remains incomplete.

    Returns
    -------
    matches : list of tuple[ReferenceForm, dict]
        Verified forms and every physical occurrence witness.
    coverage : dict
        Enumeration counters, completion state and any interruption reason.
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
    """Assess reference explanations using full chemistry and separate rewrite evidence.

    Parameters
    ----------
    observation : ScreenObservation
        Independently owned source form and measured spectrum.
    forms : iterable of ReferenceForm
        Exhaustive caller-declared comparison domain.
    settings : ScreenSettings
        Frozen chemical, precursor and fragment constraints.
    deadline : float | None
        Absolute monotonic deadline; never converts unfinished work to absence.

    Returns
    -------
    dict
        Observation identity, status, full-chemistry witnesses and coverage.
        ``package_status``, ``package_witnesses`` and ``package_coverage``
        retain backbone-rewrite decisions separately. Known positive witnesses
        survive incomplete enumeration.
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
    """Join existing accepted evidence to its independently retrieved raw peaks."""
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
    """Yield every frozen chemical form of a concrete full-length alternative."""
    methionines = [i for i, aa in enumerate(sequence, 1) if aa == "M"]
    for acetyl in range(int(protein_nterm) + 1):
        for count in range(settings.max_variable_mods - acetyl + 1):
            for oxidized in itertools.combinations(methionines, count):
                assigned = [(i, OXIDATION) for i in oxidized] + ([(0, ACETYL)] if acetyl else [])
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
    """Return a validated form's package-derived neutral mass in daltons."""
    return _chemistry(form.sequence, form.mods, form.mod_sites, settings, protein_nterm=form.protein_nterm)[2]


def precursor_neutral_windows(
    observation: ScreenObservation, settings: ScreenSettings = ScreenSettings()
) -> tuple[tuple[float, float], ...]:
    """Return outward-rounded inclusive neutral-mass prefilter windows."""
    return tuple(
        (
            float(np.nextafter((low - MASS_PROTON) * observation.charge, -np.inf)),
            float(np.nextafter((high - MASS_PROTON) * observation.charge, np.inf)),
        )
        for low, high in _precursor_bounds(observation, settings)
    )


def validate_native_digest(definition: dict, settings: ScreenSettings) -> None:
    """Validate the engine-generated digestion predicate used by an index.

    Parameters
    ----------
    definition : dict
        Native residue masses and arithmetic exported from the bound engine.
    settings : ScreenSettings
        Frozen digestion limits.
    """
    _require(
        definition["status"] == "complete"
        and definition["arithmetic"] == "sequential_float64_sum_of_native_float32_residue_masses"
        and (definition["lower_inclusive"] is False)
        and (definition["upper_inclusive"] is True)
        and (definition["includes_fixed_modifications"] is False)
        and (definition["includes_water"] is False)
        and (definition["includes_variable_modifications"] is False)
        and (definition["mass_lower"] == settings.min_mass)
        and (definition["mass_upper"] == settings.max_mass)
        and (not settings.min_mass >= settings.max_mass)
        and (set(definition["residue_masses"]) == set(PHYSICAL_AA_MASS))
        and definition["origin"],
        "Incomplete or incompatible native digestion definition",
    )
    _require(
        not any(
            not np.isfinite(value) or value <= 0 or float(np.float32(value)) != value
            for value in definition["residue_masses"].values()
        ),
        "Native digestion masses must be exact positive float32 values",
    )


def native_digest_eligible(sequence: str, settings: ScreenSettings, definition: dict) -> bool:
    """Apply native digestion bounds before water and all modifications.

    Parameters
    ----------
    sequence : str
        Canonical, enzyme-compatible peptide sequence.
    settings : ScreenSettings
        Frozen length and bare-residue mass limits.
    definition : dict
        Previously validated engine-generated digestion definition.

    Returns
    -------
    bool
        Whether the native digestion mass and length predicates admit the peptide.
    """
    if not settings.min_length <= len(sequence) <= settings.max_length:
        return False
    mass = 0.0
    for residue in sequence:
        # Python sum uses compensated accumulation; native MSFragger uses ordered dadd.
        mass += definition["residue_masses"][residue]
    return settings.min_mass < mass <= settings.max_mass


def current_scientific_definitions() -> dict:
    """Materialize package-generated numerical rules for provenance comparison."""
    return {
        "amino_acid_masses": dict(sorted(AA_MASS.items())),
        "physical_amino_acid_masses": dict(sorted(PHYSICAL_AA_MASS.items())),
        "rewrite_inert_residues": "OU; ordered barriers between canonical rewrite blocks",
        "modification_masses": {
            name: MOD_MASS[name] for name in (CAM_MODIFICATION, OXIDATION, ACETYL, "Acetyl@Any_N-term")
        },
        "swap_table": {key: list(value) for key, value in sorted(mass_equivalent.build_swap_table().items())},
        "local_mass_tolerance_da": mass_equivalent.MASS_TOL,
        "water_mass": MASS_H2O,
        "proton_mass": MASS_PROTON,
        "isotope_mass": atom.MASS_ISOTOPE,
        "fragment_types": {
            kind: {
                "series": PACKAGE_FRAGMENT_TYPES[kind[0]].series_id,
                "loss": PACKAGE_FRAGMENT_TYPES[kind[0]].loss_id,
                "charge": int(kind[-1]),
            }
            for kind in FRAGMENT_TYPES
        },
        "fragment_dtype": np.dtype(fragment.PEAK_MZ_DTYPE).str,
        "digestion_rule": parser.psims_rules["Trypsin/P"],
        "digest_mass_selection": "native float32 bare-residue masses accumulated sequentially in float64; lower exclusive, upper inclusive; before water, fixed and variable modifications",
        "defaults": asdict(ScreenSettings()),
        "deamidation_enabled": False,
        "cam_expansion": "all independently chosen site subsets, quotiented by canonical block composition with U/O barriers preserved",
        "fragment_annotation": "alphabase.annotate_spectrum, theoretical-mz ppm denominator, inclusive, native tie behavior",
    }


def reference_index_scientific_definitions(definitions: dict) -> dict:
    """Select mass/digestion definitions used by the occurrence index.

    Parameters
    ----------
    definitions : dict
        Recorded or current complete scientific definitions.

    Returns
    -------
    dict
        Required mass and digestion definitions. Index settings are bound
        separately; fragment representation is not stored in this index.
    """
    return {
        key: definitions[key]
        for key in (
            "amino_acid_masses",
            "physical_amino_acid_masses",
            "modification_masses",
            "water_mass",
            "digestion_rule",
            "digest_mass_selection",
        )
    }


def build_reference_index(  # noqa: PLR0913 -- full native occurrences, provenance and allocation controls
    fasta_paths: Iterable[Path],
    index_path: Path,
    settings: ScreenSettings = ScreenSettings(),
    *,
    native_digest: Path,
    memory_bytes: int = 256 * 1024**2,
    max_index_bytes: int | None = None,
) -> dict:
    """Build a sorted tryptic reference occurrence index and publish it durably.

    Every protein occurrence and initiator-methionine clipping route is retained.
    A completion marker is committed only after every input protein is consumed.
    The private file stages are completed before publication;
    interrupted builds never expose a completed index at the destination.

    Parameters
    ----------
    fasta_paths : sequence of pathlib.Path
        Complete reference partitions to enumerate.
    index_path : pathlib.Path
        Exclusive destination for the completed file index.
    settings : ScreenSettings
        Frozen search chemistry and digestion limits.
    native_digest : Path
        Bound native-engine residue masses and exact digestion arithmetic.
    memory_bytes : int
        Working memory for native Arrow reference sorting.
    max_index_bytes : int or None
        Upper bound on completed data and numeric index bytes. Exceeding the
        budget fails without publishing a completion record.
    """
    index_path = Path(index_path)
    fasta_paths = tuple(Path(path) for path in fasta_paths)
    if index_path.suffix != ".json":
        raise ValueError("Reference completion path must be JSON")
    if index_path.exists():
        raise FileExistsError(index_path)
    inputs = [str(path.resolve()) for path in fasta_paths]
    digest_definition = json.loads(Path(native_digest).read_text())
    validate_native_digest(digest_definition, settings)
    metadata = {}

    def rows() -> Iterator[dict]:
        proteins = occurrences = 0
        excluded_intervals = nonstandard_proteins = 0
        unsupported_residues = set()
        for source, path in enumerate(fasta_paths):
            with fasta.read(str(path)) as records:
                for description, sequence in records:
                    proteins += 1
                    unsupported = set(sequence) - set(PHYSICAL_AA_MASS)
                    unsupported_residues.update(unsupported)
                    nonstandard_proteins += bool(unsupported)
                    intervals = set(
                        parser.icleave(
                            sequence,
                            parser.psims_rules[settings.enzyme_rule],
                            missed_cleavages=settings.missed_cleavages,
                            min_length=settings.min_length,
                            max_length=settings.max_length,
                        )
                    )
                    if sequence.startswith("M"):
                        intervals.update(
                            (start + 1, peptide)
                            for start, peptide in parser.icleave(
                                sequence[1:],
                                parser.psims_rules[settings.enzyme_rule],
                                missed_cleavages=settings.missed_cleavages,
                                min_length=settings.min_length,
                                max_length=settings.max_length,
                            )
                            if start == 0
                        )
                    for start, peptide in sorted(intervals):
                        if set(peptide) - set(PHYSICAL_AA_MASS):
                            excluded_intervals += 1
                            continue
                        if not native_digest_eligible(peptide, settings, digest_definition):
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
                "native_digest": digest_definition,
                "native_digest_input": str(Path(native_digest).resolve()),
                "scientific_definitions": reference_index_scientific_definitions(current_scientific_definitions()),
                "declared_alphabet": "".join(sorted(PHYSICAL_AA_MASS)),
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
        max_index_bytes=max_index_bytes,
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
        compatible = compatible_fragment_rows(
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
                delta = acetyl * MOD_MASS[ACETYL] + oxidations * MOD_MASS[OXIDATION]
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
                    assignments = [(i, OXIDATION) for i in oxidized] + ([(0, ACETYL)] if acetyl else [])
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


def _validate_reference_domain(metadata: dict, settings: ScreenSettings, label: str) -> None:
    if not {"native_digest", "scientific_definitions"}.issubset(metadata):
        raise ValueError(f"{label} lacks a completed native digestion domain")
    validate_native_digest(metadata["native_digest"], settings)
    if metadata["scientific_definitions"] != reference_index_scientific_definitions(current_scientific_definitions()):
        raise ValueError(f"{label} uses an incomplete or different digestion domain")


def reference_index_metadata(path: Path | str) -> dict:
    """Read completed file or composite reference-index coverage metadata."""
    path = Path(path)
    metadata = json.loads(path.read_text())
    if "partitions" in metadata:
        partitions = metadata["partitions"]
        _require(
            [part["shard"] for part in partitions] == list(range(len(partitions))) and partitions,
            "Reference partition ownership is missing, duplicated or reordered",
        )
        for field in ("proteins", "occurrences"):
            _require(
                sum(part["metadata"][field] for part in partitions) == metadata[field],
                "Composite reference coverage totals disagree",
            )
        for part in partitions:
            _validate_reference_domain(part["metadata"], ScreenSettings(**metadata["settings"]), "Reference partition")
            _require(
                part["metadata"]["native_digest"] == metadata["native_digest"],
                "Reference partitions disagree on native digestion",
            )
    else:
        _validate_reference_domain(metadata, ScreenSettings(**metadata["settings"]), "Reference index")
    _require(metadata["status"] == "complete", "Reference index is incomplete")
    return metadata


class ReferenceIndex:
    """Keep completed reference shards open across owned observations.

    The supplied path names a complete file index or composite manifest.
    Readers validate scientific settings, coverage and typed storage layout.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.metadata = reference_index_metadata(self.path)
        self.partitions = []
        self.stack = ExitStack()

    def _entries(self) -> list[tuple[Path, dict]]:
        partitions = self.metadata.get("partitions")
        if partitions is None:
            return [(self.path, self.metadata)]
        return [(Path(part["index"]), part["metadata"]) for part in partitions]

    def _open_occurrence_index(self, path: Path, expected: dict) -> reference_files.ReferenceFile:
        _require(expected["status"] == "complete", "Reference shard is incomplete")
        reader = self.stack.enter_context(closing(reference_files.ReferenceFile(path)))
        _require(
            reader.metadata == expected and expected["settings"] == self.metadata["settings"],
            "Reference shard coverage/settings changed",
        )
        return reader

    def __enter__(self) -> Self:
        _require(not self.partitions, "Reference index context is already open")
        try:
            entries = self._entries()
            for path, expected in entries:
                self.partitions.append(self._open_occurrence_index(path, expected))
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
        """Stream precursor forms, optionally filtering fragments before occurrence reads.

        Parameters
        ----------
        observation : ScreenObservation
            Independently owned precursor and source spectrum.
        settings : ScreenSettings
            Frozen index and chemical constraints.
        fragment_constraints : sequence of tuple[str, float] | None
            Owned observed ions in package format. If supplied, reject routes
            by full frozen chemistry before fetching their protein locations;
            no nominal-mass or rewrite restriction is applied here.
        deadline : float | None
            Absolute monotonic deadline; exhaustion after it is not absence.

        Yields
        ------
        ReferenceForm
            Every physical occurrence of each surviving chemical form.
        """
        _require(
            self.partitions and asdict(settings) == self.metadata["settings"],
            "Reference index is closed or settings differ",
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
        """Screen one owner, optionally including chemical bridges outside backbone rewrites.

        Parameters
        ----------
        observation : ScreenObservation
            Independently owned source hypothesis and spectrum.
        settings : ScreenSettings
            Frozen index and screening settings.
        deadline : float | None
            Absolute monotonic deadline.
        full_chemistry : bool
            Include all frozen chemical explanations for reference-absence
            decisions. False evaluates the package backbone-rewrite domain.

        Returns
        -------
        dict
            Verified occurrence witnesses and explicit domain coverage.
        """
        _require(
            self.partitions and asdict(settings) == self.metadata["settings"],
            "Reference index is closed or settings differ",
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
