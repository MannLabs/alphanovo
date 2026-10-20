"""Observation-local UHGP clustering spectral evidence using package chemistry."""

import json
import resource
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations import reinjection_index
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.reinjection_screen_workflow import settings as workflow_settings
from experiments.metaproteomics_explorations.reinjection_spectra import read_observations
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)


def record(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def setup(root: Path) -> Path:
    stage = root / "spectra"
    stage.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(stage / "spectra.log")
    return stage


def inputs_and_settings(root: Path) -> tuple[dict, screen.ScreenSettings]:
    inputs = json.loads((root / "population" / "INPUTS.json").read_text())
    values = evidence.read_settings(inputs["search_settings"]["anplus_workflow"])
    return inputs, workflow_settings({"settings": {"workflow": values}})


def reference_definition(settings: screen.ScreenSettings) -> dict:
    return {
        "settings": asdict(settings),
        **screen.reference_index_scientific_definitions(screen.current_scientific_definitions()),
    }


def translated_source(row: dict, translator: Callable) -> dict:
    """Reuse the accepted-MSFragger translation and mass/localization checks."""
    raw = json.loads(row["psm_raw"])
    candidate = {
        "sequence": row["sequence"],
        "_tmp_mods": raw["Assigned Modifications"],
        "spectrum": row["spectrum"],
        "observed_neutral_mass": float(raw["Calibrated Observed Mass"]),
        "calculated_neutral_mass": float(raw["Calculated Peptide Mass"]),
        "precursor_mz": float(raw["Observed M/Z"]),
        "rt": float(raw["Retention"]) / 60,
    }
    translated = next(evidence.translate_batch([candidate], translator))
    return row | {key: translated[key] for key in ("mods", "mod_sites", "precursor_mz")}


def _validate_owned_source(row: dict, spectrum: dict, source: dict, settings: screen.ScreenSettings) -> None:
    _require(int(row["scan"]) == int(spectrum["scan"]), "Accepted and raw native scan ownership differ")
    _require(int(row["charge"]) == int(spectrum["charge"]), "Accepted precursor charge disagrees with raw scan")
    bounds = screen._precursor_bounds(observation(source), settings)
    source_mass = screen.form_neutral_mass(
        screen.ReferenceForm(
            "source", source["sequence"], source["mods"], source["mod_sites"], protein_nterm=source["protein_nterm"]
        ),
        settings,
    )
    source_mz = source_mass / source["charge"] + screen.MASS_PROTON
    _require(
        bool(any(low <= source["reported_precursor_mz"] <= high for low, high in bounds)),
        "Reported precursor outside frozen raw precursor/isotope windows",
    )
    _require(
        bool(any(low <= source_mz <= high for low, high in bounds)),
        "Accepted source form outside frozen raw precursor/isotope windows",
    )


def owned_source(row: dict, spectrum: dict, translator: Callable, settings: screen.ScreenSettings) -> dict:
    """Validate native ownership and frozen precursor bounds, preserving discrepant metadata."""
    source = row | {
        "raw_precursor_mz": float(spectrum["precursor_mz"]),
        "raw_charge": int(spectrum["charge"]),
        "peak_mz": np.asarray(spectrum["peak_mz"]).tolist(),
        "peak_intensity": np.asarray(spectrum["peak_intensity"]).tolist(),
        "native_id": spectrum["native_id"],
        "status": "invalid",
        "reason": "",
    }
    try:
        translated = translated_source(row, translator)
        source.update({key: translated[key] for key in ("mods", "mod_sites", "precursor_mz")})
        source["reported_precursor_mz"] = source["precursor_mz"]
        source["precursor_mz"] = float(spectrum["precursor_mz"])
        source["precursor_delta_mz"] = source["precursor_mz"] - source["reported_precursor_mz"]
        source["protein_nterm"] = evidence.ACETYLATION in source["mods"]
        _validate_owned_source(row, spectrum, source, settings)
        source.update(status="ready", reason="")
    except (ValueError, KeyError) as error:
        source.update(status="invalid", reason=str(error))
    return source


@app.command()
def raw(root: Annotated[Path, typer.Option()], run_index: Annotated[int, typer.Option()]) -> None:
    """Retrieve only eligible AN+ observations, with physical scan ownership."""
    stage = setup(root)
    inputs, settings = inputs_and_settings(root)
    _require(bool((root / "mapping" / "COMPLETE.json").is_file()), "Exact scans are not complete")
    eligible = set(pd.read_parquet(root / "mapping" / "eligible.parquet")["norm"])
    run = sorted(inputs["mzml"])[run_index]
    rows = pd.read_parquet(
        root / "population" / "observations.parquet",
        filters=[("arm", "==", "AN+"), ("accepted", "==", True), ("run", "==", run)],
    )
    rows = rows[rows["norm"].isin(eligible)].sort_values("observation_id")
    requested = {int(row["scan"]): row for row in rows.to_dict("records")}
    _require(len(requested) == len(rows), "One physical acquisition scan has multiple AN+ accepted owners")
    results = []
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
    try:
        for spectrum in read_observations(Path(inputs["mzml"][run]), set(requested)):
            row = requested[spectrum["scan"]]
            results.append(owned_source(row, spectrum, translator, settings))
    except (ValueError, OSError, KeyError) as error:
        # A failed or duplicate raw-owner scan invalidates the entire acquisition read.
        results = [
            row | {"status": "incomplete", "reason": f"raw_acquisition_not_exhausted: {error}"}
            for row in rows.to_dict("records")
        ]
    directory = stage / "raw"
    directory.mkdir(exist_ok=True)
    pd.DataFrame(
        results,
        columns=list(
            dict.fromkeys(
                [
                    *rows.columns,
                    "mods",
                    "mod_sites",
                    "precursor_mz",
                    "peak_mz",
                    "peak_intensity",
                    "protein_nterm",
                    "native_id",
                    "status",
                    "reason",
                    "raw_precursor_mz",
                    "raw_charge",
                    "reported_precursor_mz",
                    "precursor_delta_mz",
                ]
            )
        ),
    ).to_parquet(directory / f"{run_index:03d}.parquet", index=False)
    record(
        directory / f"{run_index:03d}.json",
        {
            "complete": True,
            "run": run,
            "observations": len(results),
            "states": pd.Series([row["status"] for row in results]).value_counts().to_dict(),
            "raw": inputs["mzml"][run],
            "settings": asdict(settings),
        },
    )


def observation(row: dict) -> screen.ScreenObservation:
    return screen.ScreenObservation(
        row["observation_id"],
        "accepted_AN+",
        row["run"],
        int(row["scan"]),
        row["sequence"],
        row["mods"],
        row["mod_sites"],
        float(row["precursor_mz"]),
        int(row["charge"]),
        row["peak_mz"],
        row["peak_intensity"],
        bool(row["protein_nterm"]),
    )


def theoretical_ions(sequence: str, mods: str, sites: str, charge: int) -> list[dict]:
    """Keep package fragment identities and cleavage positions, not sorted-only masses."""
    names = {screen.PACKAGE_FRAGMENT_TYPES[name].series_id: name for name in ("b", "y")}
    rows = screen._flat_fragments(sequence, mods, sites, charge).to_dict("records")
    return [
        {
            "ion_type": f"{names[row['type']]}_z{int(row['charge'])}",
            "cut0": int(row["number"]) if names[row["type"]] == "b" else len(sequence) - int(row["number"]),
            "mz": float(row["mz"]),
            "ion_number": int(row["number"]),
        }
        for row in rows
    ]


def annotated_owners(observed: np.ndarray, flat: pd.DataFrame, ppm: float) -> dict:
    types, _, charges, numbers, _, _ = screen._annotate(observed, flat, ppm)
    names = {screen.PACKAGE_FRAGMENT_TYPES[name].series_id: name for name in ("b", "y")}
    owners = {}
    for kind, charge, number, peak in zip(types, charges, numbers, observed, strict=True):
        if kind != screen.UNANNOTATED_TYPE:
            owners.setdefault((f"{names[int(kind)]}_z{int(charge)}", int(number)), []).append(float(peak))
    return owners


@app.command()
def prepare_local(root: Annotated[Path, typer.Option()], native_digest: Annotated[Path, typer.Option()]) -> None:
    """Annotate aligned intervals with the actual package frozen digestion domain."""
    stage = setup(root)
    _, settings = inputs_and_settings(root)
    native_definition = json.loads(native_digest.read_text())
    screen.validate_native_digest(native_definition, settings)
    alternatives = pd.read_parquet(root / "alignments" / "alternatives.parquet")
    pairs = pd.read_parquet(root / "alignments" / "pairs.parquet", columns=["pair_id", "representative_sequence"])
    sequences = dict(zip(pairs["pair_id"], pairs["representative_sequence"], strict=True))
    loci = pd.read_parquet(root / "alignments" / "loci.parquet", columns=["locus_id", "verified_omission"])
    verified = dict(zip(loci["locus_id"], loci["verified_omission"], strict=True))
    rows = []
    for pair_id, frame in alternatives.groupby("pair_id", sort=True):
        sequence = sequences[pair_id]
        intervals = {
            (start, start + len(peptide))
            for start, peptide in screen.parser.icleave(
                sequence,
                screen.parser.psims_rules[settings.enzyme_rule],
                missed_cleavages=settings.missed_cleavages,
                min_length=settings.min_length,
                max_length=settings.max_length,
            )
        }
        if sequence.startswith("M"):
            intervals.update(
                (1, 1 + len(peptide))
                for start, peptide in screen.parser.icleave(
                    sequence[1:],
                    screen.parser.psims_rules[settings.enzyme_rule],
                    missed_cleavages=settings.missed_cleavages,
                    min_length=settings.min_length,
                    max_length=settings.max_length,
                )
                if start == 0
            )
        for row in frame.to_dict("records"):
            _require(
                sequence[row["start0"] : row["end0"]] == row["sequence"],
                "Aligned alternative differs from its literal representative substring",
            )
            row["searchable_interval"] = (row["start0"], row["end0"]) in intervals and not (
                set(row["sequence"]) - set(screen.PHYSICAL_AA_MASS)
            )
            row["native_digest_eligible"] = not (
                set(row["sequence"]) - set(screen.PHYSICAL_AA_MASS)
            ) and screen.native_digest_eligible(row["sequence"], settings, native_definition)
            row["searchable_interval"] &= row["native_digest_eligible"]
            row["protein_nterm"] = row["start0"] == 0 or (row["start0"] == 1 and sequence.startswith("M"))
            row["digestion_reason"] = (
                "allowed_frozen_digest_interval" if row["searchable_interval"] else "outside_frozen_digest_domain"
            )
            row["verified_omission"] = bool(verified[row["locus_id"]])
            rows.append(row)
    pd.DataFrame(
        rows,
        columns=[
            *alternatives.columns,
            "searchable_interval",
            "digestion_reason",
            "verified_omission",
            "native_digest_eligible",
        ],
    ).to_parquet(stage / "native_alternatives.parquet", index=False)
    record(
        stage / "NATIVE_LOCAL_INPUTS.json",
        {
            "complete": True,
            "intervals": len(rows),
            "searchable_intervals": sum(row["searchable_interval"] for row in rows),
            "native_digest": native_definition,
            "native_digest_input": str(native_digest),
            "settings": asdict(settings),
        },
    )


def _allowed_linked_forms(*, alternative: dict, native_digest: Path, settings: screen.ScreenSettings) -> tuple:
    supported = not (set(alternative["sequence"]) - set(screen.PHYSICAL_AA_MASS))
    forms = (
        list(
            screen.enumerate_reference_forms(
                alternative["reference_id"],
                alternative["sequence"],
                start0=int(alternative["start0"]),
                protein_nterm=bool(alternative["protein_nterm"]),
                settings=settings,
            )
        )
        if supported
        else []
    )
    allowed = (
        forms
        if (
            supported
            and alternative["searchable_interval"]
            and screen.native_digest_eligible(alternative["sequence"], settings, native_digest)
        )
        else []
    )
    return supported, forms, allowed


def _local_source_ions(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    source: list[dict],
    alternative: dict,
    mods: str,
    obs: screen.ScreenObservation,
    settings: screen.ScreenSettings,
    sites: str,
) -> tuple:
    positions = list(alternative["distinguishing_member_positions0"])
    boundaries = list(alternative["distinguishing_member_boundaries0"])
    local_cuts = {cut for position in positions for cut in (int(position), int(position) + 1)}
    local_cuts.update(int(boundary) for boundary in boundaries)
    peaks = np.asarray(obs.peak_mz)
    intensity = np.asarray(obs.peak_intensity)
    observed = np.sort(peaks[intensity > 0])
    local = []
    flat = screen._flat_fragments(obs.sequence, mods, sites, obs.charge)
    owned = annotated_owners(observed, flat, settings.fragment_ppm)
    source = [
        ion | {"observed_mz": peak}
        for ion in source
        for peak in owned.get((ion["ion_type"], ion["ion_number"]), [None])
    ]
    local = [ion for ion in source if ion["observed_mz"] is not None and ion["cut0"] in local_cuts]
    return (source, local, observed, local_cuts)


def _assess_local_forms(  # noqa: PLR0913 -- explicit immutable inputs and stage state
    *,
    all_excluded: bool,
    all_constraints: tuple[tuple[str, float], ...],
    allowed_set: set[screen.ReferenceForm],
    alternative: dict,
    bounds: tuple[tuple[float, float], ...],
    forms: list[screen.ReferenceForm],
    local: list[dict],
    obs: screen.ScreenObservation,
    observed: np.ndarray,
    reference_forms: list[dict],
    relevant_forms: set[screen.ReferenceForm],
    result: dict,
    settings: screen.ScreenSettings,
) -> bool:
    for form in forms:
        mass = screen.form_neutral_mass(form, settings)
        compatible = any(low <= mass / obs.charge + screen.MASS_PROTON <= high for low, high in bounds)
        target_mods, target_sites, _ = screen._chemistry(
            form.sequence, form.mods, form.mod_sites, settings, protein_nterm=form.protein_nterm
        )
        ions = theoretical_ions(form.sequence, target_mods, target_sites, obs.charge)
        reference_cuts = set(alternative["distinguishing_reference_boundaries0"])
        reference_owners = annotated_owners(
            observed,
            screen._flat_fragments(form.sequence, target_mods, target_sites, obs.charge),
            settings.fragment_ppm,
        )
        for ion in ions:
            ion["relevant_to_difference"] = ion["cut0"] in reference_cuts
        ions = [
            ion | {"observed_mz": peak}
            for ion in ions
            for peak in reference_owners.get((ion["ion_type"], ion["ion_number"]), [None])
        ]
        excluded = []
        searchable = form in allowed_set
        if compatible and searchable:
            result["precursor_forms"] += 1
            if (
                all_constraints
                and screen._fragment_differences(
                    all_constraints, form.sequence, target_mods, target_sites, obs.charge, settings.fragment_ppm
                )
                is not None
            ):
                result["chemical_reference_compatible"] = True
        if form in relevant_forms:
            for ion in local:
                differences = screen._fragment_differences(
                    [(ion["ion_type"], ion["observed_mz"])],
                    form.sequence,
                    target_mods,
                    target_sites,
                    obs.charge,
                    settings.fragment_ppm,
                )
                if differences is None:
                    alternatives = [item["mz"] for item in ions if item["ion_type"] == ion["ion_type"]]
                    nearest = (
                        min(alternatives, key=lambda value: abs(value - ion["observed_mz"])) if alternatives else None
                    )
                    excluded.append(ion | {"reference_nearest_mz": nearest})
            all_excluded &= bool(excluded)
            result["local_distinguishing_ions"].append(
                {"mods": target_mods, "mod_sites": target_sites, "ions": excluded}
            )
        reference_forms.append(
            {
                "sequence": form.sequence,
                "mods": target_mods,
                "mod_sites": target_sites,
                "neutral_mass": mass,
                "precursor_compatible": compatible,
                "searchable": searchable,
                "digestion_reason": alternative["digestion_reason"],
                "ions": ions,
            }
        )
    return all_excluded


def local_assessment(
    obs: screen.ScreenObservation, alternative: dict, settings: screen.ScreenSettings, native_digest: dict
) -> tuple[dict, dict]:
    """Require measured local discriminating ions against every mass-compatible form."""
    supported, forms, allowed = _allowed_linked_forms(
        alternative=alternative, native_digest=native_digest, settings=settings
    )
    compared = screen.screen_pairwise(obs, allowed, settings)
    result = {key: alternative[key] for key in ("norm", "pair_id", "locus_id", "classification")}
    result.update(
        observation_id=obs.observation_id,
        run=obs.run,
        scan=obs.scan,
        status="insufficient",
        reason="",
        precursor_compatible=False,
        distinguishes_reference=False,
        local_distinguishing_ions=[],
        allowed_forms=len(allowed),
        precursor_forms=0,
        searchable_interval=bool(alternative["searchable_interval"]),
        digestion_reason=alternative["digestion_reason"],
    )
    result.update(package_status=compared["status"], chemical_reference_compatible=False)
    mods, sites, _ = screen._chemistry(obs.sequence, obs.mods, obs.mod_sites, settings, protein_nterm=obs.protein_nterm)
    all_constraints = screen._constraints(obs, mods, sites, settings)
    source = theoretical_ions(obs.sequence, mods, sites, obs.charge)
    (source, local, observed, local_cuts) = _local_source_ions(
        source=source, alternative=alternative, mods=mods, obs=obs, settings=settings, sites=sites
    )
    reference_forms = []
    bounds = screen._precursor_bounds(obs, settings)
    allowed_set = set(allowed)
    precursor_forms = {
        form
        for form in allowed
        if any(
            low <= screen.form_neutral_mass(form, settings) / obs.charge + screen.MASS_PROTON <= high
            for low, high in bounds
        )
    }
    relevant_forms = precursor_forms or allowed_set
    all_excluded = bool(relevant_forms)
    all_excluded = _assess_local_forms(
        all_excluded=all_excluded,
        all_constraints=all_constraints,
        allowed_set=allowed_set,
        alternative=alternative,
        bounds=bounds,
        forms=forms,
        local=local,
        obs=obs,
        observed=observed,
        reference_forms=reference_forms,
        relevant_forms=relevant_forms,
        result=result,
        settings=settings,
    )
    result["precursor_compatible"] = result["precursor_forms"] > 0
    result["distinguishes_reference"] = bool(
        relevant_forms and local and all_excluded and compared["status"].startswith("complete")
    )
    result["status"] = (
        "reference_compatible"
        if result["chemical_reference_compatible"]
        else "precursor_incompatible"
        if not result["precursor_compatible"]
        else "distinguishing"
        if result["distinguishes_reference"]
        else "ambiguous"
        if local
        else "insufficient"
    )
    if compared["status"] in ("invalid", "incomplete"):
        result.update(status=compared["status"], reason=compared["reason"], distinguishes_reference=False)
    if not allowed:
        result.update(
            status="aligned_region_context",
            reason="No searchable frozen reference form at this aligned interval",
            distinguishes_reference=False,
        )
    if not supported:
        result.update(status="invalid", reason="unsupported_reference_residue", distinguishes_reference=False)
    example = {
        "norm": alternative["norm"],
        "observation_id": obs.observation_id,
        "run": obs.run,
        "scan": obs.scan,
        "pair_id": alternative["pair_id"],
        "locus_id": alternative["locus_id"],
        "classification": alternative["classification"],
        "local_status": result["status"],
        "distinguishes_reference": result["distinguishes_reference"],
        "searchable_interval": bool(alternative["searchable_interval"]),
        "digestion_reason": alternative["digestion_reason"],
        "peak_mz": np.asarray(obs.peak_mz).tolist(),
        "peak_intensity": np.asarray(obs.peak_intensity).tolist(),
        "precursor_mz": obs.precursor_mz,
        "charge": obs.charge,
        "source_sequence": obs.sequence,
        "source_mods": mods,
        "source_mod_sites": sites,
        "source_ions": source,
        "reference_forms": reference_forms,
        "distinguishing_cuts0": sorted(local_cuts),
    }
    example["local_distinguishing_ions"] = result["local_distinguishing_ions"]
    result["local_distinguishing_ions"] = json.dumps(result["local_distinguishing_ions"], sort_keys=True)
    return result, example


@app.command()
def owners(root: Annotated[Path, typer.Option()], block_size: int = 2048) -> None:
    """Place every owner in one globally native-mass-contiguous computational block."""
    stage = setup(root)
    inputs, _ = inputs_and_settings(root)
    _require(
        not block_size < 1 and (stage / "RAW_RECONCILIATION.json").is_file(),
        "Positive block size and complete raw reconciliation are required",
    )
    paths = [stage / "raw" / f"{run_index:03d}.parquet" for run_index in range(len(inputs["runs"]))]
    # Sort only compact metadata globally; stream each full acquisition exactly once.
    frames = []
    for run_index, path in enumerate(paths):
        frame = pd.read_parquet(path, columns=["observation_id", "status", "precursor_mz", "charge"])
        frame["run_index"] = run_index
        frame["row_index"] = np.arange(len(frame))
        frame["neutral_mass"] = (frame["precursor_mz"] - screen.MASS_PROTON) * frame["charge"]
        frame.loc[frame["status"] != "ready", "neutral_mass"] = np.inf
        frames.append(frame)
    owners_ = pd.concat(frames, ignore_index=True)
    _require(not owners_["observation_id"].duplicated().any(), "Duplicate native observation ownership")
    eligible = set(pd.read_parquet(root / "mapping" / "eligible.parquet", columns=["norm"])["norm"])
    expected = pd.read_parquet(
        root / "population" / "observations.parquet",
        columns=["norm", "observation_id"],
        filters=[("arm", "==", "AN+"), ("accepted", "==", True)],
    )
    expected = expected[expected["norm"].isin(eligible)]
    _require(
        set(owners_["observation_id"]) == set(expected["observation_id"]),
        "Raw observations do not cover the full accepted eligible denominator",
    )
    _require(
        bool(np.isfinite(owners_.loc[owners_["status"] == "ready", "neutral_mass"]).all()),
        "Ready owner has no finite native precursor mass",
    )
    owners_ = owners_.sort_values(["neutral_mass", "observation_id"], kind="stable")
    owners_["block"] = np.arange(len(owners_)) // block_size
    shards = (len(owners_) + block_size - 1) // block_size
    directory = stage / "mass_owners"
    directory.mkdir(exist_ok=False)
    writers = {}
    try:
        for run_index, path in enumerate(paths):
            table = pq.read_table(path)
            assigned = owners_[owners_["run_index"] == run_index]
            for block, group in assigned.groupby("block", sort=True):
                if block not in writers:
                    writers[block] = pq.ParquetWriter(
                        directory / f"{block:03d}.parquet", table.schema, compression="zstd"
                    )
                writers[block].write_table(table.take(pa.array(group["row_index"].to_numpy())))
    finally:
        for writer in writers.values():
            writer.close()
    record(
        stage / "MASS_OWNER_INPUTS.json",
        {
            "complete": True,
            "shards": shards,
            "block_size": block_size,
            "observations": len(owners_),
            "raw_inputs": [str(path) for path in paths],
            "owner_counts": owners_.groupby("block").size().tolist(),
            "states": owners_["status"].value_counts().to_dict(),
            "blocks": [
                {
                    "shard": int(block),
                    "minimum_mass": float(group.loc[group["status"] == "ready", "neutral_mass"].min())
                    if (group["status"] == "ready").any()
                    else None,
                    "maximum_mass": float(group.loc[group["status"] == "ready", "neutral_mass"].max())
                    if (group["status"] == "ready").any()
                    else None,
                    "input": str(directory / f"{block:03d}.parquet"),
                }
                for block, group in owners_.groupby("block", sort=True)
            ],
            "partition": "global native neutral precursor mass then observation_id; invalid owners retained at end",
            "constraints": "One block per owner, full native arrays unchanged; no sampling or evidence pooling.",
        },
    )


def cohort_global_result(obs: screen.ScreenObservation, result: dict, settings: screen.ScreenSettings) -> dict:
    """Project cohort chemistry and separate package evidence onto frozen report fields."""
    witnesses, chemical_witnesses = result["package_witnesses"], result["witnesses"]
    all_witnesses = witnesses + chemical_witnesses
    source_mods, source_sites = (
        screen._chemistry(obs.sequence, obs.mods, obs.mod_sites, settings, protein_nterm=obs.protein_nterm)[:2]
        if all_witnesses
        else ("", "")
    )

    def variable_sites(mods: str, sites: str) -> tuple[tuple[str, int], ...]:
        return tuple(
            (name, int(site))
            for name, site in zip(mods.split(";") if mods else [], sites.split(";") if sites else [], strict=True)
            if name != screen.CAM_MODIFICATION
        )

    for hit in all_witnesses:
        hit["modification_present"] = bool(hit["mods"] or source_mods)
        hit["modification_mediated"] = bool(
            hit.get("source_seed", screen.normalize_peptide_sequence(obs.sequence))
            != screen.normalize_peptide_sequence(obs.sequence)
            or variable_sites(source_mods, source_sites) != variable_sites(hit["mods"], hit["mod_sites"])
        )
    return {
        "norm": screen.normalize_peptide_sequence(obs.sequence),
        "observation_id": obs.observation_id,
        "run": obs.run,
        "scan": obs.scan,
        "status": result["package_status"],
        "reason": result["reason"],
        "coverage": json.dumps(result["package_coverage"], sort_keys=True),
        "witnesses": json.dumps(witnesses, sort_keys=True),
        "chemical_status": result["status"],
        "chemical_witnesses": json.dumps(chemical_witnesses, sort_keys=True),
        "chemical_reference_compatible": bool(chemical_witnesses),
        "chemical_coverage": json.dumps(result["coverage"], sort_keys=True),
        "chemical_domain_exhausted": result["coverage"]["domain_exhausted"],
        "modification_mediated": any(hit["modification_mediated"] for hit in all_witnesses),
        "modified_form_explanation": any(hit["modification_present"] for hit in all_witnesses),
        "unmodified_equivalence": any(not hit["modification_present"] for hit in all_witnesses),
    }


def _owned_linked_alternatives(
    *, reference_path: Path, settings: screen.ScreenSettings, sources: pd.DataFrame, stage: Path
) -> tuple:
    local_input_path = stage / "NATIVE_LOCAL_INPUTS.json"
    local_inputs = json.loads((stage / "NATIVE_LOCAL_INPUTS.json").read_text())
    reference_metadata = reinjection_index.reference_metadata(reference_path)
    _require(
        local_inputs["complete"]
        and local_inputs["settings"] == asdict(settings)
        and (
            not any(
                part["metadata"]["native_digest"] != local_inputs["native_digest"]
                for part in reference_metadata["partitions"]
            )
        ),
        "Local/reference native digest definitions differ",
    )
    alternatives_path = stage / "native_alternatives.parquet"
    alternatives = pd.read_parquet(
        stage / "native_alternatives.parquet", filters=[("norm", "in", sources["norm"].unique().tolist())]
    )
    by_norm = (
        {norm: frame.to_dict("records") for norm, frame in alternatives.groupby("norm")} if len(alternatives) else {}
    )
    return (str(local_input_path), str(alternatives_path), by_norm, local_inputs)


def _mass_owned_sources(*, shard: int, stage: Path) -> tuple:
    owner_path = stage / "MASS_OWNER_INPUTS.json"
    owner_inputs = json.loads((stage / "MASS_OWNER_INPUTS.json").read_text())
    _require(bool(owner_inputs["complete"]), "Mass owner partitioning is incomplete")
    source_path = owner_inputs["blocks"][shard]["input"]
    sources = pd.read_parquet(source_path)
    sources["_native_mass"] = (sources["precursor_mz"] - screen.MASS_PROTON) * sources["charge"]
    sources = sources.sort_values(["_native_mass", "observation_id"], kind="stable")
    return str(owner_path), source_path, sources


@app.command()
def assess(root: Annotated[Path, typer.Option()], shard: Annotated[int, typer.Option()]) -> None:
    """Finish global and linked-locus comparisons for one balanced observation partition."""
    stage = setup(root)
    _inputs, settings = inputs_and_settings(root)
    scientific_definitions = screen.current_scientific_definitions()
    numerical_reference_definition = reference_definition(settings)
    reference_path = stage / "catalog_reference.json"
    owner_path, source_path, sources = _mass_owned_sources(shard=shard, stage=stage)
    (local_input_path, alternatives_path, by_norm, local_inputs) = _owned_linked_alternatives(
        reference_path=reference_path, settings=settings, sources=sources, stage=stage
    )
    results, local_results = [], []
    directory = stage / "catalog_assess"
    directory.mkdir(exist_ok=True)
    started = time.monotonic()
    ready = [observation(row) for row in sources.to_dict("records") if row["status"] == "ready"]
    examples = (directory / f"{shard:03d}_examples.jsonl").open("w")
    try:
        assessed, counters = reinjection_index.screen_complete_cohort(ready, reference_path, settings)
        _require(len(assessed) == len(ready), "Cohort did not return every owned observation")
        global_results = {
            obs.observation_id: cohort_global_result(obs, result, settings)
            for obs, result in zip(ready, assessed, strict=True)
        }
        for row in sources.to_dict("records"):
            if row["status"] != "ready":
                results.append(
                    {key: row[key] for key in ("norm", "observation_id", "run", "scan", "status", "reason")}
                    | {
                        "coverage": json.dumps({"domain_exhausted": False}),
                        "witnesses": "[]",
                        "chemical_status": row["status"],
                        "chemical_witnesses": "[]",
                        "chemical_reference_compatible": False,
                        "chemical_domain_exhausted": False,
                        "chemical_coverage": json.dumps({"domain_exhausted": False}),
                        "modification_mediated": False,
                        "modified_form_explanation": False,
                        "unmodified_equivalence": False,
                    }
                )
                continue
            obs = observation(row)
            result = global_results[obs.observation_id]
            results.append(result)
            for alternative in by_norm.get(row["norm"], []):
                local, example = local_assessment(obs, alternative, settings, local_inputs["native_digest"])
                local_results.append(local)
                if not alternative["verified_omission"] or not local["distinguishes_reference"]:
                    continue
                # Peptide-level strongest_claim needs every observation, including other shards.
                # Retain all qualifying observation/locus owners until reporting aggregates them.
                example["package_global_status"] = result["status"]
                example["global_status"] = result["chemical_status"]
                example["chemical_reference_compatible"] = result["chemical_reference_compatible"]
                examples.write(json.dumps(example, sort_keys=True) + "\n")
            logger.info("Assessed {}: {} in {:.2f}s", obs.observation_id, result["status"], time.monotonic() - started)
    finally:
        examples.close()
        reinjection_index.finalize_reference(reference_path)
    pd.DataFrame(
        results,
        columns=[
            "norm",
            "observation_id",
            "run",
            "scan",
            "status",
            "reason",
            "coverage",
            "witnesses",
            "modification_mediated",
            "modified_form_explanation",
            "unmodified_equivalence",
            "chemical_status",
            "chemical_witnesses",
            "chemical_reference_compatible",
            "chemical_domain_exhausted",
            "chemical_coverage",
        ],
    ).to_parquet(directory / f"{shard:03d}.parquet", index=False)
    pd.DataFrame(
        local_results,
        columns=[
            "norm",
            "pair_id",
            "locus_id",
            "classification",
            "observation_id",
            "run",
            "scan",
            "status",
            "reason",
            "precursor_compatible",
            "distinguishes_reference",
            "local_distinguishing_ions",
            "allowed_forms",
            "precursor_forms",
            "searchable_interval",
            "digestion_reason",
            "package_status",
            "chemical_reference_compatible",
        ],
    ).to_parquet(directory / f"{shard:03d}_local.parquet", index=False)
    record(
        directory / f"{shard:03d}.json",
        {
            "complete": True,
            "observations": len(results),
            "local_assessments": len(local_results),
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "settings": asdict(settings),
            "reference_definition": numerical_reference_definition,
            "scientific_definitions": scientific_definitions,
            "catalogs_required": True,
            "reference": str(reference_path),
            "owner_partition": owner_path,
            "owner_input": source_path,
            "resource_counters": counters,
            "reference_failures": [],
            "local_inputs": local_input_path,
            "alternatives": alternatives_path,
        },
    )


def _merge_examples(paths: list[Path], output: Path) -> None:
    """Stream every observation/locus candidate without pre-aggregation diversity pruning."""
    with output.open("wb") as destination:
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, destination)


@app.command()
def merge(root: Annotated[Path, typer.Option()]) -> None:
    """Publish complete observation states and unpruned, streamed local example candidates."""
    stage = setup(root)
    inputs, settings = inputs_and_settings(root)
    scientific_definitions = screen.current_scientific_definitions()
    eligible = set(pd.read_parquet(root / "mapping" / "eligible.parquet")["norm"])
    expected = pd.read_parquet(
        root / "population" / "observations.parquet",
        columns=["norm", "observation_id", "run"],
        filters=[("arm", "==", "AN+"), ("accepted", "==", True)],
    )
    expected = expected[expected["norm"].isin(eligible)]
    chunks, locals_ = [], []
    owner_path = stage / "MASS_OWNER_INPUTS.json"
    owner_inputs = json.loads((stage / "MASS_OWNER_INPUTS.json").read_text())
    reference_path = stage / "catalog_reference.json"
    reinjection_index.reference_metadata(reference_path)
    _require(bool(owner_inputs["complete"]), "Mass owner inputs are incomplete")
    for shard in range(owner_inputs["shards"]):
        directory = stage / "catalog_assess"
        completed = json.loads((directory / f"{shard:03d}.json").read_text())
        _require(bool(completed["complete"]), "Unfinished spectral observation partition")
        _require(
            completed["settings"] == asdict(settings) and completed["scientific_definitions"] == scientific_definitions,
            "Spectral observation partition scientific definitions or settings differ",
        )
        _require(completed["catalogs_required"] is True, "Spectral partition requires complete catalogs")
        _require(
            completed["observations"] == owner_inputs["owner_counts"][shard],
            "Spectral partition lost owned observation states",
        )
        chunks.append(pd.read_parquet(directory / f"{shard:03d}.parquet"))
        locals_.append(pd.read_parquet(directory / f"{shard:03d}_local.parquet"))
    observations = pd.concat(chunks, ignore_index=True)
    _require(
        not observations["observation_id"].duplicated().any()
        and set(observations["observation_id"]) == set(expected["observation_id"]),
        "Spectral assessment observation ownership is incomplete or duplicated",
    )
    _require(set(observations["norm"]) == eligible, "Eligible peptides lack supporting spectral observation states")
    ownership = ["norm", "observation_id", "run"]
    _require(
        set(map(tuple, observations[ownership].to_numpy())) == set(map(tuple, expected[ownership].to_numpy())),
        "Spectral observation peptide/run ownership changed",
    )
    observations.sort_values(["norm", "observation_id"]).to_parquet(stage / "observations.parquet", index=False)
    local = pd.concat(locals_, ignore_index=True)
    local.to_parquet(stage / "local.parquet", index=False)
    _merge_examples(
        [stage / "catalog_assess" / f"{shard:03d}_examples.jsonl" for shard in range(owner_inputs["shards"])],
        stage / "examples.jsonl",
    )
    record(
        stage / "COMPLETE.json",
        {
            "complete": True,
            "observations": len(observations),
            "eligible_peptides": len(eligible),
            "states": observations["status"].value_counts().to_dict(),
            "local_states": local["status"].value_counts().to_dict(),
            "settings": asdict(settings),
            "scientific_definitions": scientific_definitions,
            "catalogs_required": True,
            "catalog_reference": str(reference_path),
            "owner_partition": str(owner_path),
            "catalog_policy": "Every reference partition requires a completed covering peptide catalog with frozen scientific definitions; missing catalogs never permit fallback absence.",
            "reference": inputs["references"]["baseline"],
            "reference_partition": json.loads((stage / "PARTITION.json").read_text()),
            "coverage": "all AN+ accepted observations of every eligible norm; no constraint borrowing; all reference partitions",
            "absence_policy": "Only complete_no_hit means exhausted allowed reference domain; invalid/incomplete remain separate.",
            "modification_flags": {
                "modified_form_explanation": "Any modification in accepted source or compatible reference form.",
                "modification_mediated": "Selected modified-token source seed differs from normalized source, or variable modification names/localizations differ. Shared fixed CAM alone is not mediated.",
                "unmodified_equivalence": "A compatible witness with neither source nor reference modifications; shared fixed-CAM equivalence is retained separately as modified_form_explanation.",
            },
            "rewrite_domain": "Current package CompositionReachability, depth-free; precursor and all observed source fragment constraints.",
            "reference_domain": "Frozen Trypsin/P, two missed cleavages, initiator-M clipping, every frozen modification placement; unsupported residue intervals excluded as outside frozen alphabet.",
            "chemical_domain": "Every frozen reference peptidoform passing package precursor/isotope and all owned source-fragment constraints, without the package backbone-rewrite nominal/graph restriction; complete finite domain.",
            "chemical_domain_exhausted_observations": int(observations["chemical_domain_exhausted"].sum()),
            "chemical_states": observations["chemical_status"].value_counts().to_dict(),
            "local_policy": "Retain every package-annotated measured peak, including multiple peaks per theoretical ion. Local observed ions must exclude every searchable precursor-compatible linked form; when none is precursor-compatible, independently require exclusion of every frozen searchable form. Precursor incompatibility alone never establishes local distinction.",
            "mass_units": "neutral daltons, m/z Th; isotope and ppm bounds from package",
            "coordinates": "zero-based half-open protein occurrences; cut0 is number of source residues before cleavage",
            "outputs": {
                name: str(stage / name) for name in ("observations.parquet", "local.parquet", "examples.jsonl")
            },
        },
    )


if __name__ == "__main__":
    app()
