"""Aggregate completed UHGP locus and observation evidence without counting loci as peptides."""

import json
import os
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(no_args_is_help=True)
MECHANISMS = ("local_substitution", "local_indel", "terminal_missing")
LABELS = {
    "local_substitution": "Local substitutions",
    "local_indel": "Insertion/deletion differences",
    "terminal_missing": "Terminal truncation/missing region",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _record(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def select_validation_example(examples: Iterable[dict], peptides: pd.DataFrame) -> dict:
    """Rank full observation/locus candidates only after complete peptide aggregation.

    Parameters
    ----------
    examples : iterable of dict
        All completed verified-omission, locally distinguishing observation/locus candidates.
    peptides : pandas.DataFrame
        Fresh completed clustering interpretation table indexed by ``norm``.

    Returns
    -------
    dict
        Deterministically selected qualifying example, with its global state preserved.
    """
    selected, selected_rank = None, None
    for example in examples:
        norm = example["norm"]
        if (
            norm not in peptides.index
            or not peptides.loc[norm, "any_verified_omission"]
            or (not example["distinguishes_reference"])
        ):
            continue
        peaks = set(example["peak_mz"])
        if not any(
            ion["observed_mz"] in peaks for form in example["local_distinguishing_ions"] for ion in form["ions"]
        ):
            continue
        rank = (
            not bool(peptides.loc[norm, "strongest_claim"]),
            len(norm),
            norm,
            example["locus_id"],
            example["observation_id"],
        )
        if selected_rank is None or rank < selected_rank:
            selected, selected_rank = example, rank
    if selected is None:
        raise ValueError("Clustering evidence has no qualifying publication example")
    return selected


def _plain(value: object) -> object:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if value is pd.NA or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return value


def _read_examples(path: Path) -> Iterator[dict]:
    """Read candidate examples with their measured spectra, one at a time."""
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def _example_data(root: Path, peptides: pd.DataFrame, loci: pd.DataFrame) -> dict:
    example = select_validation_example(_read_examples(root / "spectra/examples.jsonl"), peptides)
    pairs = pd.read_parquet(root / "alignments/pairs.parquet", filters=[("pair_id", "==", example["pair_id"])])
    selected = loci.loc[loci.locus_id.eq(example["locus_id"])]
    _require(len(pairs) == 1 and len(selected) == 1, "Selected example does not have unique alignment ownership")
    values = {"example": example, "pairs": pairs.iloc[0].to_dict(), "loci": selected.iloc[0].to_dict()}
    return {key: _plain(value) for key, value in values.items()}


def _any_by_norm(table: pd.DataFrame, flag: str, index: pd.Index) -> pd.Series:
    return cast("pd.Series", table.groupby("norm")[flag].any().reindex(index, fill_value=False).astype(bool))


def _summarize_peptide_evidence(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    actual_owners: dict,
    local: pd.DataFrame,
    loci: pd.DataFrame,
    observations: pd.DataFrame,
    output: Path,
    peptides: pd.DataFrame,
) -> None:
    peptides["locus_count"] = loci.groupby("norm").size().reindex(peptides.index, fill_value=0)
    peptides["valid_cluster_link"] = _any_by_norm(loci, "valid_link", peptides.index)
    _require(
        not (loci.verified_omission & ~loci.direct_member_assignment).any(),
        "Indirect UHGP100 membership cannot certify a UHGP90 locus omission",
    )
    peptides["direct_member_assignment"] = _any_by_norm(loci, "direct_member_assignment", peptides.index)
    for flag in MECHANISMS:
        loci[flag] &= loci.verified_omission
    for flag in ("interpretable", "verified_omission", *MECHANISMS):
        peptides[f"any_{flag}"] = _any_by_norm(loci, flag, peptides.index)
        peptides[f"all_{flag}"] = (
            loci.groupby("norm")[flag].all().reindex(peptides.index, fill_value=False).astype(bool)
        )
    package_positive = observations.witnesses.map(lambda value: bool(json.loads(value)))
    _require(
        not (
            observations.status.eq("complete_hit") & ~package_positive
            | observations.status.eq("complete_no_hit") & package_positive
        ).any(),
        "Package completion status contradicts retained witnesses",
    )
    observations["package_reference_compatible"] = package_positive
    chemical_positive = observations.chemical_witnesses.map(lambda value: bool(json.loads(value)))
    _require(
        bool(observations.chemical_reference_compatible.eq(chemical_positive).all()),
        "Chemical compatibility flags contradict retained witnesses",
    )
    observations["reference_compatible"] = observations.package_reference_compatible | chemical_positive
    observations["screen_incomplete"] = (
        ~observations.status.isin(["complete_hit", "complete_no_hit"]) | ~observations.chemical_domain_exhausted
    )
    peptides["reference_compatible"] = _any_by_norm(observations, "reference_compatible", peptides.index)
    peptides["incomplete_screening"] = _any_by_norm(observations, "screen_incomplete", peptides.index)
    peptides["no_spectrum_compatible_baseline"] = ~peptides.reference_compatible & ~peptides.incomplete_screening
    peptides["package_reference_compatible"] = _any_by_norm(
        observations, "package_reference_compatible", peptides.index
    )
    peptides["chemical_reference_compatible"] = _any_by_norm(
        observations, "chemical_reference_compatible", peptides.index
    )
    peptides["chemical_only_reference_explanation"] = (
        peptides.chemical_reference_compatible & ~peptides.package_reference_compatible
    )
    for flag in ("modification_mediated", "unmodified_equivalence", "modified_form_explanation"):
        observations[flag] &= observations.reference_compatible
        peptides[flag] = _any_by_norm(observations, flag, peptides.index)
    _require(
        not local.duplicated(["observation_id", "locus_id"]).any(), "Duplicated local observation/locus assessment"
    )
    _require(
        not any(actual_owners.get(row.observation_id) != row.norm for row in local.itertuples()),
        "Local assessment borrowed another peptide's observation",
    )
    local_verified = local.merge(
        loci[["norm", "locus_id", "verified_omission"]],
        on=["norm", "locus_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    _require(
        bool(local_verified["_merge"].eq("both").all()), "Local spectral evidence refers to an unassessed protein locus"
    )
    local_verified["distinguishing_verified_locus"] = (
        local_verified.distinguishes_reference & local_verified.verified_omission
    )
    peptides["distinguishing_verified_locus"] = _any_by_norm(
        local_verified, "distinguishing_verified_locus", peptides.index
    )
    peptides["strongest_claim"] = peptides.distinguishing_verified_locus & peptides.no_spectrum_compatible_baseline
    peptides["spectrally_ambiguous_or_insufficient"] = (
        ~peptides.distinguishing_verified_locus & ~peptides.reference_compatible
    )
    peptides.reset_index().to_parquet(output / "peptides.parquet", index=False)
    observations.to_parquet(output / "observations.parquet", index=False)


def _write_summary_tables(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    alignment: dict,
    exact: pd.DataFrame,
    loci: pd.DataFrame,
    observations: pd.DataFrame,
    output: Path,
    peptides: pd.DataFrame,
    population: pd.DataFrame,
    spectral: dict,
) -> int:
    an_plus = int(population.accepted_an_plus.sum())
    appended = len(exact)
    support = int(exact.exact_uhgp100_supported.sum())
    denominator = len(peptides)
    flow = []

    def add(label: str, count: int, total: int, domain: str) -> None:
        flow.append(
            {
                "stage": label,
                "peptides": int(count),
                "denominator": int(total),
                "denominator_population": domain,
                "fraction": float(count / total) if total else None,
            }
        )

    add("Accepted AN+ (PSM-derived)", an_plus, an_plus, "accepted AN+ distinct normalized peptides")
    add("Appended-assigned AN+", appended, an_plus, "accepted AN+ distinct normalized peptides")
    add("Exact UHGP-100 support", support, appended, "accepted appended-assigned AN+ peptides")
    add(
        "Exact full-baseline absence (eligible)",
        denominator,
        support,
        "exact UHGP100-supported appended-assigned AN+ peptides",
    )
    for label, flag in [
        ("Valid cluster link", "valid_cluster_link"),
        ("Interpretable locus (at least one)", "any_interpretable"),
        ("Verified omission (at least one)", "any_verified_omission"),
        ("Locally distinguishing verified locus", "distinguishing_verified_locus"),
        ("Strongest supported subset", "strongest_claim"),
        ("Reference-compatible explanation", "reference_compatible"),
        ("Modification-mediated explanation", "modification_mediated"),
        ("Unmodified peptidoform explanation", "unmodified_equivalence"),
        ("Ambiguous/insufficient local spectrum", "spectrally_ambiguous_or_insufficient"),
        ("Incomplete screening", "incomplete_screening"),
        ("AN+-exclusive (separate annotation)", "an_plus_exclusive"),
    ]:
        add(label, peptides[flag].sum(), denominator, "all eligible mechanism-analysis peptides, including unresolved")
    flow_table = pd.DataFrame(flow)
    flow_table.to_csv(output / "population_flow.csv", index=False)
    mechanism_rows = []
    mechanism_rows.extend(
        {
            "mechanism": flag,
            "at_least_one_locus": int(peptides[f"any_{flag}"].sum()),
            "all_assessed_loci": int(peptides[f"all_{flag}"].sum()),
            "denominator": denominator,
            "denominator_population": "all eligible peptides; classes overlap",
        }
        for flag in MECHANISMS
    )
    pd.DataFrame(mechanism_rows).to_csv(output / "mechanisms.csv", index=False)
    flags = [f"any_{flag}" for flag in MECHANISMS]
    overlaps = peptides.groupby(flags, dropna=False).size().rename("peptides").reset_index()
    overlaps["denominator"] = denominator
    overlaps.to_csv(output / "overlapping_memberships.csv", index=False)
    counts = {row["stage"]: row["peptides"] for row in flow}
    _record(
        output / "COUNTS.json",
        {
            "population_flow": counts,
            "eligible_denominator": denominator,
            "observation_assessments": len(observations),
            "locus_assessments": len(loci),
            "mechanism_memberships_overlap": True,
            "source_completions": {"alignment": alignment, "spectral": spectral},
        },
    )
    return denominator


@app.command()
def run(root: Path = typer.Option(...)) -> None:
    """Join completed evidence, emit denominator-bound tables and publication panels.

    Parameters
    ----------
    root : Path
        Isolated analysis root with completed population, mapping, linkage,
        alignment and observation-local spectral stages.
    """
    _require("SLURM_JOB_ID" in os.environ, "Population aggregation requires a SLURM allocation", error=RuntimeError)
    mapping = _load(root / "mapping/COMPLETE.json")
    alignment = _load(root / "alignments/COMPLETE.json")
    spectral = _load(root / "spectra/COMPLETE.json")
    _require(mapping["complete"] is True, "Cannot report incomplete exact mapping as absence")
    _require(
        alignment["status"] == "complete" and spectral["complete"] is True,
        "Alignment and spectral assessment stages have not completed",
    )
    population_complete = _load(root / "population/COMPLETE.json")
    _require(population_complete["complete"] is True, "Accepted population has not completed")
    inputs = _load(root / "population/INPUTS.json")
    acceptance_fields = ("reported_psm_probability_minimum", "probability_comparator", "probability_field")
    _require(
        all(inputs["acceptance"][key] == REPORTED_PSM_ACCEPTANCE[key] for key in acceptance_fields),
        "Clustering reporting requires the inclusive reported PSM probability acceptance policy",
    )
    output = root / "summary"
    output.mkdir(exist_ok=False)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "report.log")
    population = pd.read_parquet(root / "population/peptides.parquet")
    peptides = pd.read_parquet(root / "mapping/eligible.parquet").set_index("norm", verify_integrity=True)
    exact = pd.read_parquet(root / "mapping/peptides.parquet")
    loci = pd.read_parquet(
        root / "alignments/loci.parquet",
        columns=[
            "norm",
            "locus_id",
            "protein_id",
            "representative_id",
            "pair_id",
            "start0",
            "end0",
            "alignment_start0",
            "alignment_end0",
            "representative_start0",
            "representative_end0",
            "valid_link",
            "direct_member_assignment",
            "interpretable",
            "verified_omission",
            *MECHANISMS,
        ],
    )
    observations = pd.read_parquet(root / "spectra/observations.parquet")
    observations = observations.loc[observations.norm.isin(peptides.index)].copy()
    local = pd.read_parquet(root / "spectra/local.parquet")
    eligible = set(peptides.index)
    _require(
        set(observations.norm) <= eligible and set(loci.norm) <= eligible and (set(local.norm) <= eligible),
        "Evidence escaped the declared eligible population",
    )
    expected_owners = {}
    for batch in pq.ParquetFile(root / "population/observations.parquet").iter_batches(
        columns=["observation_id", "norm", "arm", "accepted", "appended_assignment"]
    ):
        table = batch.to_pandas()
        accepted = table.loc[
            table.norm.isin(eligible) & table.arm.eq("AN+") & table.accepted & table.appended_assignment
        ]
        expected_owners.update(zip(accepted.observation_id, accepted.norm, strict=True))
    actual_owners = dict(zip(observations.observation_id, observations.norm, strict=True))
    _require(
        not observations.observation_id.duplicated().any()
        and actual_owners == expected_owners
        and (set(observations.norm) == eligible),
        "Spectral assessment lost, duplicated or borrowed accepted observations",
    )
    _summarize_peptide_evidence(
        actual_owners=actual_owners, local=local, loci=loci, observations=observations, output=output, peptides=peptides
    )
    denominator = _write_summary_tables(
        alignment=alignment,
        exact=exact,
        loci=loci,
        observations=observations,
        output=output,
        peptides=peptides,
        population=population,
        spectral=spectral,
    )
    example_data = _example_data(root, peptides, loci)
    _record(output / "example_data.json", example_data)
    _record(
        output / "COMPLETE.json",
        {
            "complete": True,
            "eligible_peptides": denominator,
            "peptide_counts_not_locus_counts": True,
            "all_expected_observations_accounted": True,
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "scientific_coverage_complete": bool(
                spectral["scientific_coverage_complete"]
                and observations.status.isin(["complete_hit", "complete_no_hit"]).all()
                and observations.chemical_domain_exhausted.eq(other=True).all()
            ),
            "outputs": {
                path.name: str(path)
                for path in sorted(output.iterdir())
                if path.is_file() and path.name != "report.log"
            },
        },
    )
    logger.info("Reported {} eligible peptides, {} loci and {} owners", denominator, len(loci), len(observations))


if __name__ == "__main__":
    app()
