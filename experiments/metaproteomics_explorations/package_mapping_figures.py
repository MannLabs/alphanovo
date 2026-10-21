"""Build figure tables from peptide-to-protein matches and taxonomy.

Inputs contain each distinct accepted peptide, its matching references and
whether those searches finished. Matching protein taxa are summarized by their
lowest shared taxonomic ancestor. Outputs include source/species counts and
separate summaries of positive matches, completed searches with no match, and
unfinished searches.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from loguru import logger

from alphanovo.utils import relations
from experiments.metaproteomics_explorations import isobaric_taxonomy, mapping_contract
from experiments.metaproteomics_explorations.mapping_tables import DATA_NAMES, _rank_annotations, _species_counts
from experiments.metaproteomics_explorations.package_mapping_queries import SEQUENCE_MATCHING_RELATION

BOOLEAN_COLUMNS = (
    "catalogue",
    "appended",
    "population_coverage_complete",
    "search_complete",
    "taxonomy_complete",
    "uniref_hit",
    "uhgp90_hit",
    "human_hit",
    "uniref_search_complete",
    "uhgp_search_complete",
    "host_crap_present",
    "host_crap_search_complete",
)


def exclusive_source_assignments(table: pd.DataFrame) -> pd.DataFrame:
    """Assign peptides with human-reference matches to the human source group.

    Parameters
    ----------
    table : pandas.DataFrame
        One record per distinct accepted normalized peptide, with ``human_hit``
        and its shared-ancestor ``source_group``.

    Returns
    -------
    pandas.DataFrame
        Input columns plus ``exclusive_source_group``. Peptides with a human
        match are assigned to human; other source groups remain unchanged.
    """
    if table["norm"].isna().any() or table["norm"].duplicated().any():
        raise ValueError("Exclusive source assignments require distinct normalized peptides")
    if not pd.api.types.is_bool_dtype(table["human_hit"]) or table["human_hit"].isna().any():
        raise ValueError("Exclusive source assignments require explicit human-hit evidence")
    result = table.copy()
    result["exclusive_source_group"] = result["source_group"].mask(result["human_hit"], "human")
    return result


def supplementary_mapping_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Count matched peptides, completed searches with no match and unfinished searches.

    Parameters
    ----------
    table : pandas.DataFrame
        Distinct accepted peptides with reference-match and completion flags.

    Returns
    -------
    pandas.DataFrame
        Peptide counts for any reference and for UniRef100. A known positive
        match is counted even if other searches remain unfinished.
    """
    if table["norm"].isna().any() or table["norm"].duplicated().any():
        raise ValueError("Mapping summary requires distinct normalized peptides")
    records = []
    for definition, present, complete in (
        (
            "any_reference",
            table["uniref_hit"] | table["uhgp90_hit"] | table["host_crap_present"],
            table["search_complete"],
        ),
        ("uniref100", table["uniref_hit"], table["uniref_search_complete"]),
    ):
        for state, selected in (
            ("mapped", present),
            ("unmapped", ~present & complete),
            ("incomplete_search", ~present & ~complete),
        ):
            records.append(
                {
                    "definition": definition,
                    "state": state,
                    "distinct_peptides": int(selected.sum()),
                    "incomplete_search_peptides": int((selected & ~complete).sum()),
                }
            )
    return pd.DataFrame(records)


def supplementary_source_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Compare shared-ancestor source assignments with human-first assignments.

    Parameters
    ----------
    table : pandas.DataFrame
        Distinct peptides with taxonomic assignments and human-match flags.

    Returns
    -------
    pandas.DataFrame
        Assignment method, source group and distinct-peptide count. Broad
        taxonomic assignments, missing UniRef hits and unfinished searches
        remain separate.
    """
    table = exclusive_source_assignments(table)
    reasons = table["status"].map(
        {
            "complete_no_hit": "no_uniref_hit",
            "complete_hit": "broad_lca",
            "incomplete_search_known_hits": "incomplete_evidence",
            "incomplete_search_no_known_hits": "incomplete_evidence",
            "incomplete_taxonomy": "incomplete_evidence",
        }
    )
    counts = []
    for assignment, column in (("All-hit LCA", "source_group"), ("Human first", "exclusive_source_group")):
        groups = table[column].mask(table[column].eq("unresolved"), reasons)
        if groups.isna().any():
            raise ValueError("Exclusive source partition contains unknown unresolved evidence")
        summary = groups.value_counts().rename_axis("source_group").reset_index(name="distinct_peptides")
        summary.insert(0, "assignment", assignment)
        counts.append(summary)
    return pd.concat(counts, ignore_index=True)


def _read_completed(prepared: Path, reduced: Path) -> tuple[dict, dict, dict]:
    preparation_path = prepared / "PREPARATION.json"
    reduction_path = reduced / "REDUCTION.json"
    preparation = mapping_contract.read_json(preparation_path)
    reduction = mapping_contract.read_json(reduction_path)
    if preparation["complete"] is not True or reduction["complete"] is not True:
        raise ValueError("Figure tables require completed query preparation and reference searches")
    inputs = mapping_contract.read_json(preparation["cohort_input_manifest"])
    return preparation, reduction, inputs


def _read_result(reduction: dict, name: str) -> pd.DataFrame:
    return pd.read_parquet(Path(reduction["files"][name]))


def _annotate_assignments(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    result["catalogue_only"] = result["catalogue"] & ~result["appended"]
    result["shared_assignments"] = result["catalogue"] & result["appended"]
    result["an_only_species"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["beyond_uhgp90"] = (
        result["uniref_hit"]
        & result["population_coverage_complete"]
        & result["uhgp_search_complete"]
        & ~result["uhgp90_hit"]
    )
    return result


def _validate_population(table: pd.DataFrame, memberships: pd.DataFrame, inputs: dict) -> None:
    population = inputs["population"]
    if table["norm"].isna().any() or table["norm"].duplicated().any() or len(table) != population["peptide_count"]:
        raise ValueError("Package peptide table changed the augmented-search population")
    if int(table["owner_count"].sum()) != population["accepted_psms"] or not table["owner_count"].gt(0).all():
        raise ValueError("Package peptide table lost accepted spectral observations")
    if not table["population_coverage_complete"].all():
        raise ValueError("Package mapping does not cover the complete accepted population")
    queries = pd.read_parquet(Path(inputs["queries"]))
    flags = ["catalogue", "appended"]
    expected = queries.set_index("norm")[flags].sort_index()
    actual = table.set_index("norm")[flags].sort_index()
    if not expected.equals(actual):
        raise ValueError("Package mapping changed catalogue/appended memberships")
    census = pd.read_parquet(Path(inputs["evidence"]))
    if memberships.duplicated(["sample", "norm"]).any():
        raise ValueError("Package mapping duplicated per-run peptide membership")
    membership_columns = ["sample", "norm", *flags]
    observed_memberships = memberships[membership_columns].set_index(["sample", "norm"]).sort_index()
    expected_memberships = census[membership_columns].set_index(["sample", "norm"]).sort_index()
    if not observed_memberships.equals(expected_memberships):
        raise ValueError("Package mapping changed within-run identification membership")


def _validate_attribution(table: pd.DataFrame) -> None:
    for column in BOOLEAN_COLUMNS:
        if not pd.api.types.is_bool_dtype(table[column].dtype) or table[column].isna().any():
            raise ValueError(f"Missing or invalid completion field: {column}")
    for name in ("known_hit_lca", "all_hit_lca"):
        table[name] = pd.to_numeric(table[name], errors="raise").astype("Int64")
        if not table[name].dropna().gt(0).all():
            raise ValueError(f"Nonpositive taxonomic identifier: {name}")
    complete = table["search_complete"] & table["taxonomy_complete"]
    if not table["known_hit_lca"].where(complete).fillna(0).eq(table["all_hit_lca"].fillna(0)).all():
        raise ValueError("Package attribution bypassed search/taxonomy completeness")
    if not table["taxonomy_complete"].eq(table["invalid_taxid_count"].eq(0)).all():
        raise ValueError("Invalid taxonomy evidence was discarded")
    statuses = [
        mapping_contract.result_status(search_complete=search, taxonomy_complete=taxonomy, has_hits=hit)
        for search, taxonomy, hit in zip(
            table["search_complete"], table["taxonomy_complete"], table["uniref_hit"], strict=True
        )
    ]
    if table["status"].tolist() != statuses:
        raise ValueError("Package outcome labels contradict the retained evidence")


def _atomic_parquet(table: pd.DataFrame, destination: Path) -> None:
    with TemporaryDirectory(prefix="figure5-table-publication-") as temporary:
        staged = Path(temporary) / destination.name
        table.to_parquet(staged, index=False)
        relations._publish(staged, destination)


def build_figure_data(prepared: Path, reduced: Path, output: Path) -> dict:
    """Write taxonomic figure tables for accepted peptides from the augmented search.

    Parameters
    ----------
    prepared : Path
        Query preparation directory.
    reduced : Path
        Directory containing summarized protein matches and taxonomy.
    output : Path
        Output directory for the figure tables.

    Returns
    -------
    dict
        Figure-table paths and counts for the same accepted-peptide population.
    """
    preparation, reduction, inputs = _read_completed(prepared, reduced)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in (*DATA_NAMES, "DATA.json")):
        raise ValueError("Figure data destination already contains scientific results")
    table = _read_result(reduction, "peptide_maps.parquet")
    memberships = _read_result(reduction, "memberships.parquet")
    population = inputs["population"]
    _validate_attribution(table)
    _validate_population(table, memberships, inputs)
    logger.info("Validated {} distinct AN+ peptides and {} accepted PSMs", len(table), int(table["owner_count"].sum()))
    table["taxonomy_incomplete"] = ~(table["search_complete"] & table["taxonomy_complete"])
    table["taxid"] = table["all_hit_lca"].fillna(0).astype("int64")
    table = _annotate_assignments(_rank_annotations(table, preparation))
    complete_absence = (
        table["population_coverage_complete"]
        & table["uhgp_search_complete"]
        & ~table["uhgp90_hit"]
        & table["host_crap_search_complete"]
        & ~table["host_crap_present"]
    )
    table["outside_catalogue"] = table["uniref_hit"] & complete_absence
    table["outside_catalogue_status"] = pd.Series("incomplete_exclusion", index=table.index, dtype="string")
    table.loc[complete_absence & ~table["uniref_hit"], "outside_catalogue_status"] = "no_known_uniref_hit"
    table.loc[table["outside_catalogue"], "outside_catalogue_status"] = "outside_catalogue"
    table.loc[table["uhgp90_hit"] | table["host_crap_present"], "outside_catalogue_status"] = "catalogue_present"
    cohort_counts = _species_counts(table)
    _atomic_parquet(table, output / "fig5_peptide_lca.parquet")
    cohort_counts.to_csv(output / "fig5_species_contributions.csv", index=False)
    record = {
        "schema": "package_mapping_figure_data",
        "scientific_model": SEQUENCE_MATCHING_RELATION,
        "complete": True,
        "execution_complete": True,
        "population": population,
        "inputs": {
            "preparation": str(Path(prepared / "PREPARATION.json").resolve()),
            "reduction": str(Path(reduced / "REDUCTION.json").resolve()),
            "cohort": preparation["cohort_input_manifest"],
        },
        "outputs": {name: str(Path(output / name).resolve()) for name in DATA_NAMES},
        "source_group_counts": table["source_group"].value_counts().to_dict(),
        "rank_resolution_totals": {rank: int(table[rank].notna().sum()) for rank in isobaric_taxonomy.TAXONOMY_RANKS},
        "denominator": len(table),
        "psm_denominator": int(table["owner_count"].sum()),
        "baseline_comparison": "not_performed",
        "semantics": {
            "population": "All accepted augmented AN+ search identifications, including catalogue and appended assignments.",
            "taxonomy": "All package-mode hits from every observation union to the cohort peptide LCA; incomplete search or taxonomy remains unresolved.",
            "human_hit": "Any positive human-reference hit, valid human-lineage UniRef hit or UniRef representative with a _HUMAN organism code; retained separately from the all-hit LCA for supplemental priority assignment.",
            "baseline": "No AN- mapping or species-support comparison. Nullable AN-only flags are unassessed, not false evidence of absence or support.",
            "per_run": "Unique local sample/peptide memberships use the cohort peptide taxonomy and local catalogue/appended flags.",
            "outside_catalogue": "Positive UniRef evidence requires complete absence from UHGP, human and cRAP before catalogue exclusion is asserted.",
        },
    }
    mapping_contract.write_json(output / "DATA.json", record)
    return record
