"""Derive publication taxonomy tables from complete package-mapping outcomes."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from loguru import logger

from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import isobaric_taxonomy
from experiments.metaproteomics_explorations import mapping_contract as runner
from experiments.metaproteomics_explorations.mapping_tables import DATA_NAMES, _rank_annotations, _species_counts
from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY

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


OUTPUT_NAMES = (*DATA_NAMES, "peptides_by_run.parquet", "mapping_by_assignment.csv")


def exclusive_source_assignments(table: pd.DataFrame) -> pd.DataFrame:
    """Assign human-positive peptides first without changing their LCA ancestry.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per accepted normalized peptide, including ``human_hit`` and
        the original complete all-hit-LCA ``source_group``.

    Returns
    -------
    pandas.DataFrame
        Unchanged input columns plus ``exclusive_source_group``. Any positive
        human-reference, human-lineage UniRef or human-representative hit takes
        precedence; remaining peptides retain their LCA source group, including
        unresolved evidence.
    """
    if table["norm"].isna().any() or table["norm"].duplicated().any():
        raise ValueError("Exclusive source assignments require distinct normalized peptides")
    if not pd.api.types.is_bool_dtype(table["human_hit"]) or table["human_hit"].isna().any():
        raise ValueError("Exclusive source assignments require explicit human-hit evidence")
    result = table.copy()
    result["exclusive_source_group"] = result["source_group"].mask(result["human_hit"], "human")
    return result


def supplementary_mapping_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Count positive mapping, complete absence and incomplete no-hit evidence.

    Parameters
    ----------
    table : pandas.DataFrame
        Distinct accepted peptide outcomes with all reference-presence and
        reference-search-completion flags retained.

    Returns
    -------
    pandas.DataFrame
        Counts for ``any_reference`` and ``uniref100``. Positive evidence is
        mapped even when remaining search evidence is incomplete; the separate
        incomplete-search count makes that qualification available to captions.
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
    """Compare all-hit-LCA and human-first assignments over the same population.

    Parameters
    ----------
    table : pandas.DataFrame
        Distinct peptide LCA outcomes with retained positive human evidence.

    Returns
    -------
    pandas.DataFrame
        ``assignment``, ``source_group`` and ``distinct_peptides``. Unresolved
        LCA groups retain explicit broad-LCA, no-UniRef-hit and incomplete reasons.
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
    preparation = runner.read_json(preparation_path)
    reduction = runner.read_json(reduction_path)
    for record, schemas in (
        (preparation, {"package_mapping_preparation/v1"}),
        (reduction, {"package_mapping_reduction/v1"}),
    ):
        if record["schema"] not in schemas or record["scientific_model"] != MODEL or not record["complete"]:
            raise ValueError("Package figures require complete, correctly labelled package mapping results")
    if preparation["policy"] != POLICY:
        raise ValueError("Package matching policy differs from this figure adapter")
    if reduction["preparation"] != str(Path(preparation_path).resolve()):
        raise ValueError("Reduction belongs to another query preparation")
    inputs = runner.read_json(preparation["cohort_input_manifest"])
    return preparation, reduction, inputs


def _read_result(reduced: Path, reduction: dict, name: str) -> pd.DataFrame:
    record = reduction["files"][name]
    if Path(record).resolve() != (reduced / name).resolve():
        raise ValueError(f"Unexpected package result path: {name}")
    return pd.read_parquet(Path(record))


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
        runner.result_status(search_complete=search, taxonomy_complete=taxonomy, has_hits=hit)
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
        files._publish(staged, destination)


def build_figure_data(prepared: Path, reduced: Path, output: Path) -> dict:
    """Build complete AN+ figure tables without assessing AN- species support.

    Parameters
    ----------
    prepared : pathlib.Path
        Completed package-query preparation directory.
    reduced : pathlib.Path
        Completed package result directory covering all declared references.
    output : pathlib.Path
        Fresh destination for figure tables and their completion manifest.

    Returns
    -------
    dict
        Provenance-bound data completion with the unchanged AN+ denominator.
    """
    preparation, reduction, inputs = _read_completed(prepared, reduced)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in (*OUTPUT_NAMES, "DATA.json")):
        raise ValueError("Figure data destination already contains scientific results")
    table = _read_result(reduced, reduction, "peptide_maps.parquet")
    memberships = _read_result(reduced, reduction, "memberships.parquet")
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
    mapped = table.drop(columns=["catalogue", "appended", "catalogue_only", "shared_assignments"])
    local = _annotate_assignments(memberships.merge(mapped, on="norm", how="left", validate="m:1"))
    run_counts = []
    for sample, group in local.groupby("sample", sort=True):
        counts = _species_counts(group)
        counts.insert(0, "sample", sample)
        run_counts.append(counts)
    by_assignment = []
    for label, selected in (
        ("catalogue_only", table["catalogue_only"]),
        ("appended", table["appended"]),
    ):
        for status, count in table.loc[selected, "status"].value_counts().items():
            by_assignment.append({"assignment": label, "status": status, "distinct_peptides": int(count)})
    _atomic_parquet(table, output / "fig5_peptide_lca.parquet")
    _atomic_parquet(local, output / "peptides_by_run.parquet")
    cohort_counts.to_csv(output / "fig5_species_contributions.csv", index=False)
    run_table = (
        pd.concat(run_counts, ignore_index=True)
        if run_counts
        else cohort_counts.iloc[:0].assign(sample=pd.Series(dtype="string"))
    )
    run_table.to_csv(output / "fig5_species_contributions_by_run.csv", index=False)
    pd.DataFrame(by_assignment, columns=["assignment", "status", "distinct_peptides"]).to_csv(
        output / "mapping_by_assignment.csv", index=False
    )
    record = {
        "schema": "package_mapping_figure_data/v1",
        "scientific_model": MODEL,
        "complete": True,
        "execution_complete": True,
        "population": population,
        "inputs": {
            "preparation": str(Path(prepared / "PREPARATION.json").resolve()),
            "reduction": str(Path(reduced / "REDUCTION.json").resolve()),
            "cohort": preparation["cohort_input_manifest"],
        },
        "outputs": {name: str(Path(output / name).resolve()) for name in OUTPUT_NAMES},
        "source_group_counts": table["source_group"].value_counts().to_dict(),
        "rank_resolution_totals": {rank: int(table[rank].notna().sum()) for rank in isobaric_taxonomy.RANKS},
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
    runner.write_json(output / "DATA.json", record)
    return record
