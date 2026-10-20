"""Catalogue provenance and rank annotations used by Figure 5 mapping tables."""

from pathlib import Path

import pandas as pd

from experiments.metaproteomics_explorations import figure_sources, isobaric_taxonomy


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _rank_annotations(table: pd.DataFrame, preparation: dict) -> pd.DataFrame:
    references = preparation["references"]
    taxonomy = isobaric_taxonomy._load_taxonomy(Path(references["nodes"]), Path(references["names"]))
    _require(taxonomy.lineage(1) == (1,), "Taxonomy has no valid NCBI root")
    rows = []
    for raw_taxid in table.loc[table["taxid"].gt(0), "taxid"].unique():
        taxid = int(raw_taxid)
        lineage = taxonomy.lineage(taxid)
        _require(lineage is not None, f"Completed LCA has invalid ancestry: {taxid}")
        row = {"taxid": taxid, "source_group": figure_sources._source_group(taxid, taxonomy)}
        for ancestor in lineage:
            rank = taxonomy.rank.get(ancestor)
            if rank in isobaric_taxonomy.RANKS:
                row[rank] = taxonomy.name[ancestor]
                row[f"{rank}_taxid"] = ancestor
        rows.append(row)
    # Exactly one lineage traversal per unique completed LCA; incomplete known
    # LCAs never enter this cache or receive a biological source assignment.
    ranks = [*isobaric_taxonomy.RANKS, *(f"{rank}_taxid" for rank in isobaric_taxonomy.RANKS)]
    annotations = pd.DataFrame(rows, columns=["taxid", "source_group", *ranks])
    result = table.merge(annotations, on="taxid", how="left", validate="m:1")
    result["source_group"] = result["source_group"].fillna("unresolved").astype("string")
    for rank in isobaric_taxonomy.RANKS:
        result[rank] = result[rank].astype("string")
        result[f"{rank}_taxid"] = result[f"{rank}_taxid"].astype("Int64")
    _require(
        result.loc[result["taxonomy_incomplete"], ranks].isna().all().all(),
        "Incomplete peptide received resolved taxonomy",
    )
    return result


def species_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Count species-resolved distinct peptides, partitioned without overlap.

    Parameters
    ----------
    table : pandas.DataFrame
        Cohort or per-run peptide table with source flags and NCBI lineage columns.
        Nullable Boolean ``an_only_species`` values preserve an unperformed
        independent baseline comparison rather than asserting absence or support.

    Returns
    -------
    pandas.DataFrame
        All resolved species, including species omitted by the figure's display cap.
        These are descriptive peptide-support counts, not species-level FDR estimates.
    """
    if table["norm"].duplicated().any():
        raise ValueError("species counts require exactly one row per normalized peptide")
    if not table["catalogue_only"].eq(table["catalogue"] & ~table["appended"]).all():
        raise ValueError("AN+ count partitions disagree with memberships")
    if not pd.api.types.is_bool_dtype(table["an_only_species"].dtype):
        raise ValueError("species counts require Boolean or explicitly unknown baseline markers")
    resolved = table.loc[table["species"].notna()]
    if resolved.groupby("species_taxid")["an_only_species"].nunique(dropna=False).gt(1).any():
        raise ValueError("one species has conflicting baseline markers")
    keys = ["species_taxid", *isobaric_taxonomy.RANKS]
    result = resolved.groupby(keys, dropna=False, as_index=False).agg(
        catalogue_peptides=("catalogue_only", "sum"),
        appended_peptides=("appended", "sum"),
        shared_assignments_peptides=("shared_assignments", "sum"),
        beyond_uhgp90_peptides=("beyond_uhgp90", "sum"),
        total_peptides=("norm", "size"),
        an_only_detected=("an_only_species", "first"),
    )
    return result.sort_values(["an_only_detected", "total_peptides"], ascending=[False, False])


def _species_counts(table: pd.DataFrame) -> pd.DataFrame:
    counts = species_counts(table)
    resolved = table.loc[table["species"].notna()]
    sources = resolved[["species_taxid", "source_group"]].drop_duplicates()
    _require(not sources["species_taxid"].duplicated().any(), "One species has conflicting source groups")
    outside = resolved.groupby("species_taxid", as_index=False)["outside_catalogue"].sum()
    outside = outside.rename(columns={"outside_catalogue": "outside_catalogue_peptides"})
    return counts.merge(sources, on="species_taxid", how="left", validate="1:1").merge(
        outside, on="species_taxid", how="left", validate="1:1"
    )


DATA_NAMES = ("fig5_peptide_lca.parquet", "fig5_species_contributions.csv", "fig5_species_contributions_by_run.csv")
