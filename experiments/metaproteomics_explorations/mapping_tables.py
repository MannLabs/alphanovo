"""Add taxonomic names and species peptide counts to Figure 5 tables.

Peptides with a completed taxonomic assignment are looked up in the configured
NCBI hierarchy. Their ancestor names and ranks are attached before distinct
peptides are counted by species and search source. Peptides without a resolved
assignment remain unassigned rather than being given a species name.
"""

from pathlib import Path

import pandas as pd

from experiments.metaproteomics_explorations import figure_sources, isobaric_taxonomy
from experiments.metaproteomics_explorations.validation import require


def rank_annotations(table: pd.DataFrame, preparation: dict) -> pd.DataFrame:
    """Attach source groups and the seven rank names and TaxIDs of each resolved LCA.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per peptide with its lowest common ancestor in ``taxid``
        (``0`` when unresolved) and a ``taxonomy_incomplete`` flag.
    preparation : dict
        Preparation record with ``references`` (``nodes``, ``names``) paths.

    Returns
    -------
    pandas.DataFrame
        ``table`` with ``source_group``, rank-name and rank-TaxID columns;
        unresolved peptides keep the ``unresolved`` source group and no ranks.
    """
    references = preparation["references"]
    taxonomy = isobaric_taxonomy.load_taxonomy(Path(references["nodes"]), Path(references["names"]))
    require(taxonomy.lineage(1) == (1,), "Taxonomy has no valid NCBI root")
    rows = []
    for raw_taxid in table.loc[table["taxid"].gt(0), "taxid"].unique():
        taxid = int(raw_taxid)
        lineage = taxonomy.lineage(taxid)
        require(lineage is not None, f"Completed LCA has invalid ancestry: {taxid}")
        row = {"taxid": taxid, "source_group": figure_sources._source_group(taxid, taxonomy)}
        for ancestor in lineage:
            rank = taxonomy.rank.get(ancestor)
            if rank in isobaric_taxonomy.TAXONOMY_RANKS:
                row[rank] = taxonomy.name[ancestor]
                row[f"{rank}_taxid"] = ancestor
        rows.append(row)
    ranks = [*isobaric_taxonomy.TAXONOMY_RANKS, *(f"{rank}_taxid" for rank in isobaric_taxonomy.TAXONOMY_RANKS)]
    annotations = pd.DataFrame(rows, columns=["taxid", "source_group", *ranks])
    result = table.merge(annotations, on="taxid", how="left", validate="m:1")
    result["source_group"] = result["source_group"].fillna("unresolved").astype("string")
    for rank in isobaric_taxonomy.TAXONOMY_RANKS:
        result[rank] = result[rank].astype("string")
        result[f"{rank}_taxid"] = result[f"{rank}_taxid"].astype("Int64")
    require(
        result.loc[result["taxonomy_incomplete"], ranks].isna().all().all(),
        "Incomplete peptide received resolved taxonomy",
    )
    return result


def species_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Count distinct peptides assigned to each species.

    Parameters
    ----------
    table : pandas.DataFrame
        One entry per normalized peptide, with source flags and taxonomic names.
        ``an_only_species`` may be unknown when the independent reference-only
        comparison has not been performed.

    Returns
    -------
    pandas.DataFrame
        Species with counts of reference-only, appended and total peptides.
        Every assigned species is retained, including those not shown in the figure.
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
    keys = ["species_taxid", *isobaric_taxonomy.TAXONOMY_RANKS]
    result = resolved.groupby(keys, dropna=False, as_index=False).agg(
        catalogue_peptides=("catalogue_only", "sum"),
        appended_peptides=("appended", "sum"),
        shared_assignments_peptides=("shared_assignments", "sum"),
        beyond_uhgp90_peptides=("beyond_uhgp90", "sum"),
        total_peptides=("norm", "size"),
        an_only_detected=("an_only_species", "first"),
    )
    return result.sort_values(["an_only_detected", "total_peptides"], ascending=[False, False])


def species_contributions(table: pd.DataFrame) -> pd.DataFrame:
    """Count distinct peptides per species with their source group and catalogue status.

    Parameters
    ----------
    table : pandas.DataFrame
        Peptide table from :func:`rank_annotations` with assignment flags and
        ``outside_catalogue``.

    Returns
    -------
    pandas.DataFrame
        :func:`species_counts` columns plus ``source_group`` and
        ``outside_catalogue_peptides``.
    """
    counts = species_counts(table)
    resolved = table.loc[table["species"].notna()]
    sources = resolved[["species_taxid", "source_group"]].drop_duplicates()
    require(not sources["species_taxid"].duplicated().any(), "One species has conflicting source groups")
    outside = resolved.groupby("species_taxid", as_index=False)["outside_catalogue"].sum()
    outside = outside.rename(columns={"outside_catalogue": "outside_catalogue_peptides"})
    return counts.merge(sources, on="species_taxid", how="left", validate="1:1").merge(
        outside, on="species_taxid", how="left", validate="1:1"
    )


DATA_NAMES = ("fig5_peptide_lca.parquet", "fig5_species_contributions.csv")
