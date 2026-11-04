"""Biological source groups used in full-catalogue peptide annotation.

Taxonomy describes sequence ancestry, not dietary origin or species-level FDR.
"""

from experiments.metaproteomics_explorations.isobaric_taxonomy import (
    Taxonomy,
)

# Precedence matters: host, plants and fungi are also eukaryotes.
_ROOTS = (
    (9606, "human"),
    (33090, "plants"),
    (4751, "fungi"),
    (2, "microbial"),
    (2157, "microbial"),
    (10239, "viral"),
    (2759, "eukaryota"),
)


def source_group(taxid: int, taxonomy: Taxonomy) -> str:
    """Name the biological source group whose root lies in a taxon's lineage.

    Parameters
    ----------
    taxid : int
        NCBI taxonomy identifier of a peptide's lowest common ancestor.
    taxonomy : Taxonomy
        NCBI taxonomy used to resolve the lineage.

    Returns
    -------
    str
        The first matching group in ``_ROOTS`` order, or ``"unresolved"`` when the taxon has no
        lineage or no listed root.
    """
    lineage = taxonomy.lineage(taxid)
    if lineage is not None:
        for root, group in _ROOTS:
            if root in lineage:
                return group
    return "unresolved"
