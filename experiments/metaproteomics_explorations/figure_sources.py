"""Biological source groups used in full-catalogue peptide annotation.

Taxonomy describes sequence ancestry, not dietary origin or species-level FDR.
"""

from experiments.metaproteomics_explorations.isobaric_taxonomy import (
    _Taxonomy,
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


def _source_group(taxid: int, taxonomy: _Taxonomy) -> str:
    lineage = taxonomy.lineage(taxid)
    if lineage is not None:
        for root, group in _ROOTS:
            if root in lineage:
                return group
    return "unresolved"
