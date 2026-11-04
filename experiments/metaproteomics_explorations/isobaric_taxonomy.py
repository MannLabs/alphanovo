"""All-hit NCBI attribution under depth-one isobaric matching.

A peptide matches a protein when its I/L-normalized sequence occurs there
exactly or after one substitution of an unmodified residue by a residue of
equivalent mass.

UniRef100's ``TaxID`` describes the cluster, not its representative organism. No
organism name, UHGP identifier, or precursor-only mass match supplies taxonomy.
"""

import re
from dataclasses import dataclass
from pathlib import Path

TAXONOMY_RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
_TAXONOMY_ID_PATTERN = re.compile(r"(?<!\S)TaxID=(\S*)")
LINEAGE_CACHE_SIZE_TAXA = 65_536


@dataclass
class Taxonomy:
    """NCBI parent links with the ranks and scientific names of the seven reported ranks.

    Attributes
    ----------
    parent : dict[int, int]
        Parent TaxID of every node.
    rank : dict[int, str]
        Reported rank of nodes at one of ``TAXONOMY_RANKS``.
    name : dict[int, str]
        Scientific names of the ranked nodes.
    """

    parent: dict[int, int]
    rank: dict[int, str]
    name: dict[int, str]

    def lineage(self, taxid: int) -> tuple[int, ...] | None:
        """Return the root-first lineage of a TaxID.

        Missing ranks are normal and do not truncate the path. Missing parents,
        non-root self-links and cycles are incomplete taxonomy, never resolved hits.

        Parameters
        ----------
        taxid : int
            NCBI TaxID.

        Returns
        -------
        tuple of int or None
            TaxIDs from the root to ``taxid``, or None when the ancestry or a
            ranked node's scientific name is missing.
        """
        path: list[int] = []
        visited: set[int] = set()
        while taxid not in visited:
            parent = self.parent.get(taxid)
            if parent is None or (taxid in self.rank and taxid not in self.name):
                return None
            path.append(taxid)
            if taxid == 1:
                return tuple(reversed(path)) if parent == 1 else None
            visited.add(taxid)
            taxid = parent
        return None


def load_taxonomy(nodes: Path, names: Path) -> Taxonomy:
    """Load NCBI parent links and the scientific names of the seven reported ranks.

    Parameters
    ----------
    nodes, names : Path
        NCBI ``nodes.dmp`` and ``names.dmp`` files.

    Returns
    -------
    Taxonomy
        Parent links, reported ranks (``superkingdom`` reported as ``domain``)
        and scientific names.
    """
    parent: dict[int, int] = {}
    rank: dict[int, str] = {}
    with nodes.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split("|", 3)
            try:
                taxid, parent_taxid = int(fields[0]), int(fields[1])
                ncbi_rank = fields[2].strip()
            except (ValueError, IndexError) as exc:
                msg = f"Malformed NCBI nodes record at {nodes}:{line_number}"
                raise ValueError(msg) from exc
            if taxid <= 0 or parent_taxid <= 0 or taxid in parent:
                msg = f"Invalid or duplicate NCBI taxid at {nodes}:{line_number}"
                raise ValueError(msg)
            parent[taxid] = parent_taxid
            output_rank = "domain" if ncbi_rank == "superkingdom" else ncbi_rank
            if output_rank in TAXONOMY_RANKS:
                rank[taxid] = output_rank
    scientific_names: dict[int, str] = {}
    with names.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split("|", 4)
            try:
                taxid = int(fields[0])
                scientific = fields[3].strip() == "scientific name"
            except (ValueError, IndexError) as exc:
                msg = f"Malformed NCBI names record at {names}:{line_number}"
                raise ValueError(msg) from exc
            if scientific and taxid in rank:
                name = fields[1].strip()
                if not name or (taxid in scientific_names and scientific_names[taxid] != name):
                    msg = f"Missing or conflicting scientific name at {names}:{line_number}"
                    raise ValueError(msg)
                scientific_names[taxid] = name
    return Taxonomy(parent, rank, scientific_names)


def uniref_taxonomy_id(header: str) -> int:
    """Read the cluster TaxID of a UniRef100 header.

    Parameters
    ----------
    header : str
        FASTA header without ``>``.

    Returns
    -------
    int
        The single positive ``TaxID=`` value; any other form raises.
    """
    tokens = _TAXONOMY_ID_PATTERN.findall(header)
    if len(tokens) != 1 or not tokens[0].isascii() or not tokens[0].isdigit() or int(tokens[0]) <= 0:
        msg = f"Matching UniRef header must contain exactly one positive integer TaxID: {header!r}"
        raise ValueError(msg)
    return int(tokens[0])


def common_ancestor(first: tuple[int, ...], second: tuple[int, ...]) -> int:
    """Return the deepest TaxID shared by two root-first lineages.

    Parameters
    ----------
    first, second : tuple of int
        Root-first lineages from :meth:`Taxonomy.lineage`.

    Returns
    -------
    int
        Last TaxID of the common prefix, or the root ``1``.
    """
    common = 1
    for current, matched in zip(first, second, strict=False):
        if current != matched:
            break
        common = current
    return common
