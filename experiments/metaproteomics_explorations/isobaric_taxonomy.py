"""All-hit NCBI attribution under the existing depth-two isobaric matching rules.

UniRef100's ``TaxID`` describes the cluster, not its representative organism. No
organism name, UHGP identifier, or precursor-only mass match supplies taxonomy.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

TAXONOMY_RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
_TAXONOMY_ID_PATTERN = re.compile(r"(?<!\S)TaxID=(\S*)")
_LINEAGE_CACHE_SIZE_TAXA = 65_536


@dataclass
class Taxonomy:
    parent: dict[int, int]
    rank: dict[int, str]
    name: dict[int, str]

    def lineage(self, taxid: int) -> tuple[int, ...] | None:
        """Root-first path, or unknown if ancestry or a requested rank's name is missing.

        Missing ranks are normal, and do not truncate the path. Missing parents,
        non-root self-links, and cycles are incomplete taxonomy, never resolved hits.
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
    """Keep parent links and only the scientific names used in the seven rank columns."""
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
    """Require one positive integer cluster TaxID token on every matching entry."""
    tokens = _TAXONOMY_ID_PATTERN.findall(header)
    if len(tokens) != 1 or not tokens[0].isascii() or not tokens[0].isdigit() or int(tokens[0]) <= 0:
        msg = f"Matching UniRef header must contain exactly one positive integer TaxID: {header!r}"
        raise ValueError(msg)
    return int(tokens[0])


def _common_ancestor(first: tuple[int, ...], second: tuple[int, ...]) -> int:
    common = 1
    for current, matched in zip(first, second, strict=False):
        if current != matched:
            break
        common = current
    return common


def _read_fasta_partition(path: Path, partition: int, partitions: int) -> Iterator[tuple[str, str]]:
    """Seek to a byte range and yield complete records whose headers start there."""
    size = path.stat().st_size
    start, end = size * partition // partitions, size * (partition + 1) // partitions
    if start == end:
        return
    with path.open("rb") as handle:
        # Inspect one boundary byte, not the preceding range. This keeps a header
        # starting exactly at start, but discards a partial UTF-8 line undecoded.
        if start:
            handle.seek(start - 1)
            handle.readline()
        header: str | None = None
        chunks: list[str] = []
        while header is not None or handle.tell() < end:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.startswith(b">"):
                if header is not None:
                    yield header, "".join(chunks)
                if offset >= end:
                    return
                header = line[1:].decode("utf-8").rstrip("\r\n")
                chunks = []
            elif header is not None:
                chunks.append(line.decode("utf-8").strip())
        if header is not None:
            yield header, "".join(chunks)
