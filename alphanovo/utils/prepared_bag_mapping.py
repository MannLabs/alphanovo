"""Find partially resolved peptides in proteins using fixed anchors and bags.

Inputs are integer query IDs paired with anchor-bag patterns and FASTA chunks
mapping protein record IDs to sequences. Letters outside brackets must match in
order; bracketed letters specify the residue counts in that interval, with their
order unresolved. For example, ``PEPT[AG]IDE`` allows either AG or GA in the bag.

Construction uses the existing anchor-bag matcher to choose a literal seed and
compile the remaining checks. Each scan locates those seeds, checks the other
fixed residues and each bag's exact composition, and yields each matching
query-ID/record-ID pair once. Identical compiled patterns share storage while
retaining every query ID. Patterns without sufficient anchors produce no hits.

Normalization collapses I and L by default. No mass-equivalent substitutions
are added, and matching does not establish digestion eligibility or spectrum
support. The reusable index stays read-only during scans; callers load and chunk
the FASTA and interpret the resulting protein matches.
"""

from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Self

import ahocorasick
import numpy as np

from alphanovo.utils.anchor_bag_matcher import (
    VERIFY_CHUNK_SIZE,
    FlatProteome,
    PreparedPattern,
    _verify,
    build_flat_proteome,
    parse_pattern,
    prepare_pattern,
)
from alphanovo.utils.peptides import normalize_peptide_sequence


def _freeze(values: array | np.ndarray, column_count: int = 1) -> np.ndarray:
    """Copy numeric storage into immutable bytes, not merely a write-disabled owner."""
    result = np.frombuffer(values.tobytes(), dtype=np.int64)
    return result if column_count == 1 else result.reshape(-1, column_count)


def _group_offsets(groups: array, group_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return group offsets and a stable permutation for packed group numbers."""
    values = np.frombuffer(groups, dtype=np.int64)
    offsets = np.empty(group_count + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(values, minlength=group_count), out=offsets[1:])
    return _freeze(offsets), np.argsort(values, kind="stable")


def _pack_verifier(prepared: PreparedPattern) -> tuple[bytes, array, array, bytearray]:
    """Encode complete verifier identity, including empty-bag lengths, without object graphs."""
    residues = array("q", (value for step in prepared.residue_steps for value in step))
    bags = array("q")
    bag_bytes = bytearray()
    for offset, length, bag in prepared.bag_steps:
        begin = len(bag_bytes)
        bag_bytes.extend(bag)
        bags.extend((offset, length, begin, len(bag_bytes)))
    seed = prepared.seed_anchor
    header = array("q", (prepared.total_length, prepared.seed_offset, len(seed), len(residues), len(bags)))
    key = b"".join((header.tobytes(), seed.encode("ascii"), residues.tobytes(), bags.tobytes(), bag_bytes))
    return key, residues, bags, bag_bytes


def _seed_id(seed: str, seed_ids: dict[str, int], seed_lengths: array, automaton: ahocorasick.Automaton) -> int:
    """Reuse a compiled seed or add it to the shared search automaton."""
    seed_id = seed_ids.get(seed)
    if seed_id is None:
        seed_id = len(seed_ids)
        seed_ids[seed] = seed_id
        seed_lengths.append(len(seed))
        automaton.add_word(seed, seed_id)
    return seed_id


def _append_bag_steps(bags: array, bag_bytes: bytearray, bag_steps: array, bag_residues: bytearray) -> None:
    """Append bag checks with offsets into the combined residue buffer."""
    byte_start = len(bag_residues)
    for offset, length, begin, end in np.frombuffer(bags, dtype=np.int64).reshape(-1, 4):
        bag_steps.extend((offset, length, byte_start + begin, byte_start + end))
    bag_residues.extend(bag_bytes)


def _matching_protein_records(
    prepared: PreparedPattern, seed_positions: np.ndarray, flat: FlatProteome
) -> Iterator[str]:
    """Verify seed occurrences in chunks and yield each matching protein once."""
    last_protein_index = -1
    for begin in range(0, seed_positions.size, VERIFY_CHUNK_SIZE):
        starts = seed_positions[begin : begin + VERIFY_CHUNK_SIZE] - prepared.seed_offset
        starts = starts[starts >= 0]
        matches = _verify(prepared, starts, flat.buffer)
        if matches.size == 0:
            continue
        protein_indices = np.searchsorted(flat.protein_starts, matches, side="right") - 1
        # Ordered matches let one index deduplicate proteins across chunks.
        for protein_index in np.unique(protein_indices):
            if protein_index != last_protein_index:
                last_protein_index = int(protein_index)
                yield flat.protein_ids[last_protein_index]


@dataclass(frozen=True, slots=True)
class PreparedBagIndex:
    """Store reusable anchor-bag searches and all their original query IDs.

    Construct an index with :meth:`build`. Seed selection and verification use
    the existing anchor-bag matcher without mass-equivalence expansion. Aliases
    with identical compiled verification steps share those steps, but retain
    all their query IDs. Unsearchable queries still contribute to ``query_count``.

    Persistent verification tables are NumPy views of immutable bytes. The
    integer-valued Aho-Corasick automaton is compiled only during construction
    and never modified during scanning. Both can be inherited copy-on-write by
    forkserver workers without traversing a per-query Python object graph.
    Each process converts a pattern's checks to Python objects once, when its
    seed first occurs, and reuses them for later reference chunks; the
    rarest-first residue order is taken from that first chunk.

    Attributes
    ----------
    query_count : int
        Number of input queries, including unsearchable queries.
    memory_bytes : int
        Packed table payload plus the automaton's reported node/link storage.
        Excludes Python object headers, construction scratch space, and per-scan
        proteome buffers, seed occurrences, and verification temporaries.
    """

    query_count: int
    memory_bytes: int
    _automaton: ahocorasick.Automaton
    _seed_lengths: np.ndarray
    _seed_offsets: np.ndarray
    _seed_patterns: np.ndarray
    _patterns: np.ndarray
    _residue_steps: np.ndarray
    _bag_steps: np.ndarray
    _bag_residues: np.ndarray
    _query_offsets: np.ndarray
    _query_ids: np.ndarray
    _max_pattern_length: int
    _prepared: dict[int, PreparedPattern]

    @classmethod
    def build(
        cls,
        queries: Iterable[tuple[int, str]],
        *,
        normalizer: Callable[[str], str] = normalize_peptide_sequence,
    ) -> Self:
        """Compile queries into a reusable, read-only seed and verification index.

        Parameters
        ----------
        queries : Iterable[tuple[int, str]]
            Unique signed 64-bit query IDs paired with anchor-bag patterns.
            The iterable is consumed once. Distinct IDs are retained even when
            their patterns normalize identically.
        normalizer : Callable[[str], str], optional
            Applied by ``parse_pattern`` to anchors and bag residues. Use the
            same normalization convention when scanning a reference.

        Returns
        -------
        PreparedBagIndex
            Compiled index with no retained parsed patterns or mutable counters.

        Raises
        ------
        ValueError
            If a query contains invalid bracket syntax, as in ``parse_pattern``.
        """
        automaton = ahocorasick.Automaton(ahocorasick.STORE_INTS)
        seed_ids: dict[str, int] = {}
        pattern_ids: dict[bytes, int] = {}
        seed_lengths = array("q")
        pattern_seeds = array("q")
        patterns = array("q")
        residue_steps = array("q")
        bag_steps = array("q")
        bag_residues = bytearray()
        query_patterns = array("q")
        query_ids = array("q")
        query_count = 0
        max_pattern_length = 0
        residue_counts = np.zeros(256, dtype=np.int64)

        for query_id, pattern in queries:
            query_count += 1
            prepared = prepare_pattern(parse_pattern(pattern, normalizer), residue_counts)
            if prepared is None:
                continue

            key, residues, bags, bag_bytes = _pack_verifier(prepared)
            pattern_id = pattern_ids.get(key)
            if pattern_id is None:
                pattern_id = len(pattern_ids)
                pattern_ids[key] = pattern_id
                pattern_seeds.append(_seed_id(prepared.seed_anchor, seed_ids, seed_lengths, automaton))
                residue_begin = len(residue_steps) // 2
                bag_begin = len(bag_steps) // 4
                residue_steps.extend(residues)
                _append_bag_steps(bags, bag_bytes, bag_steps, bag_residues)
                patterns.extend(
                    (
                        prepared.total_length,
                        prepared.seed_offset,
                        residue_begin,
                        len(residue_steps) // 2,
                        bag_begin,
                        len(bag_steps) // 4,
                    ),
                )
                max_pattern_length = max(max_pattern_length, prepared.total_length)
            query_patterns.append(pattern_id)
            query_ids.append(query_id)

        if seed_ids:
            automaton.make_automaton()
        seed_offsets, seed_patterns = _group_offsets(pattern_seeds, len(seed_ids))
        query_offsets, query_order = _group_offsets(query_patterns, len(pattern_ids))
        tables = (
            _freeze(seed_lengths),
            seed_offsets,
            _freeze(seed_patterns),
            _freeze(patterns, 6),
            _freeze(residue_steps, 2),
            _freeze(bag_steps, 4),
            np.frombuffer(bytes(bag_residues), dtype=np.uint8),
            query_offsets,
            _freeze(np.frombuffer(query_ids, dtype=np.int64)[query_order]),
        )
        memory_bytes = sum(table.nbytes for table in tables) + automaton.get_stats()["total_size"]
        return cls(query_count, memory_bytes, automaton, *tables, max_pattern_length, {})

    def iter_hits(
        self,
        fasta: Mapping[str, str],
        *,
        normalizer: Callable[[str], str] = normalize_peptide_sequence,
    ) -> Iterator[tuple[int, str]]:
        """Yield each matching query ID and protein record ID once.

        Parameters
        ----------
        fasta : Mapping[str, str]
            Protein record IDs and sequences. Identical sequences under distinct
            record IDs remain distinct matches.
        normalizer : Callable[[str], str], optional
            Reference normalizer passed to ``build_flat_proteome``. This should
            follow the normalization convention used to build the index.

        Yields
        ------
        tuple[int, str]
            Query ID and matching record ID. Repeated occurrences in a record
            produce one hit per query; output order is unspecified.

        Notes
        -----
        Each call flattens the reference once and scans it once for compiled
        seeds. Only patterns with an observed seed receive local verification
        views. Matching delegates exact residue and bag checks to the existing
        verifier, in bounded candidate chunks. No reverse hit map is built and
        the packed tables are not mutated, including when an iterator is
        abandoned.
        """
        if self._seed_lengths.size == 0 or not fasta:
            return
        flat = build_flat_proteome(fasta, normalizer, pad=self._max_pattern_length)
        positions = self._seed_positions(flat.buffer)

        for seed_id, occurrences in positions.items():
            seed_positions = np.frombuffer(occurrences, dtype=np.int64)
            pattern_start, pattern_stop = self._seed_offsets[seed_id : seed_id + 2]
            for pattern_id in self._seed_patterns[pattern_start:pattern_stop]:
                prepared = self._prepared.get(pattern_id)
                if prepared is None:
                    prepared = self._prepared_pattern(pattern_id, flat.residue_counts)
                    self._prepared[pattern_id] = prepared
                query_start, query_stop = self._query_offsets[pattern_id : pattern_id + 2]
                query_ids = self._query_ids[query_start:query_stop]
                for record_id in _matching_protein_records(prepared, seed_positions, flat):
                    for query_id in query_ids:
                        yield int(query_id), record_id

    def _prepared_pattern(self, pattern_id: int, residue_counts: np.ndarray) -> PreparedPattern:
        """Read one pattern's checks and test the rarest fixed residues first."""
        total_length, seed_offset, residue_start, residue_stop, bag_start, bag_stop = self._patterns[pattern_id]
        residue_steps = [
            (int(offset), int(residue)) for offset, residue in self._residue_steps[residue_start:residue_stop]
        ]
        residue_steps.sort(key=lambda step: residue_counts[step[1]])
        bag_steps = [
            (int(offset), int(length), self._bag_residues[begin:end])
            for offset, length, begin, end in self._bag_steps[bag_start:bag_stop]
        ]
        # _verify consumes only the checks; the seed is already matched.
        return PreparedPattern(int(total_length), "", int(seed_offset), residue_steps, bag_steps)

    def _seed_positions(self, buffer: np.ndarray) -> dict[int, array]:
        # Decode directly, avoiding a second intermediate bytes copy.
        text = str(buffer, "ascii")
        positions: dict[int, array] = {}
        for end, seed_id in self._automaton.iter(text):
            occurrences = positions.get(seed_id)
            if occurrences is None:
                occurrences = array("q")
                positions[seed_id] = occurrences
            occurrences.append(end + 1 - int(self._seed_lengths[seed_id]))
        return positions
