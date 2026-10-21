"""Find peptide substrings in protein records while preserving query identity.

Build an index from integer query IDs and peptide sequences, then reuse it for
successive FASTA chunks supplied as mappings of record IDs to protein sequences.
Construction normalizes the peptides, combines identical normalized strings in
one Aho-Corasick multi-pattern search index, and keeps every original query ID.
Scanning normalizes each protein and yields each matching query-ID/record-ID
pair once, even when the peptide occurs repeatedly in that protein.

By default, normalization collapses I and L. Matching adds no mass-equivalent
substitutions, ambiguous residue bags, digestion or spectrum-evidence checks.
The index is read-only during scans and can be inherited by parallel workers;
FASTA loading, chunking and downstream interpretation belong to the caller.
"""

from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from sys import getsizeof

import ahocorasick

from alphanovo.utils.peptides import normalize_peptide_sequence


@dataclass(frozen=True, slots=True, eq=False)
class PreparedSequenceIndex:
    """Store reusable peptide searches and the query IDs behind each sequence.

    Attributes
    ----------
    query_count : int
        Number of input queries, including queries that normalize to an empty
        string and therefore cannot match.
    memory_bytes : int
        Estimated persistent storage in bytes, calculated once at construction.
        Includes the native automaton, immutable query ID buffers and their views;
        excludes the small index wrapper and interpreter allocator overhead.

    Notes
    -----
    Construct indices with :meth:`build`. Query identifiers are unique signed
    64-bit integers. Normalization aliases share
    one automaton key, but retain all their query identifiers. Query strings and
    Python query collections are not retained after construction.

    Query ID buffers have immutable ``bytes`` backing, not merely a read-only view
    over mutable storage. Matching does not mutate the compiled index. A clean
    forkserver can build this index once and let workers inherit its storage;
    no worker-side reconstruction is needed. The native automaton is private
    and must not be modified by callers.
    """

    query_count: int
    memory_bytes: int
    _automaton: ahocorasick.Automaton | None = field(repr=False)
    _query_offsets: memoryview = field(repr=False)
    _query_ids: memoryview = field(repr=False)

    @classmethod
    def build(
        cls,
        queries: Iterable[tuple[int, str]],
        *,
        normalizer: Callable[[str], str] = normalize_peptide_sequence,
    ) -> "PreparedSequenceIndex":
        """Compile a streamed collection of identified peptide queries.

        Parameters
        ----------
        queries : Iterable[tuple[int, str]]
            Unique integer query identifiers and their peptide sequences. The
            iterable is consumed once. Identical sequences with distinct IDs
            remain distinct queries.
        normalizer : Callable[[str], str], optional
            Transformation applied to each peptide. Supply the same
            transformation to :meth:`iter_hits` when scanning proteins.

        Returns
        -------
        PreparedSequenceIndex
            Reusable multi-pattern search index with immutable buffers mapping
            each normalized sequence to every query ID that supplied it.
        """
        automaton = ahocorasick.Automaton(ahocorasick.STORE_INTS)
        query_counts = array("Q")
        sequence_groups = array("Q")
        input_query_ids = array("q")
        query_count = 0
        for position, (query_id, sequence) in enumerate(queries):
            if not isinstance(sequence, str):
                msg = f"queries must contain only str sequences; received {type(sequence).__name__} at position {position}"
                raise TypeError(msg)
            query_count += 1
            normalized = normalizer(sequence)
            if not normalized:
                continue
            group = automaton.get(normalized, -1)
            if group == -1:
                group = len(query_counts)
                automaton.add_word(normalized, group)
                query_counts.append(0)
            query_counts[group] += 1
            sequence_groups.append(group)
            input_query_ids.append(query_id)

        offsets = array("Q", [0])
        for count in query_counts:
            offsets.append(offsets[-1] + count)
        # Reuse the counts buffer as write cursors while grouping query IDs.
        for group in range(len(query_counts)):
            query_counts[group] = offsets[group]
        grouped_query_ids = array("q", [0]) * len(input_query_ids)
        for position, group in enumerate(sequence_groups):
            grouped_query_ids[query_counts[group]] = input_query_ids[position]
            query_counts[group] += 1

        query_offsets = memoryview(offsets.tobytes()).cast("Q")
        query_ids = memoryview(grouped_query_ids.tobytes()).cast("q")
        if len(automaton):
            automaton.make_automaton()
        else:
            # An empty trie cannot be scanned with Automaton.iter().
            automaton = None
        # Native __sizeof__ truncates to a C int; get_stats reports unsigned-long storage.
        memory_bytes = (
            (automaton.get_stats()["total_size"] + object.__sizeof__(automaton) if automaton is not None else 0)
            + getsizeof(query_offsets)
            + getsizeof(query_offsets.obj)
            + getsizeof(query_ids)
            + getsizeof(query_ids.obj)
        )
        return cls(query_count, memory_bytes, automaton, query_offsets, query_ids)

    def iter_hits(
        self,
        fasta: Mapping[str, str],
        *,
        normalizer: Callable[[str], str] = normalize_peptide_sequence,
    ) -> Iterator[tuple[int, str]]:
        """Yield each matching query and protein-record pair once.

        Parameters
        ----------
        fasta : Mapping[str, str]
            Protein record keys mapped to sequences. Keys are preserved as-is;
            callers must assign distinct keys to records with duplicate source
            headers before constructing the mapping.
        normalizer : Callable[[str], str], optional
            Transformation applied once to each protein sequence. Must agree
            with the transformation used when building the index.

        Yields
        ------
        tuple[int, str]
            Query identifier and matching protein record key. Overlapping and
            repeated occurrences in a record produce only one pair per query.
            No ordering is guaranteed. No cross-record hit collection is kept.
        """
        automaton = self._automaton
        if automaton is None:
            return
        query_offsets = self._query_offsets
        query_ids = self._query_ids
        for record_id, sequence in fasta.items():
            seen: set[int] = set()
            for _, group in automaton.iter(normalizer(sequence)):
                if group in seen:
                    continue
                seen.add(group)
                for position in range(query_offsets[group], query_offsets[group + 1]):
                    yield query_ids[position], record_id
