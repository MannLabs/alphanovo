"""Build a peptide lookup once and share it across protein-search workers.

A separate server process builds the lookup before starting worker processes.
Workers inherit the same read-only storage instead of rebuilding it, keeping
memory use bounded as more workers scan the FASTAs.
"""

import gc
import json
import os
from array import array
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import ahocorasick

from alphanovo.utils.peptides import normalize_peptide_sequence

CONFIG_ENV = "ALPHANOVO_CLUSTERING_MAPPING_CONFIG"


@dataclass(frozen=True, slots=True)
class ExactIndex:
    """Match normalized peptide strings with a compact Aho-Corasick lookup."""

    query_count: int
    _automaton: ahocorasick.Automaton = field(repr=False)
    _offsets: memoryview = field(repr=False)
    _norms: bytes = field(repr=False)

    @classmethod
    def build(cls, norms: Iterable[str]) -> "ExactIndex":
        """Build a lookup from unique I/L-normalized peptide strings."""
        automaton = ahocorasick.Automaton(ahocorasick.STORE_INTS)
        offsets = array("Q", [0])
        packed = bytearray()
        for query_id, norm in enumerate(norms):
            if not norm or normalize_peptide_sequence(norm) != norm:
                raise ValueError("Queries must be nonempty package-normalized sequences")
            if norm in automaton:
                raise ValueError("Exact query population must contain unique normalized sequences")
            automaton.add_word(norm, query_id)
            packed.extend(norm.encode("utf-8"))
            offsets.append(len(packed))
        if len(automaton):
            automaton.make_automaton()
        return cls(len(offsets) - 1, automaton, memoryview(offsets.tobytes()).cast("Q"), bytes(packed))

    def occurrences(self, sequence: str) -> Iterator[tuple[str, int, int]]:
        """Yield each matched peptide and its zero-based protein start/end positions."""
        if not self.query_count:
            return
        for end, query_id in self._automaton.iter(normalize_peptide_sequence(sequence)):
            norm = self._norms[self._offsets[query_id] : self._offsets[query_id + 1]].decode("utf-8")
            yield norm, end + 1 - len(norm), end + 1


_index: ExactIndex | None = None


def preload() -> None:
    """Build the peptide lookup in the server before worker processes start."""
    global _index  # noqa: PLW0603 -- immutable forkserver-owned index
    config_path = Path(os.environ[CONFIG_ENV])
    config = json.loads(config_path.read_text())
    path = Path(config["queries"])
    with path.open() as handle:
        _index = ExactIndex.build(json.loads(line) for line in handle)
    if _index.query_count != config["query_count"]:
        raise ValueError("Exact index is missing configured peptide queries")
    threads = len(list(Path("/proc/self/task").iterdir()))
    if threads != 1:
        raise RuntimeError(f"Refusing to fork an exact index owner with {threads} native threads")
    gc.collect()
    gc.freeze()


def inherited_index() -> ExactIndex:
    """Return the peptide lookup inherited from the server process."""
    if _index is None:
        raise RuntimeError("Worker did not inherit the exact index from its dedicated forkserver")
    return _index
