"""Own one exact index in a clean forkserver for both complete-reference scans."""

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
    """Keep native integer keys and an immutable packed query-id-to-norm table."""

    query_count: int
    _automaton: ahocorasick.Automaton = field(repr=False)
    _offsets: memoryview = field(repr=False)
    _norms: bytes = field(repr=False)

    @classmethod
    def build(cls, norms: Iterable[str]) -> "ExactIndex":
        """Consume normalized queries once, including a well-defined empty set."""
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
        """Yield every normalized occurrence with original sequence coordinates."""
        if not self.query_count:
            return
        for end, query_id in self._automaton.iter(normalize_peptide_sequence(sequence)):
            norm = self._norms[self._offsets[query_id] : self._offsets[query_id + 1]].decode("utf-8")
            yield norm, end + 1 - len(norm), end + 1


_index: ExactIndex | None = None
_owner_pid: int | None = None


def preload() -> None:
    """Compile only in the dedicated server, before it forks native workers."""
    global _index, _owner_pid  # noqa: PLW0603 -- immutable forkserver-owned roots
    config_path = Path(os.environ[CONFIG_ENV])
    config = json.loads(config_path.read_text())
    path = Path(config["queries"])
    with path.open() as handle:
        _index = ExactIndex.build(json.loads(line) for line in handle)
    if _index.query_count != config["query_count"]:
        raise ValueError("Shared exact index does not cover the complete query population")
    threads = len(list(Path("/proc/self/task").iterdir()))
    if threads != 1:
        raise RuntimeError(f"Refusing to fork an exact index owner with {threads} native threads")
    _owner_pid = os.getpid()
    gc.collect()
    gc.freeze()
    (config_path.parent / "INDEX.json").write_text(
        json.dumps({"owner_pid": _owner_pid, "queries": _index.query_count, "native_threads": threads}) + "\n"
    )


def inherited_index() -> tuple[ExactIndex, int]:
    """Require inherited storage; never build a private index in a worker."""
    if _index is None or _owner_pid is None or _owner_pid == os.getpid():
        raise RuntimeError("Worker did not inherit the exact index from its dedicated forkserver")
    return _index, _owner_pid
