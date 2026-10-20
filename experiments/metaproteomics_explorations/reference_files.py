"""Immutable numeric file indexes for native reference screening."""

import json
import tempfile
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import file_relations as relations

STAGED_SCHEMA = pa.schema(
    [
        ("sequence", pa.string()),
        ("base_mass", pa.float64()),
        ("reference_id", pa.string()),
        ("start0", pa.int64()),
        ("end0", pa.int64()),
        ("protein_nterm", pa.bool_()),
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        ("peptide_id", pa.int64()),
        ("sequence", pa.string()),
        ("base_mass", pa.float64()),
        ("protein_nterm", pa.bool_()),
    ]
)
OCCURRENCE_SCHEMA = pa.schema(
    [
        ("peptide_id", pa.int64()),
        ("reference_id", pa.string()),
        ("start0", pa.int64()),
        ("end0", pa.int64()),
        ("protein_nterm", pa.bool_()),
    ]
)


FRAGMENT_SCHEMA = pa.schema(
    [
        ("neutral_mass", pa.float64()),
        ("peptide_id", pa.int64()),
        ("mods", pa.string()),
        ("mod_sites", pa.string()),
        ("sequence", pa.string()),
        ("nAA", pa.int64()),
        ("protein_nterm", pa.bool_()),
        ("fragments", pa.binary()),
    ]
)


def build_reference(
    rows: Iterable[dict],
    path: Path,
    metadata: dict,
    *,
    memory_bytes: int = 256 * 1024**2,
    max_index_bytes: int | None = None,
) -> dict:
    """Sort complete native occurrences and assign stable sequence identifiers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = f"{path.stem}-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix="metaproteomics-reference-") as directory:
        scratch = Path(directory)
        staged = scratch / "staged.parquet"
        relations.write_rows(staged, STAGED_SCHEMA, rows)
        table = relations.read_table(staged, schema=STAGED_SCHEMA, memory_bytes=memory_bytes)
        if pc.any(pc.is_nan(table["base_mass"])).as_py():
            raise ValueError("NaN is not a sortable relation key")
        if table["protein_nterm"].null_count:
            raise ValueError("Missing native reference terminal eligibility")
        summary = (
            table.group_by(["sequence"], use_threads=False)
            .aggregate(
                [
                    ("base_mass", "min"),
                    ("base_mass", "count_distinct", pc.CountOptions(mode="all")),
                    ("protein_nterm", "any"),
                ]
            )
            .sort_by([("sequence", "ascending")])
        )
        if pc.any(pc.greater(summary["base_mass_count_distinct"], 1)).as_py():
            raise ValueError("Identical reference sequence has inconsistent physical mass")
        peptide_table = pa.table(
            {
                "peptide_id": np.arange(1, len(summary) + 1, dtype=np.int64),
                "sequence": summary["sequence"],
                "base_mass": summary["base_mass_min"],
                "protein_nterm": summary["protein_nterm_any"],
            },
            schema=PEPTIDE_SCHEMA,
        )
        occurrence_table = (
            table.drop(["base_mass"])
            .join(
                peptide_table.select(["sequence", "peptide_id"]),
                keys="sequence",
                join_type="inner",
                use_threads=False,
            )
            .select(OCCURRENCE_SCHEMA.names)
            .sort_by([(name, "ascending") for name in OCCURRENCE_SCHEMA.names])
        )
        if len(occurrence_table) != len(table):
            raise ValueError("Native reference join lost original occurrences")
        peptide_id = len(peptide_table)
        peptides, occurrences = scratch / "peptides.parquet", scratch / "occurrences.parquet"
        for output, values, schema in (
            (peptides, peptide_table, PEPTIDE_SCHEMA),
            (occurrences, occurrence_table, OCCURRENCE_SCHEMA),
        ):
            with pq.ParquetWriter(output, schema, compression="zstd") as writer:
                if len(values):
                    writer.write_table(values, row_group_size=32768)
        del table, summary, peptide_table, occurrence_table, values
        outputs = {}
        for name, source in (("peptides", peptides), ("occurrences", occurrences)):
            output = path.parent / f"{bundle}-{name}.parquet"
            relations._publish(source, output)
            outputs[name] = output
        mass_path = path.parent / f"{bundle}-mass.parquet"
        relations.sort_files(
            outputs["peptides"],
            mass_path,
            ("base_mass", "peptide_id"),
            schema=PEPTIDE_SCHEMA,
            memory_bytes=memory_bytes,
        )
        outputs["mass"] = mass_path
        lookups = {
            name: relations.build_lookup(
                output, "base_mass" if name == "mass" else "peptide_id", path.parent / f"{bundle}-{name}-lookup"
            )
            for name, output in outputs.items()
        }
        metadata = dict(metadata)
        metadata["peptides"] = peptide_id
        metadata["lookups"] = lookups
        metadata["files"] = {name: str(output.resolve()) for name, output in outputs.items()}
        metadata["files"].update({f"{name}_keys": lookup["keys"] for name, lookup in lookups.items()})
        metadata["storage_backend"] = "sorted_parquet_numeric_mmap"
        if (
            max_index_bytes is not None
            and sum(Path(record).stat().st_size for record in metadata["files"].values()) > max_index_bytes
        ):
            raise MemoryError("Reference file index exceeds the configured byte budget")
    relations.atomic_complete(path, metadata, exclusive=True)
    return metadata


class NumericFile:
    """Keep numeric keys mmap-backed and cache a bounded number of row groups."""

    def __init__(self, descriptor: dict, *, cache_groups: int = 2) -> None:
        if cache_groups < 1:
            raise ValueError("Numeric file cache must contain at least one row group")
        self.descriptor = descriptor
        self.path = Path(descriptor["path"])
        self.keys = np.load(descriptor["keys"], mmap_mode="r")
        self.offsets = np.asarray(descriptor["row_group_offsets"], dtype=np.int64)
        self.reader = pq.ParquetFile(self.path)
        self.cache_groups = cache_groups
        self.cache = OrderedDict()
        self.closed = False
        expected_offsets = np.zeros(self.reader.num_row_groups + 1, dtype=np.int64)
        for group in range(self.reader.num_row_groups):
            expected_offsets[group + 1] = expected_offsets[group] + self.reader.metadata.row_group(group).num_rows
        field = self.reader.schema_arrow.field(descriptor["key"])
        if (
            len(self.keys) != descriptor["rows"]
            or self.reader.metadata.num_rows != len(self.keys)
            or not np.array_equal(self.offsets, expected_offsets)
            or self.keys.dtype != np.dtype(field.type.to_pandas_dtype())
        ):
            self.close()
            raise ValueError("Reference numeric file coverage, offsets or dtype differs")

    def close(self) -> None:
        self.closed = True
        self.cache.clear()
        self.reader.close()
        self.keys._mmap.close()

    def span(self, start: int, stop: int) -> Iterator[pa.RecordBatch]:
        if self.closed:
            raise ValueError("Numeric file reader is closed")
        if start >= stop:
            return
        first = int(np.searchsorted(self.offsets, start, side="right") - 1)
        last = int(np.searchsorted(self.offsets, stop - 1, side="right") - 1)
        for group in range(first, last + 1):
            if group not in self.cache:
                self.cache[group] = self.reader.read_row_group(group)
                while len(self.cache) > self.cache_groups:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(group)
            begin = int(max(start, self.offsets[group]) - self.offsets[group])
            end = int(min(stop, self.offsets[group + 1]) - self.offsets[group])
            yield from self.cache[group].slice(begin, end - begin).to_batches(max_chunksize=4096)

    def between(self, low: float, high: float) -> Iterator[pa.RecordBatch]:
        if self.closed:
            raise ValueError("Numeric file reader is closed")
        start = int(np.searchsorted(self.keys, low, side="left"))
        stop = int(np.searchsorted(self.keys, high, side="right"))
        yield from self.span(start, stop)

    def rows_between(self, low: float, high: float) -> Iterator[dict]:
        for batch in self.between(low, high):
            yield from batch.to_pylist()


class ReferenceFile:
    """Read peptide masses and every physical occurrence from typed files."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self.metadata = json.loads(self.path.read_text())
        for name, key, schema, rows in (
            ("peptides", "peptide_id", PEPTIDE_SCHEMA, self.metadata["peptides"]),
            ("occurrences", "peptide_id", OCCURRENCE_SCHEMA, self.metadata["occurrences"]),
            ("mass", "base_mass", PEPTIDE_SCHEMA, self.metadata["peptides"]),
        ):
            lookup = self.metadata["lookups"][name]
            if (
                Path(lookup["path"]).resolve() != Path(self.metadata["files"][name]).resolve()
                or Path(lookup["keys"]).resolve() != Path(self.metadata["files"][f"{name}_keys"]).resolve()
                or lookup["key"] != key
                or lookup["rows"] != rows
                or pq.read_schema(lookup["path"]) != schema
            ):
                raise ValueError("Reference lookup does not belong to its bound rows and keys")
        self.peptide_file = NumericFile(self.metadata["lookups"]["peptides"])
        self.occurrence_file = NumericFile(self.metadata["lookups"]["occurrences"])
        self.mass_file = NumericFile(self.metadata["lookups"]["mass"])

    def close(self) -> None:
        for file in (self.peptide_file, self.occurrence_file, self.mass_file):
            file.close()

    def mass_rows(self, low: float, high: float) -> Iterator[tuple]:
        for row in self.mass_file.rows_between(low, high):
            yield row["base_mass"], row["peptide_id"], row["sequence"], row["protein_nterm"]

    def peptide_rows(self, identifiers: Iterable[int]) -> Iterator[tuple]:
        for identifier in identifiers:
            for row in self.peptide_file.rows_between(identifier, identifier):
                yield row["peptide_id"], row["sequence"]

    def occurrences(self, peptide_id: int) -> Iterator[tuple]:
        for row in self.occurrence_file.rows_between(peptide_id, peptide_id):
            yield row["reference_id"], row["start0"], row["end0"], row["protein_nterm"]
