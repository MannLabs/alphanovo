"""Read, sort, join and write the experiment's typed data files.

Inputs are Parquet paths or Arrow batches, with column types carried by a
schema. The helpers select columns, sort by caller-chosen keys, optionally retain
one record per key, and join tables with Arrow's table operators. Sort inputs
and the right join table must fit the configured working memory; joins stream
the left table and their output. Numeric lookup sidecars locate keys in sorted
Parquet files.

Outputs are streamed Arrow batches, completed Parquet files, or JSON completion
records. Writers finish temporary files before replacing the destination, so
partial output does not replace an existing file. ``Relation`` describes a sorted
table's files, schema, keys and record count. The caller defines what each record
represents, which scientific matches are valid and when a stage has complete
coverage; this module only supplies table and file operations.
"""

import json
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pyarrow import acero


@dataclass(frozen=True)
class Relation:
    """Describe a sorted table stored in one or more typed Parquet files.

    Attributes
    ----------
    paths : tuple[Path, ...]
        Parquet files containing the table.
    schema : pyarrow.Schema
        Names and types of its columns.
    keys : tuple[str, ...]
        Columns defining the ascending sort order.
    rows : int
        Number of table records. Their scientific unit depends on the schema,
        for example a peptide-to-protein match or a reference peptide occurrence.
    """

    paths: tuple[Path, ...]
    schema: pa.Schema
    keys: tuple[str, ...]
    rows: int


def _paths(paths: Path | str | Iterable[Path] | Relation) -> tuple[Path, ...]:
    if isinstance(paths, Relation):
        return paths.paths
    if isinstance(paths, (Path, str)):
        return (Path(paths),)
    return tuple(Path(path) for path in paths)


def scan_batches(
    paths: Path | str | Iterable[Path] | Relation,
    *,
    schema: pa.Schema | None = None,
    columns: Iterable[str] | None = None,
    batch_size: int = 65536,
) -> Iterator[pa.RecordBatch]:
    """Read Parquet files sequentially, preserving requested column types."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if schema is None and isinstance(paths, Relation):
        schema = paths.schema
    selected = list(columns) if columns is not None else (schema.names if schema is not None else None)
    for path in _paths(paths):
        with pq.ParquetFile(path) as reader:
            for raw_batch in reader.iter_batches(batch_size=batch_size, columns=selected):
                batch = raw_batch
                if schema is not None:
                    target = pa.schema([schema.field(name) for name in selected])
                    batch = batch.cast(target)
                yield batch


def scan_rows(
    paths: Path | str | Iterable[Path] | Relation,
    *,
    columns: Iterable[str] | None = None,
    schema: pa.Schema | None = None,
) -> Iterator[dict]:
    """Yield table records as dictionaries for caller-defined scalar processing."""
    for batch in scan_batches(paths, columns=columns, schema=schema):
        yield from batch.to_pylist()


def _publish(source: Path, output: Path, *, exclusive: bool = False) -> None:
    """Copy a new file exclusively or atomically replace an existing output."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with source.open("rb") as reader, output.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        return
    with tempfile.TemporaryDirectory(prefix=".metaproteomics-publish-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        shutil.move(str(source), staged)
        staged.replace(output)


def write_batches(
    output: Path, schema: pa.Schema, batches: Iterable[pa.RecordBatch | pa.Table], *, buffer_bytes: int = 8 * 1024**2
) -> int:
    """Write Arrow batches to one Parquet file, preserving column types when empty."""
    output = Path(output)
    if buffer_bytes < 1:
        raise ValueError("Writer buffer must be positive")
    rows = 0
    with tempfile.TemporaryDirectory(prefix="metaproteomics-write-") as directory:
        temporary = Path(directory) / "data.parquet"
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            pending, pending_rows, pending_bytes = [], 0, 0

            def flush() -> None:
                writer.write_table(pa.concat_tables(pending), row_group_size=65536)
                pending.clear()

            for batch in batches:
                table = batch if isinstance(batch, pa.Table) else pa.Table.from_batches([batch])
                table = table.select(schema.names).cast(schema)
                for piece in table.to_batches(max_chunksize=65536):
                    if pending and (pending_rows + len(piece) > 65536 or pending_bytes + piece.nbytes > buffer_bytes):
                        flush()
                        pending_rows = pending_bytes = 0
                    pending.append(pa.Table.from_batches([piece]))
                    pending_rows += len(piece)
                    pending_bytes += piece.nbytes
                    rows += len(piece)
                    if pending_rows >= 65536 or pending_bytes >= buffer_bytes:
                        flush()
                        pending_rows = pending_bytes = 0
            if pending:
                flush()
        _publish(temporary, output)
    return rows


def write_rows(output: Path, schema: pa.Schema | None, rows: Iterable[dict], batch_size: int = 65536) -> int:
    """Write caller-defined table records to Parquet in bounded batches."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    return write_batches(
        output,
        schema,
        (pa.RecordBatch.from_pylist(list(batch), schema=schema) for batch in batched(rows, batch_size, strict=False)),
    )


def _collect(batches: Iterable[pa.RecordBatch | pa.Table], schema: pa.Schema, memory_bytes: int) -> pa.Table:
    if memory_bytes < 1:
        raise ValueError("Native table memory must be positive")
    tables, reserved_bytes = [], 0
    for batch in batches:
        table = batch if isinstance(batch, pa.Table) else pa.Table.from_batches([batch])
        table = table.select(schema.names).cast(schema)
        # Reserve space for native hash tables, sort indices and output buffers.
        reserved_bytes += 4 * (table.nbytes + 16 * len(table))
        if reserved_bytes > memory_bytes:
            raise MemoryError(
                f"Native Arrow operation needs more working memory: {reserved_bytes:,} bytes reserved, "
                f"{memory_bytes:,} configured. Increase the stage memory allocation."
            )
        tables.append(table)
    return pa.concat_tables(tables) if tables else pa.Table.from_batches([], schema=schema)


def read_table(
    paths: Path | str | Iterable[Path] | Relation, *, schema: pa.Schema | None = None, memory_bytes: int
) -> pa.Table:
    """Read selected columns while reserving memory for Arrow sorting and joins."""
    paths = _paths(paths)
    schema = pq.read_schema(paths[0]) if schema is None else schema
    return _collect(scan_batches(paths, schema=schema), schema, memory_bytes)


def sort_relation(  # noqa: PLR0913 -- explicit native operator settings
    batches: Iterable[pa.RecordBatch | pa.Table],
    schema: pa.Schema,
    keys: tuple[str, ...],
    output: Path,
    *,
    memory_bytes: int,
    unique: bool = False,
    threads: int = 1,
) -> Relation:
    """Sort selected columns with Arrow within the configured memory budget.

    Unique keys retain the first matching table record, including missing values
    in other columns. Input data and sorting buffers must fit the memory budget.
    """
    keys = tuple(keys)
    if memory_bytes < 1 or threads < 1 or not keys or any(key not in schema.names for key in keys):
        raise ValueError("Invalid sort memory, threads or keys")
    table = _collect(batches, schema, memory_bytes)
    for name in keys:
        if pa.types.is_floating(table[name].type) and pc.any(pc.is_nan(table[name])).as_py():
            raise ValueError("NaN is not a sortable relation key")
    if unique:
        payload = [name for name in schema.names if name not in keys]
        operations = [(name, "first", pc.ScalarAggregateOptions(skip_nulls=False)) for name in payload]
        table = table.group_by(list(keys), use_threads=threads > 1 and not payload).aggregate(operations)
        table = table.rename_columns([*keys, *payload]).select(schema.names).cast(schema)
    table = table.combine_chunks().sort_by([(key, "ascending") for key in keys])
    rows = write_batches(output, schema, table.to_batches(max_chunksize=65536))
    return Relation((Path(output),), schema, keys, rows)


def sort_files(  # noqa: PLR0913 -- explicit native operator settings
    paths: Path | str | Iterable[Path] | Relation,
    output: Path,
    keys: tuple[str, ...],
    *,
    schema: pa.Schema | None = None,
    memory_bytes: int,
    unique: bool = False,
    threads: int = 1,
) -> Relation:
    """Read selected Parquet columns and sort them with Arrow."""
    paths = _paths(paths)
    if schema is None:
        if not paths:
            raise ValueError("An empty input needs an explicit schema")
        schema = pq.read_schema(paths[0])
    return sort_relation(
        scan_batches(paths, schema=schema),
        schema,
        keys,
        output,
        memory_bytes=memory_bytes,
        unique=unique,
        threads=threads,
    )


def join(  # noqa: PLR0913 -- explicit scientific inputs and projection
    left: Relation,
    right: Relation,
    left_on: tuple[str, ...],
    right_on: tuple[str, ...],
    output_schema: pa.Schema,
    *,
    how: str = "inner",
    memory_bytes: int,
) -> Iterator[pa.RecordBatch]:
    """Match tables on their key columns with Arrow; output order may change.

    The right lookup table must fit the memory budget. The left table and matched
    records are read in batches, even when many records share a key. Missing key
    values do not match each other.
    """
    modes = {"inner": "inner", "left": "left outer", "left_semi": "left semi"}
    if how not in modes:
        raise ValueError(f"Unsupported join mode: {how}")
    left_columns = [name for name in output_schema.names if name in left.schema.names]
    right_columns = [name for name in output_schema.names if name not in left.schema.names]
    if how == "left_semi" and right_columns:
        raise ValueError("A left-semi join can only project left columns")
    right_schema = pa.schema([right.schema.field(name) for name in dict.fromkeys([*right_on, *right_columns])])
    lookup = read_table(right.paths, schema=right_schema, memory_bytes=memory_bytes)
    source = acero.Declaration(
        "scan",
        acero.ScanNodeOptions(
            ds.dataset(left.paths, format="parquet", schema=left.schema),
            columns=list(dict.fromkeys([*left_on, *left_columns])),
            batch_size=65536,
            batch_readahead=1,
            fragment_readahead=1,
        ),
    )
    node = acero.Declaration(
        "hashjoin",
        acero.HashJoinNodeOptions(
            modes[how],
            list(left_on),
            list(right_on),
            left_output=left_columns,
            right_output=right_columns,
        ),
        [source, acero.Declaration("table_source", acero.TableSourceNodeOptions(lookup))],
    )
    with node.to_reader() as reader:
        for batch in reader:
            yield batch.select(output_schema.names).cast(output_schema)


def atomic_complete(root: Path, manifest: dict, *, exclusive: bool = False) -> None:
    """Publish a JSON completion record after all data artifacts are complete."""
    output = Path(root) / "manifest.json" if Path(root).suffix != ".json" else Path(root)
    with tempfile.TemporaryDirectory(prefix="metaproteomics-complete-") as directory:
        temporary = Path(directory) / "complete.json"
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        _publish(temporary, output, exclusive=exclusive)


def build_lookup(path: Path, key: str, index_root: Path) -> dict:
    """Index numeric keys so callers can locate matching Parquet record groups."""
    path, index_root = Path(path), Path(index_root)
    index_root.mkdir(parents=True, exist_ok=True)
    with pq.ParquetFile(path) as reader:
        field = reader.schema_arrow.field(key)
        if not (pa.types.is_integer(field.type) or pa.types.is_floating(field.type)):
            raise ValueError("File lookup requires a numeric key")
        count = reader.metadata.num_rows
        dtype = field.type.to_pandas_dtype()
        with tempfile.TemporaryDirectory(prefix="metaproteomics-lookup-") as directory:
            temporary = Path(directory) / "keys.npy"
            keys = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=(count,))
            offset, previous = 0, None
            for batch in reader.iter_batches(columns=[key], batch_size=65536):
                array = batch.column(0)
                if array.null_count:
                    raise ValueError("File lookup keys cannot be NULL")
                values = array.to_numpy(zero_copy_only=False)
                if np.issubdtype(values.dtype, np.floating) and np.isnan(values).any():
                    raise ValueError("File lookup keys cannot be NaN")
                if len(values) and (
                    (previous is not None and values[0] < previous) or np.any(values[1:] < values[:-1])
                ):
                    raise ValueError("File lookup input is not sorted by key")
                keys[offset : offset + len(values)] = values
                offset += len(values)
                if len(values):
                    previous = values[-1]
            keys.flush()
            del keys
            output = index_root / f"{key}.npy"
            _publish(temporary, output)
        offsets = np.zeros(reader.num_row_groups + 1, dtype=np.int64)
        for group in range(reader.num_row_groups):
            offsets[group + 1] = offsets[group] + reader.metadata.row_group(group).num_rows
    descriptor = {
        "path": str(path.resolve()),
        "key": key,
        "keys": str(output.resolve()),
        "row_group_offsets": offsets.tolist(),
        "rows": count,
    }
    atomic_complete(index_root / "lookup.json", descriptor)
    return descriptor
