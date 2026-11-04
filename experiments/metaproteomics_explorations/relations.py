"""Read, sort, join and write the experiment's typed data files.

Inputs are Parquet paths or Arrow batches, with column types carried by a
schema. The helpers select columns, sort by caller-chosen keys, optionally retain
one record per key, and join tables with Arrow's table operators. Sort inputs
and the right join table are held in memory; joins stream the left table and
their output. Numeric lookup sidecars locate keys in sorted Parquet files.

Outputs are streamed Arrow batches, completed Parquet files, or JSON completion
records. Writers stage each file beside its destination and rename it into
place, so partial output never replaces an existing file. ``Relation`` describes
a sorted table's files, schema, keys and record count. The caller defines what
each record represents, which scientific matches are valid and when a stage has
complete coverage; this module only supplies table and file operations.
"""

import json
import os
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

ROW_GROUP_ROWS = 65536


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
    batch_size: int = ROW_GROUP_ROWS,
) -> Iterator[pa.RecordBatch]:
    """Read Parquet files sequentially, preserving requested column types.

    Parameters
    ----------
    paths : Path, str, iterable of Path or Relation
        Parquet files read in order.
    schema : pyarrow.Schema or None
        Column types to cast to; a ``Relation`` supplies its own by default.
    columns : iterable of str or None
        Columns to read; all schema columns by default.
    batch_size : int
        Maximum records per yielded batch.

    Yields
    ------
    pyarrow.RecordBatch
        Selected columns, cast to ``schema`` when given.
    """
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if schema is None and isinstance(paths, Relation):
        schema = paths.schema
    selected = list(columns) if columns is not None else (schema.names if schema is not None else None)
    for path in _paths(paths):
        with pq.ParquetFile(path) as reader:
            for batch in reader.iter_batches(batch_size=batch_size, columns=selected):
                if schema is not None:
                    batch = batch.cast(pa.schema([schema.field(name) for name in selected]))  # noqa: PLW2901
                yield batch


def scan_rows(
    paths: Path | str | Iterable[Path] | Relation,
    *,
    columns: Iterable[str] | None = None,
    schema: pa.Schema | None = None,
) -> Iterator[dict]:
    """Yield table records as dictionaries for caller-defined scalar processing.

    Parameters
    ----------
    paths : Path, str, iterable of Path or Relation
        Parquet files read in order.
    columns : iterable of str or None
        Columns to read; all columns by default.
    schema : pyarrow.Schema or None
        Column types to cast to.

    Yields
    ------
    dict
        One record per table row.
    """
    for batch in scan_batches(paths, columns=columns, schema=schema):
        yield from batch.to_pylist()


def publish(source: Path, output: Path, *, exclusive: bool = False) -> None:
    """Move a finished file into place atomically.

    The file is first moved beside ``output``, so the final step is a rename on
    the destination filesystem.

    Parameters
    ----------
    source : Path
        Finished file; it no longer exists afterwards.
    output : Path
        Destination path.
    exclusive : bool
        Raise ``FileExistsError`` instead of replacing an existing destination.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(source)
    if staged.parent.resolve() != output.parent.resolve():
        staged = _staging_path(output)
        shutil.move(source, staged)
    try:
        if exclusive:
            os.link(staged, output)
            staged.unlink()
        else:
            staged.replace(output)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def _staging_path(output: Path) -> Path:
    descriptor, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent)
    os.close(descriptor)
    return Path(name)


def write_batches(output: Path, schema: pa.Schema, batches: Iterable[pa.RecordBatch | pa.Table]) -> int:
    """Write Arrow batches to one Parquet file, preserving column types when empty.

    Parameters
    ----------
    output : Path
        Destination Parquet file, replaced atomically.
    schema : pyarrow.Schema
        Columns written, in order and with these types.
    batches : iterable of pyarrow.RecordBatch or pyarrow.Table
        Records to write; extra columns are dropped.

    Returns
    -------
    int
        Number of records written.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = _staging_path(output)
    rows = 0
    try:
        with pq.ParquetWriter(staged, schema, compression="zstd") as writer:
            for batch in batches:
                table = batch if isinstance(batch, pa.Table) else pa.Table.from_batches([batch])
                table = table.select(schema.names).cast(schema)
                writer.write_table(table, row_group_size=ROW_GROUP_ROWS)
                rows += len(table)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    publish(staged, output)
    return rows


def write_rows(output: Path, schema: pa.Schema, rows: Iterable[dict], batch_size: int = ROW_GROUP_ROWS) -> int:
    """Write caller-defined table records to Parquet in bounded batches.

    Parameters
    ----------
    output : Path
        Destination Parquet file, replaced atomically.
    schema : pyarrow.Schema
        Columns written, in order and with these types.
    rows : iterable of dict
        Records keyed by column name.
    batch_size : int
        Records converted to Arrow at a time.

    Returns
    -------
    int
        Number of records written.
    """
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    return write_batches(
        output,
        schema,
        (pa.RecordBatch.from_pylist(list(batch), schema=schema) for batch in batched(rows, batch_size, strict=False)),
    )


def _collect(batches: Iterable[pa.RecordBatch | pa.Table], schema: pa.Schema) -> pa.Table:
    tables = [
        (batch if isinstance(batch, pa.Table) else pa.Table.from_batches([batch])).select(schema.names).cast(schema)
        for batch in batches
    ]
    return pa.concat_tables(tables) if tables else pa.Table.from_batches([], schema=schema)


def read_table(paths: Path | str | Iterable[Path] | Relation, *, schema: pa.Schema | None = None) -> pa.Table:
    """Read Parquet files into one Arrow table.

    Parameters
    ----------
    paths : Path, str, iterable of Path or Relation
        Parquet files read in order.
    schema : pyarrow.Schema or None
        Columns and types; the first file's schema by default.

    Returns
    -------
    pyarrow.Table
        All records of the selected columns.
    """
    paths = _paths(paths)
    schema = pq.read_schema(paths[0]) if schema is None else schema
    return _collect(scan_batches(paths, schema=schema), schema)


def sort_relation(
    batches: Iterable[pa.RecordBatch | pa.Table],
    schema: pa.Schema,
    keys: tuple[str, ...],
    output: Path,
    *,
    unique: bool = False,
) -> Relation:
    """Sort records by key columns with Arrow and write them to Parquet.

    Parameters
    ----------
    batches : iterable of pyarrow.RecordBatch or pyarrow.Table
        Records to sort; held in memory together.
    schema : pyarrow.Schema
        Columns written, in order and with these types.
    keys : tuple of str
        Ascending sort keys. NaN keys raise.
    output : Path
        Destination Parquet file.
    unique : bool
        Keep the first record of each key, including missing values in other
        columns.

    Returns
    -------
    Relation
        The sorted table.
    """
    keys = tuple(keys)
    if not keys or any(key not in schema.names for key in keys):
        raise ValueError("Invalid sort keys")
    table = _collect(batches, schema)
    for name in keys:
        if pa.types.is_floating(table[name].type) and pc.any(pc.is_nan(table[name])).as_py():
            raise ValueError("NaN is not a sortable relation key")
    if unique:
        payload = [name for name in schema.names if name not in keys]
        operations = [(name, "first", pc.ScalarAggregateOptions(skip_nulls=False)) for name in payload]
        table = table.group_by(list(keys), use_threads=not payload).aggregate(operations)
        table = table.rename_columns([*keys, *payload]).select(schema.names).cast(schema)
    table = table.combine_chunks().sort_by([(key, "ascending") for key in keys])
    rows = write_batches(output, schema, table.to_batches(max_chunksize=ROW_GROUP_ROWS))
    return Relation((Path(output),), schema, keys, rows)


def sort_files(
    paths: Path | str | Iterable[Path] | Relation,
    output: Path,
    keys: tuple[str, ...],
    *,
    schema: pa.Schema | None = None,
    unique: bool = False,
) -> Relation:
    """Read Parquet columns and sort them with Arrow.

    Parameters
    ----------
    paths : Path, str, iterable of Path or Relation
        Input Parquet files.
    output : Path
        Destination Parquet file.
    keys : tuple of str
        Ascending sort keys.
    schema : pyarrow.Schema or None
        Columns and types; the first file's schema by default.
    unique : bool
        Keep the first record of each key.

    Returns
    -------
    Relation
        The sorted table.
    """
    paths = _paths(paths)
    if schema is None:
        if not paths:
            raise ValueError("An empty input needs an explicit schema")
        schema = pq.read_schema(paths[0])
    return sort_relation(scan_batches(paths, schema=schema), schema, keys, output, unique=unique)


def join(  # noqa: PLR0913 -- explicit scientific inputs and projection
    left: Relation,
    right: Relation,
    left_on: tuple[str, ...],
    right_on: tuple[str, ...],
    output_schema: pa.Schema,
    *,
    how: str = "inner",
) -> Iterator[pa.RecordBatch]:
    """Match tables on their key columns with Arrow; output order may change.

    The right lookup table is held in memory. The left table and matched
    records are read in batches, even when many records share a key. Missing
    key values do not match each other.

    Parameters
    ----------
    left, right : Relation
        Tables to match.
    left_on, right_on : tuple of str
        Key columns of each table.
    output_schema : pyarrow.Schema
        Output columns; names found in ``left`` come from the left table.
    how : {"inner", "left", "left_semi"}
        Join mode.

    Yields
    ------
    pyarrow.RecordBatch
        Matched records cast to ``output_schema``.
    """
    modes = {"inner": "inner", "left": "left outer", "left_semi": "left semi"}
    if how not in modes:
        raise ValueError(f"Unsupported join mode: {how}")
    left_columns = [name for name in output_schema.names if name in left.schema.names]
    right_columns = [name for name in output_schema.names if name not in left.schema.names]
    if how == "left_semi" and right_columns:
        raise ValueError("A left-semi join can only project left columns")
    right_schema = pa.schema([right.schema.field(name) for name in dict.fromkeys([*right_on, *right_columns])])
    lookup = read_table(right.paths, schema=right_schema)
    source = acero.Declaration(
        "scan",
        acero.ScanNodeOptions(
            ds.dataset(left.paths, format="parquet", schema=left.schema),
            columns=list(dict.fromkeys([*left_on, *left_columns])),
            batch_size=ROW_GROUP_ROWS,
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


def read_json(path: Path | str) -> dict:
    """Read a JSON record.

    Parameters
    ----------
    path : Path or str
        JSON file.

    Returns
    -------
    dict
        Parsed record.
    """
    return json.loads(Path(path).read_text())


def write_json(path: Path, value: object, *, exclusive: bool = False) -> None:
    """Write a JSON record atomically.

    Parameters
    ----------
    path : Path
        Destination file.
    value : object
        JSON-serializable record.
    exclusive : bool
        Raise ``FileExistsError`` instead of replacing an existing record.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = _staging_path(path)
    staged.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    publish(staged, path, exclusive=exclusive)


def build_lookup(path: Path, key: str, index_root: Path) -> dict:
    """Index sorted numeric keys so callers can locate matching Parquet records.

    Parameters
    ----------
    path : Path
        Parquet file sorted by ``key``.
    key : str
        Numeric key column without missing values.
    index_root : Path
        Directory receiving ``<key>.npy`` and ``lookup.json``.

    Returns
    -------
    dict
        Paths of the source and key array, row-group offsets and record count.
    """
    path, index_root = Path(path), Path(index_root)
    index_root.mkdir(parents=True, exist_ok=True)
    output = index_root / f"{key}.npy"
    with pq.ParquetFile(path) as reader:
        field = reader.schema_arrow.field(key)
        if not (pa.types.is_integer(field.type) or pa.types.is_floating(field.type)):
            raise ValueError("File lookup requires a numeric key")
        count = reader.metadata.num_rows
        staged = _staging_path(output)
        keys = np.lib.format.open_memmap(staged, mode="w+", dtype=field.type.to_pandas_dtype(), shape=(count,))
        offset, previous = 0, None
        for batch in reader.iter_batches(columns=[key], batch_size=ROW_GROUP_ROWS):
            array = batch.column(0)
            if array.null_count:
                raise ValueError("File lookup keys cannot be NULL")
            values = array.to_numpy(zero_copy_only=False)
            if np.issubdtype(values.dtype, np.floating) and np.isnan(values).any():
                raise ValueError("File lookup keys cannot be NaN")
            if len(values) and ((previous is not None and values[0] < previous) or np.any(values[1:] < values[:-1])):
                raise ValueError("File lookup input is not sorted by key")
            keys[offset : offset + len(values)] = values
            offset += len(values)
            if len(values):
                previous = values[-1]
        keys.flush()
        del keys
        publish(staged, output)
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
    write_json(index_root / "lookup.json", descriptor)
    return descriptor
