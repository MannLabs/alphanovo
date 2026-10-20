"""Native table stages preserve occurrences, ownership and completed artifacts."""

import os
import stat
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import file_relations as relations


@pytest.fixture
def relation_factory(tmp_path):
    def make(name, rows, schema, keys):
        return relations.sort_relation(
            [pa.RecordBatch.from_pylist(rows, schema=schema)],
            schema,
            keys,
            tmp_path / name,
            memory_bytes=1024**2,
        )

    return make


def test_sort_retains_duplicates_nulls_and_projects_columns(tmp_path, relation_factory):
    schema = pa.schema([("query", pa.int64()), ("source", pa.string()), ("unused", pa.bool_())])
    rows = [
        {"query": i % 13 if i % 17 else None, "source": str(i % 43), "unused": bool(i % 2)}
        for i in reversed(range(1000))
    ]
    ordered = relation_factory("all.parquet", rows, schema, ("query", "source"))
    observed = list(relations.scan_rows(ordered))
    assert Counter(tuple(row.values()) for row in observed) == Counter(tuple(row.values()) for row in rows)
    assert observed == sorted(observed, key=lambda row: (row["query"] is None, row["query"], row["source"]))
    projected = pa.schema([schema.field("query"), schema.field("source")])
    unique = relations.sort_files(
        ordered,
        tmp_path / "unique.parquet",
        projected.names,
        schema=projected,
        memory_bytes=1024**2,
        unique=True,
    )
    assert {tuple(row.values()) for row in relations.scan_rows(unique)} == {
        (row["query"], row["source"]) for row in rows
    }
    assert unique.rows == len({(row["query"], row["source"]) for row in rows})


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("unsigned", [False, True])
def test_numeric_pair_sort_preserves_full_integer_domain_and_nulls(tmp_path, threads, unsigned):
    dtype = pa.uint64() if unsigned else pa.int64()
    boundary = [0, 1, 2**31, 2**32 - 1, 2**32, 2**63 - 1]
    boundary += [2**63, 2**64 - 1] if unsigned else [-(2**63), -1]
    schema = pa.schema([("query", dtype), ("taxon", dtype)])
    rows = [{"query": q, "taxon": t} for q in boundary for t in reversed(boundary)]
    rows += [{"query": None, "taxon": 0}, {"query": 0, "taxon": None}, {"query": None, "taxon": None}]
    rows = list(reversed(rows * 12))
    relation = relations.sort_relation(
        (pa.RecordBatch.from_pylist(rows[start : start + 17], schema=schema) for start in range(0, len(rows), 17)),
        schema,
        ("query", "taxon"),
        tmp_path / "pairs.parquet",
        memory_bytes=1024**2,
        unique=True,
        threads=threads,
    )
    actual = [tuple(row.values()) for row in relations.scan_rows(relation)]
    expected = sorted(
        {tuple(row.values()) for row in rows},
        key=lambda pair: ((pair[0] is None, pair[0]), (pair[1] is None, pair[1])),
    )
    assert actual == expected
    assert relation.rows == len(expected)


def test_failed_sort_keeps_previous_output(tmp_path):
    schema = pa.schema([("query", pa.int64()), ("taxon", pa.int64())])
    output = tmp_path / "result.parquet"
    output.write_bytes(b"previous generation")

    def batches():
        yield pa.record_batch([pa.array(range(100)), pa.array(range(100))], schema=schema)
        raise RuntimeError("input reader failed")

    with pytest.raises(RuntimeError, match="input reader failed"):
        relations.sort_relation(batches(), schema, ("query",), output, memory_bytes=1024**2)
    assert output.read_bytes() == b"previous generation"


@pytest.mark.parametrize("how", ["inner", "left", "left_semi"])
def test_join_preserves_occurrences_and_unmatched_owners(relation_factory, how):
    left_schema = pa.schema([("query", pa.int64()), ("owner", pa.string())])
    right_schema = pa.schema([("query", pa.int64()), ("taxon", pa.string())])
    left_rows = [{"query": i % 23, "owner": f"owner{i}"} for i in range(80)] + [
        {"query": None, "owner": "null-owner"},
        {"query": -1, "owner": "absent"},
    ]
    right_rows = [{"query": i % 27, "taxon": f"taxon{i}"} for i in range(95)] + [{"query": None, "taxon": "null-taxon"}]
    left = relation_factory("owners.parquet", left_rows, left_schema, ("query",))
    right = relation_factory("hits.parquet", right_rows, right_schema, ("query",))
    schema = left_schema if how == "left_semi" else pa.schema([*left_schema, right_schema.field("taxon")])
    actual = [
        tuple(row.values())
        for batch in relations.join(left, right, ("query",), ("query",), schema, how=how, memory_bytes=1024**2)
        for row in batch.to_pylist()
    ]
    expected = []
    for left_row in left_rows:
        matches = [row for row in right_rows if left_row["query"] is not None and left_row["query"] == row["query"]]
        if how == "left_semi":
            if matches:
                expected.append(tuple(left_row.values()))
        else:
            expected.extend((*left_row.values(), row["taxon"]) for row in matches)
            if not matches and how == "left":
                expected.append((*left_row.values(), None))
    assert Counter(actual) == Counter(expected)


def test_oversized_equal_key_group_is_exhaustive(relation_factory):
    left_schema = pa.schema([("query", pa.int64()), ("owner", pa.int64())])
    right_schema = pa.schema([("query", pa.int64()), ("occurrence", pa.int64())])
    left = relation_factory("left.parquet", [{"query": 1, "owner": i} for i in range(100)], left_schema, ("query",))
    right = relation_factory(
        "right.parquet", [{"query": 1, "occurrence": i} for i in range(120)], right_schema, ("query",)
    )
    schema = pa.schema([*left_schema, right_schema.field("occurrence")])
    actual = [
        (row["owner"], row["occurrence"])
        for batch in relations.join(left, right, ("query",), ("query",), schema, memory_bytes=65536)
        for row in batch.to_pylist()
    ]
    assert Counter(actual) == Counter((owner, occurrence) for owner in range(100) for occurrence in range(120))


def test_numeric_lookup_indexes_duplicate_keys_across_row_groups(tmp_path):
    schema = pa.schema([("query", pa.int64()), ("occurrence", pa.int64())])
    path = tmp_path / "hits.parquet"
    relations.write_rows(path, schema, ({"query": i // 3, "occurrence": i} for i in range(65541)), batch_size=2048)
    assert pq.ParquetFile(path).num_row_groups == 2
    descriptor = relations.build_lookup(path, "query", tmp_path / "lookup")
    keys = np.load(descriptor["keys"], mmap_mode="r", allow_pickle=False)
    assert descriptor["rows"] == len(keys) == 65541
    assert descriptor["row_group_offsets"] == [0, 65536, 65541]
    assert keys.searchsorted([1, 21845], side="left").tolist() == [3, 65535]
    assert keys.searchsorted([1, 21845], side="right").tolist() == [6, 65538]


def test_empty_relations_and_failed_sort_do_not_create_false_rows(tmp_path):
    schema = pa.schema([("query", pa.float64())])
    empty = relations.sort_relation((), schema, ("query",), tmp_path / "empty.parquet", memory_bytes=1024**2)
    assert empty.rows == 0
    assert list(relations.scan_rows(empty)) == []
    assert list(relations.scan_batches(empty)) == []
    with pytest.raises(ValueError, match="NaN"):
        relations.sort_relation(
            [pa.record_batch([pa.array([float("nan")])], schema=schema)],
            schema,
            ("query",),
            tmp_path / "failed.parquet",
            memory_bytes=1024**2,
        )
    assert not (tmp_path / "failed.parquet").exists()
    with pytest.raises(MemoryError, match="working memory"):
        relations.sort_relation(
            [pa.record_batch([pa.array(range(100), type=pa.float64())], schema=schema)],
            schema,
            ("query",),
            tmp_path / "too_large.parquet",
            memory_bytes=1024,
        )
    assert not (tmp_path / "too_large.parquet").exists()


@pytest.fixture
def publication_faults(tmp_path, monkeypatch, cross_filesystem, previous, interruption):
    source, output = tmp_path / "completed-source", tmp_path / "published"
    expected_before = b"previous complete generation" if previous else None
    actual_stat = Path.stat
    actual_copy = relations.shutil.copyfileobj
    actual_sync = relations.os.fsync
    interrupted = False
    file_syncs = 0

    def different_source_device(path, *args, **kwargs):
        result = actual_stat(path, *args, **kwargs)
        if cross_filesystem and path == source:
            fields = list(result)
            fields[2] += 1
            return os.stat_result(fields)
        return result

    def check_private_copy(reader, writer, *args, **kwargs):
        directory = Path(writer.name).parent
        assert directory.parent == output.parent
        assert stat.S_IMODE(actual_stat(directory).st_mode) == 0o700
        assert (output.read_bytes() if output.exists() else None) == expected_before
        if interruption == "copy":
            writer.write(b"partial")
            raise OSError("interrupted completed-file publication")
        return actual_copy(reader, writer, *args, **kwargs)

    def sync(descriptor):
        nonlocal interrupted, file_syncs
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            if not interrupted and interruption in {"directory_sync", "competing_publication"}:
                interrupted = True
                assert output.read_bytes() == b"new complete generation"
                if interruption == "competing_publication":
                    competitor = output.with_name("competing")
                    competitor.write_bytes(b"competing complete generation")
                    os.replace(competitor, output)
                raise OSError("interrupted completed-file publication")
        else:
            file_syncs += 1
            if (interruption == "source_sync" and file_syncs == 1) or (
                interruption == "staged_sync" and file_syncs == 2
            ):
                raise OSError("interrupted completed-file publication")
        actual_sync(descriptor)

    monkeypatch.setattr(Path, "stat", different_source_device)
    monkeypatch.setattr(relations.shutil, "copyfileobj", check_private_copy)
    monkeypatch.setattr(relations.os, "fsync", sync)
    return source, output, expected_before


@pytest.mark.parametrize(
    ("cross_filesystem", "exclusive", "previous", "interruption"),
    [
        (cross_filesystem, exclusive, previous, interruption)
        for cross_filesystem in (False, True)
        for exclusive, previous, interruption in [
            (False, True, None),
            (False, True, "source_sync"),
            (False, True, "directory_sync"),
            (False, True, "competing_publication"),
            (False, False, "directory_sync"),
            (True, True, None),
            (True, False, None),
            (True, False, "directory_sync"),
            (True, False, "competing_publication"),
        ]
    ]
    + [(True, False, True, "copy"), (True, False, True, "staged_sync")],
)
def test_file_publication_preserves_completed_bytes(publication_faults, exclusive, previous, interruption):
    source, output, expected_before = publication_faults
    source.write_bytes(b"new complete generation")
    if previous:
        output.write_bytes(b"previous complete generation")
    if exclusive and previous:
        with pytest.raises(FileExistsError):
            relations._publish(source, output, exclusive=exclusive)
        expected = expected_before
    elif interruption is not None:
        with pytest.raises(OSError, match="interrupted completed-file publication"):
            relations._publish(source, output, exclusive=exclusive)
        expected = b"competing complete generation" if interruption == "competing_publication" else expected_before
    else:
        relations._publish(source, output, exclusive=exclusive)
        expected = b"new complete generation"
    assert (output.read_bytes() if output.exists() else None) == expected
    assert not list(output.parent.glob(".metaproteomics-publish-*"))
