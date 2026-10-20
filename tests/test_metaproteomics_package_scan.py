"""Semantic coverage and resume regressions for the public package scan."""

import json
import subprocess
from collections import Counter
from pathlib import Path
from threading import Event, Thread

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import isobaric_taxonomy
from experiments.metaproteomics_explorations import mapping_contract as runner
from experiments.metaproteomics_explorations import package_mapping_scan as scanner
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY


@pytest.fixture
def prepared(tmp_path: Path) -> Path:
    directory = tmp_path / "prepared"
    directory.mkdir()
    query_path = directory / "queries.parquet"
    query_rows = [
        (1, "sequence", "ACDE", 1),
        (2, "sequence", "WGGW", 1),
        (3, "bag", "ACDE[FG]", 1),
        (4, "sequence", "PEPTIDE", 1),
        (5, "sequence", "YYAC", 1),
        (6, "bag", "WWWW[GG]", 1),
        (7, "bag", "[AG]", 0),
        (8, "bag", "YYYY[AC]", 1),
    ]
    schema = pa.schema(
        [("query_id", pa.int64()), ("kind", pa.string()), ("value", pa.string()), ("searchable", pa.bool_())]
    )
    pq.write_table(
        pa.Table.from_pylist(
            [dict(zip(schema.names, (*row[:3], bool(row[3])), strict=True)) for row in query_rows], schema=schema
        ),
        query_path,
    )
    fasta = {
        "uniref100": (
            f">duplicate TaxID=11\n{'ACDEFG' * 1024}\n"
            ">duplicate TaxID=12\nACDEGF\n"
            ">duplicate TaxID=12\nACDEGF\n"
            ">short_left TaxID=11\nYYYY\n"
            ">short_right TaxID=12\nAC\n"
            ">swap TaxID=13\nWGGW\n"
            ">not_bag_mass TaxID=13\nWWWWN\n"
            ">il TaxID=14\nPEPTLDE\n"
            ">unmatched_without_taxonomy\nZZZZ\n"
        ),
        "uhgp90": ">gut\nACDEFG\n",
        "human": ">host\nACDEGF\n",
        "crap": ">contaminant\nPEPTIDE\n",
        "nodes": "",
        "names": "",
    }
    references = {}
    for name, content in fasta.items():
        path = directory / f"{name}.faa"
        path.write_text(content)
        references[name] = str(path)
    runner.write_json(
        directory / "PREPARATION.json",
        {
            "schema": "package_mapping_preparation/v1",
            "complete": True,
            "scientific_model": MODEL,
            "policy": POLICY,
            "files": {"queries.parquet": str(query_path)},
            "references": references,
            "query_counts": {"total": 8, "searchable": 7, "unsearchable": 1, "sequence": 4, "bag": 4},
        },
    )
    return directory


@pytest.fixture
def active_parent_thread():
    stopped = Event()
    thread = Thread(target=stopped.wait)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()


def _hits(manifest: dict, reference: str) -> list[dict]:
    rows = []
    for shard in manifest["shards"]:
        if shard["reference"] == reference:
            rows.extend(pq.read_table(shard["output"]).to_pylist())
    return rows


def test_rejects_unsearchable_sequence_query(prepared: Path) -> None:
    path = prepared / "queries.parquet"
    table = pq.read_table(path)
    searchable = table["searchable"].to_pylist()
    searchable[0] = False
    pq.write_table(table.set_column(3, "searchable", pa.array(searchable)), path)
    with pytest.raises(ValueError, match="Invalid prepared query 1"):
        scanner.query_coverage(path)


@pytest.mark.parametrize("batch_size", [2, scanner._ROW_BATCH])
def test_query_coverage_preserves_canonical_rows_and_kind_filter(prepared: Path, monkeypatch, batch_size: int) -> None:
    monkeypatch.setattr(scanner, "_ROW_BATCH", batch_size)
    path = prepared / "queries.parquet"
    assert scanner.query_coverage(path)["counts"] == {
        "total": 8,
        "searchable": 7,
        "unsearchable": 1,
        "sequence": 4,
        "bag": 4,
    }
    assert list(scanner.query_rows(path, kind="bag", searchable_only=True)) == [
        (3, "bag", "ACDE[FG]", True),
        (6, "bag", "WWWW[GG]", True),
        (8, "bag", "YYYY[AC]", True),
    ]


def test_query_coverage_counts_unsearchable_bags(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(scanner, "_ROW_BATCH", 2)
    rows = [
        (1, "sequence", "ACDE", True),
        (2, "bag", 'A[é]"\\\n\t\x01', False),
        (3, "bag", "[AG]", False),
    ]
    path = tmp_path / "queries.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [dict(zip(scanner.QUERY_SCHEMA.names, row, strict=True)) for row in rows], schema=scanner.QUERY_SCHEMA
        ),
        path,
    )
    assert scanner.query_coverage(path) == {
        "counts": {"total": 3, "sequence": 1, "bag": 2, "searchable": 1, "unsearchable": 2},
    }


@pytest.mark.usefixtures("active_parent_thread")
def test_all_records_survive_partitions_chunks_and_shared_indices(prepared: Path, tmp_path: Path) -> None:
    whole = shared.scan(prepared, tmp_path / "whole", workers=1, memory_gb=4, partitions=1)
    partitioned = shared.scan(
        prepared,
        tmp_path / "partitioned",
        workers=2,
        memory_gb=4,
        partitions=11,
        chunk_residues=8,
        progress_seconds=0.001,
    )
    for reference in scanner.REFERENCES:
        first, second = _hits(whole, reference), _hits(partitioned, reference)
        assert Counter((row["query_id"], row["protein_id"], row["header"], row["taxid"]) for row in first) == Counter(
            (row["query_id"], row["protein_id"], row["header"], row["taxid"]) for row in second
        )
        assert len({(row["query_id"], row["record_id"]) for row in second}) == len(second)
        count = partitioned["partition_counts"][reference]
        records = {
            f"{reference}/{partition}/{ordinal}": header
            for partition in range(count)
            for ordinal, (header, _) in enumerate(
                isobaric_taxonomy._read_fasta_partition(Path(partitioned["references"][reference]), partition, count)
            )
        }
        assert all(records[row["record_id"]] == row["header"] for row in second)
        assert all(row["protein_id"] == row["header"].split()[0] for row in second)
    rows = _hits(partitioned, "uniref100")
    exact = [row for row in rows if row["query_id"] == 1]
    bags = [row for row in rows if row["query_id"] == 3]
    assert Counter(row["taxid"] for row in exact) == Counter({11: 1, 12: 2})
    assert Counter(row["taxid"] for row in bags) == Counter({11: 1, 12: 2})
    assert {row["protein_id"] for row in exact} == {"duplicate"}
    assert len({row["record_id"] for row in exact}) == 3
    assert {(row["query_id"], row["protein_id"]) for row in rows if row["query_id"] not in {1, 3}} == {
        (2, "swap"),
        (4, "il"),
    }
    assert partitioned["complete"]
    index = runner.read_json(partitioned["shared_execution"]["index"])
    assert {shard["index_owner_pid"] for shard in partitioned["shards"]} == {index["owner_pid"]}
    assert index["owner_pid"] not in {shard["pid"] for shard in partitioned["shards"]}
    assert partitioned["cpu"]["workers"] == 2
    assert index["native_threads"] == 1
    plan = partitioned["memory_plan"]
    assert plan == index["memory_plan"] == runner.read_json(tmp_path / "partitioned/WORK.json")["memory_plan"]
    assert all(shard["memory_plan"] == plan for shard in partitioned["shards"])
    assert plan["chunk_residues"] <= plan["max_record_residues"]
    assert whole["chunk_residues"] < whole["memory_plan"]["requested_chunk_residues"]
    assert plan["index_construction_bound_bytes"] <= plan["index_owner_bytes"]
    assert plan["index_owner_bytes"] + plan["control_bytes"] + 2 * plan["worker_bytes"] <= plan["total_bytes"]
    assert sum(shard["records"] for shard in partitioned["shards"] if shard["reference"] == "uniref100") == 9
    # Tiny host/contaminant inputs do not create thousands of empty index-building calls.
    assert partitioned["partition_counts"]["human"] == 2
    assert sum(shard["bytes"] for shard in partitioned["shards"]) == sum(
        Path(partitioned["references"][name]).stat().st_size for name in scanner.REFERENCES
    )


def test_probe_and_orphan_shards_never_claim_complete_coverage(prepared: Path, tmp_path: Path) -> None:
    output = tmp_path / "scan"
    options = {"workers": 1, "memory_gb": 4, "partitions": 4, "chunk_residues": 32}
    probe = shared.scan(prepared, output, selected_partitions=[0], **options)
    assert probe["execution_complete"]
    assert not probe["complete"]
    assert probe["probe"]
    assert {(row["reference"], row["partition"]) for row in probe["shards"]} == {
        (name, 0) for name in scanner.REFERENCES
    }
    original_shards = {(shard["reference"], shard["partition"]): shard["output"] for shard in probe["shards"]}
    expected_rows = _hits(probe, "uniref100")
    parquet, marker = scanner._paths(output, "uniref100", 0)
    marker.unlink()
    pq.write_table(pa.Table.from_pylist([], schema=scanner.HIT_SCHEMA), parquet)
    resumed_probe = shared.scan(prepared, output, selected_partitions=[0], **options)
    assert resumed_probe["resumed_partitions"] == 3
    assert not resumed_probe["complete"]
    assert Counter(tuple(sorted(row.items())) for row in _hits(resumed_probe, "uniref100")) == Counter(
        tuple(sorted(row.items())) for row in expected_rows
    )
    for shard in resumed_probe["shards"]:
        key = shard["reference"], shard["partition"]
        if key != ("uniref100", 0):
            assert shard["output"] == original_shards[key]
    completed = shared.scan(prepared, output, **options)
    assert completed["complete"]
    assert completed["queries_consumed"]
    assert not completed["probe"]
    assert {(row["reference"], row["partition"]) for row in completed["shards"]} == {
        (name, partition) for name, count in completed["partition_counts"].items() for partition in range(count)
    }
    resumed = shared.scan(prepared, output, **options)
    assert resumed["complete"]
    assert resumed["resumed_partitions"] == len(completed["shards"])
    assert [shard["output"] for shard in resumed["shards"]] == [shard["output"] for shard in completed["shards"]]
    assert resumed["shared_indices"] == completed["shared_indices"]
    for reference in scanner.REFERENCES:
        assert _hits(resumed, reference) == _hits(completed, reference)
    # A later subset invocation must not relabel itself complete based on prior work.
    assert not shared.scan(prepared, output, selected_partitions=[0], **options)["complete"]


def test_resume_rejects_unconsumed_queries(prepared: Path, tmp_path: Path) -> None:
    output = tmp_path / "scan"
    shared.scan(prepared, output, workers=1, memory_gb=4, partitions=1)
    _, marker = scanner._paths(output, "human", 0)
    record = runner.read_json(marker)
    record["queries_consumed"] = False
    runner.write_json(marker, record)
    with pytest.raises(ValueError, match="completion"):
        shared.scan(prepared, output, workers=1, memory_gb=4, partitions=1)


def test_matching_uniref_requires_full_header_taxonomy(prepared: Path, tmp_path: Path, capfd) -> None:
    preparation_path = prepared / "PREPARATION.json"
    preparation = json.loads(preparation_path.read_text())
    fasta = Path(preparation["references"]["uniref100"])
    fasta.write_text(">duplicate TaxID=11\nACDE\n>duplicate representative TaxID=0\nACDE\n")
    preparation["references"]["uniref100"] = str(fasta)
    runner.write_json(preparation_path, preparation)
    output = tmp_path / "scan"
    with pytest.raises(subprocess.CalledProcessError):
        shared.scan(prepared, output, workers=1, memory_gb=4, partitions=1)
    error = capfd.readouterr().err
    assert "positive integer" in error
    assert "TaxID=0" in error
    assert not runner.read_json(output / "SCAN.json")["complete"]
    assert not scanner._paths(output, "uniref100", 0)[1].exists()


def test_resume_rejects_changed_shared_index(prepared: Path, tmp_path: Path) -> None:
    output = tmp_path / "scan"
    complete = shared.scan(prepared, output, workers=1, memory_gb=4, partitions=1)
    index_path = Path(complete["shared_indices"][0])
    index = runner.read_json(index_path)
    index["sequence_queries"] -= 1
    runner.write_json(index_path, index)
    with pytest.raises(ValueError):
        shared.scan(prepared, output, workers=1, memory_gb=4, partitions=1)


@pytest.mark.parametrize("failure", ["index", "protein", "header"])
def test_memory_limits_fail_before_complete_scan_publication(prepared: Path, tmp_path: Path, capfd, failure) -> None:
    preparation_path = prepared / "PREPARATION.json"
    preparation = runner.read_json(preparation_path)
    memory_gb = 1 if failure == "index" else 4
    if failure == "index":
        query_path = prepared / "queries.parquet"
        table = pq.read_table(query_path)
        rows = table.to_pylist()
        rows[0]["value"] = "A" * 300_000
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), query_path)
        preparation["files"]["queries.parquet"] = str(query_path)
        error, message = ValueError, "index construction exceeds"
    else:
        work, _ = shared._work(prepared, 1, 2**26, 60, shared._memory_plan(memory_gb, 1))
        plan = work["memory_plan"]
        fasta = Path(preparation["references"]["uniref100"])
        content = (
            f">large TaxID=11\n{'A' * (plan['max_record_residues'] + 1)}\n"
            if failure == "protein"
            else f">{'h' * (plan['max_header_bytes'] + 1)} TaxID=11\nACDE\n"
        )
        fasta.write_text(content)
        preparation["references"]["uniref100"] = str(fasta)
        error, message = subprocess.CalledProcessError, None
    runner.write_json(preparation_path, preparation)
    output = tmp_path / "scan"
    with pytest.raises(error, match=message):
        shared.scan(prepared, output, workers=1, memory_gb=memory_gb, partitions=1)
    if failure != "index":
        assert "exceeds scan memory plan" in capfd.readouterr().err
    manifest = output / "SCAN.json"
    assert not manifest.exists() or runner.read_json(manifest)["complete"] is False
    assert not scanner._paths(output, "uniref100", 0)[1].exists()
