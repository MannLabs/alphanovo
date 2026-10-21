import copy
import os
from functools import partial
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import package_mapping_queries as query_io
from experiments.metaproteomics_explorations import package_mapping_reduce as reducer
from experiments.metaproteomics_explorations import package_mapping_reduce_concurrent as concurrent_reducer
from experiments.metaproteomics_explorations.mapping_contract import read_json, write_json
from experiments.metaproteomics_explorations.package_mapping_queries import POLICY, SEQUENCE_MATCHING_RELATION
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA, query_coverage


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([], True),
        ([(1, "a")], True),
        ([(1, "a"), (1, "b"), (2, "a"), (None, "a"), (None, None)], True),
        ([(1, "a"), (1, "b"), (1, "b"), (2, "a")], False),
        ([(1, "a"), (2, "a"), (1, "a")], False),
        ([(None, "a"), (1, "a")], False),
        ([(1, None), (1, "b")], False),
        ([(None, None), (None, None)], False),
    ],
)
def test_canonical_key_check_preserves_nulls_last_and_cross_batch_duplicates(tmp_path, monkeypatch, rows, expected):
    schema = pa.schema([("id", pa.int64()), ("value", pa.string())])
    path = tmp_path / "keys.parquet"
    table = pa.Table.from_pylist([dict(zip(schema.names, row, strict=True)) for row in rows], schema=schema)
    pq.write_table(table, path, row_group_size=3)
    scan = reducer.relations.scan_batches

    def small_batches(path, **kwargs):
        yield from scan(path, batch_size=2, **kwargs)

    monkeypatch.setattr(reducer.relations, "scan_batches", small_batches)
    assert reducer._ordered_unique(path, tuple(schema.names)) is expected


@pytest.fixture(params=["serial", "concurrent"])
def run_reduction(request, tmp_path):
    if request.param == "serial":
        return partial(reducer.reduce, resources={"memory_gb": 1, "threads": 1, "scratch_root": None})
    if len(os.sched_getaffinity(0)) < 2 or int(os.environ.get("SLURM_CPUS_PER_TASK", "2")) < 2:
        pytest.skip("Concurrent reduction requires two allocated logical CPUs")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return partial(concurrent_reducer.reduce, resources={"memory_gb": 1, "threads": 2, "scratch_root": scratch})


def _hit(query_id, taxid, record, reference="uniref100"):
    return {
        "query_id": query_id,
        "protein_id": "repeated-protein-header",
        "record_id": f"{reference}/{record}",
        "header": f"repeated-protein-header TaxID={taxid}" if taxid else "repeated-protein-header",
        "taxid": taxid,
    }


def _references(root):
    nodes = root / "nodes.dmp"
    names = root / "names.dmp"
    nodes.write_text(
        "1 | 1 | no rank |\n2 | 1 | superkingdom |\n10 | 2 | genus |\n"
        "11 | 10 | species |\n12 | 10 | species |\n20 | 2 | genus |\n"
        "21 | 20 | species |\n40 | 4000 | species |\n"
    )
    names.write_text(
        "".join(f"{taxid} | name-{taxid} | | scientific name |\n" for taxid in (2, 10, 11, 12, 20, 21, 40))
    )
    merged = root / "merged.dmp"
    merged.write_text("111 | 11 |\n90 | 91 |\n91 | 90 |\n")
    deleted = root / "delnodes.dmp"
    deleted.write_text("99 |\n")
    references = {"nodes": str(nodes), "names": str(names)}
    for reference in reducer.REFERENCES:
        fasta = root / f"{reference}.fasta"
        fasta.write_text(">protein TaxID=11\n" + ("A" * (80 if reference in ("uniref100", "uhgp90") else 3)) + "\n")
        references[reference] = str(fasta)
    return references, {"merged.dmp": str(merged), "delnodes.dmp": str(deleted)}


def _fixture(root: Path, *, reverse=False):
    prepared = root / "prepared"
    scan = root / "scan"
    prepared.mkdir(parents=True)
    scan.mkdir()
    references, auxiliary = _references(root)
    original = root / "native-preparation.json"
    write_json(original, {"complete": True})
    census = root / "INPUTS.json"
    write_json(census, {"complete": True})
    evidence = root / "evidence.parquet"
    pq.write_table(pa.table({"spectrum": [f"scan-{i}" for i in range(13)]}), evidence)
    graph_rows = {"evidence_files": [{"file_id": 1, "path": str(evidence)}]}
    forms = [
        (1, "AAA", "", ""),
        (2, "CCC", "", ""),
        (3, "CCC", "Carbamidomethyl@C", "1"),
        (4, "DDD", "", ""),
        (5, "EEE", "", ""),
        (6, "FFF", "", ""),
        (7, "GGG", "", ""),
        (8, "HHH", "", ""),
        (9, "VVV", "", ""),
        (10, "KKK", "", ""),
    ]
    graph_rows["forms"] = [
        dict(zip(query_io.PEPTIDE_FORM_SCHEMA.names, (form_id, norm, norm, mods, sites, norm), strict=True))
        for form_id, norm, mods, sites in forms
    ]
    norms = ["AAA", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "VVV", "KKK"]
    queries = [(index, "sequence", norm, 1) for index, norm in enumerate(norms, start=1)]
    queries += [
        (50, "sequence", "ACAC", 1),
        (51, "sequence", "VVVV", 1),
        (101, "bag", "A[AA]", 1),
        (102, "bag", "AA[A]", 1),
        (103, "bag", "[DDD]", 0),
        (104, "bag", "[EEE]", 0),
    ]
    graph_rows["queries"] = [
        dict(zip(query_io.QUERY_SCHEMA.names, (query_id, kind, value, bool(searchable)), strict=True))
        for query_id, kind, value, searchable in sorted(queries)
    ]
    graph_rows["norm_queries"] = [
        {"norm": norm, "query_id": index, "mode": "exact"} for index, norm in enumerate(norms, start=1)
    ] + [{"norm": "HHH", "query_id": 50, "mode": "mass_swap"}, {"norm": "VVV", "query_id": 51, "mode": "mass_swap"}]
    graph_rows["form_queries"] = [{"form_id": 3, "query_id": 50}]
    observations = [
        (1, "s1", "catalogue", "AAA", 1, 101, "searchable"),
        (2, "s1", "appended", "AAA", 1, 102, "searchable"),
        (3, "s1", "catalogue", "CCC", 2, None, "not_applicable"),
        (4, "s1", "appended", "CCC", 3, None, "not_applicable"),
        (5, "s1", "appended", "DDD", 4, 103, "unsearchable"),
        (6, "s1", "appended", "EEE", 5, 104, "unsearchable"),
        (7, "s1", "catalogue", "FFF", 6, None, "not_applicable"),
        (8, "s1", "catalogue", "GGG", 7, None, "not_applicable"),
        (9, "s1", "catalogue", "HHH", 8, None, "not_applicable"),
        (10, "s2", "catalogue", "DDD", 4, None, "not_applicable"),
        (11, "s2", "catalogue", "AAA", 1, 101, "searchable"),
        (12, "s1", "catalogue", "VVV", 9, None, "not_applicable"),
        (13, "s1", "catalogue", "KKK", 10, None, "not_applicable"),
    ]
    graph_rows["owners"] = [
        dict(
            zip(
                query_io.OWNER_SCHEMA.names,
                (owner_id, sample, source, f"scan-{owner_id}", norm, form_id, bag, status, 1, owner_id - 1),
                strict=True,
            )
        )
        for owner_id, sample, source, norm, form_id, bag, status in (
            reversed(observations) if reverse else observations
        )
    ]
    for name, schema in query_io.QUERY_TABLE_SCHEMAS.items():
        pq.write_table(pa.Table.from_pylist(graph_rows[name], schema=schema), prepared / f"{name}.parquet")
    owners, n_norms = len(observations), len({row[3] for row in observations})
    sources = {
        source: {
            "owners": sum(row[2] == source for row in observations),
            "norms": len({row[3] for row in observations if row[2] == source}),
        }
        for source in query_io.SOURCES
    }
    coverage = query_coverage(prepared / "queries.parquet")
    preparation = {
        "schema": "package_mapping_preparation",
        "scientific_model": SEQUENCE_MATCHING_RELATION,
        "policy": POLICY,
        "complete": True,
        "files": {f"{name}.parquet": str(prepared / f"{name}.parquet") for name in query_io.QUERY_TABLE_SCHEMAS},
        "input_preparation": str(original),
        "cohort_input_manifest": str(census),
        "references": references,
        "auxiliary_taxonomy": auxiliary,
        "population": {"owners": owners, "norms": n_norms, "sources": sources, "population_coverage_complete": True},
        "query_counts": coverage["counts"],
    }
    write_json(prepared / "PREPARATION.json", preparation)
    rows = {
        ("uniref100", 0): [
            _hit(101, 111, "a"),
            _hit(101, 111, "b"),
            _hit(50, 21, "c"),
            _hit(3, 11, "d"),
            _hit(6, 111, "e"),
            _hit(6, 99, "f"),
            {**_hit(8, 11, "g"), "header": "shared cluster TaxID=11 RepID=EXPLICIT_HUMAN"},
        ],
        ("uniref100", 1): [_hit(102, 12, "h"), _hit(6, 40, "i"), _hit(6, 90, "j"), _hit(6, 99, "k"), _hit(51, 12, "l")],
        ("uhgp90", 0): [_hit(3, None, "m", "uhgp90"), _hit(9, None, "n", "uhgp90")],
        ("human", 0): [_hit(3, None, "o", "human")],
    }
    partition_counts = {
        reference: min(2, max(1, (Path(references[reference]).stat().st_size + 31) // 32))
        for reference in reducer.REFERENCES
    }
    shards = []
    for reference in reducer.REFERENCES:
        for partition in range(partition_counts[reference]):
            hits = rows.get((reference, partition), [])
            if reverse:
                hits = list(reversed(hits))
            path = scan / f"{reference}.{partition}.parquet"
            pq.write_table(pa.Table.from_pylist(hits, schema=HIT_SCHEMA), path)
            size = Path(references[reference]).stat().st_size
            count = partition_counts[reference]
            shards.append(
                {
                    "reference": reference,
                    "partition": partition,
                    "output": str(path),
                    "records": len(hits),
                    "hit_count": len(hits),
                    "queries_consumed": True,
                    "chunks": int(bool(hits)),
                    "query_visits": int(bool(hits)) * coverage["counts"]["searchable"],
                    "bytes": size * (partition + 1) // count - size * partition // count,
                }
            )
    if reverse:
        shards.reverse()
    manifest = {
        "schema": "package_mapping_scan",
        "scientific_model": SEQUENCE_MATCHING_RELATION,
        "policy": POLICY,
        "complete": True,
        "execution_complete": True,
        "queries_consumed": True,
        "preparation": str(prepared / "PREPARATION.json"),
        "references": references,
        "scanned_references": list(reducer.REFERENCES),
        "partitions": 2,
        "partition_counts": partition_counts,
        "chunk_residues": 32,
        "selected_partitions": [0, 1],
        "queries": coverage["counts"],
        "query_coverage": coverage,
        "shards": shards,
    }
    write_json(scan / "SCAN.json", manifest)
    return prepared, scan


def _reduce_fixture(root, run_reduction, *, reverse=False):
    prepared, scan = _fixture(root, reverse=reverse)
    output = root / "result"
    report = run_reduction(prepared, scan, output)
    owners = {row["owner_id"]: row for row in pq.read_table(output / "owner_outcomes.parquet").to_pylist()}
    peptides = {row["norm"]: row for row in pq.read_table(output / "peptide_maps.parquet").to_pylist()}
    memberships = pq.read_table(output / "memberships.parquet").to_pylist()
    return report, owners, peptides, memberships


def test_bag_union_form_isolation_shared_variants_and_order_independence(tmp_path, run_reduction):
    first = _reduce_fixture(tmp_path / "forward", run_reduction)
    second = _reduce_fixture(tmp_path / "reverse", run_reduction, reverse=True)
    report, owners, peptides, memberships = first
    assert first[1:] == second[1:]
    assert set(owners) == set(range(1, 14))
    assert set(peptides) == {"AAA", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "VVV", "KKK"}
    assert [owners[index]["all_hit_lca"] for index in (1, 2, 11)] == [11, 12, 11]
    assert peptides["AAA"]["all_hit_lca"] == 10
    assert peptides["AAA"]["owner_count"] == 3
    assert peptides["AAA"]["catalogue"]
    assert peptides["AAA"]["appended"]
    assert owners[3]["status"] == "complete_no_hit"
    assert owners[3]["all_hit_lca"] is None
    assert owners[4]["all_hit_lca"] == 21
    assert peptides["CCC"]["all_hit_lca"] == 21
    assert owners[9]["all_hit_lca"] == 21  # Same query also belongs to another norm's swap.
    assert peptides["VVV"]["all_hit_lca"] == 10  # Exact hit cannot suppress swap evidence.
    assert peptides["VVV"]["human_hit"]
    assert not peptides["VVV"]["host_crap_present"]  # Human representative is not a catalogue match.
    assert {
        tuple(row[key] for key in ("sample", "norm", "catalogue", "appended"))
        for row in memberships
        if row["norm"] == "AAA"
    } == {
        ("s1", "AAA", True, True),
        ("s2", "AAA", True, False),
    }
    assert report["owners"] == 13
    assert report["peptides"] == 9
    assert report["complete"]
    assert report["execution_complete"]
    # Distinct raw protein records remain available, even though duplicate TaxID
    # evidence is reduced to a sufficient query summary.
    raw = pq.read_table(tmp_path / "forward/scan/uniref100.0.parquet").to_pylist()
    assert {row["record_id"] for row in raw if row["query_id"] == 101} == {"uniref100/a", "uniref100/b"}


def test_taxonomy_and_search_completeness_are_independent_of_positive_hits(tmp_path, run_reduction):
    report, owners, peptides, _ = _reduce_fixture(tmp_path, run_reduction)
    invalid = peptides["GGG"]
    assert invalid["known_hit_lca"] == 11  # Merged ID resolves normally.
    assert invalid["invalid_taxid_count"] == 3  # Deleted, broken lineage, merge cycle; duplicate deletion counts once.
    assert invalid["status"] == "incomplete_taxonomy"
    assert invalid["search_complete"]
    assert not invalid["taxonomy_complete"]
    assert invalid["all_hit_lca"] is None
    assert invalid["all_hit_rank"] is None
    incomplete = peptides["DDD"]
    assert incomplete["known_hit_lca"] == 11
    assert incomplete["all_hit_lca"] is None
    assert incomplete["status"] == "incomplete_search_known_hits"
    assert incomplete["taxonomy_complete"]
    assert not incomplete["search_complete"]
    assert incomplete["uniref_hit"]
    assert incomplete["uhgp90_hit"]
    assert incomplete["host_crap_present"]
    assert incomplete["human_hit"]
    assert not incomplete["uniref_search_complete"]
    assert not incomplete["uhgp_search_complete"]
    assert not incomplete["host_crap_search_complete"]
    assert owners[10]["all_hit_lca"] == 11  # A complete observation is not contaminated by another owner's bag.
    assert peptides["EEE"]["status"] == "incomplete_search_no_known_hits"
    assert peptides["FFF"]["status"] == "complete_no_hit"
    assert peptides["FFF"]["search_complete"]
    assert not peptides["FFF"]["human_hit"]
    assert peptides["KKK"]["uhgp90_hit"]
    assert peptides["KKK"]["status"] == "complete_no_hit"
    assert report["population"]["owners"] == 13
    assert not report["search_complete"]
    assert all(row["population_coverage_complete"] for row in peptides.values())


@pytest.mark.parametrize("all_invalid", [False, True])
def test_taxonomy_summaries_cross_batches_and_union_duplicate_routes(tmp_path, monkeypatch, run_reduction, all_invalid):
    prepared, scan = _fixture(tmp_path)
    preparation = read_json(prepared / "PREPARATION.json")
    links = {
        "norm_queries": {"norm": "AAA", "query_id": 50, "mode": "mass_swap"},
        "form_queries": {"form_id": 1, "query_id": 50},
    }
    for name, row in links.items():
        path = prepared / f"{name}.parquet"
        table = pq.read_table(path)
        pq.write_table(pa.concat_tables([table, pa.Table.from_pylist([row], schema=table.schema)]), path)
        preparation["files"][f"{name}.parquet"] = str(path)
    write_json(prepared / "PREPARATION.json", preparation)
    manifest = read_json(scan / "SCAN.json")
    manifest["preparation"] = str(prepared / "PREPARATION.json")
    taxids = [40, 90, 99] + ([] if all_invalid else [11, 111])
    for shard in manifest["shards"]:
        if shard["reference"] != "uniref100":
            continue
        rows = (
            [_hit(query, taxid, f"{query}-{taxid}") for query in (1, 50, 101) for taxid in taxids]
            if shard["partition"] == 0
            else []
        )
        path = Path(shard["output"])
        pq.write_table(pa.Table.from_pylist(rows, schema=HIT_SCHEMA), path, row_group_size=2)
        shard.update(
            output=str(path),
            records=len(rows),
            hit_count=len(rows),
            chunks=int(bool(rows)),
            query_visits=int(bool(rows)) * manifest["queries"]["searchable"],
        )
    write_json(scan / "SCAN.json", manifest)
    original_batches = reducer.relations.scan_batches

    def small_batches(paths, **kwargs):
        kwargs["batch_size"] = 2
        yield from original_batches(paths, **kwargs)

    monkeypatch.setattr(reducer.relations, "scan_batches", small_batches)
    output = tmp_path / "result"
    run_reduction(prepared, scan, output)
    owner = next(row for row in pq.read_table(output / "owner_outcomes.parquet").to_pylist() if row["owner_id"] == 1)
    peptide = next(row for row in pq.read_table(output / "peptide_maps.parquet").to_pylist() if row["norm"] == "AAA")
    for row in (owner, peptide):
        assert row["invalid_taxid_count"] == 3
        assert row["known_hit_lca"] == (None if all_invalid else 11)
        assert row["all_hit_lca"] is None
        assert row["uniref_hit"]
        assert not row["taxonomy_complete"]
        assert row["search_complete"]
        assert row["status"] == "incomplete_taxonomy"


@pytest.mark.parametrize("failure", ["probe", "missing", "duplicate", "queries", "partial-queries"])
def test_rejects_incomplete_reference_or_query_search(tmp_path, failure, run_reduction):
    prepared, scan = _fixture(tmp_path)
    manifest = read_json(scan / "SCAN.json")
    if failure == "probe":
        manifest["complete"] = False
    elif failure == "missing":
        manifest["shards"].pop()
    elif failure == "duplicate":
        manifest["shards"].append(copy.deepcopy(manifest["shards"][0]))
    elif failure == "queries":
        manifest["query_coverage"]["counts"]["total"] += 1
    elif failure == "partial-queries":
        manifest["shards"][0]["query_visits"] -= 1
    write_json(scan / "SCAN.json", manifest)
    with pytest.raises(ValueError):
        run_reduction(prepared, scan, tmp_path / "result")
    assert not (tmp_path / "result/REDUCTION.json").exists()


@pytest.mark.parametrize("query_id", [9999, 103])
def test_rejects_unknown_or_unsearchable_hit_queries(tmp_path, query_id, run_reduction):
    prepared, scan = _fixture(tmp_path)
    manifest = read_json(scan / "SCAN.json")
    shard = next(item for item in manifest["shards"] if item["reference"] == "uniref100")
    path = Path(shard["output"])
    pq.write_table(pa.Table.from_pylist([_hit(query_id, 11, "invalid")], schema=HIT_SCHEMA), path)
    shard["output"] = str(path)
    shard["hit_count"] = 1
    write_json(scan / "SCAN.json", manifest)
    with pytest.raises(ValueError, match="Unknown or unsearchable"):
        run_reduction(prepared, scan, tmp_path / "result")
    assert not (tmp_path / "result/REDUCTION.json").exists()


@pytest.mark.parametrize(("field", "value"), [("header", ""), ("taxid", None), ("taxid", 0)])
def test_rejects_invalid_protein_evidence_before_deduplication(tmp_path, run_reduction, field, value):
    prepared, scan = _fixture(tmp_path)
    manifest = read_json(scan / "SCAN.json")
    shard = next(item for item in manifest["shards"] if item["reference"] == "uniref100")
    path = Path(shard["output"])
    valid = _hit(101, 11, "valid")
    invalid = {**valid, field: value}
    pq.write_table(pa.Table.from_pylist([valid, invalid], schema=HIT_SCHEMA), path)
    shard["output"] = str(path)
    shard["hit_count"] = 2
    write_json(scan / "SCAN.json", manifest)
    with pytest.raises(ValueError, match=r"provenance|TaxID"):
        run_reduction(prepared, scan, tmp_path / "result")
    assert not (tmp_path / "result/REDUCTION.json").exists()


def test_sorted_population_aggregation_preserves_large_cross_batch_groups(tmp_path):
    first = reducer.RESULT_BATCH_SIZE_ROWS + 10
    second = 2 * reducer.RESULT_BATCH_SIZE_ROWS + 11
    total = first + second + 5
    schema = pa.schema(
        [("norm", pa.string()), ("owner_count", pa.int64()), ("catalogue", pa.bool_()), ("search_complete", pa.bool_())]
    )
    path = tmp_path / "owners.parquet"
    pq.write_table(
        pa.table(
            {
                "norm": ["A"] * first + ["B"] * second + ["C"] * 5,
                "owner_count": [1] * total,
                "catalogue": [True] + [False] * (total - 1),
                "search_complete": [True] * (first + second - 1) + [False] + [True] * 5,
            },
            schema=schema,
        ),
        path,
    )
    result = reducer._aggregate(
        path,
        tmp_path / "population.parquet",
        ("norm",),
        schema,
        {"owner_count": "sum", "catalogue": "max", "search_complete": "min"},
    )
    assert pq.read_table(result).to_pylist() == [
        {"norm": "A", "owner_count": first, "catalogue": True, "search_complete": True},
        {"norm": "B", "owner_count": second, "catalogue": False, "search_complete": False},
        {"norm": "C", "owner_count": 5, "catalogue": False, "search_complete": True},
    ]
