"""Reduce package-sequence searches without expanding variants onto spectral owners."""

import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from itertools import batched, chain, groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import package_mapping_queries as query_io
from experiments.metaproteomics_explorations import taxonomy_summary as taxonomy_io
from experiments.metaproteomics_explorations.mapping_contract import (
    read_json,
    result_status,
    write_json,
)
from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA, query_coverage

REFERENCES = ("uniref100", "uhgp90", "human", "crap")
BATCH_SIZE = 65536
SUMMARY_FLAGS = (
    "population_coverage_complete",
    "search_complete",
    "taxonomy_complete",
    "uniref_hit",
    "uhgp90_hit",
    "human_hit",
    "host_crap_present",
)
OUTCOME_FIELDS = [
    ("population_coverage_complete", pa.bool_()),
    ("search_complete", pa.bool_()),
    ("taxonomy_complete", pa.bool_()),
    ("known_hit_lca", pa.int64()),
    ("all_hit_lca", pa.int64()),
    ("known_hit_name", pa.string()),
    ("known_hit_rank", pa.string()),
    ("all_hit_name", pa.string()),
    ("all_hit_rank", pa.string()),
    ("invalid_taxid_count", pa.int64()),
    ("uniref_hit", pa.bool_()),
    ("uhgp90_hit", pa.bool_()),
    ("human_hit", pa.bool_()),
    ("uniref_search_complete", pa.bool_()),
    ("uhgp_search_complete", pa.bool_()),
    ("host_crap_present", pa.bool_()),
    ("host_crap_search_complete", pa.bool_()),
    ("status", pa.string()),
]
OWNER_SCHEMA = pa.schema(
    [
        ("owner_id", pa.int64()),
        ("sample", pa.string()),
        ("source", pa.string()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("form_id", pa.int64()),
        ("bag_query_id", pa.int64()),
        ("bag_status", pa.string()),
        *OUTCOME_FIELDS,
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("catalogue", pa.bool_()),
        ("appended", pa.bool_()),
        ("owner_count", pa.int64()),
        *OUTCOME_FIELDS,
    ]
)
MEMBERSHIP_SCHEMA = pa.schema(
    [
        ("sample", pa.string()),
        ("norm", pa.string()),
        ("catalogue", pa.bool_()),
        ("appended", pa.bool_()),
    ]
)


def _manifest_path(path: Path, filename: str) -> Path:
    path = Path(path)
    return path / filename if path.is_dir() else path


def _check_sources(preparation: dict, scan: dict) -> None:
    if scan.get("references") != preparation["references"]:
        raise ValueError("Scan reference paths differ from preparation")
    if scan.get("scanned_references") != list(REFERENCES):
        raise ValueError("Scan does not cover all required reference kinds")
    if set(preparation["references"]) != {*REFERENCES, "nodes", "names"}:
        raise ValueError("Preparation does not bind all required references")
    if set(preparation["auxiliary_taxonomy"]) != {"merged.dmp", "delnodes.dmp"}:
        raise ValueError("Preparation does not bind merged/deleted taxonomy")


def _scan_grid(preparation: dict, scan: dict) -> set[tuple[str, int]]:
    partitions = scan.get("partitions")
    if type(partitions) is not int or partitions < 1:
        raise ValueError("Invalid scan partition count")
    selected = scan.get("selected_partitions", [])
    if (
        not selected
        or any(type(partition) is not int or not 0 <= partition < partitions for partition in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Scan selected partitions are invalid")
    chunk_residues = scan.get("chunk_residues")
    if type(chunk_residues) is not int or chunk_residues < 1:
        raise ValueError("Invalid scan chunk size")
    partition_counts = {
        reference: min(
            partitions,
            max(1, (Path(preparation["references"][reference]).stat().st_size + chunk_residues - 1) // chunk_residues),
        )
        for reference in REFERENCES
    }
    if scan.get("partition_counts") != partition_counts:
        raise ValueError("Scan reference partition counts are inconsistent")
    expected = {(reference, partition) for reference in REFERENCES for partition in range(partition_counts[reference])}
    if {key for key in expected if key[1] in selected} != expected:
        raise ValueError("Scan selected partitions are not the complete exact set")
    return expected


def _check_scan_shards(preparation: dict, scan: dict, expected: set[tuple[str, int]]) -> None:
    seen = set()
    shard_paths = set()
    for shard in scan.get("shards", []):
        key = (shard.get("reference"), shard.get("partition"))
        if key not in expected or key in seen:
            raise ValueError(f"Duplicate or unexpected scan partition: {key}")
        if shard.get("queries_consumed") is not True:
            raise ValueError(f"Scan partition did not consume all queries: {key}")
        path = str(Path(shard["output"]).resolve())
        if path in shard_paths:
            raise ValueError("A hit shard is reused for multiple partitions")
        if type(shard.get("hit_count")) is not int or shard["hit_count"] < 0:
            raise ValueError("Invalid shard hit count")
        size = Path(preparation["references"][key[0]]).stat().st_size
        count = scan["partition_counts"][key[0]]
        expected_bytes = size * (key[1] + 1) // count - size * key[1] // count
        if shard.get("bytes") != expected_bytes or type(shard.get("records")) is not int or shard["records"] < 0:
            raise ValueError(f"Invalid reference partition consumption: {key}")
        chunks = shard.get("chunks")
        visits = shard.get("query_visits")
        if (
            type(chunks) is not int
            or chunks < 0
            or type(visits) is not int
            or visits != chunks * preparation["query_counts"]["searchable"]
            or (shard["records"] > 0 and chunks == 0)
        ):
            raise ValueError(f"Incomplete partition query coverage: {key}")
        seen.add(key)
        shard_paths.add(path)
    if seen != expected:
        raise ValueError("Scan is missing reference partitions")


def _validate_manifests(prepared: Path, scan_output: Path) -> tuple[dict, dict, str, str]:
    preparation_path = _manifest_path(prepared, "PREPARATION.json").resolve()
    scan_path = _manifest_path(scan_output, "SCAN.json").resolve()
    preparation = read_json(preparation_path)
    scan = read_json(scan_path)
    if preparation.get("schema") != "package_mapping_preparation/v1" or preparation.get("complete") is not True:
        raise ValueError("Package preparation is incompatible or incomplete")
    if scan.get("schema") != "package_mapping_scan/v1" or scan.get("complete") is not True:
        raise ValueError("Package scan is incompatible or incomplete; probes cannot be reduced")
    if scan.get("execution_complete") is not True or scan.get("queries_consumed") is not True:
        raise ValueError("Scan execution or query coverage is incomplete")
    if any(manifest.get("scientific_model") != MODEL for manifest in (preparation, scan)):
        raise ValueError("Scientific model does not match package mapping")
    if any(manifest.get("policy") != POLICY for manifest in (preparation, scan)):
        raise ValueError("Package policy is incompatible")
    preparation_record = str(preparation_path)
    scan_record = str(scan_path)
    if scan.get("preparation") != preparation_record:
        raise ValueError("Scan belongs to another preparation")
    _check_sources(preparation, scan)
    _check_scan_shards(preparation, scan, _scan_grid(preparation, scan))
    if scan.get("queries") != preparation.get("query_counts"):
        raise ValueError("Scan query census differs from preparation")
    return preparation, scan, preparation_record, scan_record


def _file(preparation: dict, name: str) -> Path:
    return Path(preparation["files"][f"{name}.parquet"])


def _join_files(  # noqa: PLR0913 -- explicit bounded scientific stages
    left: Path,
    right: Path,
    left_keys: tuple[str, ...],
    right_keys: tuple[str, ...],
    schema: pa.Schema,
    output: Path,
    memory_bytes: int,
    *,
    how: str = "inner",
) -> Path:
    files.write_batches(
        output,
        schema,
        files.join(
            query_io.relation(left, left_keys),
            query_io.relation(right, right_keys),
            left_keys,
            right_keys,
            schema,
            how=how,
            memory_bytes=memory_bytes,
        ),
    )
    return output


def _sort(path: Path, output: Path, keys: tuple[str, ...], memory_bytes: int, *, unique: bool = False) -> Path:
    files.sort_files(path, output, keys, memory_bytes=memory_bytes, unique=unique)
    return output


def _reject_invalid(mask: pa.Array, message: str) -> None:
    if pc.any(pc.fill_null(mask, True)).as_py():  # noqa: FBT003 -- required NULL fields are invalid
        raise ValueError(message)


def _ordered_unique(path: Path, keys: tuple[str, ...]) -> bool:
    previous = None
    for batch in files.scan_batches(path, columns=keys):
        if not len(batch):
            continue
        first = tuple((value is None, value) for value in (batch.column(name)[0].as_py() for name in keys))
        if previous is not None and previous >= first:
            return False
        equal = pa.array(np.ones(len(batch) - 1, dtype=bool))
        decreasing = pa.array(np.zeros(len(batch) - 1, dtype=bool))
        for name in keys:
            column = batch.column(name)
            left, right = column.slice(0, len(batch) - 1), column.slice(1)
            left_null, right_null = pc.is_null(left), pc.is_null(right)
            greater = pc.or_(
                pc.fill_null(pc.greater(left, right), False),  # noqa: FBT003 -- NULL order is handled separately
                pc.and_(left_null, pc.invert(right_null)),
            )
            decreasing = pc.or_(decreasing, pc.and_(equal, greater))
            same = pc.or_(
                pc.fill_null(pc.equal(left, right), False),  # noqa: FBT003 -- NULL equality is handled separately
                pc.and_(left_null, right_null),
            )
            equal = pc.and_(equal, same)
        if pc.any(pc.or_(decreasing, equal)).as_py():
            return False
        previous = tuple(
            (value is None, value) for value in (batch.column(name)[len(batch) - 1].as_py() for name in keys)
        )
    return True


def _validate_prepared_files(  # noqa: C901, PLR0912, PLR0915 -- explicit bounded scientific stages
    preparation: dict, memory_gb: int, coverage: dict
) -> dict:
    memory_bytes = memory_gb * 1024**3
    paths = {}
    for name, schema in query_io.GRAPH_SCHEMAS.items():
        path = Path(preparation["files"][f"{name}.parquet"])
        if not pq.read_schema(path).equals(schema):
            raise ValueError(f"Invalid prepared relation schema: {name}")
        paths[name] = path
    if coverage["counts"] != preparation["query_counts"]:
        raise ValueError("Prepared query census mismatch")
    evidence_ids = set()
    for row in files.scan_rows(paths["evidence_files"]):
        if type(row["file_id"]) is not int or row["file_id"] < 1 or row["file_id"] in evidence_ids:
            raise ValueError("Invalid evidence file ID")
        evidence_ids.add(row["file_id"])
    evidence_values = pa.array(sorted(evidence_ids), type=pa.int64())
    sources = pa.array(query_io.SOURCES)
    statuses = pa.array(["searchable", "unsearchable", "not_applicable"])
    for batch in files.scan_batches(paths["owners"]):
        invalid = pc.or_(
            pc.less_equal(batch.column("owner_id"), 0), pc.invert(pc.is_in(batch.column("source"), value_set=sources))
        )
        for name in ("sample", "spectrum", "norm"):
            invalid = pc.or_(invalid, pc.equal(batch.column(name), ""))
        _reject_invalid(invalid, "Invalid prepared owner")
        _reject_invalid(
            pc.or_(
                pc.invert(pc.is_in(batch.column("evidence_file_id"), value_set=evidence_values)),
                pc.less(batch.column("evidence_row"), 0),
            ),
            "Owner evidence linkage is invalid",
        )
        _reject_invalid(
            pc.or_(
                pc.invert(pc.is_in(batch.column("bag_status"), value_set=statuses)),
                pc.not_equal(
                    pc.equal(batch.column("bag_status"), "not_applicable"), pc.is_null(batch.column("bag_query_id"))
                ),
            ),
            "Invalid owner/form/bag ownership",
        )
    with TemporaryDirectory(prefix="validate-package-files-") as temporary:
        work = Path(temporary)
        for name, keys in (
            ("owners", ("owner_id",)),
            ("owners", ("sample", "spectrum")),
            ("forms", ("form_id",)),
            ("norm_queries", ("norm", "query_id", "mode")),
            ("form_queries", ("form_id", "query_id")),
        ):
            if _ordered_unique(paths[name], keys):
                continue
            key_values = query_io.project(paths[name], work / "keys.parquet", {key: key for key in keys})
            unique = _sort(key_values, work / "unique.parquet", keys, memory_bytes, unique=True)
            if query_io.relation(unique, ()).rows != query_io.relation(paths[name], ()).rows:
                raise ValueError(f"Duplicate prepared relation key: {name}")
        form_keys = query_io.project(
            paths["forms"], work / "form_keys.parquet", {"form_id": "linked_form_id", "norm": "form_norm"}
        )
        form_keys = _sort(form_keys, work / "form_keys.sorted.parquet", ("linked_form_id",), memory_bytes)
        owners = query_io.project(
            paths["owners"], work / "owners.form.values.parquet", {"form_id": "form_id", "norm": "norm"}
        )
        owners = _sort(owners, work / "owners.form.parquet", ("form_id",), memory_bytes)
        schema = pa.schema([*pq.read_schema(owners), ("linked_form_id", pa.int64()), ("form_norm", pa.string())])
        linked = _join_files(
            owners,
            form_keys,
            ("form_id",),
            ("linked_form_id",),
            schema,
            work / "owners.checked.parquet",
            memory_bytes,
            how="left",
        )
        for batch in files.scan_batches(linked):
            _reject_invalid(
                pc.or_(
                    pc.is_null(batch.column("linked_form_id")),
                    pc.not_equal(batch.column("norm"), batch.column("form_norm")),
                ),
                "Invalid owner/form/bag ownership",
            )
        query_keys = query_io.project(
            paths["queries"],
            work / "query_keys.parquet",
            {
                "query_id": "linked_query_id",
                "kind": "query_kind",
                "searchable": "query_searchable",
            },
        )
        owners = query_io.project(
            paths["owners"],
            work / "owners.bag.values.parquet",
            {"bag_query_id": "bag_query_id", "bag_status": "bag_status"},
        )
        owners = _sort(owners, work / "owners.bag.parquet", ("bag_query_id",), memory_bytes)
        schema = pa.schema(
            [
                *pq.read_schema(owners),
                ("linked_query_id", pa.int64()),
                ("query_kind", pa.string()),
                ("query_searchable", pa.bool_()),
            ]
        )
        linked = _join_files(
            owners,
            query_keys,
            ("bag_query_id",),
            ("linked_query_id",),
            schema,
            work / "bags.checked.parquet",
            memory_bytes,
            how="left",
        )
        for batch in files.scan_batches(linked):
            selected = batch.filter(pc.not_equal(batch.column("bag_status"), "not_applicable"))
            _reject_invalid(
                pc.or_(
                    pc.or_(
                        pc.is_null(selected.column("linked_query_id")),
                        pc.not_equal(selected.column("query_kind"), "bag"),
                    ),
                    pc.not_equal(
                        selected.column("query_searchable"), pc.equal(selected.column("bag_status"), "searchable")
                    ),
                ),
                "Invalid owner/form/bag ownership",
            )
        for name, schema in (
            ("norm_queries", query_io.NORM_QUERY_SCHEMA),
            ("form_queries", query_io.FORM_QUERY_SCHEMA),
        ):
            links = _sort(paths[name], work / f"{name}.ordered.parquet", ("query_id",), memory_bytes)
            joined_schema = pa.schema([*schema, ("linked_query_id", pa.int64()), ("query_kind", pa.string())])
            linked = _join_files(
                links,
                query_keys,
                ("query_id",),
                ("linked_query_id",),
                joined_schema,
                work / f"{name}.checked.parquet",
                memory_bytes,
                how="left",
            )
            for batch in files.scan_batches(linked):
                invalid = pc.or_(
                    pc.is_null(batch.column("linked_query_id")), pc.not_equal(batch.column("query_kind"), "sequence")
                )
                if name == "norm_queries":
                    invalid = pc.or_(invalid, pc.equal(batch.column("norm"), ""))
                    invalid = pc.or_(
                        invalid, pc.invert(pc.is_in(batch.column("mode"), value_set=pa.array(["exact", "mass_swap"])))
                    )
                _reject_invalid(invalid, "Invalid sequence ownership")
        form_links = _sort(paths["form_queries"], work / "formlinks.ordered.parquet", ("form_id",), memory_bytes)
        schema = pa.schema([*query_io.FORM_QUERY_SCHEMA, ("linked_form_id", pa.int64())])
        linked = _join_files(
            form_links,
            form_keys,
            ("form_id",),
            ("linked_form_id",),
            schema,
            work / "formlinks.checked.parquet",
            memory_bytes,
            how="left",
        )
        for batch in files.scan_batches(linked, columns=["linked_form_id"]):
            _reject_invalid(pc.is_null(batch.column("linked_form_id")), "Invalid modified-form ownership")
        exact_schema = pa.schema([("norm", pa.string())])
        files.write_batches(
            work / "exact.raw.parquet",
            exact_schema,
            (
                batch.filter(pc.equal(batch.column("mode"), "exact")).select(["norm"])
                for batch in files.scan_batches(paths["norm_queries"])
            ),
        )
        exact = _sort(work / "exact.raw.parquet", work / "exact.parquet", ("norm",), memory_bytes, unique=True)
        norms = query_io.project(paths["owners"], work / "norms.raw.parquet", {"norm": "owner_norm"})
        norms = _sort(norms, work / "norms.parquet", ("owner_norm",), memory_bytes, unique=True)
        schema = pa.schema([("owner_norm", pa.string()), ("norm", pa.string())])
        linked = _join_files(
            norms, exact, ("owner_norm",), ("norm",), schema, work / "exact.checked.parquet", memory_bytes, how="left"
        )
        for batch in files.scan_batches(linked, columns=["norm"]):
            _reject_invalid(pc.is_null(batch.column("norm")), "Owner peptide lacks an exact query")
        query_io.project(paths["owners"], work / "owners.parquet", {"source": "source", "norm": "norm"})
        population = query_io._owner_population(work, memory_bytes)
    if population != preparation.get("population"):
        raise ValueError("Prepared owner/peptide/source census mismatch or population incomplete")
    return population


TAXA_SCHEMA = pa.schema([("query_id", pa.int64()), ("taxid", pa.int64())])
PRESENCE_SCHEMA = pa.schema([("query_id", pa.int64()), ("reference", pa.string())])
GROUP_SCHEMA = pa.schema(
    [
        ("group_id", pa.int64()),
        ("form_id", pa.int64()),
        ("bag_key", pa.int64()),
        ("bag_status", pa.string()),
        ("norm", pa.string()),
        ("owner_count", pa.int64()),
        ("catalogue", pa.bool_()),
        ("appended", pa.bool_()),
        ("search_complete", pa.bool_()),
    ]
)
POPULATION_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("owner_count", pa.int64()),
        ("catalogue", pa.bool_()),
        ("appended", pa.bool_()),
        ("search_complete", pa.bool_()),
    ]
)


def _validate_hit_batch(batch: pa.RecordBatch, reference: str, path: Path) -> None:
    for name in ("query_id", "protein_id", "record_id", "header"):
        values = batch.column(name)
        if values.null_count or (name != "query_id" and pc.any(pc.equal(values, "")).as_py()):
            raise ValueError(f"Invalid protein provenance in {path}")
    if reference == "uniref100":
        values = batch.column("taxid")
        if values.null_count or pc.any(pc.less_equal(values, 0)).as_py():
            raise ValueError("UniRef hit is missing a positive integer TaxID")


def _ingest(  # noqa: C901, PLR0913 -- exhaustive evidence, provenance and resource validation
    scan: dict,
    work: Path,
    progress: Callable,
    memory_gb: int,
    *,
    query_path: Path,
    threads: int = 1,
) -> dict:
    memory_bytes = memory_gb * 1024**3
    totals = Counter()

    def batches(*, reference_numeric: bool) -> Iterator[pa.RecordBatch | pa.Table]:
        for shard in scan["shards"]:
            if (shard["reference"] == "uniref100") != reference_numeric:
                continue
            path = Path(shard["output"])
            with pq.ParquetFile(path) as parquet:
                if not parquet.schema_arrow.equals(HIT_SCHEMA) or parquet.metadata.num_rows != shard["hit_count"]:
                    raise ValueError(f"Invalid hit-shard schema/count: {path}")
                consumed = 0
                for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
                    _validate_hit_batch(batch, shard["reference"], path)
                    table = pa.Table.from_batches([batch])
                    if reference_numeric:
                        human = table.filter(
                            pc.match_substring_regex(table["header"], r"(?:^| )RepID=[^ ]+_HUMAN(?: |$)")
                        ).select(["query_id"])
                        human_presence.write_table(
                            human.append_column("reference", pa.repeat("human_representative", len(human))).cast(
                                PRESENCE_SCHEMA
                            )
                        )
                        yield table.select(TAXA_SCHEMA.names)
                    else:
                        yield table.select(["query_id"]).append_column(
                            "reference", pa.repeat(shard["reference"], len(table))
                        )
                    consumed += len(batch)
                    totals["raw"] += len(batch)
                    progress("Reduced {:,} raw protein hits", totals["raw"])
                if consumed != shard["hit_count"]:
                    raise ValueError(f"Did not consume all hit rows: {path}")

    human_path = work / "human_representative_presence.parquet"
    with pq.ParquetWriter(human_path, PRESENCE_SCHEMA) as human_presence:
        files.sort_relation(
            batches(reference_numeric=True),
            TAXA_SCHEMA,
            tuple(TAXA_SCHEMA.names),
            work / "query_taxa.parquet",
            memory_bytes=memory_bytes,
            unique=True,
            threads=threads,
        )
    files.sort_relation(
        chain(batches(reference_numeric=False), files.scan_batches(human_path)),
        PRESENCE_SCHEMA,
        tuple(PRESENCE_SCHEMA.names),
        work / "query_presence.parquet",
        memory_bytes=memory_bytes,
        unique=True,
        threads=threads,
    )
    observed_schema = pa.schema([("query_id", pa.int64())])

    files.sort_relation(
        (
            batch
            for name in ("query_taxa", "query_presence")
            for batch in files.scan_batches(work / f"{name}.parquet", columns=["query_id"])
        ),
        observed_schema,
        ("query_id",),
        work / "observed.parquet",
        memory_bytes=memory_bytes,
        unique=True,
    )
    searchable = work / "searchable.ids.parquet"
    files.write_batches(
        searchable,
        observed_schema,
        (
            batch.filter(batch.column("searchable")).select(["query_id"])
            for batch in files.scan_batches(query_path, columns=["query_id", "searchable"])
        ),
    )
    lookup = files.build_lookup(searchable, "query_id", work / "searchable.index")
    keys = np.load(lookup["keys"], mmap_mode="r", allow_pickle=False)
    try:
        for batch in files.scan_batches(work / "observed.parquet"):
            ids = batch.column("query_id").to_numpy()
            positions = np.searchsorted(keys, ids)
            found = positions < len(keys)
            if len(keys):
                found[found] = keys[positions[found]] == ids[found]
            if not found.all():
                raise ValueError("Unknown or unsearchable hit query ID")
    finally:
        del keys
    return {
        "query_taxa": work / "query_taxa.parquet",
        "query_presence": work / "query_presence.parquet",
        "active_queries": work / "observed.parquet",
        "raw_count": totals["raw"],
    }


def _aggregate_batches(
    batches: Iterable[pa.RecordBatch | pa.Table], keys: tuple[str, ...], schema: pa.Schema, aggregates: dict[str, str]
) -> Iterator[pa.Table]:
    """Reduce sorted groups natively, retaining only one cross-batch boundary."""
    operations = list(aggregates.items())

    def grouped(table: pa.Table) -> pa.Table:
        result = table.group_by(list(keys), use_threads=False).aggregate(operations)
        result = result.rename_columns([*keys, *aggregates]).select(schema.names).cast(schema)
        return result.take(pc.sort_indices(result, sort_keys=[(name, "ascending") for name in keys]))

    def key(table: pa.Table, index: int) -> tuple:
        return tuple(table[name][index].as_py() for name in keys)

    pending = None
    for batch in batches:
        current = grouped(batch if isinstance(batch, pa.Table) else pa.Table.from_batches([batch]))
        if not len(current):
            continue
        if pending is not None:
            previous_key, current_key = key(pending, 0), key(current, 0)
            if previous_key > current_key:
                raise ValueError("Aggregation input is not sorted by its group keys")
            if previous_key == current_key:
                first = grouped(pa.concat_tables([pending, current.slice(0, 1)]))
                current = pa.concat_tables([first, current.slice(1)])
            else:
                yield pending
        if len(current) > 1:
            yield current.slice(0, len(current) - 1)
        pending = current.slice(len(current) - 1)
    if pending is not None:
        yield pending


def _aggregate(path: Path, output: Path, keys: tuple[str, ...], schema: pa.Schema, aggregates: dict[str, str]) -> Path:
    files.write_batches(output, schema, _aggregate_batches(files.scan_batches(path), keys, schema, aggregates))
    return output


def _factor(  # noqa: C901 -- explicit bounded scientific stages
    preparation: dict,
    evidence: dict,
    work: Path,
    memory_gb: int,
    progress: Callable,
) -> dict:
    memory_bytes = memory_gb * 1024**3
    result = dict(evidence)
    lookup = files.build_lookup(evidence["active_queries"], "query_id", work / "active_query_index")
    active_ids = np.load(lookup["keys"], mmap_mode="r", allow_pickle=False)
    for level, name, key in (("norm", "norm_queries", "norm"), ("form", "form_queries", "form_id")):
        schema = pa.schema([(key, pa.string() if key == "norm" else pa.int64()), ("link_query_id", pa.int64())])

        def selected_links() -> Iterator[pa.Table]:
            for batch in files.scan_batches(_file(preparation, name), columns=[key, "query_id"]):
                ids = batch.column("query_id").to_numpy()
                selected = np.zeros(len(batch), dtype=bool)
                if len(active_ids):
                    positions = np.searchsorted(active_ids, ids)
                    within = positions < len(active_ids)
                    selected[within] = active_ids[positions[within]] == ids[within]
                if selected.any():
                    yield pa.Table.from_batches([batch]).filter(pa.array(selected)).rename_columns(schema.names)

        links = work / f"{level}.link.keys.parquet"
        files.write_batches(links, schema, selected_links())
        links = _sort(links, work / f"{level}.links.parquet", ("link_query_id", key), memory_bytes, unique=True)
        for suffix, value, dtype in (("taxa", "taxid", pa.int64()), ("presence", "reference", pa.string())):
            right = query_io.project(
                evidence[f"query_{suffix}"],
                work / f"{level}.{suffix}.keys.parquet",
                {"query_id": "evidence_query_id", value: value},
            )
            schema = pa.schema([(key, pa.string() if key == "norm" else pa.int64()), (value, dtype)])
            joined = files.join(
                query_io.relation(links, ("link_query_id",)),
                query_io.relation(right, ("evidence_query_id",)),
                ("link_query_id",),
                ("evidence_query_id",),
                schema,
                memory_bytes=memory_bytes,
            )
            target = work / f"{level}_{suffix}.parquet"
            files.sort_relation(joined, schema, tuple(schema.names), target, memory_bytes=memory_bytes, unique=True)
            result[f"{level}_{suffix}"] = target
    group_values_schema = pa.schema(list(GROUP_SCHEMA)[1:])
    owner_source = _file(preparation, "owners")

    def group_values() -> Iterator[pa.RecordBatch | pa.Table]:
        for batch in files.scan_batches(owner_source):
            table = pa.Table.from_batches([batch])
            yield pa.table(
                {
                    "form_id": table["form_id"],
                    "bag_key": pc.fill_null(table["bag_query_id"], -1),
                    "bag_status": table["bag_status"],
                    "norm": table["norm"],
                    "owner_count": pa.repeat(1, len(table)),
                    "catalogue": pc.equal(table["source"], "catalogue"),
                    "appended": pc.equal(table["source"], "appended"),
                    "search_complete": pc.not_equal(table["bag_status"], "unsearchable"),
                },
                schema=group_values_schema,
            )

    keys = ("form_id", "bag_key", "bag_status", "norm")
    files.sort_relation(
        group_values(), group_values_schema, keys, work / "group_values.parquet", memory_bytes=memory_bytes
    )
    grouped = _aggregate(
        work / "group_values.parquet",
        work / "group_aggregates.parquet",
        keys,
        group_values_schema,
        {"owner_count": "sum", "catalogue": "max", "appended": "max", "search_complete": "min"},
    )
    query_io._numbered(grouped, work / "groups.parquet", GROUP_SCHEMA, "group_id")
    result["groups"] = work / "groups.parquet"
    norms = query_io.project(
        result["groups"], work / "population_norm_values.parquet", {name: name for name in POPULATION_SCHEMA.names}
    )
    norms = _sort(norms, work / "population_norm_ordered.parquet", ("norm",), memory_bytes)
    result["population_norms"] = _aggregate(
        norms,
        work / "population_norms.parquet",
        ("norm",),
        POPULATION_SCHEMA,
        {"owner_count": "sum", "catalogue": "max", "appended": "max", "search_complete": "min"},
    )
    for name, columns in (
        ("population_forms", {"norm": "norm", "form_id": "form_id"}),
        ("population_bags", {"norm": "norm", "bag_key": "query_id"}),
    ):
        path = query_io.project(result["groups"], work / f"{name}.raw.parquet", columns)
        if name == "population_bags":
            schema = pq.read_schema(path)
            files.write_batches(
                work / f"{name}.selected.parquet",
                schema,
                (
                    pa.Table.from_batches([batch]).filter(pc.greater_equal(batch.column("query_id"), 0))
                    for batch in files.scan_batches(path)
                ),
            )
            path = work / f"{name}.selected.parquet"
        result[name] = _sort(path, work / f"{name}.parquet", tuple(columns.values()), memory_bytes, unique=True)
    progress("Factored shared query evidence and ownership files", stage=True)
    return result


def _outcome(values: dict, references: set[str], *, search_complete: bool) -> dict:
    all_lca = values["known_hit_lca"] if search_complete and values["taxonomy_complete"] else None
    return {
        "population_coverage_complete": True,
        "search_complete": bool(search_complete),
        "taxonomy_complete": values["taxonomy_complete"],
        "known_hit_lca": values["known_hit_lca"],
        "all_hit_lca": all_lca,
        "known_hit_name": values["known_hit_name"],
        "known_hit_rank": values["known_hit_rank"],
        "all_hit_name": values["known_hit_name"] if all_lca else None,
        "all_hit_rank": values["known_hit_rank"] if all_lca else None,
        "invalid_taxid_count": values["invalid_taxid_count"],
        "uniref_hit": values["uniref_hit"],
        "uhgp90_hit": "uhgp90" in references,
        "human_hit": values["human_hit"] or bool({"human", "human_representative"}.intersection(references)),
        "uniref_search_complete": bool(search_complete),
        "uhgp_search_complete": bool(search_complete),
        "host_crap_present": bool({"human", "crap"}.intersection(references)),
        "host_crap_search_complete": bool(search_complete),
        "status": result_status(
            search_complete=search_complete,
            taxonomy_complete=values["taxonomy_complete"],
            has_hits=values["uniref_hit"],
        ),
    }


def _entity_evidence(  # noqa: PLR0913 -- explicit bounded scientific stages
    entities: Path, factored: dict, entity_key: str, output: Path, suffix: str, work: Path, memory_bytes: int
) -> Path:
    value = "taxid" if suffix == "taxa" else "reference"
    key_type = pa.string() if entity_key == "norm" else pa.int64()
    schema = pa.schema([(entity_key, key_type), (value, pa.int64() if suffix == "taxa" else pa.string())])
    projections = []
    for level, original_join, evidence_join in (
        ("norm", "norm", "norm"),
        ("form", "form_id", "form_id"),
        ("query", "bag_key", "query_id"),
    ):
        entity_join = original_join
        if entity_key == "norm" and level != "norm":
            left = factored["population_forms" if level == "form" else "population_bags"]
            entity_join = "form_id" if level == "form" else "query_id"
        else:
            left = entities
        names = {entity_key: entity_key, entity_join: entity_join}
        left = query_io.project(left, work / f"{entity_key}.{suffix}.{level}.left.parquet", names)
        left = _sort(left, work / f"{entity_key}.{suffix}.{level}.ordered.parquet", (entity_join,), memory_bytes)
        right = query_io.project(
            factored[f"{level}_{suffix}"],
            work / f"{entity_key}.{suffix}.{level}.right.parquet",
            {evidence_join: "evidence_key", value: value},
        )
        projections.append(
            files.join(
                query_io.relation(left, (entity_join,)),
                query_io.relation(right, ("evidence_key",)),
                (entity_join,),
                ("evidence_key",),
                schema,
                memory_bytes=memory_bytes,
            )
        )
    files.sort_relation(
        (batch for stream in projections for batch in stream),
        schema,
        tuple(schema.names),
        output,
        memory_bytes=memory_bytes,
        unique=True,
    )
    return output


def _outcome_rows(
    population: Path,
    key: str,
    taxa: Path,
    presence: Path,
    attribution: taxonomy_io.TaxonomySummary,
) -> Iterator[dict]:
    schema = pa.schema(
        [
            pq.read_schema(taxa).field(key),
            ("min_rank", pa.int64()),
            ("max_rank", pa.int64()),
            ("invalid_count", pa.int64()),
            ("hit_count", pa.int64()),
            ("human_hit", pa.bool_()),
        ]
    )

    def ranked() -> Iterator[pa.Table]:
        for batch in files.scan_batches(taxa, columns=[key, "taxid"]):
            ranks = attribution.ranks(batch.column("taxid"))
            yield pa.Table.from_arrays(
                [
                    batch.column(key),
                    ranks,
                    ranks,
                    pc.cast(pc.is_null(ranks), pa.int64()),
                    pa.repeat(1, len(batch)),
                    attribution.human_hits(batch.column("taxid")),
                ],
                schema=schema,
            )

    numeric = iter(
        row
        for batch in _aggregate_batches(
            ranked(),
            (key,),
            schema,
            {
                "min_rank": "min",
                "max_rank": "max",
                "invalid_count": "sum",
                "hit_count": "sum",
                "human_hit": "max",
            },
        )
        for row in batch.to_pylist()
    )
    refs = iter(groupby(files.scan_rows(presence), key=lambda row: row[key]))
    next_taxa, next_refs = next(numeric, None), next(refs, None)
    empty = attribution.assessment(None, None, 0, 0)
    for row in files.scan_rows(population):
        identity_key = row[key]
        values = {**empty, "human_hit": False}
        references = set()
        if next_taxa is not None and next_taxa[key] == identity_key:
            values = attribution.assessment(
                next_taxa["min_rank"], next_taxa["max_rank"], next_taxa["invalid_count"], next_taxa["hit_count"]
            )
            values["human_hit"] = next_taxa["human_hit"]
            next_taxa = next(numeric, None)
        if next_refs is not None and next_refs[0] == identity_key:
            references = {record["reference"] for record in next_refs[1]}
            next_refs = next(refs, None)
        yield {**row, **_outcome(values, references, search_complete=row["search_complete"])}
    if next_taxa is not None or next_refs is not None:
        raise ValueError("Evidence lies outside the prepared population")


def _membership_file(preparation: dict, work: Path, memory_bytes: int) -> Path:
    schema = pa.schema(
        [("sample", pa.string()), ("norm", pa.string()), ("catalogue", pa.bool_()), ("appended", pa.bool_())]
    )

    def values() -> Iterator[pa.RecordBatch | pa.Table]:
        for batch in files.scan_batches(_file(preparation, "owners"), columns=["sample", "norm", "source"]):
            table = pa.Table.from_batches([batch])
            yield pa.table(
                {
                    "sample": table["sample"],
                    "norm": table["norm"],
                    "catalogue": pc.equal(table["source"], "catalogue"),
                    "appended": pc.equal(table["source"], "appended"),
                },
                schema=schema,
            )

    files.sort_relation(
        values(), schema, ("sample", "norm"), work / "memberships.ordered.parquet", memory_bytes=memory_bytes
    )
    _aggregate(
        work / "memberships.ordered.parquet",
        work / "memberships.aggregated.parquet",
        ("sample", "norm"),
        schema,
        {"catalogue": "max", "appended": "max"},
    )
    return work / "memberships.aggregated.parquet"


def _summarized_batches(
    batches: Iterable[pa.RecordBatch | pa.Table], summary: Counter[str]
) -> Iterator[pa.RecordBatch | pa.Table]:
    """Count statuses and flags natively while forwarding bounded output batches."""
    for batch in batches:
        summary["rows"] += len(batch)
        for value in pc.value_counts(batch.column("status")).to_pylist():
            summary[f"status:{value['values']}"] += value["counts"]
        for name in SUMMARY_FLAGS:
            positive = pc.sum(pc.cast(pc.fill_null(batch.column(name), fill_value=False), pa.int64())).as_py() or 0
            if positive:
                summary[f"{name}:true"] += positive
            if positive != len(batch):
                summary[f"{name}:false"] += len(batch) - positive
        yield batch


def _write_outputs(
    preparation: dict,
    factored: dict,
    output: Path,
    progress: Callable,
    *,
    memory_gb: int = 1,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    memory_bytes = memory_gb * 1024**3
    with TemporaryDirectory(prefix="package-output-files-") as temporary, ExitStack() as resources:
        work = Path(temporary)
        for suffix in ("taxa", "presence"):
            _entity_evidence(
                factored["population_norms"],
                factored,
                "norm",
                work / f"peptide_{suffix}.parquet",
                suffix,
                work,
                memory_bytes,
            )
            _entity_evidence(
                factored["groups"],
                factored,
                "group_id",
                work / f"group_{suffix}.parquet",
                suffix,
                work,
                memory_bytes,
            )
        attribution = resources.enter_context(
            taxonomy_io.TaxonomySummary(
                preparation,
                [
                    work / "peptide_taxa.parquet",
                    work / "group_taxa.parquet",
                ],
                work,
                memory_bytes,
            )
        )
        group_schema = pa.schema(
            [("form_id", pa.int64()), ("bag_key", pa.int64()), ("bag_status", pa.string()), *OUTCOME_FIELDS]
        )
        files.write_rows(
            work / "group_outcomes.raw.parquet",
            group_schema,
            _outcome_rows(
                factored["groups"],
                "group_id",
                work / "group_taxa.parquet",
                work / "group_presence.parquet",
                attribution,
            ),
        )
        groups = work / "group_outcomes.raw.parquet"
        owners_schema = pa.schema([*query_io.OWNER_SCHEMA, ("bag_key", pa.int64())])
        files.write_batches(
            work / "owners.raw.parquet",
            owners_schema,
            (
                pa.Table.from_batches([batch]).append_column("bag_key", pc.fill_null(batch.column("bag_query_id"), -1))
                for batch in files.scan_batches(_file(preparation, "owners"))
            ),
        )
        owners = _sort(
            work / "owners.raw.parquet",
            work / "owners.ordered.parquet",
            ("form_id", "bag_key", "bag_status"),
            memory_bytes,
        )
        groups = query_io.project(
            groups,
            work / "groups.join.parquet",
            {
                "form_id": "group_form_id",
                "bag_key": "group_bag_key",
                "bag_status": "group_bag_status",
                **{name: name for name, _ in OUTCOME_FIELDS},
            },
        )
        joined = files.join(
            query_io.relation(owners, ("form_id", "bag_key", "bag_status")),
            query_io.relation(groups, ("group_form_id", "group_bag_key", "group_bag_status")),
            ("form_id", "bag_key", "bag_status"),
            ("group_form_id", "group_bag_key", "group_bag_status"),
            OWNER_SCHEMA,
            memory_bytes=memory_bytes,
        )
        files.sort_relation(
            joined, OWNER_SCHEMA, ("owner_id",), output / "owner_outcomes.parquet", memory_bytes=memory_bytes
        )
        owner_summary, peptide_summary = Counter(), Counter()
        owners = sum(
            len(batch)
            for batch in _summarized_batches(
                files.scan_batches(output / "owner_outcomes.parquet", columns=["status", *SUMMARY_FLAGS]), owner_summary
            )
        )
        progress("Wrote {:,} owners", owners, stage=True)
        peptide_rows = _outcome_rows(
            factored["population_norms"],
            "norm",
            work / "peptide_taxa.parquet",
            work / "peptide_presence.parquet",
            attribution,
        )
        peptides = files.write_batches(
            output / "peptide_maps.parquet",
            PEPTIDE_SCHEMA,
            _summarized_batches(
                (
                    pa.Table.from_pylist(list(rows), schema=PEPTIDE_SCHEMA)
                    for rows in batched(peptide_rows, BATCH_SIZE, strict=False)
                ),
                peptide_summary,
            ),
        )
        progress("Wrote {:,} peptides", peptides, stage=True)
        membership_file = _membership_file(preparation, work, memory_bytes)
        memberships = files.write_batches(
            output / "memberships.parquet",
            MEMBERSHIP_SCHEMA,
            files.scan_batches(membership_file, schema=MEMBERSHIP_SCHEMA),
        )
        progress("Wrote {:,} memberships", memberships, stage=True)

    if owners != preparation["population"]["owners"] or peptides != preparation["population"]["norms"]:
        raise ValueError("Reduction lost owners or peptide denominators")
    return {
        "owners": owners,
        "peptides": peptides,
        "memberships": memberships,
        "owner_summary": dict(owner_summary),
        "peptide_summary": dict(peptide_summary),
    }


def _execute(  # noqa: PLR0913 -- explicit stage inputs
    preparation: dict,
    scan: dict,
    work: Path,
    progress: Callable,
    memory_gb: int,
    *,
    output: Path,
    threads: int = 1,
) -> dict:
    timing = {}
    start = time.perf_counter()
    evidence = _ingest(scan, work, progress, memory_gb, query_path=_file(preparation, "queries"), threads=threads)
    timing["ingest_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    factored = _factor(preparation, evidence, work, memory_gb, progress)
    timing["factor_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    result = _write_outputs(preparation, factored, output, progress, memory_gb=memory_gb)
    timing["attribution_output_seconds"] = time.perf_counter() - start
    return {**result, "raw_hit_count": evidence["raw_count"], "timing": timing}


def reduce(  # noqa: PLR0913 -- explicit bounded scientific stages
    prepared: Path,
    scan_output: Path,
    output: Path,
    progress_seconds: float = 60.0,
    *,
    memory_gb: int = 1,
    scratch_root: Path | None = None,
    threads: int = 1,
) -> dict:
    """Reduce a complete package scan through typed files under a bounded working budget."""
    if memory_gb < 1 or threads < 1:
        raise ValueError("Memory and worker limits must be positive")
    started = time.perf_counter()
    progress = query_io._Progress(progress_seconds).emit
    preparation, scan, preparation_record, scan_record = _validate_manifests(prepared, scan_output)
    coverage = query_coverage(Path(preparation["files"]["queries.parquet"]))
    if scan["query_coverage"] != coverage:
        raise ValueError("Scan query coverage differs from the prepared files")
    population = _validate_prepared_files(preparation, memory_gb, coverage)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Reduction output must be new or empty")
    if scratch_root is not None:
        scratch_root.mkdir(parents=True, exist_ok=True)
    old_threads = pa.cpu_count()
    pa.set_cpu_count(threads)
    try:
        with TemporaryDirectory(prefix="package-reduction-files-", dir=scratch_root) as temporary:
            work = Path(temporary)
            result = _execute(preparation, scan, work, progress, memory_gb, output=output, threads=threads)
            outputs = {
                name: str(output / name)
                for name in ("owner_outcomes.parquet", "peptide_maps.parquet", "memberships.parquet")
            }
    finally:
        pa.set_cpu_count(old_threads)
    report = {
        **result,
        "schema": "package_mapping_reduction/v1",
        "scientific_model": MODEL,
        "policy": POLICY,
        "complete": True,
        "execution_complete": True,
        "search_complete": result["peptide_summary"].get("search_complete:false", 0) == 0,
        "preparation": preparation_record,
        "scan": scan_record,
        "references": preparation["references"],
        "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
        "population": population,
        "raw_shards_retained": True,
        "files": outputs,
        "execution": {"pyarrow": pa.__version__, "threads": threads, "memory_gb": memory_gb},
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(output / "REDUCTION.json", report)
    progress(
        "Published complete reduction of {:,} owners and {:,} peptides",
        result["owners"],
        result["peptides"],
        stage=True,
    )
    return report
