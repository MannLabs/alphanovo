"""Summarize reference matches for accepted spectra and distinct peptides.

Inputs are the prepared peptide queries and protein matches from every reference
partition. Matches from the same peptide sequence, modification or unresolved
residue order are combined while keeping each spectrum separate. Matching protein
taxa are reduced to their shared ancestor. Outputs retain both the peptide
assignments and whether each search and taxonomic assignment finished.
"""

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

from alphanovo.utils import relations
from experiments.metaproteomics_explorations import package_mapping_queries as query_io
from experiments.metaproteomics_explorations import taxonomy_summary as taxonomy_io
from experiments.metaproteomics_explorations.mapping_contract import (
    read_json,
    result_status,
    write_json,
)
from experiments.metaproteomics_explorations.package_mapping_queries import POLICY, SEQUENCE_MATCHING_RELATION
from experiments.metaproteomics_explorations.package_mapping_scan import HIT_SCHEMA, query_coverage

REFERENCES = ("uniref100", "uhgp90", "human", "crap")
RESULT_BATCH_SIZE_ROWS = 65536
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


def _scan_grid(scan: dict) -> set[tuple[str, int]]:
    return {
        (reference, partition) for reference in REFERENCES for partition in range(scan["partition_counts"][reference])
    }


def _check_scan_shards(preparation: dict, scan: dict) -> None:
    expected = _scan_grid(scan)
    if not all(scan["partition_counts"][reference] > 0 for reference in REFERENCES):
        raise ValueError("Each reference requires at least one search partition")
    seen = set()
    for shard in scan["shards"]:
        key = shard["reference"], shard["partition"]
        if key not in expected or key in seen:
            raise ValueError(f"Duplicate or unexpected reference partition: {key}")
        if shard["queries_consumed"] is not True:
            raise ValueError(f"Reference partition did not search every query: {key}")
        if shard["query_visits"] != shard["chunks"] * preparation["query_counts"]["searchable"]:
            raise ValueError(f"Incomplete partition query coverage: {key}")
        if shard["records"] > 0 and shard["chunks"] == 0:
            raise ValueError(f"Reference partition contains unsearched proteins: {key}")
        seen.add(key)
    if seen != expected:
        raise ValueError("Scan is missing reference partitions")


def _read_inputs(prepared: Path, scan_output: Path) -> tuple[dict, dict, str, str]:
    preparation_path = _manifest_path(prepared, "PREPARATION.json")
    scan_path = _manifest_path(scan_output, "SCAN.json")
    preparation = read_json(preparation_path)
    scan = read_json(scan_path)
    if preparation["complete"] is not True:
        raise ValueError("Query preparation is incomplete")
    if not all(scan[field] is True for field in ("complete", "execution_complete", "queries_consumed")):
        raise ValueError("Reference or query search is incomplete; probes cannot be reduced")
    _check_scan_shards(preparation, scan)
    return preparation, scan, str(preparation_path), str(scan_path)


def _file(preparation: dict, name: str) -> Path:
    return Path(preparation["files"][f"{name}.parquet"])


def _left_join_files(
    left: relations.Relation,
    right: relations.Relation,
    schema: pa.Schema,
    output: Path,
    memory_bytes: int,
) -> Path:
    relations.write_batches(
        output,
        schema,
        relations.join(left, right, left.keys, right.keys, schema, how="left", memory_bytes=memory_bytes),
    )
    return output


def _sort(path: Path, output: Path, keys: tuple[str, ...], memory_bytes: int, *, unique: bool = False) -> Path:
    relations.sort_files(path, output, keys, memory_bytes=memory_bytes, unique=unique)
    return output


def _reject_invalid(mask: pa.Array, message: str) -> None:
    if pc.any(pc.fill_null(mask, fill_value=True)).as_py():
        raise ValueError(message)


def _ordered_unique(path: Path, keys: tuple[str, ...]) -> bool:
    previous = None
    for batch in relations.scan_batches(path, columns=keys):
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
                pc.fill_null(pc.greater(left, right), fill_value=False),
                pc.and_(left_null, pc.invert(right_null)),
            )
            decreasing = pc.or_(decreasing, pc.and_(equal, greater))
            same = pc.or_(
                pc.fill_null(pc.equal(left, right), fill_value=False),
                pc.and_(left_null, right_null),
            )
            equal = pc.and_(equal, same)
        if pc.any(pc.or_(decreasing, equal)).as_py():
            return False
        previous = tuple(
            (value is None, value) for value in (batch.column(name)[len(batch) - 1].as_py() for name in keys)
        )
    return True


def _prepared_file_paths(preparation: dict) -> dict[str, Path]:
    paths = {}
    for name, schema in query_io.QUERY_TABLE_SCHEMAS.items():
        path = _file(preparation, name)
        if not pq.read_schema(path).equals(schema):
            raise ValueError(f"Invalid prepared relation schema: {name}")
        paths[name] = path
    return paths


def _evidence_file_ids(path: Path) -> pa.Array:
    evidence_ids = set()
    for row in relations.scan_rows(path):
        if type(row["file_id"]) is not int or row["file_id"] < 1 or row["file_id"] in evidence_ids:
            raise ValueError("Invalid evidence file ID")
        evidence_ids.add(row["file_id"])
    return pa.array(sorted(evidence_ids), type=pa.int64())


def _validate_owner_fields(paths: dict[str, Path]) -> None:
    evidence_ids = _evidence_file_ids(paths["evidence_files"])
    sources = pa.array(query_io.SOURCES)
    statuses = pa.array(["searchable", "unsearchable", "not_applicable"])
    for batch in relations.scan_batches(paths["owners"]):
        invalid = pc.or_(
            pc.less_equal(batch.column("owner_id"), 0), pc.invert(pc.is_in(batch.column("source"), value_set=sources))
        )
        for name in ("sample", "spectrum", "norm"):
            invalid = pc.or_(invalid, pc.equal(batch.column(name), ""))
        _reject_invalid(invalid, "Invalid prepared owner")
        _reject_invalid(
            pc.or_(
                pc.invert(pc.is_in(batch.column("evidence_file_id"), value_set=evidence_ids)),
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


def _validate_unique_keys(paths: dict[str, Path], work: Path, memory_bytes: int) -> None:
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


def _validate_owner_form_links(paths: dict[str, Path], work: Path, memory_bytes: int) -> Path:
    form_keys = query_io.project(
        paths["forms"], work / "form_keys.parquet", {"form_id": "linked_form_id", "norm": "form_norm"}
    )
    form_keys = _sort(form_keys, work / "form_keys.sorted.parquet", ("linked_form_id",), memory_bytes)
    owners = query_io.project(
        paths["owners"], work / "owners.form.values.parquet", {"form_id": "form_id", "norm": "norm"}
    )
    owners = _sort(owners, work / "owners.form.parquet", ("form_id",), memory_bytes)
    schema = pa.schema([*pq.read_schema(owners), ("linked_form_id", pa.int64()), ("form_norm", pa.string())])
    linked = _left_join_files(
        query_io.relation(owners, ("form_id",)),
        query_io.relation(form_keys, ("linked_form_id",)),
        schema,
        work / "owners.checked.parquet",
        memory_bytes,
    )
    for batch in relations.scan_batches(linked):
        _reject_invalid(
            pc.or_(
                pc.is_null(batch.column("linked_form_id")),
                pc.not_equal(batch.column("norm"), batch.column("form_norm")),
            ),
            "Invalid owner/form/bag ownership",
        )
    return form_keys


def _validate_bag_query_links(paths: dict[str, Path], query_keys: Path, work: Path, memory_bytes: int) -> None:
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
    linked = _left_join_files(
        query_io.relation(owners, ("bag_query_id",)),
        query_io.relation(query_keys, ("linked_query_id",)),
        schema,
        work / "bags.checked.parquet",
        memory_bytes,
    )
    for batch in relations.scan_batches(linked):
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


def _validate_sequence_query_links(paths: dict[str, Path], query_keys: Path, work: Path, memory_bytes: int) -> None:
    for name, schema in (
        ("norm_queries", query_io.NORMALIZED_SEQUENCE_QUERY_SCHEMA),
        ("form_queries", query_io.PEPTIDE_FORM_QUERY_SCHEMA),
    ):
        links = _sort(paths[name], work / f"{name}.ordered.parquet", ("query_id",), memory_bytes)
        joined_schema = pa.schema([*schema, ("linked_query_id", pa.int64()), ("query_kind", pa.string())])
        linked = _left_join_files(
            query_io.relation(links, ("query_id",)),
            query_io.relation(query_keys, ("linked_query_id",)),
            joined_schema,
            work / f"{name}.checked.parquet",
            memory_bytes,
        )
        for batch in relations.scan_batches(linked):
            invalid = pc.or_(
                pc.is_null(batch.column("linked_query_id")), pc.not_equal(batch.column("query_kind"), "sequence")
            )
            if name == "norm_queries":
                invalid = pc.or_(invalid, pc.equal(batch.column("norm"), ""))
                invalid = pc.or_(
                    invalid, pc.invert(pc.is_in(batch.column("mode"), value_set=pa.array(["exact", "mass_swap"])))
                )
            _reject_invalid(invalid, "Invalid sequence ownership")


def _validate_form_query_links(paths: dict[str, Path], form_keys: Path, work: Path, memory_bytes: int) -> None:
    form_links = _sort(paths["form_queries"], work / "formlinks.ordered.parquet", ("form_id",), memory_bytes)
    schema = pa.schema([*query_io.PEPTIDE_FORM_QUERY_SCHEMA, ("linked_form_id", pa.int64())])
    linked = _left_join_files(
        query_io.relation(form_links, ("form_id",)),
        query_io.relation(form_keys, ("linked_form_id",)),
        schema,
        work / "formlinks.checked.parquet",
        memory_bytes,
    )
    for batch in relations.scan_batches(linked, columns=["linked_form_id"]):
        _reject_invalid(pc.is_null(batch.column("linked_form_id")), "Invalid modified-form ownership")


def _validate_exact_query_coverage(paths: dict[str, Path], work: Path, memory_bytes: int) -> None:
    exact_schema = pa.schema([("norm", pa.string())])
    relations.write_batches(
        work / "exact.raw.parquet",
        exact_schema,
        (
            batch.filter(pc.equal(batch.column("mode"), "exact")).select(["norm"])
            for batch in relations.scan_batches(paths["norm_queries"])
        ),
    )
    exact = _sort(work / "exact.raw.parquet", work / "exact.parquet", ("norm",), memory_bytes, unique=True)
    norms = query_io.project(paths["owners"], work / "norms.raw.parquet", {"norm": "owner_norm"})
    norms = _sort(norms, work / "norms.parquet", ("owner_norm",), memory_bytes, unique=True)
    schema = pa.schema([("owner_norm", pa.string()), ("norm", pa.string())])
    linked = _left_join_files(
        query_io.relation(norms, ("owner_norm",)),
        query_io.relation(exact, ("norm",)),
        schema,
        work / "exact.checked.parquet",
        memory_bytes,
    )
    for batch in relations.scan_batches(linked, columns=["norm"]):
        _reject_invalid(pc.is_null(batch.column("norm")), "Owner peptide lacks an exact query")


def _validate_prepared_files(preparation: dict, memory_gb: int, coverage: dict) -> dict:
    memory_bytes = memory_gb * 1024**3
    paths = _prepared_file_paths(preparation)
    if coverage["counts"] != preparation["query_counts"]:
        raise ValueError("Prepared query census mismatch")
    _validate_owner_fields(paths)
    with TemporaryDirectory(prefix="validate-package-files-") as temporary:
        work = Path(temporary)
        _validate_unique_keys(paths, work, memory_bytes)
        form_keys = _validate_owner_form_links(paths, work, memory_bytes)
        query_keys = query_io.project(
            paths["queries"],
            work / "query_keys.parquet",
            {"query_id": "linked_query_id", "kind": "query_kind", "searchable": "query_searchable"},
        )
        _validate_bag_query_links(paths, query_keys, work, memory_bytes)
        _validate_sequence_query_links(paths, query_keys, work, memory_bytes)
        _validate_form_query_links(paths, form_keys, work, memory_bytes)
        _validate_exact_query_coverage(paths, work, memory_bytes)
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


def _raw_hit_batches(shards: Iterable[dict], totals: Counter, progress: Callable) -> Iterator[tuple[str, pa.Table]]:
    for shard in shards:
        path = Path(shard["output"])
        with pq.ParquetFile(path) as parquet:
            if not parquet.schema_arrow.equals(HIT_SCHEMA) or parquet.metadata.num_rows != shard["hit_count"]:
                raise ValueError(f"Invalid hit-shard schema/count: {path}")
            consumed = 0
            for batch in parquet.iter_batches(batch_size=RESULT_BATCH_SIZE_ROWS):
                _validate_hit_batch(batch, shard["reference"], path)
                yield shard["reference"], pa.Table.from_batches([batch])
                consumed += len(batch)
                totals["raw"] += len(batch)
                progress("Reduced {:,} raw protein hits", totals["raw"])
            if consumed != shard["hit_count"]:
                raise ValueError(f"Did not consume all hit rows: {path}")


def _taxon_hit_batches(batches: Iterable[tuple[str, pa.Table]], human_presence: pq.ParquetWriter) -> Iterator[pa.Table]:
    for _, table in batches:
        human = table.filter(pc.match_substring_regex(table["header"], r"(?:^| )RepID=[^ ]+_HUMAN(?: |$)")).select(
            ["query_id"]
        )
        human_presence.write_table(
            human.append_column("reference", pa.repeat("human_representative", len(human))).cast(PRESENCE_SCHEMA)
        )
        yield table.select(TAXA_SCHEMA.names)


def _reference_hit_batches(batches: Iterable[tuple[str, pa.Table]]) -> Iterator[pa.Table]:
    for reference, table in batches:
        yield table.select(["query_id"]).append_column("reference", pa.repeat(reference, len(table)))


def _validate_observed_queries(work: Path, query_path: Path, memory_bytes: int) -> None:
    observed_schema = pa.schema([("query_id", pa.int64())])
    relations.sort_relation(
        (
            batch
            for name in ("query_taxa", "query_presence")
            for batch in relations.scan_batches(work / f"{name}.parquet", columns=["query_id"])
        ),
        observed_schema,
        ("query_id",),
        work / "observed.parquet",
        memory_bytes=memory_bytes,
        unique=True,
    )
    searchable = work / "searchable.ids.parquet"
    relations.write_batches(
        searchable,
        observed_schema,
        (
            batch.filter(batch.column("searchable")).select(["query_id"])
            for batch in relations.scan_batches(query_path, columns=["query_id", "searchable"])
        ),
    )
    lookup = relations.build_lookup(searchable, "query_id", work / "searchable.index")
    keys = np.load(lookup["keys"], mmap_mode="r", allow_pickle=False)
    try:
        for batch in relations.scan_batches(work / "observed.parquet"):
            query_ids = batch.column("query_id").to_numpy()
            positions = np.searchsorted(keys, query_ids)
            found = positions < len(keys)
            if len(keys):
                found[found] = keys[positions[found]] == query_ids[found]
            if not found.all():
                raise ValueError("Unknown or unsearchable hit query ID")
    finally:
        del keys


def _ingest(scan: dict, work: Path, progress: Callable, resources: dict, *, query_path: Path) -> dict:
    memory_bytes = resources["memory_gb"] * 1024**3
    totals = Counter()
    taxon_shards = (shard for shard in scan["shards"] if shard["reference"] == "uniref100")
    other_shards = (shard for shard in scan["shards"] if shard["reference"] != "uniref100")
    human_path = work / "human_representative_presence.parquet"
    with pq.ParquetWriter(human_path, PRESENCE_SCHEMA) as human_presence:
        relations.sort_relation(
            _taxon_hit_batches(_raw_hit_batches(taxon_shards, totals, progress), human_presence),
            TAXA_SCHEMA,
            tuple(TAXA_SCHEMA.names),
            work / "query_taxa.parquet",
            memory_bytes=memory_bytes,
            unique=True,
            threads=resources["threads"],
        )
    relations.sort_relation(
        chain(
            _reference_hit_batches(_raw_hit_batches(other_shards, totals, progress)), relations.scan_batches(human_path)
        ),
        PRESENCE_SCHEMA,
        tuple(PRESENCE_SCHEMA.names),
        work / "query_presence.parquet",
        memory_bytes=memory_bytes,
        unique=True,
        threads=resources["threads"],
    )
    _validate_observed_queries(work, query_path, memory_bytes)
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
    relations.write_batches(output, schema, _aggregate_batches(relations.scan_batches(path), keys, schema, aggregates))
    return output


def _selected_query_links(path: Path, key: str, active_ids: np.ndarray) -> Iterator[pa.Table]:
    for batch in relations.scan_batches(path, columns=[key, "query_id"]):
        query_ids = batch.column("query_id").to_numpy()
        selected = np.zeros(len(batch), dtype=bool)
        if len(active_ids):
            positions = np.searchsorted(active_ids, query_ids)
            within = positions < len(active_ids)
            selected[within] = active_ids[positions[within]] == query_ids[within]
        if selected.any():
            yield pa.Table.from_batches([batch]).filter(pa.array(selected)).rename_columns([key, "link_query_id"])


def _active_query_links(preparation: dict, evidence: dict, work: Path, memory_bytes: int) -> dict[str, Path]:
    lookup = relations.build_lookup(evidence["active_queries"], "query_id", work / "active_query_index")
    active_ids = np.load(lookup["keys"], mmap_mode="r", allow_pickle=False)
    links = {}
    for level, name, key in (("norm", "norm_queries", "norm"), ("form", "form_queries", "form_id")):
        schema = pa.schema([(key, pa.string() if key == "norm" else pa.int64()), ("link_query_id", pa.int64())])
        raw = work / f"{level}.link.keys.parquet"
        relations.write_batches(raw, schema, _selected_query_links(_file(preparation, name), key, active_ids))
        links[level] = _sort(raw, work / f"{level}.links.parquet", ("link_query_id", key), memory_bytes, unique=True)
    return links


def _link_query_evidence(links: dict[str, Path], evidence: dict, work: Path, memory_bytes: int) -> dict[str, Path]:
    result = {}
    for level, key in (("norm", "norm"), ("form", "form_id")):
        for suffix, value, dtype in (("taxa", "taxid", pa.int64()), ("presence", "reference", pa.string())):
            right = query_io.project(
                evidence[f"query_{suffix}"],
                work / f"{level}.{suffix}.keys.parquet",
                {"query_id": "evidence_query_id", value: value},
            )
            schema = pa.schema([(key, pa.string() if key == "norm" else pa.int64()), (value, dtype)])
            joined = relations.join(
                query_io.relation(links[level], ("link_query_id",)),
                query_io.relation(right, ("evidence_query_id",)),
                ("link_query_id",),
                ("evidence_query_id",),
                schema,
                memory_bytes=memory_bytes,
            )
            target = work / f"{level}_{suffix}.parquet"
            relations.sort_relation(joined, schema, tuple(schema.names), target, memory_bytes=memory_bytes, unique=True)
            result[f"{level}_{suffix}"] = target
    return result


def _group_values(owners: Path) -> Iterator[pa.Table]:
    schema = pa.schema(list(GROUP_SCHEMA)[1:])
    for batch in relations.scan_batches(owners):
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
            schema=schema,
        )


def _population_groups(preparation: dict, work: Path, memory_bytes: int) -> Path:
    schema = pa.schema(list(GROUP_SCHEMA)[1:])
    keys = ("form_id", "bag_key", "bag_status", "norm")
    relations.sort_relation(
        _group_values(_file(preparation, "owners")),
        schema,
        keys,
        work / "group_values.parquet",
        memory_bytes=memory_bytes,
    )
    grouped = _aggregate(
        work / "group_values.parquet",
        work / "group_aggregates.parquet",
        keys,
        schema,
        {"owner_count": "sum", "catalogue": "max", "appended": "max", "search_complete": "min"},
    )
    output = work / "groups.parquet"
    query_io._numbered(grouped, output, GROUP_SCHEMA, "group_id")
    return output


def _population_sequences(groups: Path, work: Path, memory_bytes: int) -> Path:
    norms = query_io.project(
        groups, work / "population_norm_values.parquet", {name: name for name in POPULATION_SCHEMA.names}
    )
    norms = _sort(norms, work / "population_norm_ordered.parquet", ("norm",), memory_bytes)
    return _aggregate(
        norms,
        work / "population_norms.parquet",
        ("norm",),
        POPULATION_SCHEMA,
        {"owner_count": "sum", "catalogue": "max", "appended": "max", "search_complete": "min"},
    )


def _population_query_links(groups: Path, work: Path, memory_bytes: int) -> dict[str, Path]:
    result = {}
    for name, columns in (
        ("population_forms", {"norm": "norm", "form_id": "form_id"}),
        ("population_bags", {"norm": "norm", "bag_key": "query_id"}),
    ):
        path = query_io.project(groups, work / f"{name}.raw.parquet", columns)
        if name == "population_bags":
            schema = pq.read_schema(path)
            relations.write_batches(
                work / f"{name}.selected.parquet",
                schema,
                (
                    pa.Table.from_batches([batch]).filter(pc.greater_equal(batch.column("query_id"), 0))
                    for batch in relations.scan_batches(path)
                ),
            )
            path = work / f"{name}.selected.parquet"
        result[name] = _sort(path, work / f"{name}.parquet", tuple(columns.values()), memory_bytes, unique=True)
    return result


def _factor(preparation: dict, evidence: dict, work: Path, memory_gb: int, progress: Callable) -> dict:
    memory_bytes = memory_gb * 1024**3
    links = _active_query_links(preparation, evidence, work, memory_bytes)
    groups = _population_groups(preparation, work, memory_bytes)
    result = {
        **evidence,
        **_link_query_evidence(links, evidence, work, memory_bytes),
        "groups": groups,
        "population_norms": _population_sequences(groups, work, memory_bytes),
        **_population_query_links(groups, work, memory_bytes),
    }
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


def _entity_evidence(
    entities: relations.Relation, factored: dict, output: Path, suffix: str, memory_bytes: int
) -> Path:
    entity_key = entities.keys[0]
    work = output.parent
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
            left = entities.paths[0]
        names = {entity_key: entity_key, entity_join: entity_join}
        left = query_io.project(left, work / f"{entity_key}.{suffix}.{level}.left.parquet", names)
        left = _sort(left, work / f"{entity_key}.{suffix}.{level}.ordered.parquet", (entity_join,), memory_bytes)
        right = query_io.project(
            factored[f"{level}_{suffix}"],
            work / f"{entity_key}.{suffix}.{level}.right.parquet",
            {evidence_join: "evidence_key", value: value},
        )
        projections.append(
            relations.join(
                query_io.relation(left, (entity_join,)),
                query_io.relation(right, ("evidence_key",)),
                (entity_join,),
                ("evidence_key",),
                schema,
                memory_bytes=memory_bytes,
            )
        )
    relations.sort_relation(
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
        for batch in relations.scan_batches(taxa, columns=[key, "taxid"]):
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
    refs = iter(groupby(relations.scan_rows(presence), key=lambda row: row[key]))
    next_taxa, next_refs = next(numeric, None), next(refs, None)
    empty = attribution.assessment(None, None, 0, 0)
    for row in relations.scan_rows(population):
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
        for batch in relations.scan_batches(_file(preparation, "owners"), columns=["sample", "norm", "source"]):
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

    relations.sort_relation(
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


def _write_group_outcomes(factored: dict, attribution: taxonomy_io.TaxonomySummary, work: Path) -> Path:
    schema = pa.schema([("form_id", pa.int64()), ("bag_key", pa.int64()), ("bag_status", pa.string()), *OUTCOME_FIELDS])
    output = work / "group_outcomes.raw.parquet"
    relations.write_rows(
        output,
        schema,
        _outcome_rows(
            factored["groups"], "group_id", work / "group_taxa.parquet", work / "group_presence.parquet", attribution
        ),
    )
    return output


def _write_spectrum_outcomes(preparation: dict, groups: Path, output: Path, memory_bytes: int) -> tuple[int, Counter]:
    work = groups.parent
    owners_schema = pa.schema([*query_io.OWNER_SCHEMA, ("bag_key", pa.int64())])
    relations.write_batches(
        work / "owners.raw.parquet",
        owners_schema,
        (
            pa.Table.from_batches([batch]).append_column("bag_key", pc.fill_null(batch.column("bag_query_id"), -1))
            for batch in relations.scan_batches(_file(preparation, "owners"))
        ),
    )
    owners = _sort(
        work / "owners.raw.parquet", work / "owners.ordered.parquet", ("form_id", "bag_key", "bag_status"), memory_bytes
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
    joined = relations.join(
        query_io.relation(owners, ("form_id", "bag_key", "bag_status")),
        query_io.relation(groups, ("group_form_id", "group_bag_key", "group_bag_status")),
        ("form_id", "bag_key", "bag_status"),
        ("group_form_id", "group_bag_key", "group_bag_status"),
        OWNER_SCHEMA,
        memory_bytes=memory_bytes,
    )
    relations.sort_relation(
        joined, OWNER_SCHEMA, ("owner_id",), output / "owner_outcomes.parquet", memory_bytes=memory_bytes
    )
    summary = Counter()
    count = sum(
        len(batch)
        for batch in _summarized_batches(
            relations.scan_batches(output / "owner_outcomes.parquet", columns=["status", *SUMMARY_FLAGS]), summary
        )
    )
    return count, summary


def _write_peptide_outcomes(
    factored: dict, attribution: taxonomy_io.TaxonomySummary, output: Path, work: Path
) -> tuple[int, Counter]:
    peptide_rows = _outcome_rows(
        factored["population_norms"],
        "norm",
        work / "peptide_taxa.parquet",
        work / "peptide_presence.parquet",
        attribution,
    )
    summary = Counter()
    count = relations.write_batches(
        output / "peptide_maps.parquet",
        PEPTIDE_SCHEMA,
        _summarized_batches(
            (
                pa.Table.from_pylist(list(rows), schema=PEPTIDE_SCHEMA)
                for rows in batched(peptide_rows, RESULT_BATCH_SIZE_ROWS, strict=False)
            ),
            summary,
        ),
    )
    return count, summary


def _write_outputs(preparation: dict, factored: dict, output: Path, progress: Callable, *, memory_gb: int = 1) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    memory_bytes = memory_gb * 1024**3
    with TemporaryDirectory(prefix="package-output-files-") as temporary, ExitStack() as resources:
        work = Path(temporary)
        for suffix in ("taxa", "presence"):
            for level, path, key in (
                ("peptide", factored["population_norms"], "norm"),
                ("group", factored["groups"], "group_id"),
            ):
                _entity_evidence(
                    query_io.relation(path, (key,)), factored, work / f"{level}_{suffix}.parquet", suffix, memory_bytes
                )
        attribution = resources.enter_context(
            taxonomy_io.TaxonomySummary(
                preparation, [work / "peptide_taxa.parquet", work / "group_taxa.parquet"], work, memory_bytes
            )
        )
        groups = _write_group_outcomes(factored, attribution, work)
        owners, owner_summary = _write_spectrum_outcomes(preparation, groups, output, memory_bytes)
        progress("Wrote {:,} peptide-spectrum matches", owners, stage=True)
        peptides, peptide_summary = _write_peptide_outcomes(factored, attribution, output, work)
        progress("Wrote {:,} peptides", peptides, stage=True)
        membership_file = _membership_file(preparation, work, memory_bytes)
        memberships = relations.write_batches(
            output / "memberships.parquet",
            MEMBERSHIP_SCHEMA,
            relations.scan_batches(membership_file, schema=MEMBERSHIP_SCHEMA),
        )
        progress("Wrote {:,} acquisition-peptide memberships", memberships, stage=True)
    if owners != preparation["population"]["owners"] or peptides != preparation["population"]["norms"]:
        raise ValueError("Reduction lost owners or peptide denominators")
    return {
        "owners": owners,
        "peptides": peptides,
        "memberships": memberships,
        "owner_summary": dict(owner_summary),
        "peptide_summary": dict(peptide_summary),
    }


def _execute(preparation: dict, scan: dict, output: Path, progress: Callable, resources: dict) -> dict:
    timing = {}
    with TemporaryDirectory(prefix="package-reduction-files-", dir=resources["scratch_root"]) as temporary:
        work = Path(temporary)
        start = time.perf_counter()
        evidence = _ingest(scan, work, progress, resources, query_path=_file(preparation, "queries"))
        timing["ingest_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        factored = _factor(preparation, evidence, work, resources["memory_gb"], progress)
        timing["factor_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        result = _write_outputs(preparation, factored, output, progress, memory_gb=resources["memory_gb"])
        timing["attribution_output_seconds"] = time.perf_counter() - start
    return {**result, "raw_hit_count": evidence["raw_count"], "timing": timing}


def _prepare_reduction_output(output: Path, scratch_root: Path | None) -> Path:
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Reduction output must be new or empty")
    if scratch_root is not None:
        scratch_root.mkdir(parents=True, exist_ok=True)
    return output


def _reduction_inputs(prepared: Path, scan_output: Path, memory_gb: int) -> tuple[dict, dict, dict]:
    preparation, scan, preparation_record, scan_record = _read_inputs(prepared, scan_output)
    coverage = query_coverage(_file(preparation, "queries"))
    if scan["query_coverage"] != coverage:
        raise ValueError("Scan query coverage differs from the prepared files")
    population = _validate_prepared_files(preparation, memory_gb, coverage)
    inputs = {"preparation": preparation_record, "scan": scan_record, "population": population}
    return preparation, scan, inputs


def _reduction_report(preparation: dict, result: dict, inputs: dict, output: Path, resources: dict) -> dict:
    return {
        **result,
        **inputs,
        "schema": "package_mapping_reduction",
        "scientific_model": SEQUENCE_MATCHING_RELATION,
        "policy": POLICY,
        "complete": True,
        "execution_complete": True,
        "search_complete": result["peptide_summary"].get("search_complete:false", 0) == 0,
        "references": preparation["references"],
        "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
        "raw_shards_retained": True,
        "files": {
            name: str(output / name)
            for name in ("owner_outcomes.parquet", "peptide_maps.parquet", "memberships.parquet")
        },
        "execution": {"pyarrow": pa.__version__, "threads": resources["threads"], "memory_gb": resources["memory_gb"]},
    }


def reduce(prepared: Path, scan_output: Path, output: Path, resources: dict, progress_seconds: float = 60.0) -> dict:
    """Combine protein matches into spectrum and peptide taxonomic assignments.

    Parameters
    ----------
    prepared, scan_output : Path
        Query preparation and completed reference-search JSON files or directories.
    output : Path
        Directory for per-spectrum and distinct-peptide results.
    resources : dict
        Explicit ``memory_gb``, ``threads`` and optional ``scratch_root`` path.
    progress_seconds : float
        Time between progress messages.

    Returns
    -------
    dict
        Result paths, spectrum/peptide counts and completion states.
    """
    if resources["memory_gb"] < 1 or resources["threads"] < 1:
        raise ValueError("Memory and worker limits must be positive")
    started = time.perf_counter()
    progress = query_io.QueryPreparationProgress(progress_seconds).emit
    preparation, scan, inputs = _reduction_inputs(prepared, scan_output, resources["memory_gb"])
    output = _prepare_reduction_output(output, resources["scratch_root"])
    old_threads = pa.cpu_count()
    pa.set_cpu_count(resources["threads"])
    try:
        result = _execute(preparation, scan, output, progress, resources)
    finally:
        pa.set_cpu_count(old_threads)
    report = _reduction_report(preparation, result, inputs, output, resources)
    report["elapsed_seconds"] = time.perf_counter() - started
    write_json(output / "REDUCTION.json", report)
    progress(
        "Published complete reduction of {:,} peptide-spectrum matches and {:,} peptides",
        result["owners"],
        result["peptides"],
        stage=True,
    )
    return report
