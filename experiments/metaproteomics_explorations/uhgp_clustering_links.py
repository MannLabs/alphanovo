"""Join configured UHGP membership tables and extract linked proteins.

Protein identifiers are literal FASTA first tokens; no sequence normalization,
sequence similarity, or genome-level substitution is used for cluster membership.
"""

import os
import resource
import time
from collections import Counter
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import typer
from pyarrow import acero

from alphanovo.utils import relations
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)


@app.callback()
def main() -> None:
    """Join catalogue memberships and extract their protein sequences."""


def _extract_fasta(source: Path, wanted: set[str], destination: Path) -> int:
    found = set()
    selected = False
    with source.open() as handle, destination.open("w") as output:
        for line in handle:
            if line.startswith(">"):
                identifier = line[1:].split()[0]
                selected = identifier in wanted
                if selected:
                    if identifier in found:
                        raise ValueError(f"Multiple protein records for linked ID {identifier!r}: {source}")
                    found.add(identifier)
            if selected:
                output.write(line)
    missing = wanted - found
    if missing:
        raise ValueError(f"Missing linked protein IDs in {source}: {sorted(missing)[:5]}")
    return len(found)


def _membership_batches(path: Path) -> pacsv.CSVStreamingReader:
    return pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(
            column_names=["representative_id", "original_member_id"], block_size=8 * 1024 * 1024, use_threads=True
        ),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pacsv.ConvertOptions(
            column_types={"representative_id": pa.string(), "original_member_id": pa.string()},
            strings_can_be_null=True,
            null_values=[""],
        ),
    )


def _membership_lookup(relation: relations.Relation, column: str, memory_bytes: int) -> pa.Array | None:
    arrays, size = [], 0
    for batch in relations.scan_batches(relation, columns=[column]):
        size += batch.nbytes
        if size > memory_bytes // 8:
            return None
        arrays.append(batch.column(0))
    return pa.concat_arrays(arrays) if arrays else pa.array([], type=pa.string())


def _filtered_membership_batches(path: Path, lookup: pa.Array, column: str, threads: int) -> pa.RecordBatchReader:
    schema = pa.schema([("representative_id", pa.string()), ("original_member_id", pa.string())])
    file_format = ds.CsvFileFormat(
        read_options=pacsv.ReadOptions(column_names=schema.names, block_size=8 * 1024 * 1024),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pacsv.ConvertOptions(column_types=schema, strings_can_be_null=True, null_values=[""]),
    )
    scan = acero.Declaration(
        "scan",
        acero.ScanNodeOptions(
            ds.dataset(path, format=file_format, schema=schema),
            batch_size=65536,
            batch_readahead=1,
            fragment_readahead=1,
            use_threads=threads > 1,
        ),
    )
    selected = acero.Declaration(
        "table_source", acero.TableSourceNodeOptions(pa.Table.from_arrays([lookup], names=["lookup_id"]))
    )
    joined = acero.Declaration(
        "hashjoin",
        acero.HashJoinNodeOptions(
            "left semi",
            left_keys=[column],
            right_keys=["lookup_id"],
            left_output=schema.names,
            right_output=[],
        ),
        inputs=[scan, selected],
    )
    return joined.to_reader(use_threads=threads > 1)


def _projected(relation: relations.Relation, schema: pa.Schema) -> Iterator[pa.RecordBatch]:
    for batch in relations.scan_batches(relation, columns=schema.names):
        yield batch.cast(schema)


def _membership_relation(
    path: Path,
    lookup: pa.Array | None,
    column: str,
    layout: tuple[pa.Schema, tuple[str, ...]],
    destination: tuple[Path, int],
) -> relations.Relation:
    schema, keys = layout
    output, memory_bytes = destination
    threads = pa.cpu_count()
    reader = (
        _membership_batches(path) if lookup is None else _filtered_membership_batches(path, lookup, column, threads)
    )
    with reader:
        batches = (pa.RecordBatch.from_arrays(batch.columns, schema=schema) for batch in reader)
        return relations.sort_relation(batches, schema, keys, output, memory_bytes=memory_bytes, unique=True)


def _count_groups(relation: relations.Relation, key: str, *, self_rows: bool = False) -> Iterator[tuple[str, int, int]]:
    for value, rows in groupby(relations.scan_rows(relation), key=lambda row: row[key]):
        count = matched = 0
        for row in rows:
            count += 1
            if self_rows:
                matched += row["member_id"] == row["original_member_id"]
        yield value, count, matched


def _coverage_rows(
    queries: relations.Relation,
    originals: relations.Relation,
    linked_originals: relations.Relation,
    pairs: relations.Relation,
) -> Iterator[dict]:
    streams = [
        _count_groups(relation, "member_id", self_rows=relation is originals)
        for relation in (originals, linked_originals, pairs)
    ]
    current = [next(stream, None) for stream in streams]
    for query in relations.scan_rows(queries):
        member = query["member_id"]
        counts = []
        for index, stream in enumerate(streams):
            while current[index] is not None and current[index][0] < member:
                current[index] = next(stream, None)
            counts.append(
                current[index] if current[index] is not None and current[index][0] == member else (member, 0, 0)
            )
        _, original_count, self_count = counts[0]
        linked_count, pair_count = counts[1][1], counts[2][1]
        status = (
            "missing_uhgp100_membership"
            if not original_count
            else "missing_uhgp100_self_membership"
            if self_count != 1
            else "incomplete_original_member_join"
            if linked_count != original_count
            else "complete"
        )
        yield {
            "member_id": member,
            "original_members": original_count,
            "self_rows": self_count,
            "linked_original_members": linked_count,
            "representative_links": pair_count,
            "status": status,
        }


def _join_membership_tables(  # noqa: PLR0913 -- direct scientific tables and memory budget
    *, membership90: Path, membership100: Path, eligible: Path, hits: Path, output: Path, memory_bytes: int
) -> dict:
    source90, source100 = membership90, membership100
    query_schema = pa.schema([("member_id", pa.string())])
    original_schema = pa.schema([("member_id", pa.string()), ("original_member_id", pa.string())])
    link_schema = pa.schema([(name, pa.string()) for name in ("member_id", "representative_id", "original_member_id")])
    with TemporaryDirectory(prefix="uhgp-membership-") as temporary:
        scratch = Path(temporary)
        eligible_relation = relations.sort_files(
            eligible,
            scratch / "eligible.parquet",
            ("norm",),
            schema=pa.schema([("norm", pa.string())]),
            memory_bytes=memory_bytes,
            unique=True,
        )
        hit_schema = pa.schema([("norm", pa.string()), ("member_id", pa.string())])
        eligible_lookup = _membership_lookup(eligible_relation, "norm", memory_bytes)

        def hit_batches() -> Iterator[pa.RecordBatch]:
            for batch in relations.scan_batches(hits, columns=["norm", "protein_id"]):
                selected = (
                    batch
                    if eligible_lookup is None
                    else batch.filter(pc.is_in(batch.column("norm"), value_set=eligible_lookup))
                )
                if len(selected):
                    yield pa.RecordBatch.from_arrays(selected.columns, schema=hit_schema)

        hit_relation = relations.sort_relation(
            hit_batches(),
            hit_schema,
            ("norm", "member_id"),
            scratch / "hits.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        selected = relations.join(
            hit_relation,
            eligible_relation,
            ("norm",),
            ("norm",),
            query_schema,
            how="left_semi",
            memory_bytes=memory_bytes,
        )
        queries = relations.sort_relation(
            selected, query_schema, ("member_id",), output / "queries.parquet", memory_bytes=memory_bytes, unique=True
        )
        for batch in relations.scan_batches(queries):
            _require(
                not batch.column(0).null_count and not pc.any(pc.equal(batch.column(0), "")).as_py(),
                "Null or empty queried protein IDs",
            )
        membership100 = _membership_relation(
            source100,
            _membership_lookup(queries, "member_id", memory_bytes),
            "representative_id",
            (original_schema, ("member_id", "original_member_id")),
            (scratch / "membership100.parquet", memory_bytes),
        )
        original_batches = relations.join(
            membership100,
            queries,
            ("member_id",),
            ("member_id",),
            original_schema,
            how="left_semi",
            memory_bytes=memory_bytes,
        )
        originals = relations.sort_relation(
            original_batches,
            original_schema,
            ("member_id", "original_member_id"),
            output / "originals.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        original_by_id = relations.sort_files(
            originals, scratch / "original_ids.parquet", ("original_member_id", "member_id"), memory_bytes=memory_bytes
        )
        wanted_schema = pa.schema([("original_member_id", pa.string())])
        wanted = relations.sort_relation(
            _projected(original_by_id, wanted_schema),
            wanted_schema,
            ("original_member_id",),
            scratch / "wanted.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        member90_schema = pa.schema([("representative_id", pa.string()), ("original_member_id", pa.string())])
        membership90 = _membership_relation(
            source90,
            _membership_lookup(wanted, "original_member_id", memory_bytes),
            "original_member_id",
            (member90_schema, ("original_member_id", "representative_id")),
            (scratch / "membership90.parquet", memory_bytes),
        )
        joined = relations.join(
            original_by_id,
            membership90,
            ("original_member_id",),
            ("original_member_id",),
            link_schema,
            memory_bytes=memory_bytes,
        )
        links = relations.sort_relation(
            joined,
            link_schema,
            ("member_id", "representative_id", "original_member_id"),
            output / "links.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        pair_schema = pa.schema([("member_id", pa.string()), ("representative_id", pa.string())])
        pairs = relations.sort_relation(
            _projected(links, pair_schema),
            pair_schema,
            tuple(pair_schema.names),
            scratch / "pairs.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        linked_originals = relations.sort_relation(
            _projected(links, original_schema),
            original_schema,
            tuple(original_schema.names),
            scratch / "linked_originals.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        coverage_schema = pa.schema(
            [
                ("member_id", pa.string()),
                *[
                    (name, pa.int64())
                    for name in ("original_members", "self_rows", "linked_original_members", "representative_links")
                ],
                ("status", pa.string()),
            ]
        )
        relations.write_rows(
            output / "coverage.parquet", coverage_schema, _coverage_rows(queries, originals, linked_originals, pairs)
        )
        conflict_keys = pa.schema([("original_member_id", pa.string()), ("representative_id", pa.string())])
        conflict_pairs = relations.sort_relation(
            _projected(links, conflict_keys),
            conflict_keys,
            tuple(conflict_keys.names),
            scratch / "conflict_pairs.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        conflict_schema = pa.schema([("original_member_id", pa.string()), ("representative_count", pa.int64())])
        relations.write_rows(
            output / "conflicts.parquet",
            conflict_schema,
            (
                {"original_member_id": original, "representative_count": count}
                for original, count, _ in _count_groups(conflict_pairs, "original_member_id")
                if count > 1
            ),
        )
        return {"queries": queries.rows, "distinct_pairs": pairs.rows}


@app.command()
def extract_links(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    hits: Path = typer.Option(..., exists=True, help="Mapping hits parquet with norm and protein_id"),
    eligible: Path = typer.Option(..., exists=True, help="Eligible peptide parquet with norm"),
    membership90: Path = typer.Option(..., exists=True),
    membership100: Path = typer.Option(..., exists=True),
    fasta90: Path = typer.Option(..., exists=True),
    mapped_members: Path = typer.Option(..., exists=True),
    baseline: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(...),
    threads: int = typer.Option(2, min=1),
    memory_gb: int = typer.Option(4, min=1),
) -> None:
    """Join every original member of each queried UHGP100 cluster to UHGP90.

    Parameters
    ----------
    hits, eligible : Path
        Parquet tables of UHGP100 peptide matches and peptides absent from the baseline.
    membership90, membership100 : Path
        Configured unheaded TSVs with representative and original-member columns.
    fasta90 : Path
        Searched UHGP90 FASTA supplying linked representative sequences.
    mapped_members : Path
        UHGP100 proteins extracted by exact peptide mapping.
    baseline : Path
        Searched baseline FASTA, recorded with the scientific inputs.
    output : Path
        Fresh directory for membership links and linked protein sequences.
    threads, memory_gb : int
        Arrow worker count and sort/join working-memory budget.

    Notes
    -----
    Every UHGP100 original member is joined to UHGP90 column two. Distinct
    original-member and representative links are retained, including conflicts;
    sequence similarity does not substitute for catalogue membership.
    """
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    arrow_threads = min(threads, len(os.sched_getaffinity(0)))
    pa.set_cpu_count(arrow_threads)
    pa.set_io_thread_count(arrow_threads)
    joined = _join_membership_tables(
        membership90=membership90,
        membership100=membership100,
        eligible=eligible,
        hits=hits,
        output=output,
        memory_bytes=memory_gb * 1024**3,
    )
    representatives = {row["representative_id"] for row in relations.scan_rows(output / "links.parquet")}
    members = {row["member_id"] for row in relations.scan_rows(output / "queries.parquet")}
    _extract_fasta(fasta90, representatives, output / "representatives.fasta")
    _extract_fasta(mapped_members, members, output / "members.fasta")
    coverage = list(relations.scan_rows(output / "coverage.parquet"))
    status_counts = dict(Counter(row["status"] for row in coverage))
    counts = {
        "queried_uhgp100_proteins": joined["queries"],
        "original_member_witnesses": pq.ParquetFile(output / "originals.parquet").metadata.num_rows,
        "link_witnesses": pq.ParquetFile(output / "links.parquet").metadata.num_rows,
        "distinct_protein_representative_links": joined["distinct_pairs"],
        "original_members_with_conflicting_uhgp90_assignments": pq.ParquetFile(
            output / "conflicts.parquet"
        ).metadata.num_rows,
        "uhgp100_proteins_with_multiple_uhgp90_representatives": sum(
            row["representative_links"] > 1 for row in coverage
        ),
    }
    relations.atomic_complete(
        output / "COMPLETE.json",
        {
            "complete": True,
            "all_queries_fully_linked": status_counts.get("complete", 0) == joined["queries"],
            "inputs": {
                "hits": str(hits),
                "eligible": str(eligible),
                "membership90": str(membership90),
                "membership100": str(membership100),
                "fasta90": str(fasta90),
                "members": str(mapped_members),
                "baseline": str(baseline),
            },
            "query_status_counts": status_counts,
            "counts": counts,
            "seconds": time.monotonic() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


if __name__ == "__main__":
    app()
