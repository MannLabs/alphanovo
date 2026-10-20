"""Audit published UHGP membership archives and extract release-matched links.

Protein identifiers are literal FASTA first tokens; no sequence normalization,
sequence similarity, or genome-level substitution is used for cluster membership.
"""

import json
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

from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations.isobaric_taxonomy import _read_fasta_partition
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)


@app.callback()
def main() -> None:
    """Run release provenance and authoritative membership operations."""


def _write_json(path: Path, value: dict) -> None:
    files.atomic_complete(path, value)


def _extract_fasta(source: Path, wanted: set[str], destination: Path) -> dict:
    found = set()
    duplicates = set()
    records = 0
    selected = False
    with source.open() as handle, destination.open("w") as output:
        for line in handle:
            if line.startswith(">"):
                records += 1
                identifier = line[1:].split()[0]
                selected = identifier in wanted
                if selected:
                    if identifier in found:
                        duplicates.add(identifier)
                    found.add(identifier)
            if selected:
                output.write(line)
    return {
        "scanned_records": records,
        "requested": len(wanted),
        "found": len(found),
        "missing": sorted(wanted - found),
        "duplicate_requested_ids": sorted(duplicates),
    }


def _searched_representative_audit(representatives: Path, baseline: Path, destination: Path) -> dict:
    sequences = {}
    requested = set()
    for header, sequence in _read_fasta_partition(representatives, 0, 1):
        identifier = header.split()[0]
        requested.add(identifier)
        sequences.setdefault(sequence, []).append(identifier)
    found = set()
    records = 0
    witnesses = 0
    with destination.open("w") as handle:
        handle.write("representative_id\tsearched_protein_id\n")
        for header, sequence in _read_fasta_partition(baseline, 0, 1):
            records += 1
            for representative in sequences.get(sequence, ()):
                found.add(representative)
                witnesses += 1
                handle.write(f"{representative}\t{header.split()[0]}\n")
    return {
        "comparison": "Literal full-protein sequence equality, no I/L normalization",
        "baseline_records_scanned": records,
        "representatives_requested": len(requested),
        "representatives_found": len(found),
        "witnesses": witnesses,
        "missing": sorted(requested - found),
    }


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


def _membership_lookup(relation: files.Relation, column: str, memory_bytes: int) -> pa.Array | None:
    arrays, size = [], 0
    for batch in files.scan_batches(relation, columns=[column]):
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


def _projected(relation: files.Relation, schema: pa.Schema) -> Iterator[pa.RecordBatch]:
    for batch in files.scan_batches(relation, columns=schema.names):
        yield batch.cast(schema)


def _membership_relation(
    path: Path,
    lookup: pa.Array | None,
    column: str,
    layout: tuple[pa.Schema, tuple[str, ...]],
    destination: tuple[Path, int],
) -> files.Relation:
    schema, keys = layout
    output, memory_bytes = destination
    threads = pa.cpu_count()
    reader = (
        _membership_batches(path) if lookup is None else _filtered_membership_batches(path, lookup, column, threads)
    )
    with reader:
        batches = (pa.RecordBatch.from_arrays(batch.columns, schema=schema) for batch in reader)
        return files.sort_relation(batches, schema, keys, output, memory_bytes=memory_bytes, unique=True)


def _count_groups(relation: files.Relation, key: str, *, self_rows: bool = False) -> Iterator[tuple[str, int, int]]:
    for value, rows in groupby(files.scan_rows(relation), key=lambda row: row[key]):
        count = matched = 0
        for row in rows:
            count += 1
            if self_rows:
                matched += row["member_id"] == row["original_member_id"]
        yield value, count, matched


def _coverage_rows(
    queries: files.Relation, originals: files.Relation, linked_originals: files.Relation, pairs: files.Relation
) -> Iterator[dict]:
    streams = [
        _count_groups(relation, "member_id", self_rows=relation is originals)
        for relation in (originals, linked_originals, pairs)
    ]
    current = [next(stream, None) for stream in streams]
    for query in files.scan_rows(queries):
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


def _join_membership_tables(*, audits: list[dict], eligible: Path, hits: Path, output: Path, memory_bytes: int) -> dict:
    query_schema = pa.schema([("member_id", pa.string())])
    original_schema = pa.schema([("member_id", pa.string()), ("original_member_id", pa.string())])
    link_schema = pa.schema([(name, pa.string()) for name in ("member_id", "representative_id", "original_member_id")])
    with TemporaryDirectory(prefix="uhgp-membership-") as temporary:
        scratch = Path(temporary)
        eligible_relation = files.sort_files(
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
            for batch in files.scan_batches(hits, columns=["norm", "protein_id"]):
                selected = (
                    batch
                    if eligible_lookup is None
                    else batch.filter(pc.is_in(batch.column("norm"), value_set=eligible_lookup))
                )
                if len(selected):
                    yield pa.RecordBatch.from_arrays(selected.columns, schema=hit_schema)

        hit_relation = files.sort_relation(
            hit_batches(),
            hit_schema,
            ("norm", "member_id"),
            scratch / "hits.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        selected = files.join(
            hit_relation,
            eligible_relation,
            ("norm",),
            ("norm",),
            query_schema,
            how="left_semi",
            memory_bytes=memory_bytes,
        )
        queries = files.sort_relation(
            selected, query_schema, ("member_id",), output / "queries.parquet", memory_bytes=memory_bytes, unique=True
        )
        for batch in files.scan_batches(queries):
            _require(
                not batch.column(0).null_count and not pc.any(pc.equal(batch.column(0), "")).as_py(),
                "Null or empty queried protein IDs",
            )
        membership100 = _membership_relation(
            Path(audits[1]["membership_path"]),
            _membership_lookup(queries, "member_id", memory_bytes),
            "representative_id",
            (original_schema, ("member_id", "original_member_id")),
            (scratch / "membership100.parquet", memory_bytes),
        )
        original_batches = files.join(
            membership100,
            queries,
            ("member_id",),
            ("member_id",),
            original_schema,
            how="left_semi",
            memory_bytes=memory_bytes,
        )
        originals = files.sort_relation(
            original_batches,
            original_schema,
            ("member_id", "original_member_id"),
            output / "originals.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        original_by_id = files.sort_files(
            originals, scratch / "original_ids.parquet", ("original_member_id", "member_id"), memory_bytes=memory_bytes
        )
        wanted_schema = pa.schema([("original_member_id", pa.string())])
        wanted = files.sort_relation(
            _projected(original_by_id, wanted_schema),
            wanted_schema,
            ("original_member_id",),
            scratch / "wanted.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        member90_schema = pa.schema([("representative_id", pa.string()), ("original_member_id", pa.string())])
        membership90 = _membership_relation(
            Path(audits[0]["membership_path"]),
            _membership_lookup(wanted, "original_member_id", memory_bytes),
            "original_member_id",
            (member90_schema, ("original_member_id", "representative_id")),
            (scratch / "membership90.parquet", memory_bytes),
        )
        joined = files.join(
            original_by_id,
            membership90,
            ("original_member_id",),
            ("original_member_id",),
            link_schema,
            memory_bytes=memory_bytes,
        )
        links = files.sort_relation(
            joined,
            link_schema,
            ("member_id", "representative_id", "original_member_id"),
            output / "links.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        pair_schema = pa.schema([("member_id", pa.string()), ("representative_id", pa.string())])
        pairs = files.sort_relation(
            _projected(links, pair_schema),
            pair_schema,
            tuple(pair_schema.names),
            scratch / "pairs.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        linked_originals = files.sort_relation(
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
        files.write_rows(
            output / "coverage.parquet", coverage_schema, _coverage_rows(queries, originals, linked_originals, pairs)
        )
        conflict_keys = pa.schema([("original_member_id", pa.string()), ("representative_id", pa.string())])
        conflict_pairs = files.sort_relation(
            _projected(links, conflict_keys),
            conflict_keys,
            tuple(conflict_keys.names),
            scratch / "conflict_pairs.parquet",
            memory_bytes=memory_bytes,
            unique=True,
        )
        conflict_schema = pa.schema([("original_member_id", pa.string()), ("representative_count", pa.int64())])
        files.write_rows(
            output / "conflicts.parquet",
            conflict_schema,
            (
                {"original_member_id": original, "representative_count": count}
                for original, count, _ in _count_groups(conflict_pairs, "original_member_id")
                if count > 1
            ),
        )
        return {"queries": queries.rows, "distinct_pairs": pairs.rows}


def _require_membership_catalogues(audits: list[dict]) -> None:
    for audit, catalogue in zip(audits, ("uhgp-90", "uhgp-100"), strict=True):
        if audit["complete"] is not True or audit["catalogue"] != catalogue:
            raise ValueError(f"Invalid completed catalogue: {catalogue}")


@app.command()
def extract_links(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    hits: Path = typer.Option(..., exists=True, help="Mapping hits parquet with norm and protein_id"),
    eligible: Path = typer.Option(..., exists=True, help="Eligible peptide parquet with norm"),
    mapping_completion: Path = typer.Option(..., exists=True),
    audit90: Path = typer.Option(..., exists=True),
    audit100: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(...),
    threads: int = typer.Option(2, min=1),
    memory_gb: int = typer.Option(4, min=1),
) -> None:
    """Join every original member of each queried UHGP100 cluster to UHGP90.

    Parameters
    ----------
    hits : Path
        Exact normalized UHGP100 mapping witnesses. Protein IDs remain literal.
    eligible : Path
        Eligible normalized peptide IDs; joins do not change observation ownership.
    mapping_completion : Path
        Completed mapping record with completed baseline and UHGP100 scans.
    audit90, audit100 : Path
        Successful archive audit records produced by ``audit-archive``.
    output : Path
        Fresh output directory. Links retain each distinct original-member witness,
        including multiple representatives per UHGP100 protein.
    threads : int
        Bounded Arrow parsing and join worker count.
    memory_gb : int
        Sort, join and optional membership lookup memory budget.

    Notes
    -----
    Published membership TSVs have no header. Column one is the catalogue
    representative and column two is an original protein. Thus a direct lookup of
    a UHGP100 representative in UHGP90 is insufficient to retain all links: every
    original member must be joined. Identical original members may be assigned to
    different UHGP90 representatives. Such distinct links are retained, not
    resolved using sequence similarity.
    """
    start = time.monotonic()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use a fresh output directory: {output}")
    audits = [json.loads(path.read_text()) for path in (audit90, audit100)]
    mapping = json.loads(mapping_completion.read_text())
    _require(
        mapping["complete"] and mapping["baseline"]["complete"] and mapping["uhgp100"]["complete"],
        "Both exact mapping scans must be complete",
    )
    _require_membership_catalogues(audits)
    output.mkdir(parents=True)
    arrow_threads = min(threads, len(os.sched_getaffinity(0)))
    pa.set_cpu_count(arrow_threads)
    pa.set_io_thread_count(arrow_threads)
    joined = _join_membership_tables(
        audits=audits, eligible=eligible, hits=hits, output=output, memory_bytes=memory_gb * 1024**3
    )
    query_count = joined["queries"]
    representatives = {row["representative_id"] for row in files.scan_rows(output / "links.parquet")}
    members = {row["member_id"] for row in files.scan_rows(output / "queries.parquet")}
    fasta90 = _extract_fasta(Path(audits[0]["inputs"]["fasta"]), representatives, output / "representatives.fasta")
    mapped_members = Path(next(record for record in mapping["outputs"] if Path(record).name == "members.fasta"))
    fasta100 = _extract_fasta(mapped_members, members, output / "members.fasta")
    fasta100["sequence_source"] = "Exact-mapping extraction from the UHGP100 FASTA"
    fasta100["source_input"] = str(mapped_members)
    baseline = Path(mapping["baseline"]["reference"])
    searched_representatives = _searched_representative_audit(
        output / "representatives.fasta", baseline, output / "searched_representatives.tsv"
    )
    coverage = list(files.scan_rows(output / "coverage.parquet"))
    status_counts = dict(Counter(row["status"] for row in coverage))
    counts = {
        "queried_uhgp100_proteins": query_count,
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
    report = {
        "complete": True,
        "all_queries_fully_linked": status_counts.get("complete", 0) == query_count,
        "membership_sources": [audit["source_url"] for audit in audits],
        "inputs": {
            "hits": str(hits),
            "eligible": str(eligible),
            "mapping_completion": str(mapping_completion),
            "audit90": str(audit90),
            "audit100": str(audit100),
            "membership90": audits[0]["membership_path"],
            "membership100": audits[1]["membership_path"],
            "fasta90": audits[0]["inputs"]["fasta"],
            "members": str(mapped_members),
            "baseline": str(baseline),
        },
        "membership_schema": ["catalogue_representative_id", "original_protein_member_id"],
        "membership_header": False,
        "join": "UHGP100 column1=query; UHGP100 column2=UHGP90 column2; UHGP90 column1=representative",
        "link_schema": ["member_id", "representative_id", "original_member_id"],
        "duplicate_handling": "Identical witness triples deduplicated; distinct representatives and original members retained.",
        "query_status_counts": status_counts,
        "counts": counts,
        "fasta90_identifier_audit": fasta90,
        "fasta100_identifier_audit": fasta100,
        "searched_representative_audit": searched_representatives,
        "all_representatives_searched": not searched_representatives["missing"],
        "seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if (
        fasta90["missing"]
        or fasta90["duplicate_requested_ids"]
        or fasta100["missing"]
        or fasta100["duplicate_requested_ids"]
    ):
        report["complete"] = False
        _write_json(output / "FAILED.json", report)
        raise ValueError("Membership direction/FASTA identifier audit failed")
    _write_json(output / "COMPLETE.json", report)


if __name__ == "__main__":
    app()
