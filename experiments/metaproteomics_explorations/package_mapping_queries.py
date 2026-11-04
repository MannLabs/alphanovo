"""Prepare reference searches from peptides identified in measured spectra.

Each spectrum contributes its peptide sequence, modifications and unresolved
residue groups. Repeated search sequences are stored once and linked back to
every spectrum that supplied them. Exact sequences, allowed amino-acid
replacements and unresolved residue orders are searched together; one kind of
match does not suppress another.
"""

import math
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern, parse_pattern
from alphanovo.utils.mass_equivalent import (
    AA_MASS,
    CAM_MODIFICATION,
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import relations

SEQUENCE_MATCHING_RELATION = "package_sequence_composition"
POLICY = {
    "normalization": "normalize_peptide_sequence (I/L)",
    "aggregation": "all-mode, all-observation union; no exact-first suppression",
    "unmodified_swap_depth": 1,
    "bag_expand_mass_equivalents": False,
    "modified_variants": "generate_modified_mass_equivalent_variants for CAM-bearing forms; parallel union",
    "precursor_filter": False,
    "native_mass_interval_filter": False,
    "protein_hit_cap": None,
}
SOURCES = ("catalogue", "appended")
EVIDENCE_BATCH_SIZE_ROWS = 8192
QUERY_BATCH_SIZE_QUERIES = 32768
AMINO_ACID_RESIDUES = frozenset(AA_MASS)


class QueryPreparationProgress:
    """Log progress messages at most once per interval.

    Parameters
    ----------
    seconds : float
        Minimum time between messages that are not stage messages.
    """

    def __init__(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("progress_seconds must be finite and positive")
        self.seconds = seconds
        self.last = time.monotonic()

    def emit(self, message: str, *args: object, stage: bool = False) -> None:
        """Log a message if the interval has passed or it marks a stage.

        Parameters
        ----------
        message : str
            Loguru format string.
        *args : object
            Format arguments.
        stage : bool
            Log regardless of the interval.
        """
        now = time.monotonic()
        if stage or now - self.last >= self.seconds:
            logger.info(message, *args)
            self.last = now


EVIDENCE_FILE_SCHEMA = pa.schema(
    [
        ("file_id", pa.int64()),
        ("path", pa.string()),
    ]
)
PEPTIDE_FORM_SCHEMA = pa.schema(
    [
        ("form_id", pa.int64()),
        ("norm", pa.string()),
        ("sequence", pa.string()),
        ("mods", pa.string()),
        ("mod_sites", pa.string()),
        ("modified", pa.string()),
    ]
)
QUERY_SCHEMA = pa.schema(
    [("query_id", pa.int64()), ("kind", pa.string()), ("value", pa.string()), ("searchable", pa.bool_())]
)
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
        ("evidence_file_id", pa.int64()),
        ("evidence_row", pa.int64()),
    ]
)
NORMALIZED_SEQUENCE_QUERY_SCHEMA = pa.schema([("norm", pa.string()), ("query_id", pa.int64()), ("mode", pa.string())])
PEPTIDE_FORM_QUERY_SCHEMA = pa.schema([("form_id", pa.int64()), ("query_id", pa.int64())])
RAW_OBSERVATION_SCHEMA = pa.schema(
    [
        ("sample", pa.string()),
        ("source", pa.string()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("sequence", pa.string()),
        ("mods", pa.string()),
        ("mod_sites", pa.string()),
        ("bag", pa.string()),
        ("bag_status", pa.string()),
        ("evidence_file_id", pa.int64()),
        ("evidence_row", pa.int64()),
    ]
)
QUERY_TABLE_SCHEMAS = {
    "evidence_files": EVIDENCE_FILE_SCHEMA,
    "forms": PEPTIDE_FORM_SCHEMA,
    "queries": QUERY_SCHEMA,
    "owners": OWNER_SCHEMA,
    "norm_queries": NORMALIZED_SEQUENCE_QUERY_SCHEMA,
    "form_queries": PEPTIDE_FORM_QUERY_SCHEMA,
}


def relation(path: Path, keys: tuple[str, ...]) -> relations.Relation:
    """Describe an existing Parquet file as a relation sorted by ``keys``.

    Parameters
    ----------
    path : Path
        Parquet file.
    keys : tuple of str
        Columns the file is sorted by.

    Returns
    -------
    Relation
        File, schema, keys and record count.
    """
    with pq.ParquetFile(path) as parquet:
        return relations.Relation((path,), parquet.schema_arrow, keys, parquet.metadata.num_rows)


def project(path: Path, output: Path, columns: dict[str, str]) -> Path:
    """Select and rename file columns while preserving their data types.

    Parameters
    ----------
    path : Path
        Input Parquet file.
    output : Path
        Output Parquet file.
    columns : dict of str to str
        Input column names mapped to their output names.

    Returns
    -------
    Path
        File containing the selected columns.
    """
    schema = pq.read_schema(path)
    projected = pa.schema(
        [pa.field(new, schema.field(old).type, nullable=schema.field(old).nullable) for old, new in columns.items()]
    )
    relations.write_batches(
        output,
        projected,
        (
            pa.Table.from_batches([batch]).rename_columns(list(columns.values()))
            for batch in relations.scan_batches(path, columns=list(columns))
        ),
    )
    return output


def numbered(path: Path, output: Path, schema: pa.Schema, name: str) -> None:
    """Copy a Parquet file, adding a column that numbers its records from one.

    Parameters
    ----------
    path : Path
        Input Parquet file.
    output : Path
        Output Parquet file.
    schema : pyarrow.Schema
        Output columns, including ``name``.
    name : str
        Name of the record-number column.
    """

    def batches() -> Iterator[pa.RecordBatch | pa.Table]:
        offset = 1
        for batch in relations.scan_batches(path):
            table = pa.Table.from_batches([batch])
            table = table.add_column(0, name, pa.array(np.arange(offset, offset + len(table), dtype=np.int64)))
            offset += len(table)
            yield table.select(schema.names).cast(schema)

    relations.write_batches(output, schema, batches())


class PeptideQueryBuilder:
    """Link distinct peptide searches to every spectrum that supplied them.

    Input spectra are read in batches. Sequence and modification duplicates share
    searches, while separate tables keep the links back to each spectrum.
    Intermediate tables are written to a temporary directory inside ``output``.

    Parameters
    ----------
    output : Path
        Directory receiving the query tables.
    """

    def __init__(self, output: Path) -> None:
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.temporary = TemporaryDirectory(prefix=".package-graph-", dir=self.output)
        self.work = Path(self.temporary.name)
        self.records = []
        self.writer = pq.ParquetWriter(self.work / ".owners.raw.parquet", RAW_OBSERVATION_SCHEMA, compression="zstd")
        self.finished = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.writer.close()
        self.temporary.cleanup()

    def add_file(self, path: str) -> int:
        """Register an evidence file and return its identifier.

        Parameters
        ----------
        path : str
            Evidence Parquet file.

        Returns
        -------
        int
            One-based evidence file identifier.
        """
        if path in self.records:
            raise ValueError("An evidence file is bound more than once")
        self.records.append(path)
        return len(self.records)

    def ingest(self, file_id: int, rows: Iterable[tuple[int, dict]], alphabet: Alphabet) -> None:
        """Stage the spectra of one evidence file.

        Parameters
        ----------
        file_id : int
            Identifier from :meth:`add_file`.
        rows : iterable of tuple[int, dict]
            Row number within the evidence file and the evidence record.
        alphabet : Alphabet
            Modification alphabet used to check modified sequences.
        """
        if not 1 <= file_id <= len(self.records):
            raise ValueError("Unknown evidence file ID")
        staged = []
        for index, row in rows:
            if type(index) is not int or index < 0:
                raise ValueError("Invalid absolute evidence row")
            sequence, norm = row["sequence"], row["norm"]
            if (
                not isinstance(sequence, str)
                or not sequence
                or set(sequence) - AMINO_ACID_RESIDUES
                or normalize_peptide_sequence(sequence) != norm
            ):
                raise ValueError("Invalid or inconsistently normalized evidence sequence")
            _modified_sequence(alphabet, sequence, row["mods"], row["mod_sites"])
            bag, status = _bag_query(row["pattern"], norm)
            if row["source"] not in SOURCES or not row["sample"] or not row["spectrum"]:
                raise ValueError("Invalid owner source/sample/spectrum")
            staged.append(
                {
                    **{
                        name: row[name]
                        for name in ("sample", "source", "spectrum", "norm", "sequence", "mods", "mod_sites")
                    },
                    "bag": bag,
                    "bag_status": status,
                    "evidence_file_id": file_id,
                    "evidence_row": index,
                }
            )
            if len(staged) >= EVIDENCE_BATCH_SIZE_ROWS:
                self.writer.write_table(pa.Table.from_pylist(staged, schema=RAW_OBSERVATION_SCHEMA))
                staged.clear()
        if staged:
            self.writer.write_table(pa.Table.from_pylist(staged, schema=RAW_OBSERVATION_SCHEMA))

    def sort(self, path: Path, name: str, keys: tuple[str, ...], *, unique: bool = False) -> Path:
        """Sort a staged table into the working directory.

        Parameters
        ----------
        path : Path
            Input Parquet file.
        name : str
            Output file name in the working directory.
        keys : tuple of str
            Sort keys.
        unique : bool
            Keep one record per key.

        Returns
        -------
        Path
            Sorted file.
        """
        output = self.work / name
        relations.sort_files(path, output, keys, unique=unique)
        return output

    def finish(self, progress: QueryPreparationProgress) -> dict:
        """Write the query, owner and link tables to ``output``.

        Parameters
        ----------
        progress : QueryPreparationProgress
            Progress logger.

        Returns
        -------
        dict
            Table paths, query counts, distinct peptidoforms and spectrum population.
        """
        if self.finished:
            raise ValueError("Ownership graph already finalized")
        self.writer.close()
        self.finished = True
        relations.write_rows(
            self.work / "evidence_files.parquet",
            EVIDENCE_FILE_SCHEMA,
            ({"file_id": index, "path": path} for index, path in enumerate(self.records, start=1)),
        )
        raw = self.sort(
            self.work / ".owners.raw.parquet", ".owners.ordered.parquet", ("sample", "spectrum"), unique=True
        )
        if relation(raw, ()).rows != relation(self.work / ".owners.raw.parquet", ()).rows:
            raise ValueError("Duplicate spectrum owner")
        evidence = project(
            raw,
            self.work / ".evidence.keys.parquet",
            {"evidence_file_id": "evidence_file_id", "evidence_row": "evidence_row"},
        )
        evidence = self.sort(evidence, ".evidence.unique.parquet", ("evidence_file_id", "evidence_row"), unique=True)
        if relation(evidence, ()).rows != relation(raw, ()).rows:
            raise ValueError("An absolute evidence row is owned more than once")
        owner_schema = pa.schema([("owner_id", pa.int64()), *RAW_OBSERVATION_SCHEMA])
        numbered(raw, self.work / ".owners.numbered.parquet", owner_schema, "owner_id")
        form_values = project(
            raw, self.work / ".forms.values.parquet", {name: name for name in ("norm", "sequence", "mods", "mod_sites")}
        )
        form_values = self.sort(form_values, ".forms.distinct.parquet", ("sequence", "mods", "mod_sites"), unique=True)
        alphabet = Alphabet()
        form_schema = pa.schema(list(PEPTIDE_FORM_SCHEMA)[1:])
        relations.write_rows(
            self.work / ".forms.modified.parquet",
            form_schema,
            (
                {**row, "modified": _modified_sequence(alphabet, row["sequence"], row["mods"], row["mod_sites"])}
                for row in relations.scan_rows(form_values)
            ),
        )
        numbered(self.work / ".forms.modified.parquet", self.work / "forms.parquet", PEPTIDE_FORM_SCHEMA, "form_id")
        _generate_queries(self, progress)
        _resolve_owners(self)
        population = _owner_population(self.work)
        counts = Counter()
        for batch in relations.scan_batches(self.work / "queries.parquet"):
            for kind in ("sequence", "bag"):
                counts[kind] += pc.sum(pc.cast(pc.equal(batch.column("kind"), kind), pa.int64())).as_py() or 0
            counts["searchable"] += pc.sum(pc.cast(batch.column("searchable"), pa.int64())).as_py() or 0
            counts["total"] += len(batch)
        counts["unsearchable"] = counts["total"] - counts["searchable"]
        for path in self.work.glob(".*.parquet"):
            path.unlink()
        forms = relation(self.work / "forms.parquet", ()).rows
        for name in QUERY_TABLE_SCHEMAS:
            relations.publish(self.work / f"{name}.parquet", self.output / f"{name}.parquet")
        return {
            "files": {
                f"{name}.parquet": str(Path(self.output / f"{name}.parquet").resolve()) for name in QUERY_TABLE_SCHEMAS
            },
            "query_counts": {name: counts[name] for name in ("sequence", "bag", "searchable", "unsearchable", "total")},
            "forms": forms,
            "population": population,
        }


def _modified_sequence(alphabet: Alphabet, sequence: str, mods: str, mod_sites: str) -> str:
    if not isinstance(sequence, str) or not sequence or set(sequence) - AMINO_ACID_RESIDUES:
        raise ValueError("Invalid evidence sequence")
    if not isinstance(mods, str) or not isinstance(mod_sites, str):
        raise TypeError("Modification fields must be nonnull strings")
    names = mods.split(";") if mods else []
    sites = [int(site) for site in mod_sites.split(";")] if mod_sites else []
    if len(names) != len(sites) or len(set(sites)) != len(sites):
        raise ValueError("Modification/site count mismatch or duplicate localization")
    for name, site in zip(names, sites, strict=True):
        if name in (CAM_MODIFICATION, "Oxidation@M"):
            valid = 1 <= site <= len(sequence) and sequence[site - 1] == name.rsplit("@", 1)[1]
        else:
            valid = name == "Acetyl@Any_N-term" and site == 0
        if not valid:
            raise ValueError(f"Unsupported evidence modification/localization: {name}@{site}")
    if not names:
        return sequence
    return "".join(alphabet.apply_modifications(sequence, mods, mod_sites))


def _bag_query(pattern: str, norm: str) -> tuple[str | None, str]:
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Empty bag pattern in complete evidence")
    elements = parse_pattern(pattern, normalizer=normalize_peptide_sequence)
    parts = []
    cursor = 0
    contains_bag = False
    for element in elements:
        if isinstance(element, str):
            if not element or set(element) - AMINO_ACID_RESIDUES or norm[cursor : cursor + len(element)] != element:
                raise ValueError("Bag anchor does not preserve its evidence sequence")
            cursor += len(element)
            parts.append(element)
        else:
            length = sum(element.values())
            if not length or set(element) - AMINO_ACID_RESIDUES or Counter(norm[cursor : cursor + length]) != element:
                raise ValueError("Bag composition does not preserve its evidence sequence")
            cursor += length
            parts.append("[" + "".join(sorted(element.elements())) + "]")
            contains_bag = True
    if cursor != len(norm):
        raise ValueError("Bag pattern does not cover its complete evidence sequence")
    canonical = "".join(parts)
    if not contains_bag:
        return None, "not_applicable"
    return canonical, "searchable" if is_searchable_pattern(canonical) else "unsearchable"


def _sequence_query_links(norms: Path, progress: QueryPreparationProgress) -> Iterator[dict]:
    swaps = build_swap_table()
    for index, row in enumerate(relations.scan_rows(norms), start=1):
        norm = row["norm"]
        yield {"norm": norm, "kind": "sequence", "value": norm, "mode": "exact"}
        for value in sorted(generate_variants(norm, swaps)):
            yield {"norm": norm, "kind": "sequence", "value": value, "mode": "mass_swap"}
        progress.emit("Generated variants for {:,} normalized peptides", index)


def _modified_form_query_links(forms: Path) -> Iterator[dict]:
    for row in relations.scan_rows(forms):
        if CAM_MODIFICATION not in row["mods"]:
            continue
        variants = sorted(generate_modified_mass_equivalent_variants(row["modified"]))
        if not variants:
            raise ValueError("CAM-bearing peptidoform has no modified variants")
        for value in variants:
            yield {"form_id": row["form_id"], "kind": "sequence", "value": normalize_peptide_sequence(value)}


def _query_value_batches(root: Path, schema: pa.Schema) -> Iterator[pa.RecordBatch | pa.Table]:
    for path in (root / ".norm.links.parquet", root / ".form.links.parquet"):
        for batch in relations.scan_batches(path, columns=["kind", "value"]):
            yield pa.Table.from_batches([batch]).append_column("searchable", pa.array(np.ones(len(batch), dtype=bool)))
    for batch in relations.scan_batches(root / ".owners.raw.parquet", columns=["bag", "bag_status"]):
        table = pa.Table.from_batches([batch])
        table = table.filter(pc.is_valid(table["bag"]))
        yield pa.table(
            {
                "kind": pa.repeat("bag", len(table)),
                "value": table["bag"],
                "searchable": pc.equal(table["bag_status"], "searchable"),
            },
            schema=schema,
        )


def _generate_queries(graph: PeptideQueryBuilder, progress: QueryPreparationProgress) -> None:
    root = graph.work
    norm_path = project(root / "forms.parquet", root / ".norm.values.parquet", {"norm": "norm"})
    norms = graph.sort(norm_path, ".norm.distinct.parquet", ("norm",), unique=True)
    norm_schema = pa.schema(
        [("norm", pa.string()), ("kind", pa.string()), ("value", pa.string()), ("mode", pa.string())]
    )
    relations.write_rows(
        root / ".norm.links.parquet",
        norm_schema,
        _sequence_query_links(norms, progress),
        batch_size=QUERY_BATCH_SIZE_QUERIES,
    )
    form_schema = pa.schema([("form_id", pa.int64()), ("kind", pa.string()), ("value", pa.string())])
    relations.write_rows(
        root / ".form.links.parquet",
        form_schema,
        _modified_form_query_links(root / "forms.parquet"),
        batch_size=QUERY_BATCH_SIZE_QUERIES,
    )
    values_schema = pa.schema(list(QUERY_SCHEMA)[1:])
    relations.sort_relation(
        _query_value_batches(root, values_schema),
        values_schema,
        ("kind", "value"),
        root / ".queries.distinct.parquet",
        unique=True,
    )
    numbered(root / ".queries.distinct.parquet", root / "queries.parquet", QUERY_SCHEMA, "query_id")
    query_keys = project(
        root / "queries.parquet",
        root / ".query.keys.parquet",
        {"kind": "query_kind", "value": "query_value", "query_id": "query_id"},
    )
    for name, schema in (("norm", NORMALIZED_SEQUENCE_QUERY_SCHEMA), ("form", PEPTIDE_FORM_QUERY_SCHEMA)):
        links = graph.sort(root / f".{name}.links.parquet", f".{name}.links.ordered.parquet", ("kind", "value"))
        joined = relations.join(
            relation(links, ("kind", "value")),
            relation(query_keys, ("query_kind", "query_value")),
            ("kind", "value"),
            ("query_kind", "query_value"),
            schema,
        )
        relations.sort_relation(
            joined,
            schema,
            tuple(schema.names),
            root / f"{name}_queries.parquet",
            unique=True,
        )


def _resolve_owners(graph: PeptideQueryBuilder) -> None:
    root = graph.work
    owners = graph.sort(
        root / ".owners.numbered.parquet", ".owners.form.ordered.parquet", ("sequence", "mods", "mod_sites")
    )
    forms = project(
        root / "forms.parquet",
        root / ".form.keys.parquet",
        {"sequence": "form_sequence", "mods": "form_mods", "mod_sites": "form_sites", "form_id": "form_id"},
    )
    schema = pa.schema([*pq.read_schema(owners), ("form_id", pa.int64())])
    relations.write_batches(
        root / ".owners.forms.parquet",
        schema,
        relations.join(
            relation(owners, ("sequence", "mods", "mod_sites")),
            relation(forms, ("form_sequence", "form_mods", "form_sites")),
            ("sequence", "mods", "mod_sites"),
            ("form_sequence", "form_mods", "form_sites"),
            schema,
        ),
    )
    owners = graph.sort(root / ".owners.forms.parquet", ".owners.bag.ordered.parquet", ("bag",))
    bags_schema = pa.schema([("query_bag", pa.string()), ("bag_query_id", pa.int64())])

    def bags() -> Iterator[pa.RecordBatch | pa.Table]:
        for batch in relations.scan_batches(root / "queries.parquet"):
            table = pa.Table.from_batches([batch]).filter(pc.equal(batch.column("kind"), "bag"))
            yield table.select(["value", "query_id"]).rename_columns(bags_schema.names)

    relations.write_batches(root / ".bag.keys.parquet", bags_schema, bags())
    joined = relations.join(
        relation(owners, ("bag",)),
        relation(root / ".bag.keys.parquet", ("query_bag",)),
        ("bag",),
        ("query_bag",),
        OWNER_SCHEMA,
        how="left",
    )
    relations.sort_relation(joined, OWNER_SCHEMA, ("owner_id",), root / "owners.parquet")


def _owner_population(output: Path) -> dict:
    owner_path = output / "owners.parquet"
    totals = Counter()
    for batch in relations.scan_batches(owner_path, columns=["source"]):
        for source in SOURCES:
            totals[source] += pc.sum(pc.cast(pc.equal(batch.column("source"), source), pa.int64())).as_py() or 0
    project(owner_path, output / ".population.values.parquet", {"source": "source", "norm": "norm"})
    relations.sort_files(
        output / ".population.values.parquet",
        output / ".population.distinct.parquet",
        ("source", "norm"),
        unique=True,
    )
    distinct = Counter()
    for batch in relations.scan_batches(output / ".population.distinct.parquet", columns=["source"]):
        for source in SOURCES:
            distinct[source] += pc.sum(pc.cast(pc.equal(batch.column("source"), source), pa.int64())).as_py() or 0
    project(owner_path, output / ".population.norm.values.parquet", {"norm": "norm"})
    relations.sort_files(
        output / ".population.norm.values.parquet",
        output / ".population.norm.distinct.parquet",
        ("norm",),
        unique=True,
    )
    return {
        "owners": relation(owner_path, ()).rows,
        "norms": relation(output / ".population.norm.distinct.parquet", ()).rows,
        "sources": {source: {"owners": totals[source], "norms": distinct[source]} for source in SOURCES},
        "population_coverage_complete": True,
    }
