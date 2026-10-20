"""Mass catalogs retaining original peptide IDs, masses and occurrence indexes."""

import json
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer

from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import reference_files
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)


class FileMassCatalogue(reference_files.NumericFile):
    """Read a covering mass index for a complete reference occurrence domain."""

    def __init__(self, path: Path) -> None:
        self.metadata = json.loads(Path(path).read_text())
        super().__init__(self.metadata["lookup"])


def _read_report(reference_path: Path | str, report_path: Path | str) -> tuple[dict, dict]:
    reference_path, report_path = Path(reference_path).resolve(), Path(report_path).resolve()
    report = json.loads(report_path.read_text())
    _require(report["status"] == "complete", "Catalog report is incomplete")
    coverage = report["coverage"]
    completion = screen.reference_index_metadata(reference_path)
    actual = json.loads(Path(report["output"]).read_text())
    _require(
        coverage == actual
        and coverage["status"] == "complete"
        and Path(coverage["source"]).resolve() == reference_path
        and coverage["settings"] == completion["settings"]
        and coverage["scientific_definitions"]
        == screen.reference_index_scientific_definitions(screen.current_scientific_definitions())
        and type(coverage["peptides"]) is int
        and coverage["peptides"] == completion["peptides"]
        and type(coverage["terminal_peptides"]) is int
        and 0 <= coverage["terminal_peptides"] <= coverage["peptides"],
        "Catalog source, settings, numerical definitions or completeness differ",
    )
    _require(
        coverage["lookup"] == completion["lookups"]["mass"]
        and coverage["files"] == {name: completion["files"][name] for name in ("mass", "mass_keys")}
        and pq.read_schema(coverage["lookup"]["path"]) == reference_files.PEPTIDE_SCHEMA,
        "Catalog files or lookup do not cover the source mass relation",
    )
    return report, {"catalog": report["output"], "catalog_completion": str(report_path)}


def validate_catalog(reference_path: Path, report_path: Path) -> dict:
    """Validate native-digestion catalog settings, layout and coverage."""
    _, descriptor = _read_report(reference_path, report_path)
    return descriptor


@contextmanager
def open_catalog(partition: dict) -> Iterator[FileMassCatalogue]:
    """Open a complete catalog for its declared occurrence partition."""
    report, descriptor = _read_report(partition["index"], partition["catalog_completion"])
    _require(
        not any(partition[key] != value for key, value in descriptor.items())
        and partition["metadata"]["settings"] == report["coverage"]["settings"]
        and partition["metadata"]["peptides"] == report["coverage"]["peptides"],
        "Catalog does not cover the reference partition",
    )
    with closing(FileMassCatalogue(Path(report["output"]))) as reader:
        yield reader


def catalog_rows(
    reader: FileMassCatalogue, windows: Iterable[tuple[float, float]], *, batch_size: int = 4096
) -> Iterator[tuple[float, int, str, bool]]:
    """Stream original peptides in inclusive, ordered, disjoint mass windows."""
    _require(batch_size > 0, "Catalog row batch size must be positive")
    previous = None
    for low, high in windows:
        _require(
            low <= high and (previous is None or low > previous),
            "Catalog windows must be ordered, disjoint inclusive intervals",
        )
        previous = high
        for row in reader.rows_between(low, high):
            yield row["base_mass"], row["peptide_id"], row["sequence"], row["protein_nterm"]


def build_catalog(source_binding: Path, destination: Path, report_path: Path) -> dict:
    """Record existing mass-sorted reference paths without duplicating their data."""
    source_binding, destination, report_path = map(Path, (source_binding, destination, report_path))
    for path in (destination, report_path):
        if path.exists():
            raise FileExistsError(path)
    _require(destination.resolve() != report_path.resolve(), "Catalog and completion report must have distinct paths")
    binding = json.loads(source_binding.read_text())
    source = Path(binding["index"]).resolve()
    completion = screen.reference_index_metadata(source)
    _require(
        completion["settings"] == binding["metadata"]["settings"]
        and completion["peptides"] == binding["metadata"]["peptides"],
        "Source reference coverage differs from partition metadata",
    )
    terminals = sum(
        pc.sum(batch.column(0).cast("int64")).as_py() or 0
        for batch in relations.scan_batches(completion["files"]["peptides"], columns=["protein_nterm"])
    )
    metadata = {
        "status": "complete",
        "source": str(source),
        "settings": completion["settings"],
        "scientific_definitions": screen.reference_index_scientific_definitions(
            screen.current_scientific_definitions()
        ),
        "peptides": completion["peptides"],
        "terminal_peptides": terminals,
        "lookup": completion["lookups"]["mass"],
        "files": {name: completion["files"][name] for name in ("mass", "mass_keys")},
        "representation": "mass-sorted original IDs, literal sequences, fixed-CAM base masses and any-occurrence terminal eligibility",
    }
    relations.atomic_complete(destination, metadata, exclusive=True)
    payload = {"status": "complete", "coverage": metadata, "output": str(destination.resolve())}
    relations.atomic_complete(report_path, payload, exclusive=True)
    return payload


@app.command()
def build(source_binding: Path, destination: Path, report: Path) -> None:
    """Record a complete mass catalog for a source partition."""
    build_catalog(source_binding, destination, report)


if __name__ == "__main__":
    app()
