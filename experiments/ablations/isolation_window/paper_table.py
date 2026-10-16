"""Generate manuscript table rows from native isolation-window operating points."""

import csv
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True)

DATASET_FIELDS = ("dataset", "species", "search_workflow", "acquisition_project")
POINT_FIELDS = (
    "dataset",
    "mode",
    "operating_point",
    "threshold",
    "n_spectra",
    "n_emitted",
    "n_retained",
    "n_correct",
)
POINT_ORDER = ("all_emitted", "score_ge_zero")
MODES = ("ppm", "window")
LATEX_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
)
DISPLAY_PRECISION = Decimal("0.01")


@dataclass(frozen=True)
class Counts:
    """Integer counts at one native confidence operating point."""

    n_spectra: int
    n_emitted: int
    n_retained: int
    n_correct: int


def _csv_rows(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(required).issubset(reader.fieldnames):
            raise ValueError(f"{path}: CSV requires columns {', '.join(required)}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path}: CSV column names must be unique")
        rows = []
        for values in reader:
            if None in values or any(values[key] is None or not values[key].strip() for key in required):
                raise ValueError(f"{path}, line {reader.line_num}: required source fields must be populated")
            rows.append({key: values[key].strip() for key in required})
    if not rows:
        raise ValueError(f"{path}: CSV must contain data rows")
    return rows


def _counts(values: dict[str, str]) -> Counts:
    try:
        counts = Counts(*(int(values[key]) for key in ("n_spectra", "n_emitted", "n_retained", "n_correct")))
    except ValueError as error:
        raise ValueError(f"{values['dataset']}: spectrum and prediction counts must be integers") from error
    if counts.n_spectra <= 0 or not 0 <= counts.n_correct <= counts.n_retained <= counts.n_emitted <= counts.n_spectra:
        raise ValueError(f"{values['dataset']}: require 0 <= correct <= retained <= emitted <= positive spectra")
    return counts


def _validate_points(dataset: str, points: dict[tuple[str, str], Counts]) -> None:
    if set(points) != {(point, mode) for point in POINT_ORDER for mode in MODES}:
        raise ValueError(f"{dataset}: require both precursor modes at both native operating points")
    if len({counts.n_spectra for counts in points.values()}) != 1:
        raise ValueError(f"{dataset}: modes and operating points must share the same spectrum denominator")
    for mode in MODES:
        emitted, gated = points["all_emitted", mode], points["score_ge_zero", mode]
        if emitted.n_emitted != gated.n_emitted or emitted.n_retained != emitted.n_emitted:
            raise ValueError(f"{dataset}, {mode}: all_emitted must retain every emission with no confidence gate")
        if gated.n_correct > emitted.n_correct:
            raise ValueError(f"{dataset}, {mode}: score_ge_zero correct predictions must be a subset of all_emitted")


def _operating_points(source: Path) -> dict[str, dict[tuple[str, str], Counts]]:
    datasets = {}
    for values in _csv_rows(source, POINT_FIELDS):
        dataset, point, mode = values["dataset"], values["operating_point"], values["mode"]
        if point not in POINT_ORDER or mode not in MODES:
            raise ValueError(f"{dataset}: unknown operating point {point!r} or precursor mode {mode!r}")
        try:
            threshold = Decimal(values["threshold"])
        except InvalidOperation as error:
            raise ValueError(f"{dataset}: threshold must be numeric") from error
        expected_threshold = Decimal("-Infinity") if point == "all_emitted" else Decimal(0)
        if threshold.is_nan() or threshold != expected_threshold:
            raise ValueError(f"{dataset}, {point}: expected native threshold {expected_threshold}")
        points = datasets.setdefault(dataset, {})
        key = (point, mode)
        if key in points:
            raise ValueError(f"{dataset}: duplicate operating point {point!r}, mode {mode!r}")
        points[key] = _counts(values)
    for dataset, points in datasets.items():
        _validate_points(dataset, points)
    return datasets


def _recall_columns(ppm: Counts, window: Counts) -> list[str]:
    denominator = Decimal(ppm.n_spectra)
    ppm_percent = (Decimal(ppm.n_correct) * 100 / denominator).quantize(DISPLAY_PRECISION, rounding=ROUND_HALF_UP)
    window_percent = (Decimal(window.n_correct) * 100 / denominator).quantize(DISPLAY_PRECISION, rounding=ROUND_HALF_UP)
    delta_pp = (Decimal(window.n_correct - ppm.n_correct) * 100 / denominator).quantize(
        DISPLAY_PRECISION, rounding=ROUND_HALF_UP
    )
    delta = f"{delta_pp:+.2f}" if delta_pp else "0.00"
    return [f"{ppm_percent:.2f}", f"{window_percent:.2f}", f"${delta}$"]


def _table_line(species: str, workflow: str, points: dict[tuple[str, str], Counts], *, italic: bool) -> str:
    species, workflow = species.translate(LATEX_ESCAPES), workflow.translate(LATEX_ESCAPES)
    if italic:
        species = rf"\textit{{{species}}}"
    columns = [species, workflow, f"{points['all_emitted', 'ppm'].n_spectra:,}"]
    for point in POINT_ORDER:
        columns.extend(_recall_columns(points[point, "ppm"], points[point, "window"]))
    return " & ".join(columns) + r" \\"


def _pooled_points(datasets: dict[str, dict[tuple[str, str], Counts]]) -> dict[tuple[str, str], Counts]:
    return {
        (point, mode): Counts(
            n_spectra=sum(dataset[point, mode].n_spectra for dataset in datasets.values()),
            n_emitted=sum(dataset[point, mode].n_emitted for dataset in datasets.values()),
            n_retained=sum(dataset[point, mode].n_retained for dataset in datasets.values()),
            n_correct=sum(dataset[point, mode].n_correct for dataset in datasets.values()),
        )
        for point in POINT_ORDER
        for mode in MODES
    }


def render_rows(source: Path, datasets: Path) -> str:
    """Format native counts as a LaTeX tabular body at both confidence endpoints.

    Parameters
    ----------
    source : pathlib.Path
        Native ``operating_points.csv`` emitted by isolation-window analysis.
    datasets : pathlib.Path
        CSV mapping dataset identifiers to species, reference-label workflows
        and acquisition projects. Row order determines the table order.

    Returns
    -------
    str
        Nine-column species and pooled rows: species, workflow, spectrum count,
        all-emitted ppm/window recall and difference, then the same values for
        scores at least zero. Recalls use summed integer correct/spectrum counts.
    """
    metadata = _csv_rows(datasets, DATASET_FIELDS)
    names = [row["dataset"] for row in metadata]
    if len(set(names)) != len(names):
        raise ValueError("Dataset metadata identifiers must be unique")
    points = _operating_points(source)
    if set(names) != set(points):
        raise ValueError("Operating-point datasets and dataset metadata must match exactly")
    lines = []
    previous_workflow = None
    for row in metadata:
        workflow = row["search_workflow"]
        if previous_workflow is not None and workflow != previous_workflow:
            lines.append(r"\addlinespace")
        lines.append(_table_line(row["species"], workflow, points[row["dataset"]], italic=True))
        previous_workflow = workflow
    workflows = {row["search_workflow"] for row in metadata}
    pooled_workflow = next(iter(workflows)) if len(workflows) == 1 else "Mixed"
    lines.extend([r"\midrule", _table_line("All spectra", pooled_workflow, _pooled_points(points), italic=False)])
    return "\n".join(lines) + "\n"


def update_table(document: str, table_label: str, rows: str) -> str:
    """Replace data rows in a labelled manuscript table.

    Parameters
    ----------
    document : str
        Manuscript section containing the table and surrounding prose.
    table_label : str
        Unique LaTeX label identifying the table to update.
    rows : str
        Generated tabular body, excluding the header and bottom rule.

    Returns
    -------
    str
        Section with the table's data rows replaced and authored text retained.
    """
    tables = re.finditer(r"\\begin\{table\}(?:\[[^\]]*\])?.*?\\end\{table\}", document, re.DOTALL)
    matches = [table for table in tables if rf"\label{{{table_label}}}" in table.group()]
    if len(matches) != 1:
        raise ValueError(f"Expected one table labelled {table_label!r}, found {len(matches)}")
    table = matches[0]
    body = re.search(
        r"\\begin\{tabular\}\{[^{}\n]+\}.*?\\midrule[ \t]*\n(.*?)\\bottomrule",
        table.group(),
        re.DOTALL,
    )
    if body is None or table.group().count(r"\begin{tabular}") != 1:
        raise ValueError("The labelled table must contain one tabular with a header midrule and a bottomrule")
    start, end = table.start() + body.start(1), table.start() + body.end(1)
    return document[:start] + rows + document[end:]


@app.command()
def main(
    source: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    datasets: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    table_label: Annotated[str, typer.Option()],
) -> None:
    """Refresh a labelled table directly in its manuscript section.

    Parameters
    ----------
    source : pathlib.Path
        Native isolation-window ``operating_points.csv``.
    datasets : pathlib.Path
        Manuscript-managed dataset-label CSV.
    output : pathlib.Path
        Existing manuscript section whose table rows should be refreshed.
    table_label : str
        Unique LaTeX label identifying the table within that section.
    """
    if output.resolve() in {source.resolve(), datasets.resolve()}:
        raise ValueError("Source CSVs and output LaTeX paths must differ")
    rows = render_rows(source, datasets)
    document = output.read_text(encoding="utf-8")
    output.write_text(update_table(document, table_label, rows), encoding="utf-8")


if __name__ == "__main__":
    app()
