"""Generate manuscript table rows from native isolation-window operating points."""

import csv
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True)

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


def _operating_points(source: Path) -> dict[str, dict[tuple[str, str], tuple[int, int]]]:
    datasets = {}
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            dataset = row["dataset"]
            key = (row["operating_point"], row["mode"])
            points = datasets.setdefault(dataset, {})
            if key in points:
                raise ValueError(f"{dataset}: duplicate operating point {key}")
            n_spectra, n_correct = int(row["n_spectra"]), int(row["n_correct"])
            if n_spectra <= 0 or not 0 <= n_correct <= n_spectra:
                raise ValueError(f"{dataset}: require 0 <= correct <= positive spectra")
            points[key] = (n_spectra, n_correct)
    for dataset, points in datasets.items():
        if set(points) != {(point, mode) for point in POINT_ORDER for mode in MODES}:
            raise ValueError(f"{dataset}: require both precursor modes at both native operating points")
        if len({n_spectra for n_spectra, _ in points.values()}) != 1:
            raise ValueError(f"{dataset}: modes and operating points must share the same spectrum denominator")
    return datasets


def _table_line(species: str, workflow: str, points: dict[tuple[str, str], tuple[int, int]], *, italic: bool) -> str:
    species, workflow = species.translate(LATEX_ESCAPES), workflow.translate(LATEX_ESCAPES)
    if italic:
        species = rf"\textit{{{species}}}"
    n_spectra = points["all_emitted", "ppm"][0]
    columns = [species, workflow, f"{n_spectra:,}"]
    for point in POINT_ORDER:
        ppm, window = (points[point, mode][1] for mode in MODES)
        ppm_recall, window_recall, delta_pp = (
            (Decimal(correct) * 100 / n_spectra).quantize(DISPLAY_PRECISION, rounding=ROUND_HALF_UP)
            for correct in (ppm, window, window - ppm)
        )
        delta = f"{delta_pp:+.2f}" if delta_pp else "0.00"
        columns.extend([f"{ppm_recall:.2f}", f"{window_recall:.2f}", f"${delta}$"])
    return " & ".join(columns) + r" \\"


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
    with datasets.open(newline="", encoding="utf-8") as handle:
        metadata = list(csv.DictReader(handle))
    names = [row["dataset"] for row in metadata]
    if not names or len(set(names)) != len(names):
        raise ValueError("Dataset metadata identifiers must be nonempty and unique")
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
    pooled = {
        key: (sum(dataset[key][0] for dataset in points.values()), sum(dataset[key][1] for dataset in points.values()))
        for key in next(iter(points.values()))
    }
    lines.extend([r"\midrule", _table_line("All spectra", pooled_workflow, pooled, italic=False)])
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
