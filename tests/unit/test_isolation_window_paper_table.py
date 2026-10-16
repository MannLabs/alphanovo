"""Manuscript recalls retain native score endpoints and spectrum denominators."""

import csv

import pytest

from experiments.ablations.isolation_window.paper_table import render_rows, update_table


def _write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def table_inputs(tmp_path):
    counts = [
        ("first", "all_emitted", "ppm", "-inf", 4, 4, 4, 2),
        ("first", "all_emitted", "window", "-inf", 4, 4, 4, 3),
        ("first", "score_ge_zero", "ppm", "0.0", 4, 4, 2, 1),
        ("first", "score_ge_zero", "window", "0.0", 4, 4, 2, 2),
        ("second", "all_emitted", "ppm", "-inf", 6, 5, 5, 4),
        ("second", "all_emitted", "window", "-inf", 6, 5, 5, 5),
        ("second", "score_ge_zero", "ppm", "0.0", 6, 5, 5, 4),
        ("second", "score_ge_zero", "window", "0.0", 6, 5, 4, 4),
    ]
    fields = ("dataset", "operating_point", "mode", "threshold", "n_spectra", "n_emitted", "n_retained", "n_correct")
    rows = [dict(zip(fields, row, strict=True)) for row in counts]
    source, datasets = tmp_path / "operating_points.csv", tmp_path / "datasets.csv"
    _write_csv(source, rows)
    _write_csv(
        datasets,
        [
            {
                "dataset": "first",
                "species": "A. & B_species",
                "search_workflow": "Workflow A",
                "acquisition_project": "project_a",
                "extra_metadata": "",
            },
            {
                "dataset": "second",
                "species": "B. species",
                "search_workflow": "Workflow B",
                "acquisition_project": "project_b",
                "extra_metadata": "",
            },
        ],
    )
    return source, datasets, rows


def test_table_preserves_distinct_score_endpoints_and_pools_counts_instead_of_mean_recalls(table_inputs):
    source, datasets, rows = table_inputs

    result = render_rows(source, datasets)

    assert r"\textit{A. \& B\_species} & Workflow A & 4 & 50.00 & 75.00 & $+25.00$ & 25.00 & 50.00 & $+25.00$" in result
    assert r"\textit{B. species} & Workflow B & 6 & 66.67 & 83.33 & $+16.67$ & 66.67 & 66.67 & $0.00$" in result
    assert "All spectra & Mixed & 10 & 60.00 & 80.00 & $+20.00$ & 50.00 & 60.00 & $+10.00$" in result
    assert result.count(r"\addlinespace") == 1
    assert result.count(r"\midrule") == 1
    _write_csv(source, list(reversed(rows)))
    assert render_rows(source, datasets) == result


@pytest.mark.parametrize(
    ("index", "field", "value", "message"),
    [
        (2, "n_spectra", 5, "same spectrum denominator"),
        (0, "n_correct", 0, "must be a subset"),
        (2, "n_emitted", 3, "retain every emission"),
        (0, "n_retained", 3, "retain every emission"),
        (0, "threshold", "0", "expected native threshold"),
        (2, "threshold", "-inf", "expected native threshold"),
        (0, "threshold", "NaN", "expected native threshold"),
        (2, "n_correct", 3, "correct <= retained"),
        (0, "n_correct", "2.5", "counts must be integers"),
    ],
)
def test_inconsistent_denominators_counts_or_confidence_definitions_are_rejected(
    table_inputs, index, field, value, message
):
    source, datasets, rows = table_inputs
    rows[index][field] = value
    _write_csv(source, rows)

    with pytest.raises(ValueError, match=message):
        render_rows(source, datasets)


@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_duplicate_native_operating_points_are_rejected(table_inputs, missing):
    source, datasets, rows = table_inputs
    if missing:
        rows.pop()
        message = "both precursor modes"
    else:
        rows.append(rows[0].copy())
        message = "duplicate operating point"
    _write_csv(source, rows)

    with pytest.raises(ValueError, match=message):
        render_rows(source, datasets)


def test_inline_update_preserves_multicolumn_header_caption_and_surrounding_text():
    header = r"""Before.
\begin{table}[htbp]
\caption{Authored caption}
\label{tab:window}
\begin{tabular}{llrrrrrrr}
\toprule
&&&\multicolumn{3}{c}{All emitted}&\multicolumn{3}{c}{Score $\geq0$}\\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}
Species & Workflow & Spectra & ppm & window & delta & ppm & window & delta \\
\midrule
"""
    old_body = "obsolete species \\\\\n\\midrule\nobsolete pooled \\\\\n"
    footer = r"""\bottomrule
\end{tabular}
Authored table notes.
\end{table}
After.
"""
    new_body = "new species \\\\\n\\midrule\nnew pooled \\\\\n"

    assert update_table(header + old_body + footer, "tab:window", new_body) == header + new_body + footer
